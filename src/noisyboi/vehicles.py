"""Typical surroundings of a sensor on a road vehicle or a drone, measured on real ones."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import lfilter

from .core.environment import Environment, MotorVibration, Signal, _require_below_nyquist
from .core.memory import Memory
from .units import UT

# Measured on seven cars, and kept a little below the typical one (docs/imu.md, "How close is
# it to a real sensor?").
# RMS above 2 Hz along forward, left and up in m/s^2, then about them in rad/s.
_ROADS = {
    "paved": ([0.37, 0.37, 0.45], [0.017, 0.015, 0.0038]),
    "gravel": ([0.70, 0.90, 0.75], [0.036, 0.025, 0.007]),
    "cobblestone": ([2.1, 1.2, 2.1], [0.10, 0.075, 0.012]),
    "dirt": ([2.0, 1.2, 1.9], [0.10, 0.064, 0.011]),
}
_IDLE = [0.13, 0.08, 0.13], [0.0017, 0.0010, 0.0008]
# Power spectra, up to a constant: frequency, linear, angular.
_SPECTRUM = np.array(
    [
        [2, 0.11, 0.35],
        [2.5, 0.11, 0.35],
        [4, 0.031, 0.078],
        [6.5, 0.016, 0.017],
        [9.5, 0.018, 0.012],
        [13, 0.020, 0.010],
        [17.5, 0.010, 0.0075],
        [25, 0.010, 0.0078],
        [40, 0.0064, 0.006],
        [62, 0.0014, 0.0015],
        [87, 0.00016, 0.0004],
        [100, 0.0001, 0.0001],
    ]
)
# Speed bumps: how hard they hit, in the same units, and how fast that fades.
_BUMP = [1.5, 0.65, 1.4], [0.065, 0.055, 0.011]
# Quadcopter: throttle, motor speed in rpm, and magnetic field in uT.
_QUADCOPTER = np.array(
    [[0.2, 5600, 1], [0.4, 9000, 3], [0.6, 11800, 7], [0.8, 14000, 12], [1.0, 15500, 14]]
)
# RMS along forward, left and up in m/s^2, then about them in rad/s, in the flight controller.
# Typical of 55 drones in flight and a little below them (docs/imu.md). It didn't grow with the
# throttle.
_FLIGHT = [5.0, 5.5, 8.5], [0.10, 0.13, 0.07]


@dataclass(frozen=True)
class RoadVibration:
    """Shaking of a car body by the road and the idling engine, from 2 to 100 Hz.

    The axes are forward, left and up. Slower movement, such as the body swaying at 1.5 Hz,
    belongs in the clean data. The strength varies along the road, and short bursts stand for
    joints and potholes. With ``angular`` it gives rotation in rad/s instead of m/s^2.

    ``road`` is a name, or the RMS of your own road: three numbers in m/s^2 along the axes, and
    three in rad/s about them.
    """

    speed: float | Signal  # m/s
    road: str | Sequence[Sequence[float]] = "paved"  # or "gravel", "cobblestone", "dirt"
    engine: bool = True  # False for an electric car, or one that stops its engine
    angular: bool = False
    strength: float = 1.0  # above 1 for a stiffer car or worse mount, below 1 for a soft mount
    bumps: Sequence[float] = ()  # times at which the front wheels hit a speed bump, s
    bump_strength: float = 1.0  # 1 is an ordinary speed bump
    bump_fade: float = 0.25  # s, how long the shaking after it lasts
    wheelbase: float = 2.7  # m, so the rear wheels hit a moment later
    full_speed: float = 5.0  # m/s; from here on the shaking no longer grows with speed
    engine_rpm: float = 1440  # shakes at 24 Hz
    engine_strength: float = 1.0
    roughness_change: float = 0.4  # how much the road differs over about 30 s, 0 for none
    bursts: float = 0.5  # the same over about 0.1 s, for joints and potholes

    def __post_init__(self):
        if not isinstance(self.road, str):
            if np.shape(self.road) != (2, 3):
                raise ValueError("road must be a name, or three RMS in m/s^2 and three in rad/s")
        elif self.road not in _ROADS:
            raise ValueError(f"Unknown road {self.road!r}; choose from {list(_ROADS)}")
        if min(self.bump_fade, self.full_speed) <= 0:
            raise ValueError("bump_fade and full_speed must be above 0")

    def sample(self, t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        speed = self.speed
        speed = speed.sample(t, rng) if hasattr(speed, "sample") else np.full(len(t), speed)
        shaking = self._shaking(len(t), 1 / (t[1] - t[0]), rng)
        rough, bump = _wander(t, 30, rng), _wander(t, 0.1, rng)
        hits = [(hit, float(np.interp(hit, t, np.abs(speed)))) for hit in self.bumps]
        total = self._ride(t, speed, shaking, rough, bump, hits)
        if self.engine:
            total = total + self._idle().sample(t, rng)
        return self.strength * total

    def step(self, t: np.ndarray, memory: Memory) -> np.ndarray:
        speed = self.speed
        if hasattr(speed, "step"):
            speed = speed.step(t, memory.part("speed"))
        speed = np.broadcast_to(np.asarray(speed, dtype=float), len(t))
        rng = memory.rng("shaking")
        shaking = memory.noise(
            len(t), math.ceil(2 * memory.rate), lambda n: self._shaking(n, memory.rate, rng)
        )
        rough, bump = (
            memory.part(name).drift(len(t), seconds, 1)[:, 0]
            for name, seconds in (("rough", 30), ("bump", 0.1))
        )
        for hit in self.bumps:
            if hit <= t[-1] and ("hit", hit) not in memory:
                memory["hit", hit] = float(np.interp(hit, t, np.abs(speed)))
        hits = [(hit, memory["hit", hit]) for hit in self.bumps if hit <= t[-1]]
        total = self._ride(t, speed, shaking, rough, bump, hits)
        if self.engine:
            total = total + self._idle().step(t, memory.part("engine"))
        return self.strength * total

    def _idle(self) -> MotorVibration:
        rms = self.engine_strength * np.array(_IDLE[self.angular])
        return MotorVibration(self.engine_rpm, rms, motors=1, harmonics=(1.0,))

    def _shaking(self, n: int, rate: float, rng: np.random.Generator) -> np.ndarray:
        """Even shaking of size one, with the spectrum of a real car."""
        _require_below_nyquist(_SPECTRUM[-1, 0], rate)
        frequency = np.fft.rfftfreq(n, 1 / rate)
        table = _SPECTRUM[:, 0], np.log(_SPECTRUM[:, 1 + self.angular])
        power = np.exp(np.interp(frequency, *table))
        power[(frequency < _SPECTRUM[0, 0]) | (frequency > _SPECTRUM[-1, 0])] = 0
        if not power.any():
            raise ValueError("The data is too short to hold road vibration")
        # Scale by the expected size, so that short data still varies.
        gain = np.sqrt(power / (2 * power.sum() / n))
        noise = np.fft.rfft(rng.standard_normal((n, 3)), axis=0)
        return np.fft.irfft(gain[:, None] * noise, n, axis=0)

    def _ride(
        self,
        t: np.ndarray,
        speed: np.ndarray,
        shaking: np.ndarray,
        rough: np.ndarray,
        bump: np.ndarray,
        hits: list[tuple[float, float]],
    ) -> np.ndarray:
        """Shaking that changes with the road and the speed.

        ``rough`` stretches last about 30 s and single ``bump``s about 0.1 s. ``hits`` are the times
        of speed bumps, and the speed at each.
        """
        growth = np.clip(np.abs(speed) / self.full_speed, 0, 1)
        change = self.roughness_change * rough + self.bursts * bump - self.bursts**2
        road = _ROADS[self.road] if isinstance(self.road, str) else self.road
        rms = np.array(road[self.angular])
        total = rms * (growth * np.exp(change))[:, None] * shaking
        for hit, at_hit in hits:
            gap = self.wheelbase / max(at_hit, 1.0)
            fade = sum(_fading(t - at, self.bump_fade) for at in (hit, hit + gap))
            size = self.bump_strength * np.array(_BUMP[self.angular])
            total = total + size * fade[:, None] * shaking
        return total


@dataclass(frozen=True)
class Wander:
    """A value on three axes that drifts at random around zero, such as a magnetic field."""

    sigma: ArrayLike  # standard deviation, per axis
    time_constant: float  # s

    def sample(self, t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        drift = [_wander(t, self.time_constant, rng) for _ in range(3)]
        return np.asarray(self.sigma) * np.column_stack(drift)

    def step(self, t: np.ndarray, memory: Memory) -> np.ndarray:
        return np.asarray(self.sigma) * memory.drift(len(t), self.time_constant, 3)


@dataclass(frozen=True)
class Landing:
    """The knock of a normal drone landing, and the ringing of the legs after it."""

    time: float  # s, at touchdown
    peak: float = 6.0  # m/s^2, upwards; a hard landing is several times stronger
    sideways: float = 1 / 3  # assumed; the most that goes forward or left, compared with up
    frequency: float = 6.0  # Hz, at which the legs ring
    fade: float = 0.12  # s, in which the ringing falls to a third

    def __post_init__(self):
        if min(self.frequency, self.fade) <= 0:
            raise ValueError("frequency and fade must be above 0")

    def sample(self, t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return self._knock(t, rng.uniform(-1, 1, 2))

    def step(self, t: np.ndarray, memory: Memory) -> np.ndarray:
        return self._knock(t, memory.repeating_rng().uniform(-1, 1, 2))

    def _knock(self, t: np.ndarray, sideways: np.ndarray) -> np.ndarray:
        # By default the first swing takes 80 ms and each is half as strong as the one before.
        after, turn = t - self.time, 2 * np.pi * self.frequency
        top = math.atan(turn * self.fade)  # where in the swing it is strongest
        scale = round(math.exp(top / (turn * self.fade)) / math.sin(top), 2)
        ring = scale * _fading(after, self.fade) * np.sin(turn * after)
        return self.peak * ring[:, None] * np.array([*(self.sideways * sideways), 1])


@dataclass(frozen=True)
class _Together:
    """The sum of several signals."""

    parts: tuple[Signal, ...]

    def sample(self, t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return sum(part.sample(t, rng) for part in self.parts)

    def step(self, t: np.ndarray, memory: Memory) -> np.ndarray:
        return sum(part.step(t, memory.part(str(i))) for i, part in enumerate(self.parts))


def _fading(after: np.ndarray, time_constant: float) -> np.ndarray:
    """One at the start, fading to zero; zero before it."""
    return np.where(after < 0, 0, np.exp(-np.maximum(after, 0) / time_constant))


def _wander(t: np.ndarray, time_constant: float, rng: np.random.Generator) -> np.ndarray:
    keep = np.exp(-(t[1] - t[0]) / time_constant)
    pushes = np.sqrt(1 - keep**2) * rng.standard_normal(len(t))
    return lfilter([1], [1, -keep], pushes, zi=[keep * rng.standard_normal()])[0]


def car(
    speed: float | Signal,
    road: str | Sequence[Sequence[float]] = "paved",
    engine: bool = True,
    bumps: Sequence[float] = (),
    strength: float = 1.0,
    **settings: Any,
) -> Environment:
    """Surroundings of a sensor on a car. ``speed`` is in m/s and can be a ``Series``.

    It sets the vibration, and the magnetic field of steel along the road and other cars.
    ``bumps`` lists the times in s at which it hits a speed bump. ``strength`` scales the
    vibration: below 1 for a soft mount, above 1 for a stiff car. Any other setting of
    ``RoadVibration``, such as ``bump_strength``, or of ``Environment`` can be added, or replaces
    one of these. The sensor's axes are taken to point forward, left and up.
    """
    own = {f.name for f in fields(RoadVibration)} - {"angular"}
    ride = {name: settings.pop(name) for name in own & settings.keys()}
    defaults = {
        "vibration": RoadVibration(speed, road, engine, False, strength, bumps, **ride),
        "angular_vibration": RoadVibration(speed, road, engine, True, strength, bumps, **ride),
        "magnetic_disturbance": Wander(1.5 * UT, 5.0),
    }
    return Environment(**{**defaults, **settings})


def drone(
    throttle: float = 0.4,
    landing: float | Landing | None = None,
    strength: float = 1.0,
    **settings: Any,
) -> Environment:
    """Surroundings of a sensor in the flight controller of a multicopter in flight.

    ``throttle``, from 0.2 to 1, sets the speed of the motors and their magnetic field.
    ``landing`` is the time of touchdown in s, or a ``Landing`` for a harder one. ``strength``
    scales the vibration: 1 is typical, 0.4 one of the calmest drones in ten, and 2.5 one of the
    roughest. The gyro differs less
    between drones, so its shaking goes with the square root. Any other ``Environment`` setting
    can be added, or replaces one of these. The sensor's axes are taken to point forward, left
    and up.
    """
    lowest, highest = _QUADCOPTER[[0, -1], 0]
    if not lowest <= throttle <= highest:
        raise ValueError(f"throttle must be from {lowest:g} to {highest:g}")
    rpm, field = (np.interp(throttle, _QUADCOPTER[:, 0], c) for c in _QUADCOPTER.T[1:])
    accel, gyro = map(np.array, _FLIGHT)
    vibration = MotorVibration(rpm, strength * accel)
    if landing is not None:
        knock = landing if isinstance(landing, Landing) else Landing(landing)
        vibration = _Together((vibration, knock))
    defaults = {
        "vibration": vibration,
        "angular_vibration": MotorVibration(rpm, np.sqrt(strength) * gyro),
        "magnetic_disturbance": np.full(3, field * UT / np.sqrt(3)),  # the direction is a guess
    }
    return Environment(**{**defaults, **settings})
