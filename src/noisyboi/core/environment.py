"""What the world does to the sensor. Stages decide how the sensor reacts to it."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, fields
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import lfilter

from .memory import Memory
from .random import stream


class Signal(Protocol):
    """Anything that can be evaluated on a time grid.

    For live sensors it also needs ``step(t, memory)``, which gives the next piece. It keeps what
    it needs later in ``memory`` and takes noise from ``memory.rng()``.
    """

    def sample(self, t: np.ndarray, rng: np.random.Generator) -> np.ndarray: ...


@dataclass(frozen=True)
class Series:
    """A recorded signal, linearly interpolated and held constant beyond its ends.

    ``t`` counts on the same clock as the ``t`` of your data. It warns if the two are far apart.
    """

    t: ArrayLike
    values: ArrayLike

    def sample(self, t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        times, values = np.asarray(self.t, float), np.asarray(self.values, float)
        if len(times) != len(values):
            raise ValueError(f"Series has {len(times)} times but {len(values)} values")
        if np.any(np.diff(times) <= 0):
            raise ValueError("Series times must be strictly increasing")
        if len(times) > 1 and len(t):
            gap = max(times[0] - np.max(t), np.min(t) - times[-1])
            if gap > times[-1] - times[0]:
                warnings.warn(
                    f"This Series covers {times[0]:g} to {times[-1]:g} s, but the data is at "
                    f"{np.min(t):g} to {np.max(t):g} s, so it only gives its "
                    f"{'first' if np.max(t) < times[0] else 'last'} value. Use the same clock for "
                    "both",
                    stacklevel=2,
                )
        if values.ndim == 1:
            return np.interp(t, times, values)
        return np.column_stack([np.interp(t, times, column) for column in values.T])

    def step(self, t: np.ndarray, memory: Memory) -> np.ndarray:
        return self.sample(t, memory.rng())


@dataclass(frozen=True)
class SineVibration:
    """Vibration at one frequency, for example a motor. The phase is random on each axis."""

    frequency: float  # Hz
    amplitude: ArrayLike  # peak, per axis

    def sample(self, t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        _require_below_nyquist(self.frequency, 1 / (t[1] - t[0]))
        phase = rng.uniform(0, 2 * np.pi, 3)
        angle = 2 * np.pi * self.frequency * (t - t[0])[:, None]
        return np.asarray(self.amplitude) * np.sin(angle + phase)

    def step(self, t: np.ndarray, memory: Memory) -> np.ndarray:
        _require_below_nyquist(self.frequency, memory.rate)
        if "angle" not in memory:
            memory["angle"] = memory.rng().uniform(0, 2 * np.pi, 3)
        turn = 2 * np.pi * self.frequency / memory.rate
        angle = memory["angle"] + turn * np.arange(len(t) + 1)[:, None]
        memory["angle"] = angle[-1] % (2 * np.pi)
        return np.asarray(self.amplitude) * np.sin(angle[:-1])


@dataclass(frozen=True)
class RandomVibration:
    """Broadband vibration with a flat spectrum between two frequencies."""

    low: float  # Hz
    high: float  # Hz
    rms: ArrayLike  # per axis

    def sample(self, t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x, size = self._band(len(t), 1 / (t[1] - t[0]), rng)
        return np.asarray(self.rms) * x / size

    def step(self, t: np.ndarray, memory: Memory) -> np.ndarray:
        # Each block holds many waves of the lowest frequency, as far as that is practical.
        half = math.ceil(min(max(10 / max(self.low, 0.1), 2), 30) * memory.rate)
        blocks = memory.part(f"{self.low} to {self.high} Hz")
        rng = blocks.rng()
        return np.asarray(self.rms) * blocks.noise(
            len(t), half, lambda n: np.divide(*self._band(n, memory.rate, rng))
        )

    def _band(self, n: int, rate: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Vibration of any strength, and its RMS."""
        _require_below_nyquist(self.high, rate)
        spectrum = np.fft.rfft(rng.standard_normal((n, 3)), axis=0)
        frequency = np.fft.rfftfreq(n, 1 / rate)
        in_band = (frequency >= self.low) & (frequency <= self.high)
        if not in_band.any():
            raise ValueError(f"The data is too short to hold a {self.low}-{self.high} Hz band")
        spectrum[~in_band] = 0
        x = np.fft.irfft(spectrum, n, axis=0)
        return x, np.sqrt(np.mean(x**2, axis=0))


@dataclass(frozen=True)
class MotorVibration:
    """Vibration from propellers or wheels, which is never one clean tone.

    Each motor turns at a slightly different speed that wanders, so the energy spreads by about
    9 % around the rotation frequency, a little less than on a real hexacopter. ``rms`` is per axis
    and covers all motors and harmonics together. ``harmonics`` are the relative strengths of one,
    two, three... times the rotation frequency. ``wander_time`` is how long the speed takes to
    change.
    """

    rpm: float
    rms: ArrayLike
    motors: int = 4
    harmonics: tuple[float, ...] = (1.0, 0.3, 0.1)  # assumed from the second on
    speed_spread: float = 0.08  # difference between motors, as a fraction
    speed_wander: float = 0.04  # change over time, as a fraction
    wander_time: float = 0.6  # s

    def sample(self, t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        frequency = self.rpm / 60
        # Leave room for motors that turn faster than average.
        step = t[1] - t[0]
        _require_below_nyquist(1.2 * frequency * len(self.harmonics), 1 / step)
        keep = np.exp(-step / self.wander_time)
        total = np.zeros((len(t), 3))
        for _ in range(self.motors):
            pushes = np.sqrt(1 - keep**2) * rng.standard_normal(len(t))
            wander = lfilter([1], [1, -keep], pushes, zi=[keep * rng.standard_normal()])[0]
            speed = 1 + self.speed_spread * rng.standard_normal() + self.speed_wander * wander
            angle = 2 * np.pi * frequency * step * np.cumsum(speed)
            for order, strength in enumerate(self.harmonics, start=1):
                phase = rng.uniform(0, 2 * np.pi, 3)
                total += strength * np.sin(order * angle[:, None] + phase)
        return np.asarray(self.rms) * total / np.sqrt(np.mean(total**2, axis=0))

    def step(self, t: np.ndarray, memory: Memory) -> np.ndarray:
        frequency = self.rpm / 60
        _require_below_nyquist(1.2 * frequency * len(self.harmonics), memory.rate)
        orders = np.arange(1, len(self.harmonics) + 1)
        motors = memory.part(f"{self.motors} motors, {len(orders)} harmonics")
        if not motors:
            rng = motors.rng()
            motors["spread"] = rng.standard_normal(self.motors)
            motors["phase"] = rng.uniform(0, 2 * np.pi, (self.motors, len(orders), 3))
            motors["angle"] = np.zeros(self.motors)
        wander = motors.part("speed").drift(len(t), self.wander_time, self.motors)
        speed = 1 + self.speed_spread * motors["spread"] + self.speed_wander * wander
        turns = np.cumsum(speed, axis=0)
        angle = motors["angle"] + 2 * np.pi * frequency / memory.rate * turns
        motors["angle"] = angle[-1] % (2 * np.pi)
        waves = np.sin(orders[:, None] * angle[:, :, None, None] + motors["phase"])
        strength = np.asarray(self.harmonics)
        total = np.einsum("tmoa,o->ta", waves, strength)
        return np.asarray(self.rms) * total / np.sqrt(self.motors * np.sum(strength**2) / 2)


def _require_below_nyquist(frequency: float, rate: float) -> None:
    if frequency >= rate / 2:
        raise ValueError(
            f"Vibration at {frequency:g} Hz cannot be simulated at {rate:g} Hz; "
            f"set internal_rate above {2 * frequency:g}"
        )


@dataclass(frozen=True)
class Environment:
    """Conditions during the recording. Every value may be a constant or a signal.

    A sensor reacts only through the stages it has. ``extra`` holds any other quantity that
    custom physics needs, such as humidity; a stage reads it from ``ctx.env["humidity"]``.
    """

    temperature: float | Signal = 25.0  # of the sensor itself, degrees C
    vibration: ArrayLike | Signal = 0.0  # linear, m/s^2, per axis
    angular_vibration: ArrayLike | Signal = 0.0  # rad/s, per axis
    magnetic_disturbance: ArrayLike | Signal = 0.0  # added to the true field, T, per axis
    supply_deviation: float | Signal = 0.0  # supply voltage minus nominal, V
    sky_mask: float | Signal = 0.0  # the sky is hidden up to this elevation, rad; pi/2 indoors
    reflections: float | Signal = 0.0  # satellite signals off buildings: 0 none, 1 city street
    jamming: float | Signal = 0.0  # how much interference weakens satellite signals, dB
    ionosphere: float | Signal = 1.0  # strength of atmospheric delays, 1 is ordinary
    spoofing: ArrayLike | Signal = 0.0  # false offset sent by an attacker, m east, north, up
    base_distance: float | Signal = 1000.0  # to the RTK base station, m
    signal_loss: float | Signal = 0.0  # satellite signals weakened by leaves, glass or water, dB
    correction_age: float | Signal = 0.0  # time since the last RTK correction arrived, s
    rain: float | Signal = 0.0  # mm/h
    snow: float | Signal = 0.0  # mm/h of melted water
    snow_wetness: float | Signal = 0.0  # 0 for dry snow, 1 for snow that melts as it falls
    wind: ArrayLike | Signal = 0.0  # which way the air blows, m/s forward, left, up of the sensor
    fog_visibility: float | Signal = 1e5  # m; the default is clear air
    dust_visibility: float | Signal = 1e5  # m; the default is clear air
    sunlight: float | Signal = 0.0  # 0 at night, 1 in full midday sun
    wetness: float | Signal = 0.0  # of the road and other surfaces, 0 dry to 1 soaked
    window_dirt: float | Signal = 0.0  # share of a LiDAR's window that is covered, 0 to 1
    other_lidars: float | Signal = 0.0  # how many other LiDARs are in view
    cover_water: float | Signal = 0.0  # film of water or wet snow on a radar's cover, m
    other_radars: float | Signal = 0.0  # how many other radars are in view
    sun_direction: ArrayLike | Signal = (0.0, 0.0, 1.0)  # towards the sun, in sensor axes
    illuminance: float | Signal = 10_000.0  # light falling on the scene, lux; 10,000 is overcast
    flicker: float | Signal = 0.0  # how deeply lamps on mains power flicker, 0 to 1
    flicker_frequency: float | Signal = 100.0  # Hz, twice that of the mains: 100 or 120
    lens_drops: float | Signal = 0.0  # share of a camera's view behind drops on its lens, 0 to 1
    lens_dirt: float | Signal = 0.0  # share of the light that dirt on the lens takes, 0 to 1
    air_temperature: float | Signal = 20.0  # degrees C; a thermal camera sees fog and rain by it
    air_humidity: float | Signal = 0.5  # relative, 0 to 1; damp air hides distant heat
    sky_temperature: float | Signal = 0.0  # degrees C; what shiny things show a thermal camera
    extra: Mapping[str, ArrayLike | Signal] = field(default_factory=dict)

    def sample(self, t: np.ndarray, seed: int) -> Mapping[str, np.ndarray]:
        """Every quantity on the time grid, evaluated when a stage first asks for it.

        One environment can then serve sensors that run at different rates: a GNSS receiver at
        5 Hz never has to evaluate the vibration that the IMU beside it feels.
        """
        return self._evaluate(
            t, lambda name, value: value.sample(t, stream(seed, "environment", name))
        )

    def step(self, t: np.ndarray, memory: Memory) -> Mapping[str, np.ndarray]:
        """The same for the next piece of a live run. The values may differ from step to step."""

        def go_on(name: str, value: Signal) -> np.ndarray:
            if not hasattr(value, "step"):
                raise TypeError(
                    f"{name}: {type(value).__name__} needs a step(t, memory) method to be used "
                    "with a live sensor"
                )
            return value.step(t, memory.part(name, type(value).__name__))

        return self._evaluate(t, go_on)

    def _evaluate(
        self, t: np.ndarray, draw: Callable[[str, Signal], np.ndarray]
    ) -> Mapping[str, np.ndarray]:
        vectors = "vibration", "angular_vibration", "magnetic_disturbance", "spoofing", "wind"
        axes = dict.fromkeys((*vectors, "sun_direction"), 3)
        values = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "extra"}
        if clash := values.keys() & self.extra.keys():
            raise ValueError(f"extra cannot redefine {sorted(clash)}")
        values = {**values, **self.extra}

        def evaluate(name: str) -> np.ndarray:
            value = values[name]
            if hasattr(value, "sample"):
                value = draw(name, value)
                if len(value) != len(t):
                    raise ValueError(f"{name} has {len(value)} rows, expected {len(t)}")
                if name in axes and value.ndim == 1:
                    value = np.repeat(value[:, None], 3, axis=1)
            else:
                value = np.asarray(value, dtype=float)
                shape = (len(t), axes[name]) if name in axes else (len(t), *value.shape)
                value = np.broadcast_to(value, shape)
            if name == "sky_mask" and np.max(value) > np.pi / 2 + 1e-9:
                raise ValueError("sky_mask is an angle in radians; multiply degrees by units.DEG")
            if name == "snow_wetness" and not 0 <= np.min(value) <= np.max(value) <= 1:
                raise ValueError("snow_wetness must be from 0 to 1")
            return value

        return _Lazy(values, evaluate)


class _Lazy(Mapping[str, np.ndarray]):
    """A mapping that works out each value once, when it is first needed."""

    def __init__(self, names: Mapping[str, object], evaluate: Callable[[str], np.ndarray]):
        self._names, self._evaluate = names, evaluate
        self._done: dict[str, np.ndarray] = {}

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self._done:
            self._done[name] = self._evaluate(name)
        return self._done[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)
