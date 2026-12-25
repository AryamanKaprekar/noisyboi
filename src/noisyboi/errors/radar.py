"""Errors that only radars have.

Stages in the ``echo`` channel see one row per echo with six columns: range in m, azimuth and
elevation in rad, speed away from the radar in m/s, strength, and noise. An echo is detected if
its strength is above its noise, which is 1 in good conditions. After that, the radar merges the
echoes that it can't tell apart into detections, and the other channels have one row for each.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike

from ..core.echoes import (
    AZIMUTH,
    ELEVATION,
    NOISE,
    RANGE,
    SPEED,
    STRENGTH,
    EchoContext,
    Echoes,
    EchoSource,
)
from ..core.stage import Stage

_FOUR_PI = 4 * math.pi


def _from_db(x: ArrayLike) -> np.ndarray:
    return 10 ** (np.asarray(x, dtype=float) / 10)


def _scale(x: np.ndarray, column: int, factor: ArrayLike) -> np.ndarray:
    y = x.copy()
    y[:, column] = y[:, column] * factor
    return y


def _rising(name: str, x: ArrayLike, size: int) -> None:
    x = np.atleast_1d(x)
    if len(x) != size or np.any(np.diff(x) <= 0):
        raise ValueError(f"{name} must rise, with one value for each of the others")


# --- echo: ghost objects ---


@dataclass(frozen=True)
class MirrorGhosts(EchoSource):
    """Ghost objects by way of the ``walls`` that you pass in, such as guardrails and houses.

    There are three for each object and wall. Two are half-way between the true distance and that
    of the mirror image: one in the direction of the object and one in that of its image. The third
    is the image itself, and weaker. ``loss`` is added for each bounce off a wall.
    """

    group = "environment"
    units = {"loss": "dB"}
    loss: float = 0.0

    def more(self, x: np.ndarray, ctx: EchoContext) -> Echoes | None:
        real = np.flatnonzero((ctx.cause == "object") & (x[:, STRENGTH] > ctx.weakest))
        found = []
        for wall in ctx.walls:
            place = ctx.points[ctx.source[real]]
            image, seen = wall.mirror(place)
            kept, place, image = real[seen], place[seen], image[seen]
            if not len(kept):
                continue
            direct, far = np.linalg.norm(place, axis=1), np.linalg.norm(image, axis=1)
            toward = image / far[:, None]
            motion = wall.mirror_direction(ctx.velocities[ctx.source[kept]])
            fast = np.sum(toward * (motion - ctx.velocity), axis=1)
            azimuth = np.arctan2(image[:, 1], image[:, 0])
            elevation = np.arcsin(toward[:, 2])
            slow = x[kept, SPEED]
            share = wall.mirrored * _from_db(-self.loss)
            half = x[kept, STRENGTH] * (direct / far) ** 2 * share
            full = x[kept, STRENGTH] * (direct / far) ** 4 * share**2
            middle, mean = (direct + far) / 2, (slow + fast) / 2
            noise = x[kept, NOISE]
            for row in (
                (middle, x[kept, AZIMUTH], x[kept, ELEVATION], mean, half, noise),
                (middle, azimuth, elevation, mean, half, noise),
                (far, azimuth, elevation, fast, full, noise),
            ):
                found.append((np.column_stack(row), kept))
        if not found:
            return None
        rows, source = (np.concatenate(part) for part in zip(*found, strict=True))
        return Echoes(rows, source)


@dataclass(frozen=True)
class DoubleBounce(EchoSource):
    """A ghost at twice the distance and speed, from an echo that bounces off your own vehicle.

    ``vehicle_rcs`` is the radar cross-section of the vehicle around the radar.
    """

    group = "environment"
    units = {"vehicle_rcs": "dBsm"}
    vehicle_rcs: float

    def more(self, x: np.ndarray, ctx: EchoContext) -> Echoes | None:
        rcs = x[:, STRENGTH] * ctx.rated_signal * x[:, RANGE] ** 4
        share = rcs * _from_db(self.vehicle_rcs) / (_FOUR_PI**2 * x[:, RANGE] ** 4)
        strength = x[:, STRENGTH] * share
        kept = np.flatnonzero((ctx.cause == "object") & (strength > ctx.weakest))
        rows = x[kept]
        rows[:, [RANGE, SPEED]] *= 2
        rows[:, STRENGTH] = strength[kept]
        return Echoes(rows, kept)


@dataclass(frozen=True)
class Underbody(EchoSource):
    """Echoes that bounce between a vehicle and the road, so that it seems longer than it is.

    They have the direction and speed of the vehicle, and lie on average ``extra`` behind it.
    ``loss`` is how much weaker they are. Only things that move count as vehicles.
    """

    group = "environment"
    units = {"loss": "dB", "extra": "m", "slowest": "m/s"}
    loss: float
    extra: float
    slowest: float = 1.0

    def more(self, x: np.ndarray, ctx: EchoContext) -> Echoes | None:
        moving = np.linalg.norm(ctx.velocities, axis=1) > self.slowest
        strength = x[:, STRENGTH] * _from_db(-self.loss)
        kept = np.flatnonzero((ctx.cause == "object") & moving[ctx.source] & (strength > 0))
        rows = x[kept]
        rows[:, STRENGTH] = strength[kept]
        rows[:, RANGE] += self.extra * ctx.point_rng().standard_exponential(len(kept))
        return Echoes(rows, kept)


# --- echo: false detections without an object ---


def _noise_echoes(
    rng: np.random.Generator,
    n: int,
    ctx: EchoContext,
    reach: float,
    speed: ArrayLike,
    rcs: float = -math.inf,
    rcs_spread: float = 0.0,
    faintest: float = 1.5,
    highest: float | None = None,
) -> np.ndarray:
    """Echoes at random places in view, at least ``faintest`` times as strong as the noise.

    They lie up to ``highest`` above and below the middle, by default anywhere in the beam.
    """
    side = math.sin(min(ctx.view, math.pi / 2))
    azimuth = np.arcsin(rng.uniform(-side, side, n))
    if ctx.view > math.pi / 2:
        azimuth = rng.uniform(-ctx.view, ctx.view, n)
    highest = ctx.beam_height / 2 if highest is None else highest
    elevation = highest * rng.uniform(-1, 1, n)
    distance = np.maximum(reach * rng.random(n), ctx.cell[0])
    strength = faintest + rng.standard_exponential(n)
    size = _from_db(rcs + rcs_spread * rng.standard_normal(n))
    strength = np.maximum(strength, size / distance**4 / ctx.rated_signal)
    rows = (distance, azimuth, elevation, np.broadcast_to(speed, n), strength, np.ones(n))
    return np.column_stack(rows)


@dataclass(frozen=True)
class FalseAlarms(EchoSource):
    """Detections that are only noise: ``count`` for each scan on average, anywhere in view.

    Their speeds are spread over ``speeds``, from the lowest to the highest. ``rcs`` is what they
    typically look like, and ``rcs_spread`` how much they differ. None is weaker than ``faintest``,
    where 1 is just detected.
    """

    cause = "noise"
    group = "intrinsic"
    units = {
        "count": "1",
        "speeds": "m/s",
        "rcs": "dBsm",
        "rcs_spread": "dB",
        "faintest": "1",
    }
    count: float
    speeds: Sequence[float] = (0.0, 0.0)
    rcs: float = -math.inf
    rcs_spread: float = 8.0  # assumed
    faintest: float = 1.5

    def more(self, x: np.ndarray, ctx: EchoContext) -> Echoes | None:
        rng = ctx.point_rng()
        n = rng.poisson(self.count)
        speed, look = rng.uniform(*self.speeds, n), (self.rcs, self.rcs_spread, self.faintest)
        rows = _noise_echoes(rng, n, ctx, ctx.reach, speed, *look)
        return Echoes(rows, np.full(n, -1))


@dataclass(frozen=True)
class RoadClutter(EchoSource):
    """Detections of the ground: drain covers, joints and small things that no simulator has.

    There are ``count`` for each scan on average, within ``reach``. They stand still, so
    they appear with your own speed. ``rcs`` is their typical radar cross-section, and
    ``rcs_spread`` how much they differ. None is weaker than ``faintest``, where 1 is just detected.
    """

    cause = "clutter"
    group = "environment"
    units = {
        "count": "1",
        "reach": "m",
        "rcs": "dBsm",
        "rcs_spread": "dB",
        "faintest": "1",
    }
    count: float
    reach: float
    rcs: float = -math.inf
    rcs_spread: float = 8.0  # assumed
    faintest: float = 1.5

    def more(self, x: np.ndarray, ctx: EchoContext) -> Echoes | None:
        rng = ctx.point_rng()
        n = rng.poisson(self.count)
        reach, look = min(self.reach, ctx.reach), (self.rcs, self.rcs_spread, self.faintest)
        rows = _noise_echoes(rng, n, ctx, reach, 0.0, *look, highest=ctx.cell[2])
        flat = np.cos(rows[:, ELEVATION])
        toward = np.column_stack(
            [flat * np.cos(rows[:, AZIMUTH]), flat * np.sin(rows[:, AZIMUTH]), rows[:, ELEVATION]]
        )
        rows[:, SPEED] = -toward @ ctx.velocity
        return Echoes(rows, np.full(n, -1))


# --- echo: how strong the echoes are ---


@dataclass(frozen=True)
class Antenna(Stage):
    """The radar sees less to the sides. ``loss`` lists the loss at each of the ``angles``.

    The loss is for the way there and back. It is the same left and right, and beyond the last
    angle nothing is seen. ``height`` is the angle between the directions above and below
    in which half of the power is left, there and back.
    """

    group = "intrinsic"
    units = {"angles": "rad", "loss": "dB", "height": "rad"}
    angles: ArrayLike
    loss: ArrayLike
    height: float

    def __post_init__(self):
        _rising("angles", self.angles, len(np.atleast_1d(self.loss)))

    def apply(self, x: np.ndarray, ctx: EchoContext) -> np.ndarray:
        side = np.abs(x[:, AZIMUTH])
        loss = np.interp(side, np.atleast_1d(self.angles), np.atleast_1d(self.loss))
        loss = loss + 3 * (x[:, ELEVATION] / (self.height / 2)) ** 2
        seen = side <= np.max(self.angles) + 1e-9
        return _scale(x, STRENGTH, np.where(seen, _from_db(-loss), 0))


@dataclass(frozen=True)
class GroundBounce(Stage):
    """The echo also travels by way of the ground, and the paths add up or cancel.

    This makes an object fade in and out with distance. ``mirrored`` is the share of the
    amplitude that the ground reflects. It needs the ``height`` of the radar above the ground.
    """

    group = "environment"
    units = {"mirrored": "1"}
    mirrored: float

    def apply(self, x: np.ndarray, ctx: EchoContext) -> np.ndarray:
        if ctx.height is None:
            return x
        above = np.maximum(ctx.height + x[:, RANGE] * np.sin(x[:, ELEVATION]), 0)
        longer = 2 * ctx.height * above / x[:, RANGE]
        phase = 2 * np.pi / ctx.wavelength * longer
        return _scale(x, STRENGTH, np.abs(1 - self.mirrored * np.exp(1j * phase)) ** 4)


@dataclass(frozen=True)
class _Falling(EchoSource):
    """Drops or flakes weaken echoes, raise the noise nearby, and are sometimes detected.

    The loss is ``loss * rate**loss_power`` in dB/km each way, with the rate in mm/h. Each cubic
    metre of air has a radar cross-section of ``echo * rate**echo_power`` in m^2. ``leak`` is the
    share of the directions in which this passes for an object, where it is above the noise and
    closer than ``furthest``. ``faintest`` is the strength of the weakest of these, where 1 is
    just detected. They drift with ``Environment.wind``.
    """

    group = "environment"
    units = {
        "loss": "1",
        "loss_power": "1",
        "echo": "1",
        "echo_power": "1",
        "leak": "1",
        "furthest": "m",
        "faintest": "1",
    }
    condition: ClassVar[str]
    loss: float
    loss_power: float
    echo: float
    echo_power: float
    leak: float
    furthest: float = 100.0
    faintest: float = 1.5

    def _loss(self, rate: ArrayLike, ctx: EchoContext) -> np.ndarray:
        """In dB/km each way, for one rate or one for each echo."""
        return self.loss * rate**self.loss_power

    def _clutter(self, distance: np.ndarray, rate: ArrayLike, ctx: EchoContext) -> np.ndarray:
        deep, wide, high = ctx.cell
        volume = np.pi / 4 * wide * high * distance**2 * deep
        rcs = self.echo * rate**self.echo_power * volume
        fade = _from_db(-2 * self._loss(rate, ctx) * distance / 1e3)
        return rcs * fade / distance**4 / ctx.rated_signal

    def apply(self, x: np.ndarray, ctx: EchoContext) -> np.ndarray:
        rate = ctx.env[self.condition]
        fade = _from_db(-2 * self._loss(rate, ctx) * x[:, RANGE] / 1e3)
        y = _scale(x, STRENGTH, fade)
        y[:, NOISE] += self._clutter(x[:, RANGE], rate, ctx)
        return y

    def more(self, x: np.ndarray, ctx: EchoContext) -> Echoes | None:
        rate = float(np.mean(ctx.env[self.condition])) if len(x) else 0.0
        if rate <= 0:
            return None
        rng = ctx.point_rng()
        distance = np.arange(1, min(ctx.reach, self.furthest) / ctx.cell[0]) * ctx.cell[0]
        above = self._clutter(distance, rate, ctx)
        directions = 2 * ctx.view / ctx.cell[1]
        count = rng.poisson(self.leak * directions * above / (1 + above))
        distance, above = np.repeat(distance, count), np.repeat(above, count)
        rows = _noise_echoes(rng, len(distance), ctx, 1.0, 0.0, faintest=self.faintest)
        rows[:, RANGE] = distance
        rows[:, STRENGTH] *= 1 + above
        toward = ctx.velocity - np.mean(ctx.env["wind"], axis=0)
        rows[:, SPEED] = -np.cos(rows[:, AZIMUTH]) * toward[0]
        rows[:, SPEED] -= np.sin(rows[:, AZIMUTH]) * toward[1]
        return Echoes(rows, np.full(len(rows), -1))


@dataclass(frozen=True)
class RainEcho(_Falling):
    """Rain, following ``Environment.rain``. The settings are those of ``SnowEcho``."""

    cause = "rain"
    condition = "rain"


@dataclass(frozen=True)
class SnowEcho(_Falling):
    """Snow in the air, following ``Environment.snow`` in mm/h of melted water.

    It costs ``loss * rate**loss_power`` in dB/km each way, and each cubic metre has a radar
    cross-section of ``echo * rate**echo_power`` in m^2. ``leak`` is the share of the directions
    in which this passes for an object, where it is above the noise and closer than ``furthest``.

    This is for dry snow. ``wet_loss`` and ``wet_loss_power`` hold for snow that melts as it falls,
    with ``Environment.snow_wetness`` between the two. It weakens echoes more than rain does.
    """

    cause = "snow"
    condition = "snow"
    units = {**_Falling.units, "wet_loss": "1", "wet_loss_power": "1"}
    wet_loss: float = 2.3  # assumed: twice that of rain; ITU's handbook gives up to 3.5 times
    wet_loss_power: float = 0.717

    def _loss(self, rate: ArrayLike, ctx: EchoContext) -> np.ndarray:
        wet = ctx.env["snow_wetness"]
        wet = np.mean(wet) if np.ndim(rate) == 0 else wet
        melting = self.wet_loss * rate**self.wet_loss_power
        return (1 - wet) * super()._loss(rate, ctx) + wet * melting


@dataclass(frozen=True)
class FogLoss(Stage):
    """Fog weakens echoes slightly. ``loss`` is in dB/km each way for 1 g of water per m^3.

    The amount of water follows from ``Environment.fog_visibility``: it is 1 g at a visibility of
    ``one_gram``, and grows with the power ``water_power`` of how much worse one sees. The defaults
    are for fog that forms over land at night; over the sea it is 54.5 m and 1.43.
    """

    group = "environment"
    units = {"loss": "1", "one_gram": "m", "water_power": "1"}
    loss: float
    one_gram: float = 24.0
    water_power: float = 1.54

    def apply(self, x: np.ndarray, ctx: EchoContext) -> np.ndarray:
        water = (self.one_gram / ctx.env["fog_visibility"]) ** self.water_power  # g/m^3
        return _scale(x, STRENGTH, _from_db(-2 * self.loss * water * x[:, RANGE] / 1e3))


@dataclass(frozen=True)
class WetCover(Stage):
    """Water or wet snow on the cover, following ``Environment.cover_water``.

    ``loss`` lists the loss each way at each ``thickness`` of the film.
    """

    group = "environment"
    units = {"thickness": "m", "loss": "dB"}
    thickness: ArrayLike
    loss: ArrayLike

    def __post_init__(self):
        _rising("thickness", self.thickness, len(np.atleast_1d(self.loss)))

    def apply(self, x: np.ndarray, ctx: EchoContext) -> np.ndarray:
        thickness, loss = np.atleast_1d(self.thickness), np.atleast_1d(self.loss)
        film = ctx.env["cover_water"]
        slope = (loss[-1] - loss[-2]) / (thickness[-1] - thickness[-2])
        beyond = np.maximum(film - thickness[-1], 0) * slope
        return _scale(x, STRENGTH, _from_db(-2 * (np.interp(film, thickness, loss) + beyond)))


@dataclass(frozen=True)
class PowerDrift(Stage):
    """Echoes get weaker as the radar heats up, by ``coefficient`` for the way there and back."""

    group = "environment"
    units = {"coefficient": "dB/degC", "reference": "degC"}
    coefficient: float
    reference: float = 25.0

    def apply(self, x: np.ndarray, ctx: EchoContext) -> np.ndarray:
        warmer = ctx.env["temperature"] - self.reference
        return _scale(x, STRENGTH, _from_db(-self.coefficient * warmer))


@dataclass(frozen=True)
class RadarInterference(EchoSource):
    """Other radars raise the noise, by the share ``rise`` for each of
    ``Environment.other_radars``. Each also gives ``ghosts`` false detections per scan, with a
    strength from ``faintest`` on, where 1 is just detected."""

    cause = "interference"
    group = "environment"
    units = {"rise": "1", "ghosts": "1", "speeds": "m/s", "faintest": "1"}
    rise: float
    ghosts: float = 0.0
    speeds: Sequence[float] = (0.0, 0.0)
    faintest: float = 1.5

    def apply(self, x: np.ndarray, ctx: EchoContext) -> np.ndarray:
        y = x.copy()
        y[:, NOISE] += self.rise * ctx.env["other_radars"]
        return y

    def more(self, x: np.ndarray, ctx: EchoContext) -> Echoes | None:
        rng = ctx.point_rng()
        others = float(np.mean(ctx.env["other_radars"])) if len(x) else 0.0
        n = rng.poisson(self.ghosts * others)
        speed = rng.uniform(*self.speeds, n)
        rows = _noise_echoes(rng, n, ctx, ctx.reach, speed, faintest=self.faintest)
        rows[:, STRENGTH] *= 1 + self.rise * others
        return Echoes(rows, np.full(n, -1))


# --- range, angles and speed ---


@dataclass(frozen=True)
class AngleNoise(Stage):
    """Noise of the azimuth, which grows to the sides, and of the elevation.

    ``sigma`` lists the noise of a strong echo at each of the ``angles`` from straight ahead.
    ``weak`` is added (as a root of squares) for one that is barely detected, and falls with
    the square root of the strength; it grows to the sides in the same proportion.
    ``elevation`` and ``weak_elevation`` are the same for the elevation, in every direction.

    A radar with few antennas also takes a wrong peak for the direction at times. This happens to
    a ``stray`` share of the detections, which are off by about ``stray_size`` in both angles, up
    to the ``edge`` of the view. Their distance and speed stay right.
    """

    group = "intrinsic"
    units = {
        "angles": "rad",
        "sigma": "rad",
        "weak": "rad",
        "elevation": "rad",
        "weak_elevation": "rad",
        "stray": "1",
        "stray_size": "rad",
        "edge": "rad",
    }
    angles: ArrayLike
    sigma: ArrayLike
    weak: float = 0.0
    elevation: float = 0.0
    weak_elevation: float = 0.0
    stray: float = 0.0
    stray_size: float = 0.5
    edge: float = math.pi / 2

    def __post_init__(self):
        _rising("angles", self.angles, len(np.atleast_1d(self.sigma)))

    def apply(self, x: np.ndarray, ctx: EchoContext) -> np.ndarray:
        strength = np.maximum(ctx.signal, 1)
        sigma = np.atleast_1d(self.sigma)
        side = np.interp(np.abs(x[:, 0]), np.atleast_1d(self.angles), sigma)
        wide = side / sigma[0] if sigma[0] else 1.0
        azimuth = np.hypot(side, self.weak * wide / np.sqrt(strength))
        up = np.hypot(self.elevation, self.weak_elevation / np.sqrt(strength))
        rng = ctx.point_rng()
        y = x + np.column_stack([azimuth, up]) * rng.standard_normal(x.shape)
        if self.stray == 0:
            return y
        lost = rng.random(len(x)) < self.stray
        wrong = x + self.stray_size * rng.standard_normal(x.shape)
        return np.where(lost[:, None], np.clip(wrong, -self.edge, self.edge), y)


@dataclass(frozen=True)
class CoverBend(Stage):
    """The cover or bumper bends the waves, by an amount that depends on the direction.

    It stays the same as long as the seed does. ``sigma`` is its size, in azimuth and elevation.
    One ripple is between the two angles of ``ripple`` wide.
    """

    group = "intrinsic"
    units = {"sigma": "rad", "ripple": "rad"}
    sigma: ArrayLike
    ripple: Sequence[float] = (math.pi / 4, math.pi)

    def __post_init__(self):
        if len(self.ripple) != 2 or not 0 < self.ripple[0] <= self.ripple[1]:
            raise ValueError("ripple must be the narrowest and the widest, above 0")

    def apply(self, x: np.ndarray, ctx: EchoContext) -> np.ndarray:
        waves = 4
        narrow, wide = self.ripple
        around = ctx.rng.uniform(2 * np.pi / wide, 2 * np.pi / narrow, (waves, 2))
        phase = ctx.rng.uniform(0, 2 * np.pi, (waves, 2))
        bend = np.sin(x[:, :1, None] * around + phase).sum(axis=1) * math.sqrt(2 / waves)
        return x + np.broadcast_to(self.sigma, 2) * bend


@dataclass(frozen=True)
class SpeedFolding(Stage):
    """Speeds beyond what the radar can tell apart show up as wrong ones.

    It measures speeds from ``lowest`` to ``lowest + span``, and one outside is off by a multiple
    of ``span``. Radars that change their pulses resolve most of these. ``chance`` is the share
    of all detections that end up one ``span`` off even so; leave it out for a radar that
    resolves none.
    """

    group = "system"
    units = {"lowest": "x", "span": "x", "chance": "1"}
    lowest: float
    span: float
    chance: float | None = None

    def apply(self, x: np.ndarray, ctx: EchoContext) -> np.ndarray:
        if self.chance is None:
            return self.lowest + (x - self.lowest) % self.span
        rng = ctx.point_rng()
        wrong = rng.random(x.shape) < self.chance
        return x + wrong * self.span * rng.choice([-1, 1], x.shape)


@dataclass(frozen=True)
class DopplerShift(Stage):
    """Things that come closer read too near, and ones that move away too far.

    This affects radars that send slow sweeps, such as spinning ones. ``delay`` is the error
    for each m/s of speed.
    """

    group = "intrinsic"
    units = {"delay": "s"}
    delay: float

    def apply(self, x: np.ndarray, ctx: EchoContext) -> np.ndarray:
        return x + self.delay * np.nan_to_num(ctx.speed)[:, None]
