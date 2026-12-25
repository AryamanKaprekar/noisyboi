"""Errors that only LiDARs have.

Stages in the ``echo`` channel see one row per laser pulse with three columns: the range of the
strongest return in m (NaN if there is none), its strength, and its speed away from the sensor in
m/s (NaN unless the LiDAR is 4D). A strength of 1 is the weakest that the sensor detects.

If beams can have several returns, these three columns repeat for each. The first three start as
the surface that you passed in ``points``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.special import ndtri

from ..core.scan import ScanContext
from ..core.stage import Stage


def _weaken(x: np.ndarray, factor: ArrayLike) -> np.ndarray:
    """Weaken all returns by one factor, one for each beam, or one for each return."""
    factor = np.asarray(factor)
    y = x.copy()
    y[:, 1::3] *= factor[:, None] if factor.ndim == 1 else factor
    return y


def _fade(x: np.ndarray, loss: ArrayLike) -> np.ndarray:
    """Weaken by a loss in dB/km, on the way there and back."""
    distance = np.nan_to_num(x[:, 0::3])
    return _weaken(x, 10 ** (-np.asarray(loss).reshape(-1, 1) * 2 * distance / 1e4))


def _add_return(
    x: np.ndarray,
    where: np.ndarray,
    distance: np.ndarray,
    strength: np.ndarray,
    speed: ArrayLike,
    before: np.ndarray | None = None,
) -> np.ndarray:
    """Replace the weakest return by a false one that is stronger.

    ``before`` is the distance of the surface that blocks anything behind it, if one does.
    """
    row = np.arange(len(x))
    weakest = 3 * np.argmin(x[:, 1::3], axis=1)
    wins = where & ~(strength <= x[row, weakest + 1])
    if before is not None:
        wins &= ~(distance >= before)
    speed = np.where(np.isnan(x[:, 2]), np.nan, speed)
    y, row = x.copy(), row[wins]
    for k, value in enumerate((distance, strength, speed)):
        y[row, weakest[wins] + k] = np.broadcast_to(value, len(x))[wins]
    return y


def _strength(rng: np.random.Generator, n: int, tail: float) -> np.ndarray:
    """Strength of false returns. Most are barely detected and a few are strong.

    With a ``tail`` of 1, one in ten is ten times as strong as the weakest; with 2, a hundred times.
    """
    return (1 / (1 - rng.random(n))) ** tail


# --- echo: how strong the return is, and whether something else returns instead ---


@dataclass(frozen=True)
class LaserPower(Stage):
    """The laser gets weaker as it heats up, by a fraction per degree C."""

    group = "environment"
    units = {"coefficient": "1/degC", "reference": "degC"}
    coefficient: float
    reference: float = 25.0

    def apply(self, x: np.ndarray, ctx: ScanContext) -> np.ndarray:
        change = self.coefficient * (ctx.env["temperature"] - self.reference)
        return _weaken(x, np.maximum(1 - change, 0))


@dataclass(frozen=True)
class WetSurfaces(Stage):
    """Water makes surfaces darker. ``loss`` is the share of the return lost when soaked.

    It follows ``Environment.wetness``. ``puddles`` is the share of soaked ground under a film of
    water, which acts as a mirror: the beam glances off, and only 1 - ``puddle_loss`` returns.
    Surfaces that the beam hits at an incidence above ``glancing`` count as ground, so this needs
    the incidence. ``puddle_size`` is the distance from one puddle to the next, from the smallest
    to the largest. They stay in place for a sensor that stands still, as long as the seed is the
    same.
    """

    group = "environment"
    units = {
        "loss": "1",
        "puddles": "1",
        "puddle_loss": "1",
        "glancing": "rad",
        "puddle_size": "m",
    }
    loss: float
    puddles: float = 0.0
    puddle_loss: float = 0.95
    glancing: float = math.radians(60)
    puddle_size: Sequence[float] = (0.7, 3.0)

    def __post_init__(self):
        if len(self.puddle_size) != 2 or not 0 < self.puddle_size[0] <= self.puddle_size[1]:
            raise ValueError("puddle_size must be the smallest and the largest, above 0")

    def apply(self, x: np.ndarray, ctx: ScanContext) -> np.ndarray:
        left = 1 - self.loss * ctx.env["wetness"]
        if self.puddles:
            waves = 8
            toward = ctx.rng.standard_normal((waves, 3))
            toward *= 2 * np.pi / np.linalg.norm(toward, axis=1, keepdims=True)
            toward /= ctx.rng.uniform(*self.puddle_size, (waves, 1))  # wavelengths
            phase = ctx.rng.uniform(0, 2 * np.pi, waves)
            place = ctx.direction * np.nan_to_num(ctx.distance)[:, None]
            depth = np.zeros(len(x))
            for wave, p in zip(toward, phase, strict=True):
                depth += np.sin(place @ wave + p) * math.sqrt(2 / waves)
            wet = depth < ndtri(self.puddles * ctx.env["wetness"])
            left = np.where(wet & (ctx.incidence > self.glancing), 1 - self.puddle_loss, left)
        return _weaken(x, left)


@dataclass(frozen=True)
class WindowDirt(Stage):
    """Dirt, water or ice on the window blocks part of the light on its way out and back.

    ``Environment.window_dirt`` is the average share blocked. The dirt is patchy, by
    ``patchiness``, with up to ``patches`` around the sensor. They stay in place as long as the
    seed is the same.
    """

    group = "environment"
    units = {"patchiness": "1", "patches": "1"}
    patchiness: float = 1.0
    patches: int = 8

    def __post_init__(self):
        if self.patches < 1 or self.patches != int(self.patches):
            raise ValueError("patches must be a whole number from 1")

    def apply(self, x: np.ndarray, ctx: ScanContext) -> np.ndarray:
        dirt = ctx.env["window_dirt"]
        azimuth = np.arctan2(ctx.direction[:, 1], ctx.direction[:, 0])
        waves, tall = 8, 0.75 * self.patches
        around = ctx.rng.integers(1, int(self.patches) + 1, waves)  # patches per turn
        upward = ctx.rng.uniform(-tall, tall, waves)
        phase = ctx.rng.uniform(0, 2 * np.pi, waves)
        patches = np.zeros(len(x))
        for k, m, p in zip(around, upward, phase, strict=True):
            patches += np.sin(k * azimuth + m * ctx.direction[:, 2] + p) * math.sqrt(2 / waves)
        blocked = np.clip(dirt + 2 * dirt * (1 - dirt) * self.patchiness * patches, 0, 1)
        return _weaken(x, (1 - blocked) ** 2)


@dataclass(frozen=True)
class _Precipitation(Stage):
    """Drops or flakes weaken the return, and some give a false one close to the sensor.

    The loss is ``loss * rate**loss_power`` in dB/km each way, with the rate in mm/h.
    ``chance`` is how likely a pulse with nothing in its way is to return from a drop, at
    ``rate``; it grows in proportion. These returns start at ``nearest`` and are ``spread``
    further away on average. ``tail`` is how strong they get: 0 for all barely detected. With 1,
    one in ten is over 10 times as strong, and with 2 over 100 times. ``fall_speed`` and
    ``Environment.wind`` only matter to a 4D LiDAR.
    """

    group = "environment"
    units = {
        "loss": "1",
        "loss_power": "1",
        "chance": "1",
        "rate": "1",
        "nearest": "m",
        "spread": "m",
        "fall_speed": "m/s",
        "tail": "1",
    }
    condition: ClassVar[str]
    loss: float
    loss_power: float
    chance: float
    rate: float
    nearest: float
    spread: float
    fall_speed: float
    tail: float = 1.0

    def _loss(self, rate: np.ndarray, ctx: ScanContext) -> np.ndarray:
        """In dB/km each way."""
        return self.loss * rate**self.loss_power

    def apply(self, x: np.ndarray, ctx: ScanContext) -> np.ndarray:
        rate, rng, n = ctx.env[self.condition], ctx.point_rng(), len(x)
        x = _fade(x, self._loss(rate, ctx))
        where = rng.random(n) < self.chance * rate / self.rate
        distance = self.nearest + self.spread * rng.standard_exponential(n)
        speed = ctx.air_speed - self.fall_speed * ctx.direction[:, 2]
        strength = _strength(rng, n, self.tail)
        return _add_return(x, where, distance, strength, speed, before=ctx.distance)


@dataclass(frozen=True)
class Rain(_Precipitation):
    """Raindrops, following ``Environment.rain``. The settings are those of ``Snow``."""

    condition = "rain"


@dataclass(frozen=True)
class Snow(_Precipitation):
    """Snowflakes, following ``Environment.snow``, in mm/h of melted water.

    They cost ``loss * rate**loss_power`` in dB/km each way. A pulse with nothing in its way
    returns from a flake with a probability of ``chance`` at ``rate``, growing in proportion.
    These returns start at ``nearest`` and are on average ``spread`` further away. ``tail`` is how
    strong they get: 0 for all barely detected. With 1, one in ten is over 10 times as strong.

    This is for dry snow. ``wet_loss`` and ``wet_loss_power`` hold for snow that melts as it falls,
    with ``Environment.snow_wetness`` between the two. By default they follow ITU-R P.1814-0.
    """

    condition = "snow"
    units = {**_Precipitation.units, "wet_loss": "1", "wet_loss_power": "1"}
    wet_loss: float = 3.88
    wet_loss_power: float = 0.72

    def _loss(self, rate: np.ndarray, ctx: ScanContext) -> np.ndarray:
        wet = ctx.env["snow_wetness"]
        melting = self.wet_loss * rate**self.wet_loss_power
        return (1 - wet) * super()._loss(rate, ctx) + wet * melting


@dataclass(frozen=True)
class _Haze(Stage):
    """Particles too small to see one by one weaken the return and glow close to the sensor.

    The loss follows from the visibility V as 3/V per metre, and the glow as ``backscatter``/V.
    ``pulse`` is the length of the light pulse divided by two. The receiver starts to see its own
    beam at a distance of ``sees_from`` and sees all of it from ``sees_fully``. ``scatter`` is
    how much the distance of the glow varies, as a fraction.
    ``kept`` is the share of the glow that counts, as sensors tone down close returns, and
    ``patchiness`` how much it varies from beam to beam (the sigma of its logarithm).
    """

    group = "environment"
    units = {
        "backscatter": "1",
        "pulse": "m",
        "sees_from": "m",
        "sees_fully": "m",
        "scatter": "1",
        "kept": "1",
        "patchiness": "1",
    }
    condition: ClassVar[str]
    backscatter: float
    pulse: float
    sees_from: float
    sees_fully: float
    scatter: float = 0.2
    kept: float = 1.0
    patchiness: float = 0.0

    def __post_init__(self):
        if not 0 < self.sees_from < self.sees_fully:
            raise ValueError("sees_fully must be above sees_from, and sees_from above 0")

    def apply(self, x: np.ndarray, ctx: ScanContext) -> np.ndarray:
        visibility, rng, n = ctx.env[self.condition], ctx.point_rng(), len(x)
        if np.any(visibility <= 0):
            raise ValueError(f"{self.condition} must be above 0 m")
        loss = 3 / visibility
        x = _weaken(x, np.exp(-2 * loss[:, None] * np.nan_to_num(x[:, 0::3])))
        # The glow, (r - near) / r^2 * exp(-2 loss r), peaks where its slope is zero.
        near = self.sees_from
        b = 1 - 2 * loss * near
        peak = 4 * near / (b + np.sqrt(b**2 + 16 * loss * near))
        peak = np.minimum(peak, self.sees_fully)
        seen = (peak - near) / (self.sees_fully - near)
        # A volume returns pi * backscatter * depth as much as a white surface would.
        glow = np.pi * self.backscatter / visibility * self.pulse * seen / peak**2
        strength = self.kept * glow * np.exp(-2 * loss * peak) / ctx.rated_signal
        distance = peak * np.exp(self.scatter * rng.standard_normal(n))
        strength = strength * np.exp(self.patchiness * rng.standard_normal(n))
        everywhere = np.ones(n, dtype=bool)
        return _add_return(x, everywhere, distance, strength, ctx.air_speed, before=ctx.distance)


@dataclass(frozen=True)
class Fog(_Haze):
    """Fog, following ``Environment.fog_visibility``. The settings are those of ``Dust``."""

    condition = "fog_visibility"


@dataclass(frozen=True)
class Dust(_Haze):
    """Dust or smoke, following ``Environment.dust_visibility``.

    Visibility V costs 3/V per metre each way, and ``backscatter``/V per metre and steradian
    returns to the sensor. ``pulse`` is half the length of the light pulse. The receiver starts
    to see its own beam at ``sees_from`` and sees all of it at ``sees_fully``. ``scatter`` is how
    much the distance of these returns varies, as a fraction. ``kept`` is the share of this light
    that counts, as sensors tone down close returns, and ``patchiness`` how much it varies from
    beam to beam (the sigma of its logarithm).
    """

    condition = "dust_visibility"


@dataclass(frozen=True)
class SunGlare(Stage):
    """False returns at random distances from beams that point at the sun.

    They appear within ``angle`` of ``Environment.sun_direction`` once ``Environment.sunlight``
    is above ``threshold``. ``chance`` is their probability, and ``reach`` the largest distance.
    ``tail`` is how strong they get, as for ``Snow``.
    """

    group = "environment"
    units = {"angle": "rad", "threshold": "1", "chance": "1", "reach": "m", "tail": "1"}
    angle: float
    threshold: float
    chance: float
    reach: float
    tail: float = 1.0

    def apply(self, x: np.ndarray, ctx: ScanContext) -> np.ndarray:
        rng, n = ctx.point_rng(), len(x)
        sun = ctx.env["sun_direction"]
        length = np.linalg.norm(sun, axis=1)
        if np.any(length == 0):
            raise ValueError("sun_direction must not be zero")
        facing = np.sum(sun * ctx.direction, axis=1) / length >= math.cos(self.angle)
        where = facing & (ctx.env["sunlight"] > self.threshold) & (rng.random(n) < self.chance)
        return _add_return(x, where, self.reach * rng.random(n), _strength(rng, n, self.tail), 0.0)


@dataclass(frozen=True)
class Interference(Stage):
    """False returns at random distances from the lasers of other LiDARs.

    ``chance`` is the share of pulses affected by each of ``Environment.other_lidars``, and
    ``reach`` the largest distance. ``tail`` is how strong they get, as for ``Snow``.
    """

    group = "environment"
    units = {"chance": "1", "reach": "m", "tail": "1"}
    chance: float
    reach: float
    tail: float = 1.0

    def apply(self, x: np.ndarray, ctx: ScanContext) -> np.ndarray:
        rng, n = ctx.point_rng(), len(x)
        where = rng.random(n) < self.chance * ctx.env["other_lidars"]
        return _add_return(x, where, self.reach * rng.random(n), _strength(rng, n, self.tail), 0.0)


@dataclass(frozen=True)
class Blooming(Stage):
    """Reflectors such as traffic signs spill light into nearby beams, which then see them too.

    It applies to surfaces with a reflectivity ``above`` 1; new traffic signs have 200 to
    2000. Beams within ``angle`` receive up to ``leak`` of the reflector's return, less towards the
    edge.
    """

    group = "environment"
    units = {"leak": "1", "angle": "rad", "above": "1"}
    leak: float
    angle: float
    above: float = 1.0

    def apply(self, x: np.ndarray, ctx: ScanContext) -> np.ndarray:
        bright = np.flatnonzero((ctx.reflectivity > self.above) & ~np.isnan(x[:, 0]))
        if not len(bright):
            return x
        tree = cKDTree(ctx.direction[bright])
        chord = 2 * math.sin(self.angle / 2)
        away, nearest = tree.query(ctx.direction, distance_upper_bound=chord)
        near = np.isfinite(away) & ~(ctx.reflectivity > self.above)
        source = bright[np.where(near, nearest, 0)]
        strength = x[source, 1] * self.leak * (1 - np.where(near, away, 0) / chord)
        return _add_return(x, near, x[source, 0], strength, x[source, 2])


@dataclass(frozen=True)
class Detection(Stage):
    """Returns that are too weak are missed. Put it last in ``echo``.

    The limit, a strength of 1, varies by ``spread`` from pulse to pulse, and rises by
    ``sunlight`` (a fraction) in full sun. Some lasers see darker surfaces than others: ``lasers``
    is the sigma of the logarithm of the limit between them, which stays the same for a seed.
    """

    group = "intrinsic"
    units = {"spread": "1", "sunlight": "1", "lasers": "1"}
    spread: float = 0.0
    sunlight: float = 0.0
    lasers: float = 0.0

    def apply(self, x: np.ndarray, ctx: ScanContext) -> np.ndarray:
        noise = 1 + self.spread * ctx.point_rng().standard_normal(x[:, 1::3].shape)
        limit = 1 + self.sunlight * ctx.env["sunlight"]
        if self.lasers:
            limit = (
                limit * np.exp(self.lasers * ctx.rng.standard_normal(_count(ctx.ring)))[ctx.ring]
            )
        missed = x[:, 1::3] * noise < limit[:, None]
        y = x.copy()
        for k, nothing in enumerate((np.nan, 0, np.nan)):
            y[:, k::3][missed] = nothing
        return y


# --- range, angles, speed and intensity ---


@dataclass(frozen=True)
class EchoNoise(Stage):
    """Noise on each point, which grows as the return gets weaker.

    It is ``sigma`` for a strong return. ``weak`` is added (as a root of squares) for one that is
    barely detected, and falls with the square root of the strength. ``sunlit`` is added the same
    way in full sun. ``share`` and ``weak_share`` are like the first two, as fractions of the value.
    """

    group = "intrinsic"
    units = {"sigma": "x", "weak": "x", "sunlit": "x", "share": "1", "weak_share": "1"}
    sigma: ArrayLike
    weak: ArrayLike = 0.0
    sunlit: ArrayLike = 0.0
    share: float = 0.0
    weak_share: float = 0.0

    def apply(self, x: np.ndarray, ctx: ScanContext) -> np.ndarray:
        strength = np.maximum(ctx.signal, 1)[:, None]
        sun = np.asarray(self.sunlit) ** 2 * ctx.env["sunlight"][:, None]
        variance = np.asarray(self.sigma) ** 2 + np.asarray(self.weak) ** 2 / strength + sun
        if self.share or self.weak_share:
            variance = variance + x**2 * (self.share**2 + self.weak_share**2 / strength)
        return x + np.sqrt(variance) * ctx.point_rng().standard_normal(x.shape)


@dataclass(frozen=True)
class LaserOffset(Stage):
    """A constant error of each laser, left over from the factory calibration."""

    group = "intrinsic"
    units = {"sigma": "x"}
    sigma: ArrayLike

    def apply(self, x: np.ndarray, ctx: ScanContext) -> np.ndarray:
        lasers = ctx.rng.standard_normal((_count(ctx.ring), x.shape[1]))
        return x + np.asarray(self.sigma) * lasers[ctx.ring]


@dataclass(frozen=True)
class LaserDrift(Stage):
    """An error of each laser that wanders slowly, taking about ``period`` to come back."""

    group = "intrinsic"
    units = {"sigma": "x", "period": "s"}
    sigma: ArrayLike
    period: float

    def apply(self, x: np.ndarray, ctx: ScanContext) -> np.ndarray:
        # A sum of slow waves, so that separate scans of one run fit together.
        waves = 6
        draws = ctx.rng.random((_count(ctx.ring), x.shape[1], 2, waves))[ctx.ring]
        period = self.period * 3 ** (2 * draws[:, :, 0] - 1)
        angle = 2 * np.pi * (ctx.t[:, None, None] / period + draws[:, :, 1])
        return x + np.asarray(self.sigma) * np.sin(angle).sum(axis=2) * math.sqrt(2 / waves)


def _count(ring: np.ndarray) -> int:
    return int(ring.max(initial=-1)) + 1


@dataclass(frozen=True)
class StrengthBias(Stage):
    """Strong returns read shorter, by ``slope`` for each tenfold increase in strength."""

    group = "intrinsic"
    units = {"slope": "x"}
    slope: float

    def apply(self, x: np.ndarray, ctx: ScanContext) -> np.ndarray:
        return x - self.slope * np.log10(np.maximum(ctx.signal, 1))[:, None]


@dataclass(frozen=True)
class SlantError(Stage):
    """A beam that hits a surface at a slant covers a range of distances.

    ``beam`` is the angle by which the beam widens. ``bias`` and ``noise`` are fractions of the
    range of distances it covers: the first makes the reading short and the second random. It
    needs ``incidence``, and does nothing without it.
    """

    group = "environment"
    units = {"beam": "rad", "bias": "1", "noise": "1", "limit": "x"}
    beam: float
    bias: float
    noise: float
    limit: float = 1.0  # the covered range of distances never counts as more than this

    def apply(self, x: np.ndarray, ctx: ScanContext) -> np.ndarray:
        random = ctx.point_rng().standard_normal(len(x))
        slant = np.tan(np.minimum(np.nan_to_num(ctx.incidence), math.radians(89.9)))
        covered = np.minimum(self.beam * np.nan_to_num(x[:, 0]) * slant, self.limit)
        error = covered * (self.noise * random - self.bias)
        return x + np.where(ctx.hit, error, 0)[:, None]


def _split_beams(
    ctx: ScanContext, beam: float, closest: float, furthest: float, neighbors: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Beams that hit the edge of an object: their rows, the rows of the beam on the other side,
    and the share of light that lands there. The depth at the edge is ``closest`` to ``furthest``.
    Beams further apart than ``neighbors`` don't share an edge.
    """
    rng, n = ctx.point_rng(), len(ctx.distance)
    chance, share = rng.random(n), rng.random(n) / 2
    order = ctx.along_scan
    distance, ring = ctx.distance[order], ctx.ring[order]
    gap = np.diff(distance)
    gap[ring[1:] != ring[:-1]] = np.nan
    apart = np.linalg.norm(np.diff(ctx.direction[order], axis=0), axis=1)
    gap[apart > neighbors] = np.nan
    # An edge is a step much larger than the steps beside it, unlike a slanted wall.
    steps = np.abs(gap)
    beside = np.fmax(np.r_[0, steps[:-1]], np.r_[steps[1:], 0])
    edge = (steps > closest) & (steps < furthest) & (steps > 3 * np.nan_to_num(beside))
    # The edge is anywhere between two beams, so it falls in this one with this chance.
    within = np.minimum(beam / 2 / np.maximum(apart, 1e-9), 0.5)
    here, there = [], []
    for own, other, first in ((order[:-1], order[1:], 0), (order[1:], order[:-1], 0.5)):
        struck = edge & (chance[own] >= first) & (chance[own] < first + within)
        here.append(own[struck])
        there.append(other[struck])
    here, there = np.concatenate(here), np.concatenate(there)
    return here, there, share[here]


@dataclass(frozen=True)
class SplitBeams(Stage):
    """A beam that hits the edge of an object also returns from the background.

    It only matters to a LiDAR with several ``returns``, and where the two are more than ``merge``
    apart. ``beam`` is the angle by which the beam widens. Edges are found between beams up to
    ``neighbors`` apart, so raise it for a sensor with coarser steps. Put it first in ``echo``.
    """

    group = "environment"
    units = {"beam": "rad", "merge": "m", "neighbors": "rad"}
    beam: float
    merge: float
    neighbors: float = math.radians(2)

    def apply(self, x: np.ndarray, ctx: ScanContext) -> np.ndarray:
        if x.shape[1] == 3 or len(x) < 4:
            return x
        here, there, share = _split_beams(ctx, self.beam, self.merge, math.inf, self.neighbors)
        y = x.copy()
        y[here, 1] *= 1 - share
        found, distance, strength = np.zeros(len(x), bool), x[:, 0].copy(), np.zeros(len(x))
        speed = x[:, 2].copy()
        found[here], distance[here] = True, x[there, 0]
        strength[here], speed[here] = share * x[there, 1], x[there, 2]
        return _add_return(y, found, distance, strength, speed)


@dataclass(frozen=True)
class EdgePoints(Stage):
    """A beam that hits the edge of an object reads a distance between it and the background.

    This happens where the two are closer together than ``merge``; the sensor tells apart ones
    further away. ``beam`` is the angle by which the beam widens. Steps smaller than ``least``
    don't count as edges, nor do ones between beams more than ``neighbors`` apart.
    """

    group = "environment"
    units = {"beam": "rad", "merge": "m", "least": "m", "neighbors": "rad"}
    beam: float
    merge: float
    least: float = 0.05
    neighbors: float = math.radians(2)

    def apply(self, x: np.ndarray, ctx: ScanContext) -> np.ndarray:
        if len(x) < 4:
            return x
        edges = _split_beams(ctx, self.beam, self.least, self.merge, self.neighbors)
        here, there, share = edges
        hit = ctx.hit[here]
        here, there, share = here[hit], there[hit], share[hit]
        y = x.copy()
        y[here, 0] += share * (ctx.distance[there] - ctx.distance[here])
        return y


@dataclass(frozen=True)
class RangeLimits(Stage):
    """No reading closer than ``nearest`` or further than ``furthest``."""

    group = "system"
    units = {"nearest": "x", "furthest": "x"}
    nearest: float = 0.0
    furthest: float = math.inf

    def apply(self, x: np.ndarray, ctx: ScanContext) -> np.ndarray:
        return np.where((x >= self.nearest) & (x <= self.furthest), x, np.nan)


# --- points: the finished point cloud ---


@dataclass(frozen=True)
class MotionDistortion(Stage):
    """The sensor moves during a scan, but reports all points as if it had stood still.

    It needs the ``velocity`` or ``turn_rate`` of the sensor, or the ``velocities`` of the points,
    and does nothing without them.
    """

    group = "system"

    def apply(self, x: np.ndarray, ctx: ScanContext) -> np.ndarray:
        if not ctx.moving or not len(x):
            return x
        turned = Rotation.from_rotvec(ctx.since_start[:, None] * ctx.turn_rate)
        passed = ctx.since_start[:, None] * (ctx.surface_velocity - ctx.velocity)
        moved = turned.inv().apply(x + passed)
        # Rain and glare are measured where the sensor is now, so they don't move.
        return np.where(ctx.hit[:, None], moved, x)


@dataclass(frozen=True)
class Shake(Stage):
    """Shaking turns the sensor, following ``Environment.angular_vibration``."""

    group = "environment"

    def apply(self, x: np.ndarray, ctx: ScanContext) -> np.ndarray:
        if not len(x):
            return x
        turned = Rotation.from_rotvec(ctx.env["shake_angle"])
        return np.where(ctx.hit[:, None], turned.inv().apply(x), x)
