"""Errors of a thermal camera: the air and the lens, the pixels, and their correction.

``x`` is the radiation that reaches a pixel. One unit is one degree at 25 degrees C.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

from ..core.heat import ThermalContext
from ..core.params import Param, resolve
from ..core.stage import Stage
from .camera import (
    Haze,
    RainStreaks,
    SnowFlakes,
    _blur,
    _count_drops,
    _move,
    _normal,
    _rain_and_snow,
    _sample,
)


def _smooth(rng: np.random.Generator, shape: tuple[int, int], rows: int, columns: int):
    """Soft random patches with a spread of 1, for an image of any size."""
    coarse = gaussian_filter(rng.standard_normal((rows, columns)), 0.7, mode="nearest")
    coarse = (coarse - coarse.mean()) / coarse.std()
    down = np.linspace(0, rows - 1, shape[0], dtype=np.float32)[:, None]
    across = np.linspace(0, columns - 1, shape[1], dtype=np.float32)[None, :]
    return _sample(coarse.astype(np.float32), *np.broadcast_arrays(down, across))


# Radiation on its way to the pixels


@dataclass(frozen=True)
class ThermalHaze(Stage):
    """Air, fog, dust, rain and snow in between, which hide heat and add their own.

    Needs the ``depth`` of the image. Clear air follows the formula in FLIR's cameras. In thick
    fog heat gets no further than light. In fog thinner than ``thin`` it gets ``better`` times as
    far, with a gradual change from ``thick`` on. Rain and snow are those of ``Haze``, as drops are
    far larger than either wavelength.
    """

    group = "environment"
    units = {"thick": "m", "thin": "m", "better": "1", "dust": "1", **Haze.units}
    thick: float = 300.0  # visibility
    thin: float = 600.0
    better: float = 4.0
    dust: float = 2.0  # how much further heat gets in dust
    rain: float = Haze.rain
    rain_power: float = Haze.rain_power
    snow: float = Haze.snow
    snow_power: float = Haze.snow_power
    wet_snow: float = Haze.wet_snow
    wet_snow_power: float = Haze.wet_snow_power

    def apply(self, x: np.ndarray, ctx: ThermalContext) -> np.ndarray:
        env = {k: float(ctx.env[k].mean()) for k in ("air_temperature", "air_humidity")}
        fog, dust = (float(ctx.env[k].mean()) for k in ("fog_visibility", "dust_visibility"))
        share = np.clip(math.log(fog / self.thick) / math.log(self.thin / self.thick), 0, 1)
        rate = 3 / fog / self.better**share + 3 / dust / self.dust
        rate += _rain_and_snow(self, ctx)
        if ctx.depth is None:
            if rate > 3e-4:
                warnings.warn("Pass the depth of the image to see fog, dust and rain", stacklevel=2)
            return x
        depth = ctx.depth
        air = env["air_temperature"]
        left = self._clear(depth, air, env["air_humidity"])
        if rate > 1e-4:  # the clean image already has the sky as seen through clear air
            left = left * np.exp(-np.float32(rate) * depth)
        left = left[..., None]
        return x * left + ctx.band.radiation(air) * (1 - left)

    @staticmethod
    def _clear(depth: np.ndarray, air: float, humidity: float) -> np.ndarray:
        """How much gets through clear air."""
        vapor = humidity * math.exp(
            1.5587 + 6.939e-2 * air - 2.7816e-4 * air**2 + 6.8455e-7 * air**3
        )
        root = np.sqrt(np.where(np.isinf(depth), 0, depth))
        left = 1.9 * np.exp(-root * (0.006569 - 0.002276 * math.sqrt(vapor)))
        left -= 0.9 * np.exp(-root * (0.01262 - 0.00667 * math.sqrt(vapor)))
        return np.clip(left, 0, 1).astype(np.float32)


class ThermalRain(RainStreaks):
    """Raindrops near the camera, as warm as the air."""

    def look(self, x: np.ndarray, ctx: ThermalContext) -> np.ndarray:
        return ctx.band.radiation(ctx.env["air_temperature"].mean())


class ThermalSnow(SnowFlakes):
    """Snowflakes near the camera, as warm as the air but never above freezing."""

    def look(self, x: np.ndarray, ctx: ThermalContext) -> np.ndarray:
        return ctx.band.radiation(min(ctx.env["air_temperature"].mean(), 0.0))


@dataclass(frozen=True)
class ThermalDrops(Stage):
    """Drops of water on the lens, following ``Environment.lens_drops``.

    Heat does not pass through water, so each is a blurred spot as warm as the air. ``spread`` is
    how much their sizes differ, on a logarithmic scale.
    """

    group = "environment"
    units = {"size": "1", "spread": "1", "core": "1"}
    size: float = 0.05  # typical radius, as a share of the height of the image
    spread: float = 0.45
    core: float = 0.5  # how much of the radius hides everything; it fades from there on

    def apply(self, x: np.ndarray, ctx: ThermalContext) -> np.ndarray:
        share = float(ctx.env["lens_drops"].mean())
        if share <= 0:
            return x
        if share >= 1:
            raise ValueError("lens_drops must be below 1")
        h, w = ctx.shape
        n = _count_drops(share, self.size, self.spread, h, w)
        clear = np.ones((h, w), dtype=np.float32)
        down, across = np.ogrid[:h, :w]
        for u, v, a, b in ctx.rng.random((max(n, 5000), 4))[:n]:
            r = self.size * h * math.exp(2 * self.spread * (a + b - 1))
            away = np.sqrt((across - u * w) ** 2 + (down - v * h) ** 2) / r
            clear *= np.clip(away - self.core, 0, 1)  # far out of focus
        clear = clear[..., None]
        return x * clear + ctx.radiation("air_temperature") * (1 - clear)


@dataclass(frozen=True)
class ThermalDirt(Stage):
    """Dirt on the lens, following ``Environment.lens_dirt``. It hides heat and adds its own.

    ``patchiness`` is how much the patches differ, on a logarithmic scale.
    """

    group = "environment"
    units = {"patchiness": "1"}
    patchiness: float = 0.6

    def apply(self, x: np.ndarray, ctx: ThermalContext) -> np.ndarray:
        share = float(ctx.env["lens_dirt"].mean())
        if share <= 0:
            return x
        patches = np.exp(self.patchiness * _smooth(ctx.rng, ctx.shape, 12, 16))
        lost = np.clip(share * patches / patches.mean(), 0, 0.95)[..., None]
        return x * (1 - lost) + ctx.radiation("air_temperature") * lost


@dataclass(frozen=True)
class ThermalLag(Stage):
    """Each pixel needs time to warm up and cool down, so whatever moves drags a tail.

    It follows the ``time_constant`` of the camera and replaces the blur of an ordinary camera.
    """

    group = "system"
    units = {"samples": "1"}
    samples: int = 16  # at most

    def apply(self, x: np.ndarray, ctx: ThermalContext) -> np.ndarray:
        if not ctx.moves or not ctx.time_constant:
            return x
        now = ctx.shift(ctx.row_delay)
        speed = float(np.abs(ctx.shift(ctx.row_delay - ctx.time_constant) - now).max())
        if speed < 0.1:
            return x
        n = int(np.clip(math.ceil(3 * speed) + 1, 4, self.samples))
        total = np.zeros_like(x)
        for share in (np.arange(n) + 0.5) / n:  # equal parts of what the pixel remembers
            ago = -ctx.time_constant * math.log(1 - share)
            total += _move(x, ctx.shift(ctx.row_delay - ago) - now)
        return total / n


# Pixels


@dataclass(frozen=True)
class ThermalNoise(Stage):
    """Noise that is new in every frame. ``sigma`` is the NETD of the datasheet.

    ``spread`` is how much the noise differs between pixels, on a logarithmic scale. ``corners``
    is how much of the radiation reaches the corners through the lens. The camera makes up for
    the rest, which makes the noise there larger. ``kept`` is the share that changes slowly, over
    about ``memory``, so that frames in quick succession have some noise in common.
    """

    group = "intrinsic"
    units = {"sigma": "x", "spread": "1", "corners": "1", "kept": "1", "memory": "s"}
    sigma: float
    spread: float = 0.0
    corners: float = 1.0
    kept: float = 0.0
    memory: float = 0.15

    def __post_init__(self):
        if not 0 <= self.kept <= 1 or self.memory <= 0 or not 0 < self.corners <= 1:
            raise ValueError("kept and corners must be from 0 to 1, and memory above 0")

    def apply(self, x: np.ndarray, ctx: ThermalContext) -> np.ndarray:
        level = np.float32(self.sigma / ctx.scale)
        level = level * np.exp(np.float32(self.spread) * _normal(ctx.rng, x.shape))
        level = level * (1 + (1 / self.corners - 1) * ctx.radius()[..., None] ** 2)
        noise = math.sqrt(1 - self.kept) * _normal(ctx.frame_rng(), x.shape)
        if self.kept:
            # Fade from one random image to the next, without a change in strength.
            place, own = ctx.t.mean() / self.memory, int(ctx.rng.integers(2**63))
            first = math.floor(place)
            for step, part in enumerate((math.cos, math.sin)):
                rng = np.random.default_rng([own, (first + step) % 2**63])
                share = math.sqrt(self.kept) * part((place - first) * math.pi / 2)
                noise += np.float32(share) * _normal(rng, x.shape)
        return x + level.astype(np.float32) * noise


@dataclass(frozen=True)
class ThermalLines(Stage):
    """Noise that a whole row, a whole column or the whole image shares, new in every frame."""

    group = "intrinsic"
    units = {"rows": "x", "columns": "x", "image": "x"}
    rows: float = 0.0
    columns: float = 0.0
    image: float = 0.0

    def apply(self, x: np.ndarray, ctx: ThermalContext) -> np.ndarray:
        rng, share = ctx.frame_rng(), 1 / math.sqrt(ctx.scale)
        rows = self.rows * share * _normal(rng, (len(x), 1, 1))
        x = x + rows + self.columns * share * _normal(rng, (1, x.shape[1], 1))
        return x + self.image * _normal(rng, (1, 1, 1))


@dataclass(frozen=True)
class _Drift(Stage):
    """A pattern over the image that grows until the camera corrects itself again.

    ``after`` is what remains right after a correction and differs each time, and ``fixed`` what
    no correction removes. ``time`` grows with the square root of the time since the correction,
    and ``heat`` with how much the camera has warmed up or cooled down.
    """

    group = "environment"
    units = {"fixed": "x", "after": "x", "time": "x/sqrt(s)", "heat": "x/K"}
    after: float = 0.0
    fixed: float = 0.0
    time: float = 0.0
    heat: float = 0.0

    def pattern(self, rng: np.random.Generator, ctx: ThermalContext) -> np.ndarray:
        raise NotImplementedError

    def apply(self, x: np.ndarray, ctx: ThermalContext) -> np.ndarray:
        own = self.heat * ctx.heated * self.pattern(ctx.rng, ctx)
        own = own + self.fixed * self.pattern(ctx.rng, ctx)
        rng = ctx.correction_rng()
        new = self.after * self.pattern(rng, ctx)
        new = new + self.time * math.sqrt(ctx.since) * self.pattern(rng, ctx)
        return (x + own + new).astype(np.float32)


class PixelDrift(_Drift):
    """Fixed grain: each pixel starts to read a little high or low."""

    def pattern(self, rng: np.random.Generator, ctx: ThermalContext) -> np.ndarray:
        return _normal(rng, (*ctx.shape, 1)) / np.float32(ctx.scale)


class ColumnDrift(_Drift):
    """Upright stripes, as each column of pixels has its own amplifier."""

    def pattern(self, rng: np.random.Generator, ctx: ThermalContext) -> np.ndarray:
        return _normal(rng, (1, ctx.shape[1], 1)) / np.float32(math.sqrt(ctx.scale))


class RowDrift(_Drift):
    """Level stripes, which the readout of each row leaves."""

    def pattern(self, rng: np.random.Generator, ctx: ThermalContext) -> np.ndarray:
        return _normal(rng, (ctx.shape[0], 1, 1)) / np.float32(math.sqrt(ctx.scale))


@dataclass(frozen=True)
class ShadingDrift(_Drift):
    """Wide soft patches and corners, from the heat of the camera's own housing and lens.

    ``corners`` and ``patches`` are how much of it each makes up. Their squares should add up to 1.
    """

    units = {**_Drift.units, "corners": "1", "patches": "1"}
    corners: float = 0.8
    patches: float = 0.6

    def pattern(self, rng: np.random.Generator, ctx: ThermalContext) -> np.ndarray:
        corners = ctx.radius() ** 2
        corners = (corners - corners.mean()) / corners.std()
        amount = self.corners * (1 if rng.random() < 0.5 else -1)
        return (amount * corners + self.patches * _smooth(rng, ctx.shape, 5, 6))[..., None]


@dataclass(frozen=True)
class ThermalGain(Stage):
    """Each pixel reacts a little more or less to heat than the others.

    The correction hides this for things as warm as the shutter, so the pattern shows on those
    that are much warmer or colder than the camera.
    """

    group = "intrinsic"
    units = {"sigma": "1"}
    sigma: float

    def apply(self, x: np.ndarray, ctx: ThermalContext) -> np.ndarray:
        gain = np.float32(self.sigma / ctx.scale) * _normal(ctx.rng, x.shape)
        return x + gain * (x - ctx.band.radiation(ctx.shutter))


@dataclass(frozen=True)
class ThermalAccuracy(Stage):
    """The whole image reads too warm or too cold.

    ``offset`` and ``scale`` stay the same for one camera, with ``scale`` for how far something is
    from the temperature of the camera. ``heat`` is for each kelvin since the last correction.
    """

    group = "intrinsic"
    units = {"offset": "x", "scale": "1", "heat": "x/K"}
    offset: Param = 0.0
    scale: Param = 0.0
    heat: Param = 0.0

    def apply(self, x: np.ndarray, ctx: ThermalContext) -> np.ndarray:
        offset, scale, heat = (
            resolve(p, ctx.rng, (1,)) for p in (self.offset, self.scale, self.heat)
        )
        away = x - ctx.band.radiation(ctx.shutter)
        return (x + offset + scale * away + heat * ctx.heated).astype(np.float32)


@dataclass(frozen=True)
class DeadPixels(Stage):
    """Pixels that do not work, always the same ones.

    ``share`` is how many there are. The camera knows them and fills them in from their neighbors.
    It has missed ``missed`` of all pixels, which read wrong by about ``error``.
    """

    group = "intrinsic"
    units = {"share": "1", "missed": "1", "error": "x"}
    share: float
    missed: float = 0.0
    error: float = 5.0

    def apply(self, x: np.ndarray, ctx: ThermalContext) -> np.ndarray:
        if ctx.scale > 1.5:
            return x  # hidden among the others
        draw = ctx.rng.random(x.shape[:2])
        dead = draw < self.share
        works = (~dead).astype(np.float32)
        around = uniform_filter(works, 3, mode="nearest")
        filled = uniform_filter(x[..., 0] * works, 3, mode="nearest") / np.maximum(around, 1e-3)
        out = np.where(dead & (around > 0.05), filled, x[..., 0])
        wrong = self.error * ctx.rng.standard_normal(x.shape[:2])
        return (out + np.where(draw > 1 - self.missed, wrong, 0))[..., None].astype(np.float32)


@dataclass(frozen=True)
class ThermalHalo(Stage):
    """Heat that scatters in the lens and warms the surroundings of something hot.

    ``share`` is how much of it, and ``size`` how far, as a share of the height of the image.
    """

    group = "intrinsic"
    units = {"share": "1", "size": "1"}
    share: float
    size: float = 0.05

    def apply(self, x: np.ndarray, ctx: ThermalContext) -> np.ndarray:
        return x + self.share * (_blur(x, self.size * ctx.shape[0]) - x)
