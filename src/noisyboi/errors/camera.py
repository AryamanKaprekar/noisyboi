"""Errors of a camera: the air and the lens, the pixels, and the processing after them.

``light`` is relative to a white surface, ``electrons`` counts those in one pixel of the sensor,
``color`` is linear red, green and blue, and ``image`` is the same as a screen shows it.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import convolve1d, gaussian_filter, map_coordinates, uniform_filter
from scipy.optimize import brentq

from ..core.frame import FrameContext
from ..core.params import Param, resolve
from ..core.stage import Stage

_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _luma(x: np.ndarray) -> np.ndarray:
    """Brightness of each pixel, from an image with three colors or only one."""
    return x[..., 0] if x.shape[2] == 1 else x @ _LUMA


def _normal(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return rng.standard_normal(shape, dtype=np.float32)


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    """Blur each color. A wide blur works on a smaller image, which looks the same."""
    if sigma < 0.15:
        return x
    if sigma < 0.7:  # samples of so narrow a bell curve would blur less than asked for
        side = sigma**2 / 2
        weights = np.array([side, 1 - 2 * side, side])
        return convolve1d(convolve1d(x, weights, 0, mode="nearest"), weights, 1, mode="nearest")
    step = int(sigma // 4)
    if step < 2 or min(x.shape[:2]) < 4 * step:
        return gaussian_filter(x, (sigma, sigma, 0), mode="nearest", truncate=3)
    h, w = x.shape[:2]
    padded = np.pad(x, ((0, -h % step), (0, -w % step), (0, 0)), mode="edge")
    small = padded.reshape(padded.shape[0] // step, step, -1, step, x.shape[2]).mean((1, 3))
    small = gaussian_filter(small, (sigma / step, sigma / step, 0), mode="nearest", truncate=3)
    return _enlarge(small, step)[:h, :w]


def _enlarge(x: np.ndarray, step: int) -> np.ndarray:
    """Make an image ``step`` times larger, with straight lines between its pixels."""
    for axis in (1, 0):
        n = x.shape[axis]
        place = np.clip((np.arange(n * step) + 0.5) / step - 0.5, 0, n - 1)
        before = np.minimum(place.astype(int), max(n - 2, 0))
        share = (place - before).astype(np.float32).reshape(-1, *[1] * (x.ndim - 1 - axis))
        after = np.minimum(before + 1, n - 1)
        x = np.take(x, before, axis) * (1 - share) + np.take(x, after, axis) * share
    return x


def _sample(x: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """One color at positions between the pixels."""
    return map_coordinates(x, [rows, columns], order=1, mode="nearest", output=np.float32)


def _move(x: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """The image after everything in it has moved by ``shift``, right and down."""
    h, w = x.shape[:2]
    rows = np.arange(h, dtype=np.float32)[:, None] - shift[..., 1]
    columns = np.arange(w, dtype=np.float32)[None, :] - shift[..., 0]
    return np.stack([_sample(x[..., c], rows, columns) for c in range(x.shape[2])], axis=-1)


def _raindrops(
    rain: float, number: float, slope: float, slope_power: float, smallest: float, largest: float
) -> tuple[float, Callable, Callable]:
    """How many drops there are per m^3, and functions for their size and speed.

    There are ``number`` per m^3 for each mm of size, times exp(-size * slope * rain**slope_power).
    """
    if rain <= 0:
        return 0, None, None
    if min(number, slope, smallest) <= 0 or largest < smallest:
        raise ValueError("rain needs a number, slope and smallest above 0, and largest above that")
    fall = slope * rain**slope_power  # 1/mm
    small, large = smallest * 1e3, largest * 1e3  # mm

    def size(share):
        return (small - np.log(1 - np.asarray(share)) / fall).clip(max=large) * 1e-3

    def speed(width):  # their usual one
        return 9.65 - 10.3 * np.exp(-600 * width)

    return number / fall * math.exp(-fall * small), size, speed


def _snowflakes(
    snow: float, water: float, speed: float, smallest: float, largest: float
) -> tuple[float, Callable, Callable]:
    """The same for flakes that hold ``water`` in mg and all fall at one ``speed``."""
    if min(water, speed, smallest) <= 0 or largest < smallest:
        raise ValueError("snow needs a water, speed and smallest above 0, and largest above that")
    return (
        snow / 3600 / (water * 1e-6) / speed,
        lambda share: smallest + (largest - smallest) * np.asarray(share) ** 2,
        lambda width: np.full_like(width, speed),
    )


def _brightness_of_air(x: np.ndarray, ctx: FrameContext) -> np.ndarray:
    """Color of the light that air and drops scatter: that of the sky if it is in view."""
    if ctx.depth is not None and (sky := np.isinf(ctx.depth)).mean() > 0.01:
        return x[sky].mean(axis=0)
    luma = x @ _LUMA
    return x[luma >= np.quantile(luma, 0.9)].mean(axis=0)


# Light


def _rain_and_snow(stage: Stage, ctx: FrameContext) -> float:
    """What rain and snow take away for each metre, with the settings of ``Haze``."""
    rain, snow, wet = (float(ctx.env[k].mean()) for k in ("rain", "snow", "snow_wetness"))
    loss = stage.rain * rain**stage.rain_power
    loss += (1 - wet) * stage.snow * snow**stage.snow_power
    loss += wet * stage.wet_snow * snow**stage.wet_snow_power
    return loss * math.log(10) / 10


@dataclass(frozen=True)
class Haze(Stage):
    """Fog, dust, rain and snow in the distance, which fade things into the color of the sky.

    Needs the ``depth`` of the image. The loss is 3/V per metre for a visibility V, and for rain
    and snow it follows ITU-R P.1814-0, as ``rain`` times the mm/h to the power of ``rain_power``.
    ``snow`` is for dry snow and ``wet_snow`` for snow that melts as it falls, with
    ``Environment.snow_wetness`` between the two.
    """

    group = "environment"
    units: ClassVar = {
        "rain": "dB/km",
        "rain_power": "1",
        "snow": "dB/km",
        "snow_power": "1",
        "wet_snow": "dB/km",
        "wet_snow_power": "1",
    }
    rain: float = 1.076e-3  # dB/m at 1 mm/h
    rain_power: float = 0.67
    snow: float = 5.55e-3
    snow_power: float = 1.38
    wet_snow: float = 3.88e-3
    wet_snow_power: float = 0.72

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        loss = sum(3 / float(ctx.env[k].mean()) for k in ("fog_visibility", "dust_visibility"))
        loss += _rain_and_snow(self, ctx)
        if ctx.depth is None:
            if loss > 1e-3:
                warnings.warn("Pass the depth of the image to see fog, dust and rain", stacklevel=2)
            return x
        if loss < 1e-4:  # clear air
            return x
        left = np.exp(-np.float32(loss) * ctx.depth.astype(np.float32))[..., None]
        return x * left + _brightness_of_air(x, ctx) * (1 - left)


@dataclass(frozen=True)
class _Falling(Stage):
    """Streaks of whatever falls close to the camera. They move too fast to be seen as dots.

    ``Environment.wind`` blows them along. Of more than ``most``, only the closest are drawn, to
    save time.
    """

    group = "environment"
    units: ClassVar = {"nearest": "m", "brightness": "1", "most": "1"}
    nearest: float = 0.3  # m; closer ones are only a faint blur
    brightness: float = 0.9  # compared with the sky
    most: int = 20_000

    def drops(self, ctx: FrameContext) -> tuple[float, Callable, Callable]:
        """How many there are per m^3, and functions for their size and speed."""
        raise NotImplementedError

    def look(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        """What each of them looks like, in the unit of the image."""
        return self.brightness * _brightness_of_air(x, ctx)

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        rng = ctx.frame_rng()
        density, size, speed = self.drops(ctx)
        if density <= 0:
            return x
        h, w = ctx.shape
        area = h * w / ctx.focal**2  # of the view, at 1 m
        # Beyond this distance they are much thinner than a pixel and only add to the haze.
        furthest = max(3 * self.nearest, ctx.focal * float(size(np.array([0.5]))[0]) / 0.4)
        wanted = density * area * 1.5 * (furthest**3 - self.nearest**3) / 3
        if wanted > self.most:
            furthest = (self.nearest**3 + 2 * self.most / (density * area)) ** (1 / 3)
            wanted = self.most
        n = rng.poisson(wanted)
        if not n:
            return x
        z = (self.nearest**3 + rng.random(n) * (furthest**3 - self.nearest**3)) ** (1 / 3)
        width = size(rng.random(n))
        fall = speed(width)
        column = (rng.random(n) * 1.4 - 0.2) * w
        row = (rng.random(n) * 1.4 - 0.2) * h
        side, up = ((w - 1) / 2 - column) / ctx.focal, ((h - 1) / 2 - row) / ctx.focal
        # Speed in the image, right and down in pixels/s, with the camera's own motion.
        blown = ctx.env["wind"].mean(axis=0) - ctx.velocity
        ahead, to_left, to_up = blown[0], blown[1], blown[2] - fall
        right = -ctx.focal * (to_left - side * ahead) / z
        down = -ctx.focal * (to_up - up * ahead) / z
        thick = np.maximum(ctx.focal * width / z, 1e-3)
        length = np.hypot(right, down) * ctx.exposure
        longest = 0.5 * math.hypot(h, w)
        # Each covers a pixel for only part of the exposure.
        cover = np.minimum(thick / np.maximum(length, 1e-6), 1)
        steps = np.ceil(np.minimum(length, longest) / np.maximum(thick, 1)).astype(int) + 1
        which = np.repeat(np.arange(n), steps)
        first = np.repeat(np.cumsum(steps) - steps, steps)
        along = (np.arange(len(which)) - first + 0.5) / steps[which] - 0.5
        along = along * np.minimum(1, longest / np.maximum(length, 1e-6))[which] * ctx.exposure
        along += ctx.delay
        rows, columns = row[which] + down[which] * along, column[which] + right[which] * along
        layer = np.zeros((h, w), dtype=np.float32)
        radius = np.minimum(np.round((thick - 1) / 2), 8).clip(0).astype(int)[which]
        amount = (cover * np.minimum(thick, 1))[which]  # thinner than a pixel: covers part of it
        for r in np.unique(radius):
            here = radius == r
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if dx * dx + dy * dy > r * r + 0.5:
                        continue
                    y = np.round(rows[here] + dy).astype(int)
                    u = np.round(columns[here] + dx).astype(int)
                    inside = (y >= 0) & (y < h) & (u >= 0) & (u < w)
                    np.maximum.at(layer, (y[inside], u[inside]), amount[here][inside])
        if ctx.depth is not None:
            layer *= ctx.depth > furthest / 2
        layer = gaussian_filter(layer, 0.5)[..., None]
        return x + layer * (self.look(x, ctx) - x)


@dataclass(frozen=True)
class RainStreaks(_Falling):
    """Raindrops near the camera, with the sizes of Marshall and Palmer and their usual speeds.

    For each mm of size there are ``number`` * exp(-size * ``slope`` * rain**``slope_power``) of
    them per m^3, with the size in mm and the rain in mm/h, from ``smallest`` to ``largest``.
    Drizzle has more small drops, and a thunderstorm fewer but larger ones.
    """

    units: ClassVar = {
        **_Falling.units,
        "number": "1",
        "slope": "1",
        "slope_power": "1",
        "smallest": "m",
        "largest": "m",
    }
    number: float = 8000.0
    slope: float = 4.1
    slope_power: float = -0.21
    smallest: float = 0.5e-3  # smaller ones hardly show
    largest: float = 6e-3

    def drops(self, ctx: FrameContext):
        rain = float(ctx.env["rain"].mean())
        shape = self.number, self.slope, self.slope_power, self.smallest, self.largest
        return _raindrops(rain, *shape)


@dataclass(frozen=True)
class SnowFlakes(_Falling):
    """Snowflakes near the camera, as fluffy ones that hold ``water`` in mg.

    Their size is from ``smallest`` to ``largest``, and they fall at ``fall_speed``. Wet flakes are
    heavier and faster.
    """

    units: ClassVar = {
        **_Falling.units,
        "water": "1",
        "smallest": "m",
        "largest": "m",
        "fall_speed": "m/s",
    }
    water: float = 0.5
    smallest: float = 2e-3
    largest: float = 8e-3
    fall_speed: float = 1.0

    def drops(self, ctx: FrameContext):
        snow = float(ctx.env["snow"].mean())
        return _snowflakes(snow, self.water, self.fall_speed, self.smallest, self.largest)


def _count_drops(share: float, size: float, spread: float, h: int, w: int) -> int:
    """How many drops cover this share of an image, as some lie over others."""
    larger = 1.2 ** ((spread / 0.45) ** 2)  # their average area, compared with the typical one
    return round(-math.log(1 - share) * h * w / (math.pi * (size * h) ** 2 * larger))


@dataclass(frozen=True)
class LensDrops(Stage):
    """Drops of water on the lens, following ``Environment.lens_drops``.

    Each shows a small upside-down picture of the whole scene, out of focus. They stay in place
    for the whole run. ``spread`` is how much their sizes differ, on a logarithmic scale.
    """

    group = "environment"
    units = {"size": "1", "spread": "1", "blur": "1", "rim": "1"}
    size: float = 0.03  # typical radius, as a share of the height of the image
    spread: float = 0.45
    blur: float = 0.08  # of the picture in each drop, as a share of the height of the image
    rim: float = 0.4  # how much darker the edge of a drop is

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        share = float(ctx.env["lens_drops"].mean())
        if share <= 0:
            return x
        if share >= 1:
            raise ValueError("lens_drops must be below 1")
        h, w = ctx.shape
        n = _count_drops(share, self.size, self.spread, h, w)
        rng = ctx.rng
        # A change in share keeps the drops that were there.
        places = rng.random((max(n, 5000), 4))[:n]
        out, seen = x.copy(), _blur(x[::-1, ::-1], self.blur * h)
        for u, v, a, b in places:
            r = self.size * h * math.exp(2 * self.spread * (a + b - 1))
            top, bottom = max(0, int(v * h - 1.3 * r)), min(h, int(v * h + 1.3 * r) + 1)
            start, end = max(0, int(u * w - 1.3 * r)), min(w, int(u * w + 1.3 * r) + 1)
            if top >= bottom or start >= end:
                continue
            dy = (np.arange(top, bottom, dtype=np.float32)[:, None] - v * h) / r
            dx = (np.arange(start, end, dtype=np.float32)[None, :] - u * w) / r
            d = np.sqrt(dx**2 + dy**2)
            mask = np.clip((1.15 - d) / 0.3, 0, 1)[..., None]
            rows = np.clip((0.5 + 0.45 * dy) * (h - 1), 0, h - 1).astype(int)
            columns = np.clip((0.5 + 0.45 * dx) * (w - 1), 0, w - 1).astype(int)
            inside = seen[rows, columns] * (1 - self.rim * np.clip(d, 0, 1) ** 4)[..., None]
            here = out[top:bottom, start:end]
            out[top:bottom, start:end] = here * (1 - mask) + inside * mask
        return out


@dataclass(frozen=True)
class LensDirt(Stage):
    """Dust and smears on the lens, following ``Environment.lens_dirt``.

    They are far out of focus, so they darken soft patches and scatter light over the image.
    ``patchiness`` is how much the patches differ, on a logarithmic scale.
    """

    group = "environment"
    units = {"scatter": "1", "patchiness": "1"}
    scatter: float = 0.5  # share of the lost light that ends up as a veil
    patchiness: float = 0.6

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        share = float(ctx.env["lens_dirt"].mean())
        if share <= 0:
            return x
        h, w = ctx.shape
        coarse = ctx.rng.standard_normal((12, 16))
        coarse = gaussian_filter(coarse, 0.7)
        rows = np.linspace(0, 11, h, dtype=np.float32)[:, None]
        columns = np.linspace(0, 15, w, dtype=np.float32)[None, :]
        rows, columns = np.broadcast_arrays(rows, columns)
        patches = np.exp(_sample(coarse / coarse.std() * self.patchiness, rows, columns))
        lost = np.clip(share * patches / patches.mean(), 0, 0.95)[..., None]
        return x * (1 - lost) + self.scatter * lost * x.mean(axis=(0, 1))


@dataclass(frozen=True)
class SunVeil(Stage):
    """Light of the sun that scatters in the lens, following ``sunlight`` and ``sun_direction``.

    ``strength`` is the veil with the sun in the middle of the view, compared with white. It gets
    e times weaker every ``angle``.
    """

    group = "environment"
    units = {"strength": "1", "angle": "rad"}
    strength: float
    angle: float

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        sunlight = float(ctx.env["sunlight"].mean())
        if sunlight <= 0:
            return x
        sun = ctx.env["sun_direction"].mean(axis=0)
        sun = sun / np.linalg.norm(sun)
        if sun[0] <= 0:  # behind the camera
            return x
        left, up = ctx.rays()
        cosine = (sun[0] + sun[1] * left + sun[2] * up) / np.sqrt(1 + left**2 + up**2)
        near = np.exp(-np.arccos(np.clip(cosine, -1, 1)) / self.angle)
        return x + (self.strength * sunlight * near)[..., None].astype(np.float32)


@dataclass(frozen=True)
class LampFlicker(Stage):
    """Lamps that flicker with the mains, following ``Environment.flicker``.

    A rolling shutter shows it as bands, and a global one as frames of different brightness. An
    exposure of a whole number of flickers hides it.
    """

    group = "environment"

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        depth, frequency = ctx.env["flicker"], ctx.env["flicker_frequency"]
        if not depth.any():
            return x
        phase = ctx.rng.uniform(0, 2 * np.pi)
        wave = np.cos(2 * np.pi * frequency * ctx.t + phase) * np.sinc(frequency * ctx.exposure)
        return x * (1 + depth * wave)[:, None, None].astype(np.float32)


@dataclass(frozen=True)
class LedFlicker(Stage):
    """LED lamps, such as traffic lights, that switch on and off too fast for the eye.

    Needs the ``leds`` of the image. Short exposures can miss the pulse, so that the lamp looks
    dark, or catch it and make the lamp too bright. ``frequency`` is typical, and lamps differ
    from it by ``spread``. ``share`` is how much of the time they are on.
    """

    group = "environment"
    units = {"frequency": "Hz", "spread": "1", "share": "1"}
    frequency: float = 100.0
    spread: float = 0.1
    share: float = 0.3

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        if ctx.leds is None or not ctx.leds.any():
            return x
        seed = int(ctx.rng.integers(2**63))
        out = x.copy()

        def pulses(turns: np.ndarray) -> np.ndarray:
            """How many pulses have passed by then, with fractions."""
            whole = np.floor(turns)
            return whole + np.minimum((turns - whole) / self.share, 1)

        for number in np.unique(ctx.leds[ctx.leds > 0]):
            own = np.random.default_rng([seed, int(number)])  # the same in every frame
            frequency = self.frequency * math.exp(self.spread * own.standard_normal())
            phase = own.random()
            first = frequency * (ctx.t - ctx.exposure / 2) + phase
            turns = frequency * ctx.exposure
            light = (pulses(first + turns) - pulses(first)) / turns
            rows, columns = np.nonzero(ctx.leds == number)
            out[rows, columns] *= light[rows, None].astype(np.float32)
        return out


@dataclass(frozen=True)
class RollingShutter(Stage):
    """Each row is exposed a little later than the one above, so things that move get skewed."""

    group = "system"

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        if not ctx.moves:
            return x
        shift = ctx.shift(ctx.row_delay)
        return _move(x, shift) if np.abs(shift).max() > 0.02 else x


@dataclass(frozen=True)
class MotionBlur(Stage):
    """Movement during the exposure, from the camera's motion, its vibration or ``flow``."""

    group = "system"
    units = {"samples": "1"}
    samples: int = 9  # at most

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        if not ctx.moves:
            return x
        middle = ctx.shift(ctx.row_delay)
        ends = [
            ctx.shift(ctx.row_delay + s * ctx.exposure) - middle for s in (-0.5, -0.25, 0.25, 0.5)
        ]
        furthest = 2 * max(float(np.abs(e).max()) for e in ends)
        if furthest < 0.2:
            return x
        n = int(np.clip(math.ceil(furthest) + 1, 3, self.samples))
        total = np.zeros_like(x)
        for s in (np.arange(n) + 0.5) / n - 0.5:
            total += _move(x, ctx.shift(ctx.row_delay + s * ctx.exposure) - middle)
        return total / n


@dataclass(frozen=True)
class LensDistortion(Stage):
    """Straight lines that the lens bends, with the radial model of OpenCV and ROS.

    ``red`` and ``blue`` are how much larger these colors appear than green, which gives colored
    edges near the corners. Use ``Camera.distort`` to move labels along.
    """

    group = "intrinsic"
    units = {"k1": "1", "k2": "1", "k3": "1", "red": "1", "blue": "1"}
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0
    red: float = 0.0
    blue: float = 0.0

    def stretch(self, r2: np.ndarray) -> np.ndarray:
        return 1 + r2 * (self.k1 + r2 * (self.k2 + r2 * self.k3))

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        h, w = ctx.shape
        left, up = ctx.rays()
        r = np.sqrt(left**2 + up**2)
        # Which point of the clean image ends up here: turn the formula around with a table.
        clean = np.linspace(0, 1.5 * float(r.max()), 2000)
        bent = clean * self.stretch(clean**2)
        if (falls := np.diff(bent) <= 0).any():
            last = int(np.argmax(falls))
            clean, bent = clean[: last + 1], bent[: last + 1]
        m = ctx.margin  # what is cut off anyway may fold
        if bent[-1] < r[m : h - m, m : w - m].max():
            raise ValueError(
                "LensDistortion folds the image over: its k1, k2 and k3 are for a lens with a "
                "narrower view than your image. Use those of your own lens, or smaller ones"
            )
        factor = np.interp(r, bent, clean) / np.maximum(r, 1e-9)
        out = np.empty_like(x)
        middle = (h - 1) / 2, (w - 1) / 2
        sizes = (self.red, 0.0, self.blue) if x.shape[2] == 3 else (0.0,)
        for c, size in enumerate(sizes):
            f = (factor / (1 + size)).astype(np.float32)
            rows = middle[0] - up * ctx.focal * f
            columns = middle[1] - left * ctx.focal * f
            out[..., c] = _sample(x[..., c], rows, columns)
        return out


@dataclass(frozen=True)
class LensBlur(Stage):
    """The lens is never perfectly sharp, and less so in the corners.

    Both are the standard deviation in pixels of the sensor.
    """

    group = "intrinsic"
    units = {"center": "1", "corners": "1"}
    center: float
    corners: float

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        inner, outer = _blur(x, self.center / ctx.scale), _blur(x, self.corners / ctx.scale)
        if inner is outer:
            return x
        share = (ctx.radius() ** 2)[..., None].astype(np.float32)
        return inner * (1 - share) + outer * share


@dataclass(frozen=True)
class LensGlare(Stage):
    """Light that scatters in the lens: a halo around bright things and a veil over the image.

    ``halo`` and ``veil`` are shares of the light. ``size`` is the radius of the halo as a share
    of the height of the image. ``far_share`` of the halo reaches ``far_size`` times further. Lamps
    only get a real halo if the clean image is ``linear`` and goes above 1.
    """

    group = "intrinsic"
    units = {"halo": "1", "veil": "1", "size": "1", "far_share": "1", "far_size": "1"}
    halo: float
    veil: float
    size: float = 0.03
    far_share: float = 0.3
    far_size: float = 4.0

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        wide = (1 - self.far_share) * _blur(x, self.size * ctx.shape[0])
        wide = wide + self.far_share * _blur(x, self.far_size * self.size * ctx.shape[0])
        x = x * (1 - self.halo - self.veil) + self.halo * wide
        return x + self.veil * x.mean(axis=(0, 1))


@dataclass(frozen=True)
class Vignetting(Stage):
    """Darker corners. ``corners`` is the light there, compared with the center."""

    group = "intrinsic"
    units = {"corners": "1"}
    corners: float

    def light(self, ctx: FrameContext) -> np.ndarray:
        fall = 1 / math.sqrt(self.corners) - 1
        return (1 / (1 + fall * ctx.radius() ** 2) ** 2)[..., None].astype(np.float32)

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        return x * self.light(ctx)


# Electrons. A value can stand for several pixels of the sensor, which averages their noise.


@dataclass(frozen=True)
class PixelGain(Stage):
    """Each pixel is a little more or less sensitive than the others, the same in every frame."""

    group = "intrinsic"
    units = {"sigma": "1"}
    sigma: float

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        return x * (1 + self.sigma / np.sqrt(ctx.pixels) * _normal(ctx.rng, x.shape))


def _warmth(ctx: FrameContext, doubling: float) -> np.ndarray:
    """How much more dark current flows in each row than at 25 degrees."""
    return (2 ** ((ctx.env["temperature"] - 25) / doubling))[:, None, None].astype(np.float32)


@dataclass(frozen=True)
class DarkCurrent(Stage):
    """Electrons that heat sets free. Put it before ``ShotNoise``.

    ``rate`` is for 25 degrees and doubles every ``doubling``. ``spread`` is how much it differs
    between pixels. ``BlackCorrection`` takes the average off again.
    """

    group = "environment"
    units = {"rate": "x/s", "doubling": "degC", "spread": "1"}
    rate: float
    doubling: float = 7.0
    spread: float = 0.5

    def mean(self, ctx: FrameContext) -> np.ndarray:
        """Electrons in a typical pixel of each row."""
        return self.rate * ctx.exposure * _warmth(ctx, self.doubling)

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        differ = 1 + self.spread / np.sqrt(ctx.pixels) * _normal(ctx.rng, x.shape)
        return x + self.mean(ctx) * np.maximum(differ, 0)


@dataclass(frozen=True)
class HotPixels(Stage):
    """A few pixels with far more dark current, always the same ones. Put it before ``ShotNoise``.

    ``share`` is how many there are, and ``rate`` their typical dark current at 25 degrees, which
    doubles every ``doubling``. ``spread`` is how much it differs, on a logarithmic scale.

    In an image that is scaled down, those that ``DefectCorrection`` would find are left out, as
    a camera replaces them before it scales the image.
    """

    group = "environment"
    units = {"share": "1", "rate": "x/s", "doubling": "degC", "spread": "1"}
    share: float
    rate: float
    doubling: float = 7.0
    spread: float = 1.2

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        n = ctx.rng.poisson(self.share * float(ctx.pixels.sum()) * x[..., 0].size)
        place = ctx.rng.integers(x.size, size=n)
        rate = self.rate * np.exp(self.spread * ctx.rng.standard_normal(n))  # some are much worse
        warmth = _warmth(ctx, self.doubling)
        if ctx.defects is not None and ctx.pixels.max() > 1.5:
            own = rate * ctx.exposure * warmth[place // x[0].size, 0, 0]
            rate = np.where(own > ctx.defects(x.ravel()[place]), 0, rate)
        extra = np.bincount(place, rate, minlength=x.size).reshape(x.shape).astype(np.float32)
        return x + extra * ctx.exposure * warmth / ctx.pixels


@dataclass(frozen=True)
class ShotNoise(Stage):
    """Light arrives as single photons, so the count varies by its square root."""

    group = "intrinsic"

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        rng = ctx.frame_rng()
        mean = np.maximum(x * ctx.pixels, 0).astype(np.float32)
        count = mean + np.sqrt(mean) * _normal(rng, x.shape)
        few = mean < 50  # the bell curve is good enough above this
        count[few] = rng.poisson(mean[few])
        return (count / ctx.pixels).astype(np.float32)


@dataclass(frozen=True)
class ReadNoise(Stage):
    """Noise of reading the pixels.

    ``sigma`` comes before the amplifier, and ``later`` after it, so that it matters less at high
    gain. ``spread`` is how much the noise differs between pixels, on a logarithmic scale: the
    noisiest ones give the long tails that real sensors have.
    """

    group = "intrinsic"
    units = {"sigma": "x", "later": "x", "spread": "1"}
    sigma: float
    later: float = 0.0
    spread: float = 0.0

    def total(self, gain: float) -> float:
        return math.hypot(self.sigma, self.later / gain)

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        noise = self.total(ctx.gain) / np.sqrt(ctx.pixels)
        if self.spread:
            level = np.exp(self.spread * _normal(ctx.rng, x.shape) - self.spread**2)
            # Pixels that are averaged together have less of a difference between them.
            share = 1 / np.sqrt(ctx.pixels)
            noise = noise * (level * share + 1 - share)
        return x + noise.astype(np.float32) * _normal(ctx.frame_rng(), x.shape)


@dataclass(frozen=True)
class RowNoise(Stage):
    """Noise that a whole row shares, as its pixels are read at the same time.

    ``sigma`` and ``later`` are like those of ``ReadNoise``.
    """

    group = "intrinsic"
    units = {"sigma": "x", "later": "x"}
    sigma: float
    later: float = 0.0

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        sigma = math.hypot(self.sigma, self.later / ctx.gain) / math.sqrt(ctx.scale)
        return x + np.float32(sigma) * _normal(ctx.frame_rng(), (len(x), 1, 1))


@dataclass(frozen=True)
class PixelOffset(Stage):
    """Each pixel, and each column, starts from a slightly different level in every frame."""

    group = "intrinsic"
    units = {"pixels": "x", "columns": "x"}
    pixels: float
    columns: float = 0.0

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        own = self.pixels / np.sqrt(ctx.pixels) * _normal(ctx.rng, x.shape)
        columns = _normal(ctx.rng, (1, x.shape[1], 1)) * (self.columns / math.sqrt(ctx.scale))
        return (x + own + columns).astype(np.float32)


@dataclass(frozen=True)
class BlackCorrection(Stage):
    """The camera measures how much heat adds with covered pixels, and takes it off everywhere.

    Without it, a hot camera shows dark areas in the wrong color. The noise of the dark current
    stays. ``share`` is how much of the average it takes off. Put it before ``Digitizer``.
    """

    group = "system"
    units = {"share": "1"}
    share: float = 1.0

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        return x - np.float32(self.share) * ctx.dark


@dataclass(frozen=True)
class Digitizer(Stage):
    """Turns electrons into whole numbers with this many ``bits``, and clips what is too bright.

    ``black`` is the level of a black pixel, as a share of the highest number. It leaves room for
    noise below black, and the camera takes it off again afterwards.
    """

    group = "system"
    units = {"bits": "1", "black": "1"}
    bits: int
    black: float = 0.0625

    def step(self, full: float) -> float:
        """Electrons for each number."""
        top = 2 ** int(self.bits) - 1
        return full / (top - round(self.black * (top + 1)))

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        step = self.step(ctx.full)
        lowest = -round(self.black * 2 ** int(self.bits)) * step
        # The average of several pixels has steps in between.
        fine = step / np.maximum(np.round(ctx.pixels), 1)
        return np.clip(np.round(x / fine) * fine, lowest, ctx.full).astype(np.float32)


@dataclass(frozen=True)
class DefectCorrection(Stage):
    """The camera replaces a pixel that stands out from all its neighbors, as hot ones do.

    ``threshold`` is how far, in electrons, on top of ``sigmas`` times the noise of the light. A
    light smaller than a pixel can vanish as well. It happens at the full size of the sensor, so
    in an image that is scaled down, ``HotPixels`` leaves out what this would find.
    """

    group = "system"
    units = {"threshold": "x", "sigmas": "1"}
    threshold: float
    sigmas: float = 4.0

    def limit(self, around: np.ndarray) -> np.ndarray:
        """How many electrons a pixel may have above its brightest neighbor."""
        return self.threshold + self.sigmas * np.sqrt(np.maximum(around, 0))

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        if ctx.pixels.max() > 1.5:
            return x  # HotPixels has left them out
        step = 2 if ctx.bayer else 1  # to the next pixel of the same color
        padded = np.pad(x, ((step, step), (step, step), (0, 0)), mode="reflect")
        h, w = x.shape[:2]
        highest = np.full_like(x, -np.inf)
        for dy in (0, step, 2 * step):
            for dx in (0, step, 2 * step):
                if (dy, dx) != (step, step):
                    np.maximum(highest, padded[dy : dy + h, dx : dx + w], out=highest)
        return np.where(x > highest + self.limit(highest), highest, x)


# Color and image


@dataclass(frozen=True)
class ShadingCorrection(Stage):
    """The camera brightens the dark corners, and their noise with them.

    ``corners`` is the light there before, as in ``Vignetting``, and ``share`` how much of the
    loss the camera makes up for.
    """

    group = "system"
    units = {"corners": "1", "share": "1"}
    corners: float
    share: float = 1.0

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        light = Vignetting(self.corners).light(ctx)
        return x * (1 + self.share * (1 / light - 1))


@dataclass(frozen=True)
class WhiteBalance(Stage):
    """The camera's guess of the color of the light is a little off. Set for red and blue."""

    group = "system"
    units = {"error": "1"}
    error: Param

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        red, blue = resolve(self.error, ctx.rng, (2,))
        return x * np.array([1 + red, 1, 1 + blue], dtype=np.float32)


@dataclass(frozen=True)
class Denoise(Stage):
    """Noise reduction. It smooths areas without detail, and leaves soft blotches of color.

    ``strength`` is 0 for none, and 1 to remove all that looks like noise. ``color`` is the same
    for color alone, which cameras smooth more. ``window`` and ``color_window`` are how many pixels
    across it averages, as odd numbers.
    """

    group = "system"
    units = {
        "strength": "1",
        "color": "1",
        "read_noise": "1",
        "window": "1",
        "color_window": "1",
    }
    strength: float
    color: float
    read_noise: float = 3.0  # what the camera expects, in electrons
    window: int = 5
    color_window: int = 7

    def __post_init__(self):
        if any(n < 1 or n % 2 != 1 for n in (self.window, self.color_window)):
            raise ValueError("window and color_window must be odd numbers from 1")

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        luma = x @ _LUMA
        near, around = int(self.window), int(self.color_window)
        mean = uniform_filter(luma, near, mode="nearest")
        change = uniform_filter(luma**2, near, mode="nearest") - mean**2
        electrons = np.maximum(mean, 0) * ctx.full + self.read_noise**2
        noise = electrons / ctx.full**2 / float(ctx.pixels.mean())
        flat = np.clip(2 * noise / np.maximum(change, 1e-12), 0, 1)
        smooth = luma + self.strength * flat * (mean - luma)
        tint = x - luma[..., None]
        wide = uniform_filter(tint, (around, around, 1), mode="nearest")
        flat = (self.color * np.sqrt(flat))[..., None]
        return smooth[..., None] + tint + flat * (wide - tint)


@dataclass(frozen=True)
class ToneMap(Stage):
    """Squeezes what is brighter than white into the image, as HDR cameras do.

    Everything below ``knee`` stays as it is, where 1 is white. Above it, each doubling of the
    light adds less, so that the brightest things just fit. ``local`` is how much this follows the
    surroundings instead of the pixel itself: it keeps detail in bright areas, but leaves dark
    halos around lamps. ``radius`` is how far these reach, as a share of the width of the image.
    An image that hardly goes above white doesn't change, so that white stays white: it sets in
    at ``begin`` times white.
    """

    group = "system"
    units = {"knee": "1", "local": "1", "radius": "1", "begin": "1"}
    knee: float = 0.6
    local: float = 0.0
    radius: float = 0.02
    begin: float = 1.25

    def __post_init__(self):
        if not 0 < self.knee < 1 or not 0 <= self.local <= 1 or self.radius < 0:
            raise ValueError("ToneMap: knee must be between 0 and 1, and local from 0 to 1")
        if self.begin < 1:
            raise ValueError("ToneMap: begin must be at least 1")

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        level = np.maximum(x @ _LUMA, 1e-6)
        peak = float(np.quantile(level[::2, ::2], 0.999))
        # It sets in smoothly, so that a video doesn't jump.
        strength = min(max(2 * (peak - self.begin), 0), 1)
        if not strength:
            return x
        if self.local:
            around = _blur(np.log(level)[..., None], self.radius * ctx.shape[1])[..., 0]
            level = np.exp((1 - self.local) * np.log(level) + self.local * around)

        # A curve that starts without a corner.
        def curve(level: np.ndarray, bend: float) -> np.ndarray:
            above = np.maximum(level - self.knee, 0)
            return np.where(above > 0, self.knee + bend * np.log1p(above / bend), level)

        least, most = 1e-3, 1e6 * peak
        bend = brentq(lambda b: float(curve(peak, b)) - 1, 1e-9, most)
        if self.local:  # what is brighter than its surroundings needs room, too
            some, by = level[::4, ::4], (x[::4, ::4] @ _LUMA) / level[::4, ::4]

            def over(bend: float) -> float:
                return float(np.quantile(curve(some, bend) * by, 0.99)) - 1

            if over(bend) > 0:
                bend = brentq(over, least, bend, xtol=1e-3) if over(least) < 0 else least
        return x * ((curve(level, bend) / level) ** strength)[..., None].astype(np.float32)


@dataclass(frozen=True)
class Sharpen(Stage):
    """The camera makes edges stand out, which leaves thin bright and dark lines beside them."""

    group = "system"
    units = {"amount": "1", "radius": "1"}
    amount: float
    radius: float = 1.0

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        luma = _luma(x)[..., None]
        return x + self.amount * (luma - _blur(luma, self.radius))


@dataclass(frozen=True)
class Compression(Stage):
    """Squares and smears from JPEG, or from video of a similar quality.

    ``quality`` is 1 to 100, as in most programs. Color is kept at half the resolution.
    """

    group = "system"
    units = {"quality": "1"}
    quality: float

    def __post_init__(self):
        if not 1 <= self.quality <= 100:
            raise ValueError("quality must be between 1 and 100")

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        h, w = x.shape[:2]
        x = np.pad(np.clip(x, 0, 1) * 255, ((0, -h % 16), (0, -w % 16), (0, 0)), mode="edge")
        if x.shape[2] == 1:
            y = self._squares(x[..., 0] - 128, _JPEG_LUMA) + 128
            return y[:h, :w, None].astype(np.float32) / 255
        y = x @ _LUMA
        colors = [(x[..., 2] - y) / 1.772, (x[..., 0] - y) / 1.402]
        small = [c.reshape(len(c) // 2, 2, -1, 2).mean((1, 3)) for c in colors]
        y = self._squares(y - 128, _JPEG_LUMA) + 128
        blue, red = (_enlarge(self._squares(c, _JPEG_COLOR), 2) for c in small)
        r, b = y + 1.402 * red, y + 1.772 * blue
        g = (y - _LUMA[0] * r - _LUMA[2] * b) / _LUMA[1]
        return np.stack([r, g, b], axis=-1)[:h, :w].astype(np.float32) / 255

    def _squares(self, x: np.ndarray, table: np.ndarray) -> np.ndarray:
        scale = 50 / self.quality if self.quality < 50 else 2 - self.quality / 50
        step = np.clip(np.floor(table * scale + 0.5), 1, 255).astype(np.float32)
        h, w = x.shape
        blocks = x.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)
        waves = dctn(blocks, axes=(2, 3), norm="ortho")
        blocks = idctn(np.round(waves / step) * step, axes=(2, 3), norm="ortho")
        return blocks.transpose(0, 2, 1, 3).reshape(h, w)


# The example tables of the JPEG standard, which most programs use.
_JPEG_LUMA = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ]
)
_JPEG_COLOR = np.full((8, 8), 99)
_JPEG_COLOR[:4, :4] = [[17, 18, 24, 47], [18, 21, 26, 66], [24, 26, 56, 99], [47, 66, 99, 99]]
