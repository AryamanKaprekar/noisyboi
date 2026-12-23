"""Errors that only event cameras have.

Stages under ``pixels`` change what the pixels are like, as ``core/pixels.py`` describes. They run
once, and again when the temperature changes. Stages under ``events`` see one row for each event:
time in s, column, row, 1 for brighter or -1 for darker, and a number for the cause. They may drop
rows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np
from scipy.ndimage import gaussian_filter

from ..core.frame import FrameContext
from ..core.pixels import Pixels
from ..core.stage import Stage
from .camera import _raindrops, _snowflakes


def _differ(rng: np.random.Generator, shape: tuple[int, ...], spread: float) -> np.ndarray:
    """A factor for each pixel, spread evenly on a logarithmic scale."""
    return np.exp(spread * rng.standard_normal(shape, dtype=np.float32))


def _warmth(ctx: FrameContext, doubling: float) -> float:
    return float(2 ** ((ctx.env["temperature"].mean() - 25) / doubling))


# Pixels


@dataclass(frozen=True)
class ThresholdSpread(Stage):
    """Each pixel needs a slightly different change of light, the same in every run.

    ``brighter`` and ``darker`` are standard deviations of the change.
    """

    group = "intrinsic"
    units: ClassVar = {"brighter": "1", "darker": "1"}
    brighter: float
    darker: float

    def apply(self, x: Pixels, ctx: FrameContext) -> Pixels:
        on, off = (
            np.maximum(level + sigma * ctx.rng.standard_normal(ctx.shape, dtype=np.float32), 0.02)
            for level, sigma in ((x.brighter, self.brighter), (x.darker, self.darker))
        )
        return replace(x, brighter=on, darker=off)


@dataclass(frozen=True)
class PixelSpeed(Stage):
    """Pixels take time to follow the light, and far longer in the dark.

    They follow changes up to a frequency of ``per_lux`` times the light on the sensor, and never
    above ``highest``. This delays events, and hides fast things at night. ``spread`` is how much
    pixels differ, on a logarithmic scale.
    """

    group = "intrinsic"
    units: ClassVar = {"per_lux": "Hz/lux", "highest": "Hz", "spread": "1"}
    per_lux: float
    highest: float
    spread: float = 0.0

    def __post_init__(self):
        if min(self.per_lux, self.highest) <= 0:
            raise ValueError("per_lux and highest must be above 0")

    def apply(self, x: Pixels, ctx: FrameContext) -> Pixels:
        own = _differ(ctx.rng, ctx.shape, self.spread)
        return replace(x, speed=self.per_lux * own, top_speed=self.highest * own)


@dataclass(frozen=True)
class LightNoise(Stage):
    """Light arrives as single photons, which gives false events, mostly in dim light.

    ``electrons`` is how many a pixel collects for each lux on the sensor and each second.
    ``excess`` is the variance compared with that of the photons alone; the transistors of the
    pixel add as much again. ``floor`` is noise that stays in bright light. Slow pixels average
    over more photons, so the noise depends on ``PixelSpeed``.
    """

    group = "intrinsic"
    units: ClassVar = {"electrons": "e/lux/s", "excess": "1", "floor": "1"}
    electrons: float
    excess: float = 2.0
    floor: float = 0.0

    def __post_init__(self):
        if self.electrons <= 0 or min(self.excess, self.floor) < 0:
            raise ValueError("electrons must be above 0, and excess and floor not negative")

    def apply(self, x: Pixels, ctx: FrameContext) -> Pixels:
        # A pixel that follows f Hz lets noise of up to pi/2 x f through.
        noise = np.full(ctx.shape, math.pi * self.excess / self.electrons, dtype=np.float32)
        return replace(x, noise=noise, floor=np.full(ctx.shape, self.floor, dtype=np.float32))


@dataclass(frozen=True)
class Leak(Stage):
    """Events of rising light from pixels that see no change, at steady intervals.

    A pixel slowly loses the brightness it remembers. ``rate`` is how many events that gives each
    second at 25 degrees, and doubles every ``doubling``. ``per_lux`` comes on top for each lux on
    the sensor. ``spread`` is how much pixels differ, on a logarithmic scale.
    """

    group = "environment"
    units: ClassVar = {"rate": "Hz", "per_lux": "Hz/lux", "doubling": "degC", "spread": "1"}
    rate: float
    per_lux: float = 0.0
    doubling: float = 8.0
    spread: float = 0.5

    def apply(self, x: Pixels, ctx: FrameContext) -> Pixels:
        own = _differ(ctx.rng, ctx.shape, self.spread) * np.float32(np.median(x.brighter))
        warm = self.rate * _warmth(ctx, self.doubling)
        return replace(x, leak=x.leak + own * warm, leak_light=x.leak_light + own * self.per_lux)


@dataclass(frozen=True)
class DarkLight(Stage):
    """Current that flows without light and hides changes in the dark, as if there were some light.

    ``light`` is that light on the sensor at 25 degrees, and doubles every ``doubling``.
    """

    group = "environment"
    units: ClassVar = {"light": "lux", "doubling": "degC"}
    light: float
    doubling: float = 7.0

    def apply(self, x: Pixels, ctx: FrameContext) -> Pixels:
        dark = x.dark + np.float32(self.light * _warmth(ctx, self.doubling))
        return replace(x, dark=dark)


@dataclass(frozen=True)
class DeadTime(Stage):
    """After an event a pixel is blind for a moment, so fast changes give fewer events."""

    group = "intrinsic"
    units: ClassVar = {"time": "s", "spread": "1"}
    time: float
    spread: float = 0.0

    def apply(self, x: Pixels, ctx: FrameContext) -> Pixels:
        return replace(x, dead_time=self.time * _differ(ctx.rng, ctx.shape, self.spread))


@dataclass(frozen=True)
class BusyPixels(Stage):
    """A few faulty pixels that send events all the time, always the same ones.

    ``share`` is how many there are, and ``rate`` their typical number of events each second.
    ``spread`` is how much it differs, on a logarithmic scale.
    """

    group = "intrinsic"
    units: ClassVar = {"share": "1", "rate": "Hz", "spread": "1"}
    share: float
    rate: float
    spread: float = 1.2

    def apply(self, x: Pixels, ctx: FrameContext) -> Pixels:
        size = ctx.shape[0] * ctx.shape[1]
        n = ctx.rng.poisson(self.share * size)
        place = ctx.rng.integers(size, size=n)
        leak = x.leak.copy()
        rate = self.rate * np.exp(self.spread * ctx.rng.standard_normal(n))  # some are much worse
        leak.flat[place] += (rate * x.brighter.flat[place]).astype(np.float32)
        return replace(x, leak=leak)


@dataclass(frozen=True)
class SilentPixels(Stage):
    """Pixels that never send anything."""

    group = "intrinsic"
    units: ClassVar = {"share": "1"}
    share: float

    def apply(self, x: Pixels, ctx: FrameContext) -> Pixels:
        dead = ctx.rng.random(ctx.shape) < self.share
        return replace(
            x, brighter=np.where(dead, np.inf, x.brighter), darker=np.where(dead, np.inf, x.darker)
        )


# Light that changes between two images


@dataclass(frozen=True)
class FallingDrops(Stage):
    """Raindrops and snowflakes near the camera, which give events as they fall through the view.

    Unlike ``RainStreaks``, each one keeps falling from one moment to the next. Those further away
    than ``furthest`` are left out, as they are much smaller than a pixel. Each is ``brightness``
    times as bright as the brightest tenth of the image. ``Environment.wind`` blows them along. No
    more than ``most`` are drawn, to save time; heavy snow in a wide view has more.

    The settings that begin with ``rain_`` and ``snow_`` are those of ``RainStreaks`` and
    ``SnowFlakes``.
    """

    group = "environment"
    units: ClassVar = {
        "nearest": "m",
        "furthest": "m",
        "brightness": "1",
        "rain_number": "1",
        "rain_slope": "1",
        "rain_slope_power": "1",
        "rain_smallest": "m",
        "rain_largest": "m",
        "snow_water": "1",
        "snow_fall_speed": "m/s",
        "snow_smallest": "m",
        "snow_largest": "m",
        "most": "1",
    }
    every_step: ClassVar[bool] = True
    nearest: float = 0.3
    furthest: float = 4.0
    brightness: float = 0.9
    rain_number: float = 8000.0
    rain_slope: float = 4.1
    rain_slope_power: float = -0.21
    rain_smallest: float = 0.5e-3
    rain_largest: float = 6e-3
    snow_water: float = 0.5
    snow_fall_speed: float = 1.0
    snow_smallest: float = 2e-3
    snow_largest: float = 8e-3
    most: int = 20_000

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        rain, snow = (float(ctx.env[k].mean()) for k in ("rain", "snow"))
        if rain <= 0 and snow <= 0:
            return x
        rng = ctx.rng  # the same drops every time
        sky = np.quantile(x[::4, ::4], 0.9)
        layer = np.zeros(ctx.shape, dtype=np.float32)
        if rain > 0:
            sizes = self.rain_smallest, self.rain_largest
            shape = self.rain_number, self.rain_slope, self.rain_slope_power
            self._fall(layer, ctx, rng, *_raindrops(rain, *shape, *sizes))
        if snow > 0:
            sizes = self.snow_smallest, self.snow_largest
            flakes = _snowflakes(snow, self.snow_water, self.snow_fall_speed, *sizes)
            self._fall(layer, ctx, rng, *flakes)
        if ctx.depth is not None:
            layer *= ctx.depth > self.furthest / 2
        layer = gaussian_filter(layer, 0.4)[..., None]
        return x + layer * (self.brightness * sky - x)

    def _fall(self, layer, ctx, rng, density, size, speed) -> None:
        h, w = ctx.shape
        # A box that holds the view. What leaves on one side comes back on the other, elsewhere.
        half = self.furthest * np.array([0.5, 0.55 * w / ctx.focal, 0.55 * h / ctx.focal])
        n = int(min(rng.poisson(density * np.prod(2 * half)), int(self.most)))
        width = size(rng.random(n))
        start, moved = rng.random((n, 3)), np.empty((n, 3))
        for axis in range(3):
            moved[:, axis] = ctx.blown[axis] - ctx.travel[axis]
        moved[:, 2] -= speed(width) * ctx.t.mean()
        place = start + moved / (2 * half)
        turns = np.floor(place)
        # A new place across the view each time it falls through.
        place[:, 1] += 0.618 * turns[:, 2]
        place = (place - np.floor(place)) * 2 * half
        z = place[:, 0]
        seen = z > self.nearest
        z, width = z[seen], width[seen]
        across, up = (place[seen, i] - half[i] for i in (1, 2))
        column = (w - 1) / 2 - ctx.focal * across / z
        row = (h - 1) / 2 - ctx.focal * up / z
        wind = ctx.env["wind"].mean(axis=0)
        # How far it moves in the image during this step, down and right.
        down = -ctx.focal * (wind[2] - speed(width) - ctx.velocity[2]) / z * ctx.exposure
        right = -ctx.focal * (wind[1] - ctx.velocity[1]) / z * ctx.exposure
        length = np.hypot(down, right)
        thick = ctx.focal * width / z
        cover = np.minimum(thick / np.maximum(length, 1e-6), 1) * np.minimum(thick, 1)
        radius = np.clip(np.round((thick - 1) / 2), 0, 12).astype(int)
        steps = np.ceil(np.minimum(length, h) / np.maximum(thick, 1)).astype(int) + 1
        which = np.repeat(np.arange(len(z)), steps)
        first = np.repeat(np.cumsum(steps) - steps, steps)
        along = (np.arange(len(which)) - first + 0.5) / steps[which] - 0.5
        rows, columns = row[which] + along * down[which], column[which] + along * right[which]
        for r in np.unique(radius[which]):
            here = radius[which] == r
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if dx * dx + dy * dy > r * r + 0.5:
                        continue
                    y = np.round(rows[here] + dy).astype(int)
                    u = np.round(columns[here] + dx).astype(int)
                    inside = (y >= 0) & (y < h) & (u >= 0) & (u < w)
                    amount = cover[which][here][inside]
                    np.maximum.at(layer, (y[inside], u[inside]), amount.astype(np.float32))


# Events


@dataclass(frozen=True)
class EventJitter(Stage):
    """Time that the electronics of a pixel need to send an event, which differs every time.

    It comes on top of ``PixelSpeed`` and the queue for reading, which depend on the scene.
    """

    group = "system"
    units: ClassVar = {"delay": "s", "sigma": "s"}
    delay: float = 0.0
    sigma: float = 0.0

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        x = x.copy()
        extra = self.sigma * ctx.frame_rng().standard_normal(len(x))
        x[:, 0] += np.maximum(self.delay + extra, 0)
        return x


@dataclass(frozen=True)
class LostEvents(Stage):
    """Single events that the readout drops, at random."""

    group = "system"
    units: ClassVar = {"share": "1"}
    share: float

    def apply(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        return x[ctx.frame_rng().random(len(x)) >= self.share]
