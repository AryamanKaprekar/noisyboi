"""Errors that come from the sensing element itself."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.signal import sosfilt, sosfreqz
from scipy.spatial.transform import Rotation

from ..core.params import Param, resolve
from ..core.stage import Context, Stage


@dataclass(frozen=True)
class Bias(Stage):
    """Constant offset. Use ``Random`` for one that differs on every run."""

    group = "intrinsic"
    live = True
    units = {"offset": "x"}
    offset: Param

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        return x + resolve(self.offset, ctx.rng, (x.shape[1],))


@dataclass(frozen=True)
class ScaleFactor(Stage):
    """Gain error as a fraction, so 0.01 reads 1 % high."""

    group = "intrinsic"
    live = True
    units = {"error": "1"}
    error: Param

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        return x * (1 + resolve(self.error, ctx.rng, (x.shape[1],)))


@dataclass(frozen=True)
class ScaleAsymmetry(Stage):
    """Different gain for positive and negative signals: 0.01 reads +1 as 1.01 and -1 as -0.99."""

    group = "intrinsic"
    live = True
    units = {"error": "1"}
    error: Param

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        return x + resolve(self.error, ctx.rng, (x.shape[1],)) * np.abs(x)


@dataclass(frozen=True)
class CrossAxis(Stage):
    """Leakage between axes, as a fraction: ``leakage[i, j]`` is how much of j shows up in i.

    This covers both misaligned axes and electrical cross-talk. The diagonal is ignored.
    """

    group = "intrinsic"
    live = True
    units = {"leakage": "1"}
    leakage: Param

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        k = x.shape[1]
        matrix = resolve(self.leakage, ctx.rng, (k, k)) * (1 - np.eye(k))
        return x + x @ matrix.T


@dataclass(frozen=True)
class WhiteNoise(Stage):
    """Broadband noise.

    ``density`` is the datasheet's one-sided noise density in units/sqrt(Hz), for which the RMS
    after a filter is density * sqrt(bandwidth). Angular random walk is density / sqrt(2).
    """

    group = "intrinsic"
    live = True
    units = {"density": "x/sqrt(Hz)"}
    density: ArrayLike

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        sigma = np.asarray(self.density) * np.sqrt(ctx.rate / 2)
        return x + sigma * ctx.step_rng().standard_normal(x.shape)


@dataclass(frozen=True)
class BiasInstability(Stage):
    """Slow bias wander with a 1/f spectrum.

    ``coefficient`` is B in IEEE Std 952. The flat part of the Allan deviation, which datasheets
    call in-run bias stability, sits at 0.664 B.
    """

    group = "intrinsic"
    live = True
    units = {"coefficient": "x"}
    coefficient: ArrayLike

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        if ctx.live:
            return x + np.asarray(self.coefficient) * self._go_on(x.shape, ctx)
        # Shape white noise in the frequency domain. Making twice the length needed avoids the
        # start and end of the result matching up, as the FFT is periodic.
        n = next_fast_len(2 * len(x), real=True)
        frequency = rfftfreq(n, 1 / ctx.rate)
        gain = np.zeros(len(frequency))
        gain[1:] = np.sqrt(ctx.rate / (2 * np.pi * frequency[1:]))
        flicker = np.empty_like(x)
        for axis in range(x.shape[1]):
            flicker[:, axis] = irfft(gain * rfft(ctx.rng.standard_normal(n)), n)[: len(x)]
        return x + np.asarray(self.coefficient) * flicker

    def _go_on(self, shape: tuple[int, int], ctx: Context) -> np.ndarray:
        """The next piece of the same noise, from a filter that starts at rest."""
        sos = _flicker_filter(ctx.rate)
        state = ctx.memory.get("state", np.zeros((len(sos), 2, shape[1])))
        noise = ctx.step_rng().standard_normal(shape)
        flicker, ctx.memory["state"] = sosfilt(sos, noise, axis=0, zi=state)
        return flicker


@lru_cache
def _flicker_filter(rate: float) -> np.ndarray:
    """Turns white noise into 1/f noise with a coefficient of one, down to waves of 11 days.

    Steps between flat and falling stretches, close together, follow the slope of 1/f.
    """
    ratio = 4.0  # between one stretch and the next; the result stays within 1 % of 1/f
    top, bottom = np.pi * rate, 2 * np.pi * 1e-6  # rad/s
    corners = top / ratio ** np.arange(math.ceil(math.log(top / bottom, ratio)) + 1)
    sos = np.zeros((len(corners), 6))
    sos[:, [0, 3]] = 1
    sos[:, 1] = -np.exp(-corners / rate)
    sos[:, 4] = -np.exp(-corners / math.sqrt(ratio) / rate)
    middle = math.sqrt(top * bottom)
    size = abs(sosfreqz(sos, [middle / rate])[1][0])
    sos[0, :3] *= math.sqrt(rate / middle) / size
    return sos


@dataclass(frozen=True)
class RandomWalk(Stage):
    """Bias that accumulates random steps, in units/s/sqrt(Hz) (K in IEEE Std 952)."""

    group = "intrinsic"
    live = True
    units = {"coefficient": "x/s/sqrt(Hz)"}
    coefficient: ArrayLike

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        steps = ctx.step_rng().standard_normal(x.shape) / np.sqrt(ctx.rate)
        steps[0] = steps[0] + ctx.memory["walk"] if "walk" in ctx.memory else 0
        walk = np.cumsum(steps, axis=0)
        ctx.memory["walk"] = walk[-1]
        return x + np.asarray(self.coefficient) * walk


@dataclass(frozen=True)
class Ramp(Stage):
    """Bias that grows steadily with time (R in IEEE Std 952)."""

    group = "intrinsic"
    live = True
    units = {"slope": "x/s"}
    slope: Param

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        slope = resolve(self.slope, ctx.rng, (x.shape[1],))
        return x + slope * ctx.elapsed[:, None]


@dataclass(frozen=True)
class Nonlinearity(Stage):
    """Curved response. The error grows with the square of the signal.

    It reaches ``error`` (a fraction of ``full_scale``) when the signal is at full scale.
    """

    group = "intrinsic"
    live = True
    units = {"error": "1", "full_scale": "x"}
    error: Param
    full_scale: float

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        error = resolve(self.error, ctx.rng, (x.shape[1],))
        return x + error * self.full_scale * (x / self.full_scale) ** 2


@dataclass(frozen=True)
class FrameMisalignment(Stage):
    """The whole sensor is mounted slightly rotated, by an angle about each of its axes."""

    group = "intrinsic"
    live = True
    units = {"angles": "rad"}
    angles: Param

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        return Rotation.from_rotvec(resolve(self.angles, ctx.rng, (3,))).inv().apply(x)


@dataclass(frozen=True)
class SizeEffect(Stage):
    """The three accelerometers sit at slightly different places, so rotation affects each.

    Row i of ``positions`` is where axis i is measured, in metres from the point that the clean
    data describes. Needs clean ``gyro`` data, and adds nothing if you pass none.
    """

    group = "intrinsic"
    live = True
    units = {"positions": "m"}
    positions: Param

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        if "gyro" not in ctx.clean:
            return x
        rate = ctx.clean["gyro"] + ctx.env["angular_vibration"]
        turning = ctx.slope(rate) if ctx.live else np.gradient(rate, 1 / ctx.rate, axis=0)
        extra = np.empty_like(x)
        for axis, place in enumerate(resolve(self.positions, ctx.rng, (3, 3))):
            pull = np.cross(turning, place) + np.cross(rate, np.cross(rate, place))
            extra[:, axis] = pull[:, axis]
        return x + extra
