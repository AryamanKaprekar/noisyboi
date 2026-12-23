"""Errors that the sensor's surroundings cause."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..core.params import Param, Random, resolve
from ..core.stage import Context, Stage


@dataclass(frozen=True)
class Vibration(Stage):
    """Linear vibration of the accelerometer, added to the true motion. Put it first."""

    group = "environment"
    live = True

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        return x + ctx.env["vibration"]


@dataclass(frozen=True)
class AngularVibration(Stage):
    """Angular vibration of the gyro, added to the true motion. Put it first."""

    group = "environment"
    live = True

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        return x + ctx.env["angular_vibration"]


@dataclass(frozen=True)
class TemperatureBias(Stage):
    """Bias proportional to the distance from the reference temperature, in units/degree C."""

    group = "environment"
    live = True
    units = {"coefficient": "x/degC", "reference": "degC"}
    coefficient: Param
    reference: float = 25.0

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        slope = resolve(self.coefficient, ctx.rng, (x.shape[1],))
        return x + slope * (ctx.env["temperature"] - self.reference)[:, None]


@dataclass(frozen=True)
class TemperatureScale(Stage):
    """Gain error proportional to the distance from the reference, in fraction/degree C."""

    group = "environment"
    live = True
    units = {"coefficient": "1/degC", "reference": "degC"}
    coefficient: Param
    reference: float = 25.0

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        slope = resolve(self.coefficient, ctx.rng, (x.shape[1],))
        return x * (1 + slope * (ctx.env["temperature"] - self.reference)[:, None])


@dataclass(frozen=True)
class TemperatureCurve(Stage):
    """Bias proportional to the square of the distance from the reference, in units/degree C^2.

    Add it to ``TemperatureBias`` for a sensor whose bias does not follow a straight line.
    """

    group = "environment"
    live = True
    units = {"coefficient": "x/degC/degC", "reference": "degC"}
    coefficient: Param
    reference: float = 25.0

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        curve = resolve(self.coefficient, ctx.rng, (x.shape[1],))
        return x + curve * (ctx.env["temperature"][:, None] - self.reference) ** 2


@dataclass(frozen=True)
class ThermalHysteresis(Stage):
    """Bias that depends on whether the sensor is heating up or cooling down.

    After the temperature has moved by ``width`` in one direction, the bias is off by ``size``.
    Going the other way takes it to ``-size`` over twice that distance. It starts at zero.
    """

    group = "environment"
    live = True
    units = {"size": "x", "width": "degC"}
    size: Param
    width: float = 0.5

    def __post_init__(self):
        if self.width <= 0:
            raise ValueError("width must be above 0")

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        temperature = ctx.env["temperature"]
        # A follower that is dragged along once the temperature is more than width away from it.
        # Between turning points it only moves one way, so each stretch is a single operation.
        turns = np.flatnonzero(np.diff(np.sign(np.diff(temperature)))) + 2
        edges = [0, *turns, len(temperature)]
        follower = np.empty_like(temperature)
        last = ctx.memory.get("follower", temperature[0])
        for start, stop in zip(edges[:-1], edges[1:], strict=True):
            part = temperature[start:stop]
            follower[start:stop] = np.clip(last, part - self.width, part + self.width)
            last = follower[stop - 1]
        ctx.memory["follower"] = last
        lag = (temperature - follower) / self.width
        return x + resolve(self.size, ctx.rng, (x.shape[1],)) * lag[:, None]


@dataclass(frozen=True)
class WarmUp(Stage):
    """Bias that fades after power-on, while the electronics heat the sensor.

    The data is taken to start at power-on, or a LiDAR to be switched on at ``t = 0``. Leave this
    out for a sensor that is already warm.
    """

    group = "environment"
    live = True
    units = {"offset": "x", "time_constant": "s"}
    offset: Param
    time_constant: float

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        fade = np.exp(-ctx.elapsed / self.time_constant)
        return x + resolve(self.offset, ctx.rng, (x.shape[1],)) * fade[:, None]


@dataclass(frozen=True)
class GSensitivity(Stage):
    """Gyro bias caused by acceleration, including gravity, in (rad/s)/(m/s^2) per axis."""

    group = "environment"
    live = True
    units = {"coefficient": "x/g"}
    coefficient: Param

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        acceleration = ctx.need("accel", self) + ctx.env["vibration"]
        return x + resolve(self.coefficient, ctx.rng, (3,)) * acceleration


@dataclass(frozen=True)
class VibrationRectification(Stage):
    """Bias caused by vibration, proportional to its mean square.

    ``coefficient`` is in units/(m/s^2)^2. The mean square is taken over ``window`` seconds of
    ``Environment.vibration``, summed over the axes. It is centred on each moment, or lies just
    before it in a live sensor.
    """

    group = "environment"
    live = True
    units = {"coefficient": "x/g/g", "window": "s"}
    coefficient: Param
    window: float = 0.1

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        size = max(1, round(self.window * ctx.rate))
        power = np.sum(ctx.env["vibration"] ** 2, axis=1)
        if ctx.live:
            past = ctx.memory.get("past", np.full(size, power[0]))
            power = np.concatenate([past, power])
            ctx.memory["past"] = power[-size:]
            total = np.cumsum(power)
            mean_square = (total[size:] - total[:-size]) / size
        else:
            mean_square = uniform_filter1d(power, size, mode="nearest")
        return x + resolve(self.coefficient, ctx.rng, (x.shape[1],)) * mean_square[:, None]


@dataclass(frozen=True)
class SupplyBias(Stage):
    """Bias proportional to the supply voltage's distance from nominal, in units/V."""

    group = "environment"
    live = True
    units = {"coefficient": "x/V"}
    coefficient: Param

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        slope = resolve(self.coefficient, ctx.rng, (x.shape[1],))
        return x + slope * ctx.env["supply_deviation"][:, None]


@dataclass(frozen=True)
class SupplyScale(Stage):
    """Gain error proportional to the supply voltage's distance from nominal, in fraction/V."""

    group = "environment"
    live = True
    units = {"coefficient": "1/V"}
    coefficient: Param

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        slope = resolve(self.coefficient, ctx.rng, (x.shape[1],))
        return x * (1 + slope * ctx.env["supply_deviation"][:, None])


@dataclass(frozen=True)
class MagneticDisturbance(Stage):
    """Changing outside fields, such as motor currents or steel in a building. Put it first."""

    group = "environment"
    live = True

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        return x + ctx.env["magnetic_disturbance"]


@dataclass(frozen=True)
class SoftIron(Stage):
    """Metal that moves with the sensor bends the field, turning a sphere into an ellipsoid.

    ``distortion`` is the 3x3 matrix by which the field changes, as a fraction. ``Random`` draws
    a symmetric one.
    """

    group = "environment"
    live = True
    units = {"distortion": "1"}
    distortion: Param

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        matrix = resolve(self.distortion, ctx.rng, (3, 3))
        if isinstance(self.distortion, Random):
            matrix = np.triu(matrix) + np.triu(matrix, 1).T
        return x + x @ matrix.T


@dataclass(frozen=True)
class HardIron(Stage):
    """Magnets or magnetised metal that move with the sensor add a constant field."""

    group = "environment"
    live = True
    units = {"offset": "x"}
    offset: Param

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        return x + resolve(self.offset, ctx.rng, (3,))
