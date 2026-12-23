"""Add your own physics to the IMU, and make a new kind of sensor."""

from dataclasses import dataclass

import numpy as np

from noisyboi import ChannelSpec, Environment, Sensor, Stage, parse
from noisyboi.units import G


@dataclass(frozen=True)
class LeverArm(Stage):
    """The accelerometer sits away from the centre of rotation, so turning adds acceleration."""

    group = "intrinsic"
    live = True  # also works one step at a time, as ctx.slope takes care of that
    units = {"position": "m"}
    position: list[float]

    def apply(self, x, ctx):
        rate = ctx.need("gyro", self)
        turning = ctx.slope(rate)
        return x + np.cross(turning, self.position) + np.cross(rate, np.cross(rate, self.position))


@dataclass(frozen=True)
class Barometer(Sensor):
    specs = {"pressure": ChannelSpec(axes=1, unit="Pa")}


@dataclass(frozen=True)
class PropellerWash(Stage):
    """Air that a propeller blows past the sensor lowers the pressure it reads."""

    group = "environment"
    coefficient: float

    def apply(self, x, ctx):
        return x - self.coefficient * ctx.env["propeller_wash"][:, None] ** 2


IMU_CONFIG = """
sensor: IMU
gyro:
accel:
  errors:
    - LeverArm: {position: [0.1 m, 0 m, 0 m]}
    - WhiteNoise: {density: 0.23 mg/sqrt(Hz)}
"""

BAROMETER_CONFIG = """
sensor: Barometer
pressure:
  errors:
    - PropellerWash: {coefficient: 0.6}
    - WhiteNoise: {density: 0.2}
"""

t = np.arange(0, 10, 0.01)
spin = np.tile([0, 0, 2.0], (len(t), 1))
gravity = np.tile([0, 0, G], (len(t), 1))

imu = parse(IMU_CONFIG, custom=[LeverArm])
out = imu.apply(t, gyro=spin, accel=gravity, seed=0)
print("Extra acceleration from the lever arm:", out.accel.errors["LeverArm"].mean(axis=0).round(3))

barometer = parse(BAROMETER_CONFIG, custom=[Barometer, PropellerWash])
env = Environment(extra={"propeller_wash": 8})  # m/s, a condition the library doesn't know
out = barometer.apply(t, pressure=np.full(len(t), 101325.0), env=env)
error = (out.pressure.values - 101325).mean().round(1)
print("Pressure error in 8 m/s of propeller wash:", error, "Pa")
