"""Drive a car with an IMU and a GNSS receiver through a tunnel, on the same clean motion."""

import numpy as np

from noisyboi import Series, load, vehicles
from noisyboi.units import DEG, G

# Clean data: 3 minutes at 100 Hz, on a straight road. Replace this with your own.
t = np.arange(0, 180, 1 / 100)
speed = np.interp(t, [0, 10, 20, 180], [0, 0, 20, 20])  # waits, then drives at 72 km/h
velocity = np.outer(speed, [1, 0, 0])
position = np.cumsum(velocity, axis=0) / 100
gyro = np.zeros((len(t), 3))
accel = np.column_stack([np.gradient(speed, t), 0 * t, G + 0 * t])  # forward, left, up

env = vehicles.car(
    speed=Series(t, speed),
    road="paved",
    temperature=Series([0, 180], [15, 25]),  # the cabin warms up
    sky_mask=Series([0, 100, 100.1, 130, 130.1, 180], np.array([10, 10, 90, 90, 10, 10]) * DEG),
)

imu = load("adis16448", vehicle="car").apply(t, gyro=gyro, accel=accel, env=env, seed=1)
gnss = load("neo_m8n", vehicle="car").apply(
    t, position=position, velocity=velocity, env=env, seed=1
)

shaking = imu.accel.errors["Vibration"][:, 2]
print(f"Up and down shaking: {shaking[t < 10].std():.2f} m/s^2 waiting, ", end="")
print(f"{shaking[t > 20].std():.2f} m/s^2 driving")

fix = gnss.position
last = fix.t_true[fix.delivered & (fix.t_true < 125)].max()
print(f"The tunnel starts at 100 s, and the receiver reports positions until {last:.1f} s")
