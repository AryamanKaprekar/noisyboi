"""Add realistic errors to a made-up drone flight and show which ones matter most."""

from dataclasses import replace

import numpy as np

from noisyboi import Environment, MotorVibration, Series, Transport, load
from noisyboi.units import DPS, UT, G

# Clean data: 60 s at 200 Hz. Replace this with your own.
t = np.arange(0, 60, 1 / 200)
gyro = np.column_stack([0.3 * np.sin(t), 0.2 * np.cos(0.7 * t), 0.1 * np.ones_like(t)])
accel = np.column_stack([0.5 * np.sin(t), 0.5 * np.cos(t), G * np.ones_like(t)])
mag = np.column_stack([20 * np.cos(0.1 * t), -20 * np.sin(0.1 * t), -43 * np.ones_like(t)]) * UT

env = Environment(
    temperature=Series([0, 60], [25, 40]),  # warms up during the flight
    vibration=MotorVibration(rpm=7000, rms=[5, 5.5, 8.5]),  # a typical drone at 40 % throttle
    magnetic_disturbance=Series([0, 30, 31, 60], np.outer([0, 0, 3, 3], [1, 0, 0]) * UT),
)
link = Transport(delay=0.004, delay_jitter=0.001, dropout=0.01, burst=3)

imu = replace(load(), transport=link)  # load("my_sensor.yaml") for your own
noisy = imu.apply(t, gyro=gyro, accel=accel, mag=mag, env=env, seed=1)

for name, unit, label in (("gyro", DPS, "deg/s"), ("accel", 1, "m/s^2"), ("mag", UT, "uT")):
    channel = noisy[name]
    print(f"\n{name}: {channel.delivered.sum()} of {len(channel.t)} packets arrived")
    for stage, error in channel.errors.items():
        rms = np.sqrt(np.mean(error**2, axis=0)).max() / unit
        print(f"  {stage:<24}{rms:10.5f} {label}")
