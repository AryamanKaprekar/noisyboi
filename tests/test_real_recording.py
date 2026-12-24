"""The simulated BMI160 against a real one. The source is named in the reference file."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from noisyboi import Channel, Pipeline, Transport, allan_deviation, load
from noisyboi.units import DPH, UG, G

REFERENCE = Path(__file__).parent / "reference" / "bmi160_allan_deviation.csv"
SLOW = ("WhiteNoise", "BiasInstability", "RandomWalk")


def simulate(imu, seconds, rate, seed):
    t = np.arange(int(seconds * rate)) / rate
    still = np.zeros((len(t), 3))
    out = imu.apply(t, gyro=still, accel=still + [0, 0, G], seed=seed)
    return allan_deviation(np.hstack([out.gyro.values, out.accel.values]), rate, 60)


def test_noise_and_drift_match_a_real_bmi160():
    real = np.loadtxt(REFERENCE, delimiter=",")
    tau, real = real[:, 0], real[:, 1:] * np.array([DPH] * 3 + [UG] * 3)

    imu = replace(load("bmi160"), transport=Transport())
    fast = simulate(imu, 600, 200, seed=0)
    # Hours of drift do not need the fast parts of the sensor.
    drift = {
        name: Channel(Pipeline(s for s in c.pipeline.stages if s.name in SLOW))
        for name, c in imu.channels.items()
    }
    slow_imu = replace(imu, channels=drift, internal_rate=None)
    slow = [simulate(slow_imu, 200_000, 1, seed) for seed in range(6)]
    slow = slow[0][0], np.sqrt(np.mean([d**2 for _, d in slow], axis=0))

    for axis in range(6):
        for (times, deviation), part in ((fast, tau < 10), (slow, tau >= 10)):
            simulated = np.interp(tau[part], times, deviation[:, axis])
            np.testing.assert_allclose(simulated, real[part, axis], rtol=0.45)


def test_vibration_beyond_the_range_hides_gravity():
    """The chip clips before it filters, so the average of a clipped signal is wrong."""
    from noisyboi import IMU, Environment, MotorVibration
    from noisyboi.errors import Bandwidth, Saturation, Vibration

    stages = [Vibration(), Saturation(4 * G), Bandwidth(60)]
    imu = IMU({"accel": Channel(Pipeline(stages))}, internal_rate=4000)
    t = np.arange(2000) / 200
    accel = np.tile([0, 0, G], (len(t), 1))

    def gravity(rms):
        env = Environment(vibration=MotorVibration(rpm=15500, rms=rms))
        return imu.apply(t, accel=accel, env=env, seed=0).accel.values[:, 2].mean()

    assert gravity(5) == pytest.approx(G, rel=0.01)
    assert gravity(60) < 0.6 * G


def test_motor_vibration_spreads_around_the_rotation_frequency():
    from noisyboi import MotorVibration

    t = np.arange(40_000) / 2000
    x = MotorVibration(rpm=12000, rms=[1, 2, 3]).sample(t, np.random.default_rng(0))
    np.testing.assert_allclose(x.std(axis=0), [1, 2, 3], rtol=0.01)
    power = (np.abs(np.fft.rfft(x, axis=0)) ** 2).sum(axis=1)
    frequency = np.fft.rfftfreq(len(t), 1 / 2000)
    near = (frequency > 150) & (frequency < 250)
    centre = np.average(frequency[near], weights=power[near])
    width = np.sqrt(np.average((frequency[near] - centre) ** 2, weights=power[near]))
    assert centre == pytest.approx(200, rel=0.06)
    assert 0.05 < width / centre < 0.12  # a hexacopter: 0.11
    assert power[near].sum() / power.sum() > 0.9
