"""Each error model against the value theory predicts."""

from dataclasses import replace

import numpy as np
import pytest

from noisyboi import (
    IMU,
    Channel,
    Environment,
    Pipeline,
    Random,
    RandomVibration,
    Series,
    SineVibration,
    Transport,
    allan_deviation,
    load,
)
from noisyboi import errors as e
from noisyboi.units import DPH, DPS, GAUSS, MG, UG, G


def at(times, deviations, tau):
    return np.exp(np.interp(np.log(tau), np.log(times), np.log(deviations.mean(axis=1))))


class One:
    """An IMU with one channel under test. Returns that channel's result."""

    def __init__(self, channel, *stages, **settings):
        self.channel = channel
        self.imu = IMU({channel: Channel(Pipeline(stages)), "accel": Channel()}, **settings)
        if channel == "accel":
            self.imu = IMU({channel: Channel(Pipeline(stages))}, **settings)

    def apply(self, t, gyro, accel, env=None, seed=None):
        data = {"accel": accel} if self.channel == "accel" else {"gyro": gyro, "accel": accel}
        return self.imu.apply(t, **data, env=env, seed=seed)[self.channel]


def gyro_with(*stages, **settings):
    return One("gyro", *stages, **settings)


def accel_with(*stages, **settings):
    return One("accel", *stages, **settings)


def test_white_noise_density(still):
    out = gyro_with(e.WhiteNoise(0.01)).apply(*still(1000, 100), seed=0)
    assert out.values.std() == pytest.approx(0.01 * np.sqrt(50), rel=0.02)
    times, deviation = allan_deviation(out.values, 100)
    assert at(times, deviation, 1.0) == pytest.approx(0.01 / np.sqrt(2), rel=0.05)


def test_bias_instability_floor(still):
    out = gyro_with(e.BiasInstability(1.0)).apply(*still(20000, 10), seed=0)
    times, deviation = allan_deviation(out.values, 10)
    for tau in (3, 30, 300):
        assert at(times, deviation, tau) == pytest.approx(0.664, rel=0.12)


def test_allan_deviation_refuses_lost_packets():
    with pytest.raises(ValueError, match="lost packets"):
        allan_deviation([0, 1, np.nan] * 5, 100)


def test_random_walk_slope(still):
    out = gyro_with(e.RandomWalk(0.1)).apply(*still(20000, 10), seed=0)
    times, deviation = allan_deviation(out.values, 10)
    for tau in (3, 30):
        assert at(times, deviation, tau) == pytest.approx(0.1 * np.sqrt(tau / 3), rel=0.1)


def test_random_coefficients_have_the_right_spread(still):
    data = still(0.1, 100)
    imu = gyro_with(e.Bias(Random(0.5, mean=2)))
    biases = np.array([imu.apply(*data, seed=s).values[0] for s in range(1000)])
    assert biases.mean() == pytest.approx(2, abs=0.05)
    assert biases.std() == pytest.approx(0.5, rel=0.05)


def test_scale_and_cross_axis(motion):
    t, gyro, accel = motion
    out = gyro_with(e.ScaleFactor([0.1, 0, 0])).apply(t, gyro, accel)
    np.testing.assert_allclose(out.values, gyro * [1.1, 1, 1], atol=1e-12)
    leakage = np.zeros((3, 3))
    leakage[0, 2] = 0.05
    out = gyro_with(e.CrossAxis(leakage)).apply(t, gyro, accel)
    np.testing.assert_allclose(out.values[:, 0], gyro[:, 0] + 0.05 * gyro[:, 2], atol=1e-12)
    np.testing.assert_allclose(out.values[:, 1:], gyro[:, 1:], atol=1e-12)


def test_temperature(motion):
    t, gyro, accel = motion
    env = Environment(temperature=Series([0, t[-1]], [25, 45]))
    out = gyro_with(e.TemperatureBias(0.01)).apply(t, gyro, accel, env)
    np.testing.assert_allclose((out.values - gyro)[[0, -1]], [[0] * 3, [0.2] * 3], atol=1e-12)
    out = gyro_with(e.TemperatureScale(0.01)).apply(t, gyro, accel, env)
    np.testing.assert_allclose(out.values[-1], gyro[-1] * 1.2)


def test_temperature_curve(still):
    env = Environment(temperature=45)
    out = gyro_with(e.TemperatureCurve(0.001)).apply(*still(1, 100), env)
    np.testing.assert_allclose(out.values, 0.4)


def test_thermal_hysteresis_depends_on_direction(still):
    t, gyro, accel = still(40, 100)
    env = Environment(temperature=Series([0, 20, 40], [20, 30, 20]))
    out = gyro_with(e.ThermalHysteresis(0.1, width=1)).apply(t, gyro, accel, env)
    np.testing.assert_allclose(out.values[[0, 100, 1000]], [[0] * 3, [0.05] * 3, [0.1] * 3])
    np.testing.assert_allclose(out.values[[2200, 3000]], [[0] * 3, [-0.1] * 3], atol=1e-12)
    steady = gyro_with(e.ThermalHysteresis(0.1)).apply(t, gyro, accel, Environment(temperature=60))
    assert not steady.values.any()


def test_warm_up_fades(still):
    out = gyro_with(e.WarmUp(0.1, time_constant=10)).apply(*still(100, 10))
    np.testing.assert_allclose(out.values[[0, 100]], [[0.1] * 3, [0.1 / np.e] * 3])
    assert np.abs(out.values[-1]).max() < 1e-4


def test_scale_asymmetry(motion):
    t, gyro, accel = motion
    out = gyro_with(e.ScaleAsymmetry(0.01)).apply(t, gyro, accel).values
    np.testing.assert_allclose(out, np.where(gyro > 0, 1.01, 0.99) * gyro)


def test_size_effect_is_the_centripetal_pull():
    t = np.arange(100) / 100
    gyro, accel = np.tile([0, 0, 10.0], (100, 1)), np.tile([0, 0, G], (100, 1))
    stage = e.SizeEffect([[0.002, 0, 0], [0, -0.001, 0], [0, 0, 0.005]])
    imu = IMU({"gyro": Channel(), "accel": Channel(Pipeline([stage]))})
    out = imu.apply(t, gyro=gyro, accel=accel).accel.values
    np.testing.assert_allclose(out, accel + [-0.2, 0.1, 0], atol=1e-12)
    np.testing.assert_array_equal(imu.apply(t, accel=accel).accel.values, accel)


def test_size_effect_when_the_rotation_speeds_up():
    t = np.arange(100) / 100
    gyro, accel = np.outer(t, [0, 0, 0.1]), np.tile([0, 0, G], (100, 1))
    stage = e.SizeEffect([[0, 2, 0], [0, 0, 0], [0, 0, 0]])
    imu = IMU({"gyro": Channel(), "accel": Channel(Pipeline([stage]))})
    out = imu.apply(t, gyro=gyro, accel=accel).accel.values
    np.testing.assert_allclose(out[:, 0], -0.2)  # -(0.1 rad/s^2) * 2 m


def test_g_sensitivity(still):
    out = gyro_with(e.GSensitivity(0.1 * DPS / G)).apply(*still(1, 100))
    np.testing.assert_allclose(out.values[0], [0, 0, 0.1 * DPS], atol=1e-12)


def test_vibration_rectification(still):
    env = Environment(vibration=SineVibration(100, [2, 0, 0]))
    imu = gyro_with(e.VibrationRectification(0.01), internal_rate=2000)
    out = imu.apply(*still(5, 100), env)
    assert out.values.mean() == pytest.approx(0.01 * 2, rel=0.02)  # mean square of 2 sin is 2


def test_vibration_folds_down_to_a_low_frequency(still):
    imu = accel_with(e.Vibration(), internal_rate=2000)
    out = imu.apply(*still(20, 100), Environment(vibration=SineVibration(103, 1)))
    spectrum = np.abs(np.fft.rfft(out.values[:, 0]))
    assert np.fft.rfftfreq(len(out.t), 0.01)[spectrum.argmax()] == pytest.approx(3, abs=0.1)


def test_random_vibration(still):
    imu = accel_with(e.Vibration())
    out = imu.apply(*still(20, 1000), Environment(vibration=RandomVibration(50, 200, 3)))
    x = out.values[:, 0]
    power = np.abs(np.fft.rfft(x)) ** 2
    frequency = np.fft.rfftfreq(len(x), 1e-3)
    assert x.std() == pytest.approx(3, rel=0.01)
    assert power[(frequency >= 50) & (frequency <= 200)].sum() / power.sum() > 0.999


def test_vibration_too_fast_to_simulate(still):
    with pytest.raises(ValueError, match="internal_rate"):
        accel_with(e.Vibration()).apply(*still(1, 100), Environment(vibration=SineVibration(80, 1)))


def test_bandwidth(still):
    t, _, accel = still(20, 1000)
    gyro = np.sin(2 * np.pi * 50 * t)[:, None] * np.ones(3)
    out = gyro_with(e.Bandwidth(50)).apply(t, gyro, accel)
    assert np.abs(out.values[5000:]).max() == pytest.approx(np.sqrt(0.5), rel=0.01)
    steady = gyro_with(e.Bandwidth(50)).apply(t, gyro * 0 + 7, accel)
    np.testing.assert_allclose(steady.values, 7)


def test_saturation_and_quantization(motion):
    t, gyro, accel = motion
    out = gyro_with(e.Saturation(0.5), e.Quantization(0.1)).apply(t, gyro, accel)
    assert np.abs(out.values).max() == pytest.approx(0.5)
    np.testing.assert_allclose(out.values / 0.1, np.round(out.values / 0.1), atol=1e-9)


def test_transport_timing():
    t = np.arange(20000) / 100
    link = Transport(clock_offset=1, clock_drift=50e-6, delay=0.02, delay_jitter=0.005)
    stamps, arrival, delivered = link.apply(t, np.random.default_rng(0))
    np.testing.assert_allclose(stamps, 1 + t * (1 + 50e-6))
    assert (arrival - t).min() >= 0.02 - 1e-9
    assert (arrival - t).mean() == pytest.approx(0.025, abs=0.002)
    assert np.all(np.diff(arrival) >= 0) and delivered.all()


def test_all_channels_share_one_random_clock():
    channels = {"gyro": Channel(), "accel": Channel(output_rate=50)}
    imu = IMU(channels, Transport(clock_offset=Random(1), clock_drift=Random(1e-3)))
    t = np.arange(1000) / 100
    data = {"gyro": np.zeros((1000, 3)), "accel": np.tile([0, 0, G], (1000, 1))}
    errors = []
    for seed in (0, 1):
        out = imu.apply(t, **data, seed=seed)
        gyro, accel = (c.t - c.t_true for c in (out.gyro, out.accel))
        np.testing.assert_allclose(accel, gyro[::2])
        errors.append(gyro)
    assert abs(errors[0][0] - errors[1][0]) > 0.01
    assert np.ptp(errors[0]) > 0


@pytest.mark.parametrize("burst", [1, 5])
def test_dropout_rate_and_burst(burst):
    link = Transport(dropout=0.1, burst=burst)
    _, _, delivered = link.apply(np.arange(200000) / 100, np.random.default_rng(0))
    lost = ~delivered
    bursts = np.sum(lost[1:] & delivered[:-1])
    assert lost.mean() == pytest.approx(0.1, rel=0.05)
    assert lost.sum() / bursts == pytest.approx(burst, rel=0.15)


def test_ramp_and_supply(still):
    out = gyro_with(e.Ramp(0.1)).apply(*still(10, 100))
    assert out.values[-1, 0] == pytest.approx(0.1 * 9.99)
    env = Environment(supply_deviation=-0.5)
    np.testing.assert_allclose(gyro_with(e.SupplyBias(0.2)).apply(*still(1, 100), env).values, -0.1)
    t, gyro, accel = still(1, 100)
    out = gyro_with(e.SupplyScale(0.02)).apply(t, gyro + 1, accel, env)
    np.testing.assert_allclose(out.values, 0.99)


def test_nonlinearity_at_full_scale(still):
    t, gyro, accel = still(1, 100)
    stage = e.Nonlinearity(0.01, full_scale=20)
    np.testing.assert_allclose(gyro_with(stage).apply(t, gyro + 20, accel).values, 20.2)
    np.testing.assert_allclose(gyro_with(stage).apply(t, gyro + 10, accel).values, 10.05)


def test_frame_misalignment_keeps_length(motion):
    t, gyro, accel = motion
    out = gyro_with(e.FrameMisalignment([0, 0, np.pi / 2])).apply(t, gyro, accel)
    np.testing.assert_allclose(out.values[:, 0], gyro[:, 1], atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(out.values, axis=1), np.linalg.norm(gyro, axis=1))


def test_iron_turns_a_sphere_into_a_shifted_ellipsoid():
    rng = np.random.default_rng(0)
    field = rng.standard_normal((5000, 3))
    field *= 50e-6 / np.linalg.norm(field, axis=1, keepdims=True)
    soft, hard = np.diag([0.1, 0, -0.1]), np.array([5e-6, 0, -2e-6])
    imu = IMU({"mag": Channel(Pipeline([e.SoftIron(soft), e.HardIron(hard)]))})
    out = imu.apply(np.arange(5000) / 50, mag=field).mag.values
    radius = np.linalg.norm((out - hard) / [1.1, 1, 0.9], axis=1)
    np.testing.assert_allclose(radius, 50e-6)


def test_magnetic_disturbance():
    env = Environment(magnetic_disturbance=Series([0, 10], [[0, 0, 0], [1e-6, 0, 0]]))
    imu = IMU({"mag": Channel(Pipeline([e.MagneticDisturbance()]))})
    t = np.arange(101) / 10
    out = imu.apply(t, mag=np.tile([2e-5, 0, 4e-5], (101, 1)), env=env).mag
    np.testing.assert_allclose(out.values[-1], [2.1e-5, 0, 4e-5])


def noise_of(name, still, seconds, rate=None):
    """Still recording, with temperature at the reference."""
    t, gyro, accel = still(seconds, 200)
    clean = {"gyro": gyro, "accel": accel, "mag": np.tile([2e-5, 0, 4e-5], (len(t), 1))}
    imu = load(name)
    channels = {k: replace(c, output_rate=rate) for k, c in imu.channels.items()}
    imu = replace(imu, channels=channels, transport=Transport())
    return imu.apply(t, **{k: clean[k] for k in channels}, seed=0)


def test_bmi088_noise_matches_datasheet(still):
    out = noise_of("bmi088", still, 300)
    # The datasheet gives 0.1 deg/s at 47 Hz; the file uses the 64 Hz filter.
    assert out.gyro.values.std(axis=0) / DPS == pytest.approx(0.1 * np.sqrt(64 / 47), rel=0.1)
    times, deviation = allan_deviation(out.accel.values, 200)
    density = np.sqrt(2) * np.array([np.interp(1, times, d) for d in deviation.T])
    np.testing.assert_allclose(density / UG, [160, 160, 190], rtol=0.2)


def test_adis16448_noise_matches_datasheet(still):
    out = noise_of("adis16448", still, 1200, rate=819.2)
    assert out.gyro.values.std(axis=0) / DPS == pytest.approx(0.27, rel=0.15)
    assert out.accel.values.std(axis=0) / MG == pytest.approx(5.1, rel=0.15)
    assert out.mag.values.std(axis=0) / GAUSS * 1e3 == pytest.approx(2.4, rel=0.15)
    times, deviation = allan_deviation(out.gyro.values, 819.2)
    walk = at(times, deviation, 1) / DPS * 60
    assert walk == pytest.approx(0.66, rel=0.15)  # deg/sqrt(h)
    # At 30 s the drift floor (14.5 deg/h) still has some white noise on top. Longer averaging
    # times have too few samples in this recording to be a reliable check.
    white = 0.0135 / np.sqrt(2) * 3600 / np.sqrt(30)
    assert at(times, deviation, 30) / DPH == pytest.approx(np.hypot(14.5, white), rel=0.15)
