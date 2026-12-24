import dataclasses
import warnings

import numpy as np
import pytest

from noisyboi import IMU, Channel, Environment, Pipeline, Series, SineVibration, Transport, load
from noisyboi.errors import Bias, WhiteNoise
from noisyboi.units import DEG, G

HARSH = Environment(temperature=45, vibration=SineVibration(150, 5), supply_deviation=0.1)


@pytest.fixture
def data(motion):
    t, gyro, accel = motion
    mag = 5e-5 * np.column_stack([np.cos(t), np.sin(t), np.ones_like(t)]) / np.sqrt(2)
    return {"t": t, "gyro": gyro, "accel": accel, "mag": mag}


def gyro_only(*stages):
    return IMU({"gyro": Channel(Pipeline(stages))})


def test_no_errors_returns_the_input(data):
    imu = IMU({name: Channel() for name in ("gyro", "accel", "mag")}, internal_rate=1000)
    out = imu.apply(**data)
    for name in out:
        np.testing.assert_allclose(out[name].values, data[name], atol=1e-12)
        np.testing.assert_array_equal(out[name].t, data["t"])
        assert out[name].delivered.all()


def test_input_is_not_modified(data):
    copies = {name: x.copy() for name, x in data.items()}
    load().apply(**data, env=HARSH)
    for name, copy in copies.items():
        np.testing.assert_array_equal(data[name], copy)


@pytest.mark.parametrize("rate", [None, 100, 51.2])
def test_recorded_errors_add_up(data, rate):
    imu = dataclasses.replace(load(), transport=Transport())
    channels = {k: dataclasses.replace(c, output_rate=rate) for k, c in imu.channels.items()}
    out = dataclasses.replace(imu, channels=channels).apply(**data, env=HARSH, seed=3)
    for result in out.values():
        np.testing.assert_allclose(
            sum(result.errors.values()), result.values - result.clean, atol=1e-9
        )


@pytest.mark.parametrize("name", ["adis16448", "bmi088", "bmi160"])
def test_every_error_changes_the_data(data, name):
    """No error in a built-in file is set to zero."""
    imu = load(name)
    env = dataclasses.replace(
        HARSH,
        temperature=Series([0, 20], [30, 45]),
        angular_vibration=0.1,
        magnetic_disturbance=1e-6,
    )
    clean = {k: x for k, x in data.items() if k == "t" or k in imu.channels}
    for result in imu.apply(**clean, env=env, seed=0).values():
        silent = {stage for stage, error in result.errors.items() if not error.any()}
        assert silent <= {"Saturation"}
    assert all(getattr(imu.transport, f.name) for f in dataclasses.fields(imu.transport))


@pytest.mark.parametrize("name", ["bmi088", "bmi160"])
def test_every_imu_has_the_same_errors(name):
    for channel, settings in load(name).channels.items():
        names = {s.name for s in settings.pipeline.stages}
        # Only the ADIS16448 slows its output down by averaging.
        assert names == {s.name for s in load().pipeline(channel).stages} - {"Averaging"}


@pytest.mark.parametrize("rate", [409.6, 204.8, 51.2])
def test_a_slower_output_averages_the_noise(rate):
    t = np.arange(0, 60, 1 / rate)
    accel = np.tile([0, 0, G], (len(t), 1))
    out = load().apply(t, gyro=0 * accel, accel=accel, seed=1)
    gyro = out.gyro.received()["values"]
    white = np.diff(gyro, axis=0).std() / np.sqrt(2)
    assert white == pytest.approx(0.0135 * DEG * np.sqrt(rate / 2), rel=0.12)


def test_seed_controls_the_result(data):
    first, same, other = (load().apply(**data, seed=s).mag.values for s in (1, 1, 2))
    np.testing.assert_array_equal(first, same)
    assert not np.allclose(first, other)


def test_removing_a_stage_leaves_other_noise_alone(data):
    both = gyro_only(Bias(0.1), WhiteNoise(0.01))
    one = both.with_pipeline("gyro", both.pipeline("gyro").without("Bias"))
    noise = [i.apply(data["t"], gyro=data["gyro"], seed=1).gyro.errors for i in (both, one)]
    np.testing.assert_allclose(noise[0]["WhiteNoise"], noise[1]["WhiteNoise"])


def test_only_keeps_the_chosen_groups():
    imu = dataclasses.replace(load(), transport=Transport(delay=1))
    kept = imu.only("intrinsic")
    assert {s.group for c in kept.channels.values() for s in c.pipeline.stages} == {"intrinsic"}
    assert kept.transport == Transport() and imu.only("system").transport.delay == 1
    with pytest.raises(ValueError, match="Unknown"):
        imu.only("weather")


def test_only_keeps_errors_by_name():
    imu = dataclasses.replace(load(), transport=Transport(delay=1))
    kept = imu.only("Bias", "WhiteNoise")
    names = {s.name for c in kept.channels.values() for s in c.pipeline.stages}
    assert names == {"Bias", "WhiteNoise"} and kept.transport == Transport()
    assert imu.only("Bias", "Transport").transport.delay == 1


def test_a_series_on_another_clock_warns():
    env = Environment(temperature=Series([0, 10], [20, 40]))
    with pytest.warns(UserWarning, match="same clock"):
        env.sample(np.array([1800.0, 1801.0]), 0)["temperature"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        env.sample(np.array([5.0, 15.0]), 0)["temperature"]
        env.sample(np.array([12.0]), 0)["temperature"]


def test_channels_can_have_their_own_rates(data):
    channels = {"gyro": Channel(), "accel": Channel(), "mag": Channel(output_rate=50)}
    link = Transport(dropout=0.2)
    out = IMU(channels, link, internal_rate=1000).apply(**data, seed=0)
    assert len(out.gyro.t) == 4000 and len(out.mag.t) == 1000
    np.testing.assert_allclose(np.diff(out.mag.t), 0.02)
    # The gyro and accelerometer share packets, so they lose the same ones.
    np.testing.assert_array_equal(out.gyro.delivered, out.accel.delivered)


def test_lost_packets_are_nan_and_left_out_of_received(data):
    out = dataclasses.replace(load(), transport=Transport(dropout=0.2)).apply(**data, seed=0).mag
    assert np.isnan(out.values[~out.delivered]).all()
    received = out.received()
    assert len(received["t"]) == out.delivered.sum() < len(out.t)
    assert np.isfinite(received["values"]).all()


def test_missing_channels(data):
    t, gyro, accel = data["t"], data["gyro"], data["accel"]
    assert list(load().apply(t, gyro=gyro, accel=accel)) == ["gyro", "accel"]
    with pytest.raises(ValueError, match="GSensitivity needs clean accel"):
        load().apply(t, gyro=gyro)
    with pytest.raises(ValueError, match="has no.*mag"):
        load("bmi088").apply(**data)
    with pytest.raises(ValueError, match="at least one"):
        load().apply(t)


def test_bad_input_is_refused(data):
    t, accel, mag = data["t"], data["accel"], data["mag"]
    imu = load()
    with pytest.raises(ValueError, match="shape"):
        imu.apply(t, accel=accel[:-1])
    with pytest.raises(ValueError, match="NaN"):
        imu.apply(t, accel=accel * np.nan)
    with pytest.raises(ValueError, match="evenly spaced"):
        imu.apply(np.where(t > 5, t + 1, t), accel=accel)
    with pytest.warns(UserWarning, match="gravity"):
        imu.apply(t, accel=accel * 0)
    with pytest.warns(UserWarning, match="tesla"):
        imu.apply(t, mag=mag * 1e6)


def test_pipeline_editing():
    pipeline = Pipeline([Bias(0.1), WhiteNoise(0.01)])
    assert pipeline.replace(Bias(0.2)).stages[0].offset == 0.2
    assert pipeline.stages[0].offset == 0.1
    with pytest.raises(KeyError, match="No stage named"):
        pipeline.without("Drift")
    with pytest.raises(ValueError, match="unique"):
        pipeline.insert_after("Bias", Bias(1))
