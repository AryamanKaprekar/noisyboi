import numpy as np
import pytest
from scipy.signal import resample_poly

from noisyboi import (
    GNSS,
    Channel,
    ConfigError,
    Environment,
    Pipeline,
    Series,
    builtin_configs,
    builtin_text,
    load,
    parse,
    vehicles,
)
from noisyboi.errors import Atmosphere, LostCorrections, Multipath, SignalLoss, TrackingNoise
from noisyboi.units import DEG, G


def one(stage, t, x, env=None, seed=0, **others):
    sensor = GNSS({name: Channel() for name in ("position", *others)})
    sensor = sensor.with_pipeline("position", Pipeline([stage]))
    return sensor.apply(t, position=x, **others, env=env, seed=seed).position


def drive(seconds, speed, rate=5):
    t = np.arange(seconds * rate) / rate
    velocity = np.tile([speed, 0.0, 0.0], (len(t), 1))
    return t, velocity * t[:, None], velocity


def shake(t, seed=0, **settings):
    return vehicles.RoadVibration(**settings).sample(t, np.random.default_rng(seed))


@pytest.mark.parametrize("name", builtin_configs())
def test_every_sensor_loads_for_a_car(name):
    assert load(name, vehicle="car").channels.keys() == load(name).channels.keys()


def test_a_vehicle_changes_only_the_listed_settings():
    text = """
sensor: IMU
gyro: {errors: [AngularVibration, {Saturation: {limit: 5}}]}
accel: {errors: [{TemperatureBias: {coefficient: 1, reference: 20}}]}
vehicles:
  boat: {accel: {TemperatureBias: {coefficient: 2}}}
"""
    drone, car, boat = (parse(text, vehicle=v) for v in ("drone", "car", "boat"))
    changed = boat.pipeline("accel").stages[0]
    assert drone.pipeline("accel").stages == car.pipeline("accel").stages != (changed,)
    assert (changed.coefficient, changed.reference) == (2, 20)
    assert boat.pipeline("gyro").stages == drone.pipeline("gyro").stages
    with pytest.raises(ConfigError, match="Unknown vehicle 'plane'.*boat"):
        parse(text, vehicle="plane")
    with pytest.raises(ConfigError, match="boat > accel.*no 'Bias'"):
        parse(text.replace("boat: {accel: {TemperatureBias", "boat: {accel: {Bias"), vehicle="boat")
    with pytest.raises(ConfigError, match="no 'mag' section"):
        parse(text.replace("boat: {accel", "boat: {mag"), vehicle="boat")


def test_road_vibration_lies_within_the_measured_cars():
    """Medians over 5 s and shocks per km, against the calmest and the roughest of 16 cars."""
    rate, speed = 250, 15
    t = np.arange(3600 * rate) / rate
    x = shake(t, speed=speed)
    windows = x.reshape(-1, 5 * rate, 3)
    rms = np.sqrt(np.mean(windows**2, axis=1))
    typical = np.median(rms, axis=0)
    assert (typical > [0.28, 0.25, 0.33]).all() and (typical < [0.47, 0.49, 0.67]).all()
    crest = np.median(np.abs(windows).max(axis=1) / rms)
    assert crest == pytest.approx(4.5, rel=0.3)
    hits = t[np.abs(x[:, 2]) > 3]
    per_km = (1 + (np.diff(hits) > 1).sum()) / (speed * t[-1] / 1000)
    assert 1 < per_km < 8  # measured: 2.1 on the roof of an SUV


def test_paved_roads_shake_about_as_much_as_the_dashboards_of_twelve_cars():
    t = np.arange(1800 * 250) / 250
    for real, angular in (([0.39, 0.28, 0.59], False), ([0.0129, 0.0206, 0.0033], True)):
        x = [shake(t, seed, speed=8, angular=angular) for seed in range(3)]
        rms = np.sqrt(np.mean(np.reshape(x, (-1, 5 * 250, 3)) ** 2, axis=1))
        ratio = np.median(rms, axis=0) / real
        assert (ratio > 0.65).all() and (ratio < 1.25).all()


def test_rough_roads_shake_more_than_paved_ones():
    t = np.arange(600 * 250) / 250
    paved, gravel, cobblestone, dirt = (
        shake(t, speed=8, road=road, engine=False).std()
        for road in ("paved", "gravel", "cobblestone", "dirt")
    )
    # An SUV's roughest stretch: 2.5 times its usual shaking.
    assert 1.5 * paved < gravel < cobblestone < dirt < 3.2 * paved


def test_road_vibration_follows_speed_road_and_engine():
    t = np.arange(120 * 250) / 250
    stop = shake(t, speed=Series([0, 60, 60.1, 120], [15, 15, 0, 0]), engine=False)
    assert stop[t < 60].std() > 0.2 and not stop[t > 60.1].any()
    idle = shake(t, speed=0)
    np.testing.assert_allclose(idle.std(axis=0), [0.08, 0.16, 0.11], rtol=0.02)
    spectrum = np.abs(np.fft.rfft(idle[:, 1]))
    assert np.fft.rfftfreq(len(t), 1 / 250)[spectrum.argmax()] == pytest.approx(24, rel=0.15)
    assert shake(t, speed=15, road="gravel").std() > 1.5 * shake(t, speed=15).std()
    assert shake(t, speed=15, angular=True).std() < 0.05
    np.testing.assert_allclose(shake(t, speed=9, strength=2), 2 * shake(t, speed=9))
    with pytest.raises(ValueError, match="choose from"):
        vehicles.car(10, road="mud")


def test_speed_bumps_shake_like_the_measured_ones():
    """Median peaks on the dashboards of 12 cars over three bumps: 6.5, 1.5 and 10.2 m/s^2, and
    0.206 rad/s of nodding, below 30 Hz."""
    t = np.arange(20 * 250) / 250
    for axis, angular, real in ((0, False, 6.5), (2, False, 10.2), (1, True, 0.206)):
        x = [shake(t, seed, speed=6, angular=angular, bumps=[10])[:, axis] for seed in range(100)]
        peaks = np.abs(resample_poly(x, 6, 25, axis=1)[:, 9 * 60 :]).max(axis=1)
        assert 0.75 * real < np.median(peaks) < 1.05 * real
    env = vehicles.car(5, bumps=[10])
    assert env.vibration.bumps == env.angular_vibration.bumps == [10]


def test_a_landing_knocks_once():
    """Eight normal landings of a hexacopter: 0.33 to 1.32 g, half as high for 45 to 98 ms."""
    t = np.arange(10_000) / 2000
    calm = vehicles.drone(0.4).sample(t, 1)["vibration"]
    knock = vehicles.drone(0.4, landing=2).sample(t, 1)["vibration"] - calm
    up = knock[:, 2]
    assert not knock[t < 2].any() and abs(knock[-1]).max() < 1e-3
    assert up.max() == pytest.approx(6, rel=0.01)
    assert 0.045 < (up > 3).sum() / 2000 < 0.098


def test_a_drone_shakes_as_much_as_most_and_soft_mounts_help():
    """Flight controllers of 55 drones, by their logs: 7.4, 8.4 and 13.4 m/s^2 on the median."""
    t = np.arange(20_000) / 2000
    hard, soft = (vehicles.drone(0.4, strength=s).sample(t, 1) for s in (1, 0.25))
    rms = np.sqrt(np.mean(hard["angular_vibration"] ** 2, axis=0))
    np.testing.assert_allclose(rms, [0.10, 0.13, 0.07], rtol=0.01)
    rms = np.sqrt(np.mean(hard["vibration"] ** 2, axis=0))
    np.testing.assert_allclose(rms, [5.0, 5.5, 8.5], rtol=0.01)
    np.testing.assert_allclose(soft["vibration"], 0.25 * hard["vibration"])
    np.testing.assert_allclose(soft["angular_vibration"], 0.5 * hard["angular_vibration"])


def test_one_environment_serves_imu_and_gnss():
    t, position, velocity = drive(20, 15, rate=100)
    accel = np.tile([0, 0, G], (len(t), 1))
    for env in (vehicles.car(15, temperature=40), vehicles.drone(0.5, temperature=40)):
        assert env.temperature == 40
        imu = load(vehicle="car").apply(t, gyro=accel * 0, accel=accel, mag=accel * 5e-6, env=env)
        assert imu.accel.errors["Vibration"].std() > 0.1
        assert imu.mag.errors["MagneticDisturbance"].any()
        gnss = load("neo_m8n", vehicle="car").apply(t, position=position, env=env)
        assert gnss.position.delivered.any()
    with pytest.raises(ValueError, match="throttle"):
        vehicles.drone(1.5)


def test_gnss_error_changes_faster_when_driving():
    """RMS change over 5, 10 and 30 s at 20 to 30 m/s: a u-blox M8 on two cars, and the faster
    error of another car's receiver."""
    lags = np.array([5, 10, 30])
    calm, restless = np.array([0.23, 0.37, 0.66]), np.array([0.91, 1.15, 1.58])

    def change(speed, vehicle):
        t, position, velocity = drive(3600, speed)
        gnss = load("neo_m8n", vehicle=vehicle)
        runs = []
        for seed in range(12):
            out = gnss.apply(t, position=position, velocity=velocity, seed=seed).position
            error = (out.values - out.clean)[:, :2]
            runs.append([np.nanmean((error[5 * k :] - error[: -5 * k]) ** 2) for k in lags])
        return np.sqrt(np.mean(runs, axis=0))

    driving = change(26, "car")
    assert (driving > calm).all() and (driving < restless).all()
    np.testing.assert_allclose(change(0, "car"), change(26, "drone"))
    assert (change(26, "drone") < 0.7 * driving).all()


def test_city_error_matches_phones_driven_through_hong_kong():
    """RMS change over 1, 10 and 60 s, and total size east and north, on 39 min of drives."""
    real_change, real_size = np.array([0.66, 3.1, 6.0]), 5.5
    t, position, velocity = drive(2400, 6)
    env = Environment(reflections=1)
    gnss = load("neo_m8n", vehicle="car")
    change, size = [], []
    for seed in range(12):
        out = gnss.apply(t, position=position, velocity=velocity, env=env, seed=seed).position
        error = (out.values - out.clean)[:, :2]
        steps = [error[5 * k :] - error[: -5 * k] for k in (1, 10, 60)]
        change.append([np.nanmean(step**2) for step in steps])
        size.append(np.nanmean(error**2))
    np.testing.assert_allclose(np.sqrt(np.mean(change, axis=0)), real_change, rtol=0.25)
    assert 0.8 * real_size < np.sqrt(np.mean(size)) < real_size


def test_multipath_with_distance_keeps_its_size():
    t, position, velocity = drive(40_000, 20)
    for others in ({}, {"velocity": velocity}):
        y = one(Multipath(2, 240, 0.86, distance=1000), t, position, **others)
        assert (y.values - y.clean).std() == pytest.approx(2, rel=0.06)


def test_weak_signals_do_not_lengthen_atmospheric_delays():
    t, x, _ = drive(2000, 0)
    weak = Environment(signal_loss=5, jamming=4)
    for stage, growth in ((TrackingNoise(1, 10), 1.9), (Atmosphere(1, 10), 1)):
        clear, noisy = (one(stage, t, x, env).values.std() for env in (None, weak))
        assert noisy / clear == pytest.approx(growth)
    assert not one(SignalLoss(1, jamming_limit=8), t, x, weak).delivered.any()


def test_rtk_without_corrections():
    t, x, _ = drive(20_000, 0)
    env = Environment(correction_age=Series([0, 10_000, 10_100, 20_000], [1, 1, 100, 100]))
    error = one(LostCorrections(2, 20, limit=60), t, x, env).values
    assert not error[t < 10_000].any()
    assert error[t > 10_100].std() == pytest.approx(2, rel=0.06)


def test_receiver_coasts_into_a_tunnel():
    t, position, velocity = drive(60, 10)
    velocity = velocity + np.outer(t >= 20, [0, 5, 0])  # turns as it enters
    position = np.cumsum(velocity, axis=0) / 5
    sky = Series(
        [0, 19.9, 20, 29.99, 30, 40, 40.1, 41, 41.1, 60], [0, 0, 1.5, 1.5, 0, 0, 1.5, 1.5, 0, 0]
    )
    env = Environment(sky_mask=sky)
    loss = SignalLoss(50 * DEG, recovery=1, coast=3)
    held = SignalLoss(50 * DEG, recovery=1, coast=3, rate=True)
    gnss = GNSS({"position": Channel(Pipeline([loss])), "velocity": Channel(Pipeline([held]))})
    out = gnss.apply(t, position=position, velocity=velocity, env=env)
    for result in out.values():
        # The second gap is shorter than 3 s, so it is bridged completely.
        np.testing.assert_array_equal(result.delivered, (t < 23) | (t > 30.7))
    error = out.position.values - out.position.clean
    assert error[t == 22.8, 1] == pytest.approx(-5 * 3, abs=1e-6)
    assert out.velocity.values[t == 22.8] == pytest.approx(np.array([[10, 0, 0]]))
    np.testing.assert_allclose(error[t < 20], 0, atol=1e-9)
    alone = GNSS({"position": Channel(Pipeline([loss]))}).apply(t, position=position, env=env)
    np.testing.assert_allclose(alone.position.values, out.position.values)


def test_a_vehicle_can_change_a_plain_setting():
    text = builtin_text("iwr6843")
    assert parse(text).sees_still and not parse(text, vehicle="fixed").sees_still
