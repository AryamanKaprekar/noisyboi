from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from noisyboi import GNSS, Channel, Environment, Pipeline, Series, Transport, geo, load, parse
from noisyboi.errors import (
    Atmosphere,
    BaseDistance,
    BuildingReflections,
    CourseHold,
    FalseFix,
    Multipath,
    OperatingLimits,
    RtkFloat,
    SatelliteJumps,
    SignalLoss,
    Spoofing,
    TrackingNoise,
)
from noisyboi.units import DEG

REFERENCE = Path(__file__).parent / "reference" / "gnss_still_drift.csv"


def still(seconds, rate=5):
    t = np.arange(int(seconds * rate)) / rate
    return t, np.zeros((len(t), 3))


def without_lost_packets(name):
    return replace(load(name), transport=Transport())


def one(stage, t, x, env=None, seed=0, channel="position"):
    sensor = GNSS({channel: Channel(Pipeline([stage]))})
    return sensor.apply(t, **{channel: x}, env=env, seed=seed)[channel]


def drift(x, steps):
    return np.array([np.mean((x[k:] - x[:-k]) ** 2, axis=0) for k in steps])


@pytest.mark.parametrize("rate", [1, 50])
def test_wandering_error_matches_theory_at_any_rate(rate):
    sigma, slow, fast = 2.0, 20.0, 3.0
    t, x = still(40_000, rate)
    y = one(Multipath(sigma, slow, fast), t, x).values
    assert y.std() == pytest.approx(sigma, rel=0.05)
    lags = np.array([1, 5, 20, 60])
    shape = (slow * np.exp(-lags / slow) - fast * np.exp(-lags / fast)) / (slow - fast)
    expected = np.sqrt(2 * sigma**2 * (1 - shape))
    simulated = np.sqrt(drift(y, lags * rate).mean(axis=1))
    np.testing.assert_allclose(simulated, expected, rtol=0.07)


def test_wandering_error_starts_at_full_size():
    t, x = still(1)
    for smoothing in (0, 3):
        stage = Atmosphere([1, 2, 3], 3600, smoothing)
        first = [one(stage, t, x, seed=s).values[0] for s in range(800)]
        np.testing.assert_allclose(np.std(first, axis=0), [1, 2, 3], rtol=0.1)


def test_wandering_error_settings_are_checked():
    with pytest.raises(ValueError, match="longer than smoothing"):
        TrackingNoise(1, 5, 5)


def test_half_of_positions_are_within_the_datasheet_accuracy():
    gnss = without_lost_packets("neo_m8n")
    t, x = still(1)
    error = np.array([gnss.apply(t, position=x, seed=s).position.values[0] for s in range(1500)])
    assert np.median(np.hypot(error[:, 0], error[:, 1])) == pytest.approx(2.5, rel=0.08)


def test_slow_drift_matches_real_receivers():
    real = np.loadtxt(REFERENCE, delimiter=",")
    gnss = load("neo_m8n")
    slow = Pipeline([s for s in gnss.pipeline("position").stages if s.name == "Atmosphere"])
    gnss = GNSS({"position": Channel(slow)})
    t, x = still(7 * 86400, 1 / 30)
    steps = (real[:, 0] / 30).astype(int)
    runs = [drift(gnss.apply(t, position=x, seed=s).position.values, steps) for s in range(60)]
    np.testing.assert_allclose(np.sqrt(np.mean(runs, axis=0)), real[:, 1:], rtol=0.35)


def test_drift_over_minutes_matches_receivers_on_walks():
    """RMS change of the error over 5 s to 2 min, of two u-blox receivers on four walks under open
    sky, against a survey-grade one: east and north together, then up."""
    lags = np.array([5, 10, 30, 60, 120])
    real = np.array([[0.163, 0.266, 0.513, 0.764, 1.06], [0.299, 0.505, 1.05, 1.38, 1.54]])
    t, x = still(3600)
    gnss = without_lost_packets("neo_m8n")
    runs = [drift(gnss.apply(t, position=x, seed=s).position.values, 5 * lags) for s in range(12)]
    runs = np.mean(runs, axis=0)
    np.testing.assert_allclose(np.sqrt(runs[:, :2].mean(axis=1)), real[0], rtol=0.2)
    np.testing.assert_allclose(np.sqrt(runs[:, 2]), real[1], rtol=0.35)


def test_rtk_noise_is_that_of_a_receiver_on_a_still_train():
    """RMS change over 10 s with a centimetre fix, without the rounding: 8, 10 and 13 mm."""
    t, x = still(2000, 8)
    gnss = without_lost_packets("neo_m8p")
    gnss = gnss.with_pipeline("position", gnss.pipeline("position").without("RtkFloat", "FalseFix"))
    change = np.sqrt(drift(gnss.apply(t, position=x, seed=0).position.values, [80])[0])
    real = np.array([0.008, 0.010, 0.013])
    assert (change > 0.7 * real).all() and (change < 1.2 * real).all()


def test_a_hidden_sky_makes_errors_larger():
    t, x = still(2000)
    stage = TrackingNoise(1, 10)
    clear, street = (
        one(stage, t, x, Environment(sky_mask=mask * DEG)).values.std(axis=0) for mask in (0, 35)
    )
    np.testing.assert_allclose(street / clear, [2.2, 2.2, 2.5])


def test_signal_loss_in_a_tunnel():
    t, x = still(30)
    env = Environment(
        sky_mask=Series([0, 9.99, 10, 19.99, 20, 30], np.array([0, 0, 90, 90, 0, 0]) * DEG)
    )
    out = without_lost_packets("neo_m8n").apply(t, position=x, velocity=x, env=env, seed=0)
    for result in out.values():
        inside = (t >= 10) & (t < 20.7)  # last hidden at 19.8 s, then 1 s to recover
        np.testing.assert_array_equal(result.delivered, ~inside)
        np.testing.assert_array_equal(np.isnan(result.values).all(axis=1), inside)
    assert len(out.position.received()["t"]) == (~inside).sum()
    assert load("neo_m8n").only("intrinsic").apply(t, position=x, env=env).position.delivered.all()


def test_jamming_weakens_then_stops_the_receiver():
    t, x = still(2000)
    noise = TrackingNoise(1, 10)
    calm, jammed = (one(noise, t, x, Environment(jamming=db)).values.std() for db in (0, 9))
    assert jammed / calm == pytest.approx(1.9)
    loss = SignalLoss(1, jamming_limit=25)
    assert one(loss, t, x, Environment(jamming=20)).delivered.all()
    assert not one(loss, t, x, Environment(jamming=30)).delivered.any()


def test_first_fix_takes_time():
    t, x = still(40)
    np.testing.assert_array_equal(one(SignalLoss(1, start_up=26), t, x).delivered, t >= 26)


def test_error_after_signal_loss_fades():
    t, x = still(60)
    env = Environment(sky_mask=Series([0, 9.9, 10, 60], [1.5, 1.5, 0, 0]))
    stage = SignalLoss(1, recovery=1, settling_error=3, settling_time=10)
    runs = np.array([one(stage, t, x, env, seed).values for seed in range(600)])
    size = runs[:, t > 11].std(axis=(0, 2))
    after = t[t > 11] - 11
    np.testing.assert_allclose(size, 3 * np.exp(-after / 10), rtol=0.12)


def test_errors_that_follow_the_surroundings():
    t, x = still(20_000)
    cases = [
        (BuildingReflections(6, 15), Environment(), 0),
        (BuildingReflections(6, 15), Environment(reflections=2), 12),
        (BuildingReflections(6, 15), Environment(reflections=1, sky_mask=40 * DEG), 6),
        (Atmosphere(1, 15), Environment(ionosphere=3), 3),
        (BaseDistance(1e-6, 15), Environment(base_distance=20_000), 0.02),
    ]
    for stage, env, expected in cases:
        assert one(stage, t, x, env).values.std() == pytest.approx(expected, rel=0.05)


def test_rtk_float_covers_its_share_of_the_time():
    t, x = still(200_000, 1)
    error = one(RtkFloat(0.05, 30, share=0.2, duration=20), t, x).values[:, 0]
    floating = error != 0
    assert floating.mean() == pytest.approx(0.2, rel=0.05)
    assert floating.sum() / (np.diff(floating.astype(int)) == 1).sum() == pytest.approx(20, rel=0.1)
    assert error[floating].std() == pytest.approx(0.05, rel=0.05)
    with pytest.raises(ValueError, match="share"):
        RtkFloat(0.05, 30, share=1)


def test_satellite_jumps():
    t, x = still(400_000, 1)
    y = one(SatelliteJumps(0.2, 600, 60), t, x).values[:, 0]
    jumps = np.abs(y[1:] - y[:-1] * np.exp(-1 / 60)) > 1e-9
    assert jumps.mean() == pytest.approx(1 / 600, rel=0.1)


def test_spoofing_moves_position_and_velocity_together():
    t, x = still(20)
    env = Environment(spoofing=Series([0, 10, 20], np.outer([0, 0, 50], [1, 0, 0])))
    position = one(Spoofing(), t, x, env).values
    velocity = one(Spoofing(rate=True), t, x, env, channel="velocity").values
    assert position[t == 15, 0] == pytest.approx(25)
    assert velocity[t == 15, 0] == pytest.approx(5) and not velocity[t < 9].any()


def test_operating_limits():
    t = np.arange(100) / 5
    fast = np.outer(np.where(t < 10, 400, 600), [1, 0, 0])
    limits = OperatingLimits(500, 40)
    delivered = one(limits, t, fast, channel="velocity").delivered
    assert delivered[t < 9.7].all() and not delivered[t >= 10].any()
    np.testing.assert_array_equal(one(limits, t, t[:, None] * [400.0, 0, 0]).delivered, True)
    np.testing.assert_array_equal(one(limits, t, t[:, None] * [600.0, 0, 0]).delivered, False)


def test_course_is_held_at_low_speed():
    t = np.arange(4.0)
    v = np.array([[0.1, 0, 0], [3, 4, 1], [0, -0.5, 2], [-2, 0, 0]])
    y = one(CourseHold(1), t, v, channel="velocity").values
    np.testing.assert_allclose(y, [[0, 0.1, 0], [3, 4, 1], [0.3, 0.4, 2], [-2, 0, 0]], atol=1e-12)


def test_errors_add_up_and_seed_repeats():
    t, x = still(20, 100)
    velocity = x + [3, 1, 0]
    first, same = (
        load("neo_m8n").apply(t, position=velocity * t[:, None], velocity=velocity, seed=4)
        for _ in range(2)
    )
    assert len(first.position.t) == 100
    delay = first.position.t_arrival - first.position.t_true
    assert (delay >= 0.12 - 1e-9).all() and delay.mean() < 0.13
    for name, result in first.items():
        np.testing.assert_array_equal(result.values, same[name].values)
        total = sum(result.errors.values())[result.delivered]
        noisy = (result.values - result.clean)[result.delivered]
        np.testing.assert_allclose(total, noisy, atol=1e-9)


def test_configuration_file():
    gnss = parse("sensor: GNSS\nposition: {errors: [{SignalLoss: {limit: 40 deg}}]}")
    assert gnss.pipeline("position").stages[0] == SignalLoss(40 * DEG)
    assert list(replace(gnss, name="mine").channels) == ["position"]


def test_likely_mistakes_are_caught():
    t, x = still(2)
    with pytest.warns(UserWarning, match="origin"):
        load("neo_m8n").apply(t, position=x + 6.4e6)
    with pytest.raises(ValueError, match="radians"):
        load("neo_m8n").apply(t, position=x, env=Environment(sky_mask=40))


def test_geodetic_conversion():
    origin = [46.6, 14.3, 480]
    # One arcsecond of latitude, one of longitude, and 10 m of height.
    second = 1 / 3600
    points = np.array(origin) + [[second, 0, 0], [0, second, 0], [0, 0, 10], [0.5, -0.5, 1000]]
    enu = geo.geodetic_to_enu(points, origin)
    np.testing.assert_allclose(enu[:3], [[0, 30.88, 0], [21.285, 0, 0], [0, 0, 10]], atol=0.01)
    back = geo.enu_to_geodetic(enu, origin)
    assert (np.abs(back - points) < [1e-11, 1e-11, 1e-6]).all()


def test_false_fixes_hold_a_constant_error():
    t = np.arange(0, 400_000) / 1.0
    x = np.zeros((len(t), 3))
    env = Environment(reflections=Series([0, 200_000, 200_001, 400_000], [0, 0, 1, 1]))
    error = one(FalseFix([1, 1, 3], share=0.01, city_share=0.04), t, x, env).values
    wrong = error.any(axis=1)
    assert wrong[t < 200_000].mean() == pytest.approx(0.01, rel=0.3)
    assert wrong[t > 200_001].mean() == pytest.approx(0.05, rel=0.2)
    starts = np.flatnonzero(np.diff(wrong.astype(int)) == 1) + 1
    assert wrong.sum() / len(starts) == pytest.approx(13, rel=0.2)
    assert (error[starts] == error[starts + 1])[wrong[starts + 1]].mean() > 0.95
    assert error[starts].std(axis=0) == pytest.approx([1, 1, 3], rel=0.15)


def test_rtk_in_a_city_is_either_fixed_or_metres_off():
    """Two published car tests: an F9P in Tokyo had a fix 48 to 74 % of the time, and RTK in
    Hong Kong was 1.9 m off per horizontal axis."""
    t = np.arange(0, 20_000) / 1.0
    env = Environment(reflections=1)
    out = load("neo_m8p").apply(t, position=np.zeros((len(t), 3)), env=env, seed=2).position
    off = np.linalg.norm((out.values - out.clean)[out.delivered, :2], axis=1)
    assert 0.5 < (off < 0.1).mean() < 0.8
    assert 1 < np.sqrt(np.mean(off**2) / 2) < 1.9


def test_a_lost_rtk_fix_drifts_slowly_on_a_car():
    """Two drives in Tokyo: 0.8 m in 10 s without a fix, on the median, and 2.4 to 3.4 m off."""
    t = np.arange(0, 1200, 0.125)
    x, env, change, size = np.zeros((len(t), 3)), Environment(reflections=1), [], []
    for seed in range(10):
        out = load("neo_m8p", vehicle="car").apply(t, position=x, velocity=x, env=env, seed=seed)
        error = out.position.errors["RtkFloat"][:, :2]
        lost = error.any(axis=1)
        size.append(np.hypot(*error[lost].T))
        change.append(np.hypot(*(error[80:] - error[:-80])[lost[80:] & lost[:-80]].T))
    assert 0.6 < np.median(np.concatenate(change)) < 1.5
    assert 2 < np.median(np.concatenate(size)) < 3.5
