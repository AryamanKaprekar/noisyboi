"""Live sensors, which take one reading at a time."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from noisyboi import (
    IMU,
    Channel,
    Environment,
    MotorVibration,
    Pipeline,
    Random,
    RandomVibration,
    Series,
    SineVibration,
    Stage,
    Transport,
    allan_deviation,
    load,
    parse,
    vehicles,
)
from noisyboi.core.memory import Memory
from noisyboi.errors import Averaging, Bias, WhiteNoise
from noisyboi.units import DEG, DPH, UG, G

FIELDS = "t", "values", "t_true", "t_arrival", "delivered", "clean"
REFERENCE = Path(__file__).parent / "reference" / "bmi160_allan_deviation.csv"
TEMPERATURE = Series([0, 1, 2, 9], [25, 40, 30, 45])
SKY = Series([0, 50, 51, 81, 81.1, 83, 83.1, 86, 86.1, 200], [0, 0, 90, 90, 0, 0, 90, 90, 0, 0])
SKY = replace(SKY, values=np.array(SKY.values) * DEG)
HARD = Environment(
    sky_mask=SKY,
    reflections=Series([0, 100, 101], [0, 0, 1]),
    spoofing=Series([0, 100, 200], np.outer([0, 0, 50], [1, 1, 0])),
    base_distance=9000,
    correction_age=Series([0, 100, 200], [0, 0, 250]),
)


def feed(sensor, t, env=None, cuts=None, **clean):
    """Run a live sensor in pieces that end at ``cuts``, by default one reading at a time."""
    parts = []
    if cuts is None:
        for i, now in enumerate(t):
            parts.append(sensor.apply(now, env=env, **{k: x[i] for k, x in clean.items()}))
    else:
        for piece in np.split(np.arange(len(t)), cuts):
            parts.append(sensor.apply(t[piece], env=env, **{k: x[piece] for k, x in clean.items()}))
    return {
        name: {
            **{f: np.concatenate([getattr(p[name], f) for p in parts]) for f in FIELDS},
            "errors": {
                k: np.concatenate([p[name].errors[k] for p in parts]) for k in parts[0][name].errors
            },
        }
        for name in parts[0]
    }


def imu_data(seconds, rate=100):
    t = np.arange(round(seconds * rate)) / rate
    gyro = np.column_stack([np.sin(t), np.cos(2 * t), 0 * t])
    accel = np.column_stack([np.sin(3 * t), 0 * t, G + 0 * t])
    return t, {"gyro": gyro, "accel": accel, "mag": np.tile([2e-5, 0, -4e-5], (len(t), 1))}


def drive(seconds, rate=10):
    t = np.arange(round(seconds * rate)) / rate
    velocity = np.column_stack([10 * np.sin(t / 20), 12 * np.cos(t / 30), 0 * t])
    velocity[(t > 20) & (t < 30)] = 0
    return t, {"position": np.cumsum(velocity, axis=0) / rate, "velocity": velocity}


def assert_same(a, b):
    assert a.keys() == b.keys()
    for name in a:
        for f in FIELDS:
            np.testing.assert_allclose(a[name][f], b[name][f], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    "name, env",
    [
        ("adis16448", vehicles.drone(landing=1.5, temperature=TEMPERATURE)),
        ("bmi088", vehicles.car(Series([0, 2], [0, 10]), bumps=[1], temperature=TEMPERATURE)),
        (
            "bmi160",
            Environment(
                vibration=RandomVibration(10, 200, 1), angular_vibration=SineVibration(80, 0.1)
            ),
        ),
    ],
)
def test_imu_steps_of_any_size_give_the_same(name, env):
    imu = load(name, live=True, seed=3)
    t, clean = imu_data(3)
    clean = {k: x for k, x in clean.items() if k in imu.channels}
    single = feed(imu, t, env, **clean)
    imu.reset()
    assert_same(single, feed(imu, t, env, cuts=[1, 2, 40, 47, 150], **clean))
    assert all(len(c["t"]) == len(t) for c in single.values())


@pytest.mark.parametrize("vehicle", ["drone", "car"])
@pytest.mark.parametrize("name", ["neo_m8n", "neo_m8p"])
@pytest.mark.parametrize("channels", [("position", "velocity"), ("position",)])
def test_gnss_steps_of_any_size_give_the_same(name, vehicle, channels):
    gnss = load(name, vehicle=vehicle, live=True, seed=3)
    t, clean = drive(200)
    clean = {k: clean[k] for k in channels}
    single = feed(gnss, t, HARD, **clean)
    gnss.reset()
    assert_same(single, feed(gnss, t, HARD, cuts=[1, 2, 400, 513, 845, 1500], **clean))
    assert len(single["position"]["t"]) == len(t) / 10 * gnss.internal_rate


def test_what_belongs_to_the_device_is_the_same_as_for_a_recording():
    """Biases, scales, filters and the like don't depend on how the data is passed in."""
    noise = {"WhiteNoise", "BiasInstability", "RandomWalk"}
    t, clean = imu_data(3)
    env = Environment(temperature=TEMPERATURE, supply_deviation=0.1)
    results = []
    for live in (True, False):
        imu = load(live=live, seed=5)
        for name in clean:
            stages = imu.pipeline(name).stages
            kept = Pipeline(s for s in stages if s.name not in {*noise, "SizeEffect"})
            imu = imu.with_pipeline(name, kept)
        results.append(feed(imu, t, env, **clean) if live else imu.apply(t, env=env, **clean))
    for name in clean:
        live, whole = results[0][name], results[1][name]
        assert live["errors"].keys() == whole.errors.keys()
        for error, x in live["errors"].items():
            size = np.abs(whole.errors[error]).max()
            np.testing.assert_allclose(x, whole.errors[error], atol=1e-6 * size + 1e-15, rtol=1e-6)


def test_a_tunnel_is_the_same_as_for_a_recording():
    """Losing the fix, keeping going for a while and finding it again hold no chance."""
    t, clean = drive(100, rate=5)
    results = []
    for live in (True, False):
        gnss = load("neo_m8n", vehicle="car", live=live, seed=5)
        gnss = replace(gnss, transport=Transport())
        for name in clean:
            loss = [s for s in gnss.pipeline(name).stages if s.name == "SignalLoss"]
            gnss = gnss.with_pipeline(name, Pipeline([replace(loss[0], settling_error=0.0)]))
        results.append(feed(gnss, t, HARD, **clean) if live else gnss.apply(t, env=HARD, **clean))
    for name in clean:
        live, whole = results[0][name], results[1][name]
        np.testing.assert_array_equal(live["delivered"], whole.delivered)
        np.testing.assert_allclose(live["values"], whole.values, atol=1e-9)
        assert 0 < (~whole.delivered).sum() < 0.4 * len(t)


def test_live_noise_and_drift_match_a_real_bmi160():
    real = np.loadtxt(REFERENCE, delimiter=",")
    tau, real = real[:, 0], real[:, 1:] * np.array([DPH] * 3 + [UG] * 3)
    imu = replace(load("bmi160"), transport=Transport())
    slow = {
        name: Channel(
            Pipeline(
                s
                for s in c.pipeline.stages
                if s.name in ("WhiteNoise", "BiasInstability", "RandomWalk")
            )
        )
        for name, c in imu.channels.items()
    }

    def deviation(imu, seconds, rate, seed):
        imu = replace(imu, live=True, seed=seed)
        t = np.arange(round(seconds * rate)) / rate
        still = np.zeros((len(t), 3))
        cuts = np.arange(5000, len(t), 5000)
        out = feed(imu, t, cuts=cuts, gyro=still, accel=still + [0, 0, G])
        return allan_deviation(np.hstack([out[k]["values"] for k in ("gyro", "accel")]), rate, 60)

    fast = deviation(imu, 300, 200, 0)
    # Hours of drift do not need the fast parts of the sensor.
    hours = replace(imu, channels=slow, internal_rate=1.0)
    runs = [deviation(hours, 200_000, 1, seed) for seed in range(6)]
    slow = runs[0][0], np.sqrt(np.mean([d**2 for _, d in runs], axis=0))
    for axis in range(6):
        for (times, deviations), part in ((fast, tau < 10), (slow, tau >= 10)):
            simulated = np.interp(tau[part], times, deviations[:, axis])
            np.testing.assert_allclose(simulated, real[part, axis], rtol=0.45)


@pytest.mark.parametrize("name, vehicle", [("neo_m8n", "drone"), ("neo_m8p", "car")])
def test_gnss_errors_are_as_large_as_for_a_recording(name, vehicle):
    """RMS and speed of change of each error, over many runs."""
    t = np.arange(0, 1500, 1 / 5)
    still = np.zeros((len(t), 3))
    env = Environment(reflections=0.5, base_distance=9000, correction_age=100)
    sizes = {True: {}, False: {}}
    for live in sizes:
        for seed in range(60):
            gnss = load(name, vehicle=vehicle, live=live, seed=seed)
            out = gnss.apply(t, position=still, env=env).position
            for error, x in out.errors.items():
                row = np.mean(x**2), np.mean(np.diff(x[::25], axis=0) ** 2)
                sizes[live].setdefault(error, []).append(row)
    for error in sizes[True]:
        live, whole = (np.mean(sizes[k][error], axis=0) for k in (True, False))
        spread = np.hypot(*(np.std(sizes[k][error], axis=0) / np.sqrt(60) for k in (True, False)))
        assert (np.abs(live - whole) <= 4 * spread + 1e-9).all(), error


@pytest.mark.parametrize(
    "signal",
    [
        RandomVibration(10, 200, [1, 2, 3]),
        MotorVibration(9000, [1, 2, 3]),
        vehicles.RoadVibration(10),
        vehicles.RoadVibration(10, engine=False, angular=True),
        vehicles.Wander(2.0, 1.0),
    ],
)
def test_live_shaking_has_the_strength_and_spectrum_of_a_recording(signal):
    rate, runs = 1200, 40  # the road differs so much that one run says little
    t = np.arange(20 * rate) / rate
    live, whole = [], []
    for seed in range(runs):
        memory = Memory(seed, rate=rate)
        live.append(np.concatenate([signal.step(part, memory) for part in np.split(t, 300)]))
        whole.append(signal.sample(t, np.random.default_rng(seed)))
    strength = [np.sqrt(np.mean(np.square(x), axis=(0, 1))) for x in (live, whole)]
    np.testing.assert_allclose(*strength, rtol=0.2)
    frequency = np.fft.rfftfreq(len(t), 1 / rate)
    marks = [0.3, 1, 5, 20, 26, 60, 140, 160, 320]
    shares = []
    for x in (live, whole):
        power = np.cumsum((np.abs(np.fft.rfft(x, axis=1)) ** 2).sum(axis=(0, 2)))
        shares.append(np.interp(marks, frequency, power / power[-1]))
    np.testing.assert_allclose(*shares, atol=0.05)
    # Nothing jumps where two steps meet.
    jump = np.abs(np.diff(live, axis=1))
    assert jump[:, 79::80].mean() == pytest.approx(jump.mean(), rel=0.1)


def test_bias_stays_and_noise_is_new():
    imu = parse(
        "{sensor: IMU, internal_rate: 100 Hz, gyro: {errors: ["
        "{Bias: {offset: {sigma: 1}}}, {WhiteNoise: {density: 1}}]}}",
        live=True,
        seed=1,
    )
    out = feed(imu, np.arange(500) / 100, gyro=np.zeros((500, 3)))["gyro"]["errors"]
    assert (out["Bias"] == out["Bias"][0]).all() and out["Bias"].any()
    noise = out["WhiteNoise"]
    assert len(np.unique(noise)) == noise.size
    assert abs(np.corrcoef(noise[1:, 0], noise[:-1, 0])[0, 1]) < 0.15
    np.testing.assert_allclose(noise.std(axis=0), np.sqrt(50), rtol=0.12)


def test_seed_and_reset():
    t, clean = imu_data(0.2)

    def go(imu):
        return feed(imu, t, **clean)["gyro"]["values"]

    first, other, chance = load(live=True, seed=1), load(live=True, seed=2), load(live=True)
    a = go(first)
    assert not np.allclose(a, go(other)) and not np.allclose(a, go(chance))
    with pytest.raises(ValueError, match="reset"):
        first.apply(0.0, **{k: x[0] for k, x in clean.items()})
    first.reset()
    np.testing.assert_array_equal(a, go(first))
    first.reset(seed=2)
    other.reset()
    np.testing.assert_array_equal(go(first), go(other))
    with pytest.raises(ValueError, match="when you create"):
        first.apply(1.0, seed=1, **{k: x[0] for k, x in clean.items()})
    with pytest.raises(ValueError, match="live=True"):
        load().reset()


def test_the_seed_of_a_sensor_is_the_default_for_every_call():
    t, clean = imu_data(1)
    a, b = load(seed=4).apply(t, **clean), load().apply(t, **clean, seed=4)
    np.testing.assert_array_equal(a.accel.values, b.accel.values)
    points = np.random.default_rng(0).uniform(3, 20, (50, 3)) * [1, 1, 0.02]
    for live in (True, False):
        lidar = load("vlp_16", seed=4, live=live)
        scan, same = lidar.apply(1.0, points), load("vlp_16").apply(1.0, points, seed=4)
        np.testing.assert_array_equal(scan.points.values, same.points.values)
        other = lidar.apply(1.0, points, seed=5)
        assert not np.array_equal(scan.points.values, other.points.values)
    camera, image = load("imx219", live=True), np.full((16, 16, 3), 120, np.uint8)
    same = [camera.apply(0.0, image, unit="a").image.values for _ in range(2)]
    np.testing.assert_array_equal(*same)


def test_calls_need_not_be_evenly_spaced():
    imu = IMU({"gyro": Channel()}, internal_rate=1000, live=True)
    t = np.cumsum(np.random.default_rng(0).uniform(0.005, 0.02, 400))
    out = feed(imu, t, gyro=np.tile(t[:, None], (1, 3)))["gyro"]
    assert len(out["t"]) == len(t)
    late = t - out["t_true"]
    assert late.min() > -1e-5 and late.max() < 0.001
    np.testing.assert_allclose(out["values"][:, 0], out["t_true"], atol=1e-9)


def test_a_sensor_with_its_own_rate_reports_only_when_due():
    channels = {"gyro": Channel(output_rate=50), "accel": Channel()}
    imu = IMU(channels, internal_rate=1000, live=True)
    t, clean = imu_data(1, rate=200)
    results = [
        imu.apply(now, gyro=clean["gyro"][i], accel=clean["accel"][i]) for i, now in enumerate(t)
    ]
    assert [len(r.gyro.t) for r in results[:9]] == [1, 0, 0, 0, 1, 0, 0, 0, 1]
    assert all(len(r.accel.t) == 1 for r in results)
    assert results[1].gyro.values.shape == (0, 3) and results[1].gyro.received()["t"].size == 0


def test_a_slower_output_averages_the_noise():
    stages = Pipeline([WhiteNoise(1.0), Averaging(800)])
    imu = IMU({"gyro": Channel(stages)}, internal_rate=2000, live=True, seed=0)
    t = np.arange(4000) / 100
    out = feed(imu, t, gyro=np.zeros((len(t), 3)))["gyro"]["values"]
    np.testing.assert_allclose(out[1:].std(axis=0), np.sqrt(50), rtol=0.05)


def test_packets_of_a_live_sensor():
    link = Transport(
        clock_offset=1.0, clock_drift=0.01, delay=0.05, delay_jitter=0.02, dropout=0.2, burst=4
    )
    imu = IMU({"gyro": Channel()}, link, internal_rate=100, live=True, seed=0)
    t = 5 + np.arange(20_000) / 100
    out = feed(imu, t, cuts=np.arange(1, len(t), 7), gyro=np.zeros((len(t), 3)))["gyro"]
    np.testing.assert_allclose(out["t"], t + 1 + 0.01 * (t - 5))
    assert (np.diff(out["t_arrival"]) >= 0).all() and (out["t_arrival"] >= t + 0.05).all()
    lost = ~out["delivered"]
    assert lost.mean() == pytest.approx(0.2, abs=0.03)
    assert lost.sum() / (np.diff(lost.astype(int)) == 1).sum() == pytest.approx(4, rel=0.15)
    assert np.isnan(out["values"][lost]).all()


def test_surroundings_can_change_from_step_to_step():
    """The motors keep turning smoothly when the throttle changes."""
    imu = load("bmi088", live=True, seed=0)
    out = []
    for i in range(400):
        env = vehicles.drone(0.4, strength=0.1 if i < 200 else 1.0, temperature=20 + i / 100)
        noisy = imu.apply(i / 100, gyro=np.zeros(3), accel=np.array([0, 0, G]), env=env)
        out.append(noisy.accel.errors["Vibration"][0])
    calm, rough = np.std(out[:200], axis=0), np.std(out[200:], axis=0)
    np.testing.assert_allclose(rough / calm, 10, rtol=0.3)


def test_your_own_physics_must_say_that_it_works_live():
    @dataclass(frozen=True)
    class Hum(Stage):
        group = "system"
        size: float

        def apply(self, x, ctx):
            return x + self.size * np.sin(300 * ctx.t)[:, None]

    @dataclass(frozen=True)
    class LiveHum(Hum):
        live = True

    @dataclass(frozen=True)
    class Tide:
        def sample(self, t, rng):
            return np.sin(t)

    with pytest.raises(ValueError, match="gyro: Hum .*live = True"):
        IMU({"gyro": Channel(Pipeline([Hum(1)]))}, internal_rate=100, live=True)
    imu = IMU({"gyro": Channel(Pipeline([LiveHum(1)]))}, internal_rate=100, live=True)
    assert imu.apply(0.5, gyro=np.zeros(3)).gyro.values[0, 0] == pytest.approx(np.sin(150))
    stages = Pipeline([load().pipeline("gyro").stages[0]])
    imu = IMU({"gyro": Channel(stages)}, internal_rate=100, live=True)
    with pytest.raises(TypeError, match="angular_vibration: Tide needs a step"):
        imu.apply(0.0, gyro=np.zeros(3), env=Environment(angular_vibration=Tide()))


def test_bad_live_input_is_refused():
    with pytest.raises(ValueError, match="internal_rate"):
        IMU({"gyro": Channel()}, live=True)
    imu = IMU({"gyro": Channel(), "accel": Channel()}, internal_rate=100, live=True)
    level = np.array([0, 0, G])
    with pytest.raises(ValueError, match=r"gyro must have shape \(3,\)"):
        imu.apply(0.0, gyro=np.zeros((1, 3)), accel=level)
    with pytest.raises(ValueError, match="NaN"):
        imu.apply(0.0, gyro=level * np.nan, accel=level)
    imu.apply(0.0, gyro=np.zeros(3), accel=level)
    with pytest.raises(ValueError, match="same channels"):
        imu.apply(0.01, gyro=np.zeros(3))
    with pytest.raises(ValueError, match="already at"):
        imu.apply(0.0, gyro=np.zeros(3), accel=level)
    with pytest.raises(ValueError, match="in seconds"):
        imu.apply(1e9, gyro=np.zeros(3), accel=level)
    assert imu.apply(0.01, gyro=np.zeros(3), accel=level).gyro.delivered.all()
    with pytest.warns(UserWarning, match="gravity"):
        for i in range(2, 300):
            imu.apply(i / 100, gyro=np.zeros(3), accel=np.zeros(3))


def test_changing_a_live_sensor_starts_it_anew():
    imu = IMU(
        {"gyro": Channel(Pipeline([Bias(Random(1.0))]))}, internal_rate=100, live=True, seed=1
    )
    a = imu.apply(5.0, gyro=np.zeros(3)).gyro.values
    np.testing.assert_array_equal(imu.only("intrinsic").apply(0.0, gyro=np.zeros(3)).gyro.values, a)
