from dataclasses import dataclass, replace

import numpy as np
import pytest

from noisyboi import (
    Channel,
    ConfigError,
    Echoes,
    EchoSource,
    Environment,
    Pipeline,
    Radar,
    Stage,
    Wall,
    box_echoes,
    builtin_configs,
    load,
    parse,
    surface_rcs,
    vehicles,
)
from noisyboi.errors import (
    AngleNoise,
    Antenna,
    CoverBend,
    DopplerShift,
    DoubleBounce,
    EdgePoints,
    FalseAlarms,
    FogLoss,
    GroundBounce,
    MirrorGhosts,
    MotionDistortion,
    RadarInterference,
    RainEcho,
    RoadClutter,
    SpeedFolding,
    Underbody,
    WetCover,
    WhiteNoise,
)
from noisyboi.units import DEG

RADARS = [name for name in builtin_configs() if isinstance(load(name), Radar)]
RAIN = RainEcho(1.13, 0.717, 1.4e-5, 1.5, 0.001)


def radar(settings=None, **stages):
    channels = {k: Channel(Pipeline(np.atleast_1d(s).tolist())) for k, s in stages.items()}
    defaults = {"rated_range": 250.0, "threshold": 40.0}
    return Radar(channels or {"range": Channel()}, **{**defaults, **(settings or {})})


def scene():
    """A car ahead that drives off, a parked one, and a house front."""
    cars = box_echoes(
        [[25, 1, 0.3], [8, -4, 0.3]], [[4.5, 1.9, 1.5]] * 2, [0, 0], "car", [[15, 0, 0], [0, 0, 0]]
    )
    along = np.arange(5, 60, 0.3)
    wall = np.column_stack([along, np.full(len(along), 9), np.zeros(len(along))])
    return {
        "points": np.vstack([cars.points, wall]),
        "rcs": np.r_[cars.rcs, np.full(len(wall), -5)],
        "velocities": np.vstack([cars.velocities, np.zeros_like(wall)]),
        "velocity": [10, 0, 0],
        "walls": [Wall((0, 9), (60, 9))],
    }


@pytest.mark.parametrize("name", RADARS)
def test_errors_add_up_and_sources_fit(name):
    sensor, given = load(name), scene()
    env = Environment(rain=50, other_radars=20, cover_water=2e-5, fog_visibility=100)
    causes = set()
    for t in range(20):
        out = sensor.apply(t, **given, height=0.5, env=env, seed=3)
        causes |= set(out.cause)
        assert ("speed" in out) == (sensor.dimensions > 2)
        real = out.source >= 0
        assert out.seen[out.source[out.hit]].all()
        for name_, channel in out.items():
            assert len(channel.values) == len(out.source) == len(out.cause)
            if name_ == "signal":
                continue
            good = real & channel.delivered
            total = channel.clean + sum(channel.errors.values())
            np.testing.assert_allclose(channel.values[good], total[good], atol=1e-9)
            assert np.isnan(channel.clean[~real]).all()
        signal = out.signal.values[out.signal.delivered]
        assert (np.diff(signal[:, 0]) <= 0).all()
        if sensor.dimensions < 4:
            height = out.points.values[out.points.delivered, 2]
            assert (height == 0).all()
    assert {"object", "clutter", "noise"} <= causes


def test_a_strong_echo_reads_true():
    out = radar().apply(0, [[30, 10, 0]], rcs=10, velocities=[[5, 0, 0]], velocity=[2, 0, 0])
    np.testing.assert_allclose(out.points.values, [[30, 10, 0]], atol=1e-6)
    np.testing.assert_allclose(out.speed.values, 3 * 30 / np.hypot(30, 10), atol=1e-6)
    np.testing.assert_allclose(out.rcs.values, 10, atol=0.5)
    assert out.hit.all() and out.seen.all()


def test_a_seed_is_one_radar_and_each_time_a_new_scan():
    noisy, given = load("ars408"), scene()
    first, again, later = (noisy.apply(t, **given, seed=1) for t in (0, 0, 1))
    np.testing.assert_array_equal(first.points.values, again.points.values)
    assert first.points.values.shape != later.points.values.shape or not np.allclose(
        first.points.values, later.points.values, equal_nan=True
    )
    bend = radar(angles=CoverBend(0.1 * DEG))
    point = {"points": [[30, 10, 0]], "rcs": 10}
    offsets = [bend.apply(t, **point, seed=s).angles.errors["CoverBend"] for t, s in
               ((0, 1), (1, 1), (0, 2))]  # fmt: skip
    np.testing.assert_allclose(offsets[0], offsets[1], atol=1e-6)
    assert not np.allclose(offsets[0], offsets[2], atol=1e-5)


def test_range_follows_the_radar_equation():
    sensor = radar({"threshold": 12.0})
    seen = [
        np.mean([len(sensor.apply(t, [[d, 0, 0]], rcs=10, seed=1).cause) for t in range(200)])
        for d in (150, 250, 249.9 * 10**0.1)
    ]
    assert seen[0] == 1 and 0.3 < seen[1] < 0.7 and seen[2] == 0


def test_close_objects_merge_unless_their_speeds_differ():
    points = [[30, 0, 0], [30.1, 0.2, 0]]
    sensor = radar({"range_resolution": 1.0})
    # The two waves may also cancel, but never give two detections.
    assert len(sensor.apply(0, points, rcs=[10, 5]).cause) == 1
    out = sensor.apply(0, points, rcs=[10, 5], velocities=[[0, 0, 0], [3, 0, 0]])
    assert len(out.cause) == 2


def test_an_object_flickers_only_when_it_moves():
    sensor = radar({"range_resolution": 3.0, "threshold": 60.0})
    car = box_echoes([30, 0.5, 0], [4.5, 1.9, 1.5], 0.3, "car")
    still = [np.nanmax(sensor.apply(t, car.points, rcs=car.rcs).rcs.values) for t in range(20)]
    assert np.ptp(still) < 0.3
    turned = [box_echoes([30, 0.5, 0], [4.5, 1.9, 1.5], 0.3 + a, "car") for a in
              np.linspace(0, 0.1, 60)]  # fmt: skip
    turning = [np.nanmax(sensor.apply(0, c.points, rcs=c.rcs, seed=1).rcs.values) for c in turned]
    assert np.std(turning) > 1.5


def test_speeds_fold():
    fold = radar(speed=SpeedFolding(-2.5, 5))
    out = fold.apply(0, [[10, 0, 0]], rcs=10, velocities=[[4, 0, 0]])
    np.testing.assert_allclose(out.speed.values, -1, atol=1e-6)
    some = radar(speed=SpeedFolding(-50, 25, chance=0.5))
    speeds = np.concatenate(
        [some.apply(t, [[10, 0, 0]], rcs=10, seed=1).speed.values for t in range(100)]
    )
    assert 0.3 < np.mean(np.abs(speeds) > 1) < 0.7
    assert set(np.round(speeds[:, 0])) == {-25, 0, 25}


def test_ghosts_in_a_wall():
    sensor = radar({"azimuth_resolution": 0.5 * DEG}, echo=MirrorGhosts())
    given = {"rcs": 20, "velocities": [[0, 5, 0]], "velocity": [3, 0, 0]}
    out = sensor.apply(0, [[20, 2, 0]], **given, walls=[Wall((0, 8), (50, 8), 0.5)])
    assert out.hit.sum() == 1 and (out.cause == "ghost").sum() == 3
    assert (out.source == 0).all()
    direct, far = np.hypot(20, 2), np.hypot(20, 14)
    at = np.sort(out.range.values[:, 0])
    np.testing.assert_allclose(at, [direct, *[(direct + far) / 2] * 2, far], atol=1e-6)
    # The mirror image moves the other way.
    image = out.speed.values[np.argmax(out.range.values), 0]
    np.testing.assert_allclose(image, (20 * -3 + 14 * -5) / far, atol=1e-6)
    beside = sensor.apply(0, [[20, 2, 0]], **given, walls=[Wall((30, 8), (50, 8), 0.5)])
    behind = sensor.apply(0, [[20, 9, 0]], **given, walls=[Wall((0, 8), (50, 8), 0.5)])
    assert beside.hit.all() and behind.hit.all()


def test_double_bounce_is_twice_as_far_and_fast():
    sensor = radar(echo=DoubleBounce(20))
    out = sensor.apply(0, [[6, 0, 0]], rcs=20, velocities=[[2, 0, 0]])
    ghost = out.cause == "ghost"
    np.testing.assert_allclose(out.range.values[ghost], 12, atol=1e-6)
    np.testing.assert_allclose(out.speed.values[ghost], 4, atol=1e-6)


def test_underbody_echoes_trail_a_moving_vehicle():
    sensor = radar({"range_resolution": 0.2}, echo=Underbody(10, 1))
    out = sensor.apply(0, [[20, 0, 0]] * 1, rcs=20, velocities=[[5, 0, 0]], seed=4)
    assert (out.range.values >= 20 - 1e-6).all()
    parked = sensor.apply(0, [[20, 0, 0]], rcs=20, seed=4)
    assert parked.hit.all()


def test_antenna_and_ground():
    see = radar({"view": np.pi / 2}, echo=Antenna([0, 1.0], [0, 20], 0.3))
    assert len(see.apply(0, [[0.1, 10, 0]], rcs=20).cause) == 0
    side = see.apply(0, [10 * np.array([np.cos(1), np.sin(1), 0])], rcs=20)
    np.testing.assert_allclose(side.rcs.values, 0, atol=0.5)
    ground = radar(echo=GroundBounce(0.6))
    levels = [
        ground.apply(0, [[d, 0, 0]], rcs=30, height=0.6).rcs.values.max()
        for d in np.arange(20, 120, 1.0)
    ]
    assert max(levels) > 34 and min(levels) < 18
    np.testing.assert_allclose(ground.apply(0, [[50, 0, 0]], rcs=30).rcs.values, 30, atol=0.5)


def test_weather():
    far = {"points": [[100, 0, 0]], "rcs": 30}
    heavy = Environment(rain=50)
    lost = radar(echo=RAIN).apply(0, **far, env=heavy).rcs.values.max() - 30
    np.testing.assert_allclose(lost, -2 * 0.1 * 1.13 * 50**0.717, atol=0.6)
    causes = [radar(echo=RAIN).apply(t, **far, env=heavy, seed=1) for t in range(50)]
    drops = np.concatenate([c.range.values[c.cause == "rain", 0] for c in causes])
    assert len(drops) > 10 and np.median(drops) < 40
    dry = [radar(echo=RAIN).apply(t, **far, seed=1).hit.all() for t in range(50)]
    assert all(dry)
    fog = radar(echo=FogLoss(1)).apply(0, **far, env=Environment(fog_visibility=50))
    assert abs(fog.rcs.values.max() - 30) < 0.5
    clear = radar(echo=FogLoss(1)).apply(0, **far, env=Environment(fog_visibility=np.inf))
    assert clear.hit.all() and abs(clear.rcs.values.max() - 30) < 0.5
    wet = radar(echo=WetCover([0, 1e-4], [0, 5]))
    for film, loss in ((0.5e-4, 5), (1e-4, 10), (2e-4, 20)):
        level = wet.apply(0, **far, env=Environment(cover_water=film)).rcs.values
        np.testing.assert_allclose(level, 30 - loss, atol=0.6)


def test_other_radars_raise_the_noise():
    sensor = radar(echo=RadarInterference(0.1))
    levels = [
        sensor.apply(0, [[50, 0, 0]], rcs=10, env=Environment(other_radars=n)).signal.values[0, 0]
        for n in (0, 30)
    ]
    np.testing.assert_allclose(levels[0] - levels[1], 10 * np.log10(4), atol=0.3)


def test_false_detections_come_at_the_given_rate():
    sensor = radar(echo=[FalseAlarms(3, (-10, 10)), RoadClutter(2, 40)])
    outs = [
        sensor.apply(t, np.zeros((0, 3)), rcs=[], velocity=[10, 0, 0], seed=1) for t in range(300)
    ]
    cause = np.concatenate([o.cause for o in outs])
    assert 2.4 < (cause == "noise").sum() / 300 < 3.4
    assert 1.5 < (cause == "clutter").sum() / 300 < 2.4
    speed = np.concatenate([o.speed.values[o.cause == "clutter", 0] for o in outs])
    assert (speed < -4).all() and speed.min() >= -10.6


def test_angle_noise_grows_to_the_sides_and_for_weak_echoes():
    sensor = radar(angles=AngleNoise([0, 1.0], [0.001, 0.01], weak=0.01))

    def spread(azimuth, rcs):
        point = [50 * np.cos(azimuth), 50 * np.sin(azimuth), 0]
        outs = [sensor.apply(t, [point], rcs=rcs, seed=1) for t in range(400)]
        return np.std([o.angles.errors["AngleNoise"][0, 0] for o in outs])

    np.testing.assert_allclose(spread(0, 60), 0.001, rtol=0.15)
    np.testing.assert_allclose(spread(1.0, 60), 0.01, rtol=0.15)
    assert spread(0, -10) > 0.003


def test_a_spinning_radar_shifts_with_speed():
    settings = {"dimensions": 2, "scan": "rotating", "rotation_rate": 4.0, "view": np.pi}
    sensor = radar(settings, range=DopplerShift(0.05), points=MotionDistortion())
    out = sensor.apply(0, [[50, 0, 0]], rcs=10, velocity=[10, 0, 0])
    np.testing.assert_allclose(out.range.values, 49.5, atol=1e-6)
    np.testing.assert_allclose(out.points.t_true, 0.125, atol=1e-9)
    np.testing.assert_allclose(out.points.values[0, 0], 49.5 - 1.25, atol=1e-6)


def test_max_detections_keeps_the_strongest():
    points = np.column_stack([np.arange(10, 60, 2.0), np.zeros(25), np.zeros(25)])
    out = radar({"max_detections": 5}).apply(0, points, rcs=0)
    assert len(out.cause) == 5 and out.range.values.max() < 20


def test_helpers():
    car = box_echoes([20, 0, 0], [4.5, 1.9, 1.5], 0.0, 12.0)
    assert (car.points[:, 0] <= 17.75 + 1e-9).all()  # only the side that faces the radar
    slanted = box_echoes([20, 0, 0], [4.5, 1.9, 1.5], 0.5, 12.0)
    assert 10 ** (car.rcs / 10).sum() > 10 ** (slanted.rcs / 10).sum()
    with pytest.raises(ValueError, match="Unknown kinds"):
        box_echoes([20, 0, 0], [4, 2, 2], 0, "cow")
    flat, tilted = surface_rcs([[10, 0, 0]] * 2, [0, 1.0], 1e-5, "metal")
    assert flat > tilted + 10


def test_mistakes_are_explained():
    good = {"points": [[10, 0, 0]], "rcs": 0}
    for change, message in (
        ({"points": [[0, 0, 0]]}, "not \\(0, 0, 0\\)"),
        ({"points": [[np.nan, 0, 0]]}, "finite"),
        ({"rcs": [1, 2]}, "rcs|broadcast"),
        ({"velocities": [1, 2, 3]}, "velocities"),
        ({"velocity": [1]}, "velocity"),
    ):
        with pytest.raises(ValueError, match=message):
            radar().apply(0, **{**good, **change})
    with pytest.raises(ValueError, match="one number"):
        radar().apply([0, 1], **good)
    with pytest.raises(ValueError, match="doesn't work on a radar"):
        radar(range=WhiteNoise(0.1))
    with pytest.raises(ValueError, match="doesn't work on a radar"):
        radar(range=EdgePoints(0.1, 1))
    with pytest.raises(ValueError, match="belongs under echo"):
        radar(range=FalseAlarms(1))
    with pytest.raises(ValueError, match="rotation_rate"):
        radar({"scan": "rotating"})
    with pytest.raises(ValueError, match="no speed"):
        radar({"dimensions": 2}, speed=SpeedFolding(0, 1))
    with pytest.raises(ConfigError, match="wrong kind of unit"):
        parse("sensor: Radar\nrated_rcs: 10 m\nrange:\n")


@dataclass(frozen=True)
class Birds(EchoSource):
    cause = "bird"
    group = "environment"
    units = {"rcs": "dBsm"}
    rcs: float

    def more(self, x, ctx):
        strength = 10 ** (self.rcs / 10) / 20**4 / ctx.rated_signal
        return Echoes(np.array([[20, 0, 0, 1, strength, 1]]), np.array([-1]))


@dataclass(frozen=True)
class Fade(Stage):
    group = "system"
    share: float

    def apply(self, x, ctx):
        return x * [1, 1, 1, 1, self.share, 1]


def test_custom_physics():
    text = (
        "sensor: Radar\necho:\n  errors:\n    - Birds: {rcs: 10 dBsm}\n    - Fade: {share: 0.1}\n"
    )
    out = parse(text, custom=[Birds, Fade]).apply(0, [[50, 0, 0]], rcs=20, seed=1)
    assert set(out.cause) == {"bird", "object"}
    np.testing.assert_allclose(sorted(out.rcs.values[:, 0]), [0, 10], atol=1)


def test_only_keeps_a_group():
    system = load("ars408").only("system")
    out = replace(system, threshold=60.0).apply(0, **scene(), seed=1)
    assert out.hit.all() and "EchoNoise" not in out.range.errors


def _person(radar, speed, **settings):
    echoes = box_echoes([[3, 0, 0]], [[0.35, 0.5, 1.7]], [0], ["pedestrian"], [[speed, 0, 0]])
    radar = replace(radar, **settings)
    scans = [
        radar.apply(t, echoes.points, rcs=echoes.rcs, velocities=echoes.velocities, seed=1)
        for t in np.arange(20) * 0.06
    ]
    return np.mean([np.sum(scan.hit) for scan in scans])


def test_reporting_neighbours_gives_more_detections():
    radar = load("iwr6843", vehicle="fixed")
    assert _person(radar, 0.4) > 2 * _person(radar, 0.4, merge_neighbours=True)


def test_a_radar_that_removes_what_stands_still():
    radar = load("iwr6843", vehicle="fixed")
    assert _person(radar, 0.0) == 0
    assert _person(radar, 0.4) > 5
    assert _person(radar, 0.0, sees_still=True) > 5
    with pytest.raises(ValueError, match="measures speed"):
        replace(load("cir304"), sees_still=False)


def test_the_small_radar_sees_the_ground_from_a_hovering_drone():
    x, y = (part.ravel() for part in np.meshgrid(np.linspace(1, 6, 40), np.linspace(-3, 3, 40)))
    ground = np.column_stack([x, y, np.full(x.size, -1.5)])
    given = {"rcs": np.full(x.size, -15.0), "velocity": [0, 0, 0], "seed": 1}
    assert load("iwr6843").apply(1.0, ground, **given).hit.any()
    assert not load("iwr6843", vehicle="fixed").apply(1.0, ground, **given).hit.any()


@pytest.mark.parametrize("name", ["ars408", "frgen21", "iwr6843", "cir304"])
@pytest.mark.parametrize("env", [vehicles.car(15, bumps=[1]), vehicles.drone(0.5, landing=1)])
def test_every_radar_works_in_the_surroundings_of_a_vehicle(name, env):
    scan = load(name).apply(1.0, [[5, 0, 0]], rcs=[20], env=env, seed=1)
    assert np.isfinite(scan.points.values[scan.hit]).all() and scan.hit.any()


def test_a_moving_small_radar_points_the_wrong_way_at_times():
    """Of an AWR1843 carried by hand, 18 to 23 % of detections had a speed that didn't fit."""
    points = np.array([[4.0, 0, 0]])
    radar, off, up = load("iwr6843"), [], []
    for t in range(300):
        scan = radar.apply(float(t), points, rcs=[10], velocity=[1.3, 0, 0], seed=1)
        same = scan.hit & (np.abs(scan.range.values.ravel() - 4) < 0.1)
        same &= np.abs(scan.speed.values.ravel() + 1.3) < 0.15
        angles = np.degrees(scan.angles.values[same])
        off.append(np.hypot(*angles.T) > 25)
        up.append(np.abs(angles[:, 1]))
    assert 0.1 < np.concatenate(off).mean() < 0.4
    assert 2 < np.median(np.concatenate(up)) < 8


def test_an_imaging_radar_sees_the_road_close_to_the_car():
    x, y = (part.ravel() for part in np.meshgrid(np.arange(3, 12, 0.06), np.arange(-4, 4, 0.06)))
    road = np.column_stack([x, y, np.full(x.size, -0.78)])
    slant = np.arccos(0.78 / np.linalg.norm(road, axis=1))
    rcs = surface_rcs(road, slant, 0.0036, "road")
    scan = load("frgen21").apply(1.0, road, rcs=rcs, velocity=[6, 0, 0], seed=1)
    distance = scan.range.values[scan.hit].ravel()
    assert 25 < (distance < 10).sum() < 150  # the real one: about 80 up to 8 m


@pytest.mark.parametrize("name", ["ars408", "frgen21"])
def test_a_wall_makes_about_as_many_ghosts_as_in_real_scenes(name):
    # Kraus et al., https://arxiv.org/abs/2404.01437: 0.17 to 0.21 for each detection of a person.
    sensor, rng = load(name, vehicle="car"), np.random.default_rng(0)
    causes = []
    for k in range(80):
        x, y, gap = rng.uniform(4, 25), rng.uniform(-3, 2), rng.uniform(1.3, 5.3)
        kind = ("pedestrian", "bicycle")[k % 2]
        some = box_echoes([[x, y, 0]], [[1, 0.5, 1.8]], 0, kind, [[2, 0, 0]], ids=[k])
        wall = Wall((0, y - gap), (60, y - gap))
        given = {"rcs": some.rcs, "velocities": some.velocities}
        causes.append(sensor.apply(k + 1.0, some.points, **given, walls=[wall], seed=1).cause)
    causes = np.concatenate(causes)
    assert 0.08 < (causes == "ghost").sum() / (causes == "object").sum() < 0.4


def _gaps(lost):
    """The share that was lost, and how many in a row on average."""
    return np.mean(lost), np.sum(lost) / np.count_nonzero(np.diff([False, *lost]) & lost)


@pytest.mark.parametrize("burst", [1, 5])
@pytest.mark.parametrize("rcs", [20, -90])  # seen, and too weak to be seen
def test_burst_loses_scans_in_a_row(burst, rcs):
    radar = load("ars408").only("Transport")
    radar = replace(radar, transport=replace(radar.transport, dropout=0.2, burst=burst))
    scan, lost = None, []
    for i in range(3000):
        scan = radar.apply(i / 10, [[20.0, 0, 0]], rcs=[rcs], previous=scan, seed=1)
        assert len(scan.points.t) == (rcs > 0)
        assert scan.points.delivered.all() != scan.lost or rcs < 0
        lost.append(scan.lost)
    share, gap = _gaps(lost)
    assert share == pytest.approx(0.2, abs=0.04)
    assert gap == pytest.approx(burst, rel=0.2)
    with pytest.raises(ValueError, match="earlier"):
        radar.apply(1.0, [[20.0, 0, 0]], rcs=[0], previous=scan)


def test_false_alarms_fill_the_height_of_a_4d_beam():
    radar = load("frgen21").only("FalseAlarms")
    radar = radar.with_pipeline("echo", Pipeline([FalseAlarms(count=200)]))
    for height in (10, 40):
        seen = replace(radar, beam_height=np.radians(height)).apply(
            0.0, [[50.0, 0, 0]], rcs=[-90], seed=1
        )
        up = np.degrees(seen.angles.values[seen.cause == "noise", 1])
        assert 0.4 * height < np.abs(up).max() < 0.5 * height + 1
