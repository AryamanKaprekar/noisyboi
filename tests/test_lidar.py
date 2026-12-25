import warnings
from dataclasses import dataclass, replace

import numpy as np
import pytest

from noisyboi import (
    Beams,
    Channel,
    ConfigError,
    Environment,
    LiDAR,
    Mirror,
    MotorVibration,
    Pattern,
    Pipeline,
    RandomVibration,
    Rings,
    Series,
    Stage,
    Transport,
    builtin_configs,
    estimate_incidence,
    load,
    parse,
    vehicles,
)
from noisyboi.errors import (
    Bias,
    Blooming,
    Detection,
    Dust,
    EchoNoise,
    EdgePoints,
    Fog,
    Interference,
    LaserDrift,
    LaserOffset,
    LaserPower,
    MotionDistortion,
    Rain,
    RangeLimits,
    Shake,
    SlantError,
    Snow,
    StrengthBias,
    SunGlare,
    WarmUp,
    WetSurfaces,
    WhiteNoise,
    WindowDirt,
)
from noisyboi.units import DEG

LIDARS = [name for name in builtin_configs() if isinstance(load(name), LiDAR)]
RAIN = Rain(1.076, 0.67, 0.0015, 50, 0.5, 5.8, 6)
FOG = Fog(0.046, 0.9, 1, 5)


def beams(n=20_000, elevation=0.0):
    azimuth = np.linspace(np.pi, -np.pi, n, endpoint=False)
    flat = np.cos(elevation) * np.ones(n)
    return np.column_stack(
        [flat * np.cos(azimuth), flat * np.sin(azimuth), np.sin(elevation) * np.ones(n)]
    )


def lidar(rated=(100, 0.9), measures_speed=False, **stages):
    channels = {k: Channel(Pipeline(np.atleast_1d(s).tolist())) for k, s in stages.items()}
    settings = {"rated_range": rated[0], "rated_reflectivity": rated[1]}
    if measures_speed:
        settings.update(dimensions=4, fourth_dimension="speed")
    return LiDAR(channels or {"range": Channel()}, scan="multibeam", **settings)


def scene(name):
    """One scan of a built-in LiDAR in a round room, some of which leave through a gap."""
    sensor = load(name)
    direction = sensor.beams(5).directions
    points = 15 * direction
    points[::7] = np.nan
    return sensor, points, direction


@pytest.mark.parametrize("name", LIDARS)
def test_errors_add_up_and_rows_stay_in_order(name):
    sensor, points, direction = scene(name)
    n, t = len(points), sensor.beams(5).t
    env = Environment(rain=30, snow=1, fog_visibility=100, window_dirt=0.2, sunlight=1)
    out = sensor.apply(
        t, points, directions=direction, reflectivity=np.full(n, 0.5), incidence=np.full(n, 0.7),
        velocity=[10, 0, 0], env=env, seed=3,
    )  # fmt: skip
    assert out.hit.any() and not out.hit.all()
    assert ("speed" in out) == sensor.measures_speed
    for channel in out.values():
        assert len(channel.values) == n
        total = channel.clean + sum(channel.errors.values())
        np.testing.assert_allclose(channel.values[out.hit], total[out.hit], atol=1e-9)
        assert np.isfinite(channel.values[channel.delivered]).all()
        assert np.isnan(channel.values[~channel.delivered]).all()
    distance = np.linalg.norm(out.points.values, axis=1)[out.hit]
    np.testing.assert_allclose(distance, 15, atol=2)


@pytest.mark.parametrize("name", LIDARS)
def test_clear_weather_gives_no_false_points(name):
    sensor, points, direction = scene(name)
    out = sensor.apply(5, points, directions=direction, seed=1)
    np.testing.assert_array_equal(out.points.delivered, out.hit)


def test_a_seed_is_one_sensor_and_each_time_a_new_scan():
    offsets = lidar(range=[LaserOffset(0.01), EchoNoise(0.001)])
    points = 10 * beams(5000)
    ring = np.arange(5000) % 8
    first, again, later, other = (
        offsets.apply(t, points, ring=ring, seed=s).range
        for t, s in ((0, 1), (0, 1), (1, 1), (0, 2))
    )
    np.testing.assert_array_equal(first.values, again.values)
    np.testing.assert_array_equal(first.errors["LaserOffset"], later.errors["LaserOffset"])
    assert not np.allclose(first.errors["LaserOffset"], other.errors["LaserOffset"])
    assert abs(np.corrcoef(first.errors["EchoNoise"].T, later.errors["EchoNoise"].T)[0, 1]) < 0.05


def test_detection_range_follows_the_laser_equation():
    """Twice the range needs four times the reflectivity, or a surface hit less at a slant."""
    sensor = lidar(echo=Detection())
    for reflectivity, slant, reach in ((0.9, 0, 100), (0.225, 0, 50), (0.9, 75.5225 * DEG, 50)):
        distance = np.linspace(1, 120, 5000)
        out = sensor.apply(
            0, beams(5000) * distance[:, None], reflectivity=np.full(5000, reflectivity),
            incidence=np.full(5000, slant), seed=0,
        )  # fmt: skip
        assert distance[out.hit].max() == pytest.approx(reach, rel=0.001)


def test_rain_matches_a_velodyne_in_real_rain():
    """0.15 % of free beams returned from drops at most, 95 % of these within 0.5 to 18 m."""
    direction = beams(1_000_000)
    out = lidar(echo=RAIN).apply(
        0, direction * np.nan, directions=direction, env=Environment(rain=50), seed=0
    )
    distance = out.range.values[out.points.delivered]
    assert len(distance) / 1e6 == pytest.approx(0.0015, rel=0.1)
    assert np.quantile(distance, 0.95) == pytest.approx(18, rel=0.08)
    assert distance.min() > 0.5 and not out.hit.any()


def test_rain_and_snow_weaken_the_return():
    points = 50 * beams(100)
    snow = Snow(5.55, 1.38, 0, 1, 0.5, 3.5, 1)
    for stage, env, loss in (
        (replace(RAIN, chance=0), Environment(rain=20), 1.076 * 20**0.67),
        (snow, Environment(snow=2), 5.55 * 2**1.38),
    ):
        out = lidar(echo=stage).apply(0, points, env=env, seed=0).signal
        decibels = -10 * np.log10(out.values / out.clean)
        np.testing.assert_allclose(decibels, loss * 0.1)  # 50 m there and back


@pytest.mark.parametrize(
    ("stage", "setting"),
    [(FOG, "fog_visibility"), (Dust(0.046, 0.9, 1, 5), "dust_visibility")],
)
def test_fog_and_dust(stage, setting):
    points = 30 * beams(2000)
    # A thin haze only weakens the return, by 3 / visibility per metre.
    out = lidar(echo=stage).apply(0, points, env=Environment(**{setting: 300}), seed=0)
    assert out.hit.all()
    np.testing.assert_allclose(out.signal.values / out.signal.clean, np.exp(-2 * 3 / 300 * 30))
    # In a thick one the sensor sees the fog itself, a few metres away.
    out = lidar(echo=stage).apply(0, points, env=Environment(**{setting: 30}), seed=0)
    assert not out.hit.any()
    assert 1 < np.median(out.range.values) < 3


@pytest.mark.parametrize("name", ["hfl110", "vlp_16", "utm_30lx"])
def test_infinite_visibility_is_clear_air(name):
    points = np.column_stack([np.full(50, 5.0), np.linspace(-1, 1, 50), np.zeros(50)])
    clear = Environment(fog_visibility=np.inf, dust_visibility=np.inf)
    seen = load(name).apply(1.0, points, env=clear, seed=1)
    usual = load(name).apply(1.0, points, seed=1)
    assert seen.hit.sum() == usual.hit.sum() > 40
    np.testing.assert_allclose(seen.range.values, usual.range.values, atol=0.02)


def test_shaking_tilts_a_scan_made_at_one_instant():
    points = 50 * beams(200)
    sensor = replace(load("hfl110"), channels={"points": Channel(Pipeline([Shake()]))})
    wave = RandomVibration(5, 5.5, 0.02)
    env = Environment(angular_vibration=wave)
    tilt = [
        np.linalg.norm(sensor.apply(3.0, points, env=env, seed=s).points.errors["Shake"], axis=1)
        for s in range(100)
    ]
    # about each axis, a wave of 0.02 rad/s at 5.25 Hz turns by 0.02 / (2 pi 5.25) rad
    turned = np.sqrt(np.mean(np.square(tilt)) / 2) / 50
    assert turned == pytest.approx(0.02 / (2 * np.pi * 5.25), rel=0.25)


def test_a_reflector_blooms_into_the_pixels_beside_it():
    sensor = load("hfl110")
    direction = sensor.beams().directions
    sign = np.argmin(np.linalg.norm(direction - [1, 0, 0], axis=1))
    reflectivity = np.full(len(direction), 0.1)
    reflectivity[sign] = 300
    points = np.full((len(direction), 3), np.nan)
    points[sign] = 10 * direction[sign]
    out = sensor.apply(0, points, directions=direction, reflectivity=reflectivity, seed=0)
    spilled = out.points.delivered & (np.arange(len(direction)) != sign)
    beside = np.degrees(np.arccos(np.clip(direction[spilled] @ direction[sign], -1, 1)))
    assert np.sum(beside < 2) >= 4


def test_the_glow_of_fog_peaks_where_the_model_says():
    visibility, distance = 40, np.linspace(1, 10, 100_001)
    seen = np.clip((distance - 1) / 4, 0, 1)
    profile = seen / distance**2 * np.exp(-6 * distance / visibility)
    direction = beams(10)
    out = lidar(echo=replace(FOG, scatter=0)).apply(
        0, direction * np.nan, directions=direction, env=Environment(fog_visibility=40), seed=0
    )
    assert out.range.values[0, 0] == pytest.approx(distance[profile.argmax()], abs=1e-3)
    strength = np.pi * 0.046 / visibility * 0.9 * profile.max() / (0.9 / 100**2)
    assert out.signal.values[0, 0] == pytest.approx(strength, rel=1e-6)


def test_heat_water_and_dirt_weaken_the_return():
    points = 20 * beams(5000)

    def left(stage, **env):
        out = lidar(echo=stage).apply(0, points, env=Environment(**env), seed=0).signal
        return (out.values / out.clean).ravel()

    np.testing.assert_allclose(left(LaserPower(0.002), temperature=75), 0.9)
    np.testing.assert_allclose(left(WetSurfaces(0.3), wetness=0.5), 0.85)
    np.testing.assert_allclose(left(WindowDirt(0), window_dirt=0.5), 0.25)
    patchy = left(WindowDirt(1), window_dirt=0.5)
    assert patchy.std() > 0.1
    assert np.sqrt(patchy).mean() == pytest.approx(0.5, abs=0.1)
    np.testing.assert_allclose(left(WindowDirt(1), window_dirt=0), 1)
    np.testing.assert_allclose(left(WindowDirt(1), window_dirt=1), 0)


def test_puddles_hide_wet_ground_but_not_walls():
    points = 10 * beams()
    sensor = lidar(echo=WetSurfaces(0.3, puddles=0.2))

    def left(slant, wetness=1, t=0):
        slant = np.full(len(points), slant * DEG)
        env = Environment(wetness=wetness)
        out = sensor.apply(t, points, incidence=slant, env=env, seed=3).signal
        return (out.values / out.clean).ravel()

    np.testing.assert_allclose(left(0), 0.7)
    np.testing.assert_allclose(left(80, wetness=0), 1)
    ground = left(80)
    np.testing.assert_allclose(np.unique(ground.round(6)), [0.05, 0.7])
    assert np.mean(ground < 0.1) == pytest.approx(0.2, abs=0.1)
    np.testing.assert_array_equal(left(80, t=5), ground)  # the puddles stay in place


def test_range_noise_matches_published_hdl_32e():
    """Two sensors in front of flat walls at 2 to 10 m (arXiv 1912.01297): each laser varied by 1.7
    to 3.4 mm around a straight line, and less than the datasheet's 2 cm at 25 m."""
    sensor = load("hdl_32e")
    noise = [s for s in sensor.channels["range"].pipeline.stages if s.name == "EchoNoise"][0]
    sensor = lidar(rated=(100, 0.2), range=noise)
    for distance, low, high in ((2, 1.7, 3.4), (10, 1.7, 3.4), (25, 2, 20)):
        out = sensor.apply(0, distance * beams(), reflectivity=np.full(20_000, 0.5), seed=0)
        spread = 1000 * np.linalg.norm(out.points.values, axis=1).std()
        assert low < spread < high


def test_aeva_noise_stays_just_below_a_real_one():
    """An Aeries II on a parked car, from Boreas Road Trip: median noise per direction. The model
    has surfaces of 30 % reflectivity. Range noise is at most what was seen, as the cells are
    wide enough to blur slanted surfaces."""
    aeva = load("aeries_i").only("intrinsic")
    for distance, ranges, speeds in [(11, 0.024, 0.040), (22, 0.050, 0.065), (90, 0.098, 0.111)]:
        points = distance * beams(20_000)
        ring = np.zeros(20_000, int)
        out = aeva.apply(0, points, reflectivity=np.full(20_000, 0.3), ring=ring, seed=0)
        assert 0.4 * ranges < np.nanstd(out.range.values) < ranges
        assert 0.6 * speeds < np.nanstd(out.speed.values) < speeds


def test_intensity_noise_grows_for_weak_returns_like_a_real_one():
    """A still Ouster OS1-64: 2 % of the value on its strongest returns, and 27 % on its weakest."""
    noise = [s for s in load("hdl_32e").pipeline("intensity").stages if s.name == "EchoNoise"][0]
    sensor = lidar(rated=(100, 0.2), intensity=noise)
    for distance, low, high in ((5, 0.018, 0.03), (95, 0.15, 0.27)):
        out = sensor.apply(0, distance * beams(), reflectivity=np.full(20_000, 0.2), seed=0)
        share = np.nanstd(out.intensity.values) / np.nanmean(out.intensity.values)
        assert low < share < high


@pytest.mark.parametrize("name", LIDARS)
def test_a_drone_at_full_throttle_works(name):
    sensor = load(name)
    pattern = sensor.beams(0, 0.05)
    out = sensor.apply(pattern.t, 10 * pattern.directions, env=vehicles.drone(1.0), seed=0)
    assert out.hit.any()


def test_sun_blinds_only_beams_that_face_it():
    direction = beams()
    sensor = lidar(echo=SunGlare(3 * DEG, 0.2, 0.5, 100))
    results = [
        sensor.apply(
            0, direction * np.nan, directions=direction, seed=0,
            env=Environment(sunlight=light, sun_direction=[0, 2, 0]),
        ).points.delivered
        for light in (0.1, 1)
    ]  # fmt: skip
    assert not results[0].any()
    away = np.degrees(np.arccos(direction[:, 1]))
    assert away[results[1]].max() == pytest.approx(3, abs=0.1)
    assert results[1].sum() == pytest.approx(0.5 * (away < 3).sum(), rel=0.2)


def test_other_lidars_add_random_points():
    direction = beams(200_000)
    out = lidar(echo=Interference(0.001, 80)).apply(
        0, direction * np.nan, directions=direction, env=Environment(other_lidars=5), seed=0
    )
    distance = out.range.values[out.points.delivered]
    assert len(distance) == pytest.approx(1000, rel=0.15)
    assert distance.mean() == pytest.approx(40, rel=0.1)


def test_reflectors_bloom_into_nearby_beams():
    direction = beams()
    points = 60 * direction
    sign = np.arccos(direction[:, 0]) < 0.5 * DEG
    points[sign] = 20 * direction[sign]
    reflectivity = np.where(sign, 300, 0.1)
    out = lidar(echo=Blooming(0.01, 0.5 * DEG)).apply(0, points, reflectivity=reflectivity, seed=0)
    ghosts = out.points.delivered & ~out.hit
    away = np.degrees(np.arccos(direction[ghosts, 0]))
    assert ghosts.any() and away.min() > 0.5 and away.max() < 1
    np.testing.assert_allclose(out.range.values[ghosts], 20)


def test_noise_grows_as_the_return_weakens():
    direction = beams(40_000)
    distance = np.repeat([10, 100], 20_000)
    noise = lidar(range=EchoNoise(0.006, 0.02, 0.01))
    args = {"reflectivity": np.full(40_000, 0.9), "seed": 0}
    for light in (0, 1):
        out = noise.apply(0, direction * distance[:, None], env=Environment(sunlight=light), **args)
        error = out.range.errors["EchoNoise"].reshape(2, -1).std(axis=1)
        expected = np.sqrt(0.006**2 + 0.02**2 / np.array([100, 1]) + 0.01**2 * light)
        np.testing.assert_allclose(error, expected, rtol=0.03)


def test_laser_errors():
    direction = beams(4000)
    ring = np.arange(4000)

    def error(stage, t=0, **kwargs):
        out = lidar(range=stage).apply(t, 10 * direction, ring=ring, seed=0, **kwargs)
        return out.range.errors[type(stage).__name__].ravel()

    assert error(LaserOffset(0.004)).std() == pytest.approx(0.004, rel=0.05)
    drift = LaserDrift(0.003, 600)
    start, soon, late = (error(drift, t) for t in (0, 1, 5000))
    assert start.std() == pytest.approx(0.003, rel=0.05)
    assert np.std(soon - start) < 0.0002 < 0.002 < np.std(late - start)
    np.testing.assert_allclose(error(WarmUp(0.014, 600), 600), 0.014 / np.e)
    bias = error(StrengthBias(0.002), reflectivity=np.full(4000, 0.9))
    np.testing.assert_allclose(bias, -0.002 * 2)  # a hundred times the weakest


def test_slanted_surfaces():
    n = 20_000
    stage = SlantError(beam=0.002, bias=0.05, noise=0.1, limit=10)
    out = lidar(range=stage).apply(0, 20 * beams(n), incidence=np.full(n, 80 * DEG), seed=0)
    covered = 0.002 * 20 * np.tan(80 * DEG)
    error = out.range.errors["SlantError"]
    assert error.mean() == pytest.approx(-0.05 * covered, rel=0.05)
    assert error.std() == pytest.approx(0.1 * covered, rel=0.05)
    assert not lidar(range=stage).apply(0, beams(n), seed=0).range.errors["SlantError"].any()


@pytest.mark.parametrize(("gap", "mixed"), [(0.5, True), (5, False)])
def test_points_between_an_object_and_its_background(gap, mixed):
    direction = beams(3600)  # 0.1 degrees apart
    near = np.arange(3600) // 10 % 2 == 0
    points = direction * np.where(near, 10, 10 + gap)[:, None]
    out = lidar(range=EdgePoints(beam=0.1 * DEG, merge=1)).apply(0, points, seed=0)
    between = (out.range.values > 10 + 1e-6) & (out.range.values < 10 + gap - 1e-6)
    # The beams are as wide as their spacing, so on average an edge falls inside one of them.
    assert between.sum() == pytest.approx(359 if mixed else 0, abs=40 if mixed else 0)


def test_a_slanted_wall_has_no_edges():
    direction = beams(3600)
    ahead = direction[:, 0] > 0.05
    points = direction[ahead] * (3 / direction[ahead, 0])[:, None]
    out = lidar(range=EdgePoints(beam=0.1 * DEG, merge=1)).apply(0, points, seed=0)
    assert not out.range.errors["EdgePoints"].any()


def test_range_limits():
    points = np.array([[0.5, 0, 0], [5, 0, 0], [50, 0, 0]])
    out = lidar(range=RangeLimits(1, 30)).apply(0, points, seed=0)
    np.testing.assert_array_equal(out.hit, [False, True, False])


def spinning(**settings):
    channels = {"points": Channel(Pipeline([MotionDistortion()]))}
    return LiDAR(channels, rotation_rate=10, **settings)


def test_a_moving_sensor_distorts_the_scan():
    # Clockwise from behind: left, front, right, at a quarter, half and three quarters of a turn.
    points = np.array([[-20, 0, 0], [0, 20, 0], [20, 0, 0], [0, -20, 0]], dtype=float)
    out = spinning().apply(3, points, velocity=[10, 0, 0], seed=0).points
    np.testing.assert_allclose(out.t_true - 3, [0, 0.025, 0.05, 0.075], atol=1e-12)
    np.testing.assert_allclose(
        out.values - points, [[-x, 0, 0] for x in (0, 0.25, 0.5, 0.75)], atol=1e-9
    )
    # Turning left makes the world appear to turn right.
    out = spinning().apply(3, points, turn_rate=[0, 0, 1], seed=0).points
    np.testing.assert_allclose(out.values[2], [20 * np.cos(0.05), -20 * np.sin(0.05), 0])
    still = spinning().apply(3, points, seed=0).points.values
    np.testing.assert_allclose(still, points, atol=1e-12)
    other_way = spinning(clockwise=False).apply(3, points, seed=0).points.t_true - 3
    np.testing.assert_allclose(other_way, [0, 0.075, 0.05, 0.025], atol=1e-12)


def test_motion_leaves_rain_where_it_was_measured():
    direction = beams(20_000)
    sensor = replace(spinning(), channels={
        "echo": Channel(Pipeline([replace(RAIN, chance=1)])), **spinning().channels
    })  # fmt: skip
    out = sensor.apply(
        0, direction * np.nan, directions=direction, velocity=[30, 0, 0],
        env=Environment(rain=50), seed=0,
    )  # fmt: skip
    np.testing.assert_allclose(np.linalg.norm(out.points.values, axis=1), out.range.values.ravel())


def test_shaking_turns_the_points():
    points = 50 * beams(3000)
    sensor = replace(spinning(), channels={"points": Channel(Pipeline([Shake()]))})
    slow = Series([0, 0.05, 0.1], [[0, 1, 0], [0, -1, 0], [0, 1, 0]])
    out = sensor.apply(0, points, env=Environment(angular_vibration=slow), seed=0).points
    size = np.linalg.norm(out.errors["Shake"], axis=1)
    assert 0.2 < size.max() < 1.3  # the angle stays under 0.0125 * 2 rad
    np.testing.assert_allclose(np.linalg.norm(out.values, axis=1), 50)
    motor = Environment(angular_vibration=MotorVibration(rpm=3000, rms=0.1))
    assert 0 < np.abs(sensor.apply(0, points, env=motor, seed=0).points.errors["Shake"]).max() < 0.1


def test_4d_measures_speed():
    direction = beams(1000, 30 * DEG)
    points = 20 * direction
    sensor = lidar(measures_speed=True, echo=replace(RAIN, chance=0))
    still = sensor.apply(0, points, velocity=[10, 0, 0], seed=0).speed
    np.testing.assert_allclose(still.values, -10 * direction[:, :1], atol=1e-12)
    given = sensor.apply(0, points, speed=np.full(1000, 7.0), seed=0).speed
    np.testing.assert_allclose(given.values, 7)
    # Drops fall past the sensor, so they come closer to a beam that looks up.
    rain = lidar(measures_speed=True, echo=replace(RAIN, chance=1))
    out = rain.apply(0, direction * np.nan, directions=direction, env=Environment(rain=50), seed=0)
    np.testing.assert_allclose(out.speed.values, -3)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("dimensions: 5\nrotation_rate: 10 Hz\nrange:", "dimensions must be 2, 3 or 4, not 5"),
        ("scan: solid\nrange:", "rotating or multibeam"),
        ("range:", "needs a rotation_rate"),
        ("scan: multibeam\nrotation_rate: 10 Hz\nrange:", "doesn't spin"),
        (
            "dimensions: 2\nrotation_rate: 9\n"
            "pattern: {Rings: {elevations: [0, 1], firing_time: 1}}\nrange:",
            "one plane",
        ),
        ("scan: multibeam\nspeed:", "fourth_dimension: speed"),
        ("scan: multibeam\ndimensions: 4\nrange:", "set fourth_dimension to speed or intensity"),
        ("scan: multibeam\nfourth_dimension: speed\nrange:", "dimensions: 4"),
        ("scan: multibeam\npattern: {Rings: {elevations: 0, firing_time: 1}}\nrange:", "use Grid"),
        ("scan: multibeam\npattern: {Spiral: {}}\nrange:", "Unknown pattern 'Spiral'.*custom"),
        (
            "scan: multibeam\npattern: {Mirror: {mirror_rate: 1 s, arc: 1, step: 0.1}}\nrange:",
            "pattern > Mirror.mirror_rate.*wrong kind",
        ),
        ("scan: multibeam\nrated_range: 5 deg\nrange:", "rated_range.*wrong kind"),
        ("scan: multibeam\nrange: {output_rate: 5 Hz}", "no output_rate"),
        ("scan: multibeam\nrange: {errors: [{WhiteNoise: {density: 1}}]}", "use EchoNoise"),
        ("beams: 5\nrange:", "Unknown key 'beams'.*rotation_rate"),
    ],
)
def test_impossible_settings_are_explained(text, message):
    with pytest.raises(ConfigError, match=message):
        parse(f"sensor: LiDAR\n{text}")


def test_kinds_of_lidar():
    kinds = {(s.dimensions, s.fourth_dimension, s.scan) for s in map(load, LIDARS)}
    assert kinds == {
        (2, None, "rotating"),
        (3, None, "rotating"),
        (3, None, "multibeam"),
        (4, "speed", "multibeam"),
        (4, "intensity", "rotating"),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        parse("sensor: LiDAR\ndimensions: 2\nscan: multibeam\nrange:")
        with pytest.raises(UserWarning, match="spins and measures speed"):
            parse(
                "sensor: LiDAR\ndimensions: 4\nfourth_dimension: speed\n"
                "rotation_rate: 10 Hz\nrange:"
            )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"points": np.zeros((5, 3))}, r"\(0, 0, 0\)"),
        ({"points": np.full((5, 3), np.nan)}, "pass directions"),
        ({"points": np.ones((5, 2))}, "shape"),
        ({"directions": -np.ones((5, 3))}, "point from the sensor"),
        ({"reflectivity": [1, 2]}, "reflectivity must have shape"),
        ({"reflectivity": -np.ones(5)}, "negative"),
        ({"incidence": np.full(5, 45)}, "incidence must be between"),
        ({"speed": np.ones(5)}, "measures speed"),
        ({"t": np.arange(4)}, "t must be"),
        ({"t": np.arange(5), "velocity": [1, 0, 0]}, "one scan at a time"),
        ({"ring": np.full(5, -1)}, "whole numbers"),
    ],
)
def test_wrong_input_is_explained(change, message):
    with pytest.raises(ValueError, match=message):
        spinning().apply(**{"t": 0, "points": np.ones((5, 3)), **change})


def test_2d_rejects_a_point_cloud():
    points = np.array([[10, 0, 0], [10, 0, 5]])
    with pytest.raises(ValueError, match="one flat plane"):
        load("utm_30lx").apply(0, points)


def test_packets():
    points = 10 * beams(3600)
    transport = Transport(delay=0.001, dropout=0.2, clock_offset=0.5, clock_drift=1e-4)
    sensor = replace(spinning(), packet_time=0.001, transport=transport)
    out = sensor.apply(100, points, seed=0).points
    packet = np.floor((out.t_true - 100) / 0.001 + 1e-9)
    lost = [np.unique(out.delivered[packet == p]) for p in np.unique(packet)]
    assert np.mean([len(x) == 1 for x in lost]) > 0.9  # rounding may move an edge point
    assert out.delivered.mean() == pytest.approx(0.8, abs=0.15)
    wait = out.t_arrival - out.t_true
    assert wait.min() >= 0.001 - 1e-9 and wait.max() <= 0.002 + 1e-9
    np.testing.assert_allclose(out.t - out.t_true, 0.5 + 0.01, atol=1e-4)


def test_many_scans_in_one_call():
    points = np.tile(10 * beams(1000), (3, 1))
    t = np.repeat([0, 0.1, 0.2], 1000) + np.tile(np.arange(1000) / 1e4, 3)
    env = Environment(window_dirt=Series([0, 0.2], [0, 1]))
    out = load("vlp_16").apply(t, points, env=env, seed=0)
    counts = out.hit.reshape(3, -1).sum(axis=1)
    assert counts[0] > 900 and counts[2] < 100


def test_an_empty_scan():
    out = load("hdl_32e").apply(0, np.empty((0, 3)), seed=0)
    assert out.points.values.shape == (0, 3)


def test_intensity_is_low_for_rain_and_needs_reflectivity():
    direction = beams(200_000)
    sensor = load("hdl_32e").only("environment")
    env = Environment(rain=50)
    args = {"directions": direction, "env": env, "seed": 0}
    points = np.where(np.arange(200_000)[:, None] % 2, 20 * direction, np.nan)
    assert "intensity" not in sensor.apply(0, points, **args)
    out = sensor.apply(0, points, reflectivity=np.full(200_000, 0.5), **args)
    false = out.points.delivered & ~out.hit
    assert np.median(out.intensity.values[false]) < 0.05 < 0.4 < out.intensity.values[out.hit].min()


def test_custom_physics():
    @dataclass(frozen=True)
    class BlackCars(Stage):
        group = "environment"
        units = {"further": "m"}
        further: float

        def apply(self, x, ctx):
            y = x.copy()
            y[(ctx.distance > self.further) & (ctx.reflectivity < 0.1)] = np.nan
            return y

    text = "sensor: LiDAR\nscan: multibeam\necho: {errors: [{BlackCars: {further: 15 m}}]}"
    points = np.array([[10, 0, 0], [20, 0, 0], [20, 0, 0]])
    out = parse(text, custom=[BlackCars]).apply(0, points, reflectivity=[0.05, 0.05, 0.5])
    np.testing.assert_array_equal(out.hit, [True, False, True])


def test_white_noise_is_refused_in_python_too():
    with pytest.raises(ValueError, match="doesn't work on scans"):
        lidar(range=WhiteNoise(1))


def test_a_velodyne_keeps_its_targets_in_light_snow_and_loses_them_in_heavy_rain():
    """Boards of 50 % at 50, 58 and 66 m: 6 % fewer points at most at 0.4 mm/h of snow, and none
    left in rain of about 50 mm/h. The model loses most with wet boards and drops on the window."""
    points = np.concatenate([d * beams(2000) for d in (50, 58, 66)])
    ring = np.arange(6000) % 16
    sensor = replace(load("vlp_16"), transport=Transport())

    def seen(**env):
        kw = {"reflectivity": np.full(6000, 0.5), "ring": ring, "env": Environment(**env)}
        hits = [sensor.apply(5000, points, seed=s, **kw).hit for s in range(20)]
        return np.mean(hits, axis=0).reshape(3, -1).mean(axis=1)

    assert seen(snow=0.4).min() > 0.94 * seen().min() > 0.9
    assert seen(rain=50, wetness=1, window_dirt=0.4).max() < 0.5


def test_some_lasers_of_a_velodyne_reach_further_than_others():
    """On a real VLP-16, the weakest of 13 lasers needed four times the reflectivity of the best."""
    points, ring = 100 * beams(16_000), np.arange(16_000) % 16
    sensor = replace(load("vlp_16"), transport=Transport())
    needed = np.full(16, np.nan)
    for reflectivity in np.geomspace(1, 0.05, 40):  # leaves the lowest that half of them see
        out = sensor.apply(0, points, reflectivity=np.full(16_000, reflectivity), ring=ring, seed=1)
        needed[out.hit.reshape(-1, 16).mean(axis=0) > 0.5] = reflectivity
    assert 2.5 < np.nanmax(needed) / np.nanmin(needed) < 12
    assert 0.25 < np.nanmedian(needed) < 0.6


@pytest.mark.parametrize(
    ("name", "a_second"),
    [
        ("hdl_32e", 695_000),
        ("vlp_16", 289_000),
        ("utm_30lx", 43_200),
        ("hfl110", 102_400),
        ("unitree_l2", 64_800),
    ],
)
def test_beams_match_the_datasheet_rate(name, a_second):
    sensor = load(name)
    beams = sensor.beams(3, 1)
    assert len(beams) == pytest.approx(a_second, rel=0.003)
    assert beams.t.min() >= 3 - 1e-9 and beams.t.max() < 4 + 1e-4
    assert np.all(np.diff(beams.t) >= 0)
    np.testing.assert_allclose(np.linalg.norm(beams.directions, axis=1), 1)
    # Two halves of a second are the same beams as the whole.
    halves = [sensor.beams(t, 0.5) for t in (3, 3.5)]
    np.testing.assert_allclose(np.concatenate([h.t for h in halves]), beams.t)


def test_a_velodyne_draws_level_rings():
    beams = load("hdl_32e").beams()
    elevation = np.degrees(np.arcsin(beams.directions[:, 2]))
    for ring in range(32):
        assert np.ptp(elevation[beams.ring == ring]) < 1e-9
    np.testing.assert_allclose(np.diff(np.unique(elevation.round(6))), 4 / 3, atol=0.02)


def spots(sensor, t, duration):
    """Which patches of 1 by 1 degree the beams reach, from the horizon to 60 degrees up."""
    x, y, z = sensor.beams(t, duration).directions.T
    up = np.degrees(np.arcsin(z))
    around = np.degrees(np.arctan2(y, x)) % 360
    keep = (up >= 0) & (up < 60)
    return set(zip(around[keep].astype(int), up[keep].astype(int), strict=True))


def test_the_l2_fills_in_over_time_and_a_velodyne_does_not():
    filled = {}
    for name in ("unitree_l2", "vlp_16"):
        sensor = load(name)
        turn = 1 / sensor.rotation_rate
        filled[name] = [len(spots(sensor, 0, k * turn)) / (360 * 60) for k in (1, 10)]
    assert filled["unitree_l2"][1] > 3 * filled["unitree_l2"][0]
    assert filled["vlp_16"][1] < 1.05 * filled["vlp_16"][0]


def test_l2_arcs_pass_the_zenith_and_dip_below_the_horizon():
    beams = load("unitree_l2").beams(0, 1 / 216)
    elevation = np.degrees(np.arcsin(beams.directions[:, 2]))
    assert len(beams) == 300 and elevation.max() > 89
    assert elevation[0] == pytest.approx(-6) and elevation[-1] == pytest.approx(-6, abs=0.7)
    # The two ends point in opposite directions, apart from the slow turn meanwhile.
    ends = np.degrees(np.arctan2(beams.directions[[0, -1], 1], beams.directions[[0, -1], 0]))
    turned = 360 * 5.55 * (beams.t[-1] - beams.t[0])
    assert np.diff(ends)[0] % 360 == pytest.approx(180 + turned)


def test_l2_matches_a_real_one_without_the_part_below_the_horizon():
    """By its manual, 216 mirror sides a second draw 300 points each over 180 degrees: 0.6 degrees
    apart, in half of 4.63 ms. The arcs start at heights spread over one step."""
    sensor = replace(load("unitree_l2"), pattern=Mirror(216, 180 * DEG, 0.6 * DEG))
    beams = sensor.beams(0, 100 / 216 - 1e-6)
    t = beams.t.reshape(100, 300)
    np.testing.assert_allclose(t[:, -1] - t[:, 0], 2.31e-3, rtol=0.005)
    height = np.degrees(np.arcsin(beams.directions[:, 2])).reshape(100, 300)
    np.testing.assert_allclose(np.diff(height[:, :140]), 0.6, atol=1e-6)
    assert np.ptp(height[:, 0]) == pytest.approx(0.6, abs=0.03)


def test_l2_range_is_that_of_the_datasheet():
    for reflectivity, reach in ((0.1, 15), (0.9, 30)):
        distance = np.linspace(1, 50, 5000)
        out = (
            load("unitree_l2")
            .only("system", "intrinsic")
            .apply(
                9999,
                beams(5000) * distance[:, None],
                reflectivity=np.full(5000, reflectivity),
                seed=1,
            )
        )
        assert np.quantile(distance[out.hit], 0.99) == pytest.approx(reach, rel=0.06)


def test_intensity_as_the_fourth_dimension_is_always_there():
    beams = load("unitree_l2").beams(0, 0.1)
    out = load("unitree_l2").apply(beams.t, 5 * beams.directions, ring=beams.ring, seed=0)
    assert np.nanmean(out.intensity.values) == pytest.approx(0.3, abs=0.01)
    with pytest.raises(ValueError, match="pass the t of every point"):
        load("unitree_l2").apply(0, 5 * beams.directions, velocity=[1, 0, 0])
    out = load("unitree_l2").apply(beams.t, 5 * beams.directions, velocity=[1, 0, 0], seed=0)
    late = out.points.errors["MotionDistortion"][-300:]
    np.testing.assert_allclose(late[~np.isnan(late[:, 0]), 0], -0.1, atol=0.006)


@pytest.mark.parametrize("name", ["hdl_32e", "vlp_16", "utm_30lx", "hfl110", "aeries_i"])
def test_time_from_the_direction_matches_the_pattern(name):
    sensor = load(name)
    beams = sensor.beams(2)
    out = sensor.apply(2, 5 * beams.directions, seed=0)
    late = np.abs(out.points.t_true - beams.t)
    # The very first and last beams can swap ends.
    assert np.mean(late < 1e-6) > 0.99
    np.testing.assert_array_equal(
        sensor.pattern.rings(np.arcsin(beams.directions[:, 2])), beams.ring
    )


def test_picking_beams_from_a_dense_cloud():
    around, up = np.meshgrid(np.arange(-180, 180, 0.25) * DEG, np.arange(-20, 20, 0.25) * DEG)
    dense = np.column_stack(
        [np.cos(up).ravel() * np.cos(around).ravel(), np.cos(up).ravel() * np.sin(around).ravel(),
         np.sin(up).ravel()]
    )  # fmt: skip
    dense *= np.linspace(5, 50, len(dense))[:, None]
    dense[::1000] = np.nan
    pulses = load("vlp_16").beams()
    points, row = pulses.sample(dense)
    found = row >= 0
    assert found.mean() > 0.98
    np.testing.assert_array_equal(points[found], dense[row[found]])
    assert np.isnan(points[~found]).all()
    unit = points[found] / np.linalg.norm(points[found], axis=1)[:, None]
    assert np.arccos(np.sum(unit * pulses.directions[found], axis=1).clip(-1, 1)).max() < 0.0051
    assert (pulses.sample(np.empty((0, 3)))[1] == -1).all()


def test_custom_pattern():
    @dataclass(frozen=True)
    class Fan(Pattern):
        units = {"width": "rad"}
        width: float

        def beams(self, lidar, start, duration):
            angle = np.linspace(-self.width / 2, self.width / 2, 11)
            flat = np.column_stack([np.cos(angle), np.sin(angle), 0 * angle])
            return Beams(np.full(11, start), flat, np.zeros(11, dtype=int))

    text = "sensor: LiDAR\nscan: multibeam\npattern: {Fan: {width: 90 deg}}\nrange:"
    sensor = parse(text, custom=[Fan])
    fan = sensor.beams(1, 0.1)
    assert np.degrees(np.arctan2(*fan.directions[-1, 1::-1])) == pytest.approx(45)
    assert sensor.apply(fan.t, 5 * fan.directions).hit.all()
    with pytest.raises(ValueError, match="Give a duration"):
        sensor.beams()
    with pytest.raises(ValueError, match="no pattern"):
        spinning().beams()


@pytest.mark.parametrize(
    "name", ["hdl_32e", "vlp_16", "utm_30lx", "hfl110", "unitree_l2", "aeries_i"]
)
@pytest.mark.parametrize("span", [0, 0.001, 0.1])
def test_scans_shorter_than_a_wave_can_shake(name, span):
    t = np.linspace(1, 1 + span, 50) if span else 1.0
    points = np.column_stack([np.full(50, 5.0), np.linspace(-1, 1, 50), np.zeros(50)])
    slow = Environment(angular_vibration=RandomVibration(2, 8, 0.02))
    for env in (vehicles.car(15), vehicles.drone(0.5), slow):
        assert load(name).apply(t, points, env=env, seed=1).hit.any()


def street(elevations, step):
    """A road, a wall on the left and one ahead, with the true incidence and the ring."""
    up, side = np.meshgrid(np.radians(elevations), np.radians(np.arange(-180, 180, step)))
    up, side = up.T.ravel(), side.T.ravel()
    way = np.column_stack([np.cos(up) * np.cos(side), np.cos(up) * np.sin(side), np.sin(up)])
    with np.errstate(divide="ignore"):
        reach = np.stack([-1.8 / way[:, 2], 12 / way[:, 1], 60 / way[:, 0]])
    reach[reach <= 0] = np.inf
    distance, which = reach.min(axis=0), reach.argmin(axis=0)
    facing = np.abs(way[np.arange(len(way)), [2 - w for w in which]])
    seen = distance < 100
    ring = np.repeat(np.arange(len(elevations)), len(way) // len(elevations))
    return (way * distance[:, None])[seen], np.arccos(facing[seen]), ring[seen]


@pytest.mark.parametrize("lasers, step", [(16, 0.2), (32, 0.166), (64, 0.38)])
def test_incidence_from_the_neighbors(lasers, step):
    points, true, ring = street(np.linspace(-30, 10, lasers), step)
    for given in (None, ring):
        off = np.degrees(np.abs(estimate_incidence(points, given) - true))
        assert np.quantile(off, 0.95) < 0.1
    mixed = np.random.default_rng(0).permutation(len(points))
    np.testing.assert_allclose(
        estimate_incidence(points[mixed]), estimate_incidence(points)[mixed], atol=1e-6
    )


def test_incidence_of_one_ring_and_of_gaps():
    side = np.radians(np.arange(-40, 40, 0.25))
    wall = np.column_stack([np.full(len(side), 5.0), 5 * np.tan(side), 0 * side])
    np.testing.assert_allclose(estimate_incidence(wall), np.abs(side), atol=1e-6)
    wall[10] = np.nan
    assert np.flatnonzero(np.isnan(estimate_incidence(wall))).tolist() == [10]
    assert estimate_incidence(wall[:1]).tolist() == [0]
    assert estimate_incidence(np.zeros((0, 3))).shape == (0,)


def test_missing_incidence_warns():
    points, true, _ = street(np.linspace(-30.67, 10.67, 32), 1.0)
    sensor = load("hdl_32e")
    with pytest.warns(UserWarning, match="Without incidence"):
        sensor.apply(0, points, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sensor.apply(0, points, incidence=true, seed=0)


def test_too_many_lasers_warn():
    points, true, ring = street(np.linspace(-30, 10, 64), 1.0)
    sensor = load("hdl_32e")
    with pytest.warns(UserWarning, match="other lasers"):
        sensor.apply(0, points, incidence=true, seed=0)
    mine = replace(sensor, pattern=Rings(np.radians(np.linspace(-30, 10, 64)), 5e-5))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sensor.apply(0, points, incidence=true, ring=ring, seed=0)
        mine.apply(0, points, incidence=true, seed=0)


def test_moving_objects_and_the_own_vehicle_in_a_distorted_scan():
    points = np.array([[-20, 0, 0], [0, 20, 0], [20, 0, 0], [0, -2, 0]], dtype=float)
    given = {"velocity": [10, 0, 0], "seed": 0}
    speeds = [[0, 0, 0], [0, 0, 0], [-15, 0, 0], [10, 0, 0]]
    out = spinning().apply(3, points, velocities=speeds, **given).points
    np.testing.assert_allclose(
        (out.values - points)[:, 0], [0, -0.25, -25 * 0.05, 0], atol=1e-9
    )  # the oncoming car comes closer faster, and the own one stays
    alone = spinning().apply(3, points, velocities=speeds, seed=0).points
    np.testing.assert_allclose((alone.values - points)[2], [-15 * 0.05, 0, 0], atol=1e-9)
    fmcw = lidar(measures_speed=True, speed=Bias(0.0))
    out = fmcw.apply(0, points[2:3], velocities=[[-15, 0, 0]], velocity=[10, 0, 0], seed=0)
    np.testing.assert_allclose(out.speed.values, -25)
    with pytest.raises(ValueError, match="velocities"):
        spinning().apply(3, points, velocities=[1, 2, 3], seed=0)


@pytest.mark.parametrize("name", ["utm_30lx", "hfl110", "aeries_i", "vlp_16"])
def test_burst_goes_on_from_scan_to_scan(name):
    lidar = load(name).only("Transport")
    one_packet = not lidar.packet_time
    burst = 5 if one_packet else 400
    lidar = replace(lidar, transport=replace(lidar.transport, dropout=0.2, burst=burst))
    way = lidar.beams(0.0).directions
    way = way[:: max(1, len(way) // 2000)] if one_packet else way[:: len(way) // 200]
    scan, lost, seams = None, [], []
    for i in range(2000 if one_packet else 600):
        before = scan and scan.lost
        scan = lidar.apply(i / 10, 5 * way[:50] if one_packet else 5 * way, previous=scan, seed=1)
        first = np.argmin(scan.points.t_true)
        lost.append(not scan.points.delivered[first])
        seams.append(before == lost[-1])
    lost = np.array(lost)
    if one_packet:
        assert np.mean(lost) == pytest.approx(0.2, abs=0.05)
        gaps = np.count_nonzero(np.diff([False, *lost]) & lost)
        assert lost.sum() / gaps == pytest.approx(burst, rel=0.25)
    else:
        assert np.mean(seams[1:]) > 0.98  # with new luck for each scan it would be 0.68


@pytest.mark.parametrize("name", LIDARS)
def test_an_empty_scan_of_a_moving_lidar(name):
    env = Environment(rain=20, fog_visibility=100, sunlight=1, angular_vibration=[0.1, 0.1, 0.1])
    lidar, nothing = load(name), (np.empty(0), np.empty((0, 3)))
    first = lidar.apply(*nothing, velocity=[9, 0, 0], env=env, seed=0)
    assert first.points.values.shape == (0, 3)
    # It says nothing about lost packets, so what came before it still counts.
    beams = lidar.beams(1.0)
    full = lidar.apply(beams.t, 5 * beams.directions, previous=first, seed=0)
    assert lidar.apply(*nothing, previous=full, seed=0).lost == full.lost is False
    with pytest.raises(ValueError, match="earlier"):
        lidar.apply(beams.t, 5 * beams.directions, previous=full, seed=0)
