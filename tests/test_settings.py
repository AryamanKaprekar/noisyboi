"""Every number that sets the size of an error can be changed in the file, with its unit."""

import math

import numpy as np
import pytest
import yaml

from noisyboi import (
    Environment,
    Series,
    Wall,
    box_echoes,
    builtin_text,
    config,
    glass,
    load,
    surface_rcs,
    vehicles,
)
from noisyboi.errors import FogLoss, Haze, Snow, SnowEcho
from noisyboi.vehicles import Landing, RoadVibration

WEATHER = {
    "temperature": 45,
    "rain": 100,
    "snow": 10,
    "fog_visibility": 200,
    "sunlight": 1,
    "sun_direction": (1, 0, 0.1),
    "wetness": 1,
    "window_dirt": 0.3,
    "other_lidars": 200,
    "other_radars": 200,
    "lens_drops": 0.2,
    "lens_dirt": 0.2,
    "sky_mask": 0.5,
    "reflections": 5,
    "signal_loss": 7,
    "illuminance": 300,
}


def changed(name, channel=None, error=None, setting=None, value=None):
    """A built-in sensor with one setting written into its file."""
    data = yaml.safe_load(builtin_text(name))
    if channel:
        new = {error: {setting: value}} if error else None
        data.setdefault("vehicles", {})["other"] = {channel: new if error else value}
        return config.parse(yaml.safe_dump(data), vehicle="other")
    return load(name)


def run(sensor, env, seeds=1):
    """All numbers that a sensor gives for a small scene."""
    kind = type(sensor).__name__
    parts = []
    for seed in range(seeds):
        if kind == "GNSS":
            t = np.arange(3000) / 5
            still = np.zeros((len(t), 3))
            result = sensor.apply(t, position=still, velocity=still, env=env, seed=seed)
        elif kind == "LiDAR":
            beams = sensor.beams(0.0)
            ahead = np.flatnonzero(np.abs(beams.directions[:, 1]) < 0.5)[:6000]
            way = beams.directions[ahead]
            ground = way[:, 2] < -0.05
            far = np.where(way[:, 1] * 20 % 1 > 0.5, 15.0, 15.6)
            far = np.where(ground, 1.8 / np.maximum(-way[:, 2], 0.05), far)
            far[::9] = np.nan
            result = sensor.apply(
                beams.t[ahead],
                way * far[:, None],
                directions=way,
                ring=beams.ring[ahead],
                incidence=np.where(ground, 1.3, 0.1),
                reflectivity=np.where(np.arange(len(way)) % 50 == 1, 900.0, 0.4),
                env=env,
                seed=seed,
            )
        elif kind == "Radar":
            echoes = box_echoes([[15, 2, 0], [40, -5, 0]], [4.5, 1.8, 1.5] * np.ones((2, 1)), 0, 20)
            result = sensor.apply(
                0.1,
                echoes.points,
                rcs=echoes.rcs,
                walls=[Wall((0, 6), (99, 6))],
                env=env,
                seed=seed,
            )
        else:
            image = np.full((60, 80, 3), 0.3)
            image[20:40, 20:50] = 0.7
            image[28:32, 60:64] = 20.0
            depth = np.full((60, 80), 40.0)
            if kind == "ThermalCamera":
                result = sensor.apply(
                    1.0, image[..., 0].clip(0, 1) * 30, depth=depth, env=env, seed=1
                )
            elif kind == "EventCamera":
                first = sensor.apply(1.0, image, linear=True, depth=depth, env=env, seed=1)
                result = sensor.apply(
                    1.02, image, linear=True, depth=depth, previous=first, env=env, seed=1
                )
            else:
                result = sensor.apply(1.0, image, linear=True, depth=depth, env=env, seed=1)
        parts += [np.ravel(result[k].values).astype(float) for k in result]
    return np.nan_to_num(np.concatenate(parts), nan=-1e9)


CASES = [
    ("neo_m8n", "position", "Multipath", "sky_growth", [1, 2, 3, 4, 5]),
    ("neo_m8n", "position", "Multipath", "sky_growth_up", [1, 2, 3, 4, 5]),
    ("neo_m8n", "position", "Atmosphere", "sky_angles", ["1 deg", "2 deg", "3 deg", "4 deg", 0.1]),
    ("neo_m8n", "position", "TrackingNoise", "weak_levels", ["1 dB", "2 dB", "3 dB", "4 dB"]),
    ("neo_m8n", "position", "TrackingNoise", "weak_growth", [2, 3, 4, 5]),
    ("neo_m8p", "position", "RtkFloat", "highest_share", "20 %"),
    ("neo_m8p", "position", "FalseFix", "highest_share", "1 %"),
    ("neo_m8p", "position", "FalseFix", "typical", 0.9),
    ("vlp_16", "echo", "WetSurfaces", "puddle_size", ["2 m", "9 m"]),
    ("vlp_16", "echo", "WindowDirt", "patches", 30),
    ("vlp_16", "echo", "Rain", "tail", 0),
    ("vlp_16", "echo", "Snow", "tail", 3),
    ("vlp_16", "echo", "SunGlare", "tail", 0),
    ("vlp_16", "echo", "Interference", "tail", 0),
    ("hfl110", "echo", "Blooming", "above", 1000),
    ("hfl110", "range", "EdgePoints", "least", "90 cm"),
    ("hfl110", "range", "EdgePoints", "neighbors", "0.1 deg"),
    ("ars408", "echo", "RainEcho", "furthest", "10 m"),
    ("ars408", "echo", "SnowEcho", "furthest", "1 m"),
    ("ars408", "echo", "RainEcho", "faintest", 9),
    ("ars408", "echo", "RadarInterference", "faintest", 9),
    ("ars408", "echo", "FalseAlarms", "faintest", 9),
    ("ars408", "echo", "RoadClutter", "rcs_spread", "20 dB"),
    ("ars408", "echo", "RoadClutter", "faintest", 9),
    ("ars408", "echo", "FogLoss", "one_gram", "240 m"),
    ("ars408", "echo", "FogLoss", "water_power", 0.1),
    ("ars408", "angles", "CoverBend", "ripple", ["10 deg", "20 deg"]),
    ("imx477", "light", "RainStreaks", "number", 1000),
    ("imx477", "light", "RainStreaks", "slope", 2),
    ("imx477", "light", "RainStreaks", "slope_power", -0.1),
    ("imx477", "light", "RainStreaks", "smallest", "1 mm"),
    ("imx477", "light", "RainStreaks", "largest", "1 mm"),
    ("imx477", "light", "SnowFlakes", "water", 5),
    ("imx477", "light", "SnowFlakes", "smallest", "6 mm"),
    ("imx477", "light", "SnowFlakes", "largest", "3 mm"),
    ("imx477", "light", "SnowFlakes", "fall_speed", "9 m/s"),
    ("imx477", "light", "LensDrops", "spread", 0.1),
    ("imx477", "light", "LensDrops", "blur", 0.01),
    ("imx477", "light", "LensDrops", "rim", 1),
    ("imx477", "light", "LensDirt", "patchiness", 0),
    ("imx477", "light", "LensGlare", "far_share", 1),
    ("imx477", "light", "LensGlare", "far_size", 1),
    ("imx477", "color", "Denoise", "window", 3),
    ("imx477", "color", "Denoise", "color_window", 25),
    ("ar0231at", "color", "ToneMap", "begin", 100),
    ("ar0231at", "handover", None, None, [0.2, 0.3]),
    ("evk4", "lens_transmission", None, None, "20 %"),
    ("evk4", "light", "FallingDrops", "rain_number", 100),
    ("evk4", "light", "FallingDrops", "rain_slope", 2),
    ("evk4", "light", "FallingDrops", "rain_slope_power", 0.2),
    ("evk4", "light", "FallingDrops", "rain_smallest", "2 mm"),
    ("evk4", "light", "FallingDrops", "rain_largest", "1 mm"),
    ("evk4", "light", "FallingDrops", "snow_water", 50),
    ("evk4", "light", "FallingDrops", "most", 1000),
    ("imx477", "light", "SnowFlakes", "most", 1000),
    ("evk4", "light", "FallingDrops", "snow_fall_speed", "5 m/s"),
    ("evk4", "light", "FallingDrops", "snow_smallest", "7 mm"),
    ("evk4", "light", "FallingDrops", "snow_largest", "3 mm"),
    ("boson_plus_640", "light", "ThermalHaze", "rain", "50 dB/km"),
    ("boson_plus_640", "light", "ThermalRain", "largest", "1 mm"),
    ("boson_plus_640", "light", "ThermalDrops", "spread", 0.1),
    ("boson_plus_640", "light", "ThermalDrops", "core", 0),
    ("boson_plus_640", "light", "ThermalDirt", "patchiness", 0),
    ("boson_plus_640", "pixels", "ShadingDrift", "corners", 0),
    ("boson_plus_640", "pixels", "ShadingDrift", "patches", 0),
]
_usual = {}


@pytest.mark.parametrize("case", CASES, ids=lambda c: "-".join(str(x) for x in c[:4] if x))
def test_a_setting_in_the_file_changes_the_result(case):
    name = case[0]
    seeds = {"ars408": 20, "hfl110": 3, "vlp_16": 3}.get(name, 1)
    env = Environment(**WEATHER)
    if name not in _usual:
        _usual[name] = run(load(name), env, seeds)
    assert not np.array_equal(_usual[name], run(changed(*case), env, seeds))


def test_spread_of_hot_and_busy_pixels_and_where_defects_are_corrected():
    dark = Environment(illuminance=0.01, temperature=60)
    image = np.zeros((300, 400, 3), dtype=np.uint8)
    loud = {}
    for spread in (0.0, 2.0):
        camera = changed("bfs_51s5c", "electrons", "HotPixels", "spread", spread)
        camera = camera.with_pipeline(
            "electrons", camera.pipeline("electrons").without("DefectCorrection")
        )
        loud[spread] = camera.apply(1.0, image, env=dark, seed=2, exposure=0.02, gain=1).raw.values
    assert loud[2.0].max() > loud[0.0].max()

    counts = {}
    for spread in (0.0, 3.0):
        data = yaml.safe_load(builtin_text("evk4"))
        busy = {"BusyPixels": {"share": "1 %", "spread": spread}}
        data["vehicles"] = {"other": {"pixels": busy}}
        camera = config.parse(yaml.safe_dump(data), vehicle="other")
        first = camera.apply(1.0, image[:60, :80] + 90, env=Environment(), seed=1)
        got = camera.apply(1.5, image[:60, :80] + 90, previous=first, env=Environment(), seed=1)
        counts[spread] = got.picture().max()
    assert counts[3.0] > 3 * counts[0.0]


def test_the_ghost_limit_of_an_hdr_camera():
    from noisyboi.sensors.camera import combine

    # The long exposure is full, but the short one has seen something darker.
    taken = [np.full((1, 1, 1), 100.0), np.full((1, 1, 1), 5.0)]
    assert combine(taken, 100, 10, ghost_limit=0.7).item() == pytest.approx(100)
    assert combine(taken, 100, 10, ghost_limit=0.4).item() == pytest.approx(50)
    assert combine(taken, 100, 10, ghost_limit=0).item() == pytest.approx(50)
    assert changed("ar0231at", "ghost_limit", value="40 %").ghost_limit == pytest.approx(0.4)


@pytest.mark.parametrize(
    ("name", "channel", "error", "setting", "value"),
    [
        ("neo_m8n", "position", "Multipath", "sky_growth", [1, 2]),
        ("neo_m8n", "position", "Multipath", "weak_levels", [9, 6, 3, 1]),
        ("neo_m8p", "position", "FalseFix", "typical", 0),
        ("neo_m8p", "position", "RtkFloat", "highest_share", 1),
        ("vlp_16", "echo", "WetSurfaces", "puddle_size", ["3 m", "1 m"]),
        ("vlp_16", "echo", "WindowDirt", "patches", 0),
        ("ars408", "angles", "CoverBend", "ripple", [0, 1]),
        ("imx477", "color", "Denoise", "window", 4),
        ("ar0231at", "color", "ToneMap", "begin", 0.5),
        ("ar0231at", "handover", None, None, [0.9, 0.8]),
        ("evk4", "lens_transmission", None, None, 0),
        ("imx477", "light", "RainStreaks", "largest", "3 m/s"),
    ],
)
def test_settings_that_make_no_sense_are_reported(name, channel, error, setting, value):
    with pytest.raises(config.ConfigError, match=error or channel):
        changed(name, channel, error, setting, value)


def test_flash_of_glass_and_of_objects_for_a_radar():
    assert glass([0.0], flash=0.2).reflectivity == pytest.approx(0.22)
    wide = glass([math.radians(5)], flash_width=math.radians(5)).reflectivity
    assert wide == pytest.approx(0.02 + math.exp(-1))
    point = [[10.0, 0, 0]]
    own = {"mirror": (0.0, 30.0, 2)}
    assert surface_rcs(point, [0.0], 0.01, "mirror", own) == pytest.approx(30, abs=0.1)
    tilt, width = [math.radians(6)], math.radians(6)
    assert surface_rcs(point, tilt, 0.01, "metal", flash_width=width) > 10 + surface_rcs(
        point, tilt, 0.01, "metal"
    )
    car = ([[10, 0, 0]], [[4, 2, 1.5]], 0.0, 20.0)
    flat, bright = (box_echoes(*car, flash=f).rcs for f in (0, 20))
    assert bright.max() == pytest.approx(flat.max() + 10 * math.log10(21), abs=0.1)


def test_own_road_bumps_engine_and_landing():
    t = np.arange(40_000) / 2000

    def rms(speed=15, **settings):
        return np.sqrt(np.mean(sample(RoadVibration(speed, **settings)) ** 2, axis=0))

    def sample(signal):
        return signal.sample(t, np.random.default_rng(1))

    own = [[2, 0, 0], [0, 0, 0.1]]
    smooth = {"road": own, "engine": False, "roughness_change": 0, "bursts": 0}
    assert rms(**smooth) == pytest.approx([2, 0, 0], rel=0.1)
    assert rms(**smooth, angular=True) == pytest.approx([0, 0, 0.1], rel=0.1)
    assert rms(**smooth, full_speed=30) == pytest.approx([1, 0, 0], rel=0.1)
    assert rms(0, engine_strength=3) == pytest.approx(3 * rms(0))
    bumpy = {"bumps": [5], "engine": False}
    plain, one, two = (
        sample(RoadVibration(15, **{**bumpy, "bump_strength": k})) for k in (0, 1, 2)
    )
    assert two - plain == pytest.approx(2 * (one - plain))
    with pytest.raises(ValueError, match="three RMS"):
        RoadVibration(15, road=[1, 2, 3])

    env = vehicles.car(15, bumps=[5], bump_strength=2, temperature=40)
    assert env.vibration.bump_strength == env.angular_vibration.bump_strength == 2
    assert env.temperature == 40

    for settings in ({}, {"frequency": 15, "fade": 0.3}):
        knock = sample(Landing(5, peak=10, sideways=0, **settings))
        assert knock[:, 2].max() == pytest.approx(10, rel=0.02)
        assert not knock[:, :2].any()
    env = vehicles.drone(landing=Landing(5, peak=30))
    assert np.abs(sample(env.vibration)[10_000:10_400]).max() > 25


# Weather


def test_wet_snow_blocks_light_less_and_radar_more():
    dry, wet, half = (Environment(snow=5, snow_wetness=w) for w in (0, 1, 0.5))
    way = np.array([[1.0, 0, 0]])

    def light(env):
        lidar = load("vlp_16").only()
        stages = [s for s in load("vlp_16").pipeline("echo").stages if isinstance(s, Snow)]
        lidar = lidar.with_pipeline("echo", type(lidar.pipeline("echo"))(stages))
        # The strongest return is the wall in nearly every run.
        seen = [lidar.apply(k, way * 20, directions=way, env=env, seed=1) for k in range(5)]
        return np.median([s.signal.values for s in seen]) / seen[0].signal.clean.item()

    def loss(share):
        return -10 * math.log10(share) / (2 * 0.02)  # dB/km each way

    assert loss(light(dry)) == pytest.approx(5.55 * 5**1.38, rel=1e-6)
    assert loss(light(wet)) == pytest.approx(3.88 * 5**0.72, rel=1e-6)
    between = (5.55 * 5**1.38 + 3.88 * 5**0.72) / 2
    assert loss(light(half)) == pytest.approx(between, rel=1e-6)

    image = np.zeros((40, 40, 3))
    image[:10] = 1.0
    depth = np.full((40, 40), 50.0)
    depth[:10] = np.inf
    left = {}
    for name, env in (("dry", dry), ("wet", wet)):
        camera = load("bfs_51s5c").only()
        camera = camera.with_pipeline("light", type(camera.pipeline("light"))([Haze()]))
        frame = camera.apply(1.0, image, linear=True, depth=depth, env=env, seed=1)
        left[name] = frame.image.values[30, 20].mean()
    assert left["dry"] > 1.3 * left["wet"]  # brighter, as more of the white sky covers the black

    radar = load("ars408").only()
    snow = SnowEcho(loss=0.3, loss_power=1, echo=0, echo_power=1, leak=0)
    radar = radar.with_pipeline("echo", type(radar.pipeline("echo"))([snow]))
    level = [
        np.median(
            [
                radar.apply(k, [[100.0, 0, 0]], rcs=[20], env=env, seed=1).signal.values.max()
                for k in range(40)
            ]
        )
        for env in (dry, wet)
    ]
    assert level[0] - level[1] == pytest.approx(0.2 * (2.3 * 5**0.717 - 0.3 * 5), abs=0.3)
    with pytest.raises(ValueError, match="snow_wetness"):
        run(load("vlp_16"), Environment(snow_wetness=2))


def test_wind_sets_the_speed_of_rain_for_a_lidar_and_a_radar():
    way = np.tile([1.0, 0, 0], (4000, 1))
    lidar = load("aeries_i")
    env = Environment(rain=50, wind=(-8, 0, 0))
    scan = lidar.apply(0.0, way * np.nan, directions=way, env=env, seed=1)
    speed = scan.speed.values[np.isfinite(scan.range.values)]
    assert len(speed) and np.median(speed) == pytest.approx(-8, abs=0.1)

    radar = load("ars408")
    result = [
        radar.apply(k, [[50.0, 0, 0]], rcs=[0], env=Environment(rain=80, wind=(12, 0, 0)), seed=k)
        for k in range(60)
    ]
    rain = np.concatenate([r.speed.values[r.cause == "rain", 0] for r in result])
    side = np.concatenate([r.angles.values[r.cause == "rain", 0] for r in result])
    ahead = np.abs(side) < 0.3
    assert ahead.sum() > 3 and np.median(rain[ahead]) == pytest.approx(12, abs=1)


@pytest.mark.parametrize("name", ["imx477", "boson_plus_640"])
def test_wind_slants_rain_in_an_image(name):
    thermal = name == "boson_plus_640"
    shape = (240, 320)
    image = np.full(shape, -30.0) if thermal else np.full((*shape, 3), 0.02)
    if not thermal:
        image[:30] = 1.0

    def slant(wind):
        """How much more alike neighbors along one diagonal are than along the other."""
        camera = load(name).only("environment")
        keep = [
            s for s in camera.pipeline("light").stages if s.name in ("RainStreaks", "ThermalRain")
        ]
        camera = camera.with_pipeline("light", type(camera.pipeline("light"))(keep))
        env = Environment(rain=60, wind=wind, illuminance=1500, air_temperature=20)
        settings = {} if thermal else {"linear": True}
        shot = camera.apply(1.0, image, env=env, seed=1, **settings)
        x = shot[("raw" if thermal else "image")].values.astype(float)
        x = (x if thermal else x.mean(axis=2))[40:]
        x = x - x.mean()
        return np.mean(x[3:, 3:] * x[:-3, :-3]) - np.mean(x[3:, :-3] * x[:-3, 3:])

    # Wind to the left blows drops down and to the left, to the right down and to the right.
    assert slant((0, -8, 0)) > 0 > slant((0, 8, 0))


def test_wind_carries_drops_across_the_view_of_an_event_camera():
    camera = load("evk4").only()
    from noisyboi.errors import FallingDrops

    drops = FallingDrops(brightness=30)
    camera = camera.with_pipeline("light", type(camera.pipeline("light"))([drops]))
    image = np.full((80, 120, 3), 0.2)

    def drift(wind):
        """How far the events move to the right between two moments 4 ms apart, in pixels."""
        env = Environment(snow=1, wind=wind)
        previous = camera.apply(1.0, image, linear=True, env=env, seed=1)
        views = []
        for k in range(1, 9):
            previous = camera.apply(
                1 + 0.004 * k, image, linear=True, previous=previous, env=env, seed=1
            )
            views.append(np.maximum(previous.picture(), 0).astype(float))
        best = np.zeros(41)
        for a, b in zip(views[:-1], views[1:], strict=True):
            for i, step in enumerate(range(-20, 21)):
                best[i] += np.sum(np.roll(a, step, axis=1) * b)
        return np.argmax(best) - 20

    assert drift((0, 10, 0)) == -drift((0, -10, 0)) == -2
    gust = Series([0, 1, 1.02], [[0, 0, 0], [0, 0, 0], [0, -20, 0]])
    assert drift(gust) > 0


@pytest.mark.parametrize("wind", [(0, 10, 0), (-15, 0, 0), (0, 0, 3)])
def test_wind_and_moving_against_still_air_give_the_same_events(wind):
    camera = load("genx320").only("intrinsic", "environment")
    image, depth = np.full((180, 320, 3), 0.04), np.full((180, 320), np.inf)
    image[:20] = 1  # a bright sky, which the flakes take their brightness from

    def film(wind, velocity):
        seen, found = None, []
        for k in range(6):
            env = Environment(snow=5, wind=wind)
            seen = camera.apply(
                0.01 * k,
                image,
                depth=depth,
                linear=True,
                velocity=velocity,
                previous=seen,
                env=env,
                seed=1,
            )
            found.append(np.column_stack([seen["events"].t, seen.x, seen.y, seen.polarity]))
        return np.concatenate(found)

    blown, moving = film(wind, (0, 0, 0)), film((0, 0, 0), -np.array(wind))
    assert len(blown) > 1000
    np.testing.assert_allclose(blown, moving)


def test_fog_over_the_sea_holds_other_water():
    assert FogLoss(1).one_gram == 24
    far = [[200.0, 0, 0]]
    radar = load("ars408").only()
    levels = []
    for fog in (FogLoss(1), FogLoss(1, 54.5, 1.43)):
        only = radar.with_pipeline("echo", type(radar.pipeline("echo"))([fog]))
        env = Environment(fog_visibility=40)
        got = [only.apply(k, far, rcs=[25], env=env, seed=1).signal.values for k in range(30)]
        levels.append(np.median(np.concatenate(got)))
    expected = 0.4 * ((54.5 / 40) ** 1.43 - (24 / 40) ** 1.54)
    assert levels[0] - levels[1] == pytest.approx(expected, abs=0.15)
