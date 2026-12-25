from dataclasses import dataclass, replace

import numpy as np
import pytest

from noisyboi import (
    Camera,
    Channel,
    ConfigError,
    Environment,
    Pipeline,
    RandomVibration,
    Stage,
    builtin_configs,
    builtin_text,
    load,
    parse,
)
from noisyboi.errors import (
    Bias,
    BlackCorrection,
    Compression,
    DarkCurrent,
    DefectCorrection,
    Denoise,
    Digitizer,
    Haze,
    HotPixels,
    LampFlicker,
    LedFlicker,
    LensDistortion,
    LensGlare,
    MotionBlur,
    PixelGain,
    ReadNoise,
    RollingShutter,
    RowNoise,
    Sharpen,
    ShotNoise,
    SunVeil,
    ToneMap,
    Vignetting,
)
from noisyboi.errors.camera import _blur
from noisyboi.sensors.develop import BAYER, demosaic, mosaic, to_linear, to_srgb

CAMERAS = ["ar0231at", "bfs_51s5c", "imx219", "imx477"]


def camera(light=(), electrons=(), color=(), image=(), **settings):
    """A camera with only these errors, and a sensor of the size of the test images."""
    stages = {"light": light, "electrons": electrons, "color": color, "image": image}
    channels = {name: Channel(Pipeline(s)) for name, s in stages.items()}
    settings = {"resolution": (160, 120), "focal_length": 100.0, **settings}
    return Camera(channels=channels, **settings)


def gray(level=0.5, shape=(120, 160)):
    return np.full((*shape, 3), level, dtype=np.float32)


def stripes(shape=(120, 160)):
    """Upright stripes with soft edges, as linear light."""
    wave = 0.4 + 0.3 * np.sin(np.arange(shape[1]) / 5)
    return np.broadcast_to(wave[None, :, None], (*shape, 3)).astype(np.float32)


def electrons_of(cam, frame):
    """What the raw values say the sensor counted."""
    raw = frame.raw.values.astype(float)
    digitizer = next(s for s in cam.pipeline("electrons").stages if isinstance(s, Digitizer))
    black = round(digitizer.black * 2**digitizer.bits)
    return (raw - black) * digitizer.step(cam.full_well / frame.gain)


def moved(before, after):
    """How far each row has moved to the right, in pixels, from the phase of the stripes."""
    turn = np.exp(-1j * np.arange(before.shape[1]) / 5)
    a, b = ((x[:, :, 1] - x[:, :, 1].mean()) @ turn for x in (before, after))
    return -np.angle(b / a) * 5


def test_builtin_cameras_run_and_stay_close_to_the_clean_image():
    clean = (to_srgb(stripes()) * 255).astype(np.uint8)
    assert set(CAMERAS) <= set(builtin_configs())
    for name in CAMERAS:
        cam = load(name)
        frame = cam.apply(1.0, clean, seed=1)
        assert frame.image.values.dtype == np.uint8 and frame.image.values.shape == clean.shape
        assert frame.raw.values.dtype == (np.uint16 if cam.exposures == 1 else np.uint32)
        difference = frame.image.values.astype(float) - clean
        assert np.abs(difference.mean()) < 12
        assert 0.5 < difference.std() < 25


def test_a_camera_without_errors_returns_the_image():
    clean = (to_srgb(stripes()) * 255).round().astype(np.uint8)
    for bayer in BAYER:
        values = camera(bayer=bayer).apply(0.0, clean).image.values.astype(int)
        assert np.abs(values - clean)[3:-3, 3:-3].max() <= 2


def test_white_balance_and_color_matrix_cancel_out_without_noise():
    settings = {"white_balance": (2.0, 1.5)}
    settings["color_matrix"] = ((1.7, -0.6, -0.1), (-0.3, 1.7, -0.4), (0.0, -0.6, 1.6))
    clean = gray() * np.array([0.8, 1.0, 0.6], dtype=np.float32)
    values = camera(**settings).apply(0.0, clean).image.values
    np.testing.assert_allclose(values[60, 80], clean[0, 0] * 255, atol=1)


def test_fixed_defects_stay_and_noise_changes():
    cam = replace(load("bfs_51s5c"), smaller_images="cropped")
    dark = gray(0.0)
    frames = [cam.apply(t, dark, exposure=0.01, seed=1).raw.values for t in (0.0, 0.1)]
    again = cam.apply(0.1, dark, exposure=0.01, seed=1).raw.values
    np.testing.assert_array_equal(frames[1], again)
    assert (frames[0] != frames[1]).any()
    cam = camera(electrons=[PixelGain(0.05), Digitizer(12)])
    first, second = (cam.apply(t, gray(), seed=1).raw.values for t in (0.0, 0.1))
    np.testing.assert_array_equal(first, second)


def test_two_cameras_on_one_robot_do_not_share_noise():
    cam = camera(electrons=[PixelGain(0.05), ShotNoise(), Digitizer(12)])
    left, right = (
        cam.apply(0.0, gray(), seed=1, unit=u).raw.values.astype(float) for u in ("left", "right")
    )
    assert abs(np.corrcoef(left.ravel(), right.ravel())[0, 1]) < 0.05
    other = replace(cam, name="another model").apply(0.0, gray(), seed=1, unit="left")
    assert abs(np.corrcoef(left.ravel(), other.raw.values.ravel())[0, 1]) < 0.05


@pytest.mark.parametrize("mean", [5, 100, 4000])
def test_shot_noise_is_the_square_root_of_the_count(mean):
    cam = camera(electrons=[ShotNoise(), Digitizer(16)], sensitivity=1.0, full_well=10_000)
    frame = cam.apply(
        0.0, gray(1.0), linear=True, exposure=mean / 10_000, seed=2, env=Environment()
    )
    counted = electrons_of(cam, frame)
    assert counted.mean() == pytest.approx(mean, rel=0.02)
    assert counted.std() == pytest.approx(np.sqrt(mean), rel=0.03)


def test_read_noise_falls_with_gain_and_has_long_tails():
    cam = camera(electrons=[ReadNoise(1.5, 3.0, spread=0.5), Digitizer(14)])
    for gain in (1, 16):
        frame = cam.apply(0.0, gray(0.0, (400, 600)), gain=gain, seed=1)
        noise = electrons_of(cam, frame)
        assert noise.std() == pytest.approx(np.hypot(1.5, 3 / gain), rel=0.05)
        assert ((noise - noise.mean()) ** 4).mean() / noise.var() ** 2 > 4  # 3 for a bell curve


def test_row_noise_is_shared_by_a_row():
    cam = camera(electrons=[RowNoise(5.0), Digitizer(14)])
    raw = electrons_of(cam, cam.apply(0.0, gray(0.0), seed=1))
    assert raw.std(axis=1).max() < 0.5
    assert raw.mean(axis=1).std() == pytest.approx(5, rel=0.25)


def test_heat_brings_dark_current_and_hot_pixels():
    cam = camera(electrons=[DarkCurrent(100.0), HotPixels(0.002, 1e4), Digitizer(14)])
    counts = [
        electrons_of(cam, cam.apply(0.0, gray(0.0), exposure=0.01, seed=1, env=env))
        for env in (Environment(temperature=25), Environment(temperature=60))
    ]
    assert np.median(counts[1]) / np.median(counts[0]) == pytest.approx(2**5, rel=0.4)
    hot = [set(np.flatnonzero(c > np.median(c) + 20 * 2 ** (5 * i))) for i, c in enumerate(counts)]
    assert 10 < len(hot[0]) < 80
    assert len(hot[0] & hot[1]) > 0.7 * len(hot[0])


def test_defect_correction_removes_hot_pixels_but_not_edges():
    hot = [HotPixels(0.001, 1e6)]
    before = camera(electrons=[*hot, Digitizer(12)])
    after = camera(electrons=[*hot, Digitizer(12), DefectCorrection(30.0)])
    dark = [c.apply(0.0, gray(0.1), seed=1).image.values.max() for c in (before, after)]
    assert dark[0] > 100 and dark[1] < 60
    edge = gray(0.2)
    edge[:, 80:] = 0.9
    fixed = camera(electrons=[DefectCorrection(30.0)]).apply(0.0, edge).image.values
    np.testing.assert_array_equal(fixed, camera().apply(0.0, edge).image.values)


def test_small_images_average_the_noise_of_the_sensor():
    stages = [ShotNoise(), Digitizer(16)]
    full = camera(electrons=stages, resolution=(1600, 1200))
    small = electrons_of(full, full.apply(0.0, gray(), seed=1))
    assert small.shape == (120, 160, 3)  # every pixel has seen all colors
    cropped = replace(full, smaller_images="cropped")
    large = electrons_of(cropped, cropped.apply(0.0, gray(), seed=1))
    assert large.std() / small[..., 1].std() == pytest.approx(np.sqrt(50), rel=0.05)


def test_auto_exposure_takes_time_first_and_then_gain():
    cam = camera(sensitivity=100, full_well=10_000, longest_exposure=0.02, highest_gain=10)
    lux = {10_000: (0.01, 1), 1000: (0.02, 5), 10: (0.02, 10)}
    for light, (exposure, gain) in lux.items():
        frame = cam.apply(0.0, gray(), env=Environment(illuminance=light))
        assert (frame.exposure, frame.gain) == pytest.approx((exposure, gain))
    assert frame.brightness == pytest.approx(0.02)  # too dark for it
    assert frame.image.values.mean() < 25


def test_auto_exposure_lags_behind_the_light():
    cam = camera(settling=0.2)
    frame = cam.apply(0.0, gray(), env=Environment(illuminance=1000))
    outside = Environment(illuminance=10_000)  # as when leaving a tunnel
    means = []
    for t in np.arange(1, 21) / 20:
        frame = cam.apply(t, gray(), env=outside, previous=frame)
        means.append(frame.image.values.mean())
    assert means[0] > 240
    assert means[-1] == pytest.approx(127.5, abs=3)
    assert np.all(np.diff(means) <= 0)
    with pytest.raises(ValueError, match="earlier"):
        cam.apply(0.5, gray(), previous=frame)


def test_target_sets_the_brightness():
    cam = camera(target=0.18)
    for level in (0.05, 0.6):
        values = cam.apply(0.0, gray(level), linear=True).image.values
        assert to_linear(values / 255).mean() == pytest.approx(0.18, rel=0.03)


def test_rolling_shutter_skews_when_turning():
    cam = camera(light=[RollingShutter()], readout_time=0.05, focal_length=100.0)
    clean = cam.apply(0.0, stripes(), linear=True).image.values.astype(float)
    turned = cam.apply(0.0, stripes(), linear=True, turn_rate=[0, 0, 0.5])
    shift = moved(clean[:, 40:120], turned.image.values[:, 40:120].astype(float))
    # Turning left moves the scene to the right, by 0.5 rad/s x 100 px x 50 ms from top to bottom.
    assert shift[-4] - shift[3] == pytest.approx(2.5, abs=0.4)
    whole = replace(cam, readout_time=0.0)
    still = whole.apply(0.0, stripes(), linear=True, turn_rate=[0, 0, 0.5]).image.values
    np.testing.assert_array_equal(still, clean)


def test_things_that_come_closer_move_outwards():
    cam = camera(light=[RollingShutter()], readout_time=0.1)
    ctx = {}

    class Spy(Stage):
        group = "system"

        def apply(self, x, c):
            ctx["shift"] = c.shift(np.full(c.shape[0], 0.1))
            return x

    cam = cam.with_pipeline("light", Pipeline([Spy()]))
    depth = np.full((120, 160), 10.0)
    cam.apply(0.0, gray(), velocity=[10, 0, 0], depth=depth)
    right, down = ctx["shift"][100, 150]
    assert right == pytest.approx((150 - 79.5) * 0.1, rel=0.01)  # 10 % closer after 0.1 s
    assert down == pytest.approx((100 - 59.5) * 0.1, rel=0.01)
    cam.apply(0.0, gray(), velocity=[0, 10, 0], depth=depth)  # to the left
    assert ctx["shift"][60, 80, 0] == pytest.approx(10, rel=0.01)
    cam.apply(0.0, gray(), flow=np.full((120, 160, 2), 30.0))
    np.testing.assert_allclose(ctx["shift"], 3, rtol=1e-5)


@pytest.mark.parametrize("sigma", [0.2, 0.3, 0.4, 0.6, 0.69, 0.71, 1.0, 1.5])
def test_blur_is_as_wide_as_asked_for(sigma):
    dot = np.zeros((21, 21, 1), np.float32)
    dot[10, 10] = 1
    out = _blur(dot, sigma)[..., 0]
    away = np.arange(21) - 10
    assert out.sum() == pytest.approx(1, abs=1e-5)
    assert np.sqrt(out.sum(axis=0) @ away**2) == pytest.approx(sigma, rel=0.03)
    assert np.sqrt(out.sum(axis=1) @ away**2) == pytest.approx(sigma, rel=0.03)


def test_motion_blur_grows_with_the_exposure():
    dim = Environment(illuminance=50)
    cam = camera(light=[MotionBlur()], longest_exposure=1.0)
    contrast = [
        np.ptp(
            cam.apply(
                0.0, stripes(), linear=True, turn_rate=[0, 0, 1.0], exposure=e, gain=1, env=dim
            ).raw.values[60, 40:120]
            / e
        )
        for e in (0.01, 0.2)
    ]
    # 20 px of movement through stripes of 31 px
    assert contrast[1] / contrast[0] == pytest.approx(np.sinc(20 / (10 * np.pi)), abs=0.06)


def test_vibration_wobbles_a_rolling_shutter():
    cam = camera(light=[RollingShutter()], readout_time=0.05)
    env = Environment(angular_vibration=RandomVibration(20, 200, 2.0))
    clean = cam.apply(0.0, stripes(), linear=True).image.values.astype(float)
    shift = moved(clean, cam.apply(0.0, stripes(), linear=True, env=env, seed=1).image.values)
    assert shift.std() > 0.2


def test_lamps_flicker_in_bands_unless_the_exposure_fits():
    cam = camera(light=[LampFlicker()], readout_time=0.05, longest_exposure=0.1)
    env = Environment(flicker=0.5, flicker_frequency=100)
    short, whole = (
        cam.apply(0.0, gray(), env=env, exposure=e, seed=1).raw.values.mean(axis=1) / e
        for e in (0.001, 0.01)
    )
    assert np.ptp(short) / short.mean() > 0.5
    assert np.ptp(whole) / whole.mean() < 0.2


def test_fog_fades_with_distance_and_needs_depth():
    cam = camera(light=[Haze()])
    clean, depth = gray(0.8), np.full((120, 160), np.inf)
    clean[60:], depth[60:] = 0.0, 30.0
    env = Environment(fog_visibility=90)
    seen = cam.apply(0.0, clean, linear=True, depth=depth, env=env).image.values
    assert to_linear(seen[90] / 255).mean() == pytest.approx(0.8 * (1 - np.exp(-1)), rel=0.02)
    with pytest.warns(UserWarning, match="depth"):
        cam.apply(0.0, clean, env=env)


@pytest.mark.parametrize(
    "condition",
    [{"rain": 50}, {"snow": 5}, {"lens_drops": 0.2}, {"lens_dirt": 0.3}],
)
def test_weather_and_dirt_change_the_image(condition):
    cam = load("imx477")
    depth = np.full((120, 160), 50.0)
    settings = {"depth": depth, "seed": 1, "exposure": 0.002}
    clear = cam.apply(0.0, stripes(), linear=True, **settings).image.values.astype(float)
    env = Environment(**condition)
    worse = cam.apply(0.0, stripes(), linear=True, env=env, **settings).image.values
    assert np.abs(worse - clear).mean() > 0.5


def test_sun_only_veils_when_it_is_ahead():
    cam = camera(light=[SunVeil(0.2, 0.3)])
    means = [
        cam.apply(
            0.0, gray(), env=Environment(sunlight=1, sun_direction=[x, 0, 0.1])
        ).image.values.mean()
        for x in (1, -1)
    ]
    assert means[0] > means[1] + 10
    assert means[1] == pytest.approx(127.5, abs=1)


def test_lamps_get_a_halo():
    lamp = gray(0.01)
    lamp[58:62, 78:82] = 100.0
    frame = camera(light=[LensGlare(0.02, 0.0)]).apply(0.0, lamp, linear=True)
    row = frame.image.values[60, :, 1].astype(int)
    assert row[86] > row[100] > row[158]


def test_corners_are_darker():
    values = camera(light=[Vignetting(0.5)]).apply(0.0, gray(), linear=True).image.values / 255
    assert to_linear(values[0, 0]).mean() == pytest.approx(0.25, rel=0.03)
    assert to_linear(values[60, 80]).mean() == pytest.approx(0.5, rel=0.03)


def test_labels_follow_the_distortion():
    cam = camera(light=[LensDistortion(k1=-0.15, k2=0.02)])
    clean = gray(0.0)
    clean[18:23, 28:33] = 1.0
    frame = cam.apply(0.0, clean, linear=True).image.values[..., 1].astype(float)
    rows, columns = np.mgrid[:120, :160]
    seen = np.array([(columns * frame).sum(), (rows * frame).sum()]) / frame.sum()
    np.testing.assert_allclose(cam.distort([[30, 20]], (120, 160))[0], seen, atol=0.3)
    assert np.linalg.norm(seen - [30, 20]) > 2
    with pytest.raises(ValueError, match="folds"):
        camera(light=[LensDistortion(k1=-1.0)]).apply(0.0, clean)


def test_processing_smooths_noise_and_sharpens_edges():
    noise = [ShotNoise(), Digitizer(12)]
    plain, smooth, sharp, small = (
        camera(electrons=noise, full_well=1000, **more).apply(0.0, stripes(), linear=True, seed=1)
        for more in (
            {},
            {"color": [Denoise(0.8, 0.8)]},
            {"image": [Sharpen(1.0)]},
            {"image": [Compression(20)]},
        )
    )
    clean = camera().apply(0.0, stripes(), linear=True).image.values.astype(float)
    spread = [np.std(f.image.values - clean) for f in (plain, smooth, sharp)]
    assert spread[1] < 0.85 * spread[0] < spread[0] < spread[2]
    jumps = np.abs(np.diff(small.image.values[..., 1].astype(float), axis=0)).mean(axis=1)
    assert jumps[7::8].mean() > 1.3 * np.delete(jumps, np.s_[7::8]).mean()


def test_compression_keeps_a_flat_image():
    values = camera(image=[Compression(90)]).apply(0.0, gray(0.4, (57, 83))).image.values
    assert values.shape == (57, 83, 3)
    assert np.abs(values - 102.0).max() <= 2


def test_demosaic_restores_smooth_colors():
    ramp = np.linspace(0.2, 0.8, 40, dtype=np.float32)
    image = np.stack([ramp[:, None] * ramp, ramp[:, None] + 0 * ramp, 1 - ramp[:, None] * ramp], -1)
    for bayer in BAYER:
        out = demosaic(mosaic(image, bayer), bayer)
        np.testing.assert_allclose(out[4:-4, 4:-4], image[4:-4, 4:-4], atol=0.01)


def test_lost_frames_are_marked():
    cam = replace(load("imx219"), transport=replace(load("imx219").transport, dropout=0.5))
    frames = [cam.apply(t, gray(0.5, (32, 32)), seed=1) for t in range(40)]
    lost = [f for f in frames if not f.delivered]
    assert 8 < len(lost) < 32
    assert all((f.image.values == 0).all() for f in lost)
    assert lost[0].image.received()["values"].shape == (0, 32, 32, 3)
    kept = next(f for f in frames if f.delivered)
    assert kept.image.received()["values"].shape == (1, 32, 32, 3)
    assert kept.image.t_arrival > kept.t


@pytest.mark.parametrize("burst", [1, 5])
def test_burst_loses_frames_in_a_row(burst):
    cam = load("imx219")
    cam = replace(cam, transport=replace(cam.transport, dropout=0.2, burst=burst))
    image, frame, lost = gray(0.5, (8, 8)), None, []
    for i in range(2000):
        frame = cam.apply(i / 30, image, seed=1, previous=frame)
        lost.append(not frame.delivered)
    gaps = np.count_nonzero(np.diff([False, *lost]) & lost)
    assert np.mean(lost) == pytest.approx(0.2, abs=0.05)
    assert np.sum(lost) / gaps == pytest.approx(burst, rel=0.25)


def test_groups_and_custom_errors():
    @dataclass(frozen=True)
    class Invert(Stage):
        group = "system"

        def apply(self, x, ctx):
            return 1 - x

    text = "sensor: Camera\nimage:\n  errors: [Invert]\n"
    values = parse(text, custom=[Invert]).apply(0.0, gray(0.8)).image.values
    assert values[60, 80, 0] == pytest.approx(51, abs=1)
    kept = load("imx477").only("intrinsic")
    assert not any(isinstance(s, MotionBlur) for s in kept.pipeline("light").stages)
    kept.apply(0.0, gray(), seed=1)


@pytest.mark.parametrize(
    ("image", "message"),
    [
        (np.zeros((20, 20)), "shape"),
        (np.zeros((20, 20, 4)), "fourth channel"),
        (np.full((20, 20, 3), 200.0), "divide by 255"),
        (np.full((20, 20, 3), np.nan), "NaN"),
        (np.zeros((20, 20, 3), dtype=int), "uint8"),
    ],
)
def test_wrong_images_are_explained(image, message):
    with pytest.raises(ValueError, match=message):
        load("imx219").apply(0.0, image)


def test_wrong_settings_are_explained():
    text = builtin_text("imx477")
    for old, new, message in (
        ("bayer: RGGB", "bayer: RGB", "bayer"),
        ("curve: srgb", "curve: log", "curve"),
        ("full_well: 8180 e", "full_well: 8180 m", "wrong kind of unit"),
        ("[3.2, 1.5]", "[3.2]", "white_balance"),
        ("[1.987,", "[3.987,", "color_matrix"),
        ("- ShotNoise", "- Bias: {offset: 1}", "images"),
    ):
        assert old in text
        with pytest.raises(ConfigError, match=message):
            parse(text.replace(old, new))
    with pytest.raises(ValueError, match="images"):
        camera(electrons=[Bias(1.0)])
    for setting in ({"exposures": 5}, {"exposures": 1.5}, {"exposure_ratio": 1}):
        with pytest.raises(ValueError, match=next(iter(setting))):
            camera(**setting)
    with pytest.raises(ValueError, match="leds"):
        camera().apply(0.0, gray(), leds=np.full((120, 160), 0.5))
    for wrong in ({"depth": np.ones((3, 3))}, {"flow": np.ones((3, 3, 2))}, {"velocity": [1]}):
        with pytest.raises(ValueError, match=next(iter(wrong))):
            camera().apply(0.0, gray(), **wrong)


def hdr(light=(), electrons=(), color=(), **settings):
    settings = {"exposures": 3, "longest_exposure": 0.016, "sensitivity": 1000.0, **settings}
    return camera(light, electrons, color, full_well=16_000.0, curve="linear", **settings)


def ramp(top, shape=(120, 160)):
    """Light that grows from left to right, evenly for the eye."""
    level = np.geomspace(0.01, top, shape[1], dtype=np.float32)
    return np.broadcast_to(level[None, :, None], (*shape, 3))


def test_hdr_reads_light_far_above_white():
    light = ramp(200)
    cam = hdr(electrons=[Digitizer(12)])
    frame = cam.apply(0.0, light, linear=True, seed=1)
    assert frame.raw.values.dtype == np.uint32
    assert frame.raw.values.max() < 2**20
    np.testing.assert_allclose(
        electrons_of(cam, frame) / 16_000, light[..., 0], rtol=0.05, atol=1e-3
    )
    single = replace(cam, exposures=1).apply(0.0, light, linear=True, seed=1)
    assert single.raw.values.max() == 4095


def test_hdr_changes_nothing_in_an_ordinary_image():
    cam = hdr([], [ShotNoise(), ReadNoise(3.0), Digitizer(12)], [ToneMap()])
    single = replace(cam, exposures=1)
    a, b = (c.apply(0.0, gray(0.5), linear=True, seed=1) for c in (cam, single))
    np.testing.assert_array_equal(a.image.values, b.image.values)


def test_hdr_noise_jumps_where_a_shorter_exposure_takes_over():
    cam = hdr(electrons=[ShotNoise(), Digitizer(12)])

    def ratio(level):
        x = electrons_of(cam, cam.apply(0.0, gray(level), linear=True, exposure=0.0016, seed=1))
        return x.mean() / x.std()

    # White just fills the first exposure at 10,000 lux.
    assert ratio(0.75) / ratio(1.0) == pytest.approx(4 * np.sqrt(0.75), rel=0.05)


def test_exposures_share_defects_but_not_noise():
    light = gray(3.0)  # needs two exposures
    cam = hdr(electrons=[PixelGain(0.05), ShotNoise(), Digitizer(12)], exposure_ratio=4.0)
    a, b = (electrons_of(cam, cam.apply(t, light, linear=True, seed=1)) for t in (0.0, 1.0))
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.5
    taken = {}

    @dataclass(frozen=True)
    class Spy(Stage):
        def apply(self, x, ctx):
            taken[ctx.exposure] = x / x.mean() - 1
            return x

    cam = hdr(electrons=[ShotNoise(), Spy()], exposure_ratio=4.0)
    cam.apply(0.0, light, linear=True, seed=1)
    first, second = taken.values()
    assert abs(np.corrcoef(first.ravel(), second.ravel())[0, 1]) < 0.03


@pytest.mark.parametrize("corrected", [True, False])
def test_a_moving_lamp_leaves_a_ghost(corrected):
    light = np.full((120, 160, 3), 0.02, dtype=np.float32)
    light[40:80, 60:80] = 8
    flow = np.zeros((120, 160, 2), dtype=np.float32)
    flow[..., 0] = 2000  # pixels/s
    cam = hdr([RollingShutter(), MotionBlur()], ghost_correction=corrected, sensitivity=200.0)
    still, moving = (
        cam.apply(0.0, light, linear=True, exposure=0.008, seed=1, flow=f).raw.values[60] / 3840
        for f in (None, flow)
    )
    # The second exposure sees it about 9 pixels further on, and the first one a wide smear.
    assert still[62] > 2 and still[82] < 0.1
    in_both = moving[70:78]
    assert in_both.min() > 2
    left_by_then = moving[62:66]  # too bright in the first, and gone in the second
    assert np.all(left_by_then > 0.9) if corrected else np.all(left_by_then < 0.3)


def test_sunlight_makes_room_for_a_long_first_exposure():
    cam = hdr(electrons=[Digitizer(12)], shortest_exposure=0.005, longest_exposure=0.016)
    sun = Environment(illuminance=50_000)
    frame = cam.apply(0.0, gray(0.5), linear=True, env=sun, seed=1)
    assert frame.exposure == 0.005
    assert frame.digital_gain < 0.1
    assert frame.brightness == pytest.approx(1)
    assert frame.image.values.mean() == pytest.approx(127.5, abs=2)
    # It still follows changes with a delay.
    later = cam.apply(
        0.1, gray(0.5), linear=True, env=Environment(illuminance=5000), previous=frame, seed=1
    )
    assert later.image.values.mean() < 40


def test_white_paper_stays_white_on_an_hdr_camera():
    cam = load("ar0231at")
    single = replace(cam, exposures=1)
    white = np.full((120, 160, 3), 250, dtype=np.uint8)
    a, b = (c.apply(0.0, white, exposure=0.001, gain=1, seed=1).image.values for c in (cam, single))
    assert a.mean() == pytest.approx(b.mean(), abs=2)
    assert a.mean() > 235


def test_tone_map_keeps_order_and_dark_areas():
    cam = hdr(color=[ToneMap(knee=0.6)])
    row = cam.apply(0.0, ramp(100), linear=True, seed=1).image.values[60, :, 1].astype(int)
    light = ramp(100)[60, :, 1]
    dark = light < 0.55
    np.testing.assert_allclose(row[dark], light[dark] * 255, atol=2)
    assert np.all(np.diff(row) >= 0)
    assert row[light > 5].min() < 250 <= row.max()


def test_local_tone_map_leaves_halos():
    light = np.full((120, 160, 3), 0.8, dtype=np.float32)
    light[50:70, 70:90] = 100
    out = hdr(color=[ToneMap(local=0.8, radius=0.04)]).apply(0.0, light, linear=True, seed=1)
    row = out.image.values[60, :, 1].astype(int)
    assert row[66] < row[5] - 20


def test_leds_flicker_and_long_exposures_hide_it():
    lamp = np.zeros((120, 160), dtype=int)
    lamp[40:80, 40:60], lamp[40:80, 100:120] = 1, 2
    cam = camera([LedFlicker(frequency=100.0, spread=0.0, share=0.3)], curve="linear")

    def lamps(exposure):
        frames = [
            cam.apply(t, gray(0.2), linear=True, leds=lamp, exposure=exposure, seed=1).raw.values
            for t in np.arange(30) * 0.0337
        ]
        level = np.array([[f[45:75, 45:55].mean(), f[45:75, 105:115].mean()] for f in frames])
        return level / np.array([f[:30].mean() for f in frames])[:, None]

    short, long = lamps(0.0002), lamps(0.01)
    assert short.min() < 1 / 3 and short.max() > 1.5
    assert np.abs(short[:, 0] - short[:, 1]).max() > 0.5  # each has its own rhythm
    assert np.ptp(long) < 0.02


def test_hdr_camera_reaches_the_range_of_its_datasheet():
    cam = load("ar0231at")
    noise = next(s for s in cam.pipeline("electrons").stages if isinstance(s, ReadNoise))
    decibels = 20 * np.log10(cam.full_well * cam.span / noise.total(1.0))
    assert 120 < decibels < 125
    assert 20 * np.log10(np.sqrt(cam.full_well)) == pytest.approx(42.8, abs=0.1)


def test_a_hot_camera_keeps_its_colors():
    env, clean = Environment(temperature=70, illuminance=10), gray(0.1)
    stages = [DarkCurrent(1.0), Digitizer(12)]
    settings = {"white_balance": (3.2, 1.5), "resolution": (4056, 3040), "longest_exposure": 0.033}
    tinted, right, none = (
        camera(electrons=e, **settings).apply(0.0, clean, env=env, seed=1).image.values.mean((0, 1))
        for e in (stages, [stages[0], BlackCorrection(), stages[1]], stages[1:])
    )
    assert tinted[0] - none[0] > 5
    np.testing.assert_allclose(right, none, atol=0.5)


def test_black_correction_keeps_the_noise_of_the_dark_current():
    env = Environment(temperature=60)
    stages = [DarkCurrent(100.0, spread=0), ShotNoise(), BlackCorrection(), Digitizer(14)]
    cam = camera(electrons=stages)
    count = electrons_of(cam, cam.apply(0.0, gray(0.0), exposure=0.01, seed=1, env=env))
    assert count.mean() == pytest.approx(0, abs=0.5)
    assert count.std() == pytest.approx(np.sqrt(100 * 0.01 * 2**5), rel=0.1)


def test_defects_are_corrected_before_the_image_is_scaled_down():
    stages = [HotPixels(0.0001, 1e6), Digitizer(12)]
    settings = {"resolution": (1600, 1200)}
    before = camera(electrons=stages, **settings)
    after = camera(electrons=[*stages, DefectCorrection(30.0)], **settings)
    dark = [c.apply(0.0, gray(0.1), seed=1).raw.values.astype(float) for c in (before, after)]
    bad = [(np.abs(x - np.median(x, axis=(0, 1))) > 20).sum() for x in dark]
    assert bad[0] > 30 and bad[1] < 0.1 * bad[0]
    # Weak ones that no camera would find stay.
    weak = [HotPixels(0.001, 1e6), Digitizer(12), DefectCorrection(1e9)]
    raw = camera(electrons=weak, **settings).apply(0.0, gray(0.0), seed=1).raw.values
    assert raw.std() > 0


def test_a_margin_shows_what_is_beyond_the_edge():
    rng = np.random.default_rng(0)
    big = np.repeat(np.repeat(rng.random((35, 45, 3)), 8, 0), 8, 1).astype(np.float32)
    settings = {"focal": 100.0, "turn_rate": [0, 0, 1.0], "linear": True, "seed": 1}
    stages = [RollingShutter(), LensDistortion(-0.05), Vignetting(0.5)]
    cam = camera(light=stages, readout_time=0.05)
    wide = cam.apply(0.0, big, margin=60, **settings)
    some = cam.apply(0.0, big[20:-20, 20:-20], margin=40, **settings)
    none = cam.apply(0.0, big[60:-60, 60:-60], **settings)
    assert wide.image.values.shape == wide.image.clean.shape == (160, 240, 3)
    np.testing.assert_allclose(wide.image.values.astype(int), some.image.values, atol=1)
    middle = np.s_[50:-50, 50:-50]
    np.testing.assert_allclose(
        wide.image.values[middle].astype(int), none.image.values[middle], atol=1
    )
    assert np.abs(wide.image.values.astype(int) - none.image.values)[:, :5].mean() > 5
    with pytest.raises(ValueError, match="margin"):
        cam.apply(0.0, big, margin=200, **settings)


def test_a_margin_works_with_every_builtin_camera():
    clean = (to_srgb(stripes()) * 255).astype(np.uint8)
    given = {"depth": np.full((120, 160), 30.0), "leds": np.ones((120, 160), int)}
    env = Environment(rain=20, lens_drops=0.1, lens_dirt=0.1, flicker=0.3)
    for name in CAMERAS:
        cam = load(name)
        frame = cam.apply(1.0, clean, margin=10, velocity=[9, 0, 0], env=env, seed=1, **given)
        assert frame.image.values.shape == (100, 140, 3)
