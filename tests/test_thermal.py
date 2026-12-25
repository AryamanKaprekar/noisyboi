from dataclasses import replace

import numpy as np
import pytest

from noisyboi import (
    Channel,
    ConfigError,
    Environment,
    Pipeline,
    ThermalCamera,
    builtin_configs,
    builtin_text,
    load,
    parse,
)
from noisyboi.core.heat import Band
from noisyboi.errors import (
    Bias,
    ColumnDrift,
    Compression,
    DeadPixels,
    LensDistortion,
    PixelDrift,
    RollingShutter,
    RowDrift,
    ShadingDrift,
    ShotNoise,
    ThermalAccuracy,
    ThermalDirt,
    ThermalDrops,
    ThermalGain,
    ThermalHalo,
    ThermalHaze,
    ThermalLag,
    ThermalLines,
    ThermalNoise,
    ThermalRain,
    ThermalSnow,
)

CAMERAS = ["boson_plus_640", "lepton_3_5"]
SHAPE = (120, 160)


def camera(light=(), pixels=(), image=(), **settings):
    """A camera with only these errors, and a sensor of the size of the test images."""
    stages = {"light": light, "pixels": pixels, "image": image}
    channels = {name: Channel(Pipeline(s)) for name, s in stages.items()}
    settings = {"resolution": (160, 120), "focal_length": 100.0, "bits": 16, **settings}
    return ThermalCamera(channels=channels, **settings)


def wall(celsius=25.0, shape=SHAPE):
    return np.full(shape, celsius, dtype=np.float32)


def person(shape=SHAPE):
    """Someone at 32 degrees in front of a wall at 18."""
    image = wall(18, shape)
    image[shape[0] // 4 :, shape[1] // 2 - 8 : shape[1] // 2 + 8] = 32
    return image


def read(cam, *args, **kwargs):
    kwargs.setdefault("seed", 1)
    return cam.apply(*args, **kwargs).temperature.values.astype(float)


def test_builtin_cameras_run_and_stay_close_to_the_clean_image():
    assert set(CAMERAS) <= set(builtin_configs())
    for name in CAMERAS:
        frame = load(name).apply(1.0, person(), seed=1)
        assert frame.image.values.dtype == np.uint8 and frame.image.values.shape == SHAPE
        assert frame.raw.values.dtype == np.uint16
        assert np.abs(np.median(frame.temperature.values - person())) < 6
        gray = frame.image.values.astype(int)
        assert gray[80, 80] > gray[80, 20] + 50  # warm is bright


def test_a_camera_without_errors_reads_the_temperature():
    clean = np.linspace(-30, 130, SHAPE[0] * SHAPE[1]).reshape(SHAPE)
    np.testing.assert_allclose(read(camera(), 0.0, clean), clean, atol=0.03)


def test_hot_things_radiate_more_for_each_degree():
    band = Band(8e-6, 14e-6)
    step = [np.diff(band.radiation(np.array([t - 0.5, t + 0.5]))).item() for t in (-40, 25, 140)]
    assert step[1] == pytest.approx(1, abs=0.01)
    assert step[0] < 0.6 and step[2] > 1.7
    assert band.celsius(band.radiation(80.0)) == pytest.approx(80, abs=0.01)


def test_cold_things_are_noisier():
    cam = camera(pixels=[ThermalNoise(0.05)])
    noise = [read(cam, 0.0, wall(t)).std() for t in (-30, 25, 100)]
    assert noise[1] == pytest.approx(0.05, rel=0.05)
    assert noise[0] > 1.5 * noise[1] > 2 * noise[2]


def test_noise_is_new_in_each_frame_and_differs_between_units():
    cam = camera(pixels=[ThermalNoise(0.05)])
    a, again, later, other = (
        read(cam, t, wall(), unit=u).ravel() for t, u in ((0, 0), (0, 0), (1, 0), (0, "left"))
    )
    np.testing.assert_array_equal(a, again)
    for b in (later, other):
        assert abs(np.corrcoef(a, b)[0, 1]) < 0.05


def test_noise_grows_towards_the_corners_and_shrinks_in_small_images():
    cam = camera(pixels=[ThermalNoise(0.1, corners=0.5)])
    x = read(cam, 0.0, wall())
    corners = np.concatenate([x[:15, :15].ravel(), x[-15:, -15:].ravel()])
    assert corners.std() > 1.5 * x[50:70, 70:90].std()
    small = replace(camera(pixels=[ThermalNoise(0.1)]), resolution=(640, 480))
    assert read(small, 0.0, wall()).std() == pytest.approx(0.025, rel=0.1)
    cropped = replace(small, smaller_images="cropped")
    assert read(cropped, 0.0, wall()).std() == pytest.approx(0.1, rel=0.05)


def test_some_noise_lasts_for_a_few_frames():
    cam = camera(pixels=[ThermalNoise(0.05, kept=0.5, memory=0.15)])
    frames = [read(cam, 5 + t, wall()).ravel() for t in (0, 0.02, 0.4)]
    assert np.std(frames) == pytest.approx(0.05, rel=0.05)
    assert 0.4 < np.corrcoef(frames[0], frames[1])[0, 1] < 0.55
    assert abs(np.corrcoef(frames[0], frames[2])[0, 1]) < 0.05


def test_lines_are_shared_by_rows_and_columns():
    x = read(camera(pixels=[ThermalLines(rows=0.2)]), 0.0, wall())
    assert x.std(axis=1).max() < 0.01 < x.mean(axis=1).std()
    cam = camera(pixels=[ThermalLines(image=0.2)])
    assert np.std([read(cam, t, wall()).mean() for t in range(40)]) == pytest.approx(0.2, rel=0.4)
    x = read(camera(pixels=[ThermalLines(columns=0.2)]), 0.0, wall())
    assert x.std(axis=0).max() < 0.01 < x.mean(axis=0).std()


@pytest.mark.parametrize("kind", [PixelDrift, ColumnDrift, RowDrift, ShadingDrift])
def test_patterns_grow_until_the_next_correction(kind):
    cam = camera(pixels=[kind(after=0.01, time=0.01)], correction_period=100.0)
    spread = [read(cam, t, wall()).std() for t in (0, 25, 99, 100)]
    assert spread[0] == pytest.approx(0.01, rel=0.35)
    assert spread[1] > 3 * spread[0] and spread[2] > 1.5 * spread[1]
    assert spread[3] < 0.3 * spread[2]
    before, after, new = (read(cam, t, wall()).ravel() for t in (90, 99, 190))
    assert np.corrcoef(before, after)[0, 1] > 0.98
    assert abs(np.corrcoef(before, new)[0, 1]) < 0.9


def test_row_drift_is_level_and_column_drift_upright():
    rows = read(camera(pixels=[RowDrift(after=0.2)]), 0.0, wall())
    assert rows.std(axis=1).max() < 0.01 < rows.mean(axis=1).std()
    columns = read(camera(pixels=[ColumnDrift(after=0.2)]), 0.0, wall())
    assert columns.std(axis=0).max() < 0.01 < columns.mean(axis=0).std()


def test_some_grain_survives_the_correction():
    cam = camera(pixels=[PixelDrift(fixed=0.05, after=0.05)], correction_period=10.0)
    before, new = (read(cam, t, wall()).ravel() for t in (5, 15))
    assert np.corrcoef(before, new)[0, 1] == pytest.approx(0.5, abs=0.05)


def test_a_camera_that_warms_up_drifts_and_corrects_itself():
    cam = camera(
        pixels=[PixelDrift(heat=0.1), ThermalAccuracy(heat=1.0)],
        correction_change=2.0,
        correction_time=0.5,
    )
    first = cam.apply(0.0, wall(), env=Environment(temperature=20), seed=1)
    warm = cam.apply(1.0, wall(), env=Environment(temperature=21.5), seed=1, previous=first)
    assert warm.temperature.values.mean() == pytest.approx(26.5, abs=0.05)
    assert warm.temperature.values.std() == pytest.approx(0.15, rel=0.1)
    hot = Environment(temperature=22.5)
    shut = cam.apply(2.0, wall(60), env=hot, seed=1, previous=warm)
    assert shut.frozen and shut.corrected == 2.0
    np.testing.assert_array_equal(shut.temperature.values, warm.temperature.values)
    still = cam.apply(2.3, wall(60), env=hot, seed=1, previous=shut)
    np.testing.assert_array_equal(still.image.values, warm.image.values)
    done = cam.apply(2.6, wall(60), env=hot, seed=1, previous=still)
    assert not done.frozen and done.corrected == 2.0
    assert done.temperature.values.mean() == pytest.approx(60, abs=0.05)


def test_correction_on_a_timer_or_when_asked():
    cam = camera(correction_period=10.0)
    frame = cam.apply(3.0, wall())
    assert frame.corrected == 0
    assert cam.apply(9.0, wall(), previous=frame).corrected == 0
    assert cam.apply(12.0, wall(), previous=frame).corrected == 12
    assert cam.apply(4.0, wall(), previous=frame, correct=True).corrected == 4
    assert cam.apply(25.0, wall()).corrected == 20
    with pytest.raises(ValueError, match="earlier"):
        cam.apply(3.0, wall(), previous=frame)


def test_uneven_pixels_show_away_from_the_cameras_own_temperature():
    cam = camera(pixels=[ThermalGain(0.01)])
    spread = [read(cam, 0.0, wall(t)).std() for t in (25, 45, 100)]
    assert spread[0] < 0.01
    assert spread[1] == pytest.approx(0.2, rel=0.15)
    assert spread[2] > 2 * spread[1]


def test_dead_pixels_are_filled_in_and_missed_ones_stay():
    cam = camera(pixels=[DeadPixels(0.02)])
    ramp = np.broadcast_to(np.linspace(20, 30, 160), SHAPE)
    assert np.abs(read(cam, 0.0, ramp) - ramp)[2:-2, 2:-2].max() < 0.1
    assert (np.abs(read(cam, 0.0, person()) - person()) > 0.5).sum() > 2
    cam = camera(pixels=[DeadPixels(0.0, missed=0.002, error=5.0)])
    wrong = [np.abs(read(cam, t, wall()) - 25) > 0.1 for t in (0, 1)]
    assert 15 < wrong[0].sum() < 65
    np.testing.assert_array_equal(*wrong)


def test_accuracy_is_one_offset_for_each_unit():
    cam = load("lepton_3_5")
    means = np.array([read(cam, 0.0, wall(), unit=u, seed=1).mean() - 25 for u in range(40)])
    assert 0.8 < means.std() < 2.5


def test_air_and_fog_pull_distant_things_to_the_air_temperature():
    cam = camera(light=[ThermalHaze()])
    env = Environment(air_temperature=10)
    seen = [read(cam, 0.0, wall(35), depth=wall(d), env=env).mean() for d in (1, 100, 1000)]
    assert seen[0] > 34.5
    assert seen[0] > seen[1] > seen[2] > 10
    assert 0.85 < (seen[1] - 10) / 25 < 0.99
    sky = read(cam, 0.0, wall(-20), depth=wall(np.inf), env=env)
    assert sky.mean() == pytest.approx(-20, abs=0.1)
    contrast = {}
    for visibility in (100, 1000):
        fog = Environment(air_temperature=10, fog_visibility=visibility)
        contrast[visibility] = read(cam, 0.0, wall(35), depth=wall(100), env=fog).mean() - 10
        assert read(cam, 0.0, wall(-20), depth=wall(np.inf), env=fog).mean() == pytest.approx(10)
    assert contrast[100] < 2 < 15 < contrast[1000]
    with pytest.warns(UserWarning, match="depth"):
        cam.apply(0.0, wall(), env=fog)


def test_damp_air_hides_more():
    cam = camera(light=[ThermalHaze()])
    left = [
        read(cam, 0.0, wall(35), depth=wall(300), env=Environment(air_humidity=h)).mean()
        for h in (0.1, 0.9)
    ]
    assert left[0] > left[1] + 0.5


@pytest.mark.parametrize(
    ("stage", "condition"),
    [
        (ThermalRain(), {"rain": 50}),
        (ThermalSnow(), {"snow": 5}),
        (ThermalDrops(), {"lens_drops": 0.2}),
        (ThermalDirt(), {"lens_dirt": 0.3}),
    ],
)
def test_weather_and_dirt_look_as_warm_as_the_air(stage, condition):
    cam = camera(light=[stage], focal_length=600.0)
    clear = read(cam, 0.0, wall(35))
    np.testing.assert_allclose(clear, 35, atol=0.02)
    env = Environment(air_temperature=5, **condition)
    x = np.stack([read(cam, t, wall(35), env=env) for t in range(5)])
    assert 0.02 < 35 - x.mean() < 15
    assert -0.1 < x.min() < 34.5


def test_moving_things_drag_a_tail():
    cam = camera(light=[ThermalLag(samples=60)], time_constant=0.01)
    clean = wall(20)
    clean[:, 60:100] = 30
    x = read(cam, 0.0, clean, flow=np.full((*SHAPE, 2), [2000.0, 0.0]))[60]
    # It is 40 px wide and moves 20 px to the right in each time constant.
    assert x[50] == pytest.approx(20 + 10 * (np.exp(-0.5) - np.exp(-2.5)), abs=0.4)
    assert x[90] == pytest.approx(20 + 10 * (1 - np.exp(-0.5)), abs=0.4)
    np.testing.assert_array_equal(read(cam, 0.0, clean), read(camera(), 0.0, clean))


def test_rolling_shutter_skews():
    cam = camera(light=[RollingShutter()], readout_time=0.05)
    x = read(cam, 0.0, person(), turn_rate=[0, 0, 2.0])
    middle = [(row > 25).nonzero()[0].mean() for row in x[[40, 110]]]
    assert middle[1] - middle[0] == pytest.approx(2.0 * 100 * 0.05 * 70 / 120, abs=1)


def test_images_larger_than_the_sensor_are_averaged_down():
    cam = camera(focal_length=100.0)
    large = np.repeat(np.repeat(person(), 4, axis=0), 4, axis=1)
    np.testing.assert_allclose(read(cam, 0.0, large), person(), atol=0.03)
    odd = cam.apply(0.0, wall(shape=(250, 333)), depth=wall(5, (250, 333)))
    assert odd.temperature.values.shape == odd.temperature.clean.shape == (120, 160)
    # Heat adds up as radiation, so a small flame counts for more than its share of the area.
    flame = np.full((480, 640), 20.0)
    flame[::4, ::4] = 800
    assert read(cam, 0.0, flame).mean() > 20 + 780 / 16 + 10


def test_shiny_things_reflect_the_sky():
    env = Environment(sky_temperature=-30)
    shares = wall(0.95)
    shares[:, 80:] = 0.2
    x = read(camera(), 0.0, wall(40), emissivity=shares, env=env)
    assert x[60, 20] > 35 and x[60, 120] < 0
    x = read(camera(), 0.0, wall(40), emissivity=1.0, env=env)
    np.testing.assert_allclose(x, 40, atol=0.02)


def test_out_of_range_clips():
    x = read(camera(range=(-10.0, 140.0)), 0.0, np.where(wall() > 0, person() * 20 - 390, 0))
    assert x.min() == pytest.approx(-10, abs=0.02) and x.max() == pytest.approx(140, abs=0.02)


def test_contrast_follows_the_scene_with_a_delay():
    cam = camera(settling=0.5)
    frame = cam.apply(0.0, person())
    assert np.ptp(frame.image.values) > 40
    hot = person()
    hot[:20, :20] = 120  # something hot comes into view
    after = [cam.apply(0.05, hot, previous=frame), cam.apply(10.0, hot, previous=frame)]
    assert abs(int(after[0].image.values[80, 80]) - int(frame.image.values[80, 80])) < 30
    linear = replace(cam, contrast="linear").apply(0.0, hot).image.values
    assert linear[80, 80] - linear[80, 20] < 40  # the hot spot leaves few grays for the person
    gray = after[1].image.values.astype(int)
    assert gray[80, 80] - gray[80, 20] > linear[80, 80].astype(int) - linear[80, 20]


def test_a_dull_scene_does_not_blow_up_the_noise():
    cam = camera(pixels=[ThermalNoise(0.03)], least_span=4.0)
    assert cam.apply(0.0, wall(), seed=1).image.values.std() < 3


def test_halo_around_something_hot():
    hot = wall(20)
    hot[55:65, 75:85] = 130
    x = read(camera(light=[ThermalHalo(0.05)]), 0.0, hot)
    assert x[60, 88] > x[60, 95] > 20.01


def test_labels_follow_the_distortion():
    cam = camera(light=[LensDistortion(k1=-0.15)])
    clean = wall(20)
    clean[18:23, 28:33] = 60
    x = read(cam, 0.0, clean) - 20
    rows, columns = np.mgrid[:120, :160]
    seen = np.array([(columns * x).sum(), (rows * x).sum()]) / x.sum()
    np.testing.assert_allclose(cam.distort([[30, 20]], SHAPE)[0], seen, atol=0.3)


def test_gray_images_can_be_compressed():
    plain, small = (
        camera(image=stages).apply(0.0, person()).image.values.astype(int)
        for stages in ([], [Compression(50)])
    )
    assert 0 < np.abs(plain - small).mean() < 5


def test_lost_frames_are_marked():
    cam = load("lepton_3_5")
    cam = replace(cam, transport=replace(cam.transport, dropout=0.5))
    frames = [cam.apply(t, wall(), seed=1) for t in range(20)]
    lost = [f for f in frames if not f.delivered]
    assert 3 < len(lost) < 17
    assert np.isnan(lost[0].temperature.values).all() and not lost[0].image.values.any()
    assert not cam.apply(30.0, wall(), seed=1, previous=lost[0]).image.values.std() == 0


@pytest.mark.parametrize("burst", [1, 5])
def test_burst_loses_frames_in_a_row(burst):
    cam = load("lepton_3_5")
    cam = replace(cam, transport=replace(cam.transport, dropout=0.2, burst=burst))
    frame, lost, frozen = None, [], 0
    for i in range(2000):
        frame = cam.apply(i / 9, wall(shape=(8, 8)), seed=1, previous=frame)
        lost.append(not frame.delivered)
        frozen += frame.frozen
    gaps = np.count_nonzero(np.diff([False, *lost]) & lost)
    assert np.mean(lost) == pytest.approx(0.2, abs=0.05)
    assert np.sum(lost) / gaps == pytest.approx(burst, rel=0.25)
    assert 0 < frozen < 200


@pytest.mark.parametrize(
    ("image", "message"),
    [
        (np.zeros((20, 20, 3)), "shape"),
        (np.full((20, 20), 295.0), "kelvin"),
        (np.full((20, 20), np.nan), "NaN"),
        (np.full((20, 20), -200.0), "from -150"),
    ],
)
def test_wrong_images_are_explained(image, message):
    with pytest.raises(ValueError, match=message):
        load("lepton_3_5").apply(0.0, image)


def test_wrong_settings_are_explained():
    text = builtin_text("lepton_3_5")
    for old, new, message in (
        ("contrast: equalized", "contrast: hot", "contrast"),
        ("time_constant: 12 ms", "time_constant: 12 mK", "wrong kind of unit"),
        ("bits: 14", "bits: 20", "bits"),
        ("[8 um, 14 um]", "[14 um, 8 um]", "band"),
        ("[-10, 140]", "[140, -10]", "range"),
    ):
        assert old in text
        with pytest.raises(ConfigError, match=message):
            parse(text.replace(old, new))
    for stage in (Bias(1.0), ShotNoise()):
        with pytest.raises(ValueError, match="thermal images"):
            camera(pixels=[stage])
    for wrong in ({"depth": np.ones((3, 3))}, {"emissivity": 2.0}, {"emissivity": np.ones(3)}):
        with pytest.raises(ValueError, match=next(iter(wrong))):
            camera().apply(0.0, wall(), **wrong)
