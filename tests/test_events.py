import warnings
from dataclasses import dataclass, replace

import numpy as np
import pytest

from noisyboi import (
    Channel,
    ConfigError,
    Environment,
    EventCamera,
    Events,
    Pipeline,
    RandomVibration,
    Stage,
    Transport,
    builtin_configs,
    builtin_text,
    load,
    parse,
)
from noisyboi.errors import (
    BusyPixels,
    DarkLight,
    DeadTime,
    EventJitter,
    FallingDrops,
    LampFlicker,
    Leak,
    LensDistortion,
    LightNoise,
    LostEvents,
    PixelSpeed,
    RainStreaks,
    ShotNoise,
    SilentPixels,
    ThresholdSpread,
    Vignetting,
)

CAMERAS = ["davis346", "evk4", "genx320"]
SHAPE = (60, 80)


def camera(light=(), pixels=(), events=(), **settings):
    """An event camera with only these errors, and a sensor of the size of the test images."""
    stages = {"light": light, "pixels": pixels, "events": events}
    channels = {name: Channel(Pipeline(s)) for name, s in stages.items()}
    settings = {"resolution": SHAPE[::-1], "focal_length": 100.0, **settings}
    return EventCamera(channels=channels, **settings)


def gray(level=0.2, shape=SHAPE):
    return np.full(shape, level, dtype=np.float32)


def stripes(moved=0.0, shape=SHAPE):
    """Upright stripes with soft edges, moved to the right by some pixels."""
    wave = 0.4 + 0.3 * np.sin((np.arange(shape[1]) - moved) / 4)
    return np.broadcast_to(wave, shape).astype(np.float32)


def film(cam, images, times, **options):
    """The results of a run of linear images, without the empty first one."""
    out = [None]
    for t, image in zip(times, images, strict=True):
        out.append(cam.apply(t, image, previous=out[-1], linear=True, **{"seed": 1, **options}))
    return out[2:]


def total(results, polarity=None):
    signs = np.concatenate([r.polarity for r in results])
    return len(signs) if polarity is None else int((signs == polarity).sum())


def lux(value, f_number=2.0):
    """Surroundings in which a white surface gives this much light on the sensor."""
    return Environment(illuminance=value * 4 * f_number**2 / 0.9)


def test_builtin_event_cameras_run():
    assert set(CAMERAS) <= set(builtin_configs())
    for name in CAMERAS:
        cam = load(name)
        motion = np.zeros((*SHAPE, 2))
        motion[..., 0] = 400
        first = cam.apply(0, stripes(), linear=True, seed=1)
        assert isinstance(first, Events) and len(first.x) == 0
        second = cam.apply(0.01, stripes(4), linear=True, previous=first, flow=motion, seed=1)
        events = second["events"]
        assert len(events.t) > 500
        assert np.issubdtype(events.values.dtype, np.integer)
        assert set(np.unique(events.values[events.delivered, 2])) == {-1, 1}
        assert np.all(np.diff(events.t_true) >= 0)
        assert events.t_true.min() >= 0 and events.t_true.max() <= 0.01
        assert second.x.max() < SHAPE[1] and second.y.max() < SHAPE[0]
        assert len(second.cause) == len(events.t)
        assert set(second.cause) <= {"scene", "leak", "noise"}


@pytest.mark.parametrize("name", CAMERAS)
def test_every_listed_error_does_something_or_waits_for_the_environment(name):
    cam = load(name)
    listed = {s.name for c in cam.channels.values() for s in c.pipeline.stages}
    assert {"ThresholdSpread", "PixelSpeed", "LightNoise", "Leak", "DeadTime"} <= listed
    assert {"BusyPixels", "SilentPixels", "DarkLight", "LampFlicker", "FallingDrops"} <= listed


def test_number_of_events_follows_from_the_thresholds():
    cam = camera(brighter=0.25, darker=0.2)
    rise = film(cam, [gray(0.1), gray(0.8)], [0, 0.01])
    assert len(rise[0].x) == SHAPE[0] * SHAPE[1] * int(np.log(8) / np.log(1.25))
    assert np.all(rise[0].polarity == 1) and np.all(rise[0].cause == "scene")
    drop = film(cam, [gray(0.8), gray(0.1)], [0, 0.01])
    assert total(drop) == SHAPE[0] * SHAPE[1] * int(np.log(8) / -np.log(0.8))
    assert np.all(drop[0].polarity == -1)


def test_small_changes_add_up_and_brightness_itself_does_not_matter():
    cam = camera()
    levels = np.geomspace(0.1, 0.8, 41)
    times = np.arange(41) * 1e-3
    whole = total(film(cam, [gray(x) for x in levels], times))
    assert whole == SHAPE[0] * SHAPE[1] * 9
    assert total(film(cam, [gray(x / 100) for x in levels], times)) == pytest.approx(
        whole, rel=0.12
    )
    assert total(film(cam, [gray()] * 5, times[:5])) == 0


def test_events_come_when_the_light_reaches_the_threshold():
    cam = camera(brighter=0.5)
    out = film(cam, [gray(0.2), gray(0.4)], [0, 0.1])[0]
    # The light rises evenly, and is half as much again in the middle.
    np.testing.assert_allclose(out["events"].t, 0.05, atol=1e-3)


def test_motion_between_images_gives_the_same_as_many_images():
    cam = camera()
    speed = 500.0
    motion = np.zeros((*SHAPE, 2))
    motion[..., 0] = speed
    many = np.arange(0, 0.0401, 0.001)
    few = many[::10]
    dense = film(cam, [stripes(speed * t) for t in many], many)
    sparse = film(cam, [stripes(speed * t) for t in few], few, flow=motion)
    middle = slice(25, -25)  # the image border has nothing to move in
    a, b = (sum(r.picture()[:, middle] for r in x) for x in (dense, sparse))
    counts = [
        np.concatenate([r.x[(r.x >= 25) & (r.x < SHAPE[1] - 25)] for r in x]).size
        for x in (dense, sparse)
    ]
    assert counts[1] == pytest.approx(counts[0], rel=0.05)
    assert np.abs(a - b).mean() < 0.5


def test_own_motion_and_flow_agree():
    cam = camera()
    motion = np.zeros((*SHAPE, 2))
    motion[..., 0] = -100 * 2 / 5  # moving left at 2 m/s, 5 m away, moves things right
    options = {"depth": np.full(SHAPE, 5.0), "velocity": [0, -2, 0]}
    times = [0, 0.05, 0.1]
    images = [stripes(motion[0, 0, 0] * t) for t in times]
    own = film(cam, images, times, **options)
    by_flow = film(cam, images, times, flow=motion)
    assert total(own) == pytest.approx(total(by_flow), rel=0.01)
    turned = film(cam, images, times, turn_rate=[0, 0, 0.4])
    assert total(turned) == pytest.approx(total(by_flow), rel=0.05)


def test_warns_when_things_jump_without_motion():
    cam = camera()
    with pytest.warns(UserWarning, match="more images per second"):
        film(cam, [stripes(), stripes(12)], [0, 0.02])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        film(cam, [gray(0.1), gray(0.9)], [0, 0.02])  # a lamp that switches on is fine


def test_dim_light_makes_pixels_slow():
    cam = camera(pixels=[PixelSpeed(per_lux=10, highest=1000)], brighter=0.5)
    delays = []
    for light in (1000, 10, 1):
        # A step of the light, followed by a wait.
        step = [gray(0.2), gray(0.4), gray(0.4)]
        out = film(cam, step, [0, 1e-4, 1], env=lux(light))
        delays.append(np.median(np.concatenate([r["events"].t_true for r in out])))
    assert delays[0] < 1e-3 < delays[1] < delays[2]
    # In the dark, the delay is that of a filter of 10 Hz/lux x 0.4 lux.
    expected = -np.log(1 - np.log(1.5) / np.log(2)) / (2 * np.pi * 4)
    assert delays[2] == pytest.approx(expected, rel=0.05)


def test_slow_pixels_miss_fast_changes():
    cam = camera(pixels=[PixelSpeed(per_lux=10, highest=1000)])
    times = np.arange(0, 0.1, 0.001)
    blink = [gray(0.3 + 0.2 * np.sin(2 * np.pi * 100 * t)) for t in times]
    assert total(film(cam, blink, times, env=lux(1000))) > 10 * SHAPE[0] * SHAPE[1]
    assert total(film(cam, blink, times, env=lux(0.5))) == 0


def test_noise_events_grow_as_light_fades_and_come_in_opposite_pairs():
    pixels = [PixelSpeed(per_lux=100, highest=1000), LightNoise(electrons=20000, excess=2)]
    cam = camera(pixels=[*pixels, DeadTime(1e-4)])
    bright, dim = (film(cam, [gray()] * 3, [0, 0.5, 1], env=lux(x)) for x in (10_000, 20))
    assert total(bright) == 0
    assert total(dim) > 1000
    assert set(np.concatenate([r.cause for r in dim])) == {"noise"}
    ups = total(dim, 1) / total(dim)
    assert 0.4 < ups < 0.6
    out = dim[0]
    place = out.y * SHAPE[1] + out.x
    order = np.lexsort((out["events"].t_true, place))
    same = np.diff(place[order]) == 0
    opposite = out.polarity[order][1:] != out.polarity[order][:-1]
    assert opposite[same].mean() > 0.7


def test_leak_gives_steady_brighter_events_that_double_with_heat():
    cam = camera(pixels=[Leak(rate=2.0, doubling=10, spread=0)])
    times = np.arange(11.0) / 2
    cool, warm = (film(cam, [gray()] * 11, times, env=Environment(temperature=x)) for x in (25, 35))
    each = SHAPE[0] * SHAPE[1] * 5
    assert total(cool) == pytest.approx(2.0 * each, rel=0.02)
    assert total(warm) == pytest.approx(4.0 * each, rel=0.02)
    assert total(cool, -1) == 0
    assert set(np.concatenate([r.cause for r in cool])) == {"leak"}
    # Pixels don't all leak at the same moment.
    t = np.concatenate([r["events"].t_true for r in cool])
    counts = np.histogram(t, bins=50, range=(0, 5))[0]
    assert counts.min() > 0.8 * counts.mean()


def test_dead_time_hides_fast_changes():
    ramp = [gray(0.05), gray(0.9)]
    free = film(camera(), ramp, [0, 0.002])
    blind = film(camera(pixels=[DeadTime(1e-3)]), ramp, [0, 0.002])
    assert total(blind) < 0.4 * total(free)
    out = blind[0]
    place = out.y * SHAPE[1] + out.x
    order = np.lexsort((out["events"].t_true, place))
    gaps = np.diff(out["events"].t_true[order])[np.diff(place[order]) == 0]
    assert gaps.min() >= 1e-3 - 1e-6


def test_dark_light_hides_changes_in_the_dark():
    cam = camera(pixels=[DarkLight(light=1.0)])
    change = [gray(0.2), gray(0.8)]
    assert total(film(cam, change, [0, 0.01], env=lux(0.1))) == 0
    assert total(film(cam, change, [0, 0.01], env=lux(1000))) > 0


def test_pixels_differ_and_stay_the_same_in_every_run():
    cam = camera(pixels=[ThresholdSpread(0.05, 0.05), BusyPixels(0.01, 50), SilentPixels(0.05)])
    ramp = [gray(0.1), gray(0.9), gray(0.9)]
    a, b, other = (film(cam, ramp, [0, 0.01, 0.2], unit=u) for u in ("left", "left", "right"))
    np.testing.assert_array_equal(a[0].picture(), b[0].picture())
    assert (a[0].picture() != other[0].picture()).any()
    silent = (a[0].picture() == 0).mean()
    assert 0.03 < silent < 0.07
    busy = np.count_nonzero(a[1].picture())
    assert 0.003 < busy / a[1].picture().size < 0.02


def test_readout_delays_and_then_drops_events():
    ramp = [gray(0.1), gray(0.9), gray(0.9)]
    times = [0, 1e-3, 0.5]
    free = film(camera(), ramp, times)
    slow = film(camera(readout_rate=1e6, longest_wait=1.0), ramp, times)
    assert total(slow) == total(free)
    t = np.concatenate([r["events"].t_true for r in slow])
    assert np.diff(t).min() > 0.99e-6
    assert t[-1] > 0.03  # long after the light stopped changing
    assert slow[0]["events"].t_true.max() <= 1e-3  # the rest belongs to the next result
    short = film(camera(readout_rate=1e6, longest_wait=5e-3), ramp, times)
    assert 5000 < total(short) < 7000


def test_smaller_images_share_the_readout():
    ramp = [gray(0.1), gray(0.9), gray(0.9)]
    big = (SHAPE[1] * 4, SHAPE[0] * 4)
    settings = {"resolution": big, "readout_rate": 1e6, "longest_wait": 1.0}
    resized = film(camera(**settings), ramp, [0, 1e-3, 1])
    cropped = film(camera(smaller_images="cropped", **settings), ramp, [0, 1e-3, 1])
    a, b = (x[1]["events"].t_true.max() for x in (resized, cropped))
    assert a == pytest.approx(16 * b, rel=0.05)


def test_busy_rows_share_a_time_and_quiet_ones_do_not_wait():
    rows = {"row_time": 1e-6, "event_time": 1e-7, "longest_row": 9e-6}
    motion = np.linspace(0, 0.03, 31)
    levels = [gray(0.4 + 0.3 * np.sin(2 * np.pi * 50 * t)) for t in motion]
    busy = film(camera(**rows), levels, motion)[-1]
    assert total([busy]) > 0
    for t in np.unique(busy["events"].t_true)[:20]:
        assert len(np.unique(busy.y[busy["events"].t_true == t])) == 1
    dot = gray(0.2)
    dot[5, 5:15] = 0.3
    out = film(camera(**rows), [gray(0.2), dot], [0, 0.01])[0]
    free = film(camera(), [gray(0.2), dot], [0, 0.01])[0]
    np.testing.assert_array_equal(out["events"].t_true, free["events"].t_true)


def test_jitter_and_lost_events():
    ramp = [gray(0.2), gray(0.3), gray(0.3)]
    free = film(camera(), ramp, [0, 1e-3, 1])
    late = film(camera(events=[EventJitter(delay=1e-3, sigma=1e-4)]), ramp, [0, 1e-3, 1])
    assert total(late) == total(free)
    a, b = (np.concatenate([r["events"].t_true for r in x]) for x in (free, late))
    assert b.mean() - a.mean() == pytest.approx(1e-3, rel=0.05)
    assert b.std() == pytest.approx(1e-4, rel=0.1)
    lost = film(camera(events=[LostEvents(0.25)]), ramp, [0, 1e-3, 1])
    assert total(lost) == pytest.approx(0.75 * total(free), rel=0.05)


def test_packets_arrive_late_or_never():
    cam = camera(transport=Transport(delay=2e-3, dropout=0.5), packet_time=1e-3)
    times = np.arange(11) * 0.01
    levels = [gray(0.2 + 0.05 * i) for i in range(11)]
    out = film(cam, levels, times)
    got = np.concatenate([r["events"].delivered for r in out])
    assert 0.2 < got.mean() < 0.8
    for r in out:
        events = r["events"]
        assert np.all(events.values[~events.delivered] == (-1, -1, 0))
        late = (events.t_arrival - events.t_true)[events.delivered]
        assert np.all(late >= 2e-3 - 1e-9)
        assert np.abs(r.picture()).sum() == events.delivered.sum()


def test_lamps_and_falling_drops_change_the_light_between_images():
    times = [0, 0.02, 0.04]
    lamp = Environment(flicker=0.5, flicker_frequency=100)
    out = film(camera(light=[LampFlicker()]), [gray()] * 3, times, env=lamp)
    assert total(out, 1) > 5000 and total(out, -1) > 5000
    assert total(film(camera(light=[LampFlicker()]), [gray()] * 3, times)) == 0
    trees = gray(0.1)  # drops stand out against them
    trees[:20] = 0.8  # the sky
    cam = camera(light=[FallingDrops()], focal_length=400.0)
    for weather in ({"rain": 50}, {"snow": 1}):
        out = film(cam, [trees] * 3, times, env=Environment(**weather))
        assert 0 < total(out) < 50_000
        assert total(out) == total(out, 1) + total(out, -1)


def test_shaking_gives_events_in_a_still_scene():
    sharp = np.where(np.arange(SHAPE[1]) % 10 < 5, 0.2, 0.7) * np.ones(SHAPE)
    env = Environment(angular_vibration=RandomVibration(20, 200, 0.5))
    out = film(camera(), [sharp] * 4, np.arange(4) * 0.05, env=env)
    assert total(out) > 1000
    edges = np.isin(np.concatenate([r.x for r in out]) % 5, (4, 0))
    assert edges.mean() > 0.9
    assert total(film(camera(), [sharp] * 4, np.arange(4) * 0.05)) == 0


def test_darker_corners_do_not_change_what_ideal_pixels_see():
    a, b = (
        film(camera(light=x), [gray(0.1), gray(0.9)], [0, 0.01])
        for x in ((), [Vignetting(corners=0.3)])
    )
    np.testing.assert_array_equal(a[0].picture(), b[0].picture())


def test_lens_distortion_moves_events_and_labels_alike():
    cam = camera(light=[LensDistortion(k1=-0.3)])
    dot = gray(0.1)
    dot[10:13, 10:13] = 0.9
    out = film(cam, [gray(0.1), dot], [0, 0.01])[0]
    seen = [out.x.mean(), out.y.mean()]
    np.testing.assert_allclose(cam.distort([[11, 11]], SHAPE)[0], seen, atol=0.6)
    assert np.hypot(seen[0] - 11, seen[1] - 11) > 1


def test_same_seed_repeats_and_results_are_not_changed():
    cam = load("genx320")
    first = cam.apply(0, stripes(), linear=True, seed=1)
    kept = first._memory.level.copy(), first._memory.kept.copy()
    a, b = (cam.apply(0.01, stripes(1), linear=True, previous=first, seed=1) for _ in range(2))
    np.testing.assert_array_equal(a["events"].t, b["events"].t)
    np.testing.assert_array_equal(a["events"].values, b["events"].values)
    np.testing.assert_array_equal(first._memory.level, kept[0])
    np.testing.assert_array_equal(first._memory.kept, kept[1])
    other = cam.apply(0.01, stripes(1), linear=True, previous=first, seed=2)
    assert not np.array_equal(a["events"].values, other["events"].values)


def test_accepts_color_and_whole_numbers():
    cam = camera()
    dark, light = (np.full((*SHAPE, 3), x, dtype=np.uint8) for x in (100, 200))
    first = cam.apply(0, dark, seed=1)
    color = cam.apply(0.01, light, previous=first, seed=1)
    one = cam.apply(0.01, light[..., 0], previous=cam.apply(0, dark[..., 0], seed=1), seed=1)
    assert len(color.x) > 0
    np.testing.assert_array_equal(color.picture(), one.picture())


def test_custom_stages_work_in_every_section():
    @dataclass(frozen=True)
    class HalfBlind(Stage):
        group = "intrinsic"

        def apply(self, x, ctx):
            on = x.brighter.copy()
            on[:, : ctx.shape[1] // 2] = np.inf
            return replace(x, brighter=on)

    out = film(camera(pixels=[HalfBlind()]), [gray(0.1), gray(0.9)], [0, 0.01])[0]
    assert out.x.min() == SHAPE[1] // 2


def test_bad_input_is_explained():
    cam = camera()
    first = cam.apply(1.0, gray())
    with pytest.raises(ValueError, match="earlier"):
        cam.apply(1.0, gray(), previous=first)
    with pytest.raises(ValueError, match="shape"):
        cam.apply(2.0, gray(shape=(10, 10)), previous=first)
    with pytest.raises(ValueError, match="finite"):
        cam.apply(np.nan, gray())
    with pytest.warns(UserWarning, match="depth"):
        cam.apply(1.0, gray(), velocity=[1, 0, 0])


@pytest.mark.parametrize(
    ("settings", "words"),
    [
        ({"brighter": 0}, "brighter"),
        ({"darker": 1.0}, "darker"),
        ({"readout_rate": 1e6, "row_time": 1e-6}, "not both"),
        ({"smaller_images": "stretched"}, "resized or cropped"),
        ({"pixels": [ShotNoise()]}, "ShotNoise"),
        ({"light": [RainStreaks()]}, "FallingDrops"),
        ({"light": [DeadTime(1e-3)]}, "DeadTime"),
        ({"events": [DeadTime(1e-3)]}, "DeadTime"),
    ],
)
def test_wrong_settings_are_explained(settings, words):
    with pytest.raises(ValueError, match=words):
        camera(**settings)


def test_config_mistakes_name_their_place():
    text = builtin_text("evk4").replace("time: 80 us", "time: 80 lux")
    with pytest.raises(ConfigError, match="DeadTime"):
        parse(text)


def test_davis346_is_more_sensitive_on_a_car():
    drone, car = load("davis346"), load("davis346", vehicle="car")
    assert car.brighter < drone.brighter
    assert car.darker < drone.darker


def test_burst_goes_on_from_image_to_image():
    camera = load("evk4").only("Transport")
    camera = replace(camera, transport=replace(camera.transport, dropout=0.2, burst=10))
    events, lost = None, []
    for i in range(3000):  # each image is one packet
        image = np.full((8, 8, 3), 0.2 + 0.6 * (i % 2))
        events = camera.apply(i / 1000, image, linear=True, previous=events, seed=1)
        if len(events.events.t):
            lost.append(not events.events.delivered[-1])
    assert len(lost) > 2000
    gaps = np.count_nonzero(np.diff([False, *lost]) & lost)
    assert np.mean(lost) == pytest.approx(0.2, abs=0.06)
    assert np.sum(lost) / gaps == pytest.approx(10, rel=0.3)
