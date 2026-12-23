"""Second returns, and surfaces behind glass or in mirrors."""

from dataclasses import replace

import numpy as np
import pytest

from noisyboi import (
    Channel,
    Environment,
    LiDAR,
    Pipeline,
    Surfaces,
    Transport,
    bounce,
    glass,
    load,
    mirror_images,
    water,
)
from noisyboi.errors import Fog, Rain, SplitBeams
from noisyboi.units import DEG


def lidar(returns=1, gap=1.0, **stages):
    channels = {k: Channel(Pipeline(np.atleast_1d(s).tolist())) for k, s in stages.items()}
    return LiDAR(
        channels or {"range": Channel()}, scan="multibeam", returns=returns, return_gap=gap,
        rated_reflectivity=0.5,
    )  # fmt: skip


def fan(n=1000, width=np.pi / 2):
    azimuth = np.linspace(width / 2, -width / 2, n)
    return np.column_stack([np.cos(azimuth), np.sin(azimuth), np.zeros(n)])


def test_glass_and_water_follow_fresnel():
    assert glass(0.0).mirrored == pytest.approx(0.0769, abs=1e-3)  # 4 % on each side
    assert water(0.0).mirrored == pytest.approx(0.0201, abs=1e-3)
    slanted = np.radians([0, 30, 60, 80, 90])
    for surface in (glass, water):
        shares = surface(slanted)
        assert np.all(np.diff(shares.mirrored) > 0) and shares.mirrored[-1] == pytest.approx(1)
        np.testing.assert_allclose(shares.mirrored + shares.through, 1)
    assert glass(0.0).reflectivity > 10 * glass(20 * DEG).reflectivity


def test_strongest_of_two_surfaces_wins_and_the_other_is_the_second_return():
    points = 10 * fan(4)
    stages = {"echo": [], "intensity": []}
    behind = Surfaces([20, 20, np.nan, 10.5], [1, 0.1, 1, 0.5], reflectivity=0.9)
    single = lidar(**stages).apply(0, points, reflectivity=[0.1, 0.5, 0.5, 0.5], behind=behind)
    np.testing.assert_allclose(single.range.values[:, 0], [20, 10, 10, 10])
    np.testing.assert_array_equal(single.hit, [False, True, True, True])
    assert single.second is None
    both = lidar(2, **stages).apply(0, points, reflectivity=[0.1, 0.5, 0.5, 0.5], behind=behind)
    np.testing.assert_allclose(both.range.values, single.range.values)
    np.testing.assert_allclose(both.second.range.values[:, 0], [10, 20, np.nan, np.nan])
    np.testing.assert_array_equal(both.second.hit, [True, False, False, False])
    # Intensity counts the light that was lost on the way.
    np.testing.assert_allclose(both.second.intensity.values[:2, 0], [0.1, 0.09])
    np.testing.assert_allclose(both.second.points.values[0], points[0])


def test_a_flat_mirror_shows_what_a_ray_would_reach():
    """A mirror along y = 2 and a wall at x = 8: the image of the wall is found by geometry."""
    beams = fan(3000)
    with np.errstate(divide="ignore"):
        to_mirror, to_wall = 2 / beams[:, 1], 8 / beams[:, 0]
    mirror = (to_mirror > 0) & (to_mirror < to_wall)
    points = beams * np.where(mirror, to_mirror, to_wall)[:, None]
    normals = np.where(mirror[:, None], [0.0, 1, 0], [1.0, 0, 0])
    y = np.linspace(-30, 2, 20_000)
    wall = np.column_stack([np.full(len(y), 8.0), y, np.zeros(len(y))])
    bright = np.full(len(wall), 0.7)
    images = mirror_images(points, normals, np.where(mirror, 0.9, 0), wall, bright)
    # In the mirror, light travels as far as it would without it.
    seen = mirror & (to_wall < 25)
    np.testing.assert_allclose(images.distance[seen], to_wall[seen], rtol=0.01)
    assert np.isnan(images.distance[~mirror]).all()
    np.testing.assert_allclose(images.share[mirror], 0.81)
    np.testing.assert_allclose(images.reflectivity[seen], 0.7)
    np.testing.assert_allclose(bounce(points, normals)[mirror], beams[mirror] * [1, -1, 1])
    out = lidar().apply(0, points, reflectivity=np.where(mirror, 0.01, 0.5), behind=images)
    ghosts = out.points.values[seen]
    np.testing.assert_allclose(ghosts[:, 0], 8, rtol=0.01)
    assert (ghosts[:, 1] > 2).all() and not out.hit[seen].any()


def test_a_mirror_shows_nothing_that_is_behind_it():
    points = np.array([[5.0, 0, 0]])
    cloud = np.array([[-3.0, 0, 0], [9.0, 0, 0]])
    images = mirror_images(points, [[1, 0, 0]], 1, cloud)
    np.testing.assert_allclose(images.distance, 13)
    assert np.isnan(mirror_images(points, [[1, 0, 0]], 1, cloud[1:]).distance).all()


def test_beams_split_at_edges():
    beams = fan(2000)
    front = np.abs(np.arange(2000) - 1000) < 200
    points = beams * np.where(front, 10, 15)[:, None]
    sensor = lidar(2, echo=SplitBeams(3 / 1000, 1))
    second = [sensor.apply(t, points, seed=0).second for t in range(300)]
    seen = np.array([np.isfinite(s.range.values[:, 0]) for s in second])
    assert set(np.flatnonzero(seen.any(axis=0))) == {800, 801, 1199, 1200}
    # Neighbouring beams are 0.79 mrad apart, less than the beam is wide, so each edge hits one.
    np.testing.assert_allclose(seen[:, [800, 801, 1199, 1200]].mean(axis=0), 0.5, atol=0.1)
    away = [s.range.values[1199, 0] for s in second if np.isfinite(s.range.values[1199, 0])]
    np.testing.assert_allclose(away, 15)


def test_rain_leaves_the_wall_as_second_return():
    rain = Rain(0, 1, 0.5, 50, 1, 2, 6)
    out = lidar(2, echo=rain).apply(
        0, 20 * fan(5000), env=Environment(rain=50), reflectivity=np.full(5000, 0.05), seed=0
    )
    drops = ~out.hit
    assert 0.1 < drops.mean() < 0.5
    np.testing.assert_allclose(out.second.range.values[drops], 20)
    assert out.second.hit[drops].all()


@pytest.mark.parametrize("name", ["hdl_32e", "vlp_16"])
def test_second_returns_leave_the_first_ones_alone(name):
    sensor = replace(load(name), transport=Transport())
    beams = sensor.beams(5)
    points = 10 * beams.directions
    env = Environment(rain=100, dust_visibility=60, window_dirt=0.2)
    kw = {"directions": beams.directions, "ring": beams.ring, "seed": 2, "env": env}
    one = sensor.apply(beams.t, points, **kw)
    two = replace(sensor, returns=2).apply(beams.t, points, **kw)
    assert np.mean(one.hit == two.hit) > 0.97
    both = np.isfinite(two.range.values) & np.isfinite(two.second.range.values)
    apart = np.abs(two.range.values - two.second.range.values)[both]
    assert both.any() and apart.min() > 0.9
    for channel in (*two.values(), *two.second.values()):
        total = channel.clean + sum(channel.errors.values())
        there = channel.delivered
        np.testing.assert_allclose(channel.values[there], total[there], atol=1e-9)


def test_smoke_matches_a_real_lidar():
    """A Hesai XT32 carried into smoke: 7 to 21 % of its beams returned from the smoke where
    visibility was about 13 to 24 m, 0.7 to 1.3 m away, and next to none above 40 m."""
    echo = [s for s in load("hdl_32e").channels["echo"].pipeline.stages if s.name == "Dust"][0]
    xt32 = LiDAR(
        {"echo": Channel(Pipeline([echo]))}, scan="multibeam", rated_range=80,
        rated_reflectivity=0.1,
    )  # fmt: skip
    beams = fan(20_000)

    def haze(visibility):
        env = Environment(dust_visibility=visibility)
        out = xt32.apply(0, beams * np.nan, directions=beams, env=env, seed=0)
        distance = out.range.values[out.signal.values >= 1]
        return len(distance) / len(beams), np.median(distance)

    for visibility in (13, 24):
        share, distance = haze(visibility)
        assert 0.07 < share < 0.22 and 0.7 < distance < 1.1
    assert haze(60)[0] < 0.05


def test_fog_hides_white_boards_about_when_it_does_for_a_real_vlp_16():
    """Fog chamber (Jokela et al. 2019): boards of 90 % at 10.5, 15.5 and 20.5 m came back at a
    visibility of 15, 25 and 30 m. The model gives about 15, 20 and 30 m."""
    sensor = replace(load("vlp_16"), transport=Transport())

    def seen(distance, visibility):
        env = Environment(fog_visibility=visibility)
        points = distance * fan(2000)
        kw = {"reflectivity": np.full(2000, 0.9), "ring": np.arange(2000) % 16, "env": env}
        return np.mean([sensor.apply(9999, points, seed=s, **kw).hit for s in range(20)])

    for distance, hidden, back in ((10.5, 8, 15), (15.5, 13, 30), (20.5, 18, 45)):
        assert seen(distance, hidden) < 0.2 and seen(distance, back) > 0.8


def test_wrong_input_is_refused():
    points = 10 * fan(3)
    for behind, message in (
        (Surfaces([5, 20, 20]), "closer"),
        (Surfaces([20, 20]), "3 distances"),
        (Surfaces([20, 20, 20], 1.2), "between 0 and 1"),
    ):
        with pytest.raises(ValueError, match=message):
            lidar().apply(0, points, behind=behind)
    with pytest.raises(ValueError, match="1 or 2"):
        lidar(3)
    with pytest.raises(ValueError, match=r"shape \(n, 3\)"):
        mirror_images(points, [1, 0, 0], 1, points)


def test_haze_settings_scale_the_glow():
    beams = fan(20_000)
    kw = {"directions": beams, "env": Environment(fog_visibility=10), "seed": 0}
    plain = lidar(echo=Fog(0.046, 0.9, 0.5, 10)).apply(0, beams * np.nan, **kw).signal.values
    less = lidar(echo=Fog(0.046, 0.9, 0.5, 10, kept=0.1)).apply(0, beams * np.nan, **kw)
    np.testing.assert_allclose(less.signal.values, plain / 10)
    patchy = lidar(echo=Fog(0.046, 0.9, 0.5, 10, patchiness=0.5)).apply(0, beams * np.nan, **kw)
    assert np.log(patchy.signal.values).std() == pytest.approx(0.5, rel=0.03)
