import numpy as np
import pytest

from noisyboi import from_carla


def test_axes():
    np.testing.assert_allclose(from_carla.vectors([[1, 2, 3]]), [[1, -2, 3]])
    # What the gyroscope says must fit how a point moves, in both kinds of axes.
    turn, point = np.array([0.1, 0.2, 0.3]), np.array([5.0, 2.0, 1.0])
    moved = from_carla.vectors(np.cross(turn, point))
    np.testing.assert_allclose(
        np.cross(from_carla.turn_rates(turn), from_carla.vectors(point)), moved
    )
    with pytest.raises(ValueError, match="x, y and z"):
        from_carla.vectors([1, 2])


def test_image_and_depth():
    pixels = np.arange(8, dtype=np.uint8).reshape(1, 2, 4)
    assert from_carla.image(pixels)[0].tolist() == [[2, 1, 0], [6, 5, 4]]
    steps = round(12.5 / 1000 * (256**3 - 1))
    colors = [[[steps % 256, steps // 256 % 256, steps // 65536], [255, 255, 255]]]
    metres = from_carla.depth(np.array(colors, dtype=np.uint8))
    np.testing.assert_allclose(metres, [[12.5, np.inf]], atol=1e-4)
    with pytest.raises(ValueError, match="uint8"):
        from_carla.depth(np.zeros((2, 2)))


def test_focal_and_incidence():
    assert from_carla.focal(960, 90) == pytest.approx(480)
    np.testing.assert_allclose(from_carla.incidence([1, -0.5, 0]), np.radians([0, 60, 90]))
