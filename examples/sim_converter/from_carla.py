"""Turn what the CARLA simulator gives into what noisyboi takes.

Copy this file next to your own script. It needs only NumPy, and works on live and on recorded
data. CARLA's axes point forward, right and up, and those of noisyboi forward, left and up. If your
dataset has converted its data already, don't do it again.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike


def vectors(x: ArrayLike) -> np.ndarray:
    """Points, velocities or accelerations, with shape (..., 3): right becomes left.

    Positions in CARLA's world become east, north and up. The accelerometer includes gravity
    already, as noisyboi wants it.
    """
    return _three(x) * [1.0, -1.0, 1.0]


def turn_rates(x: ArrayLike) -> np.ndarray:
    """Turning rates of the gyroscope, with shape (..., 3), in the unit that you pass in.

    CARLA's gyroscope gives rad/s, but ``get_angular_velocity`` of an actor gives degrees/s along
    the axes of the world.
    """
    return _three(x) * [-1.0, 1.0, -1.0]


def image(pixels: ArrayLike) -> np.ndarray:
    """The colors of a live image, (h, w, 4) with blue first, as (h, w, 3) with red first.

    Files that you open with Pillow are in this order already.
    """
    pixels = np.asarray(pixels)
    if pixels.ndim != 3 or pixels.shape[2] != 4:
        raise ValueError(f"pixels must have shape (h, w, 4), got {pixels.shape}")
    return pixels[..., 2::-1]


def depth(pixels: ArrayLike) -> np.ndarray:
    """Metres along the view from a depth image with red first, (h, w, 3). The sky is infinite.

    Pass the raw image, not one that was converted to gray.
    """
    pixels = np.asarray(pixels)
    if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint8:
        raise ValueError("pixels must be uint8 with shape (h, w, 3) and red first")
    steps = pixels.astype(np.int64) @ [1, 256, 65536]
    metres = 1000 * steps / (256**3 - 1)
    return np.where(metres > 999, np.inf, np.maximum(metres, 1e-3))


def focal(width: int, fov: float) -> float:
    """Focal length in pixels of an image ``width`` wide. ``fov`` is its attribute, in degrees."""
    if width <= 0 or not 0 < fov < 180:
        raise ValueError("width must be above 0, and fov between 0 and 180 degrees")
    return width / (2 * math.tan(math.radians(fov) / 2))


def incidence(cosine: ArrayLike) -> np.ndarray:
    """The angle in rad that ``LiDAR.apply`` takes, from the cosine of the semantic LiDAR."""
    return np.arccos(np.clip(np.abs(np.asarray(cosine, dtype=float)), 0, 1))


def _three(x: ArrayLike) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if not x.shape or x.shape[-1] != 3:
        raise ValueError(f"The last axis must hold x, y and z, got shape {x.shape}")
    return x
