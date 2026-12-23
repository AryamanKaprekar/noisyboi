"""From the readings of a sensor with color filters to an image, and back."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve

BAYER = ("RGGB", "BGGR", "GRBG", "GBRG")

# Malvar, He and Cutler (2004), "High-quality linear interpolation for demosaicing of
# Bayer-patterned color images": one color from its neighbors, corrected with the color at hand.
_GREEN = np.array(
    [[0, 0, -1, 0, 0], [0, 0, 2, 0, 0], [-1, 2, 4, 2, -1], [0, 0, 2, 0, 0], [0, 0, -1, 0, 0]]
)
_ACROSS = np.array(  # red or blue at a green pixel, with its neighbors left and right
    [
        [0, 0, 0.5, 0, 0],
        [0, -1, 0, -1, 0],
        [-1, 4, 5, 4, -1],
        [0, -1, 0, -1, 0],
        [0, 0, 0.5, 0, 0],
    ]
)
_DIAGONAL = np.array(  # red at a blue pixel, or the other way around
    [
        [0, 0, -1.5, 0, 0],
        [0, 2, 0, 2, 0],
        [-1.5, 0, 6, 0, -1.5],
        [0, 2, 0, 2, 0],
        [0, 0, -1.5, 0, 0],
    ]
)


def to_linear(image: np.ndarray) -> np.ndarray:
    """Undo the sRGB curve that images are stored with. Values are 0 to 1."""
    x = np.asarray(image, dtype=np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def to_srgb(x: np.ndarray) -> np.ndarray:
    """The sRGB curve, for linear values that are clipped to 0 to 1."""
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055).astype(np.float32)


def filters(bayer: str, shape: tuple[int, int]) -> np.ndarray:
    """Which color each pixel sees: 0 red, 1 green, 2 blue."""
    tile = np.array(["RGB".index(c) for c in bayer]).reshape(2, 2)
    return np.tile(tile, (shape[0] // 2 + 1, shape[1] // 2 + 1))[: shape[0], : shape[1]]


def mosaic(x: np.ndarray, bayer: str) -> np.ndarray:
    """Keep only the color that each pixel sees, as (h, w, 1)."""
    return np.take_along_axis(x, filters(bayer, x.shape[:2])[..., None], axis=2)


def demosaic(raw: np.ndarray, bayer: str) -> np.ndarray:
    """Work out the two missing colors of each pixel, from (h, w, 1) to (h, w, 3)."""
    raw = raw[..., 0]
    seen = filters(bayer, raw.shape)
    green, across, down, diagonal = (
        convolve(raw, (k / 8).astype(np.float32), mode="mirror")
        for k in (_GREEN, _ACROSS, _ACROSS.T, _DIAGONAL)
    )
    red_row = (seen == 0).any(axis=1)[:, None]  # green pixels here have red beside them
    out = np.empty((*raw.shape, 3), dtype=np.float32)
    out[..., 1] = np.where(seen == 1, raw, green)
    out[..., 0] = np.select([seen == 0, seen == 2, red_row], [raw, diagonal, across], down)
    out[..., 2] = np.select([seen == 2, seen == 0, red_row], [raw, diagonal, down], across)
    return out
