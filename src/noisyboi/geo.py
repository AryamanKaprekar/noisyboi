"""Conversion between latitude, longitude and height and local metres, on the WGS 84 ellipsoid."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

_A = 6378137.0  # equatorial radius, m
_F = 1 / 298.257223563  # flattening
_E2 = _F * (2 - _F)


def geodetic_to_enu(points: ArrayLike, origin: ArrayLike) -> np.ndarray:
    """Metres east, north and up of ``origin``.

    Both are latitude and longitude in degrees and height above the ellipsoid in m. ``points``
    has shape (n, 3).
    """
    origin = np.asarray(origin, dtype=float)
    offset = _to_ecef(np.asarray(points, dtype=float)) - _to_ecef(origin)
    return offset @ _enu_axes(origin).T


def enu_to_geodetic(enu: ArrayLike, origin: ArrayLike) -> np.ndarray:
    """The inverse of ``geodetic_to_enu``. NaN rows stay NaN."""
    origin = np.asarray(origin, dtype=float)
    x, y, z = (np.asarray(enu, dtype=float) @ _enu_axes(origin) + _to_ecef(origin)).T
    across = np.hypot(x, y)
    latitude = np.arctan2(z, across * (1 - _E2))
    for _ in range(5):  # each pass shrinks the error over a hundredfold
        normal = _A / np.sqrt(1 - _E2 * np.sin(latitude) ** 2)
        latitude = np.arctan2(z + _E2 * normal * np.sin(latitude), across)
    sin, cos = np.sin(latitude), np.cos(latitude)
    height = across * cos + z * sin - _A * np.sqrt(1 - _E2 * sin**2)
    return np.column_stack([np.degrees(latitude), np.degrees(np.arctan2(y, x)), height])


def _to_ecef(point: np.ndarray) -> np.ndarray:
    latitude, longitude = np.radians(point[..., 0]), np.radians(point[..., 1])
    height = point[..., 2]
    normal = _A / np.sqrt(1 - _E2 * np.sin(latitude) ** 2)
    across = (normal + height) * np.cos(latitude)
    return np.stack(
        [
            across * np.cos(longitude),
            across * np.sin(longitude),
            (normal * (1 - _E2) + height) * np.sin(latitude),
        ],
        axis=-1,
    )


def _enu_axes(origin: np.ndarray) -> np.ndarray:
    """East, north and up at the origin, as rows in Earth-centred coordinates."""
    latitude, longitude = np.radians(origin[:2])
    sin, cos = np.sin(latitude), np.cos(latitude)
    east = [-np.sin(longitude), np.cos(longitude), 0]
    north = [-sin * np.cos(longitude), -sin * np.sin(longitude), cos]
    up = [cos * np.cos(longitude), cos * np.sin(longitude), sin]
    return np.array([east, north, up])
