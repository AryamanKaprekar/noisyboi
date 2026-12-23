"""What a beam reaches through glass, or by way of a mirror, water or polished metal."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class Surfaces:
    """A further surface along each beam, for ``LiDAR.apply(behind=...)``. One row per beam.

    ``distance`` is the whole way from the sensor in m, NaN for beams that reach nothing more.
    ``share`` is how much of the light still gets there and back: the square of what the glass
    lets through or the mirror sends on. ``speed`` is for a LiDAR that measures it.
    """

    distance: ArrayLike
    share: ArrayLike = 1.0
    reflectivity: ArrayLike = 0.3
    incidence: ArrayLike | None = None
    speed: ArrayLike | None = None


class Gloss(NamedTuple):
    """What happens to light on a smooth surface."""

    reflectivity: np.ndarray  # comes straight back, as from a rough surface
    mirrored: np.ndarray  # share sent on like a mirror does
    through: np.ndarray  # share that passes


def glass(
    incidence: ArrayLike,
    dirt: float = 0.02,
    index: float = 1.5,
    sides: int = 2,
    flash: float = 1.0,
    flash_width: float = math.radians(2),
) -> Gloss:
    """How a window splits the light that hits it at an ``incidence`` in rad.

    The shares follow from the refractive ``index`` (Fresnel's equations). ``dirt`` is the
    reflectivity of the dust on it. Close to head-on the glass itself flashes back, with a
    reflectivity of ``flash``, which falls to a third at ``flash_width`` in rad from there. That
    flash and ``dirt`` are assumed.
    """
    incidence = np.asarray(incidence, dtype=float)
    into, inside = np.cos(incidence), np.sqrt(1 - (np.sin(incidence) / index) ** 2)
    across = ((into - index * inside) / (into + index * inside)) ** 2
    along = ((index * into - inside) / (index * into + inside)) ** 2
    mirrored = (across + along) / 2
    if flash_width <= 0:
        raise ValueError("flash_width must be above 0")
    if sides == 2:  # light also bounces between the two sides
        mirrored = 2 * mirrored / (1 + mirrored)
    shine = flash * np.exp(-((incidence / flash_width) ** 2))
    return Gloss(dirt + shine, mirrored, 1 - mirrored)


def water(incidence: ArrayLike, flash: float = 1.0, flash_width: float = math.radians(2)) -> Gloss:
    """The same for the surface of a puddle or pool. ``through`` is what reaches the ground."""
    return glass(incidence, 0.0, 1.33, 1, flash, flash_width)


def bounce(points: ArrayLike, normals: ArrayLike) -> np.ndarray:
    """Directions in which mirrors at ``points`` send the beams on.

    Cast these from ``points`` in your simulator. Add the distance they travel to that of
    ``points`` for ``Surfaces.distance``.
    """
    points, normals = _checked(points, normals)
    direction = points / np.linalg.norm(points, axis=1, keepdims=True)
    return direction - 2 * np.sum(direction * normals, axis=1, keepdims=True) * normals


def mirror_images(
    points: ArrayLike,
    normals: ArrayLike,
    mirrored: ArrayLike,
    cloud: ArrayLike,
    reflectivity: ArrayLike | None = None,
    within: float = 0.01,
) -> Surfaces:
    """Find what the beams see in flat mirrors, without casting rays.

    ``points`` are where the beams hit, with the ``normals`` there. ``mirrored`` is the share of
    light each point sends on, 0 for ordinary surfaces. The images are looked up in ``cloud``, a
    dense clean cloud seen from the sensor, with its ``reflectivity``. Pass ``points`` itself if
    you have no other, but then only objects that the sensor also sees directly have an image.
    ``within`` is the angle in rad by which a beam may miss a point of the cloud.
    """
    points, normals = _checked(points, normals)
    cloud = np.asarray(cloud, dtype=float)
    share = np.broadcast_to(np.asarray(mirrored, dtype=float), len(points))
    if np.any((share < 0) | (share > 1)):
        raise ValueError("mirrored must be between 0 and 1")
    bright = np.full(len(cloud), 0.3) if reflectivity is None else np.asarray(reflectivity)
    if bright.shape != (len(cloud),):
        raise ValueError(f"reflectivity must have shape ({len(cloud)},), one for each cloud point")
    rows = np.flatnonzero((share > 0) & np.isfinite(points).all(axis=1))
    distance, seen = np.full(len(points), np.nan), np.full(len(points), 0.3)
    chord = 2 * math.sin(within / 2)
    # Points of one flat mirror share a plane, and so one mirror image of the sensor.
    facing = -np.sign(np.sum(normals[rows] * points[rows], axis=1))
    normal = normals[rows] * facing[:, None]
    offset = -np.sum(normal * points[rows], axis=1)
    plane = np.column_stack([np.round(normal / 0.02), np.round(offset / 0.05)])
    _, group = np.unique(plane, axis=0, return_inverse=True)
    for g in range(group.max(initial=-1) + 1):
        members = np.flatnonzero(group == g)
        n = normal[members].mean(axis=0)
        n /= np.linalg.norm(n)
        away = offset[members].mean()
        image = -2 * away * n  # of the sensor
        in_front = np.flatnonzero(cloud @ n + away > 0.02)  # on the sensor's side of the mirror
        if not len(in_front):
            continue
        ray = cloud[in_front] - image
        length = np.linalg.norm(ray, axis=1)
        aim = points[rows[members]] - image
        aim /= np.linalg.norm(aim, axis=1, keepdims=True)
        miss, nearest = cKDTree(ray / length[:, None]).query(aim, distance_upper_bound=chord)
        found = np.isfinite(miss)
        distance[rows[members[found]]] = length[nearest[found]]
        seen[rows[members[found]]] = bright[in_front[nearest[found]]]
    return Surfaces(distance, share**2, seen)


def _checked(points: ArrayLike, normals: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    points, normals = np.asarray(points, dtype=float), np.asarray(normals, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or normals.shape != points.shape:
        raise ValueError("points and normals must both have shape (n, 3)")
    with np.errstate(invalid="ignore"):
        return points, normals / np.linalg.norm(normals, axis=1, keepdims=True)
