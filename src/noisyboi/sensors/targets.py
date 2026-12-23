"""Describe a scene to a radar: where waves come back from, and what mirrors them."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class Wall:
    """An upright flat surface that mirrors radar waves, such as a guardrail or a house front.

    ``start`` and ``end`` are its ends in the plane of the road (x, y), in m from the radar.
    ``mirrored`` is the share of the power that it sends on. Walls stand still.
    """

    start: Sequence[float]
    end: Sequence[float]
    mirrored: float = 0.3

    def __post_init__(self):
        if not 0 <= self.mirrored <= 1:
            raise ValueError("mirrored must be between 0 and 1")
        if len(self.start) != 2 or len(self.end) != 2 or np.allclose(self.start, self.end):
            raise ValueError("A wall needs a start and an end (x, y) that differ")

    @property
    def _normal(self) -> np.ndarray:
        along = np.subtract(self.end, self.start)
        return np.array([-along[1], along[0], 0]) / math.hypot(*along)

    def mirror(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The mirror image of each point, and whether the radar sees it in this wall."""
        normal, start = self._normal, np.array([*self.start, 0.0])
        behind = (points - start) @ normal  # signed distances from the wall
        radar = -start @ normal
        image = points - 2 * behind[:, None] * normal
        same_side = behind * radar > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            share = radar / (radar + behind)  # how far along the way the wall is hit
            hit = share[:, None] * image
        along = np.array([*np.subtract(self.end, self.start), 0.0])
        place = (hit - start) @ along / (along @ along)
        return image, same_side & (place >= 0) & (place <= 1)

    def mirror_direction(self, vectors: np.ndarray) -> np.ndarray:
        """Velocities as they look in the mirror."""
        return vectors - 2 * (vectors @ self._normal)[:, None] * self._normal


class Scatterers(NamedTuple):
    """Places that send waves back, for ``Radar.apply``."""

    points: np.ndarray  # (n, 3) m
    rcs: np.ndarray  # (n,) dBsm
    velocities: np.ndarray  # (n, 3) m/s
    box: np.ndarray  # (n,) row of the box that each one belongs to


# Typical radar cross-section in dBsm of a whole object, from published measurements. See
# docs/radar.md.
_KINDS = {
    "car": 20.0,
    "truck": 25.0,
    "bus": 25.0,
    "motorcycle": 7.0,
    "bicycle": 7.0,
    "pedestrian": 0.0,
    "drone": -18.0,
}


def box_echoes(
    centers: ArrayLike,
    sizes: ArrayLike,
    yaws: ArrayLike,
    kinds: Sequence[str] | str,
    velocities: ArrayLike | None = None,
    ids: ArrayLike | None = None,
    spread: float = 7.0,
    spacing: float = 0.2,
    flash: float = 10.0,
    flash_width: float = math.radians(10),
) -> Scatterers:
    """Turn the boxes around objects into places that send waves back.

    ``centers`` and ``sizes`` (length, width, height) have shape (n, 3), in m along the sensor's
    axes, and ``yaws`` are the headings in rad. ``kinds`` are names out of "car", "truck", "bus",
    "motorcycle", "bicycle", "pedestrian" and "drone", or numbers in dBsm for the whole object.
    ``velocities`` has shape (n, 3).

    Objects of one kind differ by ``spread`` (sigma, in dB). ``ids`` are whole numbers that
    tell the objects apart, so that each stays the same in every scan. Without them, the order does.

    The waves come from the sides that face the radar, ``spacing`` apart, and most from a side
    that faces it squarely: such a side is ``flash`` times stronger, which falls to a third at
    ``flash_width`` in rad from there. Leave out objects that are hidden behind others.
    """
    centers, sizes = np.atleast_2d(centers).astype(float), np.atleast_2d(sizes).astype(float)
    n = len(centers)
    yaws = np.broadcast_to(np.asarray(yaws, dtype=float), (n,))
    speeds = np.zeros((n, 3)) if velocities is None else np.atleast_2d(velocities).astype(float)
    if centers.shape != (n, 3) or sizes.shape != (n, 3) or speeds.shape != (n, 3):
        raise ValueError("centers, sizes and velocities must have the same shape (n, 3)")
    kinds = [kinds] * n if isinstance(kinds, str) or np.ndim(kinds) == 0 else list(kinds)
    if len(kinds) != n:
        raise ValueError(f"kinds must hold {n} names or numbers")
    if unknown := {k for k in kinds if isinstance(k, str)} - _KINDS.keys():
        raise ValueError(f"Unknown kinds {sorted(unknown)}; choose from {list(_KINDS)}")
    ids = np.arange(n) if ids is None else np.asarray(ids)
    if ids.shape != (n,) or np.any(ids < 0) or np.any(ids != ids.astype(int)):
        raise ValueError(f"ids must hold {n} whole numbers from 0")
    parts = []
    for i in range(n):
        whole = _KINDS[kinds[i]] if isinstance(kinds[i], str) else float(kinds[i])
        whole += spread * np.random.default_rng(int(ids[i])).standard_normal()
        places, weight = _outline(centers[i], sizes[i], yaws[i], spacing, flash, flash_width)
        level = whole + 10 * np.log10(np.maximum(weight, 1e-9))
        m = len(places)
        parts.append((places, level, np.tile(speeds[i], (m, 1)), np.full(m, i)))
    if not parts:
        return Scatterers(np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3)), np.zeros(0, int))
    return Scatterers(*(np.concatenate(p) for p in zip(*parts, strict=True)))


def _outline(
    center: np.ndarray,
    size: np.ndarray,
    yaw: float,
    spacing: float,
    flash: float,
    flash_width: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Places on the sides of a box that face the radar, and the share of the power of each."""
    ahead = np.array([math.cos(yaw), math.sin(yaw), 0])
    left = np.array([-ahead[1], ahead[0], 0])
    places, weights = [], []
    for normal, along, half, width in (
        (ahead, left, size[0] / 2, size[1]),
        (-ahead, left, size[0] / 2, size[1]),
        (left, ahead, size[1] / 2, size[0]),
        (-left, ahead, size[1] / 2, size[0]),
    ):
        middle = center + half * normal
        facing = -normal @ middle / np.linalg.norm(middle)
        if facing <= 0:
            continue
        columns = max(math.ceil(width / spacing), 1)
        rows = max(math.ceil(size[2] / (3 * spacing)), 1)
        a, b = np.meshgrid(
            width * ((np.arange(columns) + 0.5) / columns - 0.5),
            size[2] * ((np.arange(rows) + 0.5) / rows - 0.5),
        )
        spots = middle + a.reshape(-1, 1) * along + b.reshape(-1, 1) * np.array([0, 0, 1])
        # A flat side flashes where it faces the radar, and a slanted one sends most waves away.
        toward = np.clip(-spots @ normal / np.linalg.norm(spots, axis=1), 0, 1)
        shine = toward + flash * np.exp(-((np.arccos(toward) / flash_width) ** 2))
        places.append(spots)
        weights.append(width * shine / len(spots))
    if not places:  # the radar is inside the box
        return center[None], np.ones(1)
    places, weights = np.vstack(places), np.concatenate(weights)
    return places, weights / (size[0] * size[1]) ** 0.5


# Radar cross-section of a square metre of surface: rough part, flash when seen head-on, and the
# power of the cosine with which the rough part fades at a slant.
_SURFACES = {
    "metal": (12.0, 35.0, 2),
    "building": (12.0, 28.0, 2),
    "road": (-20.0, 0.0, 1),
    "vegetation": (12.0, 12.0, 2),
    "person": (0.0, 0.0, 2),
}


def surface_rcs(
    points: ArrayLike,
    incidence: ArrayLike,
    beam: float,
    surface: ArrayLike | str = "building",
    surfaces: Mapping[str, tuple[float, float, float]] | None = None,
    flash_width: float = math.radians(3),
) -> np.ndarray:
    """Radar cross-section in dBsm of each point of a clean cloud from cast rays.

    ``incidence`` is the angle between ray and surface normal in rad. ``beam`` is the solid angle
    that each ray stands for, in steradian: the product of the angles between rays, up and
    sideways. ``surface`` is a name for all or for each point, out of "metal", "building",
    "road", "vegetation" and "person".

    ``surfaces`` adds or replaces names, each with three numbers for a square metre: dBsm of the
    rough part, dBsm of the flash when seen head-on, and the power of the cosine with which the
    rough part fades at a slant. The flash falls to a third at ``flash_width`` in rad.
    """
    known = {**_SURFACES, **(surfaces or {})}
    points, slant = np.asarray(points, dtype=float), np.asarray(incidence, dtype=float)
    names = np.broadcast_to(np.asarray(surface), slant.shape)
    if unknown := set(np.unique(names)) - known.keys():
        raise ValueError(f"Unknown surfaces {sorted(unknown)}; choose from {list(known)}")
    rough, flash, power = (np.zeros(slant.shape) for _ in range(3))
    for name, (a, b, c) in known.items():
        rough[names == name], flash[names == name], power[names == name] = a, b, c
    facing = np.maximum(np.cos(slant), 0.02)
    area = np.sum(points**2, axis=1) * beam / facing
    level = 10 ** (rough / 10) * facing**power
    level = level + 10 ** (flash / 10) * np.exp(-((slant / flash_width) ** 2))
    return 10 * np.log10(level * area)
