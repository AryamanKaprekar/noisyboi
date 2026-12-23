"""Where a LiDAR points its beams, and when. This gives each model's cloud its own look."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    from .lidar import LiDAR


@dataclass(frozen=True)
class Beams:
    """Laser pulses, in the order they are sent."""

    t: np.ndarray  # (n,) s
    directions: np.ndarray  # (n, 3) unit vectors, along the sensor's axes
    ring: np.ndarray  # (n,) number of the laser

    def __len__(self) -> int:
        return len(self.t)

    def sample(self, cloud: ArrayLike, within: float = 0.005) -> tuple[np.ndarray, np.ndarray]:
        """Pick the point of a dense clean cloud that each beam comes closest to.

        ``cloud`` has shape (m, 3), as seen from the sensor. Returns the points and their row in
        ``cloud``, for looking up labels. Where no point is ``within`` this angle (rad) of the
        beam, the point is NaN and the row -1.
        """
        cloud = np.asarray(cloud, dtype=float)
        distance = np.linalg.norm(cloud, axis=1)
        usable = np.flatnonzero(np.isfinite(distance) & (distance > 0))
        points, row = np.full((len(self), 3), np.nan), np.full(len(self), -1)
        if len(usable):
            tree = cKDTree(cloud[usable] / distance[usable, None])
            chord = 2 * math.sin(within / 2)
            away, nearest = tree.query(self.directions, distance_upper_bound=chord)
            found = np.isfinite(away)
            row[found] = usable[nearest[found]]
            points[found] = cloud[row[found]]
        return points, row


class Pattern(ABC):
    """How a LiDAR scans. Subclass it to describe your own, and pass it to ``load(custom=...)``."""

    units: ClassVar[Mapping[str, str]] = {}

    @abstractmethod
    def beams(self, lidar: LiDAR, start: float, duration: float) -> Beams:
        """All beams sent from ``start`` for ``duration`` seconds."""

    def rings(self, elevation: np.ndarray) -> np.ndarray:
        """Which laser sent a beam, judging by its elevation."""
        return rings_by_elevation(elevation)

    def since_start(self, lidar: LiDAR, direction: np.ndarray) -> np.ndarray | None:
        """Time from the start of a scan to each beam, or None if the direction doesn't tell."""
        return None


@dataclass(frozen=True)
class Rings(Pattern):
    """Lasers stacked in a spinning unit. Each draws a ring, so the cloud has even lines.

    ``elevations`` lists the lasers in the order in which they fire, ``laser_time`` apart. All of
    them fire once every ``firing_time``. ``width`` is the angle covered in each turn.
    """

    units = {"elevations": "rad", "firing_time": "s", "laser_time": "s", "width": "rad"}
    elevations: ArrayLike
    firing_time: float
    laser_time: float = 0.0
    width: float = 2 * math.pi

    def __post_init__(self):
        if self.firing_time <= 0 or not 0 <= self.laser_time * self.lasers <= self.firing_time:
            raise ValueError("firing_time must be above 0 and leave time for every laser")

    @property
    def lasers(self) -> int:
        return len(np.atleast_1d(self.elevations))

    def beams(self, lidar: LiDAR, start: float, duration: float) -> Beams:
        first = math.ceil(start / self.firing_time - 1e-6)
        last = math.ceil((start + duration) / self.firing_time - 1e-6)
        ring = np.tile(np.arange(self.lasers), last - first)
        firing = np.repeat(np.arange(first, last), self.lasers)
        t = firing * self.firing_time + ring * self.laser_time
        turned = 2 * np.pi * ((t * lidar.rotation_rate + 1e-9) % 1)
        seen = turned <= self.width + 1e-6
        t, ring, turned = t[seen], ring[seen], turned[seen]
        azimuth = lidar.start + (-turned if lidar.clockwise else turned)
        return Beams(t, _direction(azimuth, np.atleast_1d(self.elevations)[ring]), ring)

    def rings(self, elevation: np.ndarray) -> np.ndarray:
        return _nearest(np.atleast_1d(self.elevations), elevation)

    def since_start(self, lidar: LiDAR, direction: np.ndarray) -> np.ndarray:
        return _turn_time(lidar, direction)


@dataclass(frozen=True)
class Mirror(Pattern):
    """One laser on a fast mirror, which draws arcs over the top while the unit slowly turns.

    The mirror turns ``mirror_rate`` times a second. Unless that is a whole multiple of
    ``rotation_rate``, each turn draws its arcs in new places, so the cloud fills in over time.
    An arc passes through the zenith and covers ``arc``, with points ``step`` apart. The laser
    doesn't wait for the mirror, so each arc starts up to one ``step`` later than the mirror does.
    """

    units = {"mirror_rate": "Hz", "arc": "rad", "step": "rad"}
    mirror_rate: float
    arc: float
    step: float

    def __post_init__(self):
        if self.mirror_rate <= 0 or not 0 < self.step < self.arc <= 2 * math.pi:
            raise ValueError("mirror_rate must be above 0, and arc above step and up to 360 deg")

    def beams(self, lidar: LiDAR, start: float, duration: float) -> Beams:
        n = round(self.arc / self.step)
        first = math.floor(start * self.mirror_rate)
        last = math.ceil((start + duration) * self.mirror_rate)
        turn = np.repeat(np.arange(first, last), n)
        golden = (math.sqrt(5) - 1) / 2  # spreads the starts evenly
        along = (np.tile(np.arange(n), last - first) + turn * golden % 1) * self.step
        t = (turn + along / (2 * np.pi)) / self.mirror_rate
        kept = (t >= start - 1e-9) & (t < start + duration - 1e-9)
        t, along = t[kept], along[kept]
        height = along + (np.pi - self.arc) / 2  # 0 at one horizon, pi at the other
        turned = 2 * np.pi * (t * lidar.rotation_rate % 1)
        azimuth = lidar.start + (-turned if lidar.clockwise else turned)
        return Beams(t, _direction(azimuth, height), np.zeros(len(t), dtype=int))

    def rings(self, elevation: np.ndarray) -> np.ndarray:
        return np.zeros(len(elevation), dtype=int)


@dataclass(frozen=True)
class Grid(Pattern):
    """Rows and columns of beams facing forward, without spinning.

    A new scan starts every ``frame_time``. Its rows follow each other from top to bottom over
    ``scan_time``, which is 0 for a flash LiDAR that sends them all at once.
    """

    units = {
        "rows": "1",
        "columns": "1",
        "height": "rad",
        "width": "rad",
        "frame_time": "s",
        "scan_time": "s",
    }
    rows: int
    columns: int
    height: float
    width: float
    frame_time: float
    scan_time: float = 0.0

    def __post_init__(self):
        if min(self.rows, self.columns, self.frame_time) <= 0:
            raise ValueError("rows, columns and frame_time must be above 0")
        if not 0 <= self.scan_time <= self.frame_time:
            raise ValueError("scan_time cannot be longer than frame_time")

    @property
    def elevations(self) -> np.ndarray:
        return self.height * (0.5 - (np.arange(int(self.rows)) + 0.5) / self.rows)

    def beams(self, lidar: LiDAR, start: float, duration: float) -> Beams:
        rows, columns = int(self.rows), int(self.columns)
        first = math.ceil(start / self.frame_time - 1e-6)
        last = math.ceil((start + duration) / self.frame_time - 1e-6)
        frame, row, column = (
            x.ravel()
            for x in np.meshgrid(
                np.arange(first, last), np.arange(rows), np.arange(columns), indexing="ij"
            )
        )
        t = frame * self.frame_time + (row + column / columns) / rows * self.scan_time
        azimuth = self.width * (0.5 - (column + 0.5) / columns)
        return Beams(t, _direction(azimuth, self.elevations[row]), row)

    def rings(self, elevation: np.ndarray) -> np.ndarray:
        return _nearest(self.elevations, elevation)

    def since_start(self, lidar: LiDAR, direction: np.ndarray) -> np.ndarray:
        across = (
            0.5 - np.arctan2(direction[:, 1], direction[:, 0]) / self.width - 0.5 / self.columns
        )
        row = self.rings(np.arcsin(np.clip(direction[:, 2], -1, 1)))
        return (row + np.clip(across, 0, 1)) / self.rows * self.scan_time


def rings_by_elevation(elevation: np.ndarray) -> np.ndarray:
    """A number for every 0.2 degrees, for when the lasers are not known."""
    return np.round((elevation + np.pi / 2) / math.radians(0.2)).astype(int)


def _direction(azimuth: np.ndarray, elevation: np.ndarray) -> np.ndarray:
    flat = np.cos(elevation)
    return np.column_stack([flat * np.cos(azimuth), flat * np.sin(azimuth), np.sin(elevation)])


def _nearest(known: np.ndarray, elevation: np.ndarray) -> np.ndarray:
    order = np.argsort(known)
    between = (known[order][1:] + known[order][:-1]) / 2
    return order[np.searchsorted(between, elevation)]


def _turn_time(lidar: LiDAR, direction: np.ndarray) -> np.ndarray:
    turned = np.arctan2(direction[:, 1], direction[:, 0]) - lidar.start
    turned = (-turned if lidar.clockwise else turned) % (2 * np.pi)
    # Rounding can put the very first beam at the end of the turn.
    turned[turned > 2 * np.pi - 1e-9] = 0
    return turned / (2 * np.pi * lidar.rotation_rate)
