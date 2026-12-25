"""What LiDAR and radar scans share: what a stage may know, the surroundings and the timing."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from .environment import Environment
from .random import stream
from .stage import Context

if TYPE_CHECKING:
    from ..errors.system import Transport

_LONG_ENOUGH = 1.0  # s


@dataclass(frozen=True)
class ScanContext(Context):
    """Context with one row per laser pulse. ``t`` counts from when the sensor was switched on.

    ``rng`` repeats in every scan that has the same seed, so use it for what belongs to the
    device, such as the offset of each laser. Use ``point_rng()`` for noise that is new each time.
    """

    key: int  # differs between scans
    direction: np.ndarray  # (n, 3) unit vector along each beam
    distance: np.ndarray  # (n,) true range in m, NaN where the beam hits nothing
    reflectivity: np.ndarray  # (n,) of the surface, 1 is perfect white, above 1 a reflector
    incidence: np.ndarray  # (n,) angle between beam and surface normal, rad, NaN if unknown
    ring: np.ndarray  # (n,) number of the laser
    since_start: np.ndarray  # (n,) time since the start of this scan, s
    velocity: np.ndarray  # (3,) of the sensor along its own axes, m/s
    turn_rate: np.ndarray  # (3,) of the sensor, rad/s
    moving: bool  # whether velocity or turn_rate was passed in
    rated_signal: float  # reflectivity / range^2 of the weakest return that is detected
    signal: np.ndarray  # (n,) strength of the final return, 1 is the weakest detected
    hit: np.ndarray  # (n,) False where the return isn't from the true surface
    surface_velocity: np.ndarray | float = 0.0  # (n, 3) over the ground, sensor axes, m/s

    @property
    def elapsed(self) -> np.ndarray:
        return self.t

    @property
    def passing_speed(self) -> np.ndarray:
        """Speed in m/s at which something that stands still moves away from the sensor."""
        return -self.direction @ self.velocity

    @property
    def air_speed(self) -> np.ndarray:
        """The same for something that drifts with the wind, such as fog."""
        return self.passing_speed + np.sum(self.direction * self.env["wind"], axis=1)

    def point_rng(self) -> np.random.Generator:
        """A generator that differs between scans. Call it once per stage, after any ``rng``."""
        return np.random.default_rng([int(self.rng.integers(2**63)), self.key])

    @cached_property
    def along_scan(self) -> np.ndarray:
        """Indices that put the points of each laser next to each other, in scan order."""
        azimuth = np.arctan2(self.direction[:, 1], self.direction[:, 0])
        return np.lexsort((azimuth, self.since_start, self.t - self.since_start, self.ring))


def surroundings(
    env: Environment, t: np.ndarray, seed: int, rate: float | None = None
) -> dict[str, np.ndarray]:
    """Every Environment quantity at the time of each point.

    It covers at least ``_LONG_ENOUGH``, as shaking needs time for its slowest movements. A radar
    or flash LiDAR measures all points at once, and most scans are shorter than one wave.
    """
    first, last = t.min(initial=np.inf), t.max(initial=-np.inf)
    if not len(t):
        first = last = 0.0
    rate = rate or 4000.0  # fast enough for the motors of a drone
    needed = math.ceil((last - first) * rate) + 2
    grid = first + np.arange(max(needed, math.ceil(_LONG_ENOUGH * rate))) / rate
    sampled = dict(env.sample(grid, seed))
    turn = sampled["angular_vibration"]
    if first == last:  # nothing moves within the scan, so compare with the average around it
        turn, needed = turn - turn.mean(axis=0), len(grid)
    angle = np.cumsum(turn, axis=0) / rate
    sampled["shake_angle"] = angle - angle[:needed].mean(axis=0)
    place = np.clip((t - first) * rate, 0, len(grid) - 1)
    before = np.minimum(place.astype(int), len(grid) - 2)
    after = place - before
    out = {}
    for name, x in sampled.items():
        share = after.reshape(-1, *[1] * (x.ndim - 1))
        here, later = x[before], x[before + 1]
        with np.errstate(invalid="ignore"):
            between = here * (1 - share) + later * share
        # Infinity, such as a visibility without fog, has nothing in between: 0 * inf is NaN.
        out[name] = np.where((share == 0) | (here == later), here, between)
    return out


def send(
    transport: Transport,
    t: np.ndarray,
    since_start: np.ndarray,
    packet_time: float,
    key: int,
    seed: int,
    lost: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Timestamps, arrival times and which points arrived, packet by packet.

    ``lost`` says whether the packet before these was lost, if that is known.
    """
    packet = t - since_start
    if packet_time:
        packet = packet + (np.floor(since_start / packet_time) + 1) * packet_time
    elif len(t):
        packet = np.full(len(t), t.max())
    ends, index = np.unique(packet, return_inverse=True)
    if not len(ends):
        return t, t, np.ones(0, dtype=bool)
    transport = transport.draw(stream(seed, "clock"))
    # The clock has been drifting since the sensor was switched on.
    offset = transport.clock_offset + transport.clock_drift * ends[0]
    transport = replace(transport, clock_offset=offset)
    rng = stream(seed, "transport", str(key))
    stamps, arrival, delivered = transport.apply(ends, rng, lost=lost)
    return t + (stamps - ends)[index], arrival[index], delivered[index]
