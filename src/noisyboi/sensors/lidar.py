"""LiDAR of any kind: 2D, 3D or 4D, rotating or multibeam."""

from __future__ import annotations

import math
import warnings
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike

from ..core.environment import Environment
from ..core.random import stream
from ..core.scan import ScanContext, send, surroundings
from ..core.sensor import Channel, ChannelResult, ChannelSpec, Result, Sensor
from ..errors.environment import AngularVibration, ThermalHysteresis, Vibration
from ..errors.gnss import _WanderingError
from ..errors.intrinsic import BiasInstability, RandomWalk, WhiteNoise
from ..errors.lidar import Detection
from ..errors.system import Bandwidth
from .patterns import (
    Beams,
    Grid,
    Mirror,
    Pattern,
    Rings,
    _direction,
    _turn_time,
    rings_by_elevation,
)
from .reflections import Surfaces

# These need evenly spaced samples of one signal, which a scan is not.
_NOT_FOR_SCANS = (
    AngularVibration,
    Bandwidth,
    BiasInstability,
    RandomWalk,
    ThermalHysteresis,
    Vibration,
    WhiteNoise,
    _WanderingError,
)
_TYPICAL_REFLECTIVITY = 0.3  # between asphalt and plants, for when none is passed in


class ScanResult(Result):
    """The noisy scan, with one row for each beam that you passed in, in the same order.

    ``hit`` is False where the point isn't from the surface in ``points``: it is missing, or comes
    from rain, fog, glare, a mirror image or similar. ``second`` is the scan of second returns if
    the LiDAR reports them, with the same rows, and None otherwise. ``lost`` is True if the last
    packet of the scan was lost on its way.
    """

    def __init__(
        self,
        channels: dict[str, ChannelResult],
        hit: np.ndarray,
        second: ScanResult | None = None,
        t: float = -math.inf,
        lost: bool | None = None,
    ):
        super().__init__(channels)
        self.hit = hit
        self.second = second
        self.t, self.lost = t, lost


@dataclass(frozen=True)
class LiDAR(Sensor):
    """Laser scanner. The result has these channels:

    ``points`` in m along the sensor's axes, ``range`` in m, ``angles`` (azimuth and elevation)
    in rad, ``signal`` (1 is the weakest return that is detected), ``intensity`` if you pass the
    reflectivity or it is the fourth dimension, and ``speed`` in m/s away from the sensor if that
    is the fourth dimension.

    The configuration can list errors for each of them, and for ``echo``, which decides what the
    beam returns from. They run in the order ``echo``, ``range``, ``angles``, ``speed``,
    ``intensity``, ``points``.

    ``dimensions`` is 2 for one flat plane of beams, 3 for a point cloud, and 4 for a point cloud
    in which each point also has a ``fourth_dimension``. That is "speed" for FMCW LiDARs, or
    "intensity" for ones such as the Unitree L2, whose makers call that 4D. ``scan`` is "rotating"
    for a unit that spins, however many lasers it has, or
    "multibeam" for one that sends its beams without spinning. ``pattern`` is where the beams go.

    ``returns`` is 1 to report the strongest return of each beam, or 2 for the two strongest. Those
    must be ``return_gap`` apart; closer ones count as one.
    """

    specs = {
        "echo": ChannelSpec(3, "1"),
        "range": ChannelSpec(1, "m"),
        "angles": ChannelSpec(2, "rad"),
        "speed": ChannelSpec(1, "m/s"),
        "intensity": ChannelSpec(1, "1"),
        "points": ChannelSpec(3, "m"),
    }
    units = {
        "dimensions": "1",
        "rotation_rate": "Hz",
        "start": "rad",
        "rated_range": "m",
        "rated_reflectivity": "1",
        "packet_time": "s",
        "returns": "1",
        "return_gap": "m",
    }

    dimensions: int = 3
    fourth_dimension: str | None = None  # speed or intensity
    scan: str = "rotating"
    rotation_rate: float = 0.0  # Hz, only for a rotating one
    clockwise: bool = True  # seen from above
    start: float = math.pi  # azimuth at which a turn starts; backwards by default
    pattern: Pattern | None = None  # Rings, Mirror, Grid or your own
    rated_range: float = 100.0  # how far it sees a surface of rated_reflectivity, head-on
    rated_reflectivity: float = 0.9
    packet_time: float = 0.0  # length of the scan in one packet; 0 sends each scan as one
    returns: int = 1
    return_gap: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        if self.dimensions not in (2, 3, 4):
            raise ValueError(f"dimensions must be 2, 3 or 4, not {self.dimensions:g}")
        if self.scan not in ("rotating", "multibeam"):
            raise ValueError(f"scan must be rotating or multibeam, not {self.scan!r}")
        if self.scan == "rotating" and self.rotation_rate <= 0:
            raise ValueError("A rotating LiDAR needs a rotation_rate above 0")
        if self.scan == "multibeam" and self.rotation_rate:
            raise ValueError("A multibeam LiDAR doesn't spin, so leave out rotation_rate")
        if self.dimensions == 2 and len(np.atleast_1d(getattr(self.pattern, "elevations", 0))) > 1:
            raise ValueError("A 2D LiDAR scans one plane, so give one elevation; or use 3")
        if self.scan == "rotating" and isinstance(self.pattern, Grid):
            raise ValueError("Grid is for a multibeam LiDAR; use Rings or Mirror")
        if self.scan == "multibeam" and isinstance(self.pattern, Rings | Mirror):
            raise ValueError("Rings and Mirror are for a rotating LiDAR; use Grid")
        if self.dimensions == 4 and self.fourth_dimension not in ("speed", "intensity"):
            raise ValueError("With dimensions: 4, set fourth_dimension to speed or intensity")
        if self.dimensions != 4 and self.fourth_dimension is not None:
            raise ValueError("Only a LiDAR with dimensions: 4 has a fourth_dimension")
        if not self.measures_speed and "speed" in self.channels:
            raise ValueError("Only a LiDAR with fourth_dimension: speed measures speed")
        if self.measures_speed and self.scan == "rotating":
            warnings.warn(
                "No LiDAR that spins and measures speed is known, so there is no real one to "
                "compare with",
                stacklevel=2,
            )
        if min(self.rated_range, self.rated_reflectivity) <= 0 or self.packet_time < 0:
            raise ValueError("rated_range and rated_reflectivity must be above 0")
        if self.returns not in (1, 2) or self.return_gap < 0:
            raise ValueError("returns must be 1 or 2, and return_gap not negative")
        for name, channel in self.channels.items():
            if channel.output_rate is not None:
                raise ValueError(f"{name}: a LiDAR has no output_rate; it returns your points")
            for stage in channel.pipeline.stages:
                if isinstance(stage, _NOT_FOR_SCANS):
                    raise ValueError(
                        f"{name}: {stage.name} doesn't work on scans; "
                        "use EchoNoise, LaserOffset, LaserDrift or Shake"
                    )

    @property
    def measures_speed(self) -> bool:
        return self.dimensions == 4 and self.fourth_dimension == "speed"

    def beams(self, t: float = 0.0, duration: float | None = None) -> Beams:
        """Where this LiDAR points its beams from time ``t`` on, and when it sends each one.

        ``duration`` is in seconds, by default that of one scan. Cast these rays in your
        simulator, or pick them out of a dense clean cloud with ``Beams.sample``.
        """
        if self.pattern is None:
            raise ValueError("This LiDAR has no pattern; add Rings, Mirror or Grid to its file")
        if duration is None:
            grid = isinstance(self.pattern, Grid)
            if not grid and not self.rotation_rate:
                raise ValueError("Give a duration, as this LiDAR has no scan of a fixed length")
            duration = self.pattern.frame_time if grid else 1 / self.rotation_rate
        return self.pattern.beams(self, t, duration)

    def apply(
        self,
        t: ArrayLike,
        points: ArrayLike,
        *,
        reflectivity: ArrayLike | None = None,
        incidence: ArrayLike | None = None,
        directions: ArrayLike | None = None,
        speed: ArrayLike | None = None,
        ring: ArrayLike | None = None,
        velocity: ArrayLike | None = None,
        turn_rate: ArrayLike | None = None,
        velocities: ArrayLike | None = None,
        behind: Surfaces | Sequence[Surfaces] = (),
        previous: ScanResult | None = None,
        env: Environment | None = None,
        seed: int | None = None,
    ) -> ScanResult:
        """Turn a clean scan into a noisy one.

        ``t`` is when the scan starts, in seconds since the sensor was switched on, or the time
        of every point. ``points`` has shape (n, 3), in m, with x forward, y left and z up from
        the sensor. Everything else is optional, with one row per point:

        - ``reflectivity`` of the surface: 0 black, 1 white, hundreds for traffic signs
        - ``incidence``: angle between the beam and the surface normal, in rad. If you don't have
          it, ``estimate_incidence`` works it out from the points.
        - ``directions``: where each beam points. With it, ``points`` may be NaN for beams that
          hit nothing, so that rain and glare can show up there.
        - ``speed`` away from the sensor in m/s, if the LiDAR measures it. Without it, everything
          is taken to stand still.
        - ``ring``: number of the laser, from 0. By default the one with the nearest elevation.

        ``velocity`` (m/s) and ``turn_rate`` (rad/s) are the sensor's own motion, along its axes.
        Pass them if all your points were taken at one instant, as in most simulators, to add the
        distortion of a real scan. Pass one scan at a time then. ``velocities`` has shape (n, 3),
        for surfaces that move themselves, such as other cars: their speed over the ground, along
        the same axes. Points on your own vehicle move along with ``velocity``.

        ``behind`` says what else the beams reach, through glass or by way of a mirror. Weaker
        returns lose against stronger ones, unless the LiDAR reports several.

        ``previous`` is the result of the scan before. With it, ``burst`` can go on from one scan
        to the next, which matters most where a packet holds a whole scan.

        Use the same ``seed`` for all scans of one run: the offsets of each laser stay the same,
        and the noise is still new for each ``t``.
        """
        seed = self._seed(seed)
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"points must have shape (n, 3), got {points.shape}")
        n = len(points)
        distance, direction = _split(points, directions)
        moving = any(x is not None for x in (velocity, turn_rate, velocities))
        t, since_start = self._times(t, direction, moving)
        begin = -math.inf if previous is None else previous.t
        if n:
            begin = float(np.min(t - since_start))
            if previous is not None and begin <= previous.t:
                raise ValueError("previous must be an earlier scan")
        if incidence is None and self._needs_incidence and not np.all(np.isnan(distance)):
            warnings.warn(
                "Without incidence, every surface counts as facing the sensor, so slanted ones "
                "such as the road return too much. Pass incidence, or get it from "
                "noisyboi.estimate_incidence(points)",
                stacklevel=2,
            )
        bounce = _column(reflectivity, "reflectivity", n, _TYPICAL_REFLECTIVITY, distance)
        slant = _column(incidence, "incidence", n, np.nan, distance)
        if np.nanmax(slant, initial=0) > np.pi / 2 + 1e-6 or np.nanmin(slant, initial=0) < 0:
            raise ValueError("incidence must be between 0 and pi/2 rad (90 degrees)")
        if np.nanmin(bounce, initial=0) < 0:
            raise ValueError("reflectivity cannot be negative")
        if np.nanmax(bounce, initial=0) > 3000:  # the best sheeting for signs has about 2200
            warnings.warn("reflectivity should be a fraction: 1 is a white surface", stacklevel=2)
        elevation = np.arcsin(np.clip(direction[:, 2], -1, 1))
        tilt = elevation.max(initial=-np.inf) - elevation.min(initial=np.inf)
        if self.dimensions == 2 and tilt > math.radians(1):
            raise ValueError("A 2D LiDAR needs points in one flat plane; set dimensions to 3")
        if speed is not None and not self.measures_speed:
            raise ValueError("Only a LiDAR with fourth_dimension: speed measures speed")

        own_velocity = _vector(velocity, "velocity")
        surface = np.zeros((n, 3))
        if velocities is not None:
            surface = np.asarray(velocities, dtype=float)
            if surface.shape != (n, 3):
                raise ValueError(f"velocities must have shape ({n}, 3), got {surface.shape}")
            if not np.all(np.isfinite(surface[~np.isnan(distance)])):
                raise ValueError("velocities contains NaN or infinity")
            surface = np.nan_to_num(surface)
        rated = self.rated_reflectivity / self.rated_range**2
        with np.errstate(divide="ignore"):
            strength = bounce * np.cos(np.nan_to_num(slant)) / distance**2 / rated
        hits = ~np.isnan(distance)
        key = zlib.crc32(t.tobytes())  # the time tells scans of one run apart
        ctx = ScanContext(
            t=t,
            rate=math.nan,
            clean={},
            env=surroundings(env or Environment(), t, seed + key, self.internal_rate),
            rng=stream(seed, "unused"),
            key=key,
            direction=direction,
            distance=distance,
            reflectivity=np.where(hits, bounce, 0),
            incidence=slant,
            ring=self._rings(ring, elevation, distance),
            since_start=since_start,
            velocity=own_velocity,
            turn_rate=_vector(turn_rate, "turn_rate"),
            moving=moving,
            rated_signal=rated,
            signal=np.where(hits, strength, 0),
            hit=hits,
            surface_velocity=surface,
        )
        behind = [behind] if isinstance(behind, Surfaces) else list(behind)
        away = np.full(n, np.nan)
        if self.measures_speed:
            away = ctx.passing_speed + np.sum(direction * surface, axis=1)
            away = away if speed is None else _column(speed, "speed", n, 0, distance)
            away = np.where(hits, away, 0)

        clean = {}
        clean["echo"] = np.column_stack([distance, ctx.signal, away])
        clean["range"] = distance[:, None]
        clean["angles"] = np.column_stack([np.arctan2(direction[:, 1], direction[:, 0]), elevation])
        if self.measures_speed:
            clean["speed"] = np.where(hits, away, np.nan)[:, None]
        wanted = reflectivity is not None or self.fourth_dimension == "intensity"
        if wanted and "intensity" in self.channels:
            clean["intensity"] = np.where(hits, bounce, np.nan)[:, None]
        clean["points"] = np.where(hits[:, None], points, np.nan)
        ctx = replace(ctx, clean=clean)

        # First, what each beam returns from. The other channels start from the outcome.
        further = [self._further(surface, ctx, away) for surface in behind]
        nothing = np.column_stack([np.full(n, np.nan), np.zeros(n), away * 0])
        echoes = [clean["echo"], *(echo for echo, _ in further)]
        echoes += [nothing] * (int(self.returns) - len(echoes))
        echo, errors = self._run("echo", np.hstack(echoes), ctx, seed)
        if len(echoes) > 1:
            strongest, other = _strongest(echo, self.return_gap)
            echo, errors = strongest, {"echo": strongest - clean["echo"]}
        seen, hit = _source(ctx, echo, further)
        lost = None if previous is None else previous.lost
        link = send(self.transport, t, since_start, self.packet_time, key, seed, lost)
        if n:
            lost = not link[2][np.argmax(t)]
        channels, delivered = self._measure(echo, errors, clean, seen, seed, link)
        if self.returns == 1:
            return ScanResult(channels, hit & delivered, None, begin, lost)

        seen, second_hit = _source(replace(ctx, key=ctx.key + 1), other, further)
        found = {"echo": other, "range": other[:, :1], "angles": clean["angles"]}
        found["points"] = direction * other[:, :1]
        if "speed" in clean:
            found["speed"] = other[:, 2:]
        if "intensity" in clean:
            found["intensity"] = other[:, 1:2] * rated * other[:, :1] ** 2
        errors = {"echo": np.zeros_like(other)}
        channels_2, arrived = self._measure(other, errors, found, seen, seed, link)
        second = ScanResult(channels_2, second_hit & arrived, None, begin, lost)
        return ScanResult(channels, hit & delivered, second, begin, lost)

    def _further(
        self, surface: Surfaces, ctx: ScanContext, away: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The clean echo from a surface behind glass or in a mirror, and its incidence."""
        n = len(ctx.t)
        distance = np.asarray(surface.distance, dtype=float)
        if distance.shape != (n,) or np.any(distance <= 0) or np.isinf(distance).any():
            raise ValueError(f"behind: distance must hold {n} distances above 0, or NaN")
        nearer = distance <= ctx.distance
        if nearer.any():
            raise ValueError("behind: a further surface can't be closer than the one in points")
        share, bounce = (
            _column(np.broadcast_to(x, n), f"behind: {name}", n, 1, distance)
            for x, name in ((surface.share, "share"), (surface.reflectivity, "reflectivity"))
        )
        if np.nanmin(share, initial=0) < 0 or np.nanmax(share, initial=0) > 1:
            raise ValueError("behind: share must be between 0 and 1")
        slant = _column(surface.incidence, "behind: incidence", n, np.nan, distance)
        strength = share * bounce * np.cos(np.nan_to_num(slant)) / distance**2 / ctx.rated_signal
        speed = np.full(n, np.nan)
        if self.measures_speed:
            speed = _column(surface.speed, "behind: speed", n, np.nan, distance)
            speed = ctx.passing_speed if surface.speed is None else speed
        there = ~np.isnan(distance)
        speed = np.where(there, speed, away * 0)
        return np.column_stack([distance, np.where(there, strength, 0), speed]), slant

    def _measure(
        self,
        echo: np.ndarray,
        echo_errors: dict[str, np.ndarray],
        clean: dict[str, np.ndarray],
        ctx: ScanContext,
        seed: int,
        link: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> tuple[dict[str, ChannelResult], np.ndarray]:
        """Read out one return of each beam. ``link`` is what ``send`` returned."""
        t, direction, rated = ctx.t, ctx.direction, ctx.rated_signal
        values = {"signal": echo[:, 1:2]}
        errors = {"signal": {k: e[:, 1:2] for k, e in echo_errors.items()}}
        values["range"], added = self._run("range", echo[:, :1], ctx, seed)
        errors["range"] = _merge({k: e[:, :1] for k, e in echo_errors.items()}, added)
        values["angles"], errors["angles"] = self._run("angles", clean["angles"], ctx, seed)
        if "speed" in clean:
            start = np.where(np.isnan(echo[:, :1]), np.nan, echo[:, 2:])
            values["speed"], added = self._run("speed", start, ctx, seed)
            errors["speed"] = _merge({"echo": start - clean["speed"]}, added)
        if "intensity" in clean:
            # The sensor corrects for distance, but not for weather or slanted surfaces.
            start = echo[:, 1:2] * rated * echo[:, :1] ** 2
            values["intensity"], added = self._run("intensity", start, ctx, seed)
            errors["intensity"] = _merge({"echo": start - clean["intensity"]}, added)
        along = direction * values["range"]
        placed = _direction(*values["angles"].T) * values["range"]
        values["points"], added = self._run("points", placed, ctx, seed)
        errors["points"] = _merge(
            {"range": along - clean["points"], "angles": placed - along}, added
        )

        clean = {**clean, "signal": clean["echo"][:, 1:2]}
        stamps, arrival, delivered = link
        delivered = delivered & ~np.isnan(values["points"]).any(axis=1)
        channels = {}
        for name in ("points", "range", "angles", "signal", "intensity", "speed"):
            if name in values:
                channels[name] = ChannelResult(
                    t=stamps,
                    values=np.where(delivered[:, None], values[name], np.nan),
                    t_true=t,
                    t_arrival=arrival,
                    delivered=delivered,
                    clean=clean[name],
                    errors=errors[name],
                )
        return channels, delivered

    def _run(self, name: str, x: np.ndarray, ctx: ScanContext, seed: int):
        pipeline = self.channels.get(name, Channel()).pipeline
        return pipeline.run(x, ctx, np.arange(len(x)), seed, name)

    def _times(
        self, t: ArrayLike, direction: np.ndarray, moving: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """The time of each point, and how long after the start of its scan it is."""
        t, n = np.asarray(t, dtype=float), len(direction)
        if not np.all(np.isfinite(t)):
            raise ValueError("t must be finite, in seconds")
        if t.ndim == 0:
            since_start = np.zeros(n)
            if self.pattern is not None:
                known = self.pattern.since_start(self, direction)
                if known is None and moving:
                    raise ValueError(
                        "The direction of a beam doesn't tell its time in this pattern, so pass "
                        "the t of every point, from beams()"
                    )
                since_start = since_start if known is None else known
            elif self.scan == "rotating":
                since_start = _turn_time(self, direction)
            return t + since_start, since_start
        if t.shape != (n,):
            raise ValueError(f"t must be one number or have shape ({n},), got {t.shape}")
        since_start = t - t.min(initial=np.inf)
        if moving and self.scan == "rotating" and not isinstance(self.pattern, Mirror):
            if since_start.max(initial=0) > 1.5 / self.rotation_rate:
                raise ValueError("Pass one scan at a time when you give velocity or turn_rate")
        return t, since_start

    @property
    def _needs_incidence(self) -> bool:
        stages = self.channels.get("echo", Channel()).pipeline.stages
        return any(isinstance(stage, Detection) for stage in stages)

    def _rings(
        self, ring: ArrayLike | None, elevation: np.ndarray, distance: np.ndarray
    ) -> np.ndarray:
        if ring is not None:
            ring = np.asarray(ring)
            if ring.shape != elevation.shape or np.any(ring < 0) or np.any(ring != ring.round()):
                raise ValueError(f"ring must hold {len(elevation)} whole numbers from 0")
            return ring.astype(int)
        if self.pattern is None:
            return rings_by_elevation(elevation)
        ring = self.pattern.rings(elevation)
        if isinstance(self.pattern, Rings) and self.pattern.lasers > 1:
            self._check_lasers(ring, elevation, distance)
        return ring

    def _check_lasers(self, ring: np.ndarray, elevation: np.ndarray, distance: np.ndarray) -> None:
        """Warn if points of several lasers end up in one ring."""
        far = distance > 10  # closer ones can be off because their coordinates were rounded
        if far.sum() < 100:
            return
        ring, elevation = ring[far], elevation[far]
        order = np.lexsort((elevation, ring))
        ring, elevation = ring[order], elevation[order]
        first, size = np.unique(ring, return_index=True, return_counts=True)[1:]
        middle = np.repeat(elevation[first + size // 2], size)
        apart = np.median(np.diff(np.sort(np.atleast_1d(self.pattern.elevations))))
        if np.mean(np.abs(elevation - middle)) > 0.1 * apart:
            warnings.warn(
                f"The points come from other lasers than the {self.pattern.lasers} of "
                f"{self.name or 'this LiDAR'}, so several share one laser and its offset. Pass "
                "ring, or give the LiDAR your lasers with dataclasses.replace(lidar, "
                "pattern=Rings(...))",
                stacklevel=4,
            )


def estimate_incidence(points: ArrayLike, ring: ArrayLike | None = None) -> np.ndarray:
    """Angle in rad between each beam and the surface it hits, from the points beside it.

    For simulators that don't give the angle. ``points`` is one clean scan of shape (n, 3), as
    seen from the sensor. ``ring`` is the number of the laser of each point, by default from its
    elevation, in steps of 0.2 degrees. Pass it if your lasers are closer together, and pass the
    rows of a flash LiDAR in the same way.

    Two points in the ring and one in the ring above or below make up the surface. A scan with a
    single ring takes all surfaces as upright. Points without neighbors count as facing the
    sensor, and NaN stays NaN. At the edges of objects the angle can be wrong.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (n, 3), got {points.shape}")
    out = np.full(len(points), np.nan)
    distance = np.linalg.norm(points, axis=1)
    known = np.flatnonzero(np.isfinite(distance) & (distance > 0))
    if not len(known):
        return out
    points, distance = points[known], distance[known]
    elevation = np.arcsin(np.clip(points[:, 2] / distance, -1, 1))
    if ring is None:
        ring = rings_by_elevation(elevation)
    else:
        ring = np.asarray(ring)
        if ring.shape != out.shape:
            raise ValueError(f"ring must have shape ({len(out)},), got {ring.shape}")
        ring = ring[known]
    # Number the rings from the lowest to the highest.
    ring = np.unique(ring, return_inverse=True)[1].reshape(-1)
    count = np.bincount(ring)
    height = np.bincount(ring, elevation) / count
    ring = np.argsort(np.argsort(height))[ring]
    azimuth = np.arctan2(points[:, 1], points[:, 0])
    order = np.lexsort((azimuth, ring))
    points, ring, azimuth = points[order], ring[order], azimuth[order]
    lasers = len(count)
    ends = np.r_[0, np.cumsum(np.bincount(ring, minlength=lasers))]

    def beside(shift: int, off: int) -> tuple[np.ndarray, np.ndarray]:
        """The step to a point ``shift`` rings up, and its length, infinite if there is none."""
        step, long = np.zeros_like(points), np.full(len(points), np.inf)
        for r in range(max(0, -shift), min(lasers, lasers - shift)):
            own = np.arange(ends[r], ends[r + 1])
            first, n = ends[r + shift], ends[r + shift + 1] - ends[r + shift]
            if n <= abs(off):
                continue
            if off:  # the next one in the same ring
                other = first + (own - first + off) % n
            else:  # the closest one in another ring
                after = np.searchsorted(azimuth[first : first + n], azimuth[own])
                pair = first + np.stack([after - 1, after]) % n
                turn = np.abs((azimuth[pair] - azimuth[own] + np.pi) % (2 * np.pi) - np.pi)
                other = pair[np.argmin(turn, axis=0), np.arange(len(own))]
            turn = np.abs((azimuth[other] - azimuth[own] + np.pi) % (2 * np.pi) - np.pi)
            step[own] = points[other] - points[own]
            near = turn < math.radians(3)
            long[own] = np.where(near, np.linalg.norm(step[own], axis=1), np.inf)
        long[long == 0] = np.inf
        return step, long

    def shorter(a, b) -> tuple[np.ndarray, np.ndarray]:
        """The closer neighbor is the one more likely to be on the same surface."""
        closer = a[1] <= b[1]
        return np.where(closer[:, None], a[0], b[0]), np.isfinite(np.minimum(a[1], b[1]))

    along, has_along = shorter(beside(0, -1), beside(0, 1))
    if lasers == 1:
        across, has_across = np.broadcast_to([0.0, 0.0, 1.0], points.shape), has_along
    else:
        across, has_across = shorter(beside(-1, 0), beside(1, 0))
    normal = np.cross(along, across)
    size = np.linalg.norm(normal, axis=1) * np.linalg.norm(points, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cosine = np.abs(np.sum(normal * points, axis=1)) / size
    found = has_along & has_across & (size > 0)
    out[known[order]] = np.where(found, np.arccos(np.clip(cosine, 0, 1)), 0.0)
    return out


def _strongest(echo: np.ndarray, gap: float) -> tuple[np.ndarray, np.ndarray]:
    """The strongest return of each beam, and the strongest one more than ``gap`` from it."""
    beam, order = np.arange(len(echo)), np.argsort(-echo[:, 1::3], axis=1, kind="stable")
    ranked = [echo[beam[:, None], 3 * order[:, [k]] + np.arange(3)] for k in range(order.shape[1])]
    first, second = ranked[0], ranked[0].copy()
    second[:] = [np.nan, 0, np.nan]
    for other in reversed(ranked[1:]):
        apart = np.abs(other[:, 0] - first[:, 0]) > gap
        second[apart] = other[apart]
    return first, second


def _source(
    ctx: ScanContext, echo: np.ndarray, further: list[tuple[np.ndarray, np.ndarray]]
) -> tuple[ScanContext, np.ndarray]:
    """What the stages may know about the surface that each beam returned from, and whether it is
    the one in ``points``. In the context, ``hit`` includes surfaces behind it."""
    distance, incidence = ctx.distance.copy(), ctx.incidence.copy()
    hit = echo[:, 0] == ctx.distance
    solid = hit.copy()
    for behind, slant in further:
        there = ~solid & (echo[:, 0] == behind[:, 0])
        distance[there], incidence[there] = behind[there, 0], slant[there]
        solid |= there
    # The background at the edge of an object, or a reflector next to this beam.
    beside = ~solid & np.isin(echo[:, 0], ctx.distance)
    incidence[beside] = np.nan
    distance[beside] = echo[beside, 0]
    solid |= beside
    moves = np.where(hit[:, None], ctx.surface_velocity, 0)
    seen = {"distance": distance, "incidence": incidence, "surface_velocity": moves}
    return replace(ctx, signal=echo[:, 1], hit=solid, **seen), hit


def _split(points: np.ndarray, directions: ArrayLike | None) -> tuple[np.ndarray, np.ndarray]:
    """Distance to each point and unit vector towards it."""
    empty = np.isnan(points).any(axis=1)
    if np.isinf(points).any():
        raise ValueError("points contains infinity; use NaN where a beam hits nothing")
    distance = np.linalg.norm(points, axis=1)
    if np.any(distance == 0):
        raise ValueError("points contains (0, 0, 0); use NaN where a beam hits nothing")
    if directions is None:
        if empty.any():
            raise ValueError("points contains NaN; pass directions to say where those beams point")
        return distance, points / distance[:, None]
    directions = np.asarray(directions, dtype=float)
    if directions.shape != points.shape:
        raise ValueError(f"directions must have shape {points.shape}, got {directions.shape}")
    length = np.linalg.norm(directions, axis=1)
    if not np.all(np.isfinite(length)) or np.any(length == 0):
        raise ValueError("directions must be finite and not zero")
    direction = directions / length[:, None]
    off = np.sum(direction * points, axis=1) < 0.999 * distance
    if off.any():
        raise ValueError("directions must point from the sensor to the points")
    known = ~empty
    direction[known] = points[known] / distance[known, None]
    return distance, direction


def _column(
    x: ArrayLike | None, name: str, n: int, default: float, distance: np.ndarray
) -> np.ndarray:
    if x is None:
        return np.full(n, default)
    x = np.asarray(x, dtype=float)
    if x.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), got {x.shape}")
    if not np.all(np.isfinite(x) | np.isnan(distance)):
        raise ValueError(f"{name} contains NaN or infinity")
    return x


def _vector(x: ArrayLike | None, name: str) -> np.ndarray:
    x = np.zeros(3) if x is None else np.asarray(x, dtype=float)
    if x.shape != (3,) or not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must be three numbers, along the sensor's x, y and z axes")
    return x


def _merge(first: dict[str, np.ndarray], second: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Combine errors, adding up any that share a name."""
    merged = dict(first)
    for name, x in second.items():
        merged[name] = merged[name] + x if name in merged else x
    return merged
