"""Radar that reports detections: 2D, 3D or 4D, fixed or rotating."""

from __future__ import annotations

import itertools
import math
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike

from ..core.echoes import (
    AZIMUTH,
    ELEVATION,
    NOISE,
    RANGE,
    SPEED,
    STRENGTH,
    EchoContext,
    EchoSource,
)
from ..core.environment import Environment
from ..core.random import stream
from ..core.scan import send, surroundings
from ..core.sensor import Channel, ChannelResult, ChannelSpec, Result, Sensor
from ..errors.lidar import EdgePoints, LaserDrift, LaserOffset, SlantError, SunGlare
from .lidar import _NOT_FOR_SCANS, _merge, _vector
from .patterns import _direction
from .targets import Wall

_LIGHT = 299_792_458.0
_LIDAR_ONLY = (EdgePoints, LaserDrift, LaserOffset, SlantError, SunGlare)


class RadarResult(Result):
    """The detections of one scan, strongest first. Their number changes from scan to scan.

    ``source`` is the row in ``points`` that each detection comes from, for looking up labels.
    It is -1 for false ones, and for a ghost it is the object that the ghost belongs to.
    ``cause`` says what each one is: "object", "ghost", "clutter", "rain", "snow", "noise" or
    "interference". ``hit`` is True for objects. ``seen`` has one row per point that you passed
    in, True where it is part of a detection. ``lost`` is True if the whole
    scan was lost on its way.
    """

    def __init__(
        self,
        channels: dict[str, ChannelResult],
        source: np.ndarray,
        cause: np.ndarray,
        seen: np.ndarray,
        t: float,
        lost: bool,
    ):
        super().__init__(channels)
        self.source = source
        self.cause = cause
        self.seen = seen
        self.t, self.lost = t, lost

    @property
    def hit(self) -> np.ndarray:
        return self.cause == "object"


@dataclass(frozen=True)
class Radar(Sensor):
    """Radar with detections as its output. The result has these channels:

    ``points`` in m along the sensor's axes, ``range`` in m, ``angles`` (azimuth and elevation)
    in rad, ``speed`` in m/s away from the sensor, ``rcs`` (radar cross-section) in dBsm, and
    ``signal`` in dB, where 0 is the weakest that is detected.

    The configuration can list errors for ``echo``, which are applied to each echo before the
    radar makes detections out of them, and then for ``range``, ``angles``, ``speed``, ``rcs``
    and ``points``.

    ``dimensions`` is 2 for distance and direction, 3 with speed as well, and 4 with speed and
    height. Without height, the points lie in the plane of the radar. ``scan`` is "fixed" or
    "rotating".

    The radar can't tell apart echoes that are closer than its resolution in every dimension. It
    merges them, and their waves add up or cancel, which makes objects flicker as they move.
    Beyond ``far_from`` and within ``far_angle`` of straight ahead, the ``far_`` resolutions apply.
    Detections below ``lowest_rcs`` are left out, and at most ``max_detections`` are reported:
    the "nearest" or the "strongest" ones, as ``keep`` says. An echo more than ``angle_contrast``
    weaker than another one at the same distance and speed is hidden by it.

    Most radars report one detection where an echo fills several cells. With
    ``merge_neighbours: false`` each of these cells is reported, so an object gives more of them.
    With ``sees_still: false`` the radar leaves out all that neither comes closer nor moves away,
    as programs for indoor use do to get rid of walls.

    ``beam_height`` is the height of the whole beam. False alarms, rain and snow appear anywhere
    in it.
    """

    specs = {
        "echo": ChannelSpec(6, "1"),
        "range": ChannelSpec(1, "m"),
        "angles": ChannelSpec(2, "rad"),
        "speed": ChannelSpec(1, "m/s"),
        "rcs": ChannelSpec(1, "dBsm"),
        "points": ChannelSpec(3, "m"),
    }
    units = {
        "dimensions": "1",
        "rotation_rate": "Hz",
        "start": "rad",
        "frequency": "Hz",
        "rated_range": "m",
        "rated_rcs": "dBsm",
        "threshold": "dB",
        "reach": "m",
        "view": "rad",
        "beam_height": "rad",
        "range_resolution": "m",
        "azimuth_resolution": "rad",
        "elevation_resolution": "rad",
        "speed_resolution": "m/s",
        "far_from": "m",
        "far_angle": "rad",
        "far_range_resolution": "m",
        "far_azimuth_resolution": "rad",
        "angle_contrast": "dB",
        "max_detections": "1",
        "lowest_rcs": "dBsm",
    }

    dimensions: int = 3
    scan: str = "fixed"
    rotation_rate: float = 0.0  # Hz, only for a rotating one
    clockwise: bool = True  # seen from above
    start: float = math.pi  # azimuth at which a turn starts
    frequency: float = 76.5e9
    rated_range: float = 100.0  # how far it sees an object of rated_rcs, straight ahead
    rated_rcs: float = 10.0  # dBsm
    threshold: float = 12.0  # dB, how far an echo must be above the noise
    reach: float = 250.0  # m, furthest detection
    view: float = math.pi / 3  # half of the width of the view
    beam_height: float = math.radians(15)
    range_resolution: float = 0.4
    azimuth_resolution: float = math.radians(3)  # straight ahead; it gets worse to the sides
    elevation_resolution: float = math.radians(3)  # only for dimensions: 4
    speed_resolution: float = 0.1
    far_from: float = math.inf
    far_angle: float = math.pi
    far_range_resolution: float | None = None
    far_azimuth_resolution: float | None = None
    angle_contrast: float = math.inf
    max_detections: float = math.inf
    keep: str = "strongest"
    lowest_rcs: float = -math.inf
    merge_neighbours: bool = True
    sees_still: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.dimensions not in (2, 3, 4):
            raise ValueError(f"dimensions must be 2, 3 or 4, not {self.dimensions:g}")
        if self.scan not in ("fixed", "rotating"):
            raise ValueError(f"scan must be fixed or rotating, not {self.scan!r}")
        if self.keep not in ("nearest", "strongest"):
            raise ValueError(f"keep must be nearest or strongest, not {self.keep!r}")
        if (self.scan == "rotating") != (self.rotation_rate > 0):
            raise ValueError("A rotating radar needs a rotation_rate, and a fixed one has none")
        if self.dimensions == 2 and "speed" in self.channels:
            raise ValueError("A radar with dimensions: 2 measures no speed; use 3 or 4")
        if self.dimensions == 2 and not self.sees_still:
            raise ValueError("sees_still: false needs a radar that measures speed")
        sizes = (
            "frequency rated_range reach view beam_height range_resolution azimuth_resolution "
            "elevation_resolution speed_resolution angle_contrast max_detections"
        )
        for name in sizes.split():
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be above 0")
        for name, channel in self.channels.items():
            if channel.output_rate is not None:
                raise ValueError(f"{name}: a radar has no output_rate; it returns one scan")
            for stage in channel.pipeline.stages:
                if isinstance(stage, (*_NOT_FOR_SCANS, *_LIDAR_ONLY)):
                    raise ValueError(f"{name}: {stage.name} doesn't work on a radar")
                if isinstance(stage, EchoSource) and name != "echo":
                    raise ValueError(f"{name}: {stage.name} belongs under echo")

    def apply(
        self,
        t: float,
        points: ArrayLike,
        *,
        rcs: ArrayLike,
        velocities: ArrayLike | None = None,
        velocity: ArrayLike | None = None,
        turn_rate: ArrayLike | None = None,
        walls: Sequence[Wall] = (),
        height: float | None = None,
        previous: RadarResult | None = None,
        env: Environment | None = None,
        seed: int | None = None,
    ) -> RadarResult:
        """Turn a clean scene into the detections of one scan.

        ``t`` is when the scan starts, in seconds since the radar was switched on. ``points`` has
        shape (n, 3), in m, with x forward, y left and z up from the radar. They are the places
        that send waves back, as from ``box_echoes`` or ``surface_rcs``, and include the ones
        that stand still. ``rcs`` is the radar cross-section of each in dBsm.

        - ``velocities``: shape (n, 3), how fast each point moves over the ground, in m/s along
          the sensor's axes. Without it, everything stands still.
        - ``velocity`` (m/s) and ``turn_rate`` (rad/s): the radar's own motion, along its axes
        - ``walls``: flat surfaces that act as mirrors, for ghost objects
        - ``height`` of the radar above flat ground, for echoes that also bounce off it
        - ``previous``: the result of the scan before, so that ``burst`` can lose several in a row

        Use the same ``seed`` for all scans of one run: the radar stays the same, and the noise is
        still new for each ``t``.
        """
        seed = self._seed(seed)
        points, rcs, velocities = _checked(points, rcs, velocities)
        if np.ndim(t) or not np.isfinite(t):
            raise ValueError("t must be one number, the time of the scan in seconds")
        if previous is not None and t <= previous.t:
            raise ValueError("previous must be an earlier scan")
        own_velocity, own_turn = _vector(velocity, "velocity"), _vector(turn_rate, "turn_rate")
        distance = np.linalg.norm(points, axis=1)
        direction = points / distance[:, None]
        azimuth = np.arctan2(points[:, 1], points[:, 0])
        elevation = np.arcsin(np.clip(direction[:, 2], -1, 1))
        speed = np.sum(direction * (velocities - own_velocity), axis=1)
        rated = 10 ** (self.rated_rcs / 10) / self.rated_range**4
        strength = 10 ** (rcs / 10) / distance**4 / rated
        n = len(points)
        x = np.column_stack([distance, azimuth, elevation, speed, strength, np.ones(n)])

        key = zlib.crc32(np.float64(t).tobytes())  # the time tells scans of one run apart
        env = env or Environment()
        elevation_cell = self.elevation_resolution if self.dimensions == 4 else self.beam_height
        ctx = EchoContext(
            t=np.zeros(0),
            rate=math.nan,
            clean={},
            env={},
            rng=stream(seed, "unused"),
            key=key,
            direction=direction,
            distance=distance,
            reflectivity=10 ** (rcs / 10),
            incidence=np.full(n, np.nan),
            ring=np.zeros(n, dtype=int),
            since_start=np.zeros(n),
            velocity=own_velocity,
            turn_rate=own_turn,
            moving=velocity is not None or turn_rate is not None,
            rated_signal=rated,
            signal=strength,
            hit=np.ones(n, dtype=bool),
            points=points,
            velocities=velocities,
            walls=tuple(walls),
            source=np.arange(n),
            cause=np.full(n, "object", dtype=object),
            speed=speed,
            wavelength=_LIGHT / self.frequency,
            cell=(self.range_resolution, self.azimuth_resolution, elevation_cell),
            beam_height=self.beam_height,
            reach=self.reach,
            view=self.view,
            height=height,
        )
        ctx = self._describe(ctx, x, ctx.source, ctx.cause, t, env, seed)
        x, ctx = self._echoes(x, ctx, t, env, seed)
        found, member = self._detect(x, stream(seed, "detection", str(key)))
        seen = np.zeros(n, dtype=bool)
        own = (ctx.cause == "object") & (member >= 0)
        seen[ctx.source[own]] = True

        # From here on, there is one row for each detection.
        lead, y = found
        seen[ctx.source[lead[ctx.cause[lead] == "object"]]] = True
        clean = np.column_stack([distance, azimuth, elevation, speed, rcs])
        source, cause = ctx.source[lead], ctx.cause[lead]
        truth = np.full((len(lead), 5), np.nan)
        truth[source >= 0] = clean[source[source >= 0]]
        ctx = self._describe(ctx, y, source, cause, t, env, seed)
        ctx = replace(ctx, signal=y[:, STRENGTH] / y[:, NOISE], distance=y[:, RANGE])
        # The scan travels as one packet, which can also be lost if it holds no detection.
        packet = ctx.t if len(ctx.t) else np.array([float(t)])
        link = send(
            self.transport,
            packet,
            ctx.since_start if len(ctx.t) else np.zeros(1),
            0.0,
            key,
            seed,
            None if previous is None else previous.lost,
        )
        lost = not link[2].any()
        link = tuple(a[: len(ctx.t)] for a in link)
        channels, delivered = self._measure(x[lead], y, truth, ctx, seed, link)
        order = np.argsort(-ctx.signal, kind="stable")
        channels = {name: _reorder(c, order) for name, c in channels.items()}
        if not delivered.all():
            seen &= bool(delivered.any())
        return RadarResult(channels, source[order], cause[order].astype(str), seen, float(t), lost)

    def _describe(self, ctx, x, source, cause, t, env, seed) -> EchoContext:
        """The context for a table of echoes."""
        since_start = np.zeros(len(x))
        if self.scan == "rotating":
            turned = x[:, AZIMUTH] - self.start
            turned = (-turned if self.clockwise else turned) % (2 * np.pi)
            since_start = turned / (2 * np.pi * self.rotation_rate)
        times = t + since_start
        return replace(
            ctx,
            t=times,
            env=surroundings(env, times, seed + ctx.key, self.internal_rate),
            direction=_direction(x[:, AZIMUTH], x[:, ELEVATION]),
            distance=x[:, RANGE],
            reflectivity=x[:, STRENGTH] * ctx.rated_signal * x[:, RANGE] ** 4,
            incidence=np.full(len(x), np.nan),
            ring=np.zeros(len(x), dtype=int),
            since_start=since_start,
            signal=x[:, STRENGTH],
            hit=source >= 0,
            source=source,
            cause=cause,
            speed=x[:, SPEED],
        )

    def _echoes(self, x, ctx, t, env, seed) -> tuple[np.ndarray, EchoContext]:
        """Change the echoes, and add those that don't come straight from an object."""
        stages = self.channels["echo"].pipeline.stages if "echo" in self.channels else ()
        for stage in stages:
            here = replace(ctx, rng=stream(seed, "echo", stage.name), signal=x[:, STRENGTH])
            y = stage.apply(x, here)
            if y.shape != x.shape:
                raise ValueError(f"{stage.name} changed the shape from {x.shape} to {y.shape}")
            more = None
            if isinstance(stage, EchoSource):
                more = stage.more(x, replace(here, rng=stream(seed, "echo", stage.name, "more")))
            x = y
            if more is None or not len(more.rows):
                continue
            origin = np.asarray(more.source)
            source = np.where(origin >= 0, ctx.source[origin], -1) if len(ctx.source) else origin
            x = np.vstack([x, more.rows])
            source = np.r_[ctx.source, source]
            cause = np.r_[ctx.cause, np.full(len(more.rows), stage.cause, dtype=object)]
            ctx = self._describe(ctx, x, source, cause, t, env, seed)
        return x, ctx

    def _cells(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The size of the cell of each echo, and its place in units of that size."""
        far = (x[:, RANGE] > self.far_from) & (np.abs(x[:, AZIMUTH]) < self.far_angle)
        deep = np.where(far, self.far_range_resolution or self.range_resolution, 1.0)
        deep = np.where(far, deep, self.range_resolution)
        wide = np.where(far, self.far_azimuth_resolution or self.azimuth_resolution, 1.0)
        wide = np.where(far, wide, self.azimuth_resolution)
        # A flat antenna measures the sine of the angle, so it gets worse to the sides.
        side = x[:, AZIMUTH] if self.scan == "rotating" else np.sin(x[:, AZIMUTH])
        size, place = [deep, wide], [x[:, RANGE] / deep, side / wide]
        if self.dimensions >= 3:
            size.append(np.full(len(x), self.speed_resolution))
            place.append(x[:, SPEED] / self.speed_resolution)
        if self.dimensions == 4:
            size.append(np.full(len(x), self.elevation_resolution))
            place.append(np.sin(x[:, ELEVATION]) / self.elevation_resolution)
        return np.column_stack(size), np.column_stack([*place, far * 1e4])

    def _detect(self, x: np.ndarray, rng: np.random.Generator):
        """Merge the echoes into detections.

        Returns the strongest echo in each and the merged rows, and which detection every echo
        belongs to, or -1.
        """
        member = np.full(len(x), -1)
        nothing = (np.zeros(0, dtype=int), np.zeros((0, 6))), member
        usable = np.flatnonzero(
            (x[:, STRENGTH] > 1e-6 * x[:, NOISE]) & (x[:, RANGE] > 0) & (x[:, RANGE] <= self.reach)
        )
        if not len(usable):
            return nothing
        e = x[usable]
        if not self.sees_still:
            # Subtracting the average over one measurement removes all of what stands still.
            left = 1 - np.sinc(e[:, SPEED] / self.speed_resolution) ** 2
            e[:, STRENGTH] *= np.maximum(left, 1e-12)
        n = len(e)
        e, usable = self._spread(e, usable)
        _, place = self._cells(e)
        cell, inverse = np.unique(np.round(place).astype(np.int64), axis=0, return_inverse=True)
        inverse = inverse.ravel()
        m = len(cell)

        # The waves of all echoes in a cell add up or cancel, depending on their distances.
        phase = 4 * np.pi * self.frequency / _LIGHT * e[:, RANGE]
        wave = np.sqrt(e[:, STRENGTH]) * np.exp(1j * phase)
        total = _sum(inverse, wave, m)
        power = np.bincount(inverse, e[:, STRENGTH], m)
        level = np.bincount(inverse, e[:, STRENGTH] * e[:, NOISE], m) / power
        noise = np.sqrt(level / 10 ** (self.threshold / 10) / 2)
        hiss = noise * (rng.standard_normal(m) + 1j * rng.standard_normal(m))
        measured = np.abs(total + hiss) ** 2
        keep = (measured > level) & ~self._hidden(cell, measured)
        if not self.sees_still:
            keep &= cell[:, 2] != 0
        strongest = np.lexsort((-e[:, STRENGTH], inverse))
        lead = strongest[np.searchsorted(inverse[strongest], np.arange(m))]
        rated = 10 ** (self.rated_rcs / 10) / self.rated_range**4
        keep &= measured * rated * e[lead, RANGE] ** 4 >= 10 ** (self.lowest_rcs / 10)
        chosen = np.flatnonzero(keep)
        if not len(chosen):
            return nothing
        if len(chosen) > self.max_detections:
            rank = e[lead, RANGE] if self.keep == "nearest" else -measured / level
            best = np.argsort(rank[chosen], kind="stable")
            chosen = np.sort(chosen[best[: int(self.max_detections)]])
        y = e[lead].copy()
        # Where the merged echo seems to come from; this wanders as the waves shift.
        half = np.array([0.5, 0.5]) * [self.range_resolution, self.azimuth_resolution]
        limits = {RANGE: half[0], AZIMUTH: half[1], SPEED: self.speed_resolution / 2}
        limits[ELEVATION] = self.elevation_resolution / 2 if self.dimensions == 4 else math.inf
        for column, limit in limits.items():
            away = e[:, column] - y[inverse, column]
            shift = np.real(_sum(inverse, wave * away, m) / np.where(total == 0, 1, total))
            y[:, column] += np.clip(shift, -limit, limit)
        y[:, STRENGTH], y[:, NOISE] = measured, level
        number = np.full(m, -1)
        number[chosen] = np.arange(len(chosen))
        member[usable[:n]] = number[inverse[:n]]
        return (usable[lead[chosen]], y[chosen]), member

    def _spread(self, e: np.ndarray, number: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Add what each echo leaves in the cells next to it, a quarter of its power (Hann window).

        This only matters if these cells are reported. The echoes themselves come first.
        """
        if self.merge_neighbours:
            return e, number
        size, _ = self._cells(e)
        parts = [e]
        for deep, fast in itertools.product(
            (0, -1, 1), (0, -1, 1) if self.dimensions > 2 else (0,)
        ):
            if not deep and not fast:
                continue
            part = e.copy()
            part[:, RANGE] = np.maximum(part[:, RANGE] + deep * size[:, 0], 1e-3)
            if fast:
                part[:, SPEED] += fast * size[:, 2]
            part[:, STRENGTH] *= 0.25 ** (abs(deep) + abs(fast))
            parts.append(part)
        return np.vstack(parts), np.tile(number, len(parts))

    def _hidden(self, cell: np.ndarray, measured: np.ndarray) -> np.ndarray:
        """Cells next to a stronger one, or far weaker than one in another direction."""
        low = cell.min(axis=0) - 1
        size = cell.max(axis=0) - low + 2
        weight = np.cumprod(np.r_[1, size[:-1]].astype(float))
        if weight[-1] * size[-1] > 2**62:
            raise ValueError("The scene is too large for the resolution of this radar")
        weight = weight.astype(np.int64)
        code = (cell - low) @ weight
        order = np.argsort(code)
        code, strength = code[order], measured[order]
        hidden = np.zeros(len(cell), dtype=bool)
        axes = cell.shape[1] - 1  # the last one says near or far
        for step in itertools.product((-1, 0, 1), repeat=axes):
            if any(step) and self.merge_neighbours:
                other = code + np.dot(step, weight[:axes])
                at = np.minimum(np.searchsorted(code, other), len(code) - 1)
                hidden |= (code[at] == other) & (strength[at] > strength)
        out = np.empty(len(cell), dtype=bool)
        out[order] = hidden
        if np.isfinite(self.angle_contrast):
            angles = [1, 3] if self.dimensions == 4 else [1]
            same = np.delete(cell, angles, axis=1)
            _, group = np.unique(same, axis=0, return_inverse=True)
            group = group.ravel()
            peak = np.zeros(group.max() + 1)
            np.maximum.at(peak, group, measured)
            out |= measured < peak[group] * 10 ** (-self.angle_contrast / 10)
        return out

    def _measure(self, lead, y, truth, ctx, seed, link):
        """Read out the detections. ``lead`` is the strongest echo in each, ``link`` what ``send``
        returned."""
        flat = np.array([1, 1 if self.dimensions == 4 else 0])
        angles = [AZIMUTH, ELEVATION]
        values, errors, clean = {}, {}, {}

        def start(name, true, of_echo, merged):
            clean[name] = true
            errors[name] = {"echo": of_echo - true, "merging": merged - of_echo}
            values[name], added = self._run(name, merged, ctx, seed)
            errors[name] = _merge(errors[name], added)

        start("range", truth[:, :1], lead[:, [RANGE]], y[:, [RANGE]])
        start("angles", truth[:, 1:3], lead[:, angles], y[:, angles] * flat)
        if self.dimensions != 4:  # the height is not measured
            values["angles"] = values["angles"] * flat
            total = clean["angles"] + sum(errors["angles"].values())
            errors["angles"]["merging"] = errors["angles"]["merging"] + values["angles"] - total
        if self.dimensions >= 3:
            start("speed", truth[:, 3:4], lead[:, [SPEED]], y[:, [SPEED]])
        seen_rcs = [
            10 * np.log10(ctx.rated_signal * x[:, [STRENGTH]] * x[:, [RANGE]] ** 4)
            for x in (lead, y)
        ]
        start("rcs", truth[:, 4:5], *seen_rcs)
        limited = np.maximum(values["rcs"], self.lowest_rcs)
        errors["rcs"]["lowest_rcs"], values["rcs"] = limited - values["rcs"], limited

        clean["points"] = _direction(*truth[:, 1:3].T) * truth[:, :1]
        along = _direction(*truth[:, 1:3].T) * values["range"]
        placed = _direction(*values["angles"].T) * values["range"]
        values["points"], added = self._run("points", placed, ctx, seed)
        errors["points"] = _merge(
            {"range": along - clean["points"], "angles": placed - along}, added
        )
        if self.dimensions != 4:
            errors["points"]["angles"][:, 2] -= values["points"][:, 2]
            values["points"][:, 2] = 0
        signal = 10 * np.log10(ctx.signal)[:, None]
        values["signal"], clean["signal"] = signal, np.full_like(signal, np.nan)
        errors["signal"] = {}

        stamps, arrival, delivered = link
        delivered = delivered & ~np.isnan(values["points"]).any(axis=1)
        channels = {}
        for name in ("points", "range", "angles", "speed", "rcs", "signal"):
            if name in values:
                channels[name] = ChannelResult(
                    t=stamps,
                    values=np.where(delivered[:, None], values[name], np.nan),
                    t_true=ctx.t,
                    t_arrival=arrival,
                    delivered=delivered,
                    clean=clean[name],
                    errors=errors[name],
                )
        return channels, delivered

    def _run(self, name: str, x: np.ndarray, ctx: EchoContext, seed: int):
        pipeline = self.channels.get(name, Channel()).pipeline
        return pipeline.run(x, ctx, np.arange(len(x)), seed, name)


def _sum(index: np.ndarray, x: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(index, x.real, n) + 1j * np.bincount(index, x.imag, n)


def _reorder(c: ChannelResult, order: np.ndarray) -> ChannelResult:
    arrays = ("t", "values", "t_true", "t_arrival", "delivered", "clean")
    changed = {name: getattr(c, name)[order] for name in arrays}
    return replace(c, **changed, errors={k: e[order] for k, e in c.errors.items()})


def _checked(points, rcs, velocities) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (n, 3), got {points.shape}")
    n = len(points)
    if not np.isfinite(points).all() or not np.linalg.norm(points, axis=1).all():
        raise ValueError("points must be finite and not (0, 0, 0); leave out what isn't there")
    rcs = np.broadcast_to(np.asarray(rcs, dtype=float), (n,)) if np.ndim(rcs) < 2 else rcs
    if np.shape(rcs) != (n,) or np.isnan(rcs).any() or np.any(rcs > 100):
        raise ValueError(f"rcs must hold {n} values in dBsm")
    velocities = np.zeros((n, 3)) if velocities is None else np.asarray(velocities, dtype=float)
    if velocities.shape != (n, 3) or not np.isfinite(velocities).all():
        raise ValueError(f"velocities must have shape ({n}, 3), along the sensor's axes")
    return points, rcs, velocities
