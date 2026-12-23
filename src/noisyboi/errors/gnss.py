"""Errors that only satellite navigation receivers have."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from itertools import accumulate

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import lfilter

from ..core.stage import Context, Stage


@dataclass(frozen=True)
class _WanderingError(Stage):
    """An error that drifts around zero.

    ``sigma`` is its standard deviation, for east, north and up. It takes about
    ``time_constant`` to change. ``smoothing`` is how long the receiver averages over, which
    removes sudden steps; it must be shorter than ``time_constant``.
    """

    units = {"sigma": "x", "time_constant": "s", "smoothing": "s"}
    sigma: ArrayLike
    time_constant: ArrayLike
    smoothing: float = 0.0

    def __post_init__(self):
        if self.smoothing < 0 or np.any(np.asarray(self.time_constant) <= self.smoothing):
            raise ValueError("time_constant must be longer than smoothing, which must be >= 0")

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        return x + self._size(ctx) * self._unit(len(x), ctx)

    def _unit(self, n: int, ctx: Context) -> np.ndarray:
        """The error on three axes, with a standard deviation of one."""
        step = 1 / ctx.rate
        if ctx.live:
            noise = ctx.step_rng("noise").standard_normal((n, 3, 2)).T
        else:
            noise = np.stack([ctx.rng.standard_normal((2, n)) for _ in range(3)], axis=1)
        last = ctx.memory.get("last", [None] * 3)
        axes = [
            _wander(step, tau, self.smoothing, noise[:, axis], last[axis])
            for axis, tau in enumerate(self._time_constant(ctx).T)
        ]
        ctx.memory["last"] = [end for _, end in axes]
        return np.column_stack([error for error, _ in axes])

    def _time_constant(self, ctx: Context) -> np.ndarray:
        """Per axis, or per time and axis if it changes."""
        return np.broadcast_to(np.asarray(self.time_constant, dtype=float), (3,))

    def _size(self, ctx: Context) -> np.ndarray:
        """The standard deviation at each time, per axis."""
        return np.broadcast_to(np.asarray(self.sigma, dtype=float), (len(ctx.t), 3))


@dataclass(frozen=True)
class _SkyError(_WanderingError):
    """One that is larger when part of the sky is hidden.

    ``sigma`` is for an open sky. With the sky hidden up to one of the ``sky_angles``, the error is
    ``sky_growth`` times as large, and ``sky_growth_up`` times in height. The defaults were measured
    by leaving out low satellites in 21 station-days of real GPS and GLONASS data (docs/gnss.md,
    "How close is it to a real sensor?").
    """

    units = {
        **_WanderingError.units,
        "sky_angles": "rad",
        "sky_growth": "1",
        "sky_growth_up": "1",
    }
    sky_angles: Sequence[float] = tuple(np.radians([5, 15, 25, 35, 45]).tolist())
    sky_growth: Sequence[float] = (1.0, 1.05, 1.27, 2.2, 4.8)
    sky_growth_up: Sequence[float] = (1.0, 1.07, 1.43, 2.5, 7.9)

    def __post_init__(self):
        super().__post_init__()
        _check_table("sky_angles", self.sky_angles, self.sky_growth, self.sky_growth_up)

    def _size(self, ctx: Context) -> np.ndarray:
        mask = ctx.env["sky_mask"]
        horizontal = np.interp(mask, self.sky_angles, self.sky_growth)
        up = np.interp(mask, self.sky_angles, self.sky_growth_up)
        return np.asarray(self.sigma) * np.column_stack([horizontal, horizontal, up])


@dataclass(frozen=True)
class _SignalError(_SkyError):
    """One that is also larger when the signals are weak.

    With signals weaker by one of ``weak_levels``, in dB, the error is ``weak_growth`` times as
    large. The defaults were measured on a u-blox MAX-M10S in a lab.
    """

    units = {**_SkyError.units, "weak_levels": "dB", "weak_growth": "1"}
    weak_levels: Sequence[float] = (3.0, 6.0, 9.0, 12.0)
    weak_growth: Sequence[float] = (1.0, 1.4, 1.9, 3.2)

    def __post_init__(self):
        super().__post_init__()
        _check_table("weak_levels", self.weak_levels, self.weak_growth)

    def _size(self, ctx: Context) -> np.ndarray:
        weak = np.interp(_weakening(ctx), self.weak_levels, self.weak_growth)
        return super()._size(ctx) * weak[:, None]


def _check_table(name: str, x: Sequence[float], *columns: Sequence[float]) -> None:
    if np.ndim(x) != 1 or np.any(np.diff(x) <= 0) or any(len(c) != len(x) for c in columns):
        raise ValueError(f"{name} must rise, with one value for each of the others")


def _weakening(ctx: Context) -> np.ndarray:
    """How much weaker than usual the signals are compared with the noise, dB."""
    return ctx.env["jamming"] + ctx.env["signal_loss"]


def _speed(ctx: Context) -> np.ndarray:
    if "velocity" in ctx.clean:
        return np.linalg.norm(ctx.clean["velocity"], axis=1)
    return np.linalg.norm(ctx.slope(ctx.clean["position"]), axis=1)


def _wander(
    step: float,
    slow: float | np.ndarray,
    fast: float,
    noise: np.ndarray,
    last: tuple[float, ...] | None,
) -> tuple[np.ndarray, tuple[float, ...]]:
    """First-order Gauss-Markov noise of unit variance, smoothed by a first-order filter.

    ``slow`` and ``fast`` are the time constants of the two. ``slow`` may change over time.

    The result is the sum of two exponentially correlated processes driven by the same noise,
    which can be stepped exactly whatever the step size. ``noise`` has shape (2, n). To go on,
    pass as ``last`` the second value that the step before returned.
    """
    n = noise.shape[1]
    if fast == 0:
        a = _step(noise[0], np.exp(-step / slow), last and last[0])
        return a, (a[-1],)
    keep_slow, keep_fast = np.exp(-step / slow), np.exp(-step / fast)
    # Covariance between the two, over one step and in the long run.
    together = 2 * np.sqrt(slow * fast) / (slow + fast)
    spread_slow = np.sqrt(-np.expm1(-2 * step / slow))
    spread_fast = math.sqrt(-math.expm1(-2 * step / fast))
    during = together * -np.expm1(-step / slow - step / fast) / (spread_slow * spread_fast)
    # The first value is drawn from the long run, the others from one step.
    link = np.broadcast_to(np.minimum(during, 1.0), (n,)).copy()
    if last is None:
        link[0] = np.ravel(together)[0]
    other = link * noise[0] + np.sqrt(1 - link**2) * noise[1]
    a = _step(noise[0], keep_slow, last and last[0])
    b = _step(other, keep_fast, last and last[1])
    # Weights that turn the pair into a filtered process with unit variance.
    both = (np.sqrt(slow) * a - math.sqrt(fast) * b) * np.sqrt(slow + fast) / (slow - fast)
    return both, (a[-1], b[-1])


def _step(noise: np.ndarray, keep: float | np.ndarray, last: float | None) -> np.ndarray:
    pushes = np.sqrt(1 - keep**2) * noise
    if last is None:
        pushes[0], last = noise[0], 0.0
    if np.ndim(keep):
        steps = zip(keep.tolist(), pushes.tolist(), strict=True)
        return np.fromiter(accumulate(steps, lambda y, s: s[0] * y + s[1], initial=last), float)[1:]
    return lfilter([1], [1, -keep], pushes, zi=[keep * last])[0]


@dataclass(frozen=True)
class TrackingNoise(_SignalError):
    """Noise in how the receiver follows the satellite signals, smoothed by its filter.

    It is larger under a hidden sky (``sky_growth``) and with weak signals (``weak_growth``).
    """

    group = "intrinsic"
    live = True


@dataclass(frozen=True)
class Atmosphere(_SkyError):
    """Delays in the ionosphere and troposphere, with satellite orbit and clock errors.

    It changes over hours, so on a short run it is close to a constant offset. It grows with
    ``Environment.ionosphere``, which is above 1 in a solar storm, and under a hidden sky, as
    ``sky_growth`` says.
    """

    group = "environment"
    live = True

    def _size(self, ctx: Context) -> np.ndarray:
        return super()._size(ctx) * ctx.env["ionosphere"][:, None]


@dataclass(frozen=True)
class Multipath(_SignalError):
    """Reflections from the ground and the vehicle, which change over minutes.

    They change sooner when moving. ``distance`` is how far the receiver travels before they are
    different ones; on a car that matters more than time.
    """

    group = "environment"
    live = True
    units = {**_SignalError.units, "distance": "m"}
    distance: float = math.inf

    def _time_constant(self, ctx: Context) -> np.ndarray:
        still = super()._time_constant(ctx)
        if math.isinf(self.distance):
            return still
        moving = 1 / (1 / still + _speed(ctx)[:, None] / self.distance)
        return np.maximum(moving, 2 * self.smoothing)


@dataclass(frozen=True)
class BuildingReflections(_WanderingError):
    """Signals that arrive only after bouncing off a building, common between tall ones.

    ``sigma`` applies where ``Environment.reflections`` is 1. It already covers the hidden sky of
    such a street, so ``sky_mask`` doesn't enlarge it.
    """

    group = "environment"
    live = True

    def _size(self, ctx: Context) -> np.ndarray:
        return np.asarray(self.sigma) * ctx.env["reflections"][:, None]


@dataclass(frozen=True)
class BaseDistance(_WanderingError):
    """RTK error that grows with ``Environment.base_distance``, as the two skies differ more.

    ``sigma`` is a fraction of the distance, so 1 ppm is 1 mm per km.
    """

    group = "environment"
    live = True
    units = {**_WanderingError.units, "sigma": "1"}

    def _size(self, ctx: Context) -> np.ndarray:
        return np.asarray(self.sigma) * ctx.env["base_distance"][:, None]


@dataclass(frozen=True)
class LostCorrections(_SignalError):
    """RTK without corrections from the base station, which leaves an ordinary receiver.

    ``sigma`` is the error it adds once ``Environment.correction_age`` is above ``limit``.
    """

    group = "environment"
    live = True
    units = {**_SignalError.units, "limit": "s"}
    limit: float = 60.0

    def _size(self, ctx: Context) -> np.ndarray:
        return super()._size(ctx) * (ctx.env["correction_age"] > self.limit)[:, None]


def _episodes(
    ctx: Context, share: np.ndarray, duration: float, draw: Callable[[], float]
) -> Iterator[tuple[slice, bool]]:
    """Random stretches of time that cover ``share`` of it, which may change over time.

    ``draw`` gives the length of one, whose average is ``duration``. The boolean is False for one
    that began in an earlier step of a live sensor.
    """
    if ctx.live:
        yield from _go_on(ctx, share, duration, draw)
        return
    chance = np.cumsum(share / (1 - share)) / (duration * ctx.rate)
    passed = 0.0 if ctx.rng.random() >= share[0] else None  # None starts inside one
    while passed is None or passed < chance[-1]:
        wait = 0.0 if passed is None else ctx.rng.standard_exponential()
        start = int(np.searchsorted(chance, (passed or 0.0) + wait))
        if start == len(chance):
            return
        stop = start + max(1, round(draw() * ctx.rate))
        yield slice(start, stop), True
        passed = chance[min(stop, len(chance) - 1)]


def _go_on(
    ctx: Context, share: np.ndarray, duration: float, draw: Callable[[], float]
) -> Iterator[tuple[slice, bool]]:
    """``_episodes`` for the next steps of a live sensor."""
    rng, memory, n = ctx.step_rng(), ctx.memory, len(share)
    chance = np.cumsum(share / (1 - share)) / (duration * ctx.rate)
    if "left" not in memory:  # how many steps the current one still has
        memory["left"] = 0
        memory["wait"] = 0.0 if rng.random() < share[0] else rng.standard_exponential()
    begins, at = False, 0
    while at < n:
        if memory["left"]:
            stop = min(at + memory["left"], n)
            memory["left"] -= stop - at
            yield slice(at, stop), begins
            at = stop
            continue
        before = chance[at - 1] if at else 0.0
        start = int(np.searchsorted(chance, before + memory["wait"]))
        if start >= n:
            memory["wait"] -= chance[-1] - before
            return
        memory["left"] = max(1, round(draw() * ctx.rate))
        memory["wait"] = rng.standard_exponential()
        begins, at = True, start


def _check_share(share: float, city_share: float, highest: float, duration: float) -> None:
    if not all(0 <= x < 1 for x in (share, city_share, highest)) or duration <= 0:
        raise ValueError("a share must be at least 0 and below 1, and duration above 0")


def _share(ctx: Context, share: float, city_share: float, highest: float) -> np.ndarray:
    return np.minimum(share + city_share * ctx.env["reflections"], max(share, highest))


@dataclass(frozen=True)
class RtkFloat(_SignalError):
    """RTK dropping to its less accurate "float" solution at random times.

    It spends ``share`` of the time there, for ``duration`` seconds on average. ``sigma`` is the
    error it adds meanwhile. ``city_share`` and ``city_sigma`` are added between tall buildings,
    times ``Environment.reflections``, up to a share of ``highest_share``.
    """

    group = "system"
    live = True
    units = {
        **_SignalError.units,
        "share": "1",
        "duration": "s",
        "city_sigma": "x",
        "city_share": "1",
        "highest_share": "1",
    }
    share: float = 0.0
    duration: float = 10.0
    city_sigma: ArrayLike = 0.0
    city_share: float = 0.0
    highest_share: float = 0.9

    def __post_init__(self):
        super().__post_init__()
        _check_share(self.share, self.city_share, self.highest_share, self.duration)

    def _size(self, ctx: Context) -> np.ndarray:
        city = np.asarray(self.city_sigma) * ctx.env["reflections"][:, None]
        size = np.hypot(super()._size(ctx), city)
        floating = np.zeros(len(size), dtype=bool)
        share = _share(ctx, self.share, self.city_share, self.highest_share)
        rng = ctx.step_rng()
        for during, _ in _episodes(
            ctx, share, self.duration, lambda: rng.exponential(self.duration)
        ):
            floating[during] = True
        return size * floating[:, None]


@dataclass(frozen=True)
class FalseFix(Stage):
    """RTK that settles on a wrong solution and reports it as a good one.

    The position is then off by a constant amount, with standard deviation ``sigma``. This takes
    up ``share`` of the time, plus ``city_share`` times ``Environment.reflections``, up to
    ``highest_share``. Most last a few seconds and some last minutes; ``duration`` is the average,
    and ``typical`` the share of it that half of them stay below.
    """

    group = "system"
    live = True
    units = {
        "sigma": "x",
        "share": "1",
        "duration": "s",
        "city_share": "1",
        "highest_share": "1",
        "typical": "1",
    }
    sigma: ArrayLike
    share: float
    duration: float = 13.0
    city_share: float = 0.0
    highest_share: float = 0.9
    typical: float = 0.5  # as on a train

    def __post_init__(self):
        if not 0 < self.typical <= 1:
            raise ValueError("typical must be above 0 and at most 1")
        _check_share(self.share, self.city_share, self.highest_share, self.duration)

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        y = x.copy()
        spread = math.sqrt(-2 * math.log(self.typical))
        median = math.log(self.duration * self.typical)
        share = _share(ctx, self.share, self.city_share, self.highest_share)
        rng = ctx.step_rng()
        for during, begins in _episodes(
            ctx, share, self.duration, lambda: rng.lognormal(median, spread)
        ):
            if begins:
                ctx.memory["offset"] = np.asarray(self.sigma) * rng.standard_normal(x.shape[1])
            y[during] += ctx.memory["offset"]
        return y


@dataclass(frozen=True)
class SatelliteJumps(Stage):
    """Sudden small steps when the receiver gains or drops a satellite.

    One comes every ``interval`` seconds on average, with a random size, and fades away over
    ``fade`` seconds.
    """

    group = "environment"
    live = True
    units = {"sigma": "x", "interval": "s", "fade": "s"}
    sigma: ArrayLike
    interval: float
    fade: float = 60.0

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        step = 1 / ctx.rate
        jumps = ctx.step_rng("size").standard_normal(x.shape)
        jumps[ctx.step_rng("time").random(len(x)) >= -math.expm1(-step / self.interval)] = 0
        state = ctx.memory.get("state", np.zeros((1, x.shape[1])))
        faded, state = lfilter([1], [1, -np.exp(-step / self.fade)], jumps, axis=0, zi=state)
        ctx.memory["state"] = state
        return x + np.asarray(self.sigma) * faded


@dataclass(frozen=True)
class Spoofing(Stage):
    """An attacker's false signals move the position by ``Environment.spoofing``.

    In the velocity channel set ``rate`` to true, which adds the speed of that movement.
    """

    group = "environment"
    live = True
    rate: bool = False

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        offset = ctx.env["spoofing"]
        return x + (ctx.slope(offset) if self.rate else offset)


@dataclass(frozen=True)
class OperatingLimits(Stage):
    """No output when moving too fast, or when accelerating too hard if velocity is passed in."""

    group = "system"
    live = True
    units = {"speed": "m/s", "acceleration": "m/s^2"}
    speed: float
    acceleration: float = math.inf

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        return x

    def missing(self, ctx: Context) -> np.ndarray:
        if "velocity" not in ctx.clean:
            velocity = ctx.slope(ctx.clean["position"])
            return np.linalg.norm(velocity, axis=1) > self.speed
        velocity = ctx.clean["velocity"]
        acceleration = np.linalg.norm(ctx.slope(velocity), axis=1)
        too_fast = np.linalg.norm(velocity, axis=1) > self.speed
        return too_fast | (acceleration > self.acceleration)


@dataclass(frozen=True)
class SignalLoss(Stage):
    """No output while the signals are too weak or hidden, and until the receiver has recovered.

    The fix is lost while ``Environment.sky_mask`` is above ``limit``, or while
    ``Environment.jamming`` and ``Environment.signal_loss`` together are above ``jamming_limit``
    (dB), and for ``recovery`` seconds afterwards. ``start_up`` is how long the first fix takes,
    if the receiver is switched on when the data starts. Put the same settings in every channel.

    For the first ``coast`` seconds without signals the receiver keeps going in a straight line
    at its last speed. In the velocity channel set ``rate`` to true, which holds the velocity.

    The first readings after a loss are worse, by a random error of size ``settling_error`` that
    fades over ``settling_time``.
    """

    group = "environment"
    live = True
    units = {
        "limit": "rad",
        "recovery": "s",
        "jamming_limit": "1",
        "start_up": "s",
        "settling_error": "x",
        "settling_time": "s",
        "coast": "s",
    }
    limit: float
    recovery: float = 0.0
    jamming_limit: float = math.inf
    start_up: float = 0.0
    settling_error: ArrayLike = 0.0
    settling_time: float = 10.0
    coast: float = 0.0
    rate: bool = False

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        lost = (ctx.env["sky_mask"] > self.limit) | (_weakening(ctx) > self.jamming_limit)
        starting = ctx.elapsed < self.start_up - 1e-9
        now = ctx.memory.setdefault("now", _Reception())
        missing, y = np.zeros(len(x), dtype=bool), x.copy()
        ctx.memory["missing"] = missing
        if now.settled is None and now.lost_at == -math.inf and not (lost | starting).any():
            now.fix = True
            now.remember(self, x, ctx, -1)
            return y
        settling, since = np.zeros_like(x), np.zeros(len(x))
        rng = ctx.step_rng()
        most = round(self.coast * ctx.rate)  # steps
        for i, time in enumerate(ctx.t.tolist()):
            if lost[i]:
                if not now.lost:
                    # Only a receiver that had a fix can keep going without signals.
                    now.coast = most if now.fix else 0
                    if i:
                        now.remember(self, x, ctx, i - 1)
                if now.coast:
                    now.coast -= 1
                    y[i] = now.value + now.speed * (time - now.time)
                else:
                    now.lost_at = time
            now.lost = bool(lost[i])
            fix = not (starting[i] or time - now.lost_at < self.recovery - 1e-9)
            fix = fix and now.lost_at != time
            if fix and now.fix is False:  # each return of the signal draws an error
                size = np.asarray(self.settling_error) * rng.standard_normal(3)
                now.settled = time, size
            now.fix, missing[i] = fix, not fix
            if fix and now.settled:
                since[i], settling[i] = time - now.settled[0], now.settled[1]
        if not lost[-1]:
            now.remember(self, x, ctx, -1)
        return y + np.exp(-since / self.settling_time)[:, None] * settling

    def missing(self, ctx: Context) -> np.ndarray:
        return ctx.memory["missing"]


@dataclass
class _Reception:
    """How a receiver is doing, one step after the other."""

    fix: bool | None = None  # whether it had one in the last step; None before the first
    lost: bool = False  # whether the signals were gone in the last step
    lost_at: float = -math.inf  # the last time that it had no signals and didn't keep going
    coast: int = 0  # for how many more steps it can keep going without signals
    # When it last found the signals again, and how far off it was then.
    settled: tuple[float, np.ndarray] | None = None
    # The last step with signals, from which it keeps going.
    time: float = 0.0
    value: ArrayLike = 0.0
    speed: ArrayLike = 0.0
    position: np.ndarray | None = None

    def remember(self, stage: SignalLoss, x: np.ndarray, ctx: Context, i: int) -> None:
        self.time, self.value = float(ctx.t[i]), x[i].copy()
        if stage.rate:
            return
        if "velocity" in ctx.clean:
            self.speed = ctx.clean["velocity"][i].copy()
            return
        i = i % len(x)
        position = ctx.clean["position"]
        before = position[i - 1] if i else self.position
        self.speed = 0.0 if before is None else (position[i] - before) * ctx.rate
        self.position = position[i].copy()


@dataclass(frozen=True)
class CourseHold(Stage):
    """Below a certain speed the receiver keeps reporting its last direction of travel.

    It affects programs that read speed and course, as in NMEA and MAVLink messages. The speed
    stays right, but the velocity points the wrong way.
    """

    group = "system"
    live = True
    units = {"below": "x"}
    below: float

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        speed = np.hypot(x[:, 0], x[:, 1])
        moving = speed >= self.below
        before = ctx.memory.get("course", np.array([0.0, 1.0]))  # north, until it has moved
        if moving.any():
            latest = np.flatnonzero(moving)[-1]
            ctx.memory["course"] = x[latest, :2] / speed[latest]
        if moving.all():
            return x
        # Index of the latest moving sample.
        last = np.maximum.accumulate(np.where(moving, np.arange(len(x)), -1))
        direction = np.tile(before, (len(x), 1))
        known = last >= 0
        direction[known] = x[last[known], :2] / speed[last[known], None]
        y = x.copy()
        y[~moving, :2] = (speed[:, None] * direction)[~moving]
        return y
