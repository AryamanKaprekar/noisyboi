"""Errors from the electronics and the path from the sensor to the user's program."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import butter, sosfilt, sosfilt_zi

from ..core.memory import Memory
from ..core.params import Param, resolve
from ..core.stage import Context, Stage


@dataclass(frozen=True)
class Bandwidth(Stage):
    """The sensor's low-pass filter. It smooths noise and also delays the signal."""

    group = "system"
    live = True
    units = {"cutoff": "Hz"}
    cutoff: float  # -3 dB, Hz
    order: int = 2

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        if self.cutoff >= ctx.rate / 2:
            raise ValueError(
                f"A {self.cutoff:g} Hz filter cannot run at {ctx.rate:g} Hz; "
                f"set internal_rate above {2 * self.cutoff:g}"
            )
        if "filter" not in ctx.memory:
            sos = butter(self.order, self.cutoff, fs=ctx.rate, output="sos")
            ctx.memory["filter"] = sos, sosfilt_zi(sos)[:, :, None] * x[0]
        sos, state = ctx.memory["filter"]
        y, state = sosfilt(sos, x, axis=0, zi=state)
        ctx.memory["filter"] = sos, state
        return y


@dataclass(frozen=True)
class Averaging(Stage):
    """Slows the output down by averaging the sensor's own readings, instead of skipping some.

    ``rate`` is how often the sensor takes a reading. Each output is the average of those since
    the output before it.
    """

    group = "system"
    live = True
    units = {"rate": "Hz"}
    rate: float

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        n = max(1, round(ctx.rate / ctx.output_rate))
        past = ctx.memory.get("past", x[:1])[-n:]
        past = np.vstack([np.repeat(past[:1], n - len(past), axis=0), past])
        ctx.memory["past"] = np.vstack([past, x])[-n:]
        if ctx.output_rate > 0.75 * self.rate:
            return x
        total = np.cumsum(np.vstack([past, x]), axis=0)
        return (total[n:] - total[:-n]) / n


@dataclass(frozen=True)
class Saturation(Stage):
    """Clips at the measurement range. Put it before ``Bandwidth``.

    Real sensors clip the raw signal and filter it afterwards. Vibration beyond the range then
    also pulls the average towards zero, so gravity itself reads too low.
    """

    group = "system"
    live = True
    units = {"limit": "x"}
    limit: ArrayLike

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        return np.clip(x, -np.asarray(self.limit), np.asarray(self.limit))


@dataclass(frozen=True)
class Quantization(Stage):
    """Rounds to the nearest digital step."""

    group = "system"
    live = True
    units = {"step": "x"}
    step: ArrayLike

    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray:
        return np.round(x / self.step) * self.step


@dataclass(frozen=True)
class Transport:
    """Clock, delay and lost packets. Shared by all channels of a device.

    It changes timestamps and which packets arrive, never the measured values. The clock's
    offset and drift can be ``Random``; they are drawn once per run.
    """

    units: ClassVar[Mapping[str, str]] = {
        "clock_offset": "s",
        "clock_drift": "1",
        "timestamp_jitter": "s",
        "delay": "s",
        "delay_jitter": "s",
        "dropout": "1",
    }

    clock_offset: Param = 0.0  # s
    clock_drift: Param = 0.0  # fraction, so 20e-6 is 20 ppm fast
    timestamp_jitter: float = 0.0  # s, standard deviation
    delay: float = 0.0  # s, the minimum
    delay_jitter: float = 0.0  # s, mean of the exponentially distributed extra delay
    dropout: float = 0.0  # fraction of packets lost
    burst: float = 1.0  # mean number of packets lost in a row

    def __post_init__(self):
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be at least 0 and below 1")
        if self.burst < 1 or self._loss_chance() > 1:
            raise ValueError("burst must be at least 1, and longer for such a high dropout")
        if min(self.delay, self.delay_jitter, self.timestamp_jitter) < 0:
            raise ValueError("delay and jitter cannot be negative")

    def draw(self, rng: np.random.Generator) -> Transport:
        """A copy with this run's clock offset and drift filled in."""
        offset, drift = (float(resolve(p, rng, ())) for p in (self.clock_offset, self.clock_drift))
        return replace(self, clock_offset=offset, clock_drift=drift)

    def _loss_chance(self) -> float:
        """Chance of losing a packet right after one that arrived."""
        return self.dropout / (self.burst * (1 - self.dropout))

    def apply(
        self,
        t: np.ndarray,
        rng: np.random.Generator | None = None,
        memory: Memory | None = None,
        lost: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the reported timestamps, the arrival times and which packets arrived.

        Call ``draw`` first if the clock has ``Random`` settings. Pass a ``memory`` instead of
        ``rng`` to go on with the packets of a live sensor. ``lost`` says whether the packet before
        these was lost, if that is known, so that a gap can go on.
        """
        n = len(t)
        if memory is None:
            memory, rngs = {"lost": lost}, (rng, rng, rng)
        else:
            rngs = [memory.rng(name) for name in ("jitter", "extra", "chance")]
        jitter, extra = rngs[0].standard_normal(n), rngs[1].standard_exponential(n)
        chance = rngs[2].random(n)
        if not n:
            return t, t, np.ones(0, dtype=bool)
        since = t - memory.setdefault("start", t[0])
        stamps = t + self.clock_offset + self.clock_drift * since
        stamps = stamps + self.timestamp_jitter * jitter
        # Packets queue behind each other, so none overtakes an earlier one.
        arrival = np.maximum.accumulate(t + self.delay + self.delay_jitter * extra)
        arrival = np.maximum(arrival, memory.get("arrival", -np.inf))
        memory["arrival"] = arrival[-1]
        delivered = np.ones(n, dtype=bool)
        if self.dropout:
            lost = memory.get("lost")
            start, stay = self._loss_chance(), 1 - 1 / self.burst
            for i in range(n):
                limit = self.dropout if lost is None else stay if lost else start
                lost = chance[i] < limit
                delivered[i] = not lost
            memory["lost"] = lost
        return stamps, arrival, delivered
