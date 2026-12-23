"""Running a sensor step by step, beside a simulation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from .environment import Environment
from .memory import Memory
from .random import stream
from .stage import Context

if TYPE_CHECKING:
    from .sensor import Result, Sensor

_MOST_STEPS = 5_000_000  # in one call


class LiveRun:
    """Everything a live sensor remembers since it was switched on.

    The physics runs on a fixed time grid at ``internal_rate``. Each call moves it on to the time
    of the new data, so the calls need not be evenly spaced.
    """

    def __init__(self, sensor: Sensor):
        self.sensor = sensor
        self.rate = float(sensor.internal_rate)
        self.memory = Memory(sensor.seed, rate=self.rate)
        self.transport = sensor.transport.draw(stream(sensor.seed, "clock"))
        self.start: float | None = None
        self.steps = 0  # of the time grid that are done
        self.outputs: dict[float, int] = {}  # how many each output rate has given
        self.last_t = -math.inf
        self.last: dict[str, np.ndarray] = {}
        self.unchecked: list[dict[str, np.ndarray]] | None = []

    def apply(self, t: ArrayLike, clean: Mapping[str, ArrayLike], env: Environment) -> Result:
        from .sensor import Result

        t, arrays = self._read(t, clean)
        first = self.start is None
        if first:
            self.start = float(t[0])
            self.last_t, self.last = self.start, {k: x[0] for k, x in arrays.items()}
        done = math.floor((t[-1] - self.start) * self.rate + 1e-3) + 1
        if done - self.steps > _MOST_STEPS:
            raise ValueError(f"t jumped by {t[-1] - self.last_t:g}; it must be in seconds")
        grid = self.start + np.arange(self.steps, done) / self.rate
        times = np.concatenate([[self.last_t], t])
        truth = {}
        for name, x in arrays.items():
            known = np.vstack([self.last[name], x])
            truth[name] = np.column_stack([np.interp(grid, times, c) for c in known.T])

        # Which steps come out: at the sensor's own rate, or the latest one at each time passed in.
        latest = np.floor((t - self.start) * self.rate + 1e-3).astype(int)
        latest = np.unique(latest[latest >= self.steps]) - self.steps
        pace = self.rate if first and len(t) == 1 else (len(t) - first) / (t[-1] - self.last_t)
        keeps = {}
        for rate in {self.sensor.channels[name].output_rate for name in arrays}:
            keeps[rate] = latest if rate is None else self._due(rate, done)
        ctx = Context(
            t=grid,
            rate=self.rate,
            clean=truth,
            env=env.step(grid, self.memory.part("environment")) if len(grid) else {},
            rng=self.memory.rng("unused"),
            live=True,
            start=self.start,
        )
        self._check(arrays, t[-1])
        self.steps, self.last_t = done, float(t[-1])
        self.last = {k: x[-1] for k, x in arrays.items()}
        links = {
            rate: self.transport.apply(grid[keep], memory=self.memory.part("transport", str(rate)))
            for rate, keep in keeps.items()
        }
        return Result(
            {
                name: self.sensor._measure(
                    name,
                    x,
                    ctx,
                    keep=keeps[rate],
                    t_out=grid[keeps[rate]],
                    link=links[rate],
                    output_rate=rate or pace,
                    seed=self.sensor.seed,
                    memories=self.memory.part,
                )
                for name, x in truth.items()
                for rate in [self.sensor.channels[name].output_rate]
            }
        )

    def _read(
        self, t: ArrayLike, clean: Mapping[str, ArrayLike]
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """The input as rows, whether it is one reading or several."""
        t = np.asarray(t, dtype=float)
        one = t.ndim == 0
        t = np.atleast_1d(t)
        if t.ndim != 1 or not len(t):
            raise ValueError("t must be one time, or a 1-D array of them")
        if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
            raise ValueError("t must be finite and strictly increasing, in seconds")
        if t[0] <= self.last_t:
            raise ValueError(
                f"t is {t[0]:g} s, but this live sensor is already at {self.last_t:g} s. Pass "
                "each time once, and call reset() when your simulation starts again"
            )
        if self.last and clean.keys() != self.last.keys():
            raise ValueError(f"Pass the same channels in every step: {list(self.last)}")
        arrays = {}
        for name, x in clean.items():
            x = np.asarray(x, dtype=float)
            axes = self.sensor.specs[name].axes
            wanted = (axes,) if one else (len(t), axes)
            if axes == 1 and x.shape == wanted[:-1]:
                x = x[..., None]
            if x.shape != wanted:
                raise ValueError(f"{name} must have shape {wanted} to match t, got {x.shape}")
            if not np.all(np.isfinite(x)):
                raise ValueError(f"{name} contains NaN or infinity")
            arrays[name] = x.reshape(len(t), axes)
        return t, arrays

    def _due(self, rate: float, done: int) -> np.ndarray:
        """The new steps at which a sensor with its own output rate reports."""
        gap = self.rate / rate
        given = self.outputs.get(rate, 0)
        most = math.ceil(done / gap) + 1
        steps = np.floor(np.arange(given, max(most, given)) * gap + 1e-6).astype(int)
        steps = steps[steps < done]
        self.outputs[rate] = given + len(steps)
        return steps - self.steps

    def _check(self, arrays: dict[str, np.ndarray], now: float) -> None:
        """Look for wrong units once, after a second, as one reading says little."""
        if self.unchecked is None:
            return
        self.unchecked.append(arrays)
        if now - self.start >= 1:
            seen, self.unchecked = self.unchecked, None
            self.sensor.check({k: np.vstack([a[k] for a in seen]) for k in arrays})
