"""The fine internal time grid on which the sensor physics is simulated."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Timebase:
    """A uniform grid covering the input, and which of its points the sensor outputs."""

    t_in: np.ndarray
    t: np.ndarray
    rate: float
    keep: np.ndarray
    t_out: np.ndarray

    @classmethod
    def build(
        cls, t: np.ndarray, internal_rate: float | None, output_rate: float | None
    ) -> Timebase:
        t = np.asarray(t, dtype=float)
        if t.ndim != 1 or len(t) < 2:
            raise ValueError("t must be a 1-D array with at least two samples")
        if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
            raise ValueError("t must be finite and strictly increasing, in seconds")
        step = (t[-1] - t[0]) / (len(t) - 1)
        uniform = t[0] + step * np.arange(len(t))
        if np.max(np.abs(t - uniform)) > 0.1 * step:
            raise ValueError(
                "t must be evenly spaced; resample the data to a fixed rate and split it at gaps"
            )
        factor = max(1, math.ceil((internal_rate or 0) * step - 1e-6))
        rate = factor / step
        grid = t[0] + np.arange((len(t) - 1) * factor + 1) / rate
        if output_rate is None:
            keep, t_out = np.arange(len(t)) * factor, t
        else:
            if output_rate > rate * (1 + 1e-6):
                raise ValueError(f"output_rate {output_rate:g} exceeds the internal {rate:g} Hz")
            count = math.floor((t[-1] - t[0]) * output_rate + 1e-6) + 1
            # The sensor reports its latest internal value at each output instant.
            keep = np.floor(np.arange(count) * (rate / output_rate) + 1e-6).astype(int)
            t_out = grid[keep]
        return cls(uniform, grid, rate, keep, t_out)

    def upsample(self, x: np.ndarray) -> np.ndarray:
        if len(self.t) == len(self.t_in):
            return x.copy()
        return np.column_stack([np.interp(self.t, self.t_in, column) for column in x.T])
