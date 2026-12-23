"""Tools for checking noise against a datasheet or a real recording."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def allan_deviation(x: ArrayLike, rate: float, points: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Overlapping Allan deviation of each column of a still recording.

    Returns the averaging times in seconds and the deviation, in the units of ``x``. White noise
    of one-sided density d reads d / sqrt(2) at 1 s.
    """
    x = np.asarray(x, dtype=float)
    x = x[:, None] if x.ndim == 1 else x
    n = len(x)
    if n < 9:
        raise ValueError("The Allan deviation needs at least 9 samples")
    if not np.all(np.isfinite(x)):
        raise ValueError("x has lost packets (NaN); simulate it with dropout set to 0")
    sizes = np.unique(np.geomspace(1, n // 9 or 1, points).astype(int))
    # Removing the mean first keeps the running sum small, and so precise.
    total = np.vstack([np.zeros(x.shape[1]), np.cumsum(x - x.mean(axis=0), axis=0)])
    result = []
    for m in sizes:
        second = total[2 * m :] - 2 * total[m:-m] + total[: -2 * m]
        result.append(np.sqrt(np.mean(second**2, axis=0) / 2) / m)
    return sizes / rate, np.array(result)
