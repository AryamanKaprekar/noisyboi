"""Error coefficients that are either known or drawn at random for each run."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class Random:
    """A coefficient drawn once per run and axis from a normal distribution.

    Use it when a datasheet gives a tolerance ("offset +/-20 mg") instead of a value.
    """

    sigma: ArrayLike
    mean: ArrayLike = 0.0


Param = ArrayLike | Random


def resolve(param: Param, rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Return the coefficient as an array of ``shape``, drawing it if it is ``Random``."""
    if isinstance(param, Random):
        return np.asarray(param.mean) + np.asarray(param.sigma) * rng.standard_normal(shape)
    return np.broadcast_to(np.asarray(param, dtype=float), shape).copy()
