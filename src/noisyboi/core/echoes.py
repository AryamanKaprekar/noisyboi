"""What a stage may know about the echoes of a radar."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from .scan import ScanContext
from .stage import Stage

# Columns of the ``echo`` channel.
RANGE, AZIMUTH, ELEVATION, SPEED, STRENGTH, NOISE = range(6)


class Echoes(NamedTuple):
    """Echoes that an ``EchoSource`` adds, one row each.

    ``rows`` has the six columns of the ``echo`` channel. ``source`` is the row of the echo that
    each one derives from, or -1 for none.
    """

    rows: np.ndarray
    source: np.ndarray


@dataclass(frozen=True)
class EchoContext(ScanContext):
    """Context with one row per echo, or per detection once the radar has made these.

    The scene is the same everywhere: ``points``, ``velocities`` and ``walls`` as passed in.
    ``source`` is the row in ``points`` that an echo comes from, or -1, and ``cause`` says how:
    "object", or the ``cause`` of the stage that added it.
    """

    points: np.ndarray = field(kw_only=True)  # (m, 3) m
    velocities: np.ndarray = field(kw_only=True)  # (m, 3) over the ground, m/s, sensor axes
    walls: tuple = field(kw_only=True)
    source: np.ndarray = field(kw_only=True)  # (n,)
    cause: np.ndarray = field(kw_only=True)  # (n,) text
    speed: np.ndarray = field(kw_only=True)  # (n,) away from the sensor, m/s
    wavelength: float = field(kw_only=True)  # m
    cell: tuple[float, float, float] = field(kw_only=True)  # range (m), azimuth, elevation (rad)
    beam_height: float = field(kw_only=True)  # rad
    reach: float = field(kw_only=True)  # furthest range, m
    view: float = field(kw_only=True)  # half of the width of the view, rad
    height: float | None = field(kw_only=True)  # of the radar above the ground, m
    weakest: float = 0.01  # echoes below this strength can be ignored


class EchoSource(Stage):
    """A stage for the ``echo`` channel of a radar that adds echoes, such as ghost objects.

    Subclass it, set ``cause``, and return the new echoes from ``more``. Later stages also
    apply to them.
    """

    cause = "ghost"

    def apply(self, x: np.ndarray, ctx: EchoContext) -> np.ndarray:
        return x

    def more(self, x: np.ndarray, ctx: EchoContext) -> Echoes | None:
        """The echoes to add, or None."""
        return None
