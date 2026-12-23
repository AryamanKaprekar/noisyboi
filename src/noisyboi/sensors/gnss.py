"""Satellite navigation receiver (GPS and similar systems)."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..core.sensor import ChannelSpec, Sensor


@dataclass(frozen=True)
class GNSS(Sensor):
    """Channels: ``position`` in m and ``velocity`` in m/s, both along east, north and up.

    Position is relative to any fixed point nearby. ``geo.geodetic_to_enu`` converts latitude,
    longitude and height to it, and ``geo.enu_to_geodetic`` converts the result back. Pass the
    motion of the antenna, not of the vehicle's centre.
    """

    specs = {
        "position": ChannelSpec(3, "m"),
        "velocity": ChannelSpec(3, "m/s"),
    }

    def check(self, clean: Mapping[str, np.ndarray]) -> None:
        position = clean.get("position")
        if position is not None and np.median(np.linalg.norm(position, axis=1)) > 1e6:
            warnings.warn(
                "position is over 1000 km from its origin; it should be east, north and up in "
                "metres from a point nearby (see geo.geodetic_to_enu)",
                stacklevel=3,
            )
