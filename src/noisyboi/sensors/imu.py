"""Inertial measurement unit with any mix of gyroscope, accelerometer and magnetometer."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..core.sensor import ChannelSpec, Sensor


@dataclass(frozen=True)
class IMU(Sensor):
    """Channels: ``gyro`` in rad/s, ``accel`` in m/s^2 and ``mag`` in tesla.

    ``accel`` is what an ideal accelerometer reads, so it includes gravity: a level sensor at
    rest reads +9.81 on its upward axis. ``mag`` is the Earth's field along the sensor's axes.
    """

    specs = {
        "gyro": ChannelSpec(3, "rad/s"),
        "accel": ChannelSpec(3, "m/s^2"),
        "mag": ChannelSpec(3, "T"),
    }

    def check(self, clean: Mapping[str, np.ndarray]) -> None:
        typical = {name: np.median(np.linalg.norm(x, axis=1)) for name, x in clean.items()}
        if typical.get("accel", 9.8) < 1:
            warnings.warn(
                "accel is mostly close to zero; it should be in m/s^2 and include gravity",
                stacklevel=3,
            )
        if typical.get("mag", 0) > 1e-3:
            warnings.warn(
                "mag is far stronger than the Earth's field; it should be in tesla "
                "(multiply microtesla by units.UT)",
                stacklevel=3,
            )
