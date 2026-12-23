import numpy as np
import pytest

from noisyboi.units import G


@pytest.fixture
def motion():
    """20 s at 200 Hz of a sensor that turns and shakes gently."""
    t = np.arange(4000) / 200
    gyro = np.column_stack([np.sin(t), 0.5 * np.cos(2 * t), 0.1 * t])
    accel = np.column_stack([np.sin(3 * t), np.cos(t), G + 0.2 * np.sin(5 * t)])
    return t, gyro, accel


@pytest.fixture
def still():
    def make(seconds, rate):
        t = np.arange(int(seconds * rate)) / rate
        return t, np.zeros((len(t), 3)), np.tile([0, 0, G], (len(t), 1))

    return make
