"""What describes the pixels of an event camera."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .frame import FrameContext


@dataclass(frozen=True)
class Pixels:
    """One value for each pixel, as (h, w). Stages under ``pixels`` return a changed copy.

    A pixel follows the logarithm of the light, so a change of 0.1 is about 10 % more light.
    ``lux`` always means light that falls on the sensor itself, behind the lens.
    """

    brighter: np.ndarray  # rise of the logarithm that gives an event; infinite for a dead pixel
    darker: np.ndarray  # drop that gives one, as a positive number
    leak: np.ndarray  # how fast the logarithm seems to rise when nothing changes, 1/s
    leak_light: np.ndarray  # the same, for each lux
    dark: np.ndarray  # light that a pixel in complete darkness seems to see, lux
    speed: np.ndarray  # highest frequency that the pixel follows, for each lux, Hz
    top_speed: np.ndarray  # limit of that frequency in bright light, Hz
    noise: np.ndarray  # variance of the logarithm for each Hz of that frequency, times lux
    floor: np.ndarray  # standard deviation of the noise that is left in bright light
    dead_time: np.ndarray  # how long a pixel is blind after an event, s

    @classmethod
    def ideal(cls, shape: tuple[int, int], brighter: float, darker: float) -> Pixels:
        """Pixels that are all the same, react at once and have no noise."""

        def all_of(x: float) -> np.ndarray:
            return np.full(shape, x, dtype=np.float32)

        zero = all_of(0)
        return cls(
            brighter=all_of(brighter),
            darker=all_of(darker),
            leak=zero,
            leak_light=zero,
            dark=all_of(1e-6),
            speed=all_of(np.inf),
            top_speed=all_of(np.inf),
            noise=zero,
            floor=zero,
            dead_time=zero,
        )


@dataclass(frozen=True)
class MomentContext(FrameContext):
    """Context for one moment between two images. ``exposure`` is the time since the last one."""

    travel: np.ndarray = field(kw_only=True)  # (3,) m that the camera has moved since the start
    blown: np.ndarray = field(default_factory=lambda: np.zeros(3), kw_only=True)  # the wind, too
