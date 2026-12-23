"""Heat radiation: from temperatures to what a thermal camera collects, and back."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .frame import FrameContext

ZERO = 273.15  # K at 0 degrees C
_REFERENCE = 25.0  # degrees C
_LOWEST, _HIGHEST = -150.0, 1500.0


@dataclass(frozen=True)
class Band:
    """The wavelengths that a camera sees, in m.

    ``radiation`` turns degrees C into collected radiation, by Planck's law. It is scaled so that
    one more unit is one more degree at 25 degrees C, so noise can be given in kelvin. Hot things
    radiate far more for each degree, and cold ones less.
    """

    shortest: float
    longest: float

    @cached_property
    def _table(self) -> tuple[np.ndarray, np.ndarray]:
        celsius = np.concatenate([np.arange(_LOWEST, 200, 0.25), np.arange(200, _HIGHEST + 1, 2.0)])
        wave = np.linspace(self.shortest, self.longest, 101)

        def planck(t: np.ndarray) -> np.ndarray:
            power = wave**-5 / np.expm1(0.014387769 / (wave * (np.asarray(t)[..., None] + ZERO)))
            return power.sum(axis=-1)

        slope = (planck(_REFERENCE + 0.5) - planck(_REFERENCE - 0.5)).item()
        return celsius, planck(celsius) / slope

    def radiation(self, celsius: np.ndarray | float) -> np.ndarray:
        return np.interp(celsius, *self._table).astype(np.float32)

    def celsius(self, radiation: np.ndarray | float) -> np.ndarray:
        """The temperature of a perfect radiator that sends out this much."""
        return np.interp(radiation, *self._table[::-1]).astype(np.float32)


@dataclass(frozen=True, kw_only=True)
class ThermalContext(FrameContext):
    """Context for one frame of a thermal camera.

    The camera now and then looks at its own shutter, to correct what differs between pixels.
    ``since`` is the time since then, and ``heated`` how much warmer the camera is now. Use
    ``correction_rng()`` for errors that change with each correction.
    """

    band: Band
    time_constant: float  # s
    since: float  # s
    heated: float  # K
    correction: int  # differs between corrections
    shutter: float  # degrees C, at the last correction

    def correction_rng(self) -> np.random.Generator:
        return np.random.default_rng([int(self.rng.integers(2**63)), self.correction])

    def radiation(self, name: str) -> float:
        """What something with a temperature from the environment sends out."""
        return float(self.band.radiation(self.env[name].mean()))
