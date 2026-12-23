"""The interface that every error model implements."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar, Literal

import numpy as np

Group = Literal["intrinsic", "environment", "system"]


@dataclass(frozen=True)
class Context:
    """What a stage may know besides the signal it is changing."""

    t: np.ndarray  # (n,) uniform internal time grid, s
    rate: float  # Hz
    clean: Mapping[str, np.ndarray]  # true signal of every channel that was passed in
    env: Mapping[str, np.ndarray]  # every Environment quantity, by name
    rng: np.random.Generator  # private to this stage
    output_rate: float | None = field(default=None, kw_only=True)  # Hz, of this channel
    live: bool = field(default=False, kw_only=True)  # whether the data comes step by step
    start: float | None = field(default=None, kw_only=True)  # when a live sensor was switched on
    memory: dict = field(default_factory=dict, kw_only=True)  # of this stage, kept between steps

    @property
    def elapsed(self) -> np.ndarray:
        """Time since the sensor was switched on, which is taken to be the first sample."""
        return self.t - (self.t[0] if self.start is None else self.start)

    def for_stage(self, rng: np.random.Generator, memory: dict) -> Context:
        """A copy with what is private to one stage. Much faster than ``dataclasses.replace``."""
        ctx = copy.copy(self)
        ctx.__dict__.update(rng=rng, memory=memory)
        return ctx

    def step_rng(self, name: str = "") -> np.random.Generator:
        """Random numbers for noise. In a live sensor these are new in every step.

        ``rng`` repeats there, so use that one for what belongs to the device, such as a bias.
        Give each kind of number its own ``name`` if you need several.
        """
        return self.memory.rng(name) if self.live else self.rng

    def slope(self, x: np.ndarray, name: str = "slope") -> np.ndarray:
        """How fast ``x`` changes, per second. A live sensor can only look back.

        Give each signal its own ``name`` if you need several in one stage.
        """
        if not self.live:
            return np.gradient(x, self.t, axis=0)
        before = self.memory.get(name, x[0])
        self.memory[name] = x[-1]
        return np.diff(x, axis=0, prepend=before[None]) * self.rate

    def need(self, channel: str, stage: Stage) -> np.ndarray:
        """The true signal of another channel, or a clear error if it was not passed in."""
        if channel not in self.clean:
            raise ValueError(f"{stage.name} needs clean {channel} data; pass it or drop the stage")
        return self.clean[channel]


class Stage(ABC):
    """One piece of sensor physics. Subclass it, set ``group``, and return the changed signal.

    ``x`` has shape (samples, axes) and must not be modified in place.

    ``units`` lets configuration files give a parameter in any unit and catches wrong ones. It
    maps the parameter to a unit in which ``x`` stands for the channel's own unit, for example
    ``{"density": "x/sqrt(Hz)"}``.

    ``live`` says that ``apply`` also works when the data comes in pieces, for live sensors. It
    must then take noise from ``ctx.step_rng()`` and keep what it needs later in ``ctx.memory``.
    """

    group: ClassVar[Group]
    live: ClassVar[bool] = False
    units: ClassVar[Mapping[str, str]] = {}

    @property
    def name(self) -> str:
        return type(self).__name__

    @abstractmethod
    def apply(self, x: np.ndarray, ctx: Context) -> np.ndarray: ...

    def missing(self, ctx: Context) -> np.ndarray | None:
        """Override to say when the sensor has nothing to report, as a boolean per time step.

        It is called after ``apply``, with the same ``ctx.memory``.
        """
        return None
