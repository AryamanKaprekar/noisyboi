"""What errors and surroundings remember between the steps of a live sensor."""

from __future__ import annotations

import copy
from collections.abc import Callable

import numpy as np
from scipy.signal import lfilter

from .random import stream


class Memory(dict):
    """A dictionary that lasts for a whole run, with random numbers that go on between steps.

    ``rate`` is how many time steps there are in a second.
    """

    def __init__(self, seed: int, *names: str, rate: float):
        super().__init__()
        self.rate = rate
        self._seed, self._names = seed, names
        self._rngs: dict[str, np.random.Generator] = {}
        self._parts: dict[tuple[str, ...], Memory] = {}
        self._first: tuple[np.random.Generator, dict] | None = None

    def part(self, *names: str) -> Memory:
        """A memory of its own for something smaller, always the same one for the same names."""
        if names not in self._parts:
            self._parts[names] = Memory(self._seed, *self._names, *names, rate=self.rate)
        return self._parts[names]

    def rng(self, name: str = "") -> np.random.Generator:
        """Random numbers that are new in every step. Each name has its own."""
        if name not in self._rngs:
            self._rngs[name] = stream(self._seed, *self._names, "live", name)
        return self._rngs[name]

    def repeating_rng(self) -> np.random.Generator:
        """Random numbers that are the same in every step, for what belongs to the device."""
        if self._first is None:
            rng = stream(self._seed, *self._names)
            self._first = rng, copy.deepcopy(rng.bit_generator.state)
        rng, state = self._first
        rng.bit_generator.state = state
        return rng

    def drift(self, n: int, time_constant: float, columns: int) -> np.ndarray:
        """The next ``n`` rows of values that wander around zero, with a deviation of one."""
        rng = self.rng("drift")
        last = self["drift"] if "drift" in self else rng.standard_normal(columns)
        keep = np.exp(-1 / (self.rate * time_constant))
        pushes = np.sqrt(1 - keep**2) * rng.standard_normal((n, columns))
        out = lfilter([1], [1, -keep], pushes, axis=0, zi=keep * last[None])[0]
        self["drift"] = out[-1]
        return out

    def noise(self, n: int, half: int, make: Callable[[int], np.ndarray]) -> np.ndarray:
        """The next ``n`` rows of noise that never ends, joined from blocks.

        ``make`` returns a new block with a given number of rows. Each fades in over ``half`` rows
        while the one before fades out, which keeps the strength and the spectrum.
        """
        parts = []
        while n:
            ready = self.get("ready")
            if ready is None or not len(ready):
                fade = np.sin(np.pi / 2 * (np.arange(half) + 0.5) / half)[:, None]
                old = self["old"] if "old" in self else make(2 * half)[half:]
                new = make(2 * half)
                ready, self["old"] = old * fade[::-1] + new[:half] * fade, new[half:]
            parts.append(ready[:n])
            n -= len(parts[-1])
            self["ready"] = ready[len(parts[-1]) :]
        return np.concatenate(parts)
