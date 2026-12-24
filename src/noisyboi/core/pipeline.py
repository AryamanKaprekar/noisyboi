"""An ordered chain of stages."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable

import numpy as np

from .random import stream
from .stage import Context, Group, Stage


class Pipeline:
    """Applies stages in order and records what each one added.

    Pipelines are immutable: the editing methods return a new one.
    """

    def __init__(self, stages: Iterable[Stage] = ()):
        self.stages = tuple(stages)
        names = [s.name for s in self.stages]
        if len(set(names)) != len(names):
            raise ValueError(f"Stage names must be unique, got {names}")

    def __repr__(self) -> str:
        return "Pipeline([\n" + "".join(f"    {s!r},\n" for s in self.stages) + "])"

    def _index(self, name: str) -> int:
        names = [s.name for s in self.stages]
        if name not in names:
            raise KeyError(f"No stage named {name!r}; this pipeline has {names}")
        return names.index(name)

    def replace(self, stage: Stage, name: str | None = None) -> Pipeline:
        """Swap out the stage called ``name`` (by default, the one with the same name)."""
        i = self._index(name or stage.name)
        return Pipeline([*self.stages[:i], stage, *self.stages[i + 1 :]])

    def insert_after(self, name: str, stage: Stage) -> Pipeline:
        i = self._index(name) + 1
        return Pipeline([*self.stages[:i], stage, *self.stages[i:]])

    def without(self, *names: str) -> Pipeline:
        drop = {self._index(n) for n in names}
        return Pipeline(s for i, s in enumerate(self.stages) if i not in drop)

    def only(self, wanted: Collection[Group | str]) -> Pipeline:
        """Keep the errors of these groups or with these names."""
        return Pipeline(s for s in self.stages if s.group in wanted or s.name in wanted)

    def run(
        self,
        x: np.ndarray,
        ctx: Context,
        keep: np.ndarray,
        seed: int,
        channel: str,
        memories: Callable[[str, str], dict] | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Return the signal at the ``keep`` indices and each stage's contribution there.

        ``memories`` gives the memory of a stage by channel and name. By default it starts empty.
        """
        contributions = {}
        for stage in self.stages:
            memory = memories(channel, stage.name) if memories else {}
            rng = memory.repeating_rng() if ctx.live else stream(seed, channel, stage.name)
            y = stage.apply(x, ctx.for_stage(rng, memory))
            if y.shape != x.shape:
                raise ValueError(f"{stage.name} changed the shape from {x.shape} to {y.shape}")
            contributions[stage.name] = y[keep] - x[keep]
            x = y
        return x[keep], contributions
