"""What all kinds of cameras share."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike

from ..core.environment import Environment, _Lazy
from ..core.frame import FrameContext
from ..core.random import stream
from ..core.sensor import Channel, Sensor
from ..core.stage import Stage
from ..errors.camera import LensDistortion


@dataclass(frozen=True)
class ImageSensor(Sensor):
    """A sensor that takes one clean image at a time.

    Subclasses have the settings ``resolution``, ``focal_length`` and ``smaller_images``.
    """

    def distort(
        self, points: ArrayLike, shape: tuple[int, int], focal: float | None = None
    ) -> np.ndarray:
        """Where points of the clean image end up in the noisy one, for moving labels along.

        ``points`` has shape (n, 2): column and row in pixels. ``shape`` is the height and width
        of the image, and ``focal`` as in ``apply``. Motion is not included.
        """
        points = np.asarray(points, dtype=float)
        h, w = shape
        focal = self.focal_length / self._scale(w) if focal is None else focal
        middle = np.array([(w - 1) / 2, (h - 1) / 2])
        for stage in self.channels.get("light", Channel()).pipeline.stages:
            if isinstance(stage, LensDistortion):
                away = (points - middle) / focal
                points = middle + focal * away * stage.stretch((away**2).sum(-1, keepdims=True))
        return points

    def _scale(self, width: int) -> float:
        """Pixels of the sensor along the side of one pixel of the image."""
        return max(self.resolution[0] / width, 1.0) if self.smaller_images == "resized" else 1.0

    def _surroundings(
        self, env: Environment, t: float, rows: np.ndarray, half: float, seed: int
    ) -> tuple[_Lazy, np.ndarray, np.ndarray]:
        """The environment at the time of each row, and how vibration turns the camera.

        ``half`` is how long before and after the frame to look, in s.
        """
        rate = self.internal_rate or 4000.0  # fast enough for the motors of a drone
        n = math.ceil(max(0.25, half) * rate)
        delay = np.arange(-n, n + 1) / rate
        sampled = env.sample(t + delay, seed)
        turn = sampled["angular_vibration"]
        angle = np.cumsum(turn - turn.mean(axis=0), axis=0) / rate
        angle = angle - angle.mean(axis=0)

        def at_rows(name: str) -> np.ndarray:
            x = sampled[name]
            flat = x.reshape(len(x), -1)
            columns = [np.interp(rows, delay, column) for column in flat.T]
            return np.stack(columns, axis=-1).reshape(len(rows), *x.shape[1:])

        return _Lazy(sampled, at_rows), delay, angle

    def _run(
        self,
        name: str,
        x: np.ndarray,
        ctx: FrameContext,
        seed: int,
        stages: Iterable[Stage] | None = None,
    ) -> np.ndarray:
        """Like ``Pipeline.run``, without keeping a copy of the image for each error.

        ``stages`` are all those of the section by default.
        """
        if stages is None:
            stages = self.channels.get(name, Channel()).pipeline.stages
        for stage in stages:
            y = stage.apply(x, replace(ctx, rng=stream(seed, name, stage.name)))
            if y.shape != x.shape:
                raise ValueError(f"{stage.name} changed the shape from {x.shape} to {y.shape}")
            x = y.astype(np.float32, copy=False)
        return x


def layer(x: ArrayLike | None, name: str, shape: tuple[int, ...]) -> np.ndarray | None:
    """Something that belongs to the image and has a value for each pixel, such as depth."""
    if x is None:
        return None
    x = np.asarray(x, dtype=np.float32)
    if x.shape != shape:
        raise ValueError(f"{name} must have shape {shape} to match the image, got {x.shape}")
    if np.isnan(x).any() or (name != "depth" and np.isinf(x).any()):
        raise ValueError(f"{name} contains NaN or infinity")
    if name == "depth" and not np.all(x > 0):
        raise ValueError("depth must be above 0; use infinity for the sky")
    return x


def axes(x: ArrayLike | None, name: str) -> np.ndarray:
    x = np.zeros(3) if x is None else np.asarray(x, dtype=float)
    if x.shape != (3,) or not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must be three numbers, along the forward, left and up axes")
    return x
