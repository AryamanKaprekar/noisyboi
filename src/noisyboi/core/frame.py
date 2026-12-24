"""What a stage may know about one frame of a camera."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .stage import Context


@dataclass(frozen=True)
class FrameContext(Context):
    """Context for one frame. ``t`` and every value in ``env`` have one row per image row.

    ``rng`` repeats in every frame of the same unit, so use it for what belongs to the device, such
    as hot pixels. Use ``frame_rng()`` for noise that is new each time.
    """

    key: int  # differs between frames
    shape: tuple[int, int]  # height and width
    exposure: float  # s
    gain: float  # of the amplifier, 1 or more
    full: float  # electrons that give the highest reading at this gain
    pixels: np.ndarray  # pixels of the sensor behind each value, for each color
    scale: float  # pixels of the sensor along the side of one pixel of the image
    bayer: str | None  # the color filters, or None if every value has all colors
    focal: float  # focal length in pixels of the image
    velocity: np.ndarray  # (3,) of the camera, forward, left and up, m/s
    turn_rate: np.ndarray  # (3,) rad/s
    depth: np.ndarray | None  # (h, w) m along the view, infinite for the sky
    flow: np.ndarray | None  # (h, w, 2) motion in the image, right and down, pixels/s
    row_delay: np.ndarray  # (h,) when each row is exposed, compared with the middle one, s
    shake_t: np.ndarray  # (n,) time after the middle of the frame, s
    shake_angle: np.ndarray  # (n, 3) how far vibration has turned the camera by then, rad
    delay: float = 0.0  # of this exposure after the first one of the frame, s; part of row_delay
    leds: np.ndarray | None = None  # (h, w) number of the LED lamp in each pixel, 0 for none
    margin: int = 0  # rows and columns on each side that are cut off after the lens
    dark: np.ndarray | float = 0.0  # (h, 1, 1) electrons that heat adds to a typical pixel
    defects: Callable[[np.ndarray], np.ndarray] | None = None  # see DefectCorrection.limit

    @property
    def elapsed(self) -> np.ndarray:
        return self.t

    def frame_rng(self) -> np.random.Generator:
        """A generator that differs between frames. Call it once per stage, after any ``rng``."""
        return np.random.default_rng([int(self.rng.integers(2**63)), self.key])

    def rays(self) -> tuple[np.ndarray, np.ndarray]:
        """Where each column and row looks: left and up, for each metre forward."""
        h, w = self.shape
        left = ((w - 1) / 2 - np.arange(w, dtype=np.float32)) / np.float32(self.focal)
        up = ((h - 1) / 2 - np.arange(h, dtype=np.float32)) / np.float32(self.focal)
        return left[None, :], up[:, None]

    def radius(self) -> np.ndarray:
        """Distance from the center of the image, which is 1 in the corners."""
        left, up = self.rays()
        m = self.margin
        return np.sqrt((left**2 + up**2) / (left[0, m] ** 2 + up[m, 0] ** 2))

    @property
    def moves(self) -> bool:
        still = self.flow is None and not self.velocity.any() and not self.turn_rate.any()
        return not still or bool(np.ptp(self.shake_angle, axis=0).any())

    def shift(self, delay: np.ndarray) -> np.ndarray:
        """How far the scene has moved in the image, right and down in pixels, as (h, w, 2).

        ``delay`` holds a time for each row, compared with the middle of the frame.
        """
        delay = np.asarray(delay, dtype=np.float32)[:, None]
        turned = np.stack(
            [np.interp(delay, self.shake_t, a) for a in self.shake_angle.T], axis=-1
        ).astype(np.float32)
        speed = np.zeros(3, dtype=np.float32)
        nearness = np.float32(0)
        if self.flow is None:
            turned = turned + delay[..., None] * self.turn_rate.astype(np.float32)
            if self.velocity.any() and self.depth is not None:
                speed = self.velocity.astype(np.float32)
                nearness = (1 / np.maximum(self.depth, 0.1)).astype(np.float32) * delay
        left, up = self.rays()
        roll, pitch, yaw = turned[..., 0], turned[..., 1], turned[..., 2]
        # A still point moves by -(turn x ray) - velocity / depth, seen from the camera.
        forward = -(pitch * up - yaw * left) - speed[0] * nearness
        to_left = -(yaw - roll * up) - speed[1] * nearness - left * forward
        to_up = -(roll * left - pitch) - speed[2] * nearness - up * forward
        out = np.empty((*self.shape, 2), dtype=np.float32)
        out[..., 0], out[..., 1] = -self.focal * to_left, -self.focal * to_up
        if self.flow is not None:
            out += self.flow * delay[..., None]
        return out
