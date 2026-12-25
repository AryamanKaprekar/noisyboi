"""RGB cameras, and HDR cameras that take several exposures for each image."""

from __future__ import annotations

import math
import warnings
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike

from ..core.environment import Environment, _Lazy
from ..core.frame import FrameContext
from ..core.random import stream
from ..core.scan import send
from ..core.sensor import Channel, ChannelResult, ChannelSpec, Result
from ..errors import camera as camera_errors
from ..errors.camera import (
    DarkCurrent,
    DefectCorrection,
    Digitizer,
    LensDistortion,
    MotionBlur,
    RollingShutter,
)
from ..errors.system import Quantization
from .develop import BAYER, demosaic, filters, mosaic, to_linear, to_srgb
from .imaging import ImageSensor, axes, layer

_NO_COLOR_CHANGE = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
_LOOK_OUTSIDE = (RollingShutter, MotionBlur, LensDistortion)  # these need what is beyond the edge


class Frame(Result):
    """One noisy frame, with the channels ``image`` and ``raw``.

    ``image.values`` is (h, w, 3), whole numbers from 0 to 255. ``raw.values`` is what the sensor
    itself reads, (h, w) with one color per pixel, or (h, w, 3) for small images. If the frame was
    lost, ``delivered`` is False and ``values`` is all zero.

    ``exposure`` in s and ``gain`` are what the camera chose. ``brightness`` is how bright white
    comes out, where 1 is the highest reading, or the white of the image for an HDR camera.
    ``digital_gain`` is below 1 if such a camera darkened the image after reading it. With several
    exposures, ``exposure`` is the longest.
    """

    def __init__(
        self,
        channels: dict[str, ChannelResult],
        t: float,
        exposure: float,
        gain: float,
        brightness: float,
        digital_gain: float = 1.0,
    ):
        super().__init__(channels)
        self.t, self.exposure, self.gain, self.brightness = t, exposure, gain, brightness
        self.digital_gain = digital_gain

    @property
    def delivered(self) -> bool:
        return bool(self["image"].delivered)


@dataclass(frozen=True)
class Camera(ImageSensor):
    """Camera with color filters. It takes one clean image at a time.

    The configuration can list errors for four sections, which run in this order: ``light`` for
    the air and the lens, ``electrons`` for the pixels and reading them, ``color`` and ``image``
    for the processing before and after the ``curve``.

    ``sensitivity`` is how many electrons a pixel collects from a white surface, for each lux that
    falls on the surface and each second, through this lens. ``full_well`` is how many of them
    give the highest reading at a gain of 1.

    Auto exposure picks the exposure time first, up to ``longest_exposure``, and then the gain. By
    default it keeps the brightness of your image. Set ``target`` to the average brightness of a
    linear image, such as 0.18, to let the camera choose the brightness itself.

    ``smaller_images`` says what an image with fewer pixels than the sensor is: "resized" from the
    whole sensor, which averages its noise, or "cropped" out of the middle. ``curve`` is "srgb" for
    images that look right on a screen, or "linear" for values in proportion to the light.

    An HDR camera takes several ``exposures`` for each image, one right after the other, and each
    ``exposure_ratio`` times shorter than the one before. Where one is too bright, the next takes
    its place. This shows things far brighter than white, but what moves in between can leave a
    ghost. With ``ghost_correction``, a pixel can't get darker than the longer exposure says: the
    shorter one is left out where it reads less than ``ghost_limit`` times as much. ``handover`` is
    where one exposure fades into the next, as shares of the highest reading. Such a camera needs
    a ``ToneMap`` to fit all this into an image.
    """

    specs = {
        "light": ChannelSpec(3, "1"),
        "electrons": ChannelSpec(1, "e"),
        "color": ChannelSpec(3, "1"),
        "image": ChannelSpec(3, "1"),
    }
    units = {
        "resolution": "1",
        "focal_length": "1",
        "sensitivity": "e/lux/s",
        "full_well": "e",
        "readout_time": "s",
        "shortest_exposure": "s",
        "longest_exposure": "s",
        "highest_gain": "1",
        "target": "1",
        "settling": "s",
        "exposures": "1",
        "exposure_ratio": "1",
        "ghost_limit": "1",
        "handover": "1",
        "white_balance": "1",
        "color_matrix": "1",
    }

    resolution: Sequence[int] = (1920, 1080)  # width and height of the sensor
    focal_length: float = 1400.0  # in pixels of the sensor
    sensitivity: float = 500.0
    full_well: float = 10_000.0
    readout_time: float = 0.0  # from the first row to the last; 0 for a global shutter
    shortest_exposure: float = 20e-6
    longest_exposure: float = 0.02
    highest_gain: float = 16.0
    target: float = 0.0  # 0 keeps the brightness of the clean image
    settling: float = 0.2  # time that auto exposure needs to follow a change
    exposures: int = 1  # for each image; more than one makes it an HDR camera
    exposure_ratio: float = 16.0
    ghost_correction: bool = True
    ghost_limit: float = 0.7
    handover: Sequence[float] = (0.8, 0.95)
    white_balance: Sequence[float] = (1.0, 1.0)  # gain of red and blue, compared with green
    color_matrix: Sequence[Sequence[float]] = _NO_COLOR_CHANGE  # from the sensor's colors to sRGB
    bayer: str = "RGGB"  # colors of the first two pixels of the first two rows
    smaller_images: str = "resized"
    curve: str = "srgb"  # or linear, as many industrial cameras send by default

    def __post_init__(self):
        super().__post_init__()
        if self.bayer not in BAYER:
            raise ValueError(f"bayer must be one of {BAYER}, not {self.bayer!r}")
        if self.smaller_images not in ("resized", "cropped"):
            raise ValueError("smaller_images must be resized or cropped")
        if self.curve not in ("srgb", "linear"):
            raise ValueError("curve must be srgb or linear")
        if len(self.resolution) != 2 or min(self.resolution) < 1:
            raise ValueError("resolution must be the width and the height in pixels")
        if min(self.focal_length, self.sensitivity, self.full_well) <= 0:
            raise ValueError("focal_length, sensitivity and full_well must be above 0")
        if not 0 < self.shortest_exposure <= self.longest_exposure:
            raise ValueError("shortest_exposure must be above 0 and below longest_exposure")
        if self.highest_gain < 1 or min(self.target, self.settling, self.readout_time) < 0:
            raise ValueError("highest_gain must be at least 1, and times and target not negative")
        if self.exposures != int(self.exposures) or not 1 <= self.exposures <= 4:
            raise ValueError("exposures must be a whole number from 1 to 4")
        if self.exposure_ratio < 2:
            raise ValueError("exposure_ratio must be at least 2")
        if len(self.handover) != 2 or not 0 < self.handover[0] < self.handover[1] <= 1:
            raise ValueError("handover must be two shares that rise, above 0 and up to 1")
        if len(self.white_balance) != 2 or min(self.white_balance) <= 0:
            raise ValueError("white_balance must be two gains, for red and blue")
        matrix = np.asarray(self.color_matrix, dtype=float)
        if matrix.shape != (3, 3) or np.abs(matrix.sum(axis=1) - 1).max() > 0.02:
            raise ValueError("color_matrix must be 3 rows of 3 numbers that add up to 1 each")
        for name, channel in self.channels.items():
            if channel.output_rate is not None:
                raise ValueError(f"{name}: a camera has no output_rate; it takes your images")
            for stage in channel.pipeline.stages:
                module = type(stage).__module__
                builtin = module.startswith("noisyboi.errors.")
                if builtin and module != camera_errors.__name__ and type(stage) is not Quantization:
                    raise ValueError(f"{name}: {stage.name} doesn't work on images")

    @property
    def span(self) -> float:
        """How many times longer the longest exposure is than the shortest."""
        return float(self.exposure_ratio) ** (int(self.exposures) - 1)

    def apply(
        self,
        t: float,
        image: ArrayLike,
        *,
        linear: bool = False,
        unit: str | int = 0,
        previous: Frame | None = None,
        exposure: float | None = None,
        gain: float | None = None,
        depth: ArrayLike | None = None,
        focal: float | None = None,
        velocity: ArrayLike | None = None,
        turn_rate: ArrayLike | None = None,
        flow: ArrayLike | None = None,
        leds: ArrayLike | None = None,
        margin: int = 0,
        env: Environment | None = None,
        seed: int | None = None,
    ) -> Frame:
        """Turn one clean image into what this camera would give.

        ``t`` is the time of the image, in seconds since the camera was switched on. ``image`` has
        shape (h, w, 3), with red first. Pass whole numbers from 0 to 255 or fractions from 0 to
        1, as a screen shows them. With ``linear`` it is proportional to the light, where 1 is a
        white surface and lamps go far above. Everything else is optional:

        - ``unit``: a name or number for each camera on the robot. Two of the same kind differ in
          their hot pixels and noise only if this differs, or the seed.
        - ``previous``: the frame before, so that auto exposure takes time to follow a change
          and ``burst`` can lose several frames in a row
        - ``exposure`` (s) and ``gain``: set them yourself instead of by auto exposure
        - ``depth``: (h, w) distance along the view in m, infinite for the sky. For fog and rain,
          and for the blur of things that pass by.
        - ``focal``: focal length of your image in pixels, by default that of the real lens
        - ``velocity`` (m/s) and ``turn_rate`` (rad/s): the camera's own motion, along its forward,
          left and up axes. ``velocity`` needs ``depth``.
        - ``flow``: (h, w, 2) how fast each pixel moves right and down, in pixels/s. It replaces
          ``velocity`` and ``turn_rate``, and can include other things that move.
        - ``leds``: (h, w) whole numbers, 0 where there is no LED lamp and otherwise a number for
          each lamp, which it keeps in every frame. These lamps then flicker.
        - ``margin``: how many pixels on each side of your image are only there to be cut off. A
          turning camera and a lens that bends the image show things from beyond the edge. Without
          a margin, the last pixels are repeated there. The result is smaller by the margin,
          and ``focal`` stays the same.

        An HDR camera shows what is brighter than white only if your image has it, so use
        ``linear`` with one.

        Use the same ``seed`` for all frames of a run. What belongs to the camera then stays the
        same, and the noise is still new for each ``t``.
        """
        t = float(t)
        if not math.isfinite(t):
            raise ValueError("t must be one finite number, in seconds")
        seed = self._seed(seed)
        # No two cameras share noise, nor does a camera with another kind of sensor.
        own = int(stream(seed, "camera", self.name, str(unit)).integers(2**63))
        clean, light = _read(image, linear)
        h, w = light.shape[:2]
        if margin != int(margin) or margin < 0 or min(h, w) - 2 * margin < 8:
            raise ValueError("margin must be a whole number, and leave at least 8 pixels")
        margin = int(margin)
        inside = np.s_[margin : h - margin, margin : w - margin]
        clean = clean[inside]
        key = zlib.crc32(np.float64(t).tobytes())
        scale = self._scale(w - 2 * margin)
        area = scale**2
        # From here on, each pixel of the image has seen all colors.
        bayer = self.bayer if area < 4 else None
        pixels = np.array([area] if bayer else [area / 4, area / 2, area / 4], dtype=np.float32)
        focal = self.focal_length / scale if focal is None else float(focal)
        if focal <= 0:
            raise ValueError("focal must be above 0")
        depth = layer(depth, "depth", (h, w))
        flow = layer(flow, "flow", (h, w, 2))
        velocity, turn_rate = axes(velocity, "velocity"), axes(turn_rate, "turn_rate")
        if leds is not None:
            leds = np.asarray(leds)
            if leds.shape != (h, w) or leds.dtype.kind not in "biu" or leds.min() < 0:
                raise ValueError(f"leds must be whole numbers from 0, with shape {(h, w)}")
        if velocity.any() and depth is None and flow is None:
            warnings.warn("Pass the depth of the image to see the effect of velocity", stacklevel=2)

        env = env or Environment()
        lux = float(np.mean(env.sample(np.array([t]), seed)["illuminance"]))
        exposure, gain, digital = self._expose(t, light[inside], lux, previous, exposure, gain)
        seen = h - 2 * margin
        rows = self.readout_time * ((np.arange(h) - margin + 0.5) / seen - 0.5)
        half = 0.5 * self.readout_time * h / seen + self.longest_exposure
        sampled, shake_t, shake_angle = self._surroundings(env, t, rows, half, seed + key)
        ctx = FrameContext(
            t=t + rows,
            rate=math.nan,
            clean={"light": light},
            env=sampled,
            rng=stream(own, "unused"),
            key=key,
            shape=(h, w),
            exposure=exposure,
            gain=gain,
            full=self.full_well / gain,
            pixels=pixels,
            scale=scale,
            bayer=bayer,
            focal=focal,
            velocity=velocity,
            turn_rate=turn_rate,
            depth=depth,
            flow=flow,
            row_delay=rows,
            shake_t=shake_t,
            shake_angle=shake_angle,
            leds=leds,
            margin=margin,
        )
        cut = _cut(ctx, inside) if margin else ctx

        matrix = np.asarray(self.color_matrix, dtype=np.float32)
        balance = np.array([self.white_balance[0], 1, self.white_balance[1]], dtype=np.float32)
        x = self._merge(light, ctx, cut, own, np.linalg.inv(matrix).T / balance, lux)
        ctx = cut
        raw = self._raw(x, ctx)
        # White is where the first color reaches its limit, so that bright areas have no tint.
        top = np.float32(self.span * digital)
        x = np.minimum(x * np.float32(digital / ctx.full), top)
        if bayer:
            x = np.minimum(x * balance[filters(bayer, ctx.shape)][..., None], top)
            x = np.clip(demosaic(x, bayer), None, top) @ matrix.T
        else:
            x = np.minimum(x * balance, top) @ matrix.T
        x = self._run("color", x, replace(ctx, full=ctx.full / digital), own)
        x = self._run("image", to_srgb(x) if self.curve == "srgb" else x, ctx, own)
        out = np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)

        lost = None if previous is None else not previous.delivered
        stamp, arrival, arrived = send(
            self.transport, np.array([t]), np.zeros(1), 0.0, key, own, lost
        )
        after = sum(exposure / self.exposure_ratio**k for k in range(1, int(self.exposures)))
        arrival = arrival + (self.readout_time + exposure) / 2 + after
        channels = {
            name: ChannelResult(
                t=stamp[0],
                values=values if arrived[0] else np.zeros_like(values),
                t_true=np.float64(t),
                t_arrival=arrival[0],
                delivered=arrived[0],
                clean=clean,
                errors={},
            )
            for name, values in (("image", out), ("raw", raw))
        }
        white = self.sensitivity * lux * exposure / ctx.full * digital
        return Frame(channels, t, exposure, gain, white, digital)

    def _expose(
        self,
        t: float,
        light: np.ndarray,
        lux: float,
        previous: Frame | None,
        exposure: float | None,
        gain: float | None,
    ) -> tuple[float, float, float]:
        """The exposure time, the gain and the digital gain of this frame."""
        for name, x in (("exposure", exposure), ("gain", gain)):
            if x is not None and not (math.isfinite(x) and x > 0):
                raise ValueError(f"{name} must be above 0")
        if gain is not None and gain < 1:
            raise ValueError("gain must be at least 1")
        level = 1.0  # white just reaches the highest reading
        if self.target:
            level = self.target / max(float(np.minimum(light, 4).mean()), 1e-4)
        wanted = level * self.full_well / (self.sensitivity * max(lux, 1e-6))  # time x gain
        low, high = self.shortest_exposure, self.longest_exposure * self.highest_gain
        # Several exposures leave room for a longer one than wanted. The image is darkened later.
        wanted = min(max(wanted, low / self.span), high)
        if previous is not None:
            if t <= previous.t:
                raise ValueError("previous must be an earlier frame")
            if self.settling:
                before = previous.exposure * previous.gain * previous.digital_gain
                share = 1 - math.exp((previous.t - t) / self.settling)
                wanted = before * (wanted / before) ** share
        digital = 1.0
        if exposure is None:
            digital = min(max(wanted / (gain or 1) / low, 1 / self.span), 1.0)
            exposure = min(max(wanted / (gain or 1), low), self.longest_exposure)
        if gain is None:
            gain = min(max(wanted / exposure, 1.0), self.highest_gain)
        return float(exposure), float(gain), float(digital)

    def _merge(
        self,
        light: np.ndarray,
        ctx: FrameContext,
        cut: FrameContext,
        own: int,
        to_sensor: np.ndarray,
        lux: float,
    ) -> np.ndarray:
        """Electrons in each pixel of the longest exposure, or what it would hold without limit."""
        taken = []
        stages = self.channels.get("electrons", Channel()).pipeline.stages
        corrections = [s for s in stages if isinstance(s, DefectCorrection)]
        cut = replace(cut, defects=corrections[0].limit if corrections else None)
        end = -ctx.exposure / 2
        for k in range(int(self.exposures)):
            if k and not np.any(taken[-1] > self.handover[0] * ctx.full):
                break  # no pixel needs a shorter one
            exposure = ctx.exposure / self.exposure_ratio**k
            delay = end + exposure / 2  # it starts when the one before ends
            end += exposure
            wide, now = (
                replace(
                    c,
                    t=c.t + delay,
                    row_delay=c.row_delay + delay,
                    delay=delay,
                    exposure=exposure,
                )
                for c in (ctx, cut)
            )
            x = self._through_lens(light, wide, now, own)
            x = np.maximum(x @ to_sensor.astype(np.float32), 0)
            x = x * np.float32(self.sensitivity * lux * exposure)
            now = replace(now, key=ctx.key if not k else zlib.crc32(bytes([k]), ctx.key))
            now = replace(now, dark=sum(s.mean(now) for s in stages if isinstance(s, DarkCurrent)))
            taken.append(self._run("electrons", mosaic(x, ctx.bayer) if ctx.bayer else x, now, own))
        limit = self.ghost_limit if self.ghost_correction else 0.0
        return combine(taken, ctx.full, self.exposure_ratio, limit, self.handover)

    def _through_lens(
        self, light: np.ndarray, wide: FrameContext, cut: FrameContext, own: int
    ) -> np.ndarray:
        """Run the errors of ``light``, and cut off the margin as soon as none needs it."""
        if not wide.margin:
            return self._run("light", light, wide, own)
        stages = self.channels.get("light", Channel()).pipeline.stages
        last = max((k + 1 for k, s in enumerate(stages) if isinstance(s, _LOOK_OUTSIDE)), default=0)
        m = wide.margin
        x = self._run("light", light, wide, own, stages[:last])[m:-m, m:-m]
        return self._run("light", x, cut, own, stages[last:])

    def _raw(self, x: np.ndarray, ctx: FrameContext) -> np.ndarray:
        """The numbers that the sensor sends."""
        pipeline = self.channels.get("electrons", Channel()).pipeline
        found = [s for s in pipeline.stages if isinstance(s, Digitizer)]
        digitizer = found[0] if found else Digitizer(bits=12)
        steps = 2 ** int(digitizer.bits)
        black = round(digitizer.black * steps)
        top = round(steps * self.span) - 1  # several exposures need more bits
        raw = np.round(x / np.float64(digitizer.step(ctx.full)) + black).clip(0, top)
        raw = raw.astype(np.uint16 if top < 2**16 else np.uint32)
        return raw[..., 0] if ctx.bayer else raw


def combine(
    taken: Sequence[np.ndarray],
    full: float,
    ratio: float,
    ghost_limit: float = 0.7,
    handover: Sequence[float] = (0.8, 0.95),
) -> np.ndarray:
    """Merge exposures, longest first, into what the longest would read without a limit.

    Each is ``ratio`` times shorter than the one before and reads up to ``full``. A pixel comes
    from the longest exposure that isn't too bright, with a smooth change from one to the next.
    ``ghost_limit`` and ``handover`` are those of ``Camera``.
    """
    low, high = handover
    x = taken[-1] * np.float32(ratio ** (len(taken) - 1))
    for k in range(len(taken) - 2, -1, -1):
        share = np.clip((taken[k] / np.float32(full) - low) / (high - low), 0, 1)
        longer = taken[k] * np.float32(ratio**k)
        if ghost_limit:
            share = np.where(x < ghost_limit * longer, 0, share)  # too different to be noise
        x = longer + share * (x - longer)
    return x.astype(np.float32, copy=False)


def _cut(ctx: FrameContext, inside: tuple[slice, slice]) -> FrameContext:
    """The context of the part of an image without its margin."""

    def part(x: np.ndarray | None) -> np.ndarray | None:
        return None if x is None else x[inside]

    rows = inside[0]
    return replace(
        ctx,
        t=ctx.t[rows],
        row_delay=ctx.row_delay[rows],
        env=_Lazy(ctx.env, lambda name: ctx.env[name][rows]),
        clean={name: x[inside] for name, x in ctx.clean.items()},
        shape=tuple(s.stop - s.start for s in inside),
        depth=part(ctx.depth),
        flow=part(ctx.flow),
        leds=part(ctx.leds),
        margin=0,
    )


def _read(image: ArrayLike, linear: bool) -> tuple[np.ndarray, np.ndarray]:
    """The image as passed in, and as light."""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"image must have shape (height, width, 3), got {image.shape}; "
            "drop a fourth channel with image[..., :3]"
        )
    if min(image.shape[:2]) < 8:
        raise ValueError("image must be at least 8 pixels wide and high")
    if image.dtype.kind == "u":
        x = image / np.float32(np.iinfo(image.dtype).max)
    elif image.dtype.kind == "f":
        x = image.astype(np.float32)
    else:
        raise ValueError(f"image must be uint8, uint16 or a fraction, not {image.dtype}")
    if not np.all(np.isfinite(x)) or x.min() < 0:
        raise ValueError("image contains NaN, infinity or negative values")
    if linear:
        return image, x.astype(np.float32)
    if image.dtype == np.uint8:
        return image, to_linear(np.arange(256) / 255)[image]
    if x.max() > 1 + 1e-3:
        raise ValueError("image goes above 1; divide by 255, or pass linear=True for real light")
    return image, to_linear(np.minimum(x, 1))
