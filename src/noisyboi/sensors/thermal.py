"""Thermal cameras, which see the heat that things send out (long-wave infrared)."""

from __future__ import annotations

import math
import warnings
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike

from ..core.environment import Environment
from ..core.heat import ZERO, Band, ThermalContext
from ..core.random import stream
from ..core.scan import send
from ..core.sensor import ChannelResult, ChannelSpec, Result
from ..errors import thermal as thermal_errors
from ..errors.camera import Compression, LensBlur, LensDistortion, RollingShutter, Sharpen
from .imaging import ImageSensor, axes, layer

_SHARED = (Compression, LensBlur, LensDistortion, RollingShutter, Sharpen)


class ThermalFrame(Result):
    """One noisy frame, with the channels ``image``, ``raw`` and ``temperature``.

    ``image.values`` is a gray picture (h, w) from 0 to 255 in which warm is bright. Its contrast
    follows the scene, so a gray value stands for no fixed temperature. ``raw.values`` is what the
    sensor reads, and ``temperature.values`` what the camera believes, in degrees C. If the frame
    was lost, ``delivered`` is False and the values are 0, or NaN for the temperature.

    ``corrected`` is when the camera last closed its shutter to correct its pixels. ``frozen`` is
    True while it does so and repeats the image before.
    """

    def __init__(
        self,
        channels: dict[str, ChannelResult],
        t: float,
        corrected: float,
        shutter: float,
        frozen: bool,
        curve: tuple[np.ndarray, np.ndarray],
        seen: dict[str, np.ndarray],
    ):
        super().__init__(channels)
        self.t, self.corrected, self.shutter, self.frozen = t, corrected, shutter, frozen
        self._curve, self._seen = curve, seen

    @property
    def delivered(self) -> bool:
        return bool(self["image"].delivered)


@dataclass(frozen=True)
class ThermalCamera(ImageSensor):
    """Uncooled thermal camera. It takes one clean image of temperatures at a time.

    The configuration can list errors for three sections, which run in this order: ``light`` for
    the air and the lens, ``pixels`` for the sensor, and ``image`` for the processing of the gray
    picture. ``light`` and ``pixels`` are in kelvin, for something at 25 degrees C.

    Each camera corrects its pixels with a shutter when it is switched on, after every
    ``correction_period``, and when its own temperature has changed by ``correction_change``. The
    image is frozen for ``correction_time``.

    ``contrast`` says how the gray picture is made: "equalized" gives more grays to temperatures
    that fill more of the image, and "linear" spreads them evenly. ``least_span`` limits the
    contrast: that many degrees at least go from black to white.
    """

    specs = {
        "light": ChannelSpec(1, "K"),
        "pixels": ChannelSpec(1, "K"),
        "image": ChannelSpec(1, "1"),
    }
    units = {
        "resolution": "1",
        "focal_length": "1",
        "band": "m",
        "time_constant": "s",
        "readout_time": "s",
        "range": "degC",
        "bits": "1",
        "correction_period": "s",
        "correction_change": "K",
        "correction_time": "s",
        "plateau": "1",
        "linear_share": "1",
        "least_span": "K",
        "settling": "s",
    }

    resolution: Sequence[int] = (640, 512)  # width and height of the sensor
    focal_length: float = 1150.0  # in pixels of the sensor
    band: Sequence[float] = (8e-6, 14e-6)  # wavelengths
    time_constant: float = 0.01  # how fast a pixel warms up and cools down
    readout_time: float = 0.0  # from the first row to the last
    range: Sequence[float] = (-40.0, 140.0)  # of temperatures it can read
    bits: int = 14
    correction_period: float = 300.0  # 0 for never
    correction_change: float = 1.0
    correction_time: float = 0.0
    contrast: str = "equalized"
    plateau: float = 0.1  # most of the image that counts for each of 256 steps
    linear_share: float = 0.2  # of the contrast that is spread evenly
    least_span: float = 4.0
    settling: float = 0.2  # time that the contrast needs to follow a change
    smaller_images: str = "resized"

    def __post_init__(self):
        super().__post_init__()
        if self.smaller_images not in ("resized", "cropped"):
            raise ValueError("smaller_images must be resized or cropped")
        if self.contrast not in ("equalized", "linear"):
            raise ValueError("contrast must be equalized or linear")
        if len(self.resolution) != 2 or min(self.resolution) < 8:
            raise ValueError("resolution must be the width and the height in pixels")
        if min(self.focal_length, self.least_span, self.plateau) <= 0:
            raise ValueError("focal_length, least_span and plateau must be above 0")
        if not 0 <= self.linear_share <= 1:
            raise ValueError("linear_share must be from 0 to 1")
        if len(self.band) != 2 or not 1e-6 < self.band[0] < self.band[1] < 100e-6:
            raise ValueError("band must be the shortest and longest wavelength, like 8 um, 14 um")
        if len(self.range) != 2 or not -150 <= self.range[0] < self.range[1] <= 1500:
            raise ValueError("range must be the lowest and highest temperature, from -150 to 1500")
        if self.bits not in range(8, 17):
            raise ValueError("bits must be a whole number from 8 to 16")
        times = "time_constant readout_time correction_period correction_change correction_time"
        if min(getattr(self, name) for name in (*times.split(), "settling")) < 0:
            raise ValueError("times and correction_change must not be negative")
        for name, channel in self.channels.items():
            if channel.output_rate is not None:
                raise ValueError(f"{name}: a camera has no output_rate; it takes your images")
            for stage in channel.pipeline.stages:
                module = type(stage).__module__
                builtin = module.startswith("noisyboi.errors.")
                if builtin and module != thermal_errors.__name__ and type(stage) not in _SHARED:
                    raise ValueError(f"{name}: {stage.name} doesn't work on thermal images")

    def apply(
        self,
        t: float,
        temperature: ArrayLike,
        *,
        emissivity: ArrayLike | None = None,
        unit: str | int = 0,
        previous: ThermalFrame | None = None,
        correct: bool = False,
        depth: ArrayLike | None = None,
        focal: float | None = None,
        velocity: ArrayLike | None = None,
        turn_rate: ArrayLike | None = None,
        flow: ArrayLike | None = None,
        env: Environment | None = None,
        seed: int | None = None,
    ) -> ThermalFrame:
        """Turn one clean image of temperatures into what this camera would give.

        ``t`` is the time of the image, in seconds since the camera was switched on.
        ``temperature`` has shape (h, w), in degrees C. An image with more pixels than the sensor
        is averaged down to the width of the sensor, so the result is smaller. Everything else is
        optional:

        - ``emissivity``: how well each surface sends out heat, as one number or (h, w): 0.95 for
          most things and 0.1 to 0.3 for bare metal. The rest is a reflection of the sky. Leave it
          out if ``temperature`` already is what each surface looks like.
        - ``unit``: a name or number for each camera on the robot, so that they differ
        - ``previous``: the frame before. The camera then remembers when it corrected its pixels,
          freezes while it does so, takes time to change its contrast, and can lose several
          frames in a row with ``burst``.
        - ``correct``: close the shutter now
        - ``depth``: (h, w) distance along the view in m, infinite for the sky. For air, fog and
          rain, and for the tails of things that pass by.
        - ``focal``: focal length of your image in pixels, by default that of the real lens
        - ``velocity`` (m/s) and ``turn_rate`` (rad/s): the camera's own motion, along its forward,
          left and up axes. ``velocity`` needs ``depth``.
        - ``flow``: (h, w, 2) how fast each pixel moves right and down, in pixels/s. It replaces
          ``velocity`` and ``turn_rate``, and can include other things that move.

        Use the same ``seed`` for all frames of a run.
        """
        t = float(t)
        if not math.isfinite(t):
            raise ValueError("t must be one finite number, in seconds")
        if previous is not None and t <= previous.t:
            raise ValueError("previous must be an earlier frame")
        seed = self._seed(seed)
        own = int(stream(seed, "thermal", self.name, str(unit)).integers(2**63))
        key = zlib.crc32(np.float64(t).tobytes())
        celsius = _read(temperature)
        shape = celsius.shape
        depth, flow = layer(depth, "depth", shape), layer(flow, "flow", (*shape, 2))
        velocity, turn_rate = axes(velocity, "velocity"), axes(turn_rate, "turn_rate")
        if velocity.any() and depth is None and flow is None:
            warnings.warn("Pass the depth of the image to see the effect of velocity", stacklevel=2)
        if focal is not None and focal <= 0:
            raise ValueError("focal must be above 0")

        env = env or Environment()
        now = env.sample(np.array([t]), seed)
        band = Band(*(float(edge) for edge in self.band))
        x = band.radiation(celsius)
        if emissivity is not None:
            share = np.asarray(emissivity, dtype=np.float32)
            if share.shape not in ((), shape):
                raise ValueError(f"emissivity must be one number or have shape {shape}")
            if not np.all((share >= 0) & (share <= 1)):
                raise ValueError("emissivity must be from 0 to 1")
            x = share * x + (1 - share) * band.radiation(float(now["sky_temperature"].mean()))
        if self.smaller_images == "cropped" and shape[1] > self.resolution[0]:
            raise ValueError("a cropped image cannot have more pixels than the sensor")
        fine = self._scale(shape[1])
        focal = self.focal_length / fine if focal is None else float(focal)
        # The lens still sees all of a larger image; the pixels then take averages.
        size = shape
        if fine < 1:
            size = max(round(shape[0] * fine), 1), int(self.resolution[0])
        clean = band.celsius(_shrink(x, size))

        own_heat = float(np.mean(now["temperature"]))
        corrected, shutter = self._correct(t, own_heat, previous, correct)
        frozen = previous is not None and t - corrected < self.correction_time
        if frozen:
            seen = previous._seen
            return self._send(t, seen, clean, previous, True, corrected, shutter, key, own)

        rows = self.readout_time * ((np.arange(shape[0]) + 0.5) / shape[0] - 0.5)
        half = 0.5 * self.readout_time + 5 * self.time_constant
        sampled, shake_t, shake_angle = self._surroundings(env, t, rows, half, seed + key)
        ctx = ThermalContext(
            t=t + rows,
            rate=math.nan,
            clean={"light": x[..., None]},
            env=sampled,
            rng=stream(own, "unused"),
            key=key,
            shape=shape,
            exposure=self.time_constant,
            gain=1.0,
            full=math.inf,
            pixels=np.array([fine**2], dtype=np.float32),
            scale=fine,
            bayer=None,
            focal=focal,
            velocity=velocity,
            turn_rate=turn_rate,
            depth=depth,
            flow=flow,
            row_delay=rows,
            shake_t=shake_t,
            shake_angle=shake_angle,
            band=band,
            time_constant=self.time_constant,
            since=max(t - corrected, 0.0),
            heated=own_heat - shutter,
            correction=zlib.crc32(np.float64(corrected).tobytes()),
            shutter=shutter,
        )
        x = self._run("light", x[..., None], ctx, own)[..., 0]
        x = _shrink(x, size)
        # What belongs to the scene and its motion has done its work by now.
        scale = max(fine, 1.0)
        ctx = replace(
            ctx,
            clean={"light": x[..., None]},
            shape=size,
            pixels=np.array([scale**2], dtype=np.float32),
            scale=scale,
            focal=focal * size[1] / shape[1],
            depth=None,
            flow=None,
        )
        x = self._run("pixels", x[..., None], ctx, own)[..., 0]
        low, high = (float(band.radiation(edge)) for edge in self.range)
        top = 2**self.bits - 1
        raw = np.round((x - low) / (high - low) * top).clip(0, top).astype(np.uint16)
        x = (low + raw * ((high - low) / top)).astype(np.float32)
        curve = self._contrast(x, t, previous)
        gray = self._run("image", np.interp(x, *curve).astype(np.float32)[..., None], ctx, own)
        seen = {
            "image": np.round(gray[..., 0].clip(0, 1) * 255).astype(np.uint8),
            "raw": raw,
            "temperature": (np.round((band.celsius(x) + ZERO) * 100) / 100 - ZERO).astype(
                np.float32
            ),
        }
        return self._send(t, seen, clean, previous, False, corrected, shutter, key, own, curve)

    def _scale(self, width: int) -> float:
        return self.resolution[0] / width if self.smaller_images == "resized" else 1.0

    def _correct(
        self, t: float, heat: float, previous: ThermalFrame | None, asked: bool
    ) -> tuple[float, float]:
        """When the camera last corrected its pixels, and how warm its shutter was."""
        if asked:
            return t, heat
        if previous is None:
            period = self.correction_period
            return (math.floor(t / period) * period if period else min(t, 0.0)), heat
        due = bool(self.correction_period) and t - previous.corrected >= self.correction_period
        warmer = abs(heat - previous.shutter)
        if due or (self.correction_change and warmer >= self.correction_change):
            return t, heat
        return previous.corrected, previous.shutter

    def _contrast(
        self, x: np.ndarray, t: float, previous: ThermalFrame | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Which gray, from 0 to 1, stands for which radiation."""
        low, high = (float(v) for v in np.quantile(x, (0.001, 0.999)))
        high = max(high, low + 0.05)
        edges = np.linspace(low, high, 257)
        steps = np.full(256, 1 / 256)
        if self.contrast == "equalized":
            count = np.histogram(x, edges)[0] / x.size
            # A plain wall counts for no more than ``plateau``, or it would take all grays.
            count = np.minimum(count, self.plateau)
            steps = self.linear_share / 256 + (1 - self.linear_share) * count / count.sum()
        # No more contrast than this, so that noise is not blown up in a dull scene.
        steps = np.minimum(steps, (high - low) / 256 / self.least_span)
        grays = np.concatenate([[0], np.cumsum(steps)])
        grays += (1 - grays[-1]) / 2
        if previous is None or not self.settling:
            return edges, grays
        share = 1 - math.exp((previous.t - t) / self.settling)
        old = previous._curve
        both = np.linspace(min(low, old[0][0]), max(high, old[0][-1]), 1025)
        return both, share * np.interp(both, edges, grays) + (1 - share) * np.interp(both, *old)

    def _send(self, t, seen, clean, previous, frozen, corrected, shutter, key, own, curve=None):
        """The result, on its way to the program. It repeats ``previous`` while it is ``frozen``."""
        lost = None if previous is None else not previous.delivered
        stamp, arrival, arrived = send(
            self.transport, np.array([t]), np.zeros(1), 0.0, key, own, lost
        )
        channels = {}
        for name, values in seen.items():
            if not arrived[0]:
                values = np.full_like(values, np.nan if values.dtype.kind == "f" else 0)
            channels[name] = ChannelResult(
                t=stamp[0],
                values=values,
                t_true=np.float64(t),
                t_arrival=arrival[0] + self.readout_time / 2,
                delivered=arrived[0],
                clean=clean,
                errors={},
            )
        curve = previous._curve if frozen else curve
        return ThermalFrame(channels, t, corrected, shutter, frozen, curve, seen)


def _read(image: ArrayLike) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 2 or min(image.shape) < 8:
        raise ValueError(
            f"temperature must have shape (height, width) and at least 8 pixels each way, "
            f"got {image.shape}"
        )
    x = image.astype(np.float32)
    if not np.all(np.isfinite(x)):
        raise ValueError("temperature contains NaN or infinity")
    if x.min() > 200:
        raise ValueError("temperature must be in degrees C, not kelvin; subtract 273.15")
    if x.min() < -150 or x.max() > 1500:
        raise ValueError("temperature must be in degrees C, from -150 to 1500")
    return x


def _shrink(x: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Average an image down to ``size``, also if that is no whole number of pixels."""
    if x.shape[:2] == tuple(size):
        return x
    for axis, n in enumerate(size):
        x = np.moveaxis(x, axis, 0)
        total = np.concatenate([np.zeros((1, *x.shape[1:])), np.cumsum(x, axis=0, dtype=float)])
        place = np.linspace(0, len(x), n + 1)
        before = np.minimum(place.astype(int), len(x) - 1)
        share = (place - before).reshape(-1, *[1] * (x.ndim - 1))
        at = total[before] * (1 - share) + total[before + 1] * share
        x = np.moveaxis(np.diff(at, axis=0) * (n / len(x)), 0, axis)
    return x.astype(np.float32)
