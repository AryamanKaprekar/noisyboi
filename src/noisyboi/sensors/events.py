"""Event cameras."""

from __future__ import annotations

import math
import warnings
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import ArrayLike

from ..core.environment import Environment, _Lazy
from ..core.frame import FrameContext
from ..core.pixels import MomentContext, Pixels
from ..core.random import stream
from ..core.scan import send
from ..core.sensor import Channel, ChannelResult, ChannelSpec, Result, Sensor
from ..errors import events as event_errors
from ..errors.camera import _LUMA, LampFlicker, LensDistortion, _move
from .camera import _read
from .imaging import axes, layer

CAUSES = np.array(["scene", "leak", "noise"])
_SCENE, _LEAK, _NOISE = range(3)
_BLOCK = 4.0  # s of vibration that is made at a time
_LIGHT = (  # errors of other cameras that also make sense here; the others belong to an exposure
    "Haze",
    "LampFlicker",
    "LensBlur",
    "LensDirt",
    "LensDistortion",
    "LensDrops",
    "LensGlare",
    "SunVeil",
    "Vignetting",
    "FallingDrops",
)
_EVENTS = ("EventJitter", "LostEvents")


@dataclass
class _Memory:
    """What the camera carries over from one image to the next."""

    lux: np.ndarray  # light on each pixel at the last image
    level: np.ndarray  # logarithm of the light that each pixel follows
    kept: np.ndarray  # the level that each pixel compares with
    offset: np.ndarray  # noise in ``kept``
    ready: np.ndarray  # when each pixel can send again, compared with the last image, s
    since: np.ndarray  # when it last started to compare, the same
    pixels: Pixels
    temperature: float
    travel: np.ndarray
    blown: np.ndarray  # how far the wind has moved the air
    waiting: np.ndarray  # events that the sensor will send after the last image
    read_until: float = -math.inf  # when the readout is done with all events so far, s
    scan: float = 0.0  # time to go once through all rows, or 0 if none has to wait, s
    shake: tuple[int, np.ndarray, np.ndarray] | None = None
    lost: bool | None = None  # whether the last packet was lost on its way


class Events(Result):
    """The events between two images, with the channel ``events``.

    ``events.t`` holds the timestamps in s, and ``events.values`` has one row for each event: its
    column, its row, and 1 for brighter or -1 for darker. ``x``, ``y`` and ``polarity`` are the
    same. ``cause`` says where each came from: "scene", "leak" or "noise".

    Pass the whole result as ``previous`` with the next image.
    """

    def __init__(
        self,
        channels: dict[str, ChannelResult],
        t: float,
        shape: tuple[int, int],
        cause: np.ndarray,
        memory: _Memory,
    ):
        super().__init__(channels)
        self.t, self.shape, self.cause, self._memory = t, shape, cause, memory

    @property
    def x(self) -> np.ndarray:
        return self["events"].values[:, 0]

    @property
    def y(self) -> np.ndarray:
        return self["events"].values[:, 1]

    @property
    def polarity(self) -> np.ndarray:
        return self["events"].values[:, 2]

    def picture(self) -> np.ndarray:
        """Brighter minus darker events of each pixel, as (h, w). Lost ones are left out."""
        got = self["events"].delivered
        place = self.y[got] * self.shape[1] + self.x[got]
        size = self.shape[0] * self.shape[1]
        total = np.bincount(place, self.polarity[got], minlength=size)
        return total.reshape(self.shape).astype(int)


@dataclass(frozen=True)
class EventCamera(Sensor):
    """Camera whose pixels each report when the light on them changes, instead of taking images.

    You pass clean images one at a time, with the last result as ``previous``, and get the events
    in between. The configuration can list errors for three sections: ``light`` for the air and
    the lens, ``pixels`` for what each pixel is like, and ``events`` for sending them.

    ``brighter`` and ``darker`` are the changes of light that give an event, as a share: 0.25 is
    25 % more or less.

    There are two kinds of readout. With ``readout_rate``, events leave one by one, at most so many
    each second. More of them wait in a queue, and those that would wait longer than
    ``longest_wait`` are lost. With ``row_time``, the sensor reads a whole row at once, which gives
    all its events the same time. A row takes ``row_time`` and ``event_time`` for each event, but
    ``longest_row`` at most. In busy scenes a pixel waits for its row and is blind until then.

    ``smaller_images`` says what an image with fewer pixels than the sensor is: "resized" from
    the whole view, or "cropped" out of the middle. Each pixel of the image acts as one pixel of
    the sensor, and ``readout_rate`` is shared out in the same proportion.

    ``internal_rate`` is how often the light is worked out between images, at least.
    """

    specs = {
        "light": ChannelSpec(3, "1"),
        "pixels": ChannelSpec(1, "1"),
        "events": ChannelSpec(5, "1"),
    }
    units = {
        "resolution": "1",
        "focal_length": "1",
        "f_number": "1",
        "lens_transmission": "1",
        "brighter": "1",
        "darker": "1",
        "readout_rate": "Hz",
        "longest_wait": "s",
        "row_time": "s",
        "event_time": "s",
        "longest_row": "s",
        "packet_time": "s",
    }

    resolution: Sequence[int] = (1280, 720)  # width and height of the sensor
    focal_length: float = 1000.0  # in pixels of the sensor
    f_number: float = 2.0  # of the lens; a lower one lets more light through
    lens_transmission: float = 0.9  # share of the light that its glass lets through
    brighter: float = 0.25
    darker: float = 0.25
    readout_rate: float = 0.0
    longest_wait: float = 0.01
    row_time: float = 0.0
    event_time: float = 0.0
    longest_row: float = math.inf
    packet_time: float = 1e-3  # events of this time travel together
    smaller_images: str = "resized"
    internal_rate: float | None = field(default=1000.0, kw_only=True)

    def __post_init__(self):
        super().__post_init__()
        if self.smaller_images not in ("resized", "cropped"):
            raise ValueError("smaller_images must be resized or cropped")
        if len(self.resolution) != 2 or min(self.resolution) < 1:
            raise ValueError("resolution must be the width and the height in pixels")
        if min(self.focal_length, self.f_number, self.packet_time) <= 0:
            raise ValueError("focal_length, f_number and packet_time must be above 0")
        if not 0 < self.lens_transmission <= 1:
            raise ValueError("lens_transmission must be above 0 and at most 1")
        if self.brighter <= 0 or not 0 < self.darker < 1:
            raise ValueError("brighter must be above 0, and darker between 0 and 1")
        if min(self.readout_rate, self.longest_wait, self.row_time, self.event_time) < 0:
            raise ValueError(
                "readout_rate, longest_wait, row_time and event_time can't be negative"
            )
        if self.readout_rate and self.row_time:
            raise ValueError("Set readout_rate or row_time, not both")
        for name, channel in self.channels.items():
            if channel.output_rate is not None:
                raise ValueError(f"{name}: an event camera has no output_rate")
            for stage in channel.pipeline.stages:
                if not type(stage).__module__.startswith("noisyboi.errors."):
                    continue
                kind = type(stage).__name__
                here = {"light": kind in _LIGHT, "events": kind in _EVENTS}
                pixel = type(stage).__module__ == event_errors.__name__
                pixel = pixel and kind not in (*_LIGHT, *_EVENTS)
                if not here.get(name, pixel):
                    hint = "; use FallingDrops" if kind in ("RainStreaks", "SnowFlakes") else ""
                    raise ValueError(f"{name}: {stage.name} doesn't work here{hint}")

    def apply(
        self,
        t: float,
        image: ArrayLike,
        *,
        previous: Events | None = None,
        linear: bool = False,
        unit: str | int = 0,
        depth: ArrayLike | None = None,
        focal: float | None = None,
        velocity: ArrayLike | None = None,
        turn_rate: ArrayLike | None = None,
        flow: ArrayLike | None = None,
        env: Environment | None = None,
        seed: int | None = None,
    ) -> Events:
        """The events from the image before up to this one. The first image gives none.

        ``t`` is the time of the image, in seconds since the camera was switched on. ``image`` has
        shape (h, w, 3), with red first, or (h, w) for shades of gray. Pass whole numbers or
        fractions from 0 to 1, as a screen shows them. With ``linear`` it is proportional to the
        light, where 1 is a white surface and lamps go far above. ``previous`` is the result for
        the image before; everything else is optional:

        - ``unit``: a name or number for each camera on the robot, as for ``Camera``
        - ``velocity`` (m/s) and ``turn_rate`` (rad/s): the camera's own motion, along its forward,
          left and up axes. ``velocity`` needs ``depth``.
        - ``flow``: (h, w, 2) how fast each pixel moves right and down, in pixels/s. It replaces
          ``velocity`` and ``turn_rate``, and can include other things that move.
        - ``depth``: (h, w) distance along the view in m, infinite for the sky
        - ``focal``: focal length of your image in pixels, by default that of the real lens

        If you pass the motion, the camera moves the image along between two of yours, so things
        may move by several pixels from one to the next. If you don't, they must move by less than
        about one pixel: 1000 images per second for things that move at 1000 pixels/s.

        Use the same ``seed`` for all images of a run.
        """
        t = float(t)
        if not math.isfinite(t):
            raise ValueError("t must be one finite number, in seconds")
        seed = self._seed(seed)
        own = int(stream(seed, "event camera", self.name, str(unit)).integers(2**63))
        image = np.asarray(image)
        clean, light = _read(
            np.repeat(image[..., None], 3, 2) if image.ndim == 2 else image, linear
        )
        h, w = shape = light.shape[:2]
        if previous is not None:
            if t <= previous.t:
                raise ValueError("previous must belong to an earlier image")
            if previous.shape != shape:
                raise ValueError(f"The image before had shape {previous.shape}, not {shape}")
        scale = max(self.resolution[0] / w, 1.0) if self.smaller_images == "resized" else 1.0
        focal = self.focal_length / scale if focal is None else float(focal)
        if focal <= 0:
            raise ValueError("focal must be above 0")
        depth = layer(depth, "depth", shape)
        if depth is not None and not np.all(depth > 0):
            raise ValueError("depth must be above 0; use infinity for the sky")
        flow = layer(flow, "flow", (h, w, 2))
        velocity, turn_rate = axes(velocity, "velocity"), axes(turn_rate, "turn_rate")
        if velocity.any() and depth is None and flow is None:
            warnings.warn("Pass the depth of the image to see the effect of velocity", stacklevel=2)

        env = env or Environment()
        start = t if previous is None else previous.t
        times = np.array([start, t]) if start < t else np.array([t, t + 1e-3])
        sampled = env.sample(times, seed)
        at_end = 0 if previous is None else 1
        ctx = FrameContext(
            t=np.full(h, t),
            rate=math.nan,
            clean={"light": light},
            env=_Lazy(sampled, lambda name: sampled[name][[at_end]]),
            rng=stream(own, "unused"),
            key=zlib.crc32(np.float64(t).tobytes()),
            shape=shape,
            exposure=0.0,
            gain=1.0,
            full=1.0,
            pixels=np.ones(3, dtype=np.float32),
            scale=scale,
            bayer=None,
            focal=focal,
            velocity=velocity,
            turn_rate=turn_rate,
            depth=depth,
            flow=flow,
            row_delay=np.zeros(h),
            shake_t=np.zeros(1),
            shake_angle=np.zeros((1, 3)),
        )
        stages = self.channels.get("light", Channel()).pipeline.stages
        moving = [
            s for s in stages if isinstance(s, LampFlicker) or getattr(s, "every_step", False)
        ]
        for stage in stages:
            if stage not in moving:
                light = self._stage("light", stage, light, ctx, own)
        # Light on the sensor behind the lens, from a matt surface.
        behind = self.lens_transmission / (4 * self.f_number**2) * ctx.env["illuminance"][0]
        lux = np.maximum(light @ _LUMA, 0) * np.float32(behind)

        temperature = float(ctx.env["temperature"][0])
        if previous is None:
            memory = self._switch_on(lux, ctx, own, temperature)
            rows = np.empty((0, 5))
        else:
            memory = replace(previous._memory)
            if temperature != memory.temperature:
                memory.pixels, memory.temperature = self._pixels(ctx, own), temperature
            if not ctx.moves:
                self._warn_if_too_far(memory, lux)
            rows = self._between(memory, lux, start, ctx, env, sampled, moving, own, seed)
        rows = self._send(rows, memory, ctx, own)
        return self._result(rows, start, t, clean, memory, ctx, own)

    def distort(
        self, points: ArrayLike, shape: tuple[int, int], focal: float | None = None
    ) -> np.ndarray:
        """Where points of the clean image end up in the events, as in ``Camera.distort``."""
        points = np.asarray(points, dtype=float)
        h, w = shape
        scale = max(self.resolution[0] / w, 1.0) if self.smaller_images == "resized" else 1.0
        focal = self.focal_length / scale if focal is None else focal
        middle = np.array([(w - 1) / 2, (h - 1) / 2])
        for stage in self.channels.get("light", Channel()).pipeline.stages:
            if isinstance(stage, LensDistortion):
                away = (points - middle) / focal
                points = middle + focal * away * stage.stretch((away**2).sum(-1, keepdims=True))
        return points

    def _stage(self, name, stage, x, ctx, seed):
        y = stage.apply(x, replace(ctx, rng=stream(seed, name, stage.name)))
        if name != "events" and getattr(y, "shape", None) != getattr(x, "shape", None):
            raise ValueError(f"{stage.name} changed the shape from {x.shape} to {y.shape}")
        return y

    def _pixels(self, ctx: FrameContext, seed: int) -> Pixels:
        x = Pixels.ideal(ctx.shape, math.log1p(self.brighter), -math.log1p(-self.darker))
        for stage in self.channels.get("pixels", Channel()).pipeline.stages:
            x = self._stage("pixels", stage, x, ctx, seed)
        return x

    def _switch_on(self, lux, ctx, seed, temperature) -> _Memory:
        """Every pixel has seen the first image for long enough to be used to it."""
        pixels = self._pixels(ctx, seed)
        level = np.log(lux + pixels.dark)
        rng = stream(seed, "first")
        speed, sigma = _follow(pixels, lux)
        leak = pixels.leak + pixels.leak_light * lux
        # Pixels whose noise comes closer than this to a threshold have fired and compared anew:
        # from Rice's formula, compared with how fast the leak brings new ones.
        limit = np.where(np.isfinite(pixels.brighter), pixels.brighter, 0)
        slowly = np.maximum(np.maximum(leak, 1e-3 * limit), 1e-9)
        often = np.where(np.isfinite(speed), speed, 0) * sigma / slowly
        near = sigma * np.sqrt(2 * np.log(np.maximum(often / 4, 1)))
        up, down = (
            np.where(np.isfinite(x), np.maximum(x - near, 0), 0)
            for x in (pixels.brighter, pixels.darker)
        )
        offset = np.clip(sigma * rng.standard_normal(ctx.shape, dtype=np.float32), -up, down)
        # Pixels last compared at different times, so they don't all leak at once.
        gone = rng.random(ctx.shape, dtype=np.float32) * np.maximum(up + offset, 0)
        gone = np.where(leak > 0, gone, 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            since = np.where(leak > 0, -gone / leak, 0).astype(np.float32)
        return _Memory(
            lux=lux,
            level=level,
            kept=level - gone + offset,
            offset=offset,
            ready=np.full(ctx.shape, -1.0, dtype=np.float32),
            since=since,
            pixels=pixels,
            temperature=temperature,
            travel=np.zeros(3),
            blown=np.zeros(3),
            waiting=np.empty((0, 5)),
        )

    def _warn_if_too_far(self, memory: _Memory, lux: np.ndarray) -> None:
        dark = memory.pixels.dark
        change = np.log((lux + dark) / (memory.lux + dark))[::3, ::3]
        change = np.abs(change - np.median(change))
        if (change > 1.0).mean() > 0.05:
            warnings.warn(
                "A lot changes between two images. If things move by more than a pixel, pass more "
                "images per second, or the motion (flow, or velocity and turn_rate)",
                stacklevel=3,
            )

    def _between(self, memory, lux, start, ctx, env, sampled, moving, own, seed):
        """Go from the last image to this one in small steps, and collect the events."""
        t = float(ctx.t[0])
        span = t - start
        before, after = memory.lux, lux
        turning = env.angular_vibration
        shaking = hasattr(turning, "sample") or np.any(turning)
        if shaking:
            memory.shake = self._shake(memory.shake, env, start, t, seed)
            _, shake_t, angle = memory.shake
        rate = self.internal_rate or 1000.0
        if shaking:
            rate = max(rate, 2000.0)
        n = max(1, math.ceil(span * rate - 1e-6))
        still = replace(ctx, shake_t=np.zeros(1), shake_angle=np.zeros((1, 3)))
        travels = still.moves
        if travels:
            furthest = np.quantile(np.abs(still.shift(np.full(ctx.shape[0], span))), 0.99)
            n = max(n, math.ceil(furthest - 1e-6))
        step = span / n
        rng = np.random.default_rng([int(stream(own, "pixels").integers(2**63)), ctx.key])
        env_at = {}

        def surroundings(share: float):
            def at(name):
                if name not in env_at:
                    env_at[name] = sampled[name]
                a, b = env_at[name]
                return np.broadcast_to(a + share * (b - a), (ctx.shape[0], *np.shape(a)))

            return _Lazy(sampled, at)

        def blown(share: float) -> np.ndarray:
            """How far the wind has moved the air by then, as it changes evenly in between."""
            a, b = sampled["wind"]
            return memory.blown + share * span * (a + 0.5 * share * (b - a))

        def image_at(share: float) -> np.ndarray:
            now = start + share * span
            x, y = before, after
            if travels or shaking:
                h = ctx.shape[0]
                images = []
                for image, own_time in ((before, start), (after, t)):
                    here = still
                    if shaking:
                        near = np.abs(shake_t - now) <= 2 * (shake_t[1] - shake_t[0])
                        here = replace(
                            ctx, shake_t=shake_t[near] - own_time, shake_angle=angle[near]
                        )
                    shift = here.shift(np.full(h, now - own_time))
                    far = np.abs(shift).max() > 1e-3
                    images.append(_move(image[..., None], shift)[..., 0] if far else image)
                x, y = images
            x = x + np.float32(share) * (y - x)
            if moving:
                moment = MomentContext(
                    **{
                        **{k: getattr(ctx, k) for k in ctx.__dataclass_fields__},
                        "t": np.full(ctx.shape[0], now),
                        "env": surroundings(share),
                        "exposure": step,
                        "travel": memory.travel + share * span * ctx.velocity,
                        "blown": blown(share),
                    }
                )
                x = x[..., None]
                for stage in moving:
                    x = self._stage("light", stage, x, moment, own)
                x = np.maximum(x[..., 0], 0)
            return x

        found = []
        now = image_at(0.0)
        for i in range(n):
            later = image_at((i + 1) / n)
            rows = _step(memory, now, later, step, rng, start + i * step)
            if self.row_time:
                self._busy(memory, rows, ctx.shape, step)
            for place, at, sign, cause in rows:
                y, x = np.divmod(place, ctx.shape[1])
                found.append((start + i * step + at, x, y, sign, cause))
            now = later
        memory.lux = lux
        memory.travel = memory.travel + span * ctx.velocity
        memory.blown = blown(1.0)
        if not found:
            return np.empty((0, 5))
        return np.column_stack([np.concatenate([f[i] for f in found]) for i in range(5)])

    def _share(self, shape: tuple[int, int]) -> float:
        """How many of the sensor's pixels the image has."""
        if self.smaller_images == "cropped":
            return 1.0
        return min(shape[0] * shape[1] / (self.resolution[0] * self.resolution[1]), 1.0)

    def _busy(self, memory: _Memory, found, shape, step: float) -> None:
        """Work out how long it now takes to read all rows, from the events of the last step."""
        places = [f[0] for f in found]
        n = sum(len(p) for p in places) / self._share(shape)  # on the whole sensor
        scan = 0.0
        if n * (self.row_time + self.event_time) > step:
            active = len(np.unique(np.concatenate(places) // shape[1])) / shape[0]
            rows = active * self.resolution[1]
            free = 1 - n * self.event_time / step
            scan = rows * (self.row_time + self.longest_row)
            if free > 0:
                scan = min(scan, rows * self.row_time / free)
            if not math.isfinite(scan):
                scan = n * self.event_time
        memory.scan = 0.5 * (memory.scan + scan)
        if memory.scan < self.row_time:
            memory.scan = 0.0

    def _shake(self, block, env, start, t, seed):
        """How far vibration has turned the camera, for a few seconds at a time."""
        number = math.floor(start / _BLOCK)
        last = max(math.ceil(t / _BLOCK), number + 1)
        if block is not None and block[0] == number and block[1][-1] >= t:
            return block
        rate = 4000.0
        times, angles = [], []
        for i in range(number, last):
            here = i * _BLOCK + np.arange(round(_BLOCK * rate)) / rate
            turn = env.sample(here, seed + i)["angular_vibration"]
            angle = np.cumsum(turn - turn.mean(axis=0), axis=0) / rate
            # Blocks meet at zero, so that nothing jumps in between.
            line = np.linspace(0, 1, len(here))[:, None]
            angle = angle - angle.mean(axis=0) * 1.0
            edge = np.clip(np.minimum(line, 1 - line) * _BLOCK / 0.1, 0, 1)
            times.append(here)
            angles.append(angle * edge * edge * (3 - 2 * edge))
        times.append(np.array([last * _BLOCK]))
        angles.append(np.zeros((1, 3)))
        return number, np.concatenate(times), np.concatenate(angles)

    def _send(self, rows, memory, ctx, seed):
        """Put the events in the order in which they leave the sensor."""
        for stage in self.channels.get("events", Channel()).pipeline.stages:
            rows = self._stage("events", stage, rows, ctx, seed)
        rows = rows[np.argsort(rows[:, 0], kind="stable")]
        if self.readout_rate and len(rows):
            each = 1 / (self.readout_rate * self._share(ctx.shape))
            at, memory.read_until = _queue(rows[:, 0], each, self.longest_wait, memory.read_until)
            rows = np.column_stack([at, rows[:, 1:]])[np.isfinite(at)]
        # What leaves after this image belongs to the next result.
        rows = np.concatenate([memory.waiting, rows])
        rows = rows[np.argsort(rows[:, 0], kind="stable")]
        now = np.searchsorted(rows[:, 0], ctx.t[0], side="right")
        memory.waiting = rows[now:]
        return rows[:now]

    def _result(self, rows, start, t, clean, memory, ctx, seed) -> Events:
        at = np.maximum(rows[:, 0], start)
        stamp, arrival, arrived = send(
            self.transport, at, at - start, self.packet_time, ctx.key, seed, memory.lost
        )
        if len(at):
            memory.lost = not arrived[-1]
        values = rows[:, 1:4].astype(np.int32)
        values[~arrived] = (-1, -1, 0)
        channel = ChannelResult(
            t=np.round(stamp, 6),
            values=values,
            t_true=at,
            t_arrival=arrival,
            delivered=arrived,
            clean=clean,
            errors={},
        )
        return Events({"events": channel}, t, ctx.shape, CAUSES[rows[:, 4].astype(int)], memory)


def _follow(pixels: Pixels, lux: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How fast each pixel follows the light, in Hz, and the noise of its logarithm."""
    light = lux + pixels.dark
    with np.errstate(invalid="ignore", divide="ignore"):
        slow = pixels.speed * light
        speed = 1 / (1 / slow + 1 / pixels.top_speed)
    noise = pixels.noise * np.where(np.isfinite(speed), speed, 0) / light
    return speed, np.sqrt(noise + pixels.floor**2)


def _step(memory: _Memory, now, later, step: float, rng, t: float) -> list[tuple]:
    """Follow all pixels through one small step from ``t`` on, in which the light changes evenly.

    Changes ``memory``, and returns the place, time after ``t``, sign and cause of the events.
    """
    p = memory.pixels
    middle = 0.5 * (now + later)
    speed, sigma = _follow(p, middle)
    # A low-pass filter, solved exactly for a logarithm that rises evenly.
    first, last = np.log(now + p.dark), np.log(later + p.dark)
    rise = last - first
    turns = np.minimum(2 * np.pi * speed * step, 1e6)
    behind = rise / turns
    level = last - behind + (memory.level - first + behind) * np.exp(-turns)
    level = level.astype(np.float32)
    slope = (level - memory.level) / np.float32(step)
    leak = p.leak + p.leak_light * middle
    waits = memory.ready > 0
    begin = np.where(waits, np.minimum(memory.ready, step), 0)
    # Distance to the remembered level, which a blind pixel follows until it is ready.
    gap = np.where(waits, -memory.offset, memory.level - memory.kept)
    out = []
    keys = (begin, gap, slope, leak, p.brighter, p.darker, sigma, speed, p.dead_time)
    keys = (*keys, memory.offset, memory.since)
    begin, gap, slope, leak, on, off, sigma, speed, dead, offset, since = (k.ravel() for k in keys)
    ready = memory.ready.ravel() - np.float32(step)
    kept = memory.kept.ravel().copy()
    where = np.flatnonzero(waits & (memory.ready <= step))
    # Pixels that get ready in this step start from the level at that moment.
    old = memory.level.ravel()
    kept[where] = old[where] + slope[where] * begin[where] + offset[where]
    offset, since = offset.copy(), since.copy()
    since[where] = begin[where]
    where = None
    for _ in range(100):
        left = step - begin
        change = slope + leak
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            goal = np.where(change > 0, on, -off)
            wait = (goal - gap) / change
            wait = np.where((gap >= on) | (gap <= -off), 0, wait)
            wait = np.where((wait >= 0) & (left > 0), wait, np.inf)
            # Noise can reach the threshold earlier. Rice's formula gives how often.
            mid = gap + 0.5 * change * np.minimum(left, wait)
            twice = -0.5 / np.maximum(sigma, 1e-9) ** 2
            often = np.where(np.isfinite(speed), speed, 0)
            up = often * np.exp(np.maximum(on - mid, 0) ** 2 * twice)
            down = often * np.exp(np.maximum(off + mid, 0) ** 2 * twice)
            chance = (up + down) * left
            early = rng.standard_exponential(len(gap), dtype=np.float32) * left / chance
        early = np.where((chance > 0) & (early < left), early, np.inf)
        noisy = early < wait
        when = np.where(noisy, early, wait)
        fired = np.flatnonzero(when < left)
        if not len(fired):
            break
        place = fired if where is None else where[fired]
        when, noisy = when[fired], noisy[fired]
        begin, slope, leak, on, off, sigma, speed, dead = (
            x[fired] for x in (begin, slope, leak, on, off, sigma, speed, dead)
        )
        gap = gap[fired] + (slope + leak) * when
        random_up = rng.random(len(fired), dtype=np.float32) * (up[fired] + down[fired]) < up[fired]
        rising = np.where(noisy, random_up, gap > 0)
        sign = np.where(rising, 1, -1)
        at = begin + when
        # What brought the pixel to its threshold: the largest part decides.
        by_noise = np.where(noisy, np.where(rising, on - gap, off + gap), 0)
        by_noise = np.maximum(by_noise, -offset[place] * sign)
        by_leak = np.where(rising, leak * (at - since[place]), 0)
        by_scene = np.abs(np.where(rising, on, off)) - np.maximum(by_noise, 0) - by_leak
        cause = np.where(by_leak > by_scene, _LEAK, _SCENE)
        cause = np.where(by_noise > np.maximum(by_scene, by_leak), _NOISE, cause).astype(np.uint8)
        read = at.astype(np.float64)
        if memory.scan:  # the pixel waits until it is the turn of its row
            row = place // memory.level.shape[1] / memory.level.shape[0]
            turn = np.ceil((t + read) / memory.scan - row) + row
            read = np.maximum(turn * memory.scan - t, read)
        out.append((place, read, sign, cause))
        # The new level to compare with holds the noise at the end of the dead time. If that is
        # short, it is still much like the noise that set off the event.
        height = np.where(noisy, np.where(rising, on - gap, -off - gap), 0)
        with np.errstate(invalid="ignore", over="ignore"):
            alike = np.exp(-2 * np.pi * np.minimum(speed, 1e9) * dead)
        fresh = rng.standard_normal(len(fired), dtype=np.float32) * sigma
        offset[place] = alike * height + np.sqrt(1 - alike**2) * fresh
        begin = (read + np.maximum(dead, 1e-6)).astype(np.float32)
        ready[place] = begin - step
        since[place] = begin
        kept[place] = old[place] + slope * begin + offset[place]
        gap = -offset[place]
        where = place
    # The leak lowers the level that a pixel compares with.
    leaks = (p.leak + p.leak_light * middle).ravel()
    span = np.clip(step - np.where(since > 0, since, 0), 0, step)
    kept -= leaks * span
    shape = memory.level.shape
    memory.level = level
    memory.kept, memory.offset = kept.reshape(shape), offset.reshape(shape)
    memory.ready = ready.reshape(shape).astype(np.float32)
    memory.since = (since - np.float32(step)).reshape(shape).astype(np.float32)
    return out


def _queue(t: np.ndarray, each: float, longest: float, until: float) -> tuple[np.ndarray, float]:
    """When a readout that takes ``each`` s per event is done with them, or infinity if lost."""
    number = np.arange(len(t))
    done = np.maximum.accumulate(np.maximum(t, until) - number * each) + (number + 1) * each
    if (done - t).max() <= longest:
        return done, float(done[-1])
    out = np.full(len(t), np.inf)
    # Go through it in blocks: what fits is spread evenly over the events of each.
    block = max(longest / 4, 20 * each)
    index = np.floor((t - t[0]) / block).astype(int)
    edges = np.flatnonzero(np.diff(index, prepend=-1, append=index[-1] + 1))
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        free = max(until, t[a])
        end = t[0] + (index[a] + 1) * block + longest
        room = max(int((end - free) / each), 0)
        keep = np.arange(a, b)
        if room < b - a:
            keep = a + np.floor(np.arange(room) * (b - a) / max(room, 1)).astype(int)
        if not len(keep):
            continue
        n = np.arange(len(keep))
        out[keep] = np.maximum.accumulate(np.maximum(t[keep], until) - n * each) + (n + 1) * each
        until = float(out[keep[-1]])
    return out, until
