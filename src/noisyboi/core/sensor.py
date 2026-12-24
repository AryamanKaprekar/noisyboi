"""What all sensors share: channels, timing, and running the pipelines."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike

from ..errors.system import Transport
from .environment import Environment
from .live import LiveRun
from .pipeline import Pipeline
from .random import stream
from .stage import Context, Group, Stage
from .timebase import Timebase

GROUPS = ("intrinsic", "environment", "system")


@dataclass(frozen=True)
class ChannelSpec:
    """What a channel measures. ``unit`` must be the SI unit."""

    axes: int
    unit: str


@dataclass(frozen=True)
class Channel:
    """One measuring element. By default its output rate matches the input."""

    pipeline: Pipeline = field(default_factory=Pipeline)
    output_rate: float | None = None  # Hz


@dataclass(frozen=True)
class ChannelResult:
    """Noisy data from one channel, plus the truth and the exact errors behind it.

    All arrays share the same rows. ``delivered`` is False, and ``values`` is NaN, where a packet
    was lost or the sensor had nothing to report, such as a GNSS receiver in a tunnel.
    ``errors[name]`` holds what each stage added; they sum to noisy minus clean, apart from
    those rows.
    """

    t: np.ndarray  # timestamp that the device reports
    values: np.ndarray
    t_true: np.ndarray  # when the sample was really taken
    t_arrival: np.ndarray  # when the program receives it
    delivered: np.ndarray
    clean: np.ndarray
    errors: Mapping[str, np.ndarray]

    def received(self) -> dict[str, np.ndarray]:
        """Only what the program would see, in order of arrival."""
        return {k: getattr(self, k)[self.delivered] for k in ("t", "t_arrival", "values")}


class Result(Mapping[str, ChannelResult]):
    """One ``ChannelResult`` per channel, as ``result["gyro"]`` or ``result.gyro``."""

    def __init__(self, channels: dict[str, ChannelResult]):
        self._channels = channels

    def __getitem__(self, name: str) -> ChannelResult:
        return self._channels[name]

    def __getattr__(self, name: str) -> ChannelResult:
        if name.startswith("_") or name not in self._channels:
            raise AttributeError(f"This result has no channel {name!r}")
        return self._channels[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._channels)

    def __len__(self) -> int:
        return len(self._channels)

    def __repr__(self) -> str:
        return f"Result({list(self._channels)})"


@dataclass(frozen=True)
class Sensor:
    """A device with one or more channels. Subclass it and set ``specs`` to add a sensor type.

    ``internal_rate`` is the lowest rate in Hz at which to simulate the physics. Set it well
    above twice the highest vibration or filter frequency.

    With ``live``, each call of ``apply`` goes on where the last one stopped, as in a simulation.
    ``seed`` then holds for the whole run, and is drawn at random if you give none. Otherwise
    it is the default for ``apply``.
    """

    specs: ClassVar[Mapping[str, ChannelSpec]] = {}
    units: ClassVar[Mapping[str, str]] = {}  # of any settings that a subclass adds

    channels: Mapping[str, Channel]
    transport: Transport = field(default_factory=Transport)
    internal_rate: float | None = None
    name: str = ""
    live: bool = field(default=False, kw_only=True)
    seed: int | None = field(default=None, kw_only=True)
    _run: LiveRun | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        if unknown := self.channels.keys() - self.specs.keys():
            raise ValueError(
                f"{type(self).__name__} has no channel {sorted(unknown)}; "
                f"choose from {list(self.specs)}"
            )
        if not self.channels:
            raise ValueError(f"Give at least one channel out of {list(self.specs)}")
        if self.live:
            if self.seed is None:
                object.__setattr__(self, "seed", np.random.SeedSequence().entropy)
            self.reset()

    def reset(self, seed: int | None = None) -> None:
        """Switch a live sensor off and on again, for when your simulation starts anew.

        It repeats the same run, unless you pass another ``seed``.
        """
        if not self.live:
            raise ValueError("Only a live sensor can be reset; create it with live=True")
        if seed is not None:
            object.__setattr__(self, "seed", seed)
        # Sensors with their own apply take one scan or image at a time anyway.
        if type(self).apply is Sensor.apply:
            self._require_live()
            object.__setattr__(self, "_run", LiveRun(self))

    def _require_live(self) -> None:
        if not self.internal_rate:
            raise ValueError("A live sensor needs an internal_rate, such as 2 kHz for an IMU")
        for name, channel in self.channels.items():
            if (channel.output_rate or 0) > self.internal_rate * (1 + 1e-6):
                raise ValueError(
                    f"output_rate {channel.output_rate:g} exceeds the internal "
                    f"{self.internal_rate:g} Hz"
                )
            for stage in channel.pipeline.stages:
                if not stage.live:
                    raise ValueError(
                        f"{name}: {stage.name} doesn't say that it works live. If its noise comes "
                        "from ctx.step_rng() and it looks at no other time steps, add live = True "
                        'to the class (docs/configuration.md, "Your own physics")'
                    )

    def _seed(self, seed: int | None) -> int:
        """The seed for one call: the one passed in, that of the sensor, or a random one."""
        if seed is None:
            seed = self.seed
        return np.random.SeedSequence().entropy if seed is None else seed

    def pipeline(self, channel: str) -> Pipeline:
        return self.channels[channel].pipeline

    def with_pipeline(self, channel: str, pipeline: Pipeline) -> Sensor:
        """A copy of this sensor with one channel's pipeline swapped."""
        changed = replace(self.channels[channel], pipeline=pipeline)
        return replace(self, channels={**self.channels, channel: changed})

    def only(self, *wanted: Group | str) -> Sensor:
        """Keep only some errors, by name such as "Bias", or by group.

        The groups are "intrinsic", "environment" and "system". "Transport" stands for the clock,
        the delay and lost packets, which are part of "system".
        """
        names = {s.name for c in self.channels.values() for s in c.pipeline.stages}
        if unknown := set(wanted) - set(GROUPS) - names - {"Transport"}:
            raise ValueError(
                f"Unknown {sorted(unknown)}; choose from the groups {GROUPS} or the errors of this "
                f"sensor: {sorted(names)}"
            )
        channels = {
            name: replace(c, pipeline=c.pipeline.only(wanted)) for name, c in self.channels.items()
        }
        keep = "system" in wanted or "Transport" in wanted
        transport = self.transport if keep else Transport()
        return replace(self, channels=channels, transport=transport)

    def check(self, clean: Mapping[str, np.ndarray]) -> None:
        """Override to warn about input that looks wrong for this sensor."""

    def apply(
        self,
        t: ArrayLike,
        *,
        env: Environment | None = None,
        seed: int | None = None,
        **clean: ArrayLike,
    ) -> Result:
        """Turn clean data into noisy data.

        ``t`` is in seconds and evenly spaced. Pass one array per channel, by name, in SI units
        and with shape (samples, axes). A channel that you pass no data for is left out of the
        result. The same ``seed`` gives the same result.

        For a live sensor, pass one time and one reading per channel, with shape (axes,), at every
        step of your simulation, or a few at once. The result has a row for each reading that the
        sensor gave since the last call. That can be none, if its own output rate is lower.
        ``env`` holds for this step.
        """
        if unknown := clean.keys() - self.channels.keys():
            raise ValueError(
                f"This {type(self).__name__} has no {sorted(unknown)}; it has {list(self.channels)}"
            )
        if not clean:
            raise ValueError(f"Pass clean data for at least one of {list(self.channels)}")
        if self.live:
            if seed is not None:
                raise ValueError("Give a live sensor its seed when you create or reset it")
            return self._run.apply(t, clean, env or Environment())
        seed = self._seed(seed)

        arrays = {k: _as_columns(x, k, len(t), self.specs[k].axes) for k, x in clean.items()}
        self.check(arrays)
        rates = {self.channels[name].output_rate for name in arrays}
        times = {rate: Timebase.build(t, self.internal_rate, rate) for rate in rates}
        grid = next(iter(times.values()))
        arrays = {name: grid.upsample(x) for name, x in arrays.items()}
        ctx = Context(
            t=grid.t,
            rate=grid.rate,
            clean=arrays,
            env=(env or Environment()).sample(grid.t, seed),
            rng=stream(seed, "unused"),
        )
        # Channels with the same output rate travel in the same packets.
        transport = self.transport.draw(stream(seed, "clock"))
        links = {
            rate: transport.apply(time.t_out, stream(seed, "transport", str(rate)))
            for rate, time in times.items()
        }
        results = {}
        for name, x in arrays.items():
            rate = self.channels[name].output_rate
            time = times[rate]
            memories: dict[tuple[str, str], dict] = {}
            results[name] = self._measure(
                name,
                x,
                ctx,
                keep=time.keep,
                t_out=time.t_out,
                link=links[rate],
                output_rate=rate or 1 / (time.t_in[1] - time.t_in[0]),
                seed=seed,
                memories=lambda *names, all=memories: all.setdefault(names, {}),
            )
        return Result(results)

    def _measure(
        self,
        name: str,
        x: np.ndarray,
        ctx: Context,
        *,
        keep: np.ndarray,
        t_out: np.ndarray,
        link: tuple[np.ndarray, np.ndarray, np.ndarray],
        output_rate: float,
        seed: int,
        memories: Callable[[str, str], dict],
    ) -> ChannelResult:
        """Run one channel, and keep the steps that the sensor puts out."""
        stamps, arrival, delivered = link
        ctx = replace(ctx, output_rate=output_rate)
        if len(x):
            pipeline = self.pipeline(name)
            values, errors = pipeline.run(x, ctx, keep, seed, name, memories)
            for stage in pipeline.stages:
                if type(stage).missing is Stage.missing:
                    continue
                missing = stage.missing(ctx.for_stage(ctx.rng, memories(name, stage.name)))
                if missing is not None:
                    delivered = delivered & ~missing[keep]
            values[~delivered] = np.nan
        else:
            values = x
            errors = {stage.name: x for stage in self.pipeline(name).stages}
        return ChannelResult(
            t=stamps,
            values=values,
            t_true=t_out,
            t_arrival=arrival,
            delivered=delivered,
            clean=x[keep],
            errors=errors,
        )


def _as_columns(x: ArrayLike, name: str, n: int, axes: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if axes == 1 and x.ndim == 1:
        x = x[:, None]
    if x.shape != (n, axes):
        raise ValueError(f"{name} must have shape ({n}, {axes}) to match t, got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} contains NaN or infinity")
    return x
