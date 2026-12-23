"""Build a sensor from a YAML configuration file."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import MISSING, fields
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml

from . import errors, sensors
from .core.params import Random
from .core.pipeline import Pipeline
from .core.sensor import Channel, Sensor
from .core.stage import Stage
from .errors.system import Transport
from .sensors.patterns import Grid, Mirror, Pattern, Rings
from .units import parse_quantity

DEFAULT = "adis16448"
VEHICLES = ("drone", "car")
_CONFIGS = files(__package__) / "configs"


class ConfigError(ValueError):
    """The configuration file has a mistake. The message says where."""


def builtin_configs() -> list[str]:
    """Names of the sensors that come with the library."""
    names = [f.name for f in _CONFIGS.iterdir()]
    return sorted(n.removesuffix(".yaml") for n in names if n.endswith(".yaml"))


def builtin_text(name: str = DEFAULT) -> str:
    """The text of a built-in configuration, to save and edit as your own."""
    if name not in builtin_configs():
        raise ConfigError(f"No built-in sensor {name!r}; choose from {builtin_configs()}")
    return (_CONFIGS / f"{name}.yaml").read_text(encoding="utf-8")


def load(
    source: str | Path = DEFAULT,
    custom: Iterable[type] = (),
    vehicle: str = "drone",
    *,
    live: bool = False,
    seed: int | None = None,
) -> Sensor:
    """Load a sensor from a built-in name such as "bmi088", or from the path of a YAML file.

    ``custom`` lists your own ``Stage``, ``Sensor`` and ``Pattern`` classes that the file refers to
    by class name. One with the same name as a built-in class takes its place.

    ``vehicle`` is what the sensor is mounted on: "drone", "car", or any other name under
    ``vehicles`` in the file. It changes the errors that depend on the vehicle.

    With ``live``, an IMU or GNSS receiver takes one reading at a time, as in a simulation. Its
    bias stays, its drift goes on and its noise is new each time. The other sensors always work
    one scan or image at a time. ``seed`` is for all calls, so that you needn't repeat it. Give
    every sensor on a vehicle a different one.
    """
    if isinstance(source, str) and source in builtin_configs():
        text = builtin_text(source)
    elif Path(source).is_file():
        text = Path(source).read_text(encoding="utf-8")
    else:
        raise ConfigError(f"{source} is neither a file nor one of {builtin_configs()}")
    return parse(text, custom, vehicle, live=live, seed=seed)


def parse(
    text: str,
    custom: Iterable[type] = (),
    vehicle: str = "drone",
    *,
    live: bool = False,
    seed: int | None = None,
) -> Sensor:
    """Build a sensor from the text of a configuration file. The settings are those of ``load``."""
    stages = {n: c for n in errors.__all__ if issubclass(c := getattr(errors, n), Stage)}
    kinds: dict[str, type[Sensor]] = {n: getattr(sensors, n) for n in sensors.__all__}
    patterns: dict[str, type[Pattern]] = {"Grid": Grid, "Mirror": Mirror, "Rings": Rings}
    for cls in custom:
        if issubclass(cls, Stage):
            stages[cls.__name__] = cls
        elif issubclass(cls, Sensor):
            kinds[cls.__name__] = cls
        elif issubclass(cls, Pattern):
            patterns[cls.__name__] = cls
        else:
            raise TypeError(f"{cls.__name__} must be a subclass of Stage, Sensor or Pattern")

    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ConfigError(f"Not valid YAML: {error}") from error
    data = dict(_mapping(data, "the file"))
    kind = _pick(kinds, data.pop("sensor", None), "sensor")
    name = str(data.pop("name", ""))
    rate = data.pop("internal_rate", None)
    internal_rate = None if rate is None else _value(rate, "Hz", "internal_rate")
    transport = _build(Transport, data.pop("transport", None) or {}, "", "transport")
    shared = {f.name for f in fields(Sensor)}
    own = [f.name for f in fields(kind) if f.init and f.name not in shared]
    data = _for_vehicle(data, data.pop("vehicles", None) or {}, vehicle, own)
    settings = {}
    for key in own:
        if key == "pattern" and key in data:
            settings[key] = _pattern(data.pop(key), patterns)
        elif key in data:
            settings[key] = _value(data.pop(key), kind.units.get(key), key)
    channels = {}
    for key, section in data.items():
        if key not in kind.specs:
            allowed = [
                "sensor",
                "name",
                "internal_rate",
                "transport",
                "vehicles",
                *own,
                *kind.specs,
            ]
            raise ConfigError(f"Unknown key {key!r}; use {allowed}")
        channels[key] = _channel(section, stages, kind.specs[key].unit, key)
    try:
        return kind(
            channels=channels,
            transport=transport,
            internal_rate=internal_rate,
            name=name,
            live=live,
            seed=seed,
            **settings,
        )
    except ValueError as error:
        raise ConfigError(str(error)) from error


def _for_vehicle(
    data: dict[str, Any], vehicles: Any, vehicle: str, own: list[str]
) -> dict[str, Any]:
    """Change the settings that the file lists for this vehicle, and keep all others.

    ``own`` are the settings of the sensor itself, which have no errors under them.
    """
    vehicles = _mapping(vehicles, "vehicles")
    if vehicle not in (known := {*VEHICLES, *vehicles}):
        raise ConfigError(f"Unknown vehicle {vehicle!r}; choose from {sorted(known)}")
    where = f"vehicles > {vehicle}"
    data = dict(data)
    for channel, changes in _mapping(vehicles.get(vehicle) or {}, where).items():
        if channel in own:
            data[channel] = changes
            continue
        if channel not in data:
            raise ConfigError(f"{where}: the file has no {channel!r} section")
        section = dict(_mapping(data[channel] or {}, channel))
        entries = list(section.get("errors") or [])
        names = [next(iter(e)) if isinstance(e, dict) else e for e in entries]
        for name, settings in _mapping(changes, f"{where} > {channel}").items():
            if name not in names:
                raise ConfigError(f"{where} > {channel}: the errors above have no {name!r}")
            place = names.index(name)
            entry = entries[place]
            old = (entry[name] or {}) if isinstance(entry, dict) else {}
            new = _mapping(settings, f"{where} > {channel} > {name}")
            entries[place] = {name: {**old, **new}}
        data[channel] = {**section, "errors": entries}
    return data


def _pattern(entry: Any, patterns: dict[str, type[Pattern]]) -> Pattern:
    name, settings = entry, {}
    if isinstance(entry, dict) and len(entry) == 1:
        ((name, settings),) = entry.items()
    elif not isinstance(entry, str):
        raise ConfigError(f"pattern: write it as 'Name: {{setting: value}}': {entry}")
    return _build(_pick(patterns, name, "pattern"), settings or {}, "1", f"pattern > {name}")


def _channel(section: Any, stages: dict[str, type[Stage]], unit: str, where: str) -> Channel:
    section = dict(_mapping(section or {}, where))
    rate = section.pop("output_rate", None)
    entries = section.pop("errors", None) or []
    if section:
        raise ConfigError(f"{where}: unknown keys {list(section)}; use output_rate and errors")
    if not isinstance(entries, list):
        raise ConfigError(f"{where}: errors must be a list, with each line starting with '-'")
    built = []
    for entry in entries:
        name, settings = entry, {}
        if isinstance(entry, dict) and len(entry) == 1:
            ((name, settings),) = entry.items()
        elif not isinstance(entry, str):
            raise ConfigError(f"{where}: write each error as 'Name: {{setting: value}}': {entry}")
        cls = _pick(stages, name, f"{where} error")
        built.append(_build(cls, settings or {}, unit, f"{where} > {name}"))
    try:
        pipeline = Pipeline(built)
    except ValueError as error:
        raise ConfigError(f"{where}: {error}") from error
    return Channel(pipeline, None if rate is None else _value(rate, "Hz", f"{where} output_rate"))


def _build(cls: type, settings: Any, unit: str, where: str) -> Any:
    settings = _mapping(settings, where)
    known = {f.name: f for f in fields(cls) if f.init}
    if unknown := settings.keys() - known.keys():
        raise ConfigError(f"{where}: unknown settings {sorted(unknown)}; use {list(known)}")
    required = {
        n for n, f in known.items() if f.default is MISSING and f.default_factory is MISSING
    }
    if missing := required - settings.keys():
        raise ConfigError(f"{where}: missing settings {sorted(missing)}")
    values = {}
    for key, value in settings.items():
        expected = cls.units.get(key)
        # Here x stands for the channel's own unit.
        expected = expected and "/".join(unit if p == "x" else p for p in expected.split("/"))
        values[key] = _value(value, expected, f"{where}.{key}")
    try:
        return cls(**values)
    except (TypeError, ValueError) as error:
        raise ConfigError(f"{where}: {error}") from error


def _value(value: Any, expected: str | None, where: str) -> Any:
    """Convert units in a number, a list, or a {sigma, mean} pair."""
    if isinstance(value, list):
        return [_value(v, expected, where) for v in value]
    if isinstance(value, dict) and "sigma" in value and value.keys() <= {"sigma", "mean"}:
        return Random(**{k: _value(v, expected, where) for k, v in value.items()})
    try:
        return parse_quantity(value, expected)
    except ValueError as error:
        if expected is None:
            return value  # a setting of a custom class that is not a number
        raise ConfigError(f"{where}: {error}") from error


def _mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{where} must be a set of 'key: value' lines")
    return value


def _pick(options: dict[str, type], name: Any, what: str) -> type:
    if name not in options:
        raise ConfigError(
            f"Unknown {what} {name!r}; choose from {sorted(options)}, "
            "or pass your own class to load(..., custom=[...])"
        )
    return options[name]
