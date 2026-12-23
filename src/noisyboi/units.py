"""Conversions to the SI units used everywhere, and parsing of values such as "20 mg"."""

from __future__ import annotations

import math
import re

G = 9.80665  # m/s^2 per g
MG = G * 1e-3
UG = G * 1e-6
DEG = math.pi / 180  # rad per degree
DPS = math.pi / 180  # rad/s per deg/s
DPH = DPS / 3600  # rad/s per deg/h
PERCENT = 0.01
UT = 1e-6  # T per microtesla
GAUSS = 1e-4  # T per gauss

# Each unit is its size in SI and its powers of (metre, second, kelvin, volt, tesla, dB, lux).
_NONE = (0, 0, 0, 0, 0, 0, 0)
_ACCELERATION = (1, -2, 0, 0, 0, 0, 0)
_TIME = (0, 1, 0, 0, 0, 0, 0)
_FIELD = (0, 0, 0, 0, 1, 0, 0)
_LEVEL = (0, 0, 0, 0, 0, 1, 0)
_UNITS = {
    "1": (1.0, _NONE),
    "rad": (1.0, _NONE),
    "deg": (math.pi / 180, _NONE),
    "mrad": (1e-3, _NONE),
    "%": (PERCENT, _NONE),
    "ppm": (1e-6, _NONE),
    "m": (1.0, (1, 0, 0, 0, 0, 0, 0)),
    "km": (1e3, (1, 0, 0, 0, 0, 0, 0)),
    "cm": (1e-2, (1, 0, 0, 0, 0, 0, 0)),
    "mm": (1e-3, (1, 0, 0, 0, 0, 0, 0)),
    "g": (G, _ACCELERATION),
    "mg": (MG, _ACCELERATION),
    "ug": (UG, _ACCELERATION),
    "s": (1.0, _TIME),
    "ms": (1e-3, _TIME),
    "us": (1e-6, _TIME),
    "min": (60.0, _TIME),
    "h": (3600.0, _TIME),
    "Hz": (1.0, (0, -1, 0, 0, 0, 0, 0)),
    "kHz": (1e3, (0, -1, 0, 0, 0, 0, 0)),
    "degC": (1.0, (0, 0, 1, 0, 0, 0, 0)),
    "K": (1.0, (0, 0, 1, 0, 0, 0, 0)),
    "mK": (1e-3, (0, 0, 1, 0, 0, 0, 0)),
    "V": (1.0, (0, 0, 0, 1, 0, 0, 0)),
    "T": (1.0, _FIELD),
    "uT": (UT, _FIELD),
    "nT": (1e-9, _FIELD),
    "gauss": (GAUSS, _FIELD),
    "mgauss": (GAUSS * 1e-3, _FIELD),
    "ugauss": (GAUSS * 1e-6, _FIELD),
    "GHz": (1e9, (0, -1, 0, 0, 0, 0, 0)),
    "dB": (1.0, _LEVEL),
    "dBsm": (1.0, _LEVEL),
    "e": (1.0, _NONE),  # electrons
    "um": (1e-6, (1, 0, 0, 0, 0, 0, 0)),
    "lux": (1.0, (0, 0, 0, 0, 0, 0, 1)),
}
_FACTOR = re.compile(r"(?:sqrt\((?P<root>[^()]+)\)|(?P<unit>[^()^]+))(?:\^(?P<power>\d))?")
_QUANTITY = re.compile(r"(?P<number>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(?P<unit>.*)")

Dimensions = tuple[float, ...]


def parse_unit(text: str) -> tuple[float, Dimensions]:
    """Size in SI and dimensions of a unit written like ``deg/s/sqrt(Hz)`` or ``m/s^2``."""
    size, dimensions = 1.0, _NONE
    for i, part in enumerate(text.replace("µ", "u").replace("μ", "u").split("/")):
        match = _FACTOR.fullmatch(part.strip())
        name = match and (match["root"] or match["unit"])
        if name not in _UNITS:
            raise ValueError(f"Unknown unit {text!r}; known units are {', '.join(_UNITS)}")
        power = int(match["power"] or 1) * (0.5 if match["root"] else 1) * (-1 if i else 1)
        unit_size, unit_dimensions = _UNITS[name]
        size *= unit_size**power
        dimensions = tuple(a + power * b for a, b in zip(dimensions, unit_dimensions, strict=True))
    return size, dimensions


def parse_quantity(value: str | float, expected: str | None = None) -> float:
    """Convert "20 mg" to SI. A plain number is taken to be in SI already."""
    match = _QUANTITY.fullmatch(str(value).strip())
    if isinstance(value, bool) or not match:
        raise ValueError(f"{value!r} is not a number with a unit")
    number = float(match["number"])
    if not match["unit"]:
        return number
    size, dimensions = parse_unit(match["unit"])
    if expected is not None and dimensions != parse_unit(expected)[1]:
        raise ValueError(f"{value!r} has the wrong kind of unit; it should be like {expected}")
    return number * size
