"""A made-up street that every camera, LiDAR and radar picture looks at.

It is built from boxes and balls, and beams are cast into it. Axes are forward, left and up from
the sensor, in metres. The sensor is ``UP`` above the road.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
from scipy.ndimage import gaussian_filter, zoom

UP = 1.6
SUN = np.array([0.35, 0.65, 0.68]) / np.linalg.norm([0.35, 0.65, 0.68])


@dataclass(frozen=True)
class Thing:
    center: tuple[float, float, float]  # the height is above the road
    size: tuple[float, float, float]
    color: tuple[float, float, float]
    warmth: float  # degrees C
    kind: str = "wall"
    reflectivity: float = 0.4
    round: bool = False


def car(x: float, y: float, color, warm: bool = True) -> list[Thing]:
    engine, tires = (24.0, 30.0) if warm else (11.0, 10.0)
    dark, rear = (0.03, 0.04, 0.05), x - 2.2
    parts = [
        Thing((x, y, 0.62), (4.4, 1.8, 0.75), color, engine - 8, "car", 0.5),
        Thing((x - 0.15, y, 1.2), (2.3, 1.5, 0.55), dark, engine - 10, "car", 0.1),
        Thing((x - 0.15, y, 1.49), (2.0, 1.45, 0.06), color, engine - 9, "car", 0.5),
        Thing((rear, y, 0.55), (0.06, 0.5, 0.14), (0.8, 0.8, 0.75), engine - 8, "car", 3.0),
    ]
    for side in (-0.68, 0.68):
        for along in (-1.35, 1.35):
            place = (x + along, y + 1.18 * side, 0.32)
            parts.append(Thing(place, (0.64, 0.24, 0.64), dark, tires, "car", 0.1))
        parts.append(
            Thing((rear, y + side, 0.8), (0.06, 0.34, 0.14), (0.9, 0.05, 0.04), 18, "lamp", 2.0)
        )
    parts.append(Thing((rear, y - 0.5, 0.33), (0.1, 0.1, 0.08), dark, 60 if warm else 10, "car"))
    return parts


def person(x: float, y: float, coat) -> list[Thing]:
    return [
        Thing((x, y, 1.1), (0.28, 0.48, 0.65), coat, 24, "person", 0.4),
        Thing((x, y + 0.12, 0.4), (0.18, 0.17, 0.8), (0.05, 0.06, 0.12), 22, "person", 0.2),
        Thing((x + 0.15, y - 0.12, 0.4), (0.18, 0.17, 0.8), (0.05, 0.06, 0.12), 22, "person", 0.2),
        Thing((x, y, 1.6), (0.25, 0.25, 0.28), (0.62, 0.4, 0.3), 32, "person", 0.4, True),
    ]


def tree(x: float, y: float) -> list[Thing]:
    green = (0.1, 0.22, 0.05)
    return [
        Thing((x, y, 1.4), (0.3, 0.3, 2.8), (0.16, 0.1, 0.06), 9, "trunk", 0.3),
        Thing((x, y, 4.0), (3.4, 3.4, 3.0), green, 8, "leaves", 0.5, True),
        Thing((x + 0.8, y + 0.7, 5.0), (2.4, 2.4, 2.2), green, 8, "leaves", 0.5, True),
    ]


STREET: list[Thing] = [
    Thing((16, -11.5, 4.0), (20, 8, 8), (0.55, 0.42, 0.3), 12, "house", 0.45),
    Thing((40, -12.0, 5.5), (22, 8, 11), (0.42, 0.2, 0.15), 12, "house", 0.3),
    Thing((66, -11.5, 4.5), (24, 8, 9), (0.6, 0.58, 0.52), 12, "house", 0.6),
    Thing((22, 14.0, 5.0), (26, 8, 10), (0.6, 0.55, 0.42), 12, "house", 0.5),
    Thing((52, 14.5, 4.0), (28, 8, 8), (0.36, 0.42, 0.45), 12, "house", 0.4),
    Thing((15, -4.0, 1.3), (0.08, 0.08, 2.6), (0.4, 0.4, 0.42), 9, "pole", 0.5),
    Thing((15, -4.0, 2.5), (0.04, 0.8, 0.8), (0.75, 0.04, 0.04), 9, "sign", 30.0),
    Thing((14.97, -4.0, 2.5), (0.02, 0.56, 0.14), (0.95, 0.95, 0.95), 9, "sign", 30.0),
    *car(17, 0.0, (0.05, 0.16, 0.42)),
    *car(30, 3.6, (0.5, 0.5, 0.52)),
    *car(11, 6.4, (0.45, 0.06, 0.05), warm=False),
    *car(38, -2.9, (0.65, 0.63, 0.58), warm=False),
    *person(12.5, -3.6, (0.7, 0.45, 0.05)),
    *person(21, 8.2, (0.15, 0.3, 0.2)),
    *tree(24, -5.0),
    *tree(45, -5.2),
    *tree(33, 8.6),
]


@dataclass(frozen=True)
class Seen:
    """What each beam finds. The distance is infinite for the sky."""

    distance: np.ndarray
    normal: np.ndarray
    thing: np.ndarray  # row in the list of things, or -1 for the ground and the sky
    place: np.ndarray

    @property
    def ground(self) -> np.ndarray:
        return (self.thing < 0) & np.isfinite(self.distance)


def cast(start, toward: np.ndarray, things: list[Thing] | None = None) -> Seen:
    """Follow beams from ``start`` (above the road) in the directions ``toward``, shape (n, 3)."""
    things = STREET if things is None else things
    n = len(toward)
    start = np.broadcast_to(np.asarray(start, dtype=float), (n, 3))
    row = np.arange(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        to_road = np.where(toward[:, 2] < 0, -start[:, 2] / toward[:, 2], np.inf)
        best = np.where(to_road > 1e-6, to_road, np.inf)
        normal = np.tile([0.0, 0.0, 1.0], (n, 1))
        found = np.full(n, -1)
        for number, thing in enumerate(things):
            half = np.asarray(thing.size) / 2
            away = np.asarray(thing.center) - start
            if thing.round:
                d, o = toward / half, -away / half
                a, b, c = (d * d).sum(1), (d * o).sum(1), (o * o).sum(1) - 1
                root = b * b - a * c
                reach = np.where(root > 0, (-b - np.sqrt(np.maximum(root, 0))) / a, np.inf)
                out = (o + reach[:, None] * d) / half
                out = out / np.linalg.norm(out, axis=1, keepdims=True)
            else:
                first, second = (away - half) / toward, (away + half) / toward
                near, far = np.minimum(first, second), np.maximum(first, second)
                axis = np.argmax(near, axis=1)
                reach = near[row, axis]
                reach = np.where(reach < far.min(axis=1), reach, np.inf)
                out = np.zeros((n, 3))
                out[row, axis] = -np.sign(toward[row, axis])
            closer = (reach > 1e-6) & (reach < best)
            best = np.where(closer, reach, best)
            normal[closer], found[closer] = out[closer], number
        place = start + np.where(np.isfinite(best), best, 0)[:, None] * toward
    return Seen(best, normal, found, place)


@cache
def _speckle(seed: int, size: int = 512, blur: float = 1.0) -> np.ndarray:
    x = gaussian_filter(
        np.random.default_rng(seed).standard_normal((size, size)), blur, mode="wrap"
    )
    return x / x.std()


def _texture(seed: int, u: np.ndarray, v: np.ndarray, blur: float = 1.0) -> np.ndarray:
    x = _speckle(seed, blur=blur)
    return x[np.floor(u).astype(int) % len(x), np.floor(v).astype(int) % len(x)]


def _ground_color(p: np.ndarray, distance: np.ndarray) -> np.ndarray:
    x, y = p[:, 0], p[:, 1]
    fade = np.exp(-distance / 25)
    grain = _texture(1, x * 40, y * 40) * fade + 0.6 * _texture(2, x * 4, y * 4, 2.0)
    color = np.repeat((0.085 * (1 + 0.16 * grain))[:, None], 3, axis=1)
    curb = (y > 7.4) | (y < -2.4 - 1.6)
    slabs = 0.3 * (1 + 0.06 * grain - 0.25 * ((x % 1 < 0.04) | (y % 1 < 0.04)))
    color[curb] = (slabs[:, None] * [1, 0.97, 0.9])[curb]
    line = (np.abs(y - 1.8) < 0.07) & (x % 6 < 3) | (np.abs(y + 1.9) < 0.07)
    color[line & ~curb] = 0.75
    grass = (y > 18) | (y < -16) | (x > 82)
    color[grass] = (np.array([0.1, 0.2, 0.05]) * (1 + 0.2 * grain[:, None]))[grass]
    return color


def _house(p: np.ndarray, normal: np.ndarray, color: np.ndarray, distance) -> np.ndarray:
    along = np.where(np.abs(normal[:, 0]) > 0.5, p[:, 1], p[:, 0])
    fade = np.exp(-distance / 30)
    color = color * (1 + 0.05 * fade * _texture(3, along * 30, p[:, 2] * 30))[:, None]
    row = np.floor(p[:, 2] / 0.12)
    brick = ((p[:, 2] / 0.12) % 1 < 0.12) | ((along / 0.4 + 0.5 * (row % 2)) % 1 < 0.05)
    color = np.where(brick[:, None], color * (1 - 0.25 * fade[:, None]), color)
    a, b = along % 2.6, p[:, 2] % 2.8
    frame = (a > 0.7) & (a < 1.9) & (b > 0.9) & (b < 2.4)
    pane = (a > 0.78) & (a < 1.82) & (b > 0.98) & (b < 2.32) & (np.abs(a - 1.3) > 0.03)
    color = np.where(frame[:, None], 0.75, color)
    return np.where(pane[:, None], np.array([0.07, 0.1, 0.13]), color)


def _sky(toward: np.ndarray) -> np.ndarray:
    high = np.clip(toward[:, 2:], 0, 1)
    blue = np.array([0.62, 0.74, 0.88]) * (1 - high) ** 1.5 + np.array([0.16, 0.34, 0.68]) * high
    flat = toward[:, :2] / np.maximum(high + 0.12, 0.05)
    cloud = _texture(5, flat[:, 0] * 60 + 90, flat[:, 1] * 60 + 40, 12.0)
    cloud = np.clip(0.5 * cloud, 0, 1)[:, None] * 0.75
    return blue * (1 - cloud) + 0.93 * cloud


def view(width: int, height: int, focal: float, start=(0.0, 0.0, UP)):
    """Unit directions of the pixels of a camera, and the length of each beam per depth."""
    left = ((width - 1) / 2 - np.arange(width)) / focal
    up = ((height - 1) / 2 - np.arange(height)) / focal
    toward = np.stack(np.broadcast_arrays(1.0, left[None, :], up[:, None]), axis=-1).reshape(-1, 3)
    length = np.linalg.norm(toward, axis=1)
    return toward / length[:, None], length


@cache
def photo(width: int = 640, height: int = 360, focal: float = 480.0, forward: float = 0.0):
    """A clean linear image (h, w, 3), where 1 is white, and its depth (h, w)."""
    fine = 2
    start = (forward, 0.0, UP)
    toward, _ = view(width * fine, height * fine, focal * fine)
    seen = cast(start, toward)
    color = _sky(toward)
    ground, hit = seen.ground, seen.thing >= 0
    color[ground] = _ground_color(seen.place[ground], seen.distance[ground])
    own = np.array([t.color for t in STREET])
    color[hit] = own[seen.thing[hit]]
    kinds = np.array([t.kind for t in STREET])
    kind = np.where(hit, kinds[seen.thing], "")
    house = kind == "house"
    color[house] = _house(seen.place[house], seen.normal[house], color[house], seen.distance[house])
    leaves = kind == "leaves"
    p = seen.place[leaves]
    speck = _texture(7, (p[:, 0] + p[:, 1]) * 14, p[:, 2] * 14, 1.5)
    color[leaves] *= np.clip(1 + 0.45 * speck, 0.2, 2.5)[:, None]
    solid = ground | hit
    facing = np.clip(seen.normal[solid] @ SUN, 0, 1)
    shade = np.isfinite(
        cast(seen.place[solid] + 1e-3 * seen.normal[solid], np.tile(SUN, (solid.sum(), 1))).distance
    )
    light = 0.42 + 1.05 * facing * ~shade
    color[solid] *= light[:, None] * np.where(shade[:, None], [0.92, 0.98, 1.1], 1.0)
    lamp = kind == "lamp"
    color[lamp] = np.array([1.0, 0.08, 0.05])
    image = color.reshape(height, fine, width, fine, 3).mean(axis=(1, 3))
    toward, length = view(width, height, focal)
    depth = (cast(start, toward).distance / length).reshape(height, width)
    return np.clip(image, 0, 1).astype(np.float32), depth


def mask(kind: str, width: int = 640, height: int = 360, focal: float = 480.0) -> np.ndarray:
    """Where things of one kind are in the photo, as (h, w) numbers from 1, and 0 elsewhere."""
    toward, _ = view(width, height, focal)
    seen = cast((0.0, 0.0, UP), toward).thing
    rows = [i for i, t in enumerate(STREET) if t.kind == kind]
    return np.where(np.isin(seen, rows), seen + 1, 0).reshape(height, width)


@cache
def heat(width: int = 640, height: int = 360, focal: float = 480.0, forward: float = 0.0):
    """Clean temperatures (h, w) in degrees C on a night at 8 degrees, and their depth."""
    toward, length = view(width, height, focal)
    seen = cast((forward, 0.0, UP), toward)
    warmth = np.array([t.warmth for t in STREET] + [0.0])
    x = warmth[seen.thing]
    sky = ~np.isfinite(seen.distance)
    x[sky] = -8 - 22 * np.clip(toward[sky, 2] * 2, 0, 1)
    p = seen.place[seen.ground]
    asphalt = (p[:, 1] < 7.4) & (p[:, 1] > -4)
    x[seen.ground] = np.where(asphalt, 10.5, 8.5) + 0.15 * _texture(
        2, p[:, 0] * 4, p[:, 1] * 4, 2.0
    )
    house = np.isin(seen.thing, [i for i, t in enumerate(STREET) if t.kind == "house"])
    p, normal = seen.place[house], seen.normal[house]
    along = np.where(np.abs(normal[:, 0]) > 0.5, p[:, 1], p[:, 0])
    a, b = along % 2.6, p[:, 2] % 2.8
    pane = (a > 0.7) & (a < 1.9) & (b > 0.9) & (b < 2.4)
    x[house] = np.where(pane, 15.5, 11.5) + 0.1 * _texture(3, along * 5, p[:, 2] * 5, 2.0)
    leaves = np.isin(seen.thing, [i for i, t in enumerate(STREET) if t.kind == "leaves"])
    p = seen.place[leaves]
    x[leaves] += 0.4 * _texture(7, (p[:, 0] + p[:, 1]) * 14, p[:, 2] * 14, 1.5)
    depth = (seen.distance / length).reshape(height, width)
    return x.reshape(height, width).astype(np.float32), depth


def scan(directions: np.ndarray, start=(0.0, 0.0, UP), things: list[Thing] | None = None):
    """What a LiDAR needs: the points, the angle at which each beam arrives, and reflectivity."""
    things = STREET if things is None else things
    seen = cast(start, directions, things)
    hit = np.isfinite(seen.distance) & (seen.distance < 150)
    points = np.where(hit[:, None], directions * np.where(hit, seen.distance, 0)[:, None], np.nan)
    incidence = np.arccos(np.clip(-np.sum(directions * seen.normal, axis=1), 0, 1))
    shine = np.array([t.reflectivity for t in things] + [0.2])
    reflectivity = np.where(seen.thing >= 0, shine[seen.thing], 0.2)
    return points, np.where(hit, incidence, 0.0), reflectivity


def enlarge(image: np.ndarray, times: int) -> np.ndarray:
    """Make single pixels visible."""
    return zoom(image, (times, times) + (1,) * (image.ndim - 2), order=0)
