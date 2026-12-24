"""Pictures for docs/radar.md. Run with ``python docs/pictures/radar.py``."""

import numpy as np
from common import CLEAN, FALSE, NOISY, above, compare, only, panels, save

from noisyboi import Environment, Wall, box_echoes, vehicles
from noisyboi.units import DEG

# Boxes seen from a car that drives at 12 m/s: center, size, heading, kind, speed over the ground.
ROAD = [
    ((28, 0, 0), (4.4, 1.8, 1.5), 0, "car", (15, 0, 0)),
    ((52, 3.6, 0), (4.4, 1.8, 1.5), 180, "car", (-13, 0, 0)),
    ((75, -3.4, 1), (9, 2.5, 3.2), 0, "truck", (0, 0, 0)),
    ((40, -6, 0.2), (0.5, 0.6, 1.8), 90, "pedestrian", (0, 1.4, 0)),
]
OWN = np.array([12.0, 0, 0])


def boxes(ax, things=ROAD):
    for (x, y, _), (long, wide, _), heading, *_ in things:
        if heading == 90:
            long, wide = wide, long
        half = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1], [-1, -1]]) / 2
        ax.fill(*((half * [long, wide] + [x, y]).T), color="#d5d5d5", lw=0, zorder=0)


def road(names, env=None, things=ROAD, walls=(), scans=1, model="ars408", seed=1, own=OWN, **more):
    """Detections of the road, as points and causes, from so many scans."""
    names = (names,) if isinstance(names, str) else names
    settings = {k: more.pop(k) for k in tuple(more) if k[0].isupper()}
    radar = only(model, *names, **settings)
    centers, sizes, headings, kinds, speeds = (list(column) for column in zip(*things, strict=True))
    echoes = box_echoes(centers, sizes, np.radians(headings), kinds, speeds, spread=0)
    found, causes = [], []
    for scan in range(scans):
        r = radar.apply(
            0.1 * scan,
            echoes.points,
            rcs=echoes.rcs,
            velocities=echoes.velocities,
            velocity=own,
            walls=walls,
            env=env,
            seed=seed,
            **more,
        )
        found.append(r.points.values)
        causes.append(r.cause)
    return np.vstack(found), np.concatenate(causes)


def top(ax, points, cause, things=ROAD, x=(0, 110), y=(-14, 14), size=26, width=1.3, label="false"):
    boxes(ax, things)
    real = cause == "object"
    ax.scatter(
        *points[real, :2].T, s=size, facecolors="none", edgecolors=NOISY, lw=width, label="object"
    )
    if (~real).any():
        ax.scatter(*points[~real, :2].T, s=size, marker="x", c=FALSE, lw=width, label=label)
    ax.plot(0, 0, "+", color="#191919", ms=8)
    ax.set(xlabel="forward (m)", ylabel="left (m)", xlim=x, ylim=y)
    above(ax)


def view(name, title, label="false", x=(0, 110), y=(-14, 14), rails=(), size=(8, 2.3), **kwargs):
    points, cause = road(name, **kwargs)
    figure, (a,) = panels(title, size=size)
    top(a, points, cause, kwargs.get("things", ROAD), x=x, y=y, label=label)
    for wall in rails:
        a.plot(*zip(wall.start, wall.end, strict=True), color="#777777", lw=2, zorder=0)
    save("radar", name, figure)


def target(
    names, places, rcs=20.0, velocities=None, env=None, model="ars408", seed=1, t=None, **kw
):
    """One reflector at a time. Gives a dictionary of what the radar measures, NaN if missed."""
    names = (names,) if isinstance(names, str) else names
    settings = {k: kw.pop(k) for k in tuple(kw) if k[0].isupper()}
    radar = only(model, *names, **settings)
    keys = ("range", "angles", "speed", "rcs", "signal", "points")
    out = {k: [] for k in keys if k in ("signal", "points") or k in radar.channels}
    for i, place in enumerate(np.atleast_2d(places)):
        now = env(i) if callable(env) else env
        speed = None if velocities is None else np.atleast_2d(velocities[i])
        when = 0.1 * i if t is None else t
        r = radar.apply(when, place[None], rcs=[rcs], velocities=speed, env=now, seed=seed, **kw)
        mine = np.flatnonzero(r.cause == "object")
        for key in out:
            value = r[key].values
            width = value.shape[1] if value.ndim > 1 else 1
            value = value.reshape(-1, width)
            out[key].append(value[mine[0]] if len(mine) else np.full(width, np.nan))
    return {k: np.array(v) for k, v in out.items()}


def curve(name, title, x, y, xlabel, ylabel, size=(8, 2.3)):
    figure, (a,) = panels(title, size=size)
    a.plot(x, y, color=NOISY, lw=1.8)
    a.set(xlabel=xlabel, ylabel=ylabel)
    save("radar", name, figure)


# --- echo ---

rail = Wall(start=(0, 7), end=(110, 7), mirrored=0.6)
view(
    "MirrorGhosts",
    "A guardrail that mirrors unusually well shows cars again behind it",
    "ghost",
    walls=[rail],
    rails=[rail],
    y=(-10, 19),
    size=(8, 2.7),
    MirrorGhosts={"loss": 3},
)
near = [((12, 0, 0), (4.4, 1.8, 1.5), 0, "car", (15, 0, 0)), *ROAD[1:]]
view(
    "DoubleBounce",
    "A car close ahead shows up a second time, twice as far away (10 × as strong as usual)",
    "ghost",
    things=near,
    DoubleBounce={"vehicle_rcs": 10},
)
points, cause = road("Underbody", things=ROAD[:1], scans=40, Underbody={"loss": 20})
figure, (a,) = panels("Forty scans of one moving car, with ghosts 100 × as strong as usual")
top(a, points, cause, ROAD[:1], x=(20, 45), y=(-4, 4), size=14, width=0.9, label="ghost")
save("radar", "Underbody", figure)

far = np.geomspace(8, 200, 400)
level = target("GroundBounce", far[:, None] * [[1, 0, 0]], height=0.6)["signal"][:, 0]
flat = target((), far[:, None] * [[1, 0, 0]], height=0.6)["signal"][:, 0]
figure, (a,) = panels(
    "Echo of a reflector as it moves away, radar 0.6 m above the road", size=(8, 2.4)
)
compare(a, far, flat, level, "strength (dB)", "distance (m)")
save("radar", "GroundBounce", figure)

side = np.radians(np.linspace(-75, 75, 301))
ring = 30 * np.column_stack([np.cos(side), np.sin(side), 0 * side])
level = target("Antenna", ring)["signal"][:, 0]
flat = target((), ring)["signal"][:, 0]
figure, (a,) = panels("Echo of a reflector 30 m away, in different directions", size=(8, 2.4))
compare(a, np.degrees(side), flat, level, "strength (dB)", "to the left (degrees)")
save("radar", "Antenna", figure)

warmth = np.linspace(-40, 85, 40)
ahead = np.tile([50.0, 0, 0], (40, 1))
flat = target((), ahead)["signal"][:, 0]
level = target("PowerDrift", ahead, env=lambda i: Environment(temperature=warmth[i]))["signal"][
    :, 0
]
curve(
    "PowerDrift",
    "Change of every echo as the radar warms up. Clean: zero",
    warmth,
    level - flat,
    "temperature of the radar (°C)",
    "dB",
)
film = np.linspace(0, 0.5, 40)
level = target("WetCover", ahead, 40.0, env=lambda i: Environment(cover_water=film[i] / 1000))
flat40 = target((), ahead, 40.0)["signal"][:, 0]
curve(
    "WetCover",
    "What a film of water on the cover takes from every echo",
    film,
    level["signal"][:, 0] - flat40,
    "thickness of the water (mm)",
    "dB",
)
view("RainEcho", "Cloudburst of 100 mm/h, 5 scans", "rain", env=Environment(rain=100), scans=5)
view(
    "SnowEcho",
    "Very heavy snow, 20 mm/h, 20 × the usual leak, 40 scans",
    "snow",
    env=Environment(snow=20),
    scans=40,
    SnowEcho={"leak": 0.02},
)
far = np.linspace(5, 200, 60)
places = far[:, None] * [[1, 0, 0]]
flat = target((), places, 40.0)["signal"][:, 0]
figure, (a,) = panels("What fog takes from an echo. Clean: zero", size=(8, 2.4))
for see, color in ((200, CLEAN), (50, NOISY), (20, FALSE)):
    level = target("FogLoss", places, 40.0, env=Environment(fog_visibility=see))["signal"][:, 0]
    a.plot(far, level - flat, color=color, lw=1.8, label=f"visibility {see} m")
a.set(xlabel="distance (m)", ylabel="dB")
above(a)
save("radar", "FogLoss", figure)
view(
    "RadarInterference",
    "Fifty other radars around, 20 scans",
    "from other radars",
    env=Environment(other_radars=50),
    scans=20,
    y=(-125, 125),
    x=(0, 255),
)
view("RoadClutter", "Drain covers and joints in the road, 10 scans", "clutter", scans=10)
view(
    "FalseAlarms",
    "Detections of nothing at all, 40 scans",
    "noise",
    scans=40,
    y=(-125, 125),
    x=(0, 255),
)

# --- range, angles, speed ---

far = np.linspace(5, 60, 60)
places = far[:, None] * [[1.0, 0, 0]]
error = 100 * (target("Bias", places, seed=3)["range"][:, 0] - far)
noise = 100 * (target("EchoNoise", np.tile([40.0, 0, 0], (100, 1)))["range"][:, 0] - 40)
weak = 100 * (target("EchoNoise", np.tile([40.0, 0, 0], (100, 1)), -13.0)["range"][:, 0] - 40)
curve("Bias", "Error of the distance. Clean: zero", far, error, "true distance (m)", "cm")
figure, (a,) = panels("Distance to a reflector 40 m away, 100 scans. Clean: zero", size=(8, 2.4))
a.plot(weak, ".-", color=FALSE, lw=0.7, ms=4, label="weak echo")
a.plot(noise, ".-", color=NOISY, lw=0.7, ms=4, label="strong echo")
a.set(xlabel="scan", ylabel="error (cm)")
above(a)
save("radar", "EchoNoise", figure)
level = target("TemperatureBias", ahead, env=lambda i: Environment(temperature=warmth[i]), seed=2)
curve(
    "TemperatureBias",
    "Error of the distance as the radar warms up. Clean: zero",
    warmth,
    1000 * (level["range"][:, 0] - 50),
    "temperature of the radar (°C)",
    "mm",
)
close = np.linspace(0.05, 1, 200)
r = target("RangeLimits", close[:, None] * [[1.0, 0, 0]])["range"][:, 0]
figure, (a,) = panels("Something very close to the radar", size=(8, 2.3))
compare(a, close, close, r, "measured (m)", "true distance (m)", lw=1.6)
save("radar", "RangeLimits", figure)

fast = np.linspace(-40, 40, 81)
towards = fast[:, None] * [[1.0, 0, 0]]
r = target("DopplerShift", np.tile([50.0, 0, 0], (81, 1)), velocities=towards, model="cir304")
curve(
    "DopplerShift",
    "Error of the distance of a spinning radar. Clean: zero",
    fast,
    100 * (r["range"][:, 0] - 50),
    "speed: closer (negative) or away (m/s)",
    "cm",
)
rows = np.linspace(40, 41, 200)
r = target("Quantization", rows[:, None] * [[1.0, 0, 0]])["points"][:, 0]
figure, (a,) = panels("Something that moves away by 1 m", size=(8, 2.3))
compare(a, rows, rows, r, "measured (m)", "true distance (m)")
save("radar", "Quantization", figure)

side = np.radians(np.linspace(-58, 58, 117))
ring = 30 * np.column_stack([np.cos(side), np.sin(side), 0 * side])
r = target("CoverBend", ring, seed=2)["angles"][:, 0]
curve(
    "CoverBend",
    "Error of the direction. Clean: zero",
    np.degrees(side),
    np.degrees(r - side),
    "true direction, to the left (degrees)",
    "degrees",
)
angles = np.radians([-55, -40, -20, 0, 20, 40, 55])
figure, (a,) = panels("Seven reflectors 40 m away, 60 scans", size=(8, 3.0))
for angle in angles:
    place = 40 * np.array([np.cos(angle), np.sin(angle), 0])
    p = target("AngleNoise", np.tile(place, (60, 1)), 5.0)["points"]
    a.scatter(p[:, 1], p[:, 0], s=7, c=NOISY, lw=0, label="measured" if angle == 0 else None)
    a.plot(place[1], place[0], "+", color="#191919", ms=9, label="true" if angle == 0 else None)
a.set(xlabel="left (m)", ylabel="forward (m)", xlim=(38, -38))
above(a, markerscale=1.3)
save("radar", "AngleNoise", figure)

steps = np.arange(200)
speeds = 5 + 0.05 * steps
r = target(
    "SpeedFolding",
    np.tile([40.0, 0, 0], (200, 1)),
    velocities=speeds[:, None] * [[1.0, 0, 0]],
    seed=1,
    SpeedFolding={"chance": 0.03},
)
figure, (a,) = panels("A car that speeds up, 15 times the usual chance", size=(8, 2.3))
a.plot(steps, speeds, color=CLEAN, lw=2.4, label="clean")
a.plot(steps, r["speed"][:, 0], ".", color=NOISY, ms=4, label="with the error")
a.set(xlabel="scan", ylabel="speed (m/s)")
above(a)
save("radar", "SpeedFolding", figure)

# --- points ---

points, cause = road("FrameMisalignment", FrameMisalignment={"angles": [0, 0, 3 * DEG]})
figure, (a,) = panels("Mounted 3 degrees off, 15 times the usual error", size=(8, 2.3))
top(a, points, cause)
save("radar", "FrameMisalignment", figure)

around = np.radians(np.arange(0, 360, 1.0))
circle = 60 * np.column_stack([np.cos(around), np.sin(around), 0 * around])
moving = (
    only("cir304", "MotionDistortion")
    .apply(0.0, circle, rcs=np.full(360, 20.0), velocity=[25.0, 0, 0], seed=1)
    .points.values
)
figure, (a,) = panels("Posts in a circle, seen while driving at 25 m/s", size=(5.6, 3.6))
a.scatter(*circle[:, :2].T, s=4, c=CLEAN, lw=0, label="clean")
a.scatter(*moving[:, :2].T, s=4, c=NOISY, lw=0, label="with the error")
a.plot(0, 0, "+", color="#191919", ms=8)
a.set(xlabel="forward (m)", ylabel="left (m)", aspect="equal")
a.legend(loc="center left", bbox_to_anchor=(1, 0.5), markerscale=3)
save("radar", "MotionDistortion", figure)

place = np.tile([100.0, 0, 0], (80, 1))
env = vehicles.car(speed=20, road="cobblestone")
r = target("Shake", place, env=env, model="cir304", seed=1)
figure, (a,) = panels("Direction of a post, on a car on cobblestones. Clean: zero", size=(8, 2.3))
a.plot(
    np.degrees(np.arctan2(r["points"][:, 1], r["points"][:, 0])), ".-", color=NOISY, lw=0.8, ms=4
)
a.set(xlabel="scan", ylabel="degrees")
save("radar", "Shake", figure)
