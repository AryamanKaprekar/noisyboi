"""Pictures for docs/lidar.md. Run with ``python docs/pictures/lidar.py``."""

from dataclasses import replace

import numpy as np
from common import CLEAN, FALSE, NOISY, above, compare, only, panels, save
from scene import UP, Thing, scan

from noisyboi import Environment, load, vehicles
from noisyboi.units import DEG

BEAMS = load("hdl_32e").beams(t=3600.0)
WALL = [Thing((55, 0, 5), (10, 200, 60), (1, 1, 1), 10, "wall", 0.5)]


def run(names, env=None, things=None, model="hdl_32e", beams=None, seed=1, **kwargs):
    """One scan of the street, with only these errors. Also gives the clean scan."""
    names = (names,) if isinstance(names, str) else names
    settings = {k: kwargs.pop(k) for k in tuple(kwargs) if k[0].isupper()}
    lidar = replace(only(model, *names, **settings), returns=kwargs.pop("returns", 1))
    beams = BEAMS if beams is None else beams
    points, incidence, reflectivity = scan(beams.directions, things=things)
    clean = dict(points=points, incidence=incidence, reflectivity=reflectivity)
    r = lidar.apply(
        beams.t, directions=beams.directions, ring=beams.ring, env=env, seed=seed, **clean, **kwargs
    )
    return r, points, incidence, reflectivity


def above_view(ax, points, color=NOISY, size=0.7, x=(-25, 65), y=(-22, 22), **kwargs):
    """The cloud seen from above, with the sensor as a cross."""
    ax.scatter(points[:, 0], points[:, 1], s=size, c=color, lw=0, **kwargs)
    ax.plot(0, 0, "+", color="#191919", ms=7)
    ax.set(xlabel="forward (m)", ylabel="left (m)", xlim=x, ylim=y, aspect="equal")
    ax.grid(False)


def clouds(name, title, names=None, before="Clean", size=0.7, **kwargs):
    """The street from above: clean, and with the error. False points are orange."""
    r, points, *_ = run(names or name, **kwargs)
    figure, (a, b) = panels(before, title, size=(8, 2.5))
    above_view(a, points, CLEAN, size)
    got = r.points.values
    above_view(b, got[r.hit], NOISY, size)
    false = got[~r.hit & np.isfinite(got[:, 0])]
    if len(false):
        above_view(b, false, FALSE, 4, label="false points")
        above(b, markerscale=3)
    save("lidar", name, figure)


def reach(name, unit, cases, reflectivity=0.2, names=None, incidence=0.0, title=None):
    """How far a surface can be seen under different conditions."""
    lidar = only("hdl_32e", *(names or (name, "Detection")))
    distance = np.linspace(2, 160, 120)
    figure, (a,) = panels(title or f"Share of points that return from a {unit}", size=(8, 2.4))
    colors = (CLEAN, NOISY, FALSE)
    angle = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    toward = np.column_stack([np.cos(angle), np.sin(angle), 0 * angle])
    for color, (label, env) in zip(colors, cases, strict=False):
        seen = []
        for d in distance:
            r = lidar.apply(
                3600.0,
                toward * d,
                reflectivity=np.full(len(toward), reflectivity),
                incidence=np.full(len(toward), incidence),
                env=env,
                seed=1,
            )
            seen.append(100 * np.mean(r.hit))
        a.plot(distance, seen, color=color, lw=1.8, label=label)
    a.set(xlabel="distance (m)", ylabel="%", ylim=(-3, 105))
    above(a)
    save("lidar", name, figure)


def off(r, points):
    """Error of the distance in mm, for beams that hit something."""
    return 1000 * (r.range.values[:, 0] - np.linalg.norm(points, axis=1))


# --- echo ---

reach(
    "LaserPower",
    "gray wall",
    (
        ("sensor at 25 °C", Environment(temperature=25)),
        ("at 60 °C", Environment(temperature=60)),
        ("at 85 °C", Environment(temperature=85)),
    ),
)
clouds(
    "WetSurfaces",
    "Soaked: puddles swallow the beams",
    ("WetSurfaces", "Detection"),
    env=Environment(wetness=1),
)
clouds(
    "WindowDirt",
    "Patches of mud on the window",
    ("WindowDirt", "Detection"),
    env=Environment(window_dirt=0.65),
)
clouds("Rain", "Cloudburst of 50 mm/h", ("Rain", "Detection"), env=Environment(rain=50))
clouds("Snow", "Heavy snow, 5 mm/h", ("Snow", "Detection"), env=Environment(snow=5))
clouds("Fog", "Fog, visibility 40 m", ("Fog", "Detection"), env=Environment(fog_visibility=40))
clouds("Dust", "Dust, visibility 20 m", ("Dust", "Detection"), env=Environment(dust_visibility=20))
clouds(
    "SunGlare",
    "Low sun, 5 × the usual chance",
    env=Environment(sunlight=1, sun_direction=[1, 0, 0.08]),
    SunGlare={"chance": 0.25},
)
clouds("Interference", "20 other LiDARs in view", env=Environment(other_lidars=20))
clouds("Detection", "What is far, dark or at a slant is missed")

beams = load("hfl110").beams(t=3600.0)
sign = [Thing((12, 0, 2.6), (0.05, 1.0, 1.0), (1, 0, 0), 9, "sign", 60.0)]
r, points, _, shine = run(
    ("Blooming", "Detection"), things=sign, model="hfl110", beams=beams, Blooming={"leak": 0.01}
)
angles = np.degrees(
    np.column_stack(
        [
            np.arctan2(beams.directions[:, 1], beams.directions[:, 0]),
            np.arcsin(beams.directions[:, 2]),
        ]
    )
)
figure, axes = panels("A road sign", "Leak × 20", size=(8, 2.7))
for ax, distance in zip(axes, (np.linalg.norm(points, axis=1), r.range.values[:, 0]), strict=True):
    near = distance < 20
    ax.scatter(*angles[~near].T, s=26, c="#eeeeee", marker="s", lw=0, label="nothing")
    real = near & (shine > 1)
    ax.scatter(*angles[real].T, s=26, c=NOISY, marker="s", lw=0, label="sign")
    if (near & ~real).any():
        ax.scatter(*angles[near & ~real].T, s=26, c=FALSE, marker="s", lw=0, label="false")
    ax.set(xlim=(12, -12), ylim=(-1, 11), xlabel="to the left (degrees)", ylabel="up (degrees)")
    ax.grid(False)
    above(ax)
save("lidar", "Blooming", figure)

near = {"x": (8, 24), "y": (-8, 0)}
r, points, *_ = run("SplitBeams", returns=2)
figure, (a, b) = panels("Strongest return", "Second return, with returns: 2", size=(8, 2.5))
above_view(a, r.points.values, NOISY, 3, **near)
above_view(b, r.points.values, "#dddddd", 3, **near)
above_view(b, r.second.points.values, FALSE, 7, **near)
save("lidar", "SplitBeams", figure)

# --- range ---

things = [
    Thing((10, 0, 1.6), (0.5, 0.8, 3.2), (1, 1, 1), 9, "post", 0.5),
    Thing((13.05, 0, 3), (5, 30, 6), (1, 1, 1), 9, "wall", 0.5),
]
r, points, *_ = run("EdgePoints", things=things)
figure, axes = panels(
    "Clean: a post in front of a wall", "Points hang between the two", size=(8, 2.7)
)
high = np.abs(points[:, 2]) < 1.5
for ax, cloud, color in zip(axes, (points, r.points.values), (CLEAN, NOISY), strict=True):
    above_view(ax, cloud[high], color, 7, x=(8.8, 11.2), y=(-1.6, 1.6))
    ax.set_aspect("auto")
save("lidar", "EdgePoints", figure)

r, points, incidence, _ = run("SlantError")
figure, (a,) = panels("Error of each point of the street, by the angle at which the beam arrives")
a.scatter(np.degrees(incidence), off(r, points), s=1.5, c=NOISY, lw=0)
a.set(xlabel="0: head-on, 90: along the surface (degrees)", ylabel="error (mm)", ylim=(-160, 80))
save("lidar", "SlantError", figure)


def slice_of_wall(name, title, note=None, **kwargs):
    """A flat wall 10 m ahead, seen from the side."""
    wall = [Thing((15, 0, 5), (10, 200, 60), (1, 1, 1), 10, "wall", 0.5)]
    r, points, *_ = run(name, things=wall, **kwargs)
    ahead = (np.abs(points[:, 1]) < 0.3) & (points[:, 0] > 9.99)
    figure, (a, b) = panels("Clean: a flat wall 10 m ahead", title, size=(8, 2.6), sharey=True)
    for ax, cloud, color in ((a, points, CLEAN), (b, r.points.values, NOISY)):
        ax.scatter(1000 * (cloud[ahead, 0] - 10), cloud[ahead, 2] + UP, s=8, c=color, lw=0)
        ax.axvline(0, color="#cccccc", lw=1, zorder=0)
        ax.set(xlabel="too close, too far (mm)", xlim=(-35, 35))
    a.set_ylabel("height (m)")
    save("lidar", name, figure)


slice_of_wall("Bias", "The whole wall moves", seed=2)
slice_of_wall("LaserOffset", "Each laser is off by its own amount")
slice_of_wall("EchoNoise", "Every point is off by a little", seed=2)


def over_time(
    name, title, minutes, make_env=lambda t: None, x=lambda t: t / 60, label="time (minutes)"
):
    lidar = only("hdl_32e", name)
    rings = BEAMS.ring[:32]
    toward = BEAMS.directions[:32]
    times = np.linspace(0, 60 * minutes, 121)
    error = [
        lidar.apply(t, 10 * toward, ring=rings, env=make_env(t), seed=1).range.values[:, 0] - 10
        for t in times
    ]
    figure, (a,) = panels(title, size=(8, 2.4))
    shown = np.array(error)[:, :6] if name == "LaserDrift" else np.array(error)[:, :1]
    a.plot(x(times), 1000 * shown, lw=1.4, color=NOISY, alpha=0.55 if shown.shape[1] > 1 else 1)
    a.set(xlabel=label, ylabel="error (mm)")
    save("lidar", name, figure)


over_time("LaserDrift", "Six of the 32 lasers, on a wall 10 m away. Clean: zero", 60)
over_time("WarmUp", "After switching on, on a wall 10 m away. Clean: zero", 60)
over_time(
    "TemperatureBias",
    "The same wall while the sensor gets warmer. Clean: zero",
    60,
    lambda t: Environment(temperature=-10 + t / 60),
    lambda t: -10 + t / 60,
    "temperature of the sensor (°C)",
)

shine = np.geomspace(0.02, 3, 60)
toward = np.tile([1.0, 0, 0], (60, 1))
r = only("hdl_32e", "StrengthBias").apply(3600.0, 10 * toward, reflectivity=shine, seed=1)
figure, (a,) = panels("Surfaces 10 m away, from black to a road sign. Clean: zero", size=(8, 2.4))
a.semilogx(100 * shine, 1000 * (r.range.values[:, 0] - 10), color=NOISY, lw=1.8)
a.set(xlabel="reflectivity (%)", ylabel="error (mm)")
a.xaxis.set_major_formatter("{x:g}")
save("lidar", "StrengthBias", figure)

true = np.linspace(0.05, 130, 1500)
r = only("hdl_32e", "RangeLimits").apply(3600.0, true[:, None] * [[1.0, 0, 0]], seed=1)
figure, (a, b) = panels("Close to the sensor", "Far away", size=(8, 2.4))
fine = np.linspace(0.05, 1.5, 600)
s = only("hdl_32e", "RangeLimits").apply(3600.0, fine[:, None] * [[1.0, 0, 0]], seed=1)
compare(a, fine, fine, s.range.values[:, 0], "measured (m)", "true distance (m)", lw=1.6)
compare(b, true, true, r.range.values[:, 0], "measured (m)", "true distance (m)", lw=1.6)
save("lidar", "RangeLimits", figure)

fine = np.linspace(10, 10.02, 400)
s = only("hdl_32e", "Quantization").apply(3600.0, fine[:, None] * [[1.0, 0, 0]], seed=1)
figure, (a,) = panels("Something that moves away by 2 cm", size=(8, 2.4))
compare(a, 1000 * (fine - 10), fine, s.range.values[:, 0], "measured (m)", "moved by (mm)")
a.ticklabel_format(useOffset=False)
save("lidar", "Quantization", figure)

speed = np.linspace(-140, 140, 500)
s = only("aeries_i", "Saturation").apply(
    3600.0, np.tile([20.0, 0, 0], (500, 1)), directions=np.tile([1.0, 0, 0], (500, 1)), speed=speed
)
figure, (a,) = panels("Speed of an object, from a LiDAR that measures up to 100 m/s", size=(8, 2.4))
compare(a, speed, speed, s.speed.values[:, 0], "measured (m/s)", "true speed (m/s)", lw=1.6)
save("lidar", "Saturation", figure)

# --- points ---

r, points, *_ = run("MotionDistortion", velocity=[15, 0, 0], turn_rate=[0, 0, 0.5])
figure, (a,) = panels("Driving at 15 m/s in a bend", size=(8, 3.4))
above_view(a, points, CLEAN, 1.2, label="clean", x=(-32, 55))
above_view(a, r.points.values, NOISY, 1.2, label="with the error", x=(-32, 55))
above(a, markerscale=6)
save("lidar", "MotionDistortion", figure)

env = vehicles.drone(throttle=0.6, strength=3)
r, points, *_ = run("Shake", env=env, things=WALL, seed=3)
row = (points[:, 0] > 49.9) & (np.abs(points[:, 1]) < 30) & (BEAMS.ring == 15)
figure, (a,) = panels("One row of points on a wall 50 m ahead, from a drone that shakes hard")
compare(
    a, points[row, 1], points[row, 2] + UP, r.points.values[row, 2] + UP, "height (m)", "left (m)"
)
a.set(xlim=(30, -30))
save("lidar", "Shake", figure)

r, points, *_ = run("FrameMisalignment", seed=5, FrameMisalignment={"angles": [0, 0, 2 * DEG]})
figure, (a,) = panels("Mounted 2 degrees off, 20 times the usual error", size=(8, 3.4))
above_view(a, points, CLEAN, 1.2, label="clean")
above_view(a, r.points.values, NOISY, 1.2, label="with the error")
above(a, markerscale=6)
save("lidar", "FrameMisalignment", figure)
