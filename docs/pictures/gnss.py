"""Pictures for docs/gnss.md. Run with ``python docs/pictures/gnss.py``."""

import numpy as np
from common import CLEAN, FALSE, NOISY, THIRD, above, compare, only, panels, save

from noisyboi import Environment, Series, load
from noisyboi.units import DEG

AXES = ((NOISY, "east"), (FALSE, "north"), (THIRD, "up"))
RATE = 5


def drive(seconds, speed=12.0):
    """A winding road, as position and velocity."""
    t = np.arange(0, seconds, 1 / RATE)
    heading = np.radians(5) + 0.9 * np.sin(2 * np.pi * t / 60)
    velocity = speed * np.column_stack([np.cos(heading), np.sin(heading), 0 * t])
    position = np.cumsum(velocity, axis=0) / RATE
    return t, position, velocity


def rest(seconds):
    t = np.arange(0, seconds, 1 / RATE)
    return t, np.zeros((len(t), 3)), np.zeros((len(t), 3))


def run(name, motion, env=None, seed=1, model="neo_m8n", vehicle="drone", **changes):
    gnss = only(model, name, vehicle=vehicle, **{name: changes} if changes else {})
    t, position, velocity = motion
    return gnss.apply(t, position=position, velocity=velocity, env=env, seed=seed)


def road(ax, r, size=8):
    p = r.position
    ax.plot(p.clean[:, 0], p.clean[:, 1], color=CLEAN, lw=2.4, label="clean")
    ax.plot(
        p.values[:, 0], p.values[:, 1], ".", color=NOISY, ms=size, label="with the error", mew=0
    )
    ax.set(xlabel="east (m)", ylabel="north (m)", aspect="equal", adjustable="datalim")
    above(ax)


def errors(ax, r, unit="m", per=1.0, minutes=60.0, channel="position"):
    c = r[channel]
    for axis, (color, label) in enumerate(AXES):
        error = (c.values - c.clean)[:, axis] / per
        ax.plot(c.t_true / minutes, error, color=color, label=label)
    when = {1.0: "time (s)", 60.0: "time (minutes)", 3600.0: "time (hours)"}[minutes]
    ax.set(xlabel=when, ylabel=f"error ({unit})")
    above(ax)


def both(name, title, motion, error_title="The error", minutes=60.0, per=1.0, unit="m", **kwargs):
    r = run(name, motion, **kwargs)
    figure, (a, b) = panels(title, error_title, size=(8, 2.9))
    road(a, r, 4)
    errors(b, r, unit, per, minutes)
    save("gnss", name, figure)


def still(name, title, seconds, minutes=60.0, per=1.0, unit="m", **kwargs):
    r = run(name, rest(seconds), **kwargs)
    figure, (a,) = panels(title)
    errors(a, r, unit, per, minutes)
    save("gnss", name, figure)


still("Atmosphere", "Receiver that stands still for a day", 24 * 3600, 3600.0)
r = run("Multipath", drive(600), vehicle="car", seed=2)
figure, (a,) = panels("Ten minutes of driving under an open sky")
errors(a, r)
save("gnss", "Multipath", figure)
city = Environment(reflections=1)
both("BuildingReflections", "Walk in a city", drive(100, 1.4), env=city)
still("SatelliteJumps", "Receiver that stands still for an hour", 3600, seed=2)
still("TrackingNoise", "Receiver that stands still for half an hour", 1800, seed=1)

t = np.arange(0, 600, 1 / RATE)
still("Bias", "Error against your map or your ground truth", 600, seed=3)

motion = drive(80)
t = motion[0]
away = np.clip((t - 30) / 40, 0, 1)[:, None] * [60.0, -40.0, 0.0]
r = run("Spoofing", motion, env=Environment(spoofing=Series(t, away)))
figure, (a,) = panels(
    "An attacker pulls the position away, slowly enough not to be noticed", size=(8, 2.6)
)
road(a, r, 5)
save("gnss", "Spoofing", figure)

t = motion[0]
tunnel = Series(t, np.where((t > 30) & (t < 50), 90 * DEG, 0.0))
r = run("SignalLoss", motion, env=Environment(sky_mask=tunnel), vehicle="car", seed=3)
figure, (a,) = panels(
    "Car in a tunnel for 20 s. It guesses for 5 s, and is off at the exit", size=(8, 2.6)
)
road(a, r, 5)
inside = (t > 30) & (t < 50)
a.plot(
    motion[1][inside, 0],
    motion[1][inside, 1],
    color=FALSE,
    lw=7,
    alpha=0.3,
    zorder=0,
    label="tunnel",
)
above(a)
save("gnss", "SignalLoss", figure)

t = np.arange(0, 60, 1 / RATE)
speed = np.clip(20 * (t - 10), 0, 800)
fast = np.column_stack([speed, 0 * t, 0 * t])
r = run("OperatingLimits", (t, np.cumsum(fast, axis=0) / RATE, fast))
figure, (a,) = panels("Rocket that speeds up. Above 500 m/s the receiver gives nothing")
got = r.velocity.delivered
compare(a, t, speed, np.where(got, r.velocity.values[:, 0], np.nan), "speed (m/s)", lw=1.6)
save("gnss", "OperatingLimits", figure)

t = np.arange(0, 12, 1 / RATE)
slow = np.column_stack([0.004 * t, 0.003 * t, 0 * t])
r = run("Quantization", (t, slow, np.gradient(slow, t, axis=0)))
figure, (a,) = panels("Receiver that creeps along by 4 mm per second")
compare(a, t, 1000 * slow[:, 0], 1000 * r.position.values[:, 0], "east (mm)", drawstyle="steps-mid")
save("gnss", "Quantization", figure)

t = np.arange(0, 1200, 1 / 8)
far = Environment(base_distance=Series(t, np.where(t < 600, 1e3, 15e3)))
zero = np.zeros((len(t), 3))
r = run("BaseDistance", (t, zero, zero), env=far, model="neo_m8p", seed=2)
figure, (a,) = panels("Base station 1 km away, and 15 km away after 10 minutes")
errors(a, r, "cm", 0.01)
save("gnss", "BaseDistance", figure)

for name, title, env, seed, per, unit in (
    ("RtkFloat", "Drone in the open, with a base station", None, 3, 0.01, "cm"),
    (
        "FalseFix",
        "In a city, with false fixes 10 % of the time instead of 1 %",
        city,
        5,
        1.0,
        "m",
    ),
):
    t = np.arange(0, 1200, 1 / 8)
    zero = np.zeros((len(t), 3))
    changes = {"city_share": 0.1} if name == "FalseFix" else {}
    r = run(name, (t, zero, zero), env=env, model="neo_m8p", seed=seed, **changes)
    figure, (a,) = panels(title)
    errors(a, r, unit, per)
    save("gnss", name, figure)

t = np.arange(0, 600, 1 / 8)
zero = np.zeros((len(t), 3))
age = Environment(correction_age=Series(t, np.maximum(t - 120, 0)))
r = run("LostCorrections", (t, zero, zero), env=age, model="neo_m8p", seed=2)
figure, (a,) = panels(
    "The radio link to the base station breaks after 2 minutes. It matters after 3"
)
errors(a, r)
save("gnss", "LostCorrections", figure)

t = np.arange(0, 40, 1 / RATE)
speed = 3 * np.clip(np.abs(t - 20) / 12 - 0.4, 0, 1)
course = np.radians(np.where(t < 20, 60, 150))
velocity = speed[:, None] * np.column_stack([np.sin(course), np.cos(course), 0 * t])
r = run("CourseHold", (t, np.cumsum(velocity, axis=0) / RATE, velocity), below=0.9)
v = r.velocity.values
figure, (a, b) = panels("Car that stops, turns on the spot and drives on", "Course that it reports")
a.plot(t, speed, color=CLEAN, lw=2.4)
a.axhline(0.9, color=FALSE, lw=1)
a.annotate("below this it holds the course", (0.5, 1.0), color="#666666", fontsize=8.5)
a.set(xlabel="time (s)", ylabel="speed (m/s)")
held = np.degrees(np.arctan2(v[:, 0], v[:, 1]))
compare(b, t, np.degrees(course), np.where(speed > 0, held, np.nan), "course (degrees)")
save("gnss", "CourseHold", figure)

gnss = load("neo_m8n")
t, position, velocity = drive(3)
r = only("neo_m8n", "Bias")
r = type(r)(channels=r.channels, transport=gnss.transport, internal_rate=5, name=r.name)
p = r.apply(t, position=position, seed=18).position
figure, (a,) = panels(
    "Every position arrives 120 ms late or more, and some never do", size=(8, 2.0)
)
for sent, came, got in zip(p.t_true, p.t_arrival, p.delivered, strict=True):
    a.plot([sent], [1], "o", color=CLEAN, ms=5)
    if got:
        a.plot([sent, came], [1, 0], color=NOISY, lw=1)
        a.plot([came], [0], "o", color=NOISY, ms=5)
    else:
        a.plot([sent, sent + 0.06], [1, 0.5], color=FALSE, lw=1)
        a.plot([sent + 0.06], [0.5], "x", color=FALSE, ms=7, mew=2)
a.set(yticks=[0, 1], yticklabels=["arrives", "measured"], xlabel="time (s)", ylim=(-0.3, 1.3))
save("gnss", "Transport", figure)
