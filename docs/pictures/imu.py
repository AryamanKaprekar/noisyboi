"""Pictures for docs/imu.md. Run with ``python docs/pictures/imu.py``."""

from dataclasses import replace

import numpy as np
from common import CLEAN, FALSE, NOISY, THIRD, compare, legend, only, panels, save

from noisyboi import Environment, Random, Series, load, vehicles
from noisyboi.units import DEG, UT, G

IMU = "adis16448"
SECONDS = np.arange(0, 10, 1 / 200)
AXES = ((NOISY, "x"), (FALSE, "y"), (THIRD, "z"))


def turning(t, size, period=5.0):
    """Turning back and forth about each axis in turn, deg/s."""
    return size * np.sin(2 * np.pi * t[:, None] / period + np.array([0, 2.1, 4.2]))


def run(name, channel, x, t=SECONDS, env=None, seed=1, rate=None, others=None, **changes):
    imu = only(IMU, name, **{name: changes} if changes else {})
    if rate:
        imu = replace(imu, internal_rate=rate)
    data = {channel: x, **(others or {})}
    return imu.apply(t, env=env, seed=seed, **data)[channel]


def signal_and_error(name, channel, x, scale, unit, small, small_unit, t=SECONDS, axis=0, **kwargs):
    """Left: clean and noisy. Right: the difference, in a smaller unit."""
    r = run(name, channel, x * scale, t, **kwargs)
    figure, (a, b) = panels("Reading", "The error alone")
    compare(a, t, x[:, axis], r.values[:, axis] / scale, unit)
    b.plot(t, (r.values - r.clean)[:, axis] / small, color=NOISY)
    b.set(xlabel="time (s)", ylabel=small_unit)
    save("imu", name, figure)


def leak(name):
    """Turning about one axis only, and what the two others report."""
    x = turning(SECONDS, 200) * [1, 0, 0]
    r = run(name, "gyro", x * DEG)
    figure, (a, b) = panels("The sensor turns about x only", "What y and z report. Clean: zero")
    a.plot(SECONDS, x[:, 0], color=CLEAN, lw=2.4)
    a.set(xlabel="time (s)", ylabel="x (deg/s)")
    for axis in (1, 2):
        color, label = AXES[axis]
        b.plot(SECONDS, r.values[:, axis] / DEG, color=color, label=label)
    b.set(xlabel="time (s)", ylabel="deg/s")
    legend(b)
    save("imu", name, figure)


def drift(name, hours, rate, seed=1, average=1):
    """A sensor that lies still for hours, with the average of so many readings."""
    t = np.arange(0, hours * 3600, 1 / rate)
    r = run(name, "gyro", np.zeros((len(t), 3)), t, rate=rate, seed=seed)
    minutes = ", averaged over each minute" if average > 1 else ""
    values = r.values.reshape(-1, average, 3).mean(axis=1)
    t = t[::average]
    figure, (a,) = panels(f"Gyro lying still for {hours} hours{minutes}. Clean: zero")
    step = max(1, len(t) // 3000)
    for axis, (color, label) in enumerate(AXES):
        a.plot(t[::step] / 3600, values[::step, axis] / (DEG / 3600), color=color, label=label)
    a.set(xlabel="time (hours)", ylabel="deg/h")
    legend(a, ncols=3)
    save("imu", name, figure)


def surroundings(name, setting, course, label, channel="accel", x=None, unit="mg", scale=G / 1000):
    """Left: what changes around the sensor. Right: the error that follows."""
    t = np.arange(0, 600, 0.1)
    env = Environment(**{setting: Series(t, course(t))})
    x = np.tile([0, 0, G], (len(t), 1)) if x is None else x
    r = run(name, channel, x, t, env=env, rate=10)
    figure, (a, b) = panels("Around the sensor", "The error that follows")
    a.plot(t / 60, course(t), color=CLEAN, lw=2.4)
    a.set(xlabel="time (minutes)", ylabel=label)
    for axis, (color, axis_name) in enumerate(AXES):
        b.plot(t / 60, (r.values - r.clean)[:, axis] / scale, color=color, label=axis_name)
    b.set(xlabel="time (minutes)", ylabel=unit)
    legend(b)
    save("imu", name, figure)


def heating(t):
    return 25 + 35 * np.clip((t - 60) / 420, 0, 1)


def voltage(t):
    return -0.3 * ((t > 200) & (t < 400))


r = run("Bias", "gyro", turning(SECONDS, 2) * DEG, seed=4)
figure, (a,) = panels("Gyro that turns back and forth")
compare(a, SECONDS, turning(SECONDS, 2)[:, 0], r.values[:, 0] / DEG, "x (deg/s)")
save("imu", "Bias", figure)
signal_and_error("ScaleFactor", "gyro", turning(SECONDS, 200), DEG, "deg/s", DEG, "deg/s")
signal_and_error("ScaleAsymmetry", "gyro", turning(SECONDS, 200), DEG, "deg/s", DEG, "deg/s")
leak("CrossAxis")
leak("FrameMisalignment")
signal_and_error("Nonlinearity", "gyro", turning(SECONDS, 900), DEG, "deg/s", DEG, "deg/s")

spin = np.zeros((len(SECONDS), 3))
spin[:, 2] = 1500 * np.clip((SECONDS - 2) / 4, 0, 1)
still = np.tile([0, 0, G], (len(SECONDS), 1))
r = run("SizeEffect", "accel", still, others={"gyro": spin * DEG})
figure, (a, b) = panels("The sensor spins faster and faster", "Error of the accelerometer")
a.plot(SECONDS, spin[:, 2], color=CLEAN, lw=2.4)
a.set(xlabel="time (s)", ylabel="about z (deg/s)")
for axis, (color, label) in enumerate(AXES):
    b.plot(SECONDS, (r.values - r.clean)[:, axis] / (G / 1000), color=color, label=label)
b.set(xlabel="time (s)", ylabel="mg")
legend(b)
save("imu", "SizeEffect", figure)

t = SECONDS[SECONDS < 2]
r = run("WhiteNoise", "gyro", turning(t, 1) * DEG, t)
figure, (a,) = panels("Gyro that turns slowly, 200 readings per second")
compare(a, t, turning(t, 1)[:, 0], r.values[:, 0] / DEG, "deg/s", lw=0.8)
save("imu", "WhiteNoise", figure)

drift("BiasInstability", 3, 10, average=600)
drift("RandomWalk", 10, 1)
drift("Ramp", 10, 1)

t = np.arange(0, 1, 1 / 800)
drone = vehicles.drone(throttle=0.5)
for name, channel, x, scale, unit in (
    ("Vibration", "accel", np.tile([0, 0, G], (len(t), 1)), 1, "m/s²"),
    ("AngularVibration", "gyro", turning(t, 5), DEG, "deg/s"),
):
    r = run(name, channel, x * scale, t, env=drone)
    figure, (a,) = panels(f"{'Accelerometer' if channel == 'accel' else 'Gyro'} on a flying drone")
    compare(a, t, x[:, 2], r.values[:, 2] / scale, f"z ({unit})", lw=0.8)
    save("imu", name, figure)

t = np.arange(0, 10, 1 / 1000)
on = ((t > 3) & (t < 7))[:, None]
shaking = 40 * on * np.sin(2 * np.pi * 90 * t)[:, None] * [0.6, 0.6, 1]
r = run(
    "VibrationRectification",
    "accel",
    np.tile([0, 0, G], (len(t), 1)),
    t,
    env=Environment(vibration=Series(t, shaking)),
)
figure, (a, b) = panels("Strong vibration from 3 to 7 s", "The average shifts, by this much")
a.plot(t, shaking[:, 2], color=CLEAN, lw=0.4)
a.set(xlabel="time (s)", ylabel="vibration of z (m/s²)")
for axis, (color, label) in enumerate(AXES):
    b.plot(t, (r.values - r.clean)[:, axis] / (G / 1000), color=color, label=label)
b.set(xlabel="time (s)", ylabel="mg")
legend(b)
save("imu", "VibrationRectification", figure)

surroundings("TemperatureBias", "temperature", heating, "temperature (°C)")
surroundings("TemperatureCurve", "temperature", heating, "temperature (°C)")
surroundings("TemperatureScale", "temperature", heating, "temperature (°C)")
surroundings("SupplyBias", "supply_deviation", voltage, "supply voltage off by (V)")
surroundings("SupplyScale", "supply_deviation", voltage, "supply voltage off by (V)")

t = np.arange(0, 600, 0.1)
warmth = 40 - 15 * np.cos(2 * np.pi * t / 300)
r = run(
    "ThermalHysteresis",
    "accel",
    np.tile([0, 0, G], (len(t), 1)),
    t,
    env=Environment(temperature=Series(t, warmth)),
    rate=10,
)
error = (r.values - r.clean)[:, 0] / (G / 1e6)
figure, (a, b) = panels("The sensor heats up and cools down", "Two errors at the same temperature")
a.plot(t / 60, warmth, color=CLEAN, lw=2.4)
a.set(xlabel="time (minutes)", ylabel="temperature (°C)")
up = np.gradient(warmth) > 0
late = t > 60
for part, color, label in ((up, FALSE, "heating up"), (~up, NOISY, "cooling down")):
    b.plot(np.where(part & late, warmth, np.nan), error, color=color, label=label)
b.set(xlabel="temperature (°C)", ylabel="error of x (µg)")
legend(b)
save("imu", "ThermalHysteresis", figure)

t = np.arange(0, 3600, 0.2)
r = run("WarmUp", "gyro", np.zeros((len(t), 3)), t, rate=5)
figure, (a,) = panels("Gyro lying still, switched on at 0. Clean: zero")
for axis, (color, label) in enumerate(AXES):
    a.plot(t / 60, r.values[:, axis] / DEG, color=color, label=label)
a.set(xlabel="time (minutes)", ylabel="deg/s")
legend(a)
save("imu", "WarmUp", figure)

tilt = np.radians(60) * np.sin(2 * np.pi * SECONDS / 10)
gravity = G * np.column_stack([-np.sin(tilt), 0 * tilt, np.cos(tilt)])
r = run("GSensitivity", "gyro", np.zeros((len(SECONDS), 3)), others={"accel": gravity})
figure, (a, b) = panels(
    "Gravity along each axis, as the sensor tilts", "What this does to the gyro"
)
for axis, (color, label) in enumerate(AXES):
    a.plot(SECONDS, gravity[:, axis] / G, color=color, label=label)
    b.plot(SECONDS, r.values[:, axis] / DEG, color=color, label=label)
a.set(xlabel="time (s)", ylabel="g")
b.set(xlabel="time (s)", ylabel="deg/s")
legend(a)
legend(b)
save("imu", "GSensitivity", figure)

t = np.arange(0, 60, 0.02)
field = np.tile([20.0, 5.0, -43.0], (len(t), 1))
r = run("MagneticDisturbance", "mag", field * UT, t, env=vehicles.car(speed=15))
figure, (a,) = panels("Magnetometer in a car that drives straight past steel")
compare(a, t, field[:, 0], r.values[:, 0] / UT, "x (µT)")
save("imu", "MagneticDisturbance", figure)

angle = np.linspace(0, 2 * np.pi, 400)
circle = 20 * np.column_stack([np.cos(angle), np.sin(angle), 0 * angle])
for name, seed, title, changes in (
    ("HardIron", 1, "One full turn on level ground", {}),
    (
        "SoftIron",
        3,
        "One full turn on level ground, 4 times the usual error",
        {"distortion": Random(sigma=0.1)},
    ),
):
    r = run(name, "mag", circle * UT, 0.05 * np.arange(400), seed=seed, **changes)
    figure, (a,) = panels(title, size=(4.6, 3.6))
    compare(a, circle[:, 0], circle[:, 1], r.values[:, 1] / UT, "sideways (µT)", "forward (µT)")
    a.lines[1].set_xdata(r.values[:, 0] / UT)
    a.relim()
    a.autoscale()
    a.set_aspect("equal", adjustable="datalim")
    a.plot(0, 0, "+", color=CLEAN, ms=9)
    legend(a, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save("imu", name, figure)

t = np.arange(0, 1, 1 / 1000)
knock = G + (90 + 150 * np.sin(2 * np.pi * 6 * t)) * np.exp(-4 * t)
r = run("Saturation", "accel", np.column_stack([0 * t, 0 * t, knock]), t)
figure, (a,) = panels("A hard knock on an accelerometer that reads up to 18 g")
compare(a, t, r.clean[:, 2] / G, r.values[:, 2] / G, "z (g)")
save("imu", "Saturation", figure)

t = np.arange(0, 0.1, 1 / 16000)
step = np.where(t > 0.02, 100.0, 0.0) + 20 * np.sin(2 * np.pi * 800 * t) * (t > 0.05)
r = run("Bandwidth", "gyro", np.column_stack([step] * 3) * DEG, t)
figure, (a,) = panels("A sudden turn, and then very fast shaking (800 Hz)")
compare(a, 1000 * t, step, r.values[:, 0] / DEG, "deg/s", "time (ms)")
save("imu", "Bandwidth", figure)

t = np.arange(0, 1, 1 / 100)
zero = np.zeros((len(t), 3))
noise = only(IMU, "WhiteNoise").apply(t, gyro=zero, seed=1).gyro.values[:, 0]
mean = only(IMU, "WhiteNoise", "Averaging").apply(t, gyro=zero, seed=1).gyro.values[:, 0]
figure, (a,) = panels("White noise of a still gyro, read 100 times per second. Clean: zero")
a.plot(t, noise / DEG, color=CLEAN, lw=1.2, label="skips the readings in between")
a.plot(t, mean / DEG, color=NOISY, lw=1.6, label="Averaging")
a.set(xlabel="time (s)", ylabel="deg/s")
legend(a, ncols=2, loc="lower right")
save("imu", "Averaging", figure)

t = np.arange(0, 2, 1 / 200)
slow = 0.12 * np.sin(np.pi * t)
r = run("Quantization", "gyro", np.column_stack([slow] * 3) * DEG, t)
figure, (a,) = panels("Very slow turning")
compare(a, t, slow, r.values[:, 0] / DEG, "deg/s", drawstyle="steps-mid")
save("imu", "Quantization", figure)

imu = load(IMU)
t = np.arange(0, 0.15, 0.01)
link = replace(imu.transport, dropout=0.15, delay_jitter=1e-3)
r = only(IMU, "Bias")
r = replace(r, transport=link).apply(t, gyro=np.zeros((len(t), 3)), seed=4).gyro
figure, (a,) = panels(
    "Readings on their way to your program, with more delay and losses than usual", size=(8, 2.0)
)
a.plot(1000 * r.t_true, 0 * t + 1, "o", color=CLEAN, ms=6)
for sent, came, got in zip(1000 * r.t_true, 1000 * r.t_arrival, r.delivered, strict=True):
    if got:
        a.plot([sent, came], [1, 0], color=NOISY, lw=1)
        a.plot(came, 0, "o", color=NOISY, ms=6)
    else:
        a.plot([sent, sent + 0.8], [1, 0.55], color=FALSE, lw=1)
        a.plot(sent + 0.8, 0.55, "x", color=FALSE, ms=7, mew=2)
        a.annotate("lost", (sent + 2.2, 0.5), fontsize=8.5)
a.set(yticks=[0, 1], yticklabels=["arrives", "measured"], xlabel="time (ms)", ylim=(-0.3, 1.3))
save("imu", "Transport", figure)
