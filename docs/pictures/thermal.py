"""Pictures for docs/thermal-camera.md. Run with ``python docs/pictures/thermal.py``."""

import numpy as np
from common import FALSE, NOISY, compare, legend, only, panels, photos, save
from scene import enlarge, heat

from noisyboi import Environment

CLEAN, DEPTH = heat()
FOCAL = 480.0
PAGE = "thermal-camera"
NIGHT = {"air_temperature": 8.0, "temperature": 20.0}


def shoot(names, image=None, env=None, seed=1, t=1.0, model="boson_plus_640", **kwargs):
    names = (names,) if isinstance(names, str) else names
    settings = {k: kwargs.pop(k) for k in tuple(kwargs) if k[0].isupper()}
    if image is None:
        image, kwargs = CLEAN, {"depth": DEPTH, "focal": FOCAL, **kwargs}
    env = env or Environment(**NIGHT)
    return only(model, *names, **settings).apply(t, image, env=env, seed=seed, **kwargs)


def gray(temperature, low=2.0, high=27.0):
    return np.clip(255 * (temperature - low) / (high - low), 0, 255).astype(np.uint8)


def pair(name, title, names=None, before="Clean", base=(), part=None, times=1, **kwargs):
    clean = shoot(base, **kwargs).temperature.values
    noisy = shoot((*base, *(names or (name,))), **kwargs).temperature.values
    cut = part or np.s_[:, :]
    photos(
        PAGE,
        name,
        (before, enlarge(gray(clean[cut]), times)),
        (title, enlarge(gray(noisy[cut]), times)),
    )


def wall(name, title, reach, warmth=22.0, names=None, t=1.0, env=None, **kwargs):
    """An even wall, with ``reach`` kelvin from gray to black or white."""
    even = np.full((512, 640), warmth, dtype=np.float32)
    env = env or Environment(air_temperature=22.0, temperature=25.0)
    clean, noisy = (
        shoot(n, even, env, t=t, **kwargs).temperature.values for n in ((), names or name)
    )
    cut = np.s_[:270, :480]
    levels = [gray((x - clean)[cut], -reach, reach) for x in (clean, noisy)]
    photos(PAGE, name, ("Clean: an even wall", levels[0]), (title, levels[1]))


PERSON = np.s_[165:255, 375:535]

pair("ThermalHaze", "Fog, visibility 60 m", env=Environment(fog_visibility=60, **NIGHT))
pair("ThermalRain", "Cloudburst of 100 mm/h", env=Environment(rain=100, **NIGHT))
cold = {"air_temperature": -2.0, "temperature": 20.0}
pair("ThermalSnow", "Snow of 4 mm/h", env=Environment(snow=4, **cold))
pair("RollingShutter", "While the camera turns quickly", turn_rate=[0, 0, 2.5])
pair("ThermalLag", "Tails while the camera turns", turn_rate=[0, 0, 1.0], part=PERSON, times=4)
pair("ThermalDirt", "Dirt on the lens", env=Environment(lens_dirt=0.4, **NIGHT))
pair("ThermalDrops", "Drops on 10 % of the view", env=Environment(lens_drops=0.1, **NIGHT))
pair("LensDistortion", "A wide lens (k1: -0.3)", LensDistortion={"k1": -0.3, "k2": 0.05})
pair("LensBlur", "Not quite sharp", part=PERSON, times=4)
fire = CLEAN.copy()
fire[200:225, 300:325] = 400.0
clean, noisy = (shoot(n, fire).temperature.values for n in ((), "ThermalHalo"))
photos(
    PAGE,
    "ThermalHalo",
    ("Clean: a flame", gray(clean)),
    ("It warms what is around it", gray(noisy)),
)
images = [
    shoot(names, Sharpen={"amount": 0.9} if "Sharpen" in names else {}).image.values[PERSON]
    for names in (("LensBlur",), ("LensBlur", "Sharpen"))
]
photos(
    PAGE,
    "Sharpen",
    ("Clean", enlarge(images[0], 4)),
    ("3 × the usual strength", enlarge(images[1], 4)),
)

wall("ThermalNoise", "Black to white: 0.12 K", 0.06)
wall("ThermalLines", "Black to white: 0.04 K", 0.02)
wall("ThermalGain", "A wall at 80 °C. Black to white: 0.3 K", 0.15, warmth=80.0)
wall("PixelDrift", "4 minutes after a correction. 0.1 K", 0.05, t=240.0)
wall("ColumnDrift", "4 minutes after a correction. 0.08 K", 0.04, t=240.0)
wall("RowDrift", "4 minutes after a correction. 0.08 K", 0.04, t=240.0)
wall("ShadingDrift", "4 minutes after a correction. 0.2 K", 0.1, t=240.0)
wall(
    "DeadPixels",
    "Missed ones, 200 × the usual number",
    3,
    DeadPixels={"missed": 2e-4},
)

true = np.linspace(-20, 100, 121)
figure, (a, b) = panels("Reading", "The error, for three cameras")
for seed, color in ((1, NOISY), (2, FALSE), (3, "#00b894")):
    read = [
        shoot(
            "ThermalAccuracy", np.full((8, 10), x, dtype=np.float32), seed=seed, t=1.0
        ).temperature.values.mean()
        for x in true
    ]
    b.plot(true, np.array(read) - true, color=color, label=f"camera {seed}")
    if seed == 1:
        compare(a, true, true, read, "measured (°C)", "true temperature (°C)")
b.set(xlabel="true temperature (°C)", ylabel="K")
legend(b)
save(PAGE, "ThermalAccuracy", figure)
