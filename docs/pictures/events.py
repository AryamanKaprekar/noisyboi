"""Pictures for docs/event-camera.md. Run with ``python docs/pictures/events.py``."""

import warnings
from dataclasses import replace

import numpy as np
from common import FALSE, NOISY, above, only, panels, photos, save, screen
from scene import enlarge, mask, photo

from noisyboi import Environment

IMAGE, DEPTH = photo()
FOCAL = 480.0
PAGE = "event-camera"
SPEED = 12.0
warnings.filterwarnings("ignore", message=".*between two images.*")


def film(
    names, seconds=0.02, env=None, image=None, moving=True, seed=1, crop=False, frames=2, **kwargs
):
    """Events of a drive along the street, or of a camera that stands still."""
    names = (names,) if isinstance(names, str) else names
    settings = {k: kwargs.pop(k) for k in tuple(kwargs) if k[0].isupper()}
    camera = only("evk4", *names, **settings)
    if crop:
        camera = replace(camera, smaller_images="cropped")
    image = IMAGE if image is None else image
    motion = {"depth": DEPTH, "focal": FOCAL}
    if moving:
        motion["velocity"] = [SPEED, 0, 0]
    result, found = None, []
    for t in np.linspace(0, seconds, frames):
        result = camera.apply(
            1.0 + t, image, linear=True, previous=result, env=env, seed=seed, **motion, **kwargs
        )
        found.append(result)
    return found


def draw(found, times=1, part=None):
    """Blue where it got brighter, orange where it got darker."""
    total = sum(r.picture() for r in found)
    if part:
        total = total[part]
    out = np.full((*total.shape, 3), 255, dtype=np.uint8)
    out[total > 0], out[total < 0] = (37, 125, 224), (244, 114, 48)
    return enlarge(out, times)


def pair(name, title, base=(), before="Clean", part=None, times=1, **kwargs):
    photos(
        PAGE,
        name,
        (before, draw(film(base, **kwargs), times, part)),
        (title, draw(film((*base, name), **kwargs), times, part)),
    )


PERSON = np.s_[165:255, 375:535]
photos(
    PAGE,
    "events",
    ("What an ordinary camera sees", screen(IMAGE)),
    ("Events of 20 ms", draw(film(()))),
)

pair("Haze", "Fog, visibility 600 m", env=Environment(fog_visibility=600))
pair("LensDirt", "Dirt on the lens", env=Environment(lens_dirt=0.6))
pair("LensDrops", "Drops on 15 % of the view", env=Environment(lens_drops=0.15))
pair("LensDistortion", "A wide lens (k1: -0.3)", LensDistortion={"k1": -0.3, "k2": 0.05})
pair("LensBlur", "Soft edges give fewer events", part=PERSON, times=4)
night = IMAGE * 0.03
night[mask("lamp") > 0] = (60, 4, 3)
pair(
    "LensGlare",
    "At night: light from lamps hides the rest",
    image=night,
    env=Environment(illuminance=300),
    LensGlare={"halo": 0.05, "veil": 0.05},
)
pair("SunVeil", "A low sun ahead", env=Environment(sunlight=1, sun_direction=[1, 0.1, 0.15]))
pair(
    "Vignetting",
    "Darker corners give fewer events",
    before="Clean, in 5 lux",
    base=("PixelSpeed",),
    env=Environment(illuminance=5),
)
pair("FallingDrops", "Heavy snow, standing still", moving=False, env=Environment(snow=4), frames=5)
found = film("LampFlicker", moving=False, env=Environment(flicker=0.5), seconds=0.04, frames=41)
t = np.concatenate([r["events"].t for r in found]) * 1e3 - 1000
up = np.concatenate([r.polarity for r in found]) > 0
bins = np.arange(10, 40.5, 0.5)  # The first image has no lamps before it.
figure, (a,) = panels("Standing still under lamps that flicker 100 times a second", size=(8, 2.4))
for which, sign, color, label in ((up, 1, NOISY, "brighter"), (~up, -1, FALSE, "darker")):
    count = sign * np.histogram(t[which], bins)[0] / 1e3
    a.bar(bins[:-1], count, 0.42, align="edge", color=color, label=label)
a.set(xlabel="time (ms)", ylabel="thousand events per 0.5 ms")
above(a)
save(PAGE, "LampFlicker", figure)

pair(
    "ThresholdSpread",
    "Each pixel has its own limit",
    part=PERSON,
    times=4,
    ThresholdSpread={"brighter": 0.06, "darker": 0.06},
)
pair("PixelSpeed", "On a street at night, 5 lux", env=Environment(illuminance=5))
pair("DarkLight", "Almost dark, 0.3 lux", env=Environment(illuminance=0.3))
pair(
    "LightNoise",
    "Standing still for 0.5 s at night, 5 lux",
    part=PERSON,
    times=4,
    base=("PixelSpeed",),
    moving=False,
    seconds=0.5,
    env=Environment(illuminance=5),
)
pair(
    "Leak",
    "Standing still for 1 s, 100 × the usual rate",
    moving=False,
    seconds=1.0,
    Leak={"rate": 0.03},
)
pair(
    "BusyPixels",
    "Standing still for 1 s, 200 × the usual number",
    moving=False,
    seconds=1.0,
    part=PERSON,
    times=4,
    BusyPixels={"share": 1e-3},
)
pair(
    "SilentPixels",
    "5 % silent, instead of 0.0005 %",
    part=PERSON,
    times=4,
    SilentPixels={"share": 0.05},
)
pair("LostEvents", "A third lost", part=PERSON, times=4, LostEvents={"share": 0.33})

# A lamp that switches on brings many events from each pixel at nearly the same time.
flash = np.full((90, 160, 3), 0.05, dtype=np.float32)


def step(names, **kwargs):
    camera = replace(
        only("evk4", *names, **kwargs), smaller_images="cropped", row_time=1e-9, event_time=1e-9
    )
    first = camera.apply(1.0, flash, linear=True, seed=1)
    result = camera.apply(1.001, flash * 8, linear=True, previous=first, seed=1)
    return 1e6 * (result["events"].t - 1.0)


for name, title in (
    ("DeadTime", "A light gets brighter within 1 ms: events of 14,400 pixels"),
    ("EventJitter", "The same, with a delay that differs for every event"),
):
    figure, (a,) = panels(title, size=(8, 2.4))
    bins = np.arange(0, 1100, 10)
    a.hist(step(()), bins, color="#c4c4c4", label="clean")
    a.hist(step((name,)), bins, histtype="step", color=NOISY, lw=1.5, label="with the error")
    a.set(xlabel="time (µs)", ylabel="events per 10 µs")
    above(a)
    save(PAGE, name, figure)
