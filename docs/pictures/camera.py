"""Pictures for docs/camera.md. Run with ``python docs/pictures/camera.py``."""

from dataclasses import replace

import numpy as np
from common import only, photos, screen
from scene import enlarge, mask, photo

from noisyboi import Environment

CLEAN, DEPTH = photo()
FOCAL = 480.0
STILL = {"velocity": [0, 0, 0]}


def shoot(names, image=None, env=None, model="imx477", seed=1, crop=False, **kwargs):
    names = (names,) if isinstance(names, str) else names
    settings = {k: kwargs.pop(k) for k in tuple(kwargs) if k[0].isupper()}
    camera = only(model, *names, **settings)
    if crop:  # pixels of the sensor itself, instead of averages over many
        camera = replace(camera, smaller_images="cropped")
    elif image is None:
        kwargs = {"depth": DEPTH, "focal": FOCAL, **kwargs}
    image = CLEAN if image is None else image
    return camera.apply(1.0, image.astype(np.float32), linear=True, env=env, seed=seed, **kwargs)


def pair(name, title, names=None, before="Clean", clean=None, **kwargs):
    image = kwargs.get("image")
    clean = screen(CLEAN if image is None else image) if clean is None else clean
    photos("camera", name, (before, clean), (title, shoot(names or name, **kwargs).image.values))


def close_up(
    name,
    title,
    rows,
    columns,
    names=None,
    times=4,
    image=None,
    base=("LensBlur",),
    before="Clean",
    **kwargs,
):
    """A small part, as if the sensor had just these pixels."""
    part = (CLEAN if image is None else image)[rows, columns]
    clean = shoot(base, part, crop=True, **kwargs).image.values
    noisy = shoot((*base, *(names or (name,))), part, crop=True, **kwargs).image.values
    photos("camera", name, (before, enlarge(clean, times)), (title, enlarge(noisy, times)))


PERSON = np.s_[165:255], np.s_[375:535]
CAR = np.s_[165:255], np.s_[240:400]

# --- light ---

pair("Haze", "Fog, visibility 40 m", env=Environment(fog_visibility=40))
pair("RainStreaks", "Cloudburst of 100 mm/h", env=Environment(rain=100, illuminance=6000))
pair("SnowFlakes", "Snow of 4 mm/h", env=Environment(snow=4, illuminance=3000))
flat = Environment(illuminance=2000, flicker=0.6)
pair("LampFlicker", "Under lamps that flicker", env=flat)

lamps = mask("lamp")
r = [
    shoot("LedFlicker", env=Environment(illuminance=20000), leds=lamps, seed=seed).image.values
    for seed in (2, 5)
]
part = np.s_[165:255, 240:400]
photos(
    "camera",
    "LedFlicker",
    ("Clean", enlarge(screen(CLEAN)[part], 4)),
    ("One frame", enlarge(r[0][part], 4)),
    ("Another", enlarge(r[1][part], 4)),
    height=1.85,
)
pair("RollingShutter", "While the camera turns quickly to the left", turn_rate=[0, 0, 1.5])
pair(
    "MotionBlur",
    "At 15 m/s in the evening",
    env=Environment(illuminance=40),
    velocity=[15, 0, 0],
)
pair("LensDirt", "Dirt that takes 40 % of the light", env=Environment(lens_dirt=0.4))
pair("LensDrops", "Drops on 15 % of the view", env=Environment(lens_drops=0.15))
pair("LensDistortion", "A wide lens (k1: -0.3)", LensDistortion={"k1": -0.3, "k2": 0.05})
sharp = CLEAN[PERSON]
soft = shoot("LensBlur", sharp, crop=True).image.values
photos(
    "camera",
    "LensBlur",
    ("Clean", enlarge(screen(sharp), 4)),
    ("Not quite sharp", enlarge(soft, 4)),
)

night = CLEAN * 0.07
night[lamps > 0] = (25, 1.5, 1)
night[150:160, 236:242] = night[120:130, 420:426] = (60, 50, 35)
pair("LensGlare", "Halos around bright lamps", image=night, clean=screen(night))
pair(
    "SunVeil",
    "A low sun ahead",
    env=Environment(sunlight=1, sun_direction=[1, 0.1, 0.25]),
)
pair("Vignetting", "Darker corners")

# --- electrons ---


def raw_error(name, title, reach, lux=2.0, level=0.0, names=None, env=None, **kwargs):
    """How far each pixel is off on an even wall, in electrons."""
    wall = np.full((90, 160, 3), level, dtype=np.float32)
    env = env or Environment(illuminance=lux)
    clean, noisy = (shoot(n, wall, crop=True, env=env, **kwargs) for n in ((), (names or (name,))))
    camera = only("imx477")
    step = camera.full_well / clean.gain / 4096
    error = (noisy.raw.values.astype(float) - clean.raw.values) * step
    gray = np.clip(128 + 127 * error / reach, 0, 255).astype(np.uint8)
    even = np.full_like(gray, 128)
    photos("camera", name, ("Clean", enlarge(even, 4)), (title, enlarge(gray, 4)))


raw_error("PixelGain", "Black: 60 electrons too few, white: too many", 60, 10000, 0.4)
raw_error(
    "DarkCurrent",
    "Camera at 65 °C. White: 5 electrons",
    5,
    env=Environment(illuminance=2, temperature=65),
)
hot = Environment(illuminance=10, temperature=70)
photos(
    "camera",
    "BlackCorrection",
    ("Camera at 70 °C, without it", shoot("DarkCurrent", env=hot).image.values),
    ("With BlackCorrection", shoot(("DarkCurrent", "BlackCorrection"), env=hot).image.values),
)
raw_error(
    "HotPixels",
    "Camera at 45 °C, 20 × the usual number",
    10,
    env=Environment(illuminance=2, temperature=45),
    HotPixels={"share": 1e-3},
)
raw_error("RowNoise", "Black to white: 1.5 electrons", 0.75)
raw_error("PixelOffset", "Black to white: 3 electrons", 1.5)
dim = Environment(illuminance=8)
close_up("ShotNoise", "In 8 lux, as on a street at night", *PERSON, env=dim)
close_up("ReadNoise", "In 1 lux, almost dark", *PERSON, env=Environment(illuminance=1))
bright = CLEAN * 1.6
pair(
    "Digitizer",
    "Exposed too long: the sky is lost",
    image=bright,
    clean=screen(CLEAN),
    before="The scene",
)
hot = {"HotPixels": {"share": 2e-3}, "env": Environment(illuminance=100, temperature=60)}
close_up(
    "DefectCorrection",
    "With DefectCorrection",
    *PERSON,
    base=("LensBlur", "HotPixels"),
    before="Hot pixels",
    **hot,
)

# --- color and image ---

photos(
    "camera",
    "ShadingCorrection",
    ("Vignetting alone", shoot("Vignetting").image.values),
    ("With ShadingCorrection", shoot(("Vignetting", "ShadingCorrection")).image.values),
)
pair("WhiteBalance", "Red 12 % too strong, blue too weak", WhiteBalance={"error": [0.12, -0.12]})
close_up(
    "Denoise",
    "With Denoise",
    *PERSON,
    base=("LensBlur", "ShotNoise", "ReadNoise"),
    before="Noise in 30 lux",
    env=Environment(illuminance=30),
)
hdr = CLEAN.copy()
hdr[np.isinf(DEPTH)] *= 9
hdr = np.where(
    (CLEAN.mean(axis=2) > 0.45)[..., None] & np.isfinite(DEPTH)[..., None], hdr * 2.5, hdr
)
photos(
    "camera",
    "ToneMap",
    ("Without: the sky is lost", shoot((), hdr, model="ar0231at").image.values),
    ("With ToneMap", shoot("ToneMap", hdr, model="ar0231at").image.values),
)
close_up("Sharpen", "3 × the usual strength", *CAR, Sharpen={"amount": 0.9})
close_up("Compression", "Quality 25 instead of 93", *CAR, Compression={"quality": 25})
