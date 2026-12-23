"""Look for a person on a dark road with a thermal camera, in clear air and in fog."""

import numpy as np

from noisyboi import Environment, load

camera = load("boson_plus_640")  # or "lepton_3_5" (tiny), "pir_uc_605" (measured on a real one)

# Clean images: how warm everything is, in degrees C. Use those of your simulator instead.
height, width, focal = 512, 640, 1133.0
up = (height / 2 - 0.5 - np.arange(height))[:, None] / focal
on_road = np.broadcast_to(up < 0, (height, width))
depth = np.where(on_road, 1.5 / np.maximum(-up, 1e-6), np.inf)  # the camera is 1.5 m up
temperature = np.where(on_road, 8.0, -20.0)  # a cold clear sky above the road
distance = 60.0
feet = int(height / 2 + 1.5 / distance * focal)
person = np.s_[feet - int(1.7 / distance * focal) : feet, 316:325]
temperature[person], depth[person] = 28.0, distance  # clothes are colder than skin

night = {"air_temperature": 8.0, "temperature": 20.0}
conditions = {
    10.0: ("clear", Environment(**night)),
    10.1: ("light fog", Environment(fog_visibility=600, **night)),
    10.2: ("thick fog", Environment(fog_visibility=60, **night)),
    10.3: ("rain", Environment(rain=20, lens_drops=0.05, **night)),
    10.4: ("camera heats up", Environment(**{**night, "temperature": 21.5})),
    12.0: ("a moment later", Environment(**{**night, "temperature": 21.5})),
}
frame = None
for t, (name, env) in conditions.items():
    frame = camera.apply(
        t,
        temperature,
        unit="front",
        depth=depth,
        focal=focal,
        velocity=[15, 0, 0],
        previous=frame,  # remembers when the camera last corrected its pixels
        env=env,
        seed=1,
    )
    seen = frame.temperature.values  # what the camera believes, in degrees C
    image = frame.image.values.astype(int)  # the gray picture, in which warm is bright
    beside = np.s_[person[0], 280:300]
    print(
        f"{name:<16} person {seen[person].mean():5.1f} C, beside {seen[beside].mean():5.1f} C, "
        f"gray {image[person].mean():3.0f} and {image[beside].mean():3.0f}"
        + (", frozen while the shutter is closed" if frame.frozen else "")
    )
