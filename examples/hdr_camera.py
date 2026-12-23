"""Look out of a tunnel with a single exposure and with an HDR camera."""

from dataclasses import replace

import numpy as np

from noisyboi import Environment, load

camera = load("ar0231at")
single = replace(camera, exposures=1)

# A clean image as linear light, where 1 is white: a dark tunnel, a bright exit with clouds, and a
# car with its lights on. Use the HDR output of your simulator instead.
height, width = 302, 482
rows, columns = np.mgrid[:height, :width]
clean = np.full((height, width, 3), 0.03, dtype=np.float32)
outside = np.hypot((columns - 240) / 110, (rows - 130) / 70) < 1
clean[outside] = 6 + 2 * np.sin(columns[outside] / 8)[:, None]
car = (np.abs(columns - 240) < 50) & (np.abs(rows - 170) < 35)
clean[car] = 0.05
for middle in (205, 275):
    clean[(np.abs(columns - middle) < 7) & (np.abs(rows - 170) < 5)] = (12, 0.5, 0.3)
flow = np.zeros((height, width, 2))
flow[car] = (400, 0)  # it crosses the image, at 400 pixels/s

tunnel = Environment(illuminance=600)
for name, cam in (("single", single), ("HDR", camera)):
    shot = cam.apply(0.0, clean, linear=True, flow=flow, env=tunnel, seed=1)
    image = shot.image.values.astype(float)
    clouds = image[80:110, 190:290].mean(axis=(0, 2))
    lamp = image[168:173, 203:208].mean(axis=(0, 1))
    print(
        f"{name:<6} tunnel {image[20:60, 20:100].mean():2.0f}, "
        f"clouds {clouds.min():3.0f} to {clouds.max():3.0f}, "
        f"lamp red {lamp[0]:3.0f} and green {lamp[1]:3.0f}"
    )
