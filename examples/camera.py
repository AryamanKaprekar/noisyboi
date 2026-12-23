"""Drive out of a tunnel into fog and rain, and see what a camera would give."""

import numpy as np

from noisyboi import Environment, load

camera = load("imx477")  # or "bfs_51s5c" (global shutter), "imx219" (small and noisy)

# Clean images: a road with white lines under a gray sky. Use those of your simulator instead,
# together with their depth.
height, width, focal = 360, 640, 600.0
left = (width / 2 - np.arange(width))[None, :] / focal
up = (height / 2 - 0.5 - np.arange(height))[:, None] / focal
on_road = np.broadcast_to(up < 0, (height, width))
depth = np.where(on_road, 1.5 / np.maximum(-up, 1e-6), np.inf)  # the camera is 1.5 m up
beside = left * np.where(on_road, depth, 0)
on_line = on_road & (np.abs(np.abs(beside) - 1.8) < 0.1)
clean = np.where(on_line, 200, np.where(on_road, 90, 180))[..., None].astype(np.uint8)
clean = np.repeat(clean, 3, axis=2)

conditions = {
    0.0: ("tunnel", Environment(illuminance=50, flicker=0.3)),
    0.1: ("just outside", Environment(illuminance=10_000)),
    1.5: ("used to the light", Environment(illuminance=10_000)),
    2.0: ("fog", Environment(illuminance=5_000, fog_visibility=50)),
    3.0: ("rain", Environment(illuminance=2_000, rain=30, lens_drops=0.1)),
    9.0: ("dusk", Environment(illuminance=3)),
}
frame = None
for t, (name, env) in conditions.items():
    frame = camera.apply(
        t,
        clean,
        unit="front",
        depth=depth,
        focal=focal,
        velocity=[15, 0, 0],
        previous=frame,  # auto exposure needs time to adapt
        env=env,
        seed=1,
    )
    image = frame.image.values  # what your program would see
    noise = image[:100].astype(float).std()
    print(
        f"{name:<18} exposure {1000 * frame.exposure:5.2f} ms, gain {frame.gain:4.1f}, "
        f"road {image[on_road].mean():3.0f}, sky {image[:100].mean():3.0f} +- {noise:.1f}"
    )
