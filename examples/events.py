"""Move past a row of posts by day and by night, and see what an event camera would give."""

import numpy as np

from noisyboi import Environment, load

camera = load("evk4")  # or "davis346" (older, less sensitive), "genx320" (tiny)

# Clean images: a row of posts 5 m away. Use those of your simulator instead, with their depth.
height, width, focal = 180, 320, 260.0
speed, distance = 5.0, 5.0  # m/s, and m
rate = 50  # images per second; fine, as the motion is passed too


def scene(moved):  # how far the camera has moved to the left, in m
    column = np.arange(width) - focal * moved / distance  # the posts move to the right
    posts = 0.35 + 0.25 * np.tanh(4 * np.sin(column / 6))
    image = np.broadcast_to(posts, (height, width)).copy()
    image[: height // 3] = 0.8  # the sky
    return image.astype(np.float32)


depth = np.full((height, width), distance)
depth[: height // 3] = np.inf

conditions = {
    "still, by day": (0.0, Environment(illuminance=10_000)),
    "by day": (speed, Environment(illuminance=10_000)),
    "in the rain": (speed, Environment(illuminance=2_000, rain=20)),
    "street at night": (speed, Environment(illuminance=10)),
    "almost dark": (speed, Environment(illuminance=0.5)),
}
for name, (moving, env) in conditions.items():
    result, results = None, []
    for i in range(11):
        t = i / rate
        result = camera.apply(
            t,
            scene(moving * t),
            linear=True,
            depth=depth,
            focal=focal,
            velocity=[0, moving, 0],
            previous=result,  # the pixels remember what they saw
            env=env,
            seed=1,
        )
        results.append(result)
    events = [r["events"] for r in results]  # .t, .values, .t_arrival of each
    number = sum(len(e.t) for e in events)
    cause = np.concatenate([r.cause for r in results])
    brighter = np.mean(np.concatenate([r.polarity for r in results]) == 1)
    print(
        f"{name:<16} {number / 0.2:10,.0f} events/s, {100 * brighter:3.0f} % brighter, "
        f"{100 * np.mean(cause != 'scene'):5.1f} % false"
    )
