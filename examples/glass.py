"""Look at a window and a mirror, and report the two strongest returns of each beam."""

from dataclasses import replace

import numpy as np

from noisyboi import Surfaces, glass, load, mirror_images

lidar = replace(load("hdl_32e"), returns=2)
beams = lidar.beams()
x, y, z = beams.directions.T


def wall(along, distance):
    """Distance to a wall across one axis, NaN for beams that don't reach it."""
    with np.errstate(divide="ignore"):
        reach = distance / along
    return np.where((reach > 0) & (reach < 100), reach, np.nan)


# A room. Ahead at 4 m is a window with a house 6 m behind it. The left wall at 3 m is a mirror.
walls = np.stack([wall(x, 4), wall(-x, 5), wall(y, 3), wall(-y, 4), wall(-z, 1.5), wall(z, 1.5)])
first = np.nanargmin(walls, axis=0)
points = beams.directions * walls[first, np.arange(len(beams))][:, None]
normals = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]])[first]
incidence = np.arccos(np.abs(np.sum(beams.directions * normals, axis=1)))
window, mirror = first == 0, first == 2
pane = glass(incidence)
reflectivity = np.select([window, mirror], [pane.reflectivity, 0.02], 0.5)

# Light passes the window on the way there and on the way back.
house = Surfaces(np.where(window, wall(x, 10), np.nan), pane.through**2, 0.5, incidence)
images = mirror_images(points, normals, np.where(mirror, 0.9, 0), points, reflectivity)

scan = lidar.apply(
    beams.t,
    points,
    directions=beams.directions,
    ring=beams.ring,
    reflectivity=reflectivity,
    incidence=incidence,
    behind=[house, images],
    seed=1,
)
true = np.linalg.norm(points, axis=1)
read, second = scan.range.values[:, 0], scan.second.range.values[:, 0]
for name, beam in (("window", window), ("mirror", mirror), ("walls", ~window & ~mirror)):
    seen = np.isfinite(read[beam])
    beyond = read[beam] > true[beam] + 0.5
    print(
        f"{name:7} {100 * np.mean(seen):3.0f} % of beams return, "
        f"{100 * np.mean(beyond):3.0f} % from something behind it, "
        f"{100 * np.mean(np.isfinite(second[beam])):3.0f} % with a second return"
    )
