"""Drive towards a wall in different weather, and see what a LiDAR would report."""

import numpy as np

from noisyboi import Environment, load

# or "vlp_16", "unitree_l2" (4D with intensity), "utm_30lx" (2D), "hfl110" (3D without
# spinning), "aeries_i" (4D with speed)
lidar = load("hdl_32e")

# Clean data: a flat road and a wall 25 m ahead. Cast the beams in your simulator instead, or pick
# them out of a dense cloud with beams.sample(cloud).
beams = lidar.beams(t=3600)  # one scan, an hour after switching the sensor on
directions = beams.directions
with np.errstate(divide="ignore"):
    to_road = np.where(
        directions[:, 2] < 0, -1.8 / directions[:, 2], np.inf
    )  # the sensor is 1.8 m up
    to_wall = np.where(directions[:, 0] > 0, 25 / directions[:, 0], np.inf)
distance = np.minimum(to_road, to_wall)
distance[distance > 200] = np.nan  # these beams hit nothing
points = directions * distance[:, None]
on_road = to_road < to_wall
incidence = np.arccos(np.where(on_road, -directions[:, 2], np.abs(directions[:, 0])))
reflectivity = np.where(on_road, 0.2, 0.5)

weather = {
    "clear night": Environment(),
    "low sun ahead": Environment(sunlight=1, sun_direction=[1, 0, 0.1]),
    "heavy rain": Environment(rain=30, wetness=1, window_dirt=0.1),
    "snow": Environment(snow=3, temperature=-5),
    "fog": Environment(fog_visibility=60, wetness=0.5),
}
for name, env in weather.items():
    scan = lidar.apply(
        t=beams.t,
        points=points,
        directions=directions,
        incidence=incidence,
        reflectivity=reflectivity,
        ring=beams.ring,
        velocity=[15, 0, 0],
        env=env,
        seed=1,
    )
    seen = scan.points.delivered
    furthest = np.nanmax(np.where(scan.hit & on_road, distance, np.nan))
    print(
        f"{name:<14} {scan.hit.sum():6d} true and {(seen & ~scan.hit).sum():5d} false points, "
        f"road seen up to {furthest:.0f} m"
    )

cloud = scan.points.received()["values"]  # what your program would see, in m
print("Point cloud to use:", cloud.shape)
