"""Drive under trees and through a tunnel, and see what a GNSS receiver would report."""

import numpy as np

from noisyboi import Environment, Series, geo, load
from noisyboi.units import DEG

# Clean data: 5 minutes at 50 Hz, heading north-east at 15 m/s. Replace this with your own.
origin = [48.1374, 11.5755, 520]  # latitude, longitude (deg) and height (m)
t = np.arange(0, 300, 1 / 50)
velocity = np.tile([10.6, 10.6, 0], (len(t), 1))
position = velocity * t[:, None]  # metres east, north and up of the origin

# Open road, then trees and buildings up to 35 degrees, then a tunnel, then open road again.
sky = Series([0, 100, 101, 200, 201, 230, 231, 300], np.array([0, 0, 35, 35, 90, 90, 0, 0]) * DEG)

gnss = load("neo_m8n")  # or "neo_m8p" for centimetre-level RTK
noisy = gnss.apply(t, position=position, velocity=velocity, env=Environment(sky_mask=sky), seed=1)

fix = noisy.position
error = np.linalg.norm((fix.values - fix.clean)[:, :2], axis=1)
for name, start, end in (("open road", 0, 100), ("trees", 101, 200), ("tunnel", 201, 230)):
    part = (fix.t_true >= start) & (fix.t_true < end)
    got = part & fix.delivered
    size = f"{np.sqrt(np.mean(error[got] ** 2)):.1f} m" if got.any() else "-"
    print(f"{name:<10} {got.sum():4d} of {part.sum()} positions, horizontal error {size}")

latitude, longitude, height = geo.enu_to_geodetic(fix.values, origin)[0]
print(f"First reading: {latitude:.7f}, {longitude:.7f}, {height:.1f} m")
