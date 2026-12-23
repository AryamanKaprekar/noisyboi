"""Drive behind a car along a guardrail, and see what a radar would report."""

import numpy as np

from noisyboi import Environment, Wall, box_echoes, load

# or "frgen21" (4D, with height), "iwr6843" (small, for drones), "cir304" (spinning)
radar = load("ars408")

# Clean data: a car that is faster than you, a parked truck and a pedestrian, as boxes. Your
# simulator knows these. Axes are x forward, y left and z up from the radar.
kinds = ["car", "truck", "pedestrian"]
sizes = [[4.5, 1.8, 1.5], [9, 2.5, 3.2], [0.5, 0.6, 1.8]]
velocities = np.array([[14.0, 0, 0], [0, 0, 0], [0, 1.4, 0]])  # over the ground, m/s
velocity = np.array([10.0, 0, 0])  # your own

# A guardrail on the left. It returns echoes itself, and mirrors the other objects.
rail = Wall(start=(0, 5), end=(150, 5), mirrored=0.3)
posts = np.column_stack([np.arange(4, 150, 2.0), np.full(73, 5.0), np.full(73, 0.0)])

weather = {
    "clear": Environment(),
    "heavy rain": Environment(rain=50, cover_water=5e-5),
    "ten other radars": Environment(other_radars=10),
}
for name, env in weather.items():
    causes = []
    for t in np.arange(100) * 0.072:
        centers = np.array([[25, 0, 0.3], [90, -4, 1.1], [60, -6, 0.4]]) + t * (
            velocities - velocity
        )
        echoes = box_echoes(centers, sizes, [0, 0, np.pi / 2], kinds, velocities)
        scan = radar.apply(
            t,
            np.vstack([echoes.points, posts]),
            rcs=np.r_[echoes.rcs, np.full(len(posts), -5.0)],
            velocities=np.vstack([echoes.velocities, np.zeros_like(posts)]),
            velocity=velocity,
            walls=[rail],
            height=0.5,
            env=env,
            seed=1,
        )
        causes.extend(scan.cause)
    count = {str(cause): causes.count(cause) / 100 for cause in sorted(set(causes))}
    print(f"{name:<18}", ", ".join(f"{n:.1f} {cause}" for cause, n in count.items()), "per scan")

place, speed, rcs = (scan[name].values[0].round(1) for name in ("points", "speed", "rcs"))
print(f"Strongest detection: {place} m, {speed} m/s, {rcs} dBsm, from a {scan.cause[0]}")
