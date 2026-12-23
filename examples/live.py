"""Let a car steer by its own noisy IMU and GNSS receiver, one step at a time."""

import numpy as np

from noisyboi import load, vehicles
from noisyboi.units import G


def drive(noisy, seconds=30, step=0.01, speed=15.0):
    """Follow a straight road to the east. Returns how far the car was off, at each step."""
    # Create each sensor once. Two sensors on one car need different seeds.
    imu = load("bmi088", vehicle="car", live=True, seed=1)
    gnss = load("neo_m8p", vehicle="car", live=True, seed=2)
    env = vehicles.car(speed)

    # The simulation, which you would replace with your own.
    position, heading, turn_rate = np.zeros(3), 0.0, 0.0
    # What the car believes.
    side, believed_heading = 0.0, 0.0
    off = []
    for i in range(round(seconds / step)):
        t = i * step
        velocity = speed * np.array([np.cos(heading), np.sin(heading), 0])
        gyro, accel = np.array([0, 0, turn_rate]), np.array([0, speed * turn_rate, G])

        measured = imu.apply(t, gyro=gyro, accel=accel, env=env)
        fix = gnss.apply(t, position=position, velocity=velocity, env=env)
        if noisy:
            turns = measured.gyro.received()["values"][:, 2]  # empty if the packet was lost
            sides = fix.position.received()["values"][:, 1]  # empty between two fixes
            courses = fix.velocity.received()["values"]
        else:
            turns, sides, courses = [turn_rate], [position[1]], [velocity]

        # Dead reckoning, pulled towards each new fix.
        for turn in turns:
            believed_heading += turn * step
        side += speed * np.sin(believed_heading) * step
        for y in sides:
            side += 0.1 * (y - side)
        for east, north, _ in courses:
            believed_heading += 0.1 * (np.arctan2(north, east) - believed_heading)

        turn_rate = np.clip(-0.05 * side - 0.8 * believed_heading, -0.3, 0.3)
        heading += turn_rate * step
        position = position + velocity * step
        off.append(position[1])
    return np.array(off)


for name, noisy in (("clean", False), ("noisy", True)):
    off = drive(noisy)
    print(f"With {name} sensors the car was up to {np.abs(off).max():.2f} m off the line")
