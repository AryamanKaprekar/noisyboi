# Live simulation and vehicles

## Live, inside a simulation

If your vehicle reacts to its sensors, you need each reading as it happens. Create every sensor once,
with its own settings and its own `seed`, and call it at every step:

```python
from noisyboi import load, vehicles

imu = load("bmi088", vehicle="car", live=True, seed=1)
gnss = load("neo_m8n", vehicle="car", live=True, seed=2)
lidar_left = load("vlp_16", vehicle="car", seed=3)
lidar_right = load("vlp_16", vehicle="car", seed=4)
front = load("my_camera.yaml", vehicle="car", seed=5)

for t, truth in my_simulator:
    env = vehicles.car(speed=truth.speed)  # may change from step to step
    noisy = imu.apply(t, gyro=truth.gyro, accel=truth.accel, env=env)  # shape (3,) each
    fix = gnss.apply(t, position=truth.position, velocity=truth.velocity, env=env)
    scan = lidar_left.apply(t, truth.points_left, env=env)
    noisy.gyro.received()["values"]  # one row, or none if the packet was lost
```

`live` is for the IMU and GNSS, and off by default: without it they need a whole recording at once. The
other sensors always take one scan or image at a time. A live sensor keeps its bias, its drift goes on, and
its noise is new at each step.

- **Results have a row for each new reading.** That is often none for GNSS, which gives a few fixes per
  second. Pass it every step anyway. `t_arrival` says when your program would get each one.
- **When your simulation starts again**, call `imu.reset()` for the same run, or `imu.reset(seed=7)` for
  a new one. Time must otherwise go forward. The steps need not be equally long.
- **Two sensors with the same `seed`** and settings have the same noise. Without a `seed`, a live
  sensor draws one at random; `imu.seed` shows it.
- **Shaking is not shared.** Each sensor on a vehicle shakes with the right strength, but not in step
  with the others.
- **It takes time:** about 2 to 5 ms per step for an IMU and 0.1 ms for GNSS, on one core.

The same `seed` gives other noise live than for a recording, with the same statistics. Only the size of the
bias and other fixed errors is the same. `examples/live.py` shows a car that steers by its noisy sensors.

## Car or drone

Say what the sensor is mounted on, and describe the ride with `vehicles.car` or `vehicles.drone`:

```python
from noisyboi import load, vehicles

imu = load("adis16448", vehicle="car")  # the default is "drone"
gnss = load("neo_m8n", vehicle="car")
env = vehicles.car(speed=15, road="paved", temperature=40)  # speed in m/s, or a Series
# env = vehicles.drone(throttle=0.4, landing=55)  # touches down at 55 s

imu.apply(t, gyro=gyro, accel=accel, mag=mag, env=env)
gnss.apply(t, position=position, velocity=velocity, env=env)
```

| | Car | Drone |
|---|---|---|
| `load(..., vehicle=...)` | Steel body around the magnetometer; GNSS errors that change with distance driven; GNSS that keeps going for 5 s into a tunnel; RTK that is less often at its best; a more sensitive `davis346` | Values from drone flights |
| `vehicles.car` / `vehicles.drone` | Shaking from the road ("paved", "gravel", "cobblestone" or "dirt") and the idling engine (`engine=False` for an electric car); speed bumps at the times in `bumps`; magnetic field of steel along the road | Shaking and magnetic field of the motors; the knock of touching down at `landing` |

For a car, the IMU's axes should point forward, left and up. The shaking starts at 2 Hz; slower
movement, such as braking and the body swaying, belongs in your clean data. If your car simulator
already models rough roads, use `vehicles.car(speed, vibration=0, angular_vibration=0)`. For a sensor on
a softer or stiffer mount, set `strength` in either. On a drone the default of 1 is a typical flight
controller in flight, 0.4 is one of the calmest in ten, and 2.5 one of the roughest. `examples/car.py`
shows a drive. For another vehicle, or a mount such as `fixed`, add a name under `vehicles` in your own
file.

## Motor speed and magnetic field of a drone

`vehicles.drone` uses these, and so can you in `Environment`:

| Throttle | Motor speed | Field from motor currents |
|---|---|---|
| 20 % | 4,950 rpm | 1.4 µT |
| 40 % | 7,000 rpm | 4 µT |
| 60 % | 8,600 rpm | 7.4 µT |
| 80 % | 9,900 rpm | 11.5 µT |
| 100 % | 11,100 rpm | 16 µT |

Only one row or so is measured. A [hexacopter](https://doi.org/10.5281/zenodo.7648996) (CC BY 4.0) turned its
motors at 5,540 rpm in hover, at 25 % throttle. The other speeds follow from the thrust of a propeller,
which grows with the square of its speed. The field is a little below that at the compasses inside six
flight controllers, typically 9.6 µT at 56 % ([logs of ArduPilot
drones](https://doi.org/10.5281/zenodo.11525490), CC BY 4.0), and grows with the current. A compass on a
mast sees far less: typically 2.3 µT at 45 %, on 137 flights. Small propellers turn much faster.

**Known limit:** drones differ tenfold, and steering movements are not included. For your own drone, pass
`vibration` and `angular_vibration` with the RMS from its log. ArduPilot logs it as `VIBE`.
