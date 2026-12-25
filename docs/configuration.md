# Configuration file

A YAML file describes a sensor. This IMU has no magnetometer, because the file has no `mag`:

```yaml
sensor: IMU
name: My IMU
internal_rate: 2 kHz            # the physics runs at this rate or faster

gyro:
  output_rate: 100 Hz           # leave out to match your data
  errors:                       # applied from top to bottom
    - Bias: {offset: {sigma: 0.5 deg/s}}            # drawn again for each run and axis
    - WhiteNoise: {density: 0.0135 deg/s/sqrt(Hz)}
    - Quantization: {step: 0.04 deg/s}

accel:
  errors:
    - Bias: {offset: [10 mg, -5 mg, 0 mg]}          # fixed, one value per axis
    - WhiteNoise: {density: 0.23 mg/sqrt(Hz)}

transport: {delay: 4 ms, dropout: 1 %}
```

To start from a complete one, save `noisyboi.builtin_text("adis16448")` to a file and edit it.
Mistakes, including wrong units, are reported with their place in the file.

The comments in each file say which values are from the datasheet, which are measured and which are
assumed. The page of each sensor lists the assumed ones and what would settle them.
The built-in sensors lose a few packets: 0.1 % for the IMUs, LiDARs, radars and cameras of all kinds, and 0.3 % for
GNSS. Drop the `transport` section or set `dropout: 0` if your program cannot handle NaN.

## Built-in sensors

| File | Sensor | Channels |
|---|---|---|
| `adis16448` (default) | Analog Devices ADIS16448 | gyro, accel, mag |
| `bmi088` | Bosch BMI088 | gyro, accel |
| `bmi160` | Bosch BMI160, with noise and drift measured on a real one | gyro, accel |
| `neo_m8n` | u-blox NEO-M8N, a standard GNSS receiver | position, velocity |
| `neo_m8p` | u-blox NEO-M8P, a centimetre-level RTK receiver | position, velocity |
| `hdl_32e` | Velodyne HDL-32E, a LiDAR shaped like CARLA's default | 3D, rotating |
| `vlp_16` | Velodyne VLP-16, a smaller LiDAR | 3D, rotating |
| `utm_30lx` | Hokuyo UTM-30LX, an indoor LiDAR | 2D, rotating |
| `hfl110` | Continental HFL110, a flash LiDAR for cars | 3D, multibeam |
| `unitree_l2` | Unitree L2, a LiDAR for robots with a cloud that fills in over time | 4D with intensity, rotating |
| `aeries_i` | Aeva Aeries I, a LiDAR for cars | 4D with speed, multibeam |
| `ars408` | Continental ARS408-21, a common radar for cars and the one in nuScenes; start with this one | 3D, fixed |
| `frgen21` | ZF FRGen21, an imaging radar for cars | 4D, fixed |
| `iwr6843` | Texas Instruments IWR6843, a small radar for drones and robots | 4D, fixed |
| `cir304` | Navtech CIR304-H, a spinning radar | 2D, rotating |
| `bfs_51s5c` | FLIR Blackfly S BFS-U3-51S5C, an industrial camera, as on the Boreas test car | camera, global shutter |
| `imx477` | Raspberry Pi High Quality Camera; start with this one for drones and robots | camera, rolling shutter |
| `imx219` | Raspberry Pi Camera Module 2, small and noisy | camera, rolling shutter |
| `ar0231at` | onsemi AR0231AT, an HDR sensor for cars, 120 dB with three exposures | HDR camera, rolling shutter |
| `boson_plus_640` | FLIR Boson+ 640; start with this thermal camera for cars and drones. Noise compared with a real one | thermal camera |
| `lepton_3_5` | FLIR Lepton 3.5, with only 160 x 120 pixels, for small robots | thermal camera |
| `pir_uc_605` | InfraTec PIR uc 605, an industrial one with noise measured on a real one | thermal camera |
| `evk4` | Prophesee EVK4 with the Sony IMX636, 1280 x 720; start with this event camera | event camera |
| `davis346` | iniVation DAVIS346, 346 x 260, older and used in much research | event camera |
| `genx320` | Prophesee GENX320, tiny, 320 x 320, for small drones and robots | event camera |

## Change any error

Every size, chance and shape in an error is a setting. The defaults are the values that were checked
or, where nothing could be checked, assumed. So change them only for extreme conditions, or when you know
your sensor better. A file lists the most important settings; the others keep their default until you
add them:

```yaml
    - ToneMap: {knee: 0.6, local: 0.5, radius: 2 %, begin: 1.1}
```

The page of each sensor explains every setting of every error, with its default in brackets if the file doesn't
list it. `help(noisyboi.errors.ToneMap)` shows the same in Python. To change one there:

```python
from dataclasses import replace
from noisyboi import load, vehicles

lidar = load("vlp_16")
echo = lidar.pipeline("echo")
snow = next(stage for stage in echo.stages if stage.name == "Snow")
lidar = lidar.with_pipeline("echo", echo.replace(replace(snow, tail=3)))

lidar = replace(lidar, returns=2)  # settings of the sensor itself
env = vehicles.drone(landing=vehicles.Landing(20, peak=60, sideways=0.8))
```

To compare groups, use `imu.only("intrinsic")`, with `"environment"` and `"system"` for the other two. To see single errors,
name them: `imu.only("Bias", "WhiteNoise")`. The name `"Transport"` stands for the clock, the delay and lost packets. To drop one error, use
`imu.with_pipeline("gyro", imu.pipeline("gyro").without("Bias"))`.

### Settings outside the errors

| Where | Settings |
|---|---|
| `Camera` | `ghost_limit` 0.7, `handover` 0.8 and 0.95: how HDR exposures are joined |
| `EventCamera` | `lens_transmission` 0.9 |
| `glass`, `water` | `flash` 1, `flash_width` 2 degrees: how bright the surface shines straight back, and how fast that fades as the beam comes in at an angle |
| `box_echoes`, `surface_rcs` | `flash` 10 and `flash_width` 10 degrees of `box_echoes`; `flash_width` 3 degrees of `surface_rcs`, and `surfaces` for materials of your own |
| `vehicles.car` | `road` also takes the RMS of your own road: `[[1, 1, 2], [0.05, 0.05, 0.02]]` in m/s² and rad/s. `bump_strength` 1, `bump_fade` 0.25 s, `wheelbase` 2.7 m, `full_speed` 5 m/s, `engine_rpm` 1440, `engine_strength` 1, `roughness_change` 0.4, `bursts` 0.5 |
| `vehicles.Landing` | `peak`, `sideways` 1/3 (up to 1 for a landing that is as hard sideways as downwards), `frequency` 6 Hz, `fade` 0.12 s. Pass it as `vehicles.drone(landing=Landing(...))` |
| `MotorVibration` | `wander_time` 0.6 s |

Some numbers stay inside, because they are no choice: laws of physics, such as heat radiation and how fast
a raindrop falls, standards such as JPEG, and what only keeps the arithmetic stable.

## Your own physics

Write a class and pass it to `load`. The file can then use it by name:

```python
from dataclasses import dataclass
import numpy as np
from noisyboi import Stage, load


@dataclass(frozen=True)
class Hum(Stage):
    group = "system"
    units = {"size": "x"}  # x is the channel's own unit
    size: float

    def apply(self, x, ctx):
        return x + self.size * np.sin(2 * np.pi * 50 * ctx.t)[:, None]


imu = load("my_sensor.yaml", custom=[Hum])  # in the file: - Hum: {size: 0.1 deg/s}
```

- A class with the same name as a built-in error replaces it.
- `ctx` has the time, the true signal of every channel, the environment and a random generator.
- `Environment(extra={"propeller_wash": ...})` passes in conditions the library doesn't know. The name must not be
  one that `Environment` already has.
- For a LiDAR, `ctx` also has `distance`, `direction`, `reflectivity`, `incidence`, `ring`, `signal`
  and `hit` of each point. Use `ctx.point_rng()` for noise, as `ctx.rng` repeats in every scan.
- For a radar, a class under `echo` changes a table with a row for each echo. To add echoes, write
  a subclass of `EchoSource` with a `more` method, as `errors/radar.py` does for ghosts.
- For a camera, `x` is a whole image, and `ctx` also has `exposure`, `gain`, `depth` and more. Use
  `ctx.frame_rng()` for noise, as `ctx.rng` repeats in every frame.
- For an event camera, a class under `pixels` changes a `Pixels`, which has a value of each kind for each
  pixel. Under `events`, `x` has a row for each event, as `errors/events.py` describes.
- A new kind of sensor is a `Sensor` subclass that lists its channels.
- For a live sensor, add `live = True` to the class to say that `apply` works with one piece of the data at a
  time. Take noise from `ctx.step_rng()`, as `ctx.rng` repeats in every step. Keep what you need later in
  `ctx.memory`, a dictionary, and use `ctx.slope(x)` instead of `np.gradient`. Both also work for recordings.

`examples/custom_physics.py` adds an error to an IMU, and makes a new kind of sensor with a condition of its own.
