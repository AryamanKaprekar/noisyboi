# noisyboi

Turn clean sensor data from a simulator into data like that of a real sensor, with its noise, drift, false
readings and lost packets.

You pass in what a perfect sensor would measure. You get back what a real one would report, and what each
error added. Each of the 25 built-in sensors is a text file that you can edit.

![A street as a perfect camera sees it, and a dirty lens](docs/images/camera/LensDirt.webp)

## Install

```
pip install git+https://github.com/AryamanKaprekar/noisyboi
```

## First steps

```python
import numpy as np
from noisyboi import Environment, load

t = np.arange(0, 10, 0.01)  # 10 s, 100 readings per second
gyro = np.zeros((len(t), 3))  # a sensor that lies still
accel = np.tile([0, 0, 9.81], (len(t), 1))  # and feels only gravity

imu = load("bmi088")
noisy = imu.apply(t, gyro=gyro, accel=accel, env=Environment(temperature=40), seed=1)

noisy.gyro.values  # noisy data, NaN where nothing arrived
noisy.gyro.t, noisy.gyro.t_arrival  # reported timestamps, and when each packet arrived
noisy.gyro.errors["WhiteNoise"]  # exactly what each error added
```

All sensors work like this: `load` one, then `apply` it. The same `seed` gives the same noise again.

## Sensors

Each page explains the sensor from scratch, shows what to pass in, and describes every error with a picture.

| Sensor | You pass in | Built in | Errors |
|---|---|---|---|
| [IMU](docs/imu.md) | turning, acceleration, magnetic field | `adis16448`, `bmi088`, `bmi160` | [29](docs/imu.md#errors) |
| [GNSS (GPS)](docs/gnss.md) | position, velocity | `neo_m8n`, `neo_m8p` | [15](docs/gnss.md#errors) |
| [LiDAR](docs/lidar.md) | points of a scan | `hdl_32e`, `vlp_16`, `utm_30lx`, `hfl110`, `unitree_l2`, `aeries_i` | [27](docs/lidar.md#errors) |
| [Radar](docs/radar.md) | objects as boxes | `ars408`, `frgen21`, `iwr6843`, `cir304` | [25](docs/radar.md#errors) |
| [Camera](docs/camera.md) | an image, ordinary or HDR | `imx477`, `imx219`, `bfs_51s5c`, `ar0231at` | [30](docs/camera.md#errors) |
| [Thermal camera](docs/thermal-camera.md) | an image of temperatures | `boson_plus_640`, `lepton_3_5`, `pir_uc_605` | [20](docs/thermal-camera.md#errors) |
| [Event camera](docs/event-camera.md) | images, one after the other | `evk4`, `davis346`, `genx320` | [20](docs/event-camera.md#errors) |

## Common tasks

| To | Do this |
|---|---|
| Add weather, light, heat or shaking | Pass an `Environment`, such as `Environment(rain=10)`. See [surroundings](docs/surroundings.md) |
| Put the sensor on a car or a drone | `load("bmi088", vehicle="car")` with `vehicles.car(speed=15)`. See [car or drone](docs/simulation.md#car-or-drone) |
| Use data from CARLA | Copy the [example converter](examples/sim_converter/README.md) into your project |
| Get each reading as it happens | `load("bmi088", live=True)`. See [live simulation](docs/simulation.md#live-inside-a-simulation) |
| Describe your own sensor | Write a short [configuration file](docs/configuration.md) and `load("my_sensor.yaml")` |
| See one error alone | `load("bmi088").only("Bias")` |
| Make one error stronger, or remove it | Edit its line in that file. See [change any error](docs/configuration.md#change-any-error) |
| Add an error of your own | Write a small class. See [your own physics](docs/configuration.md#your-own-physics) |

The folder [`examples/`](examples) has a script for each sensor. Start with the one for yours.

## How realistic is it?

Many errors were compared with recordings of real sensors, and most of the rest follow datasheets or published
studies. Where nothing was found, the value is an estimate. These are marked `assumed` in the files, and usually set
a little too small rather than too large. Each sensor page says what was checked, how well it fits,
what is assumed and what was left out.

If you have a recording that could settle one of them, please open an issue.

## Development

```
pip install -e ".[dev]"
pytest
ruff check .
```

Layout: `core/` holds the shared machinery, `errors/` the errors by group, `sensors/` the sensor types
and the helpers that describe a scene, and `configs/` the built-in sensors. The pictures in `docs/images` come from the
scripts in `docs/pictures`, which need `pip install -e ".[docs]"`.
