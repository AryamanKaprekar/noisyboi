# Converter for CARLA

[CARLA](https://carla.org) is a driving simulator. Its axes and formats differ from those of noisyboi, and
[`from_carla.py`](from_carla.py) converts them. It is an example and not part of the library, so copy the file next to
your own script.

It needs no CARLA installation, so it also works on recorded data. A dataset may have converted its data already, so
check with a scene that you know.

```python
import from_carla
from noisyboi import load, vehicles

env = vehicles.car(speed=10)
turn_rate = from_carla.turn_rates(gyroscope)

lidar = load("hdl_32e", vehicle="car")
scan = lidar.apply(
    t,
    from_carla.vectors(points),
    incidence=from_carla.incidence(cosine),
    velocity=from_carla.vectors(velocity),
    turn_rate=turn_rate,
    env=env,
    seed=1,
)

camera = load("imx477", vehicle="car")
shot = camera.apply(
    t,
    from_carla.image(pixels),
    depth=from_carla.depth(depth_pixels),
    focal=from_carla.focal(width, fov),
    velocity=from_carla.vectors(velocity),
    turn_rate=turn_rate,
    env=env,
    seed=1,
)
```

| Function | Turns | Into |
|---|---|---|
| `vectors` | points, velocities, accelerations: forward, right, up | forward, left, up |
| `turn_rates` | the gyroscope | the same axes |
| `image` | a live image, blue first with a fourth channel | red first |
| `depth` | the colors of a depth image, red first | metres, infinite for the sky |
| `focal` | the width and `fov` of the camera | pixels |
| `incidence` | the cosine of the semantic LiDAR | an angle |

`velocity` must be along the axes of the vehicle. CARLA's `get_velocity` gives it along those of the world, so turn it first.

## Is the data clean?

noisyboi expects data without errors. Otherwise you get them twice.

- **LiDAR:** set `dropoff_general_rate`, `dropoff_intensity_limit` and `noise_stddev` to 0, or use the semantic LiDAR, which has none of
  these. Its intensity only says how far the light went, so don't pass it as `reflectivity`.
- **IMU and GNSS:** leave their noise settings at 0. If a dataset recorded them with noise, take the exact positions and speeds
  instead.
- **Camera:** turn off motion blur, lens effects and grain. A saved JPEG already has its own errors.
- **Weather:** if CARLA drew rain or fog into the image, don't add it to the camera again. Its LiDAR hardly knows weather, so do
  pass it there. That takes a separate `Environment` for each.

## What to choose yourself

- **Weather.** CARLA's rain, fog and clouds go from 0 to 100 without a unit, so there is no true value in mm/h, metres or
  lux. Choose what fits the scene from the [surroundings](../../docs/surroundings.md).
- **Reflectivity.** CARLA doesn't have it. Traffic signs are [far above 1](../../docs/lidar.md#blooming), and everything else is 0 to 1.
- **Another number of lasers** than the model, [as shown here](../../docs/lidar.md#input), and [a margin for wide cameras](../../docs/camera.md#wide-lenses-and-fast-turns).
