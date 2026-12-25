# LiDAR

A LiDAR sends out short flashes of laser light and measures how long each takes to come back. Light
travels 1 m and back in 6.7 billionths of a second, so the time gives the distance. Thousands of beams in many
directions make a point cloud, a 3D picture of the surroundings.

| Word | Meaning |
|---|---|
| Return | The light that comes back from one flash. A weak return is noisy, and one that is too weak is missed |
| Reflectivity | How much light a surface sends back: 0 is black, 1 is white, and reflectors such as traffic signs are above 1 |
| Incidence | The angle between the beam and the line that stands straight up from the surface: 0 is head-on, 90 degrees grazes it |
| Ring | The line of points that one laser draws as the sensor spins |

```python
from noisyboi import Environment, load

lidar = load("hdl_32e")
env = Environment(rain=20, wetness=1)
scan = lidar.apply(t, points, reflectivity=reflectivity, incidence=incidence, env=env, seed=1)
scan.points.values  # noisy points, NaN where the beam found nothing
scan.hit  # False where a point is missing, or comes from rain, fog or glare
```

The rows stay in order, so your labels still fit.

## Models

| File | Sensor | Kind |
|---|---|---|
| `hdl_32e` | Velodyne HDL-32E, shaped like CARLA's default; start with this one | 3D, rotating |
| `vlp_16` | Velodyne VLP-16, smaller | 3D, rotating |
| `utm_30lx` | Hokuyo UTM-30LX, for indoors | 2D, rotating |
| `hfl110` | Continental HFL110, a flash LiDAR for cars | 3D, multibeam |
| `unitree_l2` | Unitree L2, for robots, with a cloud that fills in over time | 4D with intensity, rotating |
| `aeries_i` | Aeva Aeries I, for cars | 4D with speed, multibeam |

## Kinds of LiDAR

Two settings choose the kind. The number of lasers is separate, so a rotating LiDAR can have many.

| Setting | Choices |
|---|---|
| `dimensions` | `2`: one flat plane. `3`: a point cloud. `4`: a point cloud plus a `fourth_dimension` |
| `fourth_dimension` | `speed`: how fast each point moves away, as FMCW LiDARs measure. `intensity`: how bright it is, which Unitree calls 4D. The 3D LiDARs here report intensity too |
| `scan` | `rotating`: spins, and needs a `rotation_rate`. `multibeam`: sends its beams without spinning, like solid-state and flash LiDARs |

Combinations that contradict themselves are errors. A rotating LiDAR that measures speed works
with a warning, because we know of none on the market. The sections of the file are `echo` (what the
beam returns from), `range`, `angles`, `speed`, `intensity` and `points`.

## Input

Pass one scan at a time, or the time of every point:

| Input | Shape | Meaning | If you leave it out |
|---|---|---|---|
| `t` | one number, or (n,) | seconds since the sensor was switched on | required |
| `points` | (n, 3) | m, forward, left and up from the sensor | required |
| `reflectivity` | (n,) | 0 black, 1 white, hundreds for reflectors such as [traffic signs](#blooming) | 0.3 everywhere, and no `intensity` in the result |
| `incidence` | (n,) | angle between beam and surface normal, rad | every surface faces the sensor, so too much of the road is seen, and a warning says so |
| `directions` | (n, 3) | where each beam points; `points` may then be NaN for beams that hit nothing | no false points from rain or sun in the open sky |
| `velocity`, `turn_rate` | (3,) | the sensor's own motion, m/s and rad/s | no motion distortion |
| `velocities` | (n, 3) | how fast each surface itself moves over the ground, m/s, for other cars | everything stands still |
| `ring` | (n,) | number of the laser | taken from the scan pattern |
| `speed` | (n,) | m/s away from the sensor, for a 4D LiDAR | taken from the motion |
| `behind` | `Surfaces` | what the beams reach through glass or in a mirror ([see below](#glass-mirrors-and-second-returns)) | no mirror images |
| `previous` | the last result | lets `burst` go on from one scan to the next | each scan is lost on its own |

Use the same `seed` for every scan of a run: the sensor stays the same and the noise is new each
time. For data from CARLA, see [the example converter](../examples/sim_converter/README.md).

**If your simulator doesn't give the incidence**, work it out from the points: `incidence=estimate_incidence(points)`.
It takes the points beside each one as its surface. In a made-up street with 16, 32 and 64 lasers, at least nine in ten
angles were right within 0.1 degrees, and beyond 30 m the LiDAR lost 31 to 36 % of the points, against 34 to 37 %
with the true angles. Without any angle it lost none.

**If your cloud has other lasers than the model**, several of them would share one laser and its offset, and a warning says so. Give the
LiDAR yours, and keep all of its errors:

```python
from dataclasses import replace
import numpy as np
from noisyboi import Rings, load

mine = Rings(elevations=np.radians(np.linspace(-30, 10, 64)), firing_time=50e-6)
lidar = replace(load("hdl_32e"), pattern=mine)
```

**Leave out points on your own vehicle**, or give them your own `velocity` in `velocities`. They move along with the sensor, so
the scan doesn't distort them.

## Scan patterns

A Velodyne draws even rings that repeat in every turn. A Unitree L2 draws arcs over the top, in new
places every turn, so its cloud starts as a loose fan and fills in over a few seconds. To get this
look, use the beams of the sensor:

```python
beams = lidar.beams(t, duration=0.1)  # directions and times; by default, one scan

# Best: cast these rays, with NaN where they hit nothing.
points = my_simulator.cast(beams.directions)
# Or pick them out of a dense clean cloud, seen from the sensor.
points, row = beams.sample(dense_cloud)

scan = lidar.apply(beams.t, points, directions=beams.directions, ring=beams.ring, seed=1)
```

`row` says which point of the dense cloud each beam found, for looking up labels, and is -1 for
none. Make that cloud denser than the sensor's own, as the beams can only find points that exist.
If you pass your own points without this, they keep the pattern of your simulator.

| `pattern` in the file | Look | Used by |
|---|---|---|
| `Rings` | Even rings, one for each laser | `hdl_32e`, `vlp_16`, `utm_30lx` |
| `Mirror` | Arcs through the zenith that fill in over time | `unitree_l2` |
| `Grid` | Rows and columns facing forward | `hfl110`, `aeries_i` |

For another pattern, write a subclass of `Pattern` and pass it to `load`, like your own physics.

## Glass, mirrors and second returns

A beam can reach something through a window, or by way of a mirror, a puddle or polished metal. The
sensor then shows a point behind the glass or the mirror. Describe these with `Surfaces`: the whole
distance the light travels, and the share of it that gets there and back.

| Helper | Use |
|---|---|
| `glass(incidence)`, `water(incidence)` | how much light the surface sends back, mirrors and lets through |
| `mirror_images(points, normals, mirrored, cloud)` | finds the images in flat mirrors, from a clean cloud |
| `bounce(points, normals)` | directions after the mirror, to cast in your simulator; use this for curved surfaces such as car bodies |

```python
from noisyboi import Surfaces, glass, mirror_images

pane = glass(incidence)
room = Surfaces(distance_without_the_pane, pane.through**2, reflectivity_there)
images = mirror_images(points, normals, pane.mirrored, cloud)
scan = lidar.apply(t, points, reflectivity=pane.reflectivity, behind=[room, images])
```

For polished metal, use a `mirrored` share of about 0.6 to 0.9 yourself, and for a mirror 0.9.
`examples/glass.py` shows a whole room. The limits: you say which points are glass or mirrors,
light bounces once, and `mirror_images` only finds objects that are in your cloud.

Each beam reports its strongest return. With `returns: 2` in the file, or
`replace(lidar, returns=2)` from `dataclasses`, `scan.second` holds the second strongest, in the same
rows and with NaN where there is none. It comes from glass, mirrors, rain, fog or the edges of
objects. `hit` is only True for the surface in `points`, in both.

## Errors

The model works out how strong each return is, from distance, reflectivity, angle and weather. Weak returns are
missed, get noisier, or lose against a stronger one from rain or fog. "Needs `Environment`" means
that an error only shows up once you describe the [surroundings](surroundings.md#lidar). The default is a clear, dry
night. A file can also use `ScaleFactor`, which is [described for the IMU](imu.md#scalefactor).

| Where it comes from | Errors |
|---|---|
| The sensor itself (`intrinsic`) | [Detection](#detection), [Bias](#bias), [LaserOffset](#laseroffset), [LaserDrift](#laserdrift), [EchoNoise](#echonoise), [StrengthBias](#strengthbias), [FrameMisalignment](#framemisalignment) |
| Its surroundings (`environment`) | [LaserPower](#laserpower), [WetSurfaces](#wetsurfaces), [WindowDirt](#windowdirt), [Rain](#rain), [Snow](#snow), [Fog](#fog), [Dust](#dust), [Blooming](#blooming), [SplitBeams](#splitbeams), [SunGlare](#sunglare), [Interference](#interference), [EdgePoints](#edgepoints), [SlantError](#slanterror), [TemperatureBias](#temperaturebias), [WarmUp](#warmup), [Shake](#shake) |
| Its electronics and program (`system`) | [RangeLimits](#rangelimits), [Quantization](#quantization), [Saturation](#saturation), [MotionDistortion](#motiondistortion) |

Below, gray is clean data, blue is the same data with only this one error, and orange marks false points. Some
pictures enlarge the error to make it visible, and then say so.

### LaserPower

The laser gets weaker as it heats up, so far and dark things disappear first. It needs `Environment`: set
`temperature`.

![LaserPower: clean data, and the same with this error](images/lidar/LaserPower.webp)

```yaml
# hdl_32e, echo
- LaserPower: {coefficient: 0.002 1/degC}
```

- `coefficient`: the light lost per degree.
- `reference` (25 °C): the temperature at which the sensor was rated.

### WetSurfaces

Water makes surfaces darker. Puddles act like mirrors: the beam glances off and never comes back, which
leaves holes in the road. It needs `Environment`: set `wetness`. Rain doesn't set it for you.

![WetSurfaces: clean data, and the same with this error](images/lidar/WetSurfaces.webp)

```yaml
# hdl_32e, echo
- WetSurfaces: {loss: 30 %, puddles: 20 %}
```

- `loss`: the share of the return lost on a soaked surface.
- `puddles`: the share of the soaked ground that is under water. This needs `incidence`, to know what is
  ground.
- `puddle_loss` (0.95): the share of the light that a puddle takes.
- `glancing` (60 degrees): surfaces that the beam hits at a larger angle count as ground.
- `puddle_size` (0.7 and 3 m): the distance between puddles, from the smallest to the largest.

### WindowDirt

Dirt, drops or ice on the sensor's window block part of the light. Whole sectors see less far, or nothing. It
needs `Environment`: set `window_dirt`.

![WindowDirt: clean data, and the same with this error](images/lidar/WindowDirt.webp)

```yaml
# hdl_32e, echo
- WindowDirt: {patchiness: 0.5}
```

- `patchiness`: how much it differs between directions. 0 is an even film.
- `patches` (8): the most patches there are around the window.

### Rain

Drops take some light away, which shortens the range. A few beams hit a drop close by and return a point in
mid-air. It needs `Environment`: set `rain`.

![Rain: clean data, and the same with this error](images/lidar/Rain.webp)

```yaml
# hdl_32e, echo
- Rain:
    {loss: 1.076, loss_power: 0.67, chance: 0.15 %, rate: 50, nearest: 0.5 m, spread: 5.8 m,
     fall_speed: 6 m/s}
```

- `loss`, `loss_power`: the light lost, `loss * rain ** loss_power` in dB for each km each way.
- `chance`, `rate`: a beam with nothing in its way finds a drop with this chance at this many mm/h.
- `nearest`, `spread`: where these false points begin, and how much further they are on average.
- `tail` (1): how strong they get, and so how far away they still appear. Larger gives more far ones.
- `fall_speed`: how fast drops fall, for a LiDAR that measures speed.

### Snow

Flakes do the same as drops, but return far more light. Snowfall fills the space around the sensor with
false points. It needs `Environment`: set `snow`, in mm/h of melted water.

![Snow: clean data, and the same with this error](images/lidar/Snow.webp)

```yaml
# hdl_32e, echo
- Snow:
    {loss: 5.55, loss_power: 1.38, chance: 0.5 %, rate: 1, nearest: 0.5 m, spread: 3.5 m,
     fall_speed: 1 m/s}
```

- `loss`, `loss_power`, `chance`, `rate`, `nearest`, `spread`, `tail`, `fall_speed`: as for `Rain`, for dry
  snow.
- `wet_loss` (3.88 dB/km), `wet_loss_power` (0.72): the light lost in snow that melts as it falls. Set
  `snow_wetness` in `Environment` to move between the two.

### Fog

Fog takes light away on the way there and back, so the range shrinks. It also glows in the beam near the sensor, and
thick fog shows up as a cloud of points close around it. It needs `Environment`: set `fog_visibility`.

![Fog: clean data, and the same with this error](images/lidar/Fog.webp)

```yaml
# hdl_32e, echo
- Fog:
    {backscatter: 0.046, pulse: 0.9 m, sees_from: 0.5 m, sees_fully: 10 m,
     kept: 2 %, patchiness: 1}
```

- `backscatter`: how much light the fog sends back.
- `pulse`: half the length of the light pulse. A longer one lights up more fog at once.
- `sees_from`, `sees_fully`: the distance at which the receiver starts to see its own beam, and at which it
  sees all of it.
- `kept`: the share of this glow that counts, as sensors tone down close returns.
- `patchiness`: how much it differs from beam to beam.
- `scatter` (0.2): how much the distance of these points varies, as a fraction.

### Dust

Dust and smoke act like fog. Think of driving behind another vehicle on a dirt road. It needs `Environment`: set
`dust_visibility`.

![Dust: clean data, and the same with this error](images/lidar/Dust.webp)

```yaml
# hdl_32e, echo
- Dust:
    {backscatter: 0.046, pulse: 0.9 m, sees_from: 0.5 m, sees_fully: 10 m,
     kept: 2 %, patchiness: 1}
```

- `backscatter`, `pulse`, `sees_from`, `sees_fully`, `kept`, `patchiness`, `scatter`: as for `Fog`.

### Blooming

A traffic sign sends back so much light that some spills into the beams beside it. The sign gets a halo of
points in mid-air. It needs the true `reflectivity` of signs, which is far above that of a white wall:

| New white sheeting | `reflectivity` |
|---|---|
| Type I, the simplest | 220 |
| Type III, common on roads | 790 |
| Type XI, with prisms | 1800 |

These are π times the least that [ASTM D4956](https://highways.dot.gov/safety/local-rural/maintenance-signs-and-sign-supports/iii-sign-materials)
allows, in cd/lx/m². Yellow has about three quarters of it, and red and green a tenth to a fifth. The halo needs a beam that
passes within `angle` of the sign. If the beams of your cloud are further apart, there is none, as on a real LiDAR.

![Blooming: clean data, and the same with this error](images/lidar/Blooming.webp)

```yaml
# hdl_32e, echo
- Blooming: {leak: 0.05 %, angle: 0.3 deg}
```

- `leak`: the share of the light that reaches the nearest beams.
- `angle`: how far to the side it reaches.
- `above` (1): only surfaces with a higher reflectivity do this.

### Detection

The sensor ignores returns that are too weak. Far, dark or slanted surfaces are therefore missing. This
is what limits the range.

![Detection: clean data, and the same with this error](images/lidar/Detection.webp)

```yaml
# hdl_32e, echo
- Detection: {spread: 10 %, sunlight: 10 %}
```

- `spread`: how much the limit varies from flash to flash. Points near the limit flicker.
- `sunlight`: how much higher the limit is in full sun.
- `lasers`: how much it differs between the lasers. Some then see less far than others.

### SplitBeams

A beam is a few millimetres wide and gets wider. At the edge of an object one part hits the object and
the rest the background, which gives two returns. It only matters with `returns: 2`.

![SplitBeams: clean data, and the same with this error](images/lidar/SplitBeams.webp)

```yaml
# hdl_32e, echo
- SplitBeams: {beam: 3 mrad, merge: 1 m}
```

- `beam`: the angle by which the beam widens.
- `merge`: closer together than this, the two aren't told apart. `EdgePoints` covers that case.
- `neighbors` (2 degrees): how far apart two beams may be to be compared, when looking for edges.

### SunGlare

Beams that point at the sun receive its light, and some take it for a return. This gives points at random
distances in that direction. It needs `Environment`: set `sunlight` and `sun_direction`.

![SunGlare: clean data, and the same with this error](images/lidar/SunGlare.webp)

```yaml
# hdl_32e, echo
- SunGlare: {angle: 3 deg, threshold: 0.2, chance: 5 %, reach: 100 m}
```

- `angle`: how close to the sun a beam must point.
- `threshold`: how bright the sun must be, where 1 is full midday sun.
- `chance`: the share of these beams that give a false point.
- `reach`: the largest false distance.
- `tail` (1): how strong these points get, as for `Rain`.

### Interference

Another LiDAR's flash looks just like your own. A few points then have random distances. It needs
`Environment`: set `other_lidars`.

![Interference: clean data, and the same with this error](images/lidar/Interference.webp)

```yaml
# hdl_32e, echo
- Interference: {chance: 0.01 %, reach: 100 m}
```

- `chance`: the share of points affected by each other LiDAR.
- `reach`: the largest false distance.
- `tail` (1): how strong these points get, as for `Rain`.

### EdgePoints

If the object and the background are close together, the sensor mixes the two returns. It then reports a point
in the empty space between them. Edges seem to have a trail of points behind them.

![EdgePoints: clean data, and the same with this error](images/lidar/EdgePoints.webp)

```yaml
# hdl_32e, range
- EdgePoints: {beam: 3 mrad, merge: 1 m}
```

- `beam`: the angle by which the beam widens.
- `merge`: only objects closer to the background than this are mixed with it.
- `least` (5 cm): smaller steps don't count as edges.
- `neighbors` (2 degrees): how far apart two beams may be to be compared.

### SlantError

A beam that hits a road or wall at a steep slant lights up a long patch, so its distance is less certain and
reads a little short. It needs `incidence`.

![SlantError: clean data, and the same with this error](images/lidar/SlantError.webp)

```yaml
# hdl_32e, range
- SlantError: {beam: 1.2 mrad, bias: 5 %, noise: 5 %}
```

- `beam`: the angle by which the beam widens.
- `bias`, `noise`: how much too short it reads and how much it varies, as a share of the patch.
- `limit` (1 m): the patch never counts as longer than this.

### Bias

All distances are off by the same amount.

![Bias: clean data, and the same with this error](images/lidar/Bias.webp)

```yaml
# hdl_32e, range
- Bias: {offset: {sigma: 5 mm}}
```

- `offset`: how much.

### LaserOffset

Each laser has a small error of its own, left over from the factory. A flat wall looks as if some rings stood in
front of the others.

![LaserOffset: clean data, and the same with this error](images/lidar/LaserOffset.webp)

```yaml
# hdl_32e, range
- LaserOffset: {sigma: 4 mm}
```

- `sigma`: the typical size. Under `angles` it is a pair, sideways and up.

### LaserDrift

The error of each laser also wanders slowly, over minutes.

![LaserDrift: clean data, and the same with this error](images/lidar/LaserDrift.webp)

```yaml
# hdl_32e, range
- LaserDrift: {sigma: 3 mm, period: 10 min}
```

- `sigma`: the typical size.
- `period`: about how long it takes to come back.

### TemperatureBias

Distances shift as the sensor gets warmer or colder. It needs `Environment`: set `temperature`.

![TemperatureBias: clean data, and the same with this error](images/lidar/TemperatureBias.webp)

```yaml
# hdl_32e, range
- TemperatureBias: {coefficient: {sigma: 0.2 mm/degC}}
```

- `coefficient`: the shift per degree.
- `reference` (25 °C): the temperature at which it is zero.

### WarmUp

After switching on, distances drift until the sensor is warm. It is switched on at `t = 0`, so start your scans at
a larger `t` for one that is already warm.

![WarmUp: clean data, and the same with this error](images/lidar/WarmUp.webp)

```yaml
# hdl_32e, range
- WarmUp: {offset: 14 mm, time_constant: 10 min}
```

- `offset`: the error at the start.
- `time_constant`: how fast it fades. After this time 37 % is left.

### EchoNoise

Each distance varies at random by a centimetre or two, so flat walls look a little thick. Weak returns, from
dark or far surfaces, vary more.

![EchoNoise: clean data, and the same with this error](images/lidar/EchoNoise.webp)

```yaml
# hdl_32e, range
- EchoNoise: {sigma: 2.5 mm, weak: 2 cm, sunlit: 0.8 mm}
```

- `sigma`: the noise of a strong return.
- `weak`: added to that for a return that is barely detected.
- `sunlit`: added in full sun.
- `share`, `weak_share` (0): the same as `sigma` and `weak`, as fractions of the value. `intensity` uses these.

### RangeLimits

The sensor reports nothing that is too close or too far away.

![RangeLimits: clean data, and the same with this error](images/lidar/RangeLimits.webp)

```yaml
# hdl_32e, range
- RangeLimits: {nearest: 1 m, furthest: 100 m}
```

- `nearest`, `furthest`: the limits.

### Quantization

Distances come in whole steps, so a slanted wall looks like tiny stairs.

![Quantization: clean data, and the same with this error](images/lidar/Quantization.webp)

```yaml
# hdl_32e, range
- Quantization: {step: 2 mm}
```

- `step`: the size of a step.

### StrengthBias

A strong return seems to arrive earlier than a weak one, so bright surfaces read a little closer than dark ones. White
markings then float above the road.

![StrengthBias: clean data, and the same with this error](images/lidar/StrengthBias.webp)

```yaml
# hdl_32e, range
- StrengthBias: {slope: 2 mm}
```

- `slope`: how much closer, for each tenfold increase in strength.

### Saturation

A LiDAR that measures speed has a fastest speed it can report. Faster things are cut off there.

![Saturation: clean data, and the same with this error](images/lidar/Saturation.webp)

```yaml
# aeries_i, speed
- Saturation: {limit: 100 m/s}
```

- `limit`: the largest speed, in both directions.

### MotionDistortion

A scan takes about a tenth of a second. At 20 m/s the sensor moves 2 m in that time, but it reports all points as if it had
stood still, so the scene is bent and torn where the scan begins and ends. It needs `velocity` or `turn_rate`,
and the time of each point. With `velocities`, other cars are stretched or squeezed by their own motion, too.

![MotionDistortion: clean data, and the same with this error](images/lidar/MotionDistortion.webp)

```yaml
# hdl_32e, points
- MotionDistortion
```

It has no settings of its own. Take it out of the file if your program or simulator already deals with
this.

### Shake

Motors and the road shake the sensor, so rings turn into wavy lines. Far points move most. It needs
`Environment`: set `angular_vibration`, or use `vehicles.car` or `vehicles.drone`.

![Shake: clean data, and the same with this error](images/lidar/Shake.webp)

```yaml
# hdl_32e, points
- Shake
```

It has no settings of its own.

### FrameMisalignment

The sensor is mounted slightly rotated. The whole scene tilts, by 17 cm at 100 m for 0.1 degrees.

![FrameMisalignment: clean data, and the same with this error](images/lidar/FrameMisalignment.webp)

```yaml
# hdl_32e, points
- FrameMisalignment: {angles: {sigma: 0.1 deg}}
```

- `angles`: the rotation about each axis.

The `transport` section adds the clock, the delay and lost packets, with the same settings as
[for the IMU](imu.md#transport). One packet holds the points of `packet_time`, about a millisecond, so a lost one
leaves a small gap. Without `packet_time`, as for `utm_30lx`, `hfl110` and `aeries_i`, it is a whole scan. For `burst`,
pass the last result as `previous` then.

## How close is it to a real sensor?

The model works out how strong each return is, from distance, reflectivity, angle and weather. Weak
returns are missed, get noisier, or lose against a stronger one from rain or fog. These
recordings and published measurements were compared with it:

- **Range noise of the HDL-32E: from a published test.** Two of them stood in front of flat walls
  at 2 to 10 m ([Xu and Schwertfeger](https://arxiv.org/abs/1912.01297)). Along a line on the wall a laser varied
  by 1.7 to 3.4 mm. The file gives 2.5 mm, and more on weak returns, which is assumed. The smallest range
  of 1 m and the steps of 2 mm are from the manual. No open recording of a still HDL-32E was found.
- **Intensity noise: measured on another LiDAR**, an Ouster OS1-64 standing still
  ([MOSEP](https://doi.org/10.5281/zenodo.19353314), CC BY 4.0). It varied by 2 % on the strongest returns and by
  27 % on the weakest. All files use this.
- **Wet road: partly checked** with an Ouster OS1-64
  ([MOSEP](https://doi.org/10.5281/zenodo.19353314)) in artificial rain. The road ahead lost about
  half of its points at 5 to 10 m, and most of the others got only about 10 % weaker. Walls and
  objects ahead lost 2 to 5 %. The model puts 20 % of the ground under `puddles` that hide it, the
  share that lost even bright spots, and needs the `incidence` to know what is ground.
- **Window dirt: measured** on an Ouster OS1-64 behind a dirty cover
  ([recordings](https://doi.org/10.5281/zenodo.6780361)). A target at 8.6 m came back with about
  30 % of its strength through water, 25 to 77 % through oil, 3 to 17 % through wet soil and none
  through dew. The values for `window_dirt` above follow from this. The dirt itself gave no points.
- **Smoke: checked** on a Hesai XT32 carried into it
  ([recordings](https://doi.org/10.5281/zenodo.15173055)). Where visibility was about 13 to 24 m, 7
  to 21 % of the beams returned from the smoke, 0.7 to 1.3 m away. `Dust` and `Fog` stay within this
  for that sensor. Visibility was worked out from how fast the returns fade. In the thickest smoke up
  to 55 % returned, and the model stays below that.
- **Fog: partly checked.** In a fog chamber ([Jokela et al.](https://www.mdpi.com/2076-3417/9/11/2341)),
  a VLP-16 saw white boards at 10, 15 and 20 m again from a visibility of 15, 25 and 30 m. The model
  gives about 15, 20 and 30 m. A dark board at 10 m came back at 30 m, and at about 25 m in the model.
  One at 15 m came back at 30 m, but only at about 55 m in the model. Outdoors, a VLP-16 got almost no
  points from fog itself, as in the model. An Ouster gets them only 0.2 to 0.5 m away ([outdoor
  study](https://pmc.ncbi.nlm.nih.gov/articles/PMC9315550/)), closer than here.
- **How far the VLP-16 sees: measured on one unit** under a drone
  ([recordings](https://doi.org/10.5281/zenodo.14796964), CC BY 4.0). At 100 m its typical laser needed
  a surface of 43 % reflectivity, but the best needed 20 % and the weakest 81 %. Each laser kept its
  limit from one flight to the next, and a flight kept aside gave 47 %. The file gives 40 %, and spreads
  the lasers alike.
- **Edges: partly checked.** In the dry MOSEP scans, 21 to 28 % of the beams beside a step of 1 to
  5 m had a second return. The rule used in `SplitBeams` and `EdgePoints` gives 19 % for its beam.
- **Range and speed noise of the Aeva: checked on the next model**, an Aeries II on a parked car
  ([Boreas Road Trip](https://arxiv.org/abs/2602.16870), 2 minutes). Speed varied by 4 cm/s near
  11 m and 11 cm/s near 90 m, and range by about 2 and 8 cm. `aeries_i` stays just below this. The
  real speeds were also up to 0.3 m/s off at the edges of the view, which isn't modelled.
- **Range noise of the Unitree L2: checked on its predecessor**, an L1 facing a wall
  ([recordings](https://doi.org/10.5281/zenodo.24452553)). It
  varied by 8 to 10 mm at 2 to 5 m and 15 mm at 1 m. The file gives 8 mm.
- **Range noise of the UTM-30LX: partly checked** on the base laser of a PR2 robot, most likely
  this model, standing still for 5 s
  ([recordings](https://google-cartographer-ros.readthedocs.io/en/latest/data.html)). It varied by
  5 mm at 1 to 2 m and 7 mm at 2 to 4 m, in steps of 1 mm. The file gives 5 mm in the same steps.
- **Scan pattern of the Unitree L2: from its manual and
  [software](https://github.com/unitreerobotics/unilidar_sdk2).** Which way it turns is assumed.
- **Rain: partly checked.** For a VLP-16 in natural weather
  ([outdoor study](https://pmc.ncbi.nlm.nih.gov/articles/PMC9315550/)), at most about 0.15 % of
  free beams returned from drops, on the median, and 95 % of those within 18 m. `Rain` is set to
  this. The Ouster above gave a similar 0.1 %, in artificial rain. The VLP-16 also
  lost boards of 50 % reflectivity at 50 to 66 m in about 50 mm/h. The model
  loses most of their points too, but only with wet boards and a `window_dirt` of 0.4 for drops.
- **Snow: partly checked.** The same boards stayed visible at 0.4 mm/h, as they do in the model.
  False points differ a lot. In a Canadian winter
  ([CADC](https://arxiv.org/abs/2001.10117)), a VLP-32C got 25 to 1,500 a scan within 4 m, and a
  VLS-128 in heavy snow ([Boreas](https://arxiv.org/abs/2203.10168)) got thousands. How much snow
  fell was not measured in either.
- **Warm-up: measured on an HDL-32E.** It read 14 mm less after 30 minutes
  ([study](https://www.mdpi.com/2072-4292/14/17/4220/html)). How fast it fades is
  assumed.
- **Offsets of each laser: measured on an HDL-32E**
  ([Chan et al.](https://isprs-annals.copernicus.org/articles/II-5-W2/61/2013/)), up to 8 to 15 mm
  and 0.14 degrees.

- **Slanted road: the shape was checked**, on eight dry scans of a VLS-128
  ([Boreas](https://arxiv.org/abs/2203.10168), CC BY 4.0). On six of them the road read about 26 % as bright as a white
  surface where the cosine of the incidence was 0.28, and 4 to 9 % where it was about 0.11. So it fades with the cosine, as in the model, or
  a little faster. The other two roads were darker and showed no clear trend. Divided by the cosine, the six give
  a `reflectivity` of 0.4 to 0.9, more than the 0.3 used when you pass none.

**Not settled by any public recording we found:** errors in the distance of slanted surfaces, reflective signs, interference,
how strong the sun's false points are, dust in the air other than smoke, and the reflectivity behind
each datasheet's range. Their formulas are standard, but their sizes are assumed. Glass and water
follow the laws of optics, not a recording. The `hfl110` file is almost entirely assumed. So are
most other errors of `aeries_i` and `unitree_l2`. The L2's range (15 m at 10 % reflectivity, 30 m
at 90 %), point rate and scan pattern follow its manual and software.

### Assumed values for LiDAR

These are marked `assumed` in the files, and set a little **below** the error to expect, so the
noise is more likely too small than too large. If you have a recording from the last column, please
open an issue. Values are for `hdl_32e` unless another file is named.

| Error | Value | Where it comes from | What would settle it |
|---|---|---|---|
| `rated_reflectivity` | 20 % at 100 m; 50 % for hfl110 and aeries_i. Measured for vlp_16 | Datasheets give a range but no reflectivity | Boards of known reflectivity at several distances |
| `Detection` | 10 % spread, 10 % loss in sun; 20 % for hfl110. The spread is measured for vlp_16 | A guess. The outdoor study saw no effect of daylight | Same, by day and by night |
| Scan pattern | aeries_i: 64 rows of 600 | Guesses | Raw points of one scan |
| `EchoNoise` of range | 2 cm on weak returns, also for vlp_16 and unitree_l2; 1 to 4 cm for hfl110 | [7 mm around a flat wall](https://arxiv.org/abs/1912.01297), including laser offsets. VLP-16: [5 to 12 mm](https://isprs-archives.copernicus.org/articles/XL-3-W4/55/2016/) | Still scene, with near and far surfaces |
| `Bias`, `StrengthBias` | 5 mm; 2 mm for ten times the strength; larger in other files | Datasheet accuracy: 2 cm | Surveyed boards, black and white |
| `LaserOffset` | up and down 0.02 degrees; 6 mm for vlp_16 | Half of the sideways one; [VLP-16: up to 19 mm](https://www.unibw.de/lrt9/lrt-9.2/preprints/d6-sanchez.pdf) | Room with flat walls, from several places |
| `LaserDrift` | 3 mm over 10 minutes; 5 mm for vlp_16 | HDL-32E: some lasers moved over 50 mm in 2.5 hours. VLP-16: within 20 mm | Still scene for 3 hours or more |
| `TemperatureBias`, `LaserPower` | 0.2 mm/°C, 0.2 %/°C | VLP-16: under 15 mm over 0 to 40 °C; the power is a guess | Still scene in an oven or outdoors, day and night |
| `WarmUp` | 2 mm for vlp_16, 5 mm for the other files | None was noticed on a VLP-16 | Still scene from a cold start |
| `Snow` returns | 0.5 % of free beams at 1 mm/h; 0.2 % for the other files | A guess, well below the Canadian scans; the outdoor study saw 100-fold differences between days | Snowfall with a gauge next to the LiDAR |
| `Fog`, `Dust` | 2 % of the glow counts, from 0.5 m on, varying 2.7-fold between beams | Fitted to the smoke recording, on the low side; [backscatter of 0.046/visibility](https://ars.copernicus.org/articles/9/49/2011/). Fog and other sensors use the same values | Fog chamber, or driving behind a dusty vehicle, with visibility measured |
| `SunGlare` | 5 % of beams within 3 degrees | It starts at 20,000 lux on a VLP-16; the angle is from another sensor; the share is a guess | Scans with a low sun in view |
| `WetSurfaces` | 30 % loss; puddles on 20 % of the ground | The study with boards above needs such a loss, the wet road less; puddles depend on the road | The same road, dry and wet, with an HDL-32E or VLP-16 |
| `WindowDirt` patches | 50 % | A guess; the recordings cover only a few degrees | Full scans through a dirty window |
| `Interference` | 0.01 % of points for each LiDAR | A VLP-32C 2 m away changed about 0.1 % of an Ouster's points, but [the authors](https://wrap.warwick.ac.uk/id/eprint/170120/) couldn't rule out other causes | Two LiDARs of the same kind facing each other |
| `Blooming` | 0.05 % within 0.3 degrees; 2 for the HFL110, whose pixels are 0.94 apart; 0.5 for the other files that aren't Velodynes | No halo showed around bright signs in Boreas scans of a VLS-128, but other makes can [bloom by degrees](https://arxiv.org/abs/2512.05932) | Scans of a reflective sign from several distances |
| `glass` | dust of 2 % reflectivity, and a flash within 2 degrees of head-on | A guess | Scans of clean and dusty windows at several angles |
| `SlantError` | 5 % of the distances that the beam covers | Three sensors [read up to 20 cm wrong](https://arxiv.org/abs/1810.01619) at steep angles | A board turned in steps |
| `EdgePoints` | beam of the datasheet; closer than 1 m | The manual separates returns 1 m apart | Scans of a board in front of a wall |
| Noise of `angles` | up 0.002 degrees, 0.01 to 0.02 sideways | A guess | Still scene |
| Noise of `intensity` | 2 % of the value, and 20 % more on the weakest returns | The Ouster above, which counts single photons; others may be less noisy | Still scene, for this LiDAR |
| `Bias` of speed | aeries_i: 2 cm/s | An Aeries II read 3 cm/s too low, but that is one unit | Still scenes with several units |
| `FrameMisalignment` | 0.1 degrees | Mounting by hand | Your own calibration |
| Clock, delay, lost packets | 1 ms, 10 ppm, 1 to 5 ms, 0.1 % | Guesses, like those for the IMU | A log of your own system |

### Left out of the LiDAR

- **Light that bounces more than once**, such as between two mirrors.
- **Deliberate attacks** with lasers. Use your own physics for these.
- **The small offsets between the lasers** and the centre of the unit, up to about 1 cm on a VLP-16.
