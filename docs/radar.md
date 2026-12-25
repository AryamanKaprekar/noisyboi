# Radar

A radar sends radio waves and listens for what comes back. It sees through rain, fog and dust far
better than a LiDAR, and measures speed directly. In return it is coarse: a car is a handful of
detections, and some detections are of things that aren't there.

```python
from noisyboi import Environment, Wall, box_echoes, load

radar = load("ars408")
echoes = box_echoes(centers, sizes, yaws, ["car", "pedestrian"], velocities)
rail = Wall(start=(0, 5), end=(150, 5))  # mirrors other objects, which makes ghosts
scan = radar.apply(
    t,
    echoes.points,
    rcs=echoes.rcs,
    velocities=echoes.velocities,
    velocity=[10, 0, 0],
    walls=[rail],
    env=Environment(rain=10),
    seed=1,
)
scan.points.values, scan.speed.values, scan.rcs.values
scan.cause  # "object", "ghost", "clutter", "noise", "rain", "snow" or "interference"
```

The radar decides which objects it sees, so the rows are new ones, and `source` says where each came from.
`examples/radar.py` shows a drive.

| Word | Meaning |
|---|---|
| Radar cross-section (`rcs`) | How big an object looks to the radar, in dBsm: 0 is like 1 m², 10 like 10 m², -10 like 0.1 m². It depends on shape and metal more than on size |
| Resolution | How far apart two objects must be, in distance, direction or speed, to give two detections. Closer ones merge into one |
| Speed | Only the part towards or away from the radar. Something that crosses your path reads about zero |
| Flicker | Waves from the parts of an object add up or cancel, so its strength jumps as it moves by millimetres. When nothing moves, it is steady |
| Ghost | A false object, from waves that took a detour: by way of a wall, your own vehicle or the road |
| Clutter | Detections of the ground, rain or nothing at all |

Radars are also sold as short, medium or long range. That isn't a setting here, as it follows from

## Models

| File | Sensor | Kind |
|---|---|---|
| `ars408` | Continental ARS408-21, a common radar for cars and the one in nuScenes; start with this one | 3D, fixed |
| `frgen21` | ZF FRGen21, an imaging radar for cars | 4D, fixed |
| `iwr6843` | Texas Instruments IWR6843, a small radar for drones and robots | 4D, fixed |
| `cir304` | Navtech CIR304-H, a spinning radar | 2D, rotating |

## Kinds of radar

| Setting | Choices |
|---|---|
| `dimensions` | `2`: distance and direction. `3`: speed as well, like most car radars. `4`: speed and height, called 4D or imaging radar |
| `scan` | `fixed`: looks one way. `rotating`: spins, and needs a `rotation_rate` |

Two more settings follow the program that runs on the radar. `merge_neighbours: false` reports every
cell that an echo fills, so an object gives many detections. `sees_still: false` leaves out all that
neither comes closer nor moves away. On the IWR6843 both are options of
[its software](https://dr-download-cdn.ti.com/software-development/software-development-kit-sdk/MD-PIrUeCYr3X/03.06.00.00-LTS/mmwave_sdk_user_guide.pdf).
`load("iwr6843")` uses neither, because a hovering drone would lose sight of the ground. Use
`load("iwr6843", vehicle="fixed")` for one on a wall or tripod that watches what moves.

How far and how wide a radar sees is set by `reach`, `rated_range`, `view` and `beam_height`. The `ars408` is two in one: wide nearby, narrow and far ahead.

A spinning radar gives an image in reality, and most programs first pick the bright spots out of it.
`cir304` gives those spots, not the image.

The sections of the file are `echo` (what comes back, before the radar makes detections of it),
`range`, `angles`, `speed`, `rcs` and `points`.

## Input

Pass one scan at a time. Axes are forward, left and up from the radar:

| Input | Shape | Meaning | If you leave it out |
|---|---|---|---|
| `t` | one number | seconds since the radar was switched on | required |
| `points` | (n, 3) | m, places that send waves back, moving or not | required |
| `rcs` | (n,) | how well each reflects, in dBsm ([see below](#describe-the-scene-to-a-radar)) | required |
| `velocities` | (n, 3) | m/s over the ground | everything stands still |
| `velocity`, `turn_rate` | (3,) | the radar's own motion, m/s and rad/s | it stands still |
| `walls` | list of `Wall` | guardrails and house fronts that act as mirrors | no ghosts by way of walls |
| `height` | one number | m, of the radar above the ground | no fading from waves that bounce off the road |
| `previous` | the last result | lets `burst` lose several scans in a row | scans are lost one by one |

## Describe the scene to a radar

| Helper | Use |
|---|---|
| `box_echoes(centers, sizes, yaws, kinds, velocities, ids)` | places on the sides of boxes around vehicles and people that face the radar. `kinds` are "car", "truck", "bus", "motorcycle", "bicycle", "pedestrian", "drone", or numbers in dBsm. Pass the same `ids` in every scan, so that each object stays the same |
| `surface_rcs(points, incidence, beam, surface)` | the `rcs` of each point of a clean LiDAR-like cloud, for roads, buildings, plants and metal |
| `Wall(start, end, mirrored)` | a flat upright mirror. The share of 0.3 is assumed |

Your simulator has to know where objects are and how they move. Leave out objects that are hidden
behind others. In CARLA, use the boxes of the vehicles and walkers, plus a semantic LiDAR for the
surroundings, and flip the sign of its y axis. Its own radar gives points without `rcs`, clutter or
ghosts.

## Errors

The model works out the strength of each echo from distance, `rcs`, direction and weather, and then decides
what the radar detects. "Needs `Environment`" means that an error only shows up once you describe the
[surroundings](surroundings.md#radar).

| Where it comes from | Errors |
|---|---|
| The sensor itself (`intrinsic`) | [Antenna](#antenna), [FalseAlarms](#falsealarms), [Bias](#bias), [EchoNoise](#echonoise), [DopplerShift](#dopplershift), [CoverBend](#coverbend), [AngleNoise](#anglenoise), [FrameMisalignment](#framemisalignment) |
| Its surroundings (`environment`) | [MirrorGhosts](#mirrorghosts), [DoubleBounce](#doublebounce), [Underbody](#underbody), [GroundBounce](#groundbounce), [PowerDrift](#powerdrift), [WetCover](#wetcover), [RainEcho](#rainecho), [SnowEcho](#snowecho), [FogLoss](#fogloss), [RadarInterference](#radarinterference), [RoadClutter](#roadclutter), [TemperatureBias](#temperaturebias), [Shake](#shake) |
| Its electronics and program (`system`) | [RangeLimits](#rangelimits), [Quantization](#quantization), [SpeedFolding](#speedfolding), [MotionDistortion](#motiondistortion) |

Below, gray is clean data, blue is the same data with only this one error, and orange marks detections of
things that aren't there. Some pictures enlarge the error to make it visible, and then say so.

### MirrorGhosts

Guardrails and house fronts are mirrors for radio waves. A car beside one appears again behind it, as in a mirror. It needs
`walls`, which tell the radar where these are.

![MirrorGhosts: clean data, and the same with this error](images/radar/MirrorGhosts.webp)

```yaml
# ars408, echo
- MirrorGhosts: {loss: 15 dB}
```

- `loss`: how much weaker the echo gets with each bounce.

### DoubleBounce

A strong echo bounces off your own vehicle, goes back to the object and returns once more. This gives a ghost in the same
direction, at twice the distance and twice the speed.

![DoubleBounce: clean data, and the same with this error](images/radar/DoubleBounce.webp)

```yaml
# ars408, echo
- DoubleBounce: {vehicle_rcs: 0 dBsm}
```

- `vehicle_rcs`: how well your own vehicle reflects.

### Underbody

Under a car, waves bounce between its floor and the road before they return. The car seems longer than it is.

![Underbody: clean data, and the same with this error](images/radar/Underbody.webp)

```yaml
# ars408, echo
- Underbody: {loss: 40 dB, extra: 1 m}
```

- `loss`: how much weaker these echoes are.
- `extra`: how far behind the car they appear, on average.
- `slowest` (1 m/s): only things that move faster than this count as vehicles.

### GroundBounce

Waves reach an object straight and by way of the road. The two add up or cancel, depending on the distance, so a
car that drives away fades out and comes back again. It needs `height`, that of the radar above the ground.

![GroundBounce: clean data, and the same with this error](images/radar/GroundBounce.webp)

```yaml
# ars408, echo
- GroundBounce: {mirrored: 0.3}
```

- `mirrored`: the share of the wave that the road reflects. A wet road reflects more.

### Antenna

The antenna looks straight ahead best. To the sides, objects must be bigger or closer to be seen.

![Antenna: clean data, and the same with this error](images/radar/Antenna.webp)

```yaml
# ars408, echo
- Antenna:
    {angles: [0 deg, 9 deg, 45 deg, 60 deg], loss: [0 dB, 16 dB, 16 dB, 28 dB], height: 20 deg}
```

- `angles`, `loss`: the loss at each angle to the side, for the way there and back. Beyond the last angle nothing is
  seen.
- `height`: how high the beam is. At its upper and lower edge half of the power is left.

### PowerDrift

Echoes get weaker as the radar heats up. It needs `Environment`: set `temperature`.

![PowerDrift: clean data, and the same with this error](images/radar/PowerDrift.webp)

```yaml
# ars408, echo
- PowerDrift: {coefficient: 0.02 dB/degC}
```

- `coefficient`: the loss per degree, there and back.
- `reference` (25 °C): the temperature at which the radar was rated.

### WetCover

A film of water on the cover or bumper in front of the radar takes far more power than the rain in the air. Half a
millimetre nearly blinds it. It needs `Environment`: set `cover_water`. Rain doesn't set it for you.

![WetCover: clean data, and the same with this error](images/radar/WetCover.webp)

```yaml
# ars408, echo
- WetCover: {thickness: [0 mm, 0.085 mm, 0.51 mm], loss: [0 dB, 5 dB, 16 dB]}
```

- `thickness`, `loss`: the loss each way for each thickness of the film.

### RainEcho

Rain weakens echoes a little, and heavy rain sends back echoes of its own that look like small objects
nearby. It needs `Environment`: set `rain`.

![RainEcho: clean data, and the same with this error](images/radar/RainEcho.webp)

```yaml
# ars408, echo
- RainEcho: {loss: 1.13, loss_power: 0.717, echo: 1.4e-5, echo_power: 1.5, leak: 0.1 %}
```

- `loss`, `loss_power`: the loss, `loss * rain ** loss_power` in dB for each km each way.
- `echo`, `echo_power`: how well each cubic metre of rain reflects, in m².
- `leak`: the share of the directions in which this passes for an object.
- `furthest` (100 m): the largest distance of such false detections.
- `faintest` (1.5): the weakest of them, where 1 is just detected.

### SnowEcho

Dry snow hardly bothers a radar. Wet snow weakens the echoes more than rain does. It needs `Environment`:
set `snow` and `snow_wetness`.

![SnowEcho: clean data, and the same with this error](images/radar/SnowEcho.webp)

```yaml
# ars408, echo
- SnowEcho: {loss: 0.3, loss_power: 1, echo: 1.4e-6, echo_power: 1, leak: 0.1 %}
```

- `loss`, `loss_power`, `echo`, `echo_power`, `leak`, `furthest`, `faintest`: as for `RainEcho`, for dry snow.
- `wet_loss` (2.3 dB/km), `wet_loss_power` (0.717): the loss in snow that melts as it falls.

### FogLoss

Fog weakens echoes very slightly. A radar keeps seeing where a camera and a LiDAR are blind. It needs
`Environment`: set `fog_visibility`.

![FogLoss: clean data, and the same with this error](images/radar/FogLoss.webp)

```yaml
# ars408, echo
- FogLoss: {loss: 1}
```

- `loss`: in dB for each km each way, with 1 g of water in each m³ of air.
- `one_gram` (24 m), `water_power` (1.54): the visibility at which fog holds that much water, and how fast the water grows
  as the view gets shorter. For fog over the sea, use 54.5 m and 1.43.

### RadarInterference

Other radars send on the same frequencies. They raise the noise, so weak objects disappear, and now and then
they give a false detection. It needs `Environment`: set `other_radars`.

![RadarInterference: clean data, and the same with this error](images/radar/RadarInterference.webp)

```yaml
# ars408, echo
- RadarInterference: {rise: 5 %, ghosts: 0.02, speeds: [-50 m/s, 50 m/s]}
```

- `rise`: how much each of them raises the noise.
- `ghosts`: false detections per scan for each of them.
- `speeds`: the range in which their false speeds lie.
- `faintest` (1.5): the weakest of them, where 1 is just detected.

### RoadClutter

Drain covers, joints in the road and cans all give echoes. No simulator has these, so this adds some. They stand
still.

![RoadClutter: clean data, and the same with this error](images/radar/RoadClutter.webp)

```yaml
# ars408, echo
- RoadClutter: {count: 2, reach: 60 m, rcs: -5 dBsm}
```

- `count`: how many there are in each scan, on average.
- `reach`: how far away the furthest is.
- `rcs`, `rcs_spread` (8 dB): how strong they typically are, and how much that varies.
- `faintest` (1.5): the weakest of them, where 1 is just detected.

### FalseAlarms

Noise alone is sometimes strong enough to count as a detection. It is anywhere, with any speed, and gone in the
next scan.

![FalseAlarms: clean data, and the same with this error](images/radar/FalseAlarms.webp)

```yaml
# ars408, echo
- FalseAlarms: {count: 0.5, speeds: [-50 m/s, 50 m/s]}
```

- `count`: how many there are in each scan, on average.
- `speeds`: the range in which their speeds lie.
- `rcs`, `rcs_spread` (8 dB): how strong they typically look, and how much that varies. Without `rcs` they are just
  above the threshold.
- `faintest` (1.5): the weakest of them, where 1 is just detected.

### Bias

All distances are off by the same amount. `speed` and `rcs` have such an error too.

![Bias: clean data, and the same with this error](images/radar/Bias.webp)

```yaml
# ars408, range
- Bias: {offset: {sigma: 3 cm}}
```

- `offset`: how much.

### TemperatureBias

Distances shift as the radar gets warmer or colder. It needs `Environment`: set `temperature`.

![TemperatureBias: clean data, and the same with this error](images/radar/TemperatureBias.webp)

```yaml
# ars408, range
- TemperatureBias: {coefficient: {sigma: 0.2 mm/degC}}
```

- `coefficient`: the shift per degree.
- `reference` (25 °C): the temperature at which it is zero.

### EchoNoise

Each distance varies at random, by a few centimetres for a strong echo and more for a weak one.

![EchoNoise: clean data, and the same with this error](images/radar/EchoNoise.webp)

```yaml
# ars408, range
- EchoNoise: {sigma: 3 cm, weak: 10 cm}
```

- `sigma`: the noise of a strong echo.
- `weak`: added to that for one that is barely detected.
- `share`, `weak_share` (0): the same two, as fractions of the value.
- `sunlit` (0): only for a LiDAR.

### RangeLimits

The radar reports nothing that is too close or too far away.

![RangeLimits: clean data, and the same with this error](images/radar/RangeLimits.webp)

```yaml
# ars408, range
- RangeLimits: {nearest: 0.2 m, furthest: 250 m}
```

- `nearest`, `furthest`: the limits.

### DopplerShift

Spinning radars can't quite tell distance from speed. Things that come closer read too near, and ones that move
away too far, by an amount that grows with their speed. At 20 m/s that is 1 m.

![DopplerShift: clean data, and the same with this error](images/radar/DopplerShift.webp)

```yaml
# cir304, range
- DopplerShift: {delay: 0.049 s}
```

- `delay`: the error for each m/s.

### Quantization

Speeds come in whole steps. The other channels and the points have steps of their own.

![Quantization: clean data, and the same with this error](images/radar/Quantization.webp)

```yaml
# ars408, speed
- Quantization: {step: 0.25 m/s}
```

- `step`: the size of a step.

### CoverBend

The cover or bumper bends the waves, so objects seem to stand slightly to the side. The error depends on the
direction and stays the same.

![CoverBend: clean data, and the same with this error](images/radar/CoverBend.webp)

```yaml
# ars408, angles
- CoverBend: {sigma: [0.1 deg, 0 deg]}
```

- `sigma`: the typical size, sideways and up.
- `ripple` (45 and 180 degrees): how wide one wave of the pattern is, from the narrowest to the widest.

### AngleNoise

The direction is the weak point of a radar. It varies from scan to scan, and more so to the sides, so a car
at 100 m jumps to and fro by decimetres.

![AngleNoise: clean data, and the same with this error](images/radar/AngleNoise.webp)

```yaml
# ars408, angles
- AngleNoise: {angles: [0 deg, 45 deg, 60 deg], sigma: [0.1 deg, 0.33 deg, 1.6 deg], weak: 0.3 deg}
```

- `angles`, `sigma`: the noise of a strong echo at each angle from straight ahead.
- `weak`: added to that for one that is barely detected.
- `elevation`, `weak_elevation` (0): the same two for the angle upwards, in a 4D radar.
- `stray`, `stray_size` (0): the share of detections with a wholly wrong direction, and how wrong. This happens to
  radars with few antennas, such as `iwr6843`.
- `edge`: the edge of the view, which these can't pass.

### SpeedFolding

A radar only measures speeds within a certain span. One outside starts again from the other end, like a clock that
shows 1 after 12. Most radars correct this, and sometimes get it wrong.

![SpeedFolding: clean data, and the same with this error](images/radar/SpeedFolding.webp)

```yaml
# ars408, speed
- SpeedFolding: {lowest: -111 m/s, span: 25 m/s, chance: 0.2 %}
```

- `lowest`, `span`: the speeds that it can tell apart go from `lowest` to `lowest` plus `span`.
- `chance`: the share of the detections that are one `span` off even so. Leave it out for a radar that corrects
  nothing. With it, `lowest` has no effect.

### FrameMisalignment

The radar is mounted slightly rotated, so everything is shifted to one side, further at a distance.

![FrameMisalignment: clean data, and the same with this error](images/radar/FrameMisalignment.webp)

```yaml
# ars408, points
- FrameMisalignment: {angles: {sigma: 0.2 deg}}
```

- `angles`: the rotation about each axis.

### MotionDistortion

A spinning radar takes a quarter of a second for one turn. It reports all points as if it had stood still
meanwhile, so the scene is torn where the turn begins and ends. It needs `velocity` or `turn_rate`.

![MotionDistortion: clean data, and the same with this error](images/radar/MotionDistortion.webp)

```yaml
# cir304, points
- MotionDistortion
```

It has no settings of its own.

### Shake

The road shakes the radar while it turns, which moves the points to and fro. It needs `Environment`: set
`angular_vibration`, or use `vehicles.car`.

![Shake: clean data, and the same with this error](images/radar/Shake.webp)

```yaml
# cir304, points
- Shake
```

It has no settings of its own.

The `transport` section adds the clock, the delay and lost packets, with the same settings as
[for the IMU](imu.md#transport). A lost packet is a whole scan. For `burst`, pass the last result as `previous`,
also if that scan was lost.

## How close is it to a real sensor?

The model works out the strength of each echo from distance, `rcs`, direction and weather. It adds up
the waves within each resolution cell, and reports the cells that are above the noise.

**The default car radar follows its datasheet, not a recording.** The public recordings of an ARS408
that we found are for non-commercial use only, so no value here is taken from them. Resolution, view
and accuracy are from the
[datasheet](https://engineering-solutions.aumovio.com/wp-content/uploads/2025/10/121118_FS_ARS-408-21_EN_HS.pdf),
and the limit of 250 detections, nearest first, from its technical documentation. Expect it to see
more objects, and more reliably, than a real one.

The others were compared with recordings, each split into a part for fitting and one kept aside:

| Radar | Recording | On the fitted part | On the part kept aside |
|---|---|---|---|
| `frgen21` | [ZF FRGen21 on a car](https://doi.org/10.5281/zenodo.21318976) (CC BY 4.0) | 703 detections per scan, 18 % of them within 10 m. On LiDAR scenes of other streets the model gives about 1,100, with 20 % that close. Noise while standing still is as in the file | 637 per scan, 18 % within 10 m. Noise while standing still was 1.5 to 2 times larger, so the file is on the low side |
| `cir304` | [Boreas](https://arxiv.org/abs/2203.10168) (CC BY 4.0). The model gets the LiDAR cloud of the same place | Dry, six scans: 1,900 to 3,400 detections against 1,600 to 4,800 bright spots in the image | Rain: 3,100 against 2,800. Sun: 2,600 to 3,500 against 5,300 to 5,700. Heavy snow: 2,500 to 4,100 against 1,500 to 2,300, as the LiDAR cloud has snow in it. In all of them, 44 to 59 % of the bright spots have a detection close by, against 15 to 22 % by chance |
| `iwr6843`, with `vehicle="fixed"` | [Three of them watching a mannequin that a crane moves](https://doi.org/10.5281/zenodo.24752871) (CC BY 4.0) | Two real ones saw it in 77 to 95 % of scans while it moved, with 11 to 24 detections; the model in 73 to 97 %, with 14 to 26. Steps, highest speed and noise as in the file | Real: 48 to 95 % of scans, with 9 to 24 detections. Model: 43 to 97 %, with 8 to 23. For each run and radar, the model is within 9 points and 43 % |

The strength of surfaces was set so that `frgen21` comes close to the number of detections in its fitted part.

**Wrong directions of small radars: measured.** The default `iwr6843` is for a radar that moves. A
similar AWR1843 was carried by hand next to a LiDAR ([ColoRadar](https://arpg.colorado.edu/coloradar/),
[Apache 2.0 sample](https://huggingface.co/datasets/Voxel51/ColoRadar-Sample)). Of its detections, 18
and 23 % had a speed that didn't fit where they seemed to be, and most were off in height by several
degrees. When it stood still, only 4 % had a speed, so most of these point the wrong way. The model
gives 17 and 16 % in the same places, and 12 % against 17 % in a run kept aside. Its heights are still
better than real: 24 % were off by over 6 degrees in that run, against 51 %.

What doesn't match yet:

- **The spinning radar misses about half of the bright spots.** For about a third there is no LiDAR
  point nearby either, so the clean scene has nothing there. These stay in place from scan to scan and
  lie mostly behind what the LiDAR sees, so they are real things and not errors of the radar. The total
  is close on average, but up to 1.7 times too high or half as high in single scans. A bright spot is a
  peak 15 dB above the middle of the image, beyond 3 m; a flat top counts once.
- **The small radar, when fixed, spreads its detections differently.** A person fills about twice as many steps of
  distance and speed as on a real one, which instead reports more directions in each. One real radar
  still saw the mannequin in 64 % of scans when it stood still, and the model never does.
- **`frgen21` gives about 1.6 times too many detections** on these scenes, at all distances. How many
  also depends on how a scene is cut into points.
- **Absolute strength is uncertain.** The FRGen21 reads about 25 dB lower than published sizes of
  objects would give.
- **The amount of rain and snow** wasn't recorded in Boreas, so these errors rest on published
  measurements only.

#### Ghosts

[Kraus et al.](https://arxiv.org/abs/2404.01437) marked the ghosts of pedestrians and cyclists that move beside walls, parked cars and a
guardrail. For each point of the person there were 0.21 and 0.17 ghost points by way of the wall, and 0.02 of other kinds. `MirrorGhosts`
was set to come close to this for people 4 to 25 m away and 1 to 5 m from a wall:

| Ghosts for each real detection | By way of a wall: pedestrian, cyclist | Without a wall: pedestrian, cyclist |
|---|---|---|
| Real, on two test radars | 0.21, 0.17 | 0.02, 0.02 |
| `ars408` | 0.15, 0.24 | 0.01, 0.03 |
| `frgen21` | 0.15, 0.20 | 0.02, 0.05 |
| `iwr6843` | 0.16, 0.14 | none |

The loss differs between the radars, because their absolute strengths are uncertain. A car sends back far more, so it still has
more ghosts: 0.2 for each detection on an `ars408` without a wall, against 0.08 around the few cars in the study. A wall that you pass in is a flat mirror along
its whole length. A real guardrail has posts and gaps, so pass only the parts that are smooth.

**Other radars: one test.** A radar about 20 m away that sweeps more slowly raised the noise of two
[still radars](https://doi.org/10.5281/zenodo.21933926) (CC BY 4.0) by 4.6 and 3.7 dB, and another by 2.6
and 2.0 dB. In [a crowd](https://arxiv.org/abs/2605.19081) of 15 it was 2.5 to 5 dB. The files give 5 %
(0.2 dB) for each.

**Weather and water** follow published measurements at 77 GHz:
[a thesis from Darmstadt](https://tuprints.ulb.tu-darmstadt.de) for losses and echoes of rain, snow and
fog, [rain loss](https://arxiv.org/abs/2405.12736), and
[wet covers](https://repository.tudelft.nl/record/uuid:3923b9fb-669d-4aae-8535-42baba0ba1a1). Water on
the cover matters more than rain in the air. The 60 GHz radar uses the same values.

**Speed and distance of spinning radars** are linked. `DopplerShift` follows
[Burnett et al.](https://arxiv.org/abs/2011.03512).

### Assumed values for radar

These are marked `assumed` in the files, and set a little **below** the error to expect, so the
noise is more likely too small than too large. If you have a recording from the last column, please
open an issue. Values are for `ars408` unless another file is named.

| Error | Value | Where it comes from | What would settle it |
|---|---|---|---|
| Sizes in `box_echoes` | car 20, truck and bus 25, bicycle and motorcycle 7, pedestrian 0, drone -18 dBsm; objects of one kind differ by 7 dB | Middle to upper part of published values. [Car from behind](https://www.mdpi.com/2076-3417/13/18/10290): 10 to 30; cyclist: -12 to 13; [pedestrian](https://arxiv.org/abs/1910.13706): -17 to 5. Others are guesses | Objects at known distances, next to a corner reflector |
| Sizes in `surface_rcs` | building and plants 12, metal 12, road -20 dBsm for each m², more when seen head-on | Fitted to the FRGen21; split between surfaces is a guess | A radar and a LiDAR side by side, with a corner reflector |
| `rated_range` and `rated_rcs` | 10 dBsm at 250 m; 150 m for frgen21, 250 m for cir304. For iwr6843, 10 dBsm at 20 m is fitted to a mannequin taken as 0 dBsm | Range in the datasheet; it doesn't say for which object | A corner reflector at several distances |
| `threshold`, `angle_contrast` | 12 dB (10 dB measured on frgen21), 12 to 30 dB | Common choices | Raw signals |
| `lowest_rcs` | -15 dBsm | About the weakest pedestrian on record | Unfiltered detections, with labelled objects |
| `FalseAlarms`, `RoadClutter` | 0.5 and 2 for each scan | Guesses. In [one study](https://arxiv.org/abs/2108.12224), 90 % of the moving detections were false ones of all kinds | An empty test track |
| `MirrorGhosts`, `Wall` | 15 dB for each bounce, 30 % mirrored; 36 dB for frgen21, 10 dB for iwr6843 | Fitted to a count, see [ghosts](#ghosts). It holds for walls and people; for cars it is less certain | A guardrail with a corner reflector next to it |
| `DoubleBounce`, `Underbody` | 0 dBsm; 40 dB weaker and 1 m behind. -15 dBsm and 55 dB for frgen21. For cir304, 5 dBsm is a guess | Set to stay few, see [ghosts](#ghosts); the same study describes both effects. The distance is a guess | A car standing at several distances |
| `GroundBounce` | 0.3 of the amplitude | Rough asphalt mirrors little; a guess | A corner reflector moved away on a road |
| `EchoNoise` of range and speed | 3 cm, 1.5 cm/s; more when weak | A third of the datasheet accuracy | Still scene |
| `Bias`, `CoverBend` | 3 cm, 1 cm/s, 1 dB; 0.1 degrees | Below the datasheet accuracy | A corner reflector at surveyed places, behind a bumper |
| `SpeedFolding` | 0.2 % of detections, 25 m/s off | A guess; the radar resolves nearly all | Drives with the true speed of other cars |
| `RainEcho`, `SnowEcho` | half of the published echo, 0.1 % taken for objects | A guess for the share | A radar in rain and snow, with a gauge |
| `wet_loss` of `SnowEcho` | 2.3 dB/km at 1 mm/h | Twice that of rain. The [ITU handbook](https://www.itu.int/dms_pub/itu-r/opb/hdb/R-HDB-54-2009-OAS-PDF-E.pdf) gives up to 3.5 times | A radar in melting snow, with a gauge |
| `RadarInterference` ghosts | 0.02 for each radar | A guess | Several radars in one place |
| `PowerDrift`, `TemperatureBias` | 0.02 dB/°C, 0.2 mm/°C | Guesses | Still scene in an oven |
| `iwr6843` on a drone | as when carried by hand, one detection for each echo, and it sees what stands still | No recording of a radar in flight was found that allows any use | Drone flights with a reference |
| Clock, delay, lost packets | 1 ms, 10 ppm, 20 to 50 ms, 0.1 % | Guesses. A radar needs most of a cycle to measure | A log of your own system |

### Left out of the radar

- **Spray** behind other vehicles, and **dust**, which hardly affects a radar.
- **Vibration** and spinning wheels or rotors, which smear the speed.
- **Side lobes** of the antenna: strong objects that also show up in other directions.
- **Waves that bounce off more than one wall.**
- **Objects behind others.** You decide which ones are hidden. A real radar sometimes sees a car
  hidden behind another one, by way of the road.
- **The image** of a spinning radar, and deliberate attacks.
