# GNSS

A GNSS receiver works out where it is from radio signals of satellites. GPS is the American one of these
systems. The signals say when they were sent, so the receiver knows how far away each satellite is, and
four of them are enough for a position. Light travels 30 cm in a billionth of a second, so tiny delays
on the way turn into metres.

| Word | Meaning |
|---|---|
| Fix | One calculated position. Without a fix there is no output |
| Multipath | Signals that arrive by a detour, because they bounced off something. The satellite then seems further away than it is |
| RTK | A second receiver at a known place, the base station, sends corrections by radio. That brings the error from metres down to centimetres |
| Float, fixed | RTK first gives an approximate "float" solution, good to a few decimetres. Once it has settled on the exact one, that is "fixed" |

```python
from noisyboi import geo, load

gnss = load("neo_m8n")
noisy = gnss.apply(t, position=position, velocity=velocity, seed=1)
lat_lon_height = geo.enu_to_geodetic(noisy.position.values, origin)  # origin: lat, lon, height
```

`examples/gnss.py` drives through a tunnel.

## Models

| File | Sensor | Channels |
|---|---|---|
| `neo_m8n` | u-blox NEO-M8N, a standard receiver | position, velocity |
| `neo_m8p` | u-blox NEO-M8P, a centimetre-level RTK receiver | position, velocity |

## Input

| Array | Shape | Unit |
|---|---|---|
| `t` | (n,) | seconds, evenly spaced |
| `position` | (n, 3) | m, east, north and up of a fixed point nearby |
| `velocity` | (n, 3) | m/s, east, north and up |

Pass the motion of the antenna. `geo.geodetic_to_enu(points, origin)` turns latitude, longitude and height
into `position`. A [live](simulation.md#live-inside-a-simulation) sensor takes one time and one reading
of each, with shape (3,). Values without a fix are NaN.

## Errors

The two receivers don't have the same errors. Those of RTK are only in `neo_m8p`. Position errors change
slowly, so a program that only looks at the next few seconds sees far less than the typical total error of
2.5 m. "Needs `Environment`" means that an error only shows up once you describe the
[surroundings](surroundings.md#gnss), such as tall buildings.

| Where it comes from | Errors |
|---|---|
| The sensor itself (`intrinsic`) | [TrackingNoise](#trackingnoise), [Bias](#bias) |
| Its surroundings (`environment`) | [Atmosphere](#atmosphere), [Multipath](#multipath), [BuildingReflections](#buildingreflections), [SatelliteJumps](#satellitejumps), [Spoofing](#spoofing), [SignalLoss](#signalloss), [BaseDistance](#basedistance), [LostCorrections](#lostcorrections) |
| Its electronics and program (`system`) | [OperatingLimits](#operatinglimits), [Quantization](#quantization), [RtkFloat](#rtkfloat), [FalseFix](#falsefix), [CourseHold](#coursehold), [Transport](#transport) |

Below, gray is clean data and blue is the same data with only this one error. Some pictures enlarge the
error to make it visible, and then say so. Lists are east, north, up.

### Atmosphere

The air slows the signals down, by an amount that depends on the sun and the weather. The error is metres in
size, but changes over hours, so on a short trip it looks like a fixed offset. `ionosphere` in
`Environment` makes it larger, as in a solar storm.

![Atmosphere: clean data, and the same with this error](images/gnss/Atmosphere.webp)

```yaml
# neo_m8n, position
- Atmosphere: {sigma: [0.6 m, 1.4 m, 2.9 m], time_constant: [1.6 h, 1.6 h, 4.9 h]}
```

- `sigma`, `time_constant`, `smoothing`, `sky_angles`, `sky_growth`, `sky_growth_up`: see
  [shared settings](#settings-that-several-errors-share).

### Multipath

Signals bounce off the ground and off the vehicle itself before they reach the antenna. The error changes over
minutes, or sooner when you drive.

![Multipath: clean data, and the same with this error](images/gnss/Multipath.webp)

```yaml
# neo_m8n, position
- Multipath: {sigma: [1.8 m, 1.8 m, 3.2 m], time_constant: 15 min, smoothing: 1.4 s}
```

- `distance` (off for a drone, 4 km for a car): how far you travel until the reflections are new ones.
- `sigma`, `time_constant`, `smoothing`, `sky_angles`, `sky_growth`, `sky_growth_up`, `weak_levels`,
  `weak_growth`: see [shared settings](#settings-that-several-errors-share).

### BuildingReflections

Between tall buildings some satellites are hidden, and their signals arrive only after bouncing off a
house front. The position then jumps by many metres, often to the other side of the street. It needs
`Environment`: set `reflections`, which is 1 for a street in Hong Kong.

![BuildingReflections: clean data, and the same with this error](images/gnss/BuildingReflections.webp)

```yaml
# neo_m8n, position
- BuildingReflections: {sigma: [4.5 m, 4.5 m, 6.5 m], time_constant: 16 s, smoothing: 3 s}
```

- `sigma`: the typical error where `reflections` is 1. It already includes the hidden sky of such a street, so
  `sky_mask` doesn't enlarge it.
- `time_constant`, `smoothing`: see [shared settings](#settings-that-several-errors-share).

### SatelliteJumps

When the receiver starts or stops using a satellite, the position steps to the side by a few decimetres
and slowly returns.

![SatelliteJumps: clean data, and the same with this error](images/gnss/SatelliteJumps.webp)

```yaml
# neo_m8n, position
- SatelliteJumps: {sigma: 0.2 m, interval: 5 min, fade: 60 s}
```

- `sigma`: the typical size of a step.
- `interval`: the average time between two.
- `fade`: how long it takes to disappear.

### TrackingNoise

The receiver follows each signal with a little random noise, and smooths it. Weak signals make it larger, so
this is also the error that grows under trees or jamming.

![TrackingNoise: clean data, and the same with this error](images/gnss/TrackingNoise.webp)

```yaml
# neo_m8n, position
- TrackingNoise: {sigma: [0.39 m, 0.39 m, 1.1 m], time_constant: 5 min, smoothing: 10 s}
```

- `sigma`, `time_constant`, `smoothing`, `sky_angles`, `sky_growth`, `sky_growth_up`, `weak_levels`,
  `weak_growth`: see [shared settings](#settings-that-several-errors-share).

### Bias

A fixed offset for the whole run. For RTK it is the error in the position of the base station.

![Bias: clean data, and the same with this error](images/gnss/Bias.webp)

```yaml
# neo_m8n, position
- Bias: {offset: {sigma: 0.3 m}}
```

- `offset`: how much.

### Spoofing

An attacker sends false satellite signals that are stronger than the real ones, and leads the receiver away. It
needs `Environment`: set `spoofing` to the false offset, usually one that grows with `Series`.

![Spoofing: clean data, and the same with this error](images/gnss/Spoofing.webp)

```yaml
# neo_m8n, position
- Spoofing
```

- `rate` (off): switched on for `velocity`, which then shows the speed of the false movement.

### SignalLoss

In a tunnel, under a bridge or near a jammer the receiver loses its fix and sends nothing. The first positions
afterwards are worse than usual. It needs `Environment`: set `sky_mask`, `signal_loss` or `jamming`.

![SignalLoss: clean data, and the same with this error](images/gnss/SignalLoss.webp)

```yaml
# neo_m8n, position
- SignalLoss:
    limit: 50 deg
    recovery: 1 s
    jamming_limit: 25
    start_up: 0 s
    settling_error: [3 m, 3 m, 5 m]
    settling_time: 10 s
```

- `limit`: the fix is lost when the sky is hidden up to this angle above the horizon.
- `jamming_limit`: or when the signals are weaker by this much, in dB.
- `recovery`: how long it takes to get a fix back.
- `coast` (0 s for a drone, 5 s for a car): how long the receiver keeps going straight on, at its last speed,
  before it gives up.
- `settling_error`, `settling_time`: how far off it is right after that, and how long until this has faded.
- `start_up`: the time to the first fix, if the receiver is switched on when your data starts.
- `rate` (off): switched on for `velocity`, which then keeps its last value while `coast` lasts.

  Give `position` and `velocity` the same settings.

### OperatingLimits

A receiver gives up when it moves too fast or accelerates too hard. That matters for rockets and racing
drones, and hardly for anything else.

![OperatingLimits: clean data, and the same with this error](images/gnss/OperatingLimits.webp)

```yaml
# neo_m8n, position
- OperatingLimits: {speed: 500 m/s, acceleration: 4 g}
```

- `speed`, `acceleration`: the limits. The second only counts if you pass `velocity`.

### Quantization

The receiver reports latitude and longitude with a fixed number of digits, so positions lie on a grid of
about a centimetre.

![Quantization: clean data, and the same with this error](images/gnss/Quantization.webp)

```yaml
# neo_m8n, position
- Quantization: {step: [8 mm, 11 mm, 1 mm]}
```

- `step`: the size of the grid.

### BaseDistance

The base station corrects for the air above itself. The further away it is, the more the air above you differs. It needs
`Environment`: `base_distance` is 1 km unless you set it.

![BaseDistance: clean data, and the same with this error](images/gnss/BaseDistance.webp)

```yaml
# neo_m8p, position
- BaseDistance: {sigma: [0.8 ppm, 0.8 ppm, 1.5 ppm], time_constant: 10 min}
```

- `sigma`: the error as a fraction of that distance. 1 ppm is 1 mm for each km.
- `time_constant`, `smoothing`: see [shared settings](#settings-that-several-errors-share).

### RtkFloat

Now and then RTK loses its exact solution and falls back to the approximate one. It is then off by
centimetres in the open and by metres in a city, until it settles again.

![RtkFloat: clean data, and the same with this error](images/gnss/RtkFloat.webp)

```yaml
# neo_m8p, position
- RtkFloat:
    sigma: [8 cm, 8 cm, 14 cm]
    time_constant: 30 s
    share: 5 %
    duration: 5 s
    city_sigma: [2.2 m, 2.2 m, 3 m]
    city_share: 25 %
```

- `share`, `duration`: how much of the time this happens, and how long it lasts on average.
- `city_share`, `city_sigma`: what is added to the share and the error between tall buildings, times
  `reflections`.
- `highest_share` (0.9): the most of the time this can happen.
- `sigma` (the error meanwhile), `time_constant`, `smoothing`, `sky_angles`, `sky_growth`,
  `sky_growth_up`, `weak_levels`, `weak_growth`: see
  [shared settings](#settings-that-several-errors-share).

### FalseFix

RTK can settle on a wrong solution and report it as an exact one. The position is then off by a constant
metre or so, and nothing tells you. It is rare and dangerous.

![FalseFix: clean data, and the same with this error](images/gnss/FalseFix.webp)

```yaml
# neo_m8p, position
- FalseFix: {sigma: [1 m, 1 m, 3 m], share: 0.1 %, duration: 13 s, city_share: 1 %}
```

- `sigma`: how far off it typically is.
- `share`, `duration`: how much of the time this happens, and how long it lasts on average.
- `city_share`: what is added to the share between tall buildings, times `reflections`.
- `highest_share` (0.9): the most of the time this can happen.
- `typical` (0.5): half of them last less than this share of the average, since a few last very long.

### LostCorrections

When the radio link to the base station breaks, RTK keeps going for a while and then becomes an ordinary
receiver that is metres off. It needs `Environment`: set `correction_age`.

![LostCorrections: clean data, and the same with this error](images/gnss/LostCorrections.webp)

```yaml
# neo_m8p, position
- LostCorrections: {sigma: [1.5 m, 1.8 m, 3.2 m], time_constant: 15 min, limit: 60 s}
```

- `limit`: how old the last correction may be.
- `sigma` (the error afterwards), `time_constant`, `smoothing`, `sky_angles`, `sky_growth`,
  `sky_growth_up`, `weak_levels`, `weak_growth`: see
  [shared settings](#settings-that-several-errors-share).

### CourseHold

A receiver that stands still can't tell which way it points. Many then repeat their last course. If the
vehicle turns on the spot, the reported direction of travel stays wrong until it drives on.

![CourseHold: clean data, and the same with this error](images/gnss/CourseHold.webp)

```yaml
# neo_m8n, velocity
- CourseHold: {below: 0 m/s}
```

- `below`: the speed below which it does this. It is 0, so off, because it only matters if your program reads
  speed and course.

### Transport

This is the way from the receiver to your program, and has a section of its own in the file. It
never changes the values. A fix takes about 120 ms to arrive, which is 2 m of driving at 60 km/h.

![Transport: when each position is measured, and when it arrives](images/gnss/Transport.webp)

```yaml
transport:
  timestamp_jitter: 0.03 us
  delay: 120 ms
  delay_jitter: 5 ms
  dropout: 0.3 %
  burst: 2.5
```

The settings are the same as [for the IMU](imu.md#transport).

### Settings that several errors share

- `sigma`: the typical size of the error, for east, north and up.
- `time_constant`: how long it takes to change into a different one. Hours look like a fixed offset, and seconds
  like jitter.
- `smoothing` (0 s): the receiver's own filter, which rounds off fast changes.
- `sky_angles`, `sky_growth`, `sky_growth_up`: how much larger the error gets as trees or buildings hide the
  sky up to an angle: 1 to 4.8 times, and 7.9 in height, at 45 degrees. Set the angle with `sky_mask` in
  `Environment`.
- `weak_levels`, `weak_growth`: the same for weaker signals, 3.2 times at 12 dB. Set the loss with
  `signal_loss` or `jamming` in `Environment`.

## How close is it to a real sensor?

**Position drift: checked.** The table compares how far the error of `neo_m8n` moves in a given
time with real receivers. Values are the simulated drift divided by the real one.

| Real recording | Time apart | East and north | Up |
|---|---|---|---|
| Two u-blox receivers on four walks under open sky ([Grenier et al.](https://doi.org/10.5281/zenodo.12566912), CC BY 4.0) | 1 to 120 s | 0.89 to 1.06 | 0.90 to 1.27 |
| Five still u-blox F9P, 7 days ([Hadas and Lackowski](https://doi.org/10.5281/zenodo.24302262), CC BY 4.0) | 0.5 to 12 h | 0.78 to 1.28 | 0.77 to 1.02 |

The model was fitted to these same recordings. The walks last only 11 minutes each, so slower changes are
less certain: over 5 minutes the height changes 1.5 times too much. No open recording of a flying drone with a
better reference was found. The still data was solved from GPS and GLONASS signals without the receiver's own filter, so
only its slow changes are used. The total size is set to the datasheet's 2.5 m.

**On a car: between two recordings.** The error changes faster the faster you drive, as if reflections were
new ones every so often. A u-blox M8 on two cars, 133 separate minutes around San Francisco
([comma2k19](https://github.com/commaai/comma2k19), MIT), was calm: its error changed by 0.23 m in 5 s and
0.66 m in 30 s. In 126 hours of a car with another receiver ([Ford highway driving
dataset](https://arxiv.org/abs/2010.01774)), it changed by 0.91 and 1.58 m. `load("neo_m8n", vehicle="car")`
lies between them, with 0.43 and 1.14 m. The drone setting gives 0.17 and 0.49. In height the model changes about
twice as fast as comma2k19. The typical total error was 1.5 m per axis in comma2k19, and 1.8 m east and 2.5 m north
in the Ford data; the model has 2.0 and 2.3. Cities are weaker: 2 hours in San Francisco suggest
`reflections=0.4`.

**RTK noise: checked on the next model.** Two u-blox F9P on a train that stood still changed by 8, 10
and 13 mm in 10 s (east, north, up; [recordings](https://doi.org/10.5281/zenodo.7823090), CC BY 4.0), and
the model by a little less. No open recording of a NEO-M8P was found.

**Course at low speed: checked.** Below 0.2 m/s the u-blox M8 of comma2k19 repeated its last course in 91 % of
readings or more, and above 0.4 m/s in under 10 %. In the logs of ArduPilot drones the limit was less
sharp, from 0.1 to 0.6 m/s. `CourseHold` copies this. It is off by default, because it only matters if
your program reads speed and course.

**Hidden sky: partly checked.** Error growth comes from leaving out low satellites in the still
recordings, not from a receiver under trees.

**Jamming: measured in a lab.** `TrackingNoise` and its growth under jamming follow a u-blox
MAX-M10S fed with artificial signals
([Ljubljana dataset](https://doi.org/10.5281/zenodo.24774870), CC BY 4.0). Weakening the signals
by 12 dB made errors about three times larger, and the receiver never lost its position. The delays
in the atmosphere do not grow with it.

`delay` comes from ArduPilot's flight logs. `OperatingLimits` and `recovery` are from datasheets.

**Lost packets, jumps and speed: measured.** In 572 flights ([logs of ArduPilot
drones](https://doi.org/10.5281/zenodo.11525490), CC BY 4.0) 0.36 % of the positions were missing, 2.5 in a row
on average. Half of the flights lost almost none (missing ones read NaN; set `dropout: 0` to turn this off). In
comma2k19, sudden steps above 0.2 m came about every 3 minutes, and above 0.3 m every 15. Its speed was
off by about 0.1 m/s per axis, changing over 1.5 s.

**City driving: checked.** 39 minutes in Hong Kong with four phones and two u-blox F9P on one car,
against a survey-grade reference ([UrbanNav](https://github.com/IPNL-POLYU/UrbanNavDataset), Hsu et
al., MIT). The phones were typically 5 to 6 m off per horizontal axis, and the F9P without
corrections 2 to 3 m. With `reflections=1`, `load("neo_m8n", vehicle="car")` is 5 m off, and its
change over 1 to 120 s is within about 25 % of the phones'. The setting was fitted to these same
drives. For a receiver as good as the F9P, use `reflections=0.4`. The speed error was mostly 0.3 to
0.8 m/s on the phones and 0.2 to 0.4 m/s on the F9P. The drives also had three u-blox M8T, which are
closer to a NEO-M8N. They were left out, because they were 30 to 85 m off and reported far too little
speed, perhaps from a setting for an antenna that stands still.

**City walks: partly checked.** Two phones carried between tall buildings in Nantes
([Grenier et al.](https://doi.org/10.5281/zenodo.12566912), CC BY 4.0) set how fast this error
changes without `vehicle="car"`. They were 2.8 and 4.0 m off per horizontal axis, so try
`reflections=0.7` for a European street. The reference there was a motion-capture suit, which can be
off by some metres itself.

**RTK on a car: from published tests.** A NEO-M8P on 18 drives of 20 minutes in Minnesota had a
centimetre fix for only 25 % of the time on rural roads and 22 % in the city, and needed 36 s to get it
back ([MnDOT](https://cts-d10resmod-prd.oit.umn.edu/pdf/mndot-2018-10.pdf)). The newer F9P had one 48 to
74 % of the time in three parts of a Japanese city
([slides](https://www.denshi.e.kaiyodai.ac.jp/wp-content/uploads/pdf/investigation/GNSSsummer2025kubo.pdf)).
`load("neo_m8p", vehicle="car")` has one for about 50 % on open roads and 25 % with `reflections=1`.

**RTK between tall buildings: partly checked.** Two car drives in Tokyo of 21 and 35 minutes
([UrbanNav](https://github.com/IPNL-POLYU/UrbanNavDataset), MIT) hold the raw signals of an F9P, not its
own positions. These were worked out with [RTKLIB](https://github.com/rtklibexplorer/RTKLIB), so the
numbers also depend on that program: with other settings, the share with a fix in Shinjuku was
anything from 24 to 63 %. Only how slowly the error changes was fitted, on Odaiba.

| | Odaiba, for fitting | Shinjuku, kept aside | Model, `reflections=1` |
|---|---|---|---|
| Time with a centimetre fix | 55 % | 51 % | 25 % |
| The same, with one frequency and GPS and BeiDou, as a NEO-M8P may use | 23 % | 2 % | |
| Off sideways without a fix, typically | 3.4 m | 2.4 m | 2.7 m |
| Off in height without a fix, typically | 2.3 m | 3.8 m | 2.2 m |
| Fixes that are more than 0.5 m off | 0.4 % | 2.5 % | 1.2 % |
| Change in 10 s without a fix | 0.8 m | 0.8 m | 1.2 m (was 2.0 m) |

The typical values are medians, and for the drives they are those of the "float" mode. Real errors have
rare jumps of tens of metres, which the model lacks. The two frequencies of an F9P give it a fix more
often than the model does. `reflections=0.4` gives about 40 %, but then it is only 1.2 m off without one.

**False RTK fixes: measured on trains.** `FalseFix` makes the position confidently wrong. Two F9P on
12 train runs ([recordings](https://doi.org/10.5281/zenodo.7823090), CC BY 4.0) did this 16 times, for 1
to 73 s, typically 1 m off sideways and 3 m in height. It took 0.3 % of the fixed time for a well placed
antenna and 27 % for a badly placed one. In Tokyo an F9P on a car was wrong 0.1 to 3.3 % of the time.
A receiver with a poor antenna needs a higher `share`. No rate was found for flying drones.

**Height on a car: roughly checked.** A u-blox receiver on a tram
([recording](https://doi.org/10.5281/zenodo.17907775), CC BY 4.0) was 1.2 times as far off in height as
along one horizontal axis, and the phones in Hong Kong 1.1 to 2 times. The files keep 2.1
times, as on the two comma2k19 cars, because one tram ride does not show slow errors. Vertical speed was 1.5 to 3 times
noisier than horizontal speed with good signals, and no worse with bad ones.

**Tunnels: one drive, and a train.** After the signals were gone, the six UrbanNav receivers kept
reporting positions for 0 to 13 s, or for most of the tunnel. A car gets 5 s. New positions came 1 to 5
s after the signals returned, typically 13 m off at first, 7 m after 9 s and 5 m after 20 s. On the
trains an F9P kept going for 4 to 20 s in 15 outages. The built-in navigation of production cars does
better: in 135 hours of driving ([Ford highway driving dataset](https://arxiv.org/abs/2010.01774)), it
mostly kept reporting through outages of 10 s or more, and was typically 1.6 m off 10 s after the
signals returned, against 4.7 m in the model. That is for the 39 outages whose reference had recovered
by then. A car probably also uses the turning of its wheels, which a receiver alone can't. No test of
ordinary receivers over many tunnels was found.

### Left out of GNSS

- **Rain and snow in the air.** 5 km of 100 mm/h rain costs 0.03 dB
  ([ITU-R P.838](https://www.itu.int/rec/R-REC-P.838/en)). Only water on the antenna matters.
- **Radio bursts from the sun**, which are very rare. Use `jamming` for a few minutes.

Temperature, vibration and supply voltage mostly disturb the receiver's clock, which it corrects
with every position, so they have no error of their own. Raw satellite measurements are not
modelled.

### Assumed values for GNSS

These are marked `assumed` in the files, and set a little **below** the error to expect, so the
noise is more likely too small than too large. If you have a recording from the last column, please
open an issue.

| Error | Files | Value | Where it comes from | What would settle it |
|---|---|---|---|---|
| `RtkFloat` in a city | neo_m8p | 2.2 m, up 3 m, 25 % more of the time | [RTK in Hong Kong](https://navi.ion.org/content/navi/70/3/navi.590.full.pdf): 1.9 m overall. F9P in Japan without a fix: 3 to 6 m. Tokyo, worked out from raw signals: about the same as the model | The positions of a NEO-M8P itself on a drive between tall buildings, with a survey-grade reference |
| `FalseFix` share for a drone | neo_m8p | 0.1 % | A third of the best train antenna; none found in flight | RTK flights, with an optical reference |
| `BuildingReflections` for speed, up | both | 0.3 m/s | F9P on a train with bad signals: about as much as horizontal | City drive with a reference for vertical speed |
| `SignalLoss` settling error, not on a car | both | 3 m, fading over 10 s (RTK: 15 s) | An F9P leaving a tunnel on a train: 4.7 m after 3 s, 2 m after 20 s, and far worse in the first 2 s | Drone flights that lose the signal, with a reference |
| `SignalLoss` settling error up, on a car | both | 8 m | Slightly more than the 7 m measured horizontally | More tunnels, with a reference |
| `SignalLoss` sky limit | neo_m8p | 40 degrees | Lower than the 50 degrees of neo_m8n | RTK under trees or beside buildings |
| `SignalLoss` jamming limit | both | 25 and 15 dB | Lab: no loss up to 13 dB on a standard receiver | Stronger jamming in a lab |
| `LostCorrections` | neo_m8p | 1.5, 1.8 and up 3.2 m | Slightly better than the NEO-M8N | RTK receiver with its correction link cut |
| `RtkFloat` on a car | neo_m8p | 50 % of the time, 30 s, 0.5 m, up 1 m | NEO-M8P on rural roads: 75 %, 36 s, 0.7 m. Set lower, as newer receivers do better | RTK drives with a survey-grade reference |
| `signal_loss` values | your input | see the list above | Published tests | Signal strength log from your own antenna |
| `Bias` | both | 0.3 m and 1 cm | Typical map and survey errors | Receiver on a surveyed point |
| Vertical velocity noise | neo_m8n | 0.15 m/s | Horizontal noise, times 1.5. Measured on trains and a tram: 1.5 to 3 times | Flight log with vertical velocity and an RTK reference |
| `BaseDistance` up and time | neo_m8p | 1.5 ppm, 10 min | Datasheet for horizontal: 1 ppm | RTK recordings 5 to 20 km from the base |
| `Multipath` | neo_m8p | 2 mm, up 4 mm | A guess | RTK receiver still on a surveyed point |
| `RtkFloat` for a drone | neo_m8p | 5 % of the time, 5 s, 8 cm, up 14 cm | F9P on trains with a well placed antenna: 7 %, 4.6 s, 5 to 13 cm, up 15 cm, from 13 cases | RTK flights, with an optical reference |
| Velocity noise | neo_m8p | 0.02 m/s, up 0.03 m/s | F9P on trains: 0.008 and 0.019 standing, 0.03 moving. Datasheet: 0.05 m/s | RTK flights, with an optical reference |
| `SatelliteJumps` fade | neo_m8n | 60 s | A guess | Longer flights with an RTK reference |
| Delay jitter | both | 5 ms | A guess | Log with receiver time and arrival time |
| `ionosphere` in a storm | your input | 2 to 3 | A guess | Still recording during a solar storm |
