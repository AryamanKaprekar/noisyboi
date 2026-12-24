# IMU

An IMU (inertial measurement unit) feels its own movement. It contains up to three sensors, each with
three axes: forward, left and up.

| Channel | Measures | At rest it reads |
|---|---|---|
| `gyro` | how fast it turns, in rad/s | 0 |
| `accel` | acceleration, in m/s², **including gravity** | +9.81 upward |
| `mag` | the magnetic field, in tesla | the Earth's field, about 50 µT |

Programs add up its readings to follow a vehicle between GNSS or camera fixes. Small errors add up too:
a gyro that reads 0.01 deg/s too high is off by 36 degrees after an hour. That is why most errors
below look harmless and still matter.

```python
from noisyboi import Environment, MotorVibration, load

imu = load("adis16448")
env = Environment(temperature=40, vibration=MotorVibration(rpm=7000, rms=[5, 5.5, 8.5]))
noisy = imu.apply(t, gyro=gyro, accel=accel, mag=mag, env=env, seed=1)
noisy.gyro.values, noisy.accel.values, noisy.mag.values
```

## Models

| File | Sensor | Channels |
|---|---|---|
| `adis16448` (default) | Analog Devices ADIS16448 | gyro, accel, mag |
| `bmi088` | Bosch BMI088 | gyro, accel |
| `bmi160` | Bosch BMI160, with noise and drift measured on a real one | gyro, accel |

## Input

| Array | Shape | Unit |
|---|---|---|
| `t` | (n,) | seconds, evenly spaced |
| `gyro` | (n, 3) | rad/s |
| `accel` | (n, 3) | m/s², including gravity |
| `mag` | (n, 3) | tesla, the Earth's field along the sensor's axes |

You may leave out channels. A [live](simulation.md#live-inside-a-simulation) sensor takes one time and one
reading of each, with shape (3,). `noisyboi.units` has conversions, such as `gyro_dps * units.DPS`
and `mag_ut * units.UT`. If you know the orientation but not the field, use
`orientation.inv().apply(field)` with a SciPy `Rotation` from sensor to world.

The data is interpolated to `internal_rate`, passed through the errors from top to bottom, then sampled at
the output rate. This way vibration above half the output rate shows up as a false slow vibration, as it
does in a real sensor. The recorded errors add up to the total. They can cancel: `Bandwidth` often
removes most of what `Vibration` added.

## Errors

Every built-in IMU has all the errors that apply to it, and none is set to zero. Those marked "needs
`Environment`" only show up once you describe the [surroundings](surroundings.md).

| Where it comes from | Errors |
|---|---|
| The sensor itself (`intrinsic`) | [SizeEffect](#sizeeffect), [FrameMisalignment](#framemisalignment), [ScaleFactor](#scalefactor), [ScaleAsymmetry](#scaleasymmetry), [CrossAxis](#crossaxis), [Nonlinearity](#nonlinearity), [Bias](#bias), [WhiteNoise](#whitenoise), [BiasInstability](#biasinstability), [RandomWalk](#randomwalk), [Ramp](#ramp) |
| Its surroundings (`environment`) | [AngularVibration](#angularvibration), [Vibration](#vibration), [TemperatureScale](#temperaturescale), [TemperatureBias](#temperaturebias), [TemperatureCurve](#temperaturecurve), [ThermalHysteresis](#thermalhysteresis), [WarmUp](#warmup), [GSensitivity](#gsensitivity), [SupplyBias](#supplybias), [SupplyScale](#supplyscale), [VibrationRectification](#vibrationrectification), [MagneticDisturbance](#magneticdisturbance), [SoftIron](#softiron), [HardIron](#hardiron) |
| Its electronics and program (`system`) | [Saturation](#saturation), [Bandwidth](#bandwidth), [Averaging](#averaging), [Quantization](#quantization), [Transport](#transport) |

Below, gray is clean data and blue is the same data with only this one error. Some pictures enlarge the
error to make it visible, and then say so. The settings are those of the built-in sensor named above them.
`{sigma: 1 %}` means that each run and each axis draws its own value, typically about that large.

### AngularVibration

Motors, propellers and the road make the sensor shake, and the gyro feels it as fast turning to and fro.
It needs `Environment`: set `angular_vibration`, or use `vehicles.car` or `vehicles.drone`.

![AngularVibration: clean data, and the same with this error](images/imu/AngularVibration.webp)

```yaml
# adis16448, gyro
- AngularVibration
```

It has no settings of its own. Keep it first in the list, because the shaking is real motion that all
other errors act on.

### Vibration

The same shaking, as the accelerometer feels it. On a drone it is often as large as gravity itself. It
needs `Environment`: set `vibration`, or use `vehicles.car` or `vehicles.drone`.

![Vibration: clean data, and the same with this error](images/imu/Vibration.webp)

```yaml
# adis16448, accel
- Vibration
```

It has no settings of its own. Keep it first in the list.

### SizeEffect

The three accelerometers sit about a millimetre apart. When the sensor spins, each moves on a different
circle and feels a different pull. It only shows when the sensor turns fast, and only if you pass `gyro`.

![SizeEffect: clean data, and the same with this error](images/imu/SizeEffect.webp)

```yaml
# adis16448, accel
- SizeEffect: {positions: {sigma: 0.001 m}}
```

- `positions`: where each of the three sits, in metres from the point that your data describes. One row
  per axis.

### FrameMisalignment

The whole sensor is mounted slightly rotated. Part of a turn about one axis then shows up on the others,
and part of gravity shows up as forward acceleration.

![FrameMisalignment: clean data, and the same with this error](images/imu/FrameMisalignment.webp)

```yaml
# adis16448, gyro
- FrameMisalignment: {angles: {sigma: 0.5 deg}}
```

- `angles`: the rotation about each axis.

### ScaleFactor

The sensor reads a fixed percentage too high or too low. The error grows with the motion and is zero at
rest.

![ScaleFactor: clean data, and the same with this error](images/imu/ScaleFactor.webp)

```yaml
# adis16448, gyro
- ScaleFactor: {error: {sigma: 1 %}}
```

- `error`: the fraction. 1 % turns 100 deg/s into 101.

### ScaleAsymmetry

The percentage differs for positive and negative readings. Shaking to and fro then no longer averages to
zero, and looks like a slow turn.

![ScaleAsymmetry: clean data, and the same with this error](images/imu/ScaleAsymmetry.webp)

```yaml
# adis16448, gyro
- ScaleAsymmetry: {error: {sigma: 0.05 %}}
```

- `error`: 0.01 reads +1 as 1.01 and -1 as -0.99.

### CrossAxis

Each axis picks up a little of the other two, because the axes aren't exactly square to each other and
their signals leak into each other.

![CrossAxis: clean data, and the same with this error](images/imu/CrossAxis.webp)

```yaml
# adis16448, gyro
- CrossAxis: {leakage: {sigma: 0.05 deg}}
```

- `leakage`: the fraction of one axis that shows up in another. An angle works too: 1 degree is 1.7 %.
  You can also give a 3 x 3 matrix, with what leaks from axis j into axis i in row i.

### Nonlinearity

The response is slightly curved instead of straight, so the error grows with the square of the motion.

![Nonlinearity: clean data, and the same with this error](images/imu/Nonlinearity.webp)

```yaml
# adis16448, gyro
- Nonlinearity: {error: {sigma: 0.1 %}, full_scale: 1000 deg/s}
```

- `error`: how far off it is at full scale, as a fraction of it.
- `full_scale`: the largest reading of the sensor.

### TemperatureScale

The percentage of `ScaleFactor` changes with temperature. It needs `Environment`: set `temperature`.

![TemperatureScale: clean data, and the same with this error](images/imu/TemperatureScale.webp)

```yaml
# adis16448, gyro
- TemperatureScale: {coefficient: {sigma: 40 ppm/degC}}
```

- `coefficient`: the change per degree. ppm is a millionth.
- `reference` (25 °C): the temperature at which the sensor was calibrated.

### Bias

The sensor reads a little too much or too little all the time, even when it lies still. Programs
usually measure this at the start and subtract it.

![Bias: clean data, and the same with this error](images/imu/Bias.webp)

```yaml
# adis16448, gyro
- Bias: {offset: {sigma: 0.5 deg/s}}
```

- `offset`: how much.

### TemperatureBias

That offset changes as the sensor gets warmer or colder. It needs `Environment`: set `temperature`.

![TemperatureBias: clean data, and the same with this error](images/imu/TemperatureBias.webp)

```yaml
# adis16448, gyro
- TemperatureBias: {coefficient: {sigma: 0.005 deg/s/degC}}
```

- `coefficient`: the change per degree.
- `reference` (25 °C): the temperature at which it is zero.

### TemperatureCurve

In real sensors the offset doesn't follow the temperature in a straight line. This adds the curve. It needs
`Environment`: set `temperature`.

![TemperatureCurve: clean data, and the same with this error](images/imu/TemperatureCurve.webp)

```yaml
# adis16448, gyro
- TemperatureCurve: {coefficient: {sigma: 0.00002 deg/s/degC/degC}}
```

- `coefficient`: the offset per degree squared.
- `reference` (25 °C): the temperature at which it is zero.

### ThermalHysteresis

At the same temperature, the offset differs between a sensor that is heating up and one that is cooling
down. A correction by temperature alone can't remove it. It needs `Environment`: a `temperature` that
changes.

![ThermalHysteresis: clean data, and the same with this error](images/imu/ThermalHysteresis.webp)

```yaml
# adis16448, gyro
- ThermalHysteresis: {size: {sigma: 1 deg/h}}
```

- `size`: the offset after heating up. After cooling down it is the opposite.
- `width` (0.5 °C): how far the temperature must move in one direction for the full effect.

### WarmUp

After switching on, the electronics heat the sensor from within, and its offset drifts until it is warm.
The data is taken to start at power-on. Leave this error out for a sensor that is already warm.

![WarmUp: clean data, and the same with this error](images/imu/WarmUp.webp)

```yaml
# adis16448, gyro
- WarmUp: {offset: {sigma: 0.01 deg/s}, time_constant: 15 min}
```

- `offset`: the offset at the start.
- `time_constant`: how fast it fades. After this time 37 % is left.

### GSensitivity

A gyro should only feel turning, but acceleration and gravity bend its tiny moving parts too. Tilting the
sensor therefore changes its offset.

![GSensitivity: clean data, and the same with this error](images/imu/GSensitivity.webp)

```yaml
# adis16448, gyro
- GSensitivity: {coefficient: {sigma: 0.015 deg/s/g}}
```

- `coefficient`: the false turning for each g of acceleration.

### SupplyBias

The offset changes when the supply voltage does, for example as a battery drains or motors start. It needs
`Environment`: set `supply_deviation`.

![SupplyBias: clean data, and the same with this error](images/imu/SupplyBias.webp)

```yaml
# adis16448, gyro
- SupplyBias: {coefficient: {sigma: 0.2 deg/s/V}}
```

- `coefficient`: the offset per volt.

### SupplyScale

The percentage of `ScaleFactor` also changes with the supply voltage. It needs `Environment`: set
`supply_deviation`.

![SupplyScale: clean data, and the same with this error](images/imu/SupplyScale.webp)

```yaml
# adis16448, gyro
- SupplyScale: {coefficient: {sigma: 0.01 %/V}}
```

- `coefficient`: the change per volt.

### VibrationRectification

Strong shaking shifts the offset, although the shaking itself averages to zero. The shift appears when the
motors start and goes when they stop. It needs `Environment`: set `vibration`.

![VibrationRectification: clean data, and the same with this error](images/imu/VibrationRectification.webp)

```yaml
# adis16448, gyro
- VibrationRectification: {coefficient: {sigma: 0.0005 deg/s/g/g}}
```

- `coefficient`: the offset for each g² of shaking.
- `window` (0.1 s): the time over which the strength of the shaking is averaged.

### WhiteNoise

Every reading differs a little from the one before at random, like the hiss of a radio. Averaging removes
it, but adding up the readings leaves a slowly growing error.

![WhiteNoise: clean data, and the same with this error](images/imu/WhiteNoise.webp)

```yaml
# adis16448, gyro
- WhiteNoise: {density: 0.0135 deg/s/sqrt(Hz)}
```

- `density`: the number that datasheets call noise density. The noise of a reading is this times the square
  root of the bandwidth.

### BiasInstability

The offset wanders slowly and at random, over minutes. This is what limits how well averaging can work,
and it is the main number by which good and bad IMUs differ.

![BiasInstability: clean data, and the same with this error](images/imu/BiasInstability.webp)

```yaml
# adis16448, gyro
- BiasInstability: {coefficient: 21.8 deg/h}
```

- `coefficient`: its strength. Datasheets call it in-run bias stability and give 0.664 times this.

### RandomWalk

The offset takes random steps that add up, so it moves further away the longer you wait. It matters after
hours.

![RandomWalk: clean data, and the same with this error](images/imu/RandomWalk.webp)

```yaml
# adis16448, gyro
- RandomWalk: {coefficient: 0.25 deg/h/s/sqrt(Hz)}
```

- `coefficient`: its strength, the rate random walk in datasheets.

### Ramp

The offset creeps steadily in one direction over many hours, as the sensor ages or settles.

![Ramp: clean data, and the same with this error](images/imu/Ramp.webp)

```yaml
# adis16448, gyro
- Ramp: {slope: {sigma: 0.1 deg/h/h}}
```

- `slope`: the change per time.

### Saturation

Every sensor has a largest value it can report. Stronger motion is cut off there. Shaking that is cut off
on one side also shifts the average, so even gravity then reads too low.

![Saturation: clean data, and the same with this error](images/imu/Saturation.webp)

```yaml
# adis16448, gyro
- Saturation: {limit: 1000 deg/s}
```

- `limit`: the largest reading, in both directions. Keep it before `Bandwidth`, since real sensors cut off
  first and filter later.

### Bandwidth

A filter in the sensor smooths fast changes. It takes away noise, but also makes the signal lag behind and
shrinks quick movements.

![Bandwidth: clean data, and the same with this error](images/imu/Bandwidth.webp)

```yaml
# adis16448, gyro
- Bandwidth: {cutoff: 330 Hz}
```

- `cutoff`: the frequency above which it takes most away.
- `order` (2): how sharply. 1 is gentle, 2 is steeper.

### Averaging

Some sensors read faster than they report, and send the average of the readings in between. Fast shaking
mostly disappears instead of turning into a false slow one.

![Averaging: clean data, and the same with this error](images/imu/Averaging.webp)

```yaml
# adis16448, gyro
- Averaging: {rate: 819.2 Hz}
```

- `rate`: how often the sensor takes a reading of its own.

### Quantization

The sensor reports whole steps, so slow changes look like stairs.

![Quantization: clean data, and the same with this error](images/imu/Quantization.webp)

```yaml
# adis16448, gyro
- Quantization: {step: 0.04 deg/s}
```

- `step`: the size of a step.

### MagneticDisturbance

Currents in motor cables, and steel in buildings, bridges and other cars, add a magnetic field that changes
along the way. A compass then points the wrong way. It needs `Environment`: set `magnetic_disturbance`, or
use `vehicles.car` or `vehicles.drone`.

![MagneticDisturbance: clean data, and the same with this error](images/imu/MagneticDisturbance.webp)

```yaml
# adis16448, mag
- MagneticDisturbance
```

It has no settings of its own. Keep it first in the list.

### SoftIron

Steel in the vehicle bends the Earth's field. When you turn in a circle the readings should draw a circle
too, but they draw an ellipse.

![SoftIron: clean data, and the same with this error](images/imu/SoftIron.webp)

```yaml
# adis16448, mag
- SoftIron: {distortion: {sigma: 3 %}}
```

- `distortion`: how much the field changes, as a fraction. A 3 x 3 matrix works too.

### HardIron

Magnets and magnetised steel in the vehicle, such as motors, add a fixed field that turns with it. The
circle is then off centre. Calibrating a compass means measuring this and `SoftIron`.

![HardIron: clean data, and the same with this error](images/imu/HardIron.webp)

```yaml
# adis16448, mag
- HardIron: {offset: {sigma: 10 uT}}
```

- `offset`: the added field.

### Transport

This is the way from the sensor to your program, and has a section of its own in the file. It never
changes the values. It changes the timestamps, delays packets and loses some, whose values are then NaN.

![Transport: when each packet is measured, and when it arrives](images/imu/Transport.webp)

```yaml
transport:
  clock_offset: {sigma: 1 ms}
  clock_drift: {sigma: 10 ppm}
  timestamp_jitter: 0.02 ms
  delay: 1 ms
  delay_jitter: 0.1 ms
  dropout: 0.1 %
  burst: 1
```

- `clock_offset`, `clock_drift`: the sensor's clock is off by a fixed time, and runs a little fast or slow.
- `timestamp_jitter`: how much each timestamp is off at random.
- `delay`, `delay_jitter`: how long a packet travels, and how much that varies.
- `dropout`: the share of packets that are lost. Set it to 0 if your program can't handle NaN.
- `burst`: how many are lost in a row, on average.

Use `t` for the timestamps in the packets, `t_arrival` for when each arrived, `delivered` for which did, and
`received()` for only those.

## How close is it to a real sensor?

**Noise and drift: checked.** A BMI160 lay still for 111 hours in the
[TUM VI benchmark](https://cvg.cit.tum.de/data/datasets/vi-dataset) (Schubert et al., CC BY 4.0).
The model was fitted to the first half and tested on the second. Its Allan deviation was typically
within 2 to 14 % of the real one, depending on the axis, and at worst 37 % off, for averaging
times from 1 second to 4 hours. The effect of temperature came out within 10 % in both halves.

**Live: checked against recordings.** A live BMI160 passes the same test against the real one, with the same
limits. The live GNSS errors have the same size and speed as those for a recording, and so does the
shaking. How many steps you pass at once makes no difference.

**Motor speeds: measured on one drone.** `MotorVibration` spreads the shaking around the motor speed, a
little less than on a [hexacopter](https://doi.org/10.5281/zenodo.7648996) (CC BY 4.0). Its six motors differed
by about 10 % in hover, and each wandered by about 5 % within 0.6 s. That drone logged too slowly to show
two and three times the motor speed, so the strength of those is assumed. The model clips before it filters,
as real chips do, so heavy shaking can hide part of gravity. No open recording was found to check how much.

**Drone vibration: measured on 55 drones.** Flight controllers with ArduPilot log how hard they shake
([106 flights](https://doi.org/10.5281/zenodo.11525490), CC BY 4.0). The median drone shook by 7.4, 8.4
and 13.4 m/s² (forward, left, up), and the middle 80 % by 2 to 28 m/s². Within a flight, it did not grow
with throttle. People often share a log because something was wrong, so these are probably rougher than
most. So the model gives less: 5, 5.5 and 8.5 m/s². The half of the drones used for fitting, without
those above ArduPilot's limit of 30 m/s², had a median of 5.5, 5.5 and 8. The 22 such drones kept aside
shook more, by 7.9, 9.5 and 14.9 m/s². The logs don't say how much the gyro shakes. A
[hexacopter](https://doi.org/10.5281/zenodo.7648996) (CC BY 4.0) shook it by about 0.28, 0.22 and 0.06
rad/s, after undoing its own filter, and [another drone](https://registry.opendata.aws/m3ed) by 0.07, 0.10 and 0.05, and
`vehicles.drone` gives 0.10, 0.13 and 0.07. A sensor beside the camera of a large survey drone
([recording](https://doi.org/10.5281/zenodo.8092129), CC BY 4.0) shook by only 1.0, 2.8 and 1.6 m/s²,
which is a `strength` of about 0.3.

**Temperature: partly checked.** The same BMI160 recording shows a curved response, and an
accelerometer bias that is about 0.2 mg different when heating than when cooling. Both halves of the
recording agree on this for two of the three accelerometer axes.

**Road vibration: measured on 16 cars for paved roads.** `vehicles.car` is set a little below the
typical one. Twelve small and medium cars drove 20 laps each with a sensor on the dashboard
([JRC recordings](https://doi.org/10.5281/zenodo.4046765), Baldini et al., CC BY 4.0). They shook by 0.39,
0.28 and 0.59 m/s² (forward, left, up; medians). The others were an SUV over 150 km
([Boreas Road Trip](https://registry.opendata.aws/boreas/), CC BY 4.0), one car in
[TwinIMU](https://doi.org/10.5281/zenodo.24505925), and two in
[comma2k19](https://github.com/commaai/comma2k19) (MIT). Up and down shaking was 0.33 to 0.67 m/s², and
`road="paved"` gives 0.43. Shaking above 30 Hz comes from the last four cars only. A roof
rack full of sensors on the UrbanNav car (see [GNSS](gnss.md#how-close-is-it-to-a-real-sensor)) shook more than twice as much, mostly
at 15 Hz. Use `RoadVibration(..., strength=...)` for a mount like that.

**Other roads: assumed.** No open recording of a car on a road noted as gravel, cobblestone or dirt was
found. `gravel` is twice paved, as the SUV's roughest stretch shook it 2.5 times as much. `cobblestone`
is 2.1 times paved, since car seats on cobblestones [shook 2.1 times as much](https://www.mdpi.com/2076-3417/12/8/4033)
as on a motorway. `dirt` is 3 times paved: poor dirt roads are [about four times as
rough](https://documents1.worldbank.org/curated/en/851131468160775725/pdf/multi-page.pdf), but people drive
slower on them. A bad road can easily be twice as rough as these. Pass your own numbers as `road` if you
have them.

**Magnetometer in a car: roughly checked.** The field along the road varied by about 0.6, 0.6 and
1.0 µT on the twelve dashboards, and by 0.5 to 6 µT, typically 1.2, in race cars
([recordings](https://doi.org/10.5281/zenodo.24283333), CC BY 4.0), over about a second. The offset in the race
cars was 1 to 65 µT per axis, typically 14.

**Speed bumps: measured on the twelve cars.** Over three different bumps the dashboards shook with peaks of
6.5, 1.5 and 10 m/s² (forward, left, up; medians) and nodded by 0.2 rad/s, below 30 Hz. `bumps` gives
about 10 % less. An SUV with its dampers off also reached 10 m/s², at 5 m/s
([recording](https://doi.org/10.5281/zenodo.15210920), CC BY 4.0).

**Landings: measured on one drone.** In eight normal landings of a hexacopter
([recording](https://doi.org/10.5281/zenodo.7648996), CC BY 4.0) the knock was 0.33 to 1.32 g, lasted
45 to 98 ms and rang at about 6 Hz. `landing` gives 0.6 g. The flight controller had probably smoothed
these, so the real peaks are higher. No open recording of a hard landing was found; for one, use
`landing=vehicles.Landing(time, peak=...)`. The turning during a landing is not included.

**The default IMU: from its datasheet.** No open recording of a still ADIS16448 was found, so its slow
drift is an estimate from another sensor.

**Scale and misalignment: a few sensors.** 100 LSM6DSR accelerometers read 0.4 % low to 1.7 % high
([Polytechnic of Turin](https://iris.polito.it/retrieve/handle/11583/2987064/700370)), which fits the
0.5 to 1.3 % in the files. For gyros there are only single units: an LSM6DSO16IS was up to 3.6 % off, and
the BMI160 of TUM VI 2 to 9 %. The files say 1 %, so some real gyros are clearly worse. Axes were 0.4° to
0.7° off square on those that were measured.

**Warm-up: one sensor.** After three cold starts an LSM6DSO16IS warmed by 2.4 to 2.8 °C over about
17 minutes, and drifted by 0.01 to 0.03 deg/s and up to 1.1 mg. The files give about the same.

**Not checked:** nonlinearity and supply voltage of these sensors. The first follows datasheets. Two
others were straight to within 0.05 %. For the second, only old analogue gyros have been published.

### Assumed values for the IMU

Some values are in no datasheet, and no public recording of that sensor shows them. They are marked
`assumed` in the files, and set a little **below** what similar sensors showed, so the noise is more
likely too small than too large. If you have a recording from the last column, please open an issue.

| Error | Files | Value | Where it comes from | What would settle it |
|---|---|---|---|---|
| `BiasInstability` | bmi088 | 5 deg/h, 40 µg | BMI160: 5.7 to 13.4 deg/h, 32 to 75 µg | Sensor lying still for 3 hours or more |
| | adis16448 mag | 0.05 mgauss | [RM3100 lying still for months](https://doi.org/10.5281/zenodo.7814818): under 0.08 mgauss on the quietest nights | Same, away from people and metal |
| `RandomWalk` | adis16448 | 0.25 deg/h/√s, 0.015 mg/√s | BMI160, scaled by the in-run stability of both. An older sensor of the family may drift several times faster | Still for 10 hours or more |
| | bmi088 | 0.08 deg/h/√s, 1.5 µg/√s | BMI160: 0.1 and 1.4 to 3.2 | Same |
| | adis16448 mag | 1 µgauss/√s | The same RM3100: under 1.6 | Same |
| `Ramp` | all | 0.1 to 0.2 deg/h per hour, 5 µg/h (accel of bmi160 is measured) | BMI160: 0.05 to 0.4 deg/h per hour, 9 to 12 µg/h | Still for days, with temperature logged |
| | adis16448 mag | 0.01 mgauss/h | A guess | Same |
| `TemperatureCurve` | adis16448, bmi088 | At 60 °C, a tenth to a quarter of the straight-line effect | BMI160, scaled down | Still in an oven, over the full temperature range |
| `ThermalHysteresis` | all; accel of bmi160 is measured | 1 deg/h, 20 to 25 µg, 0.015 mgauss | BMI160, scaled by temperature effect | Same oven, heated and then cooled |
| `WarmUp` | all | The effect of 2 °C, fading over 15 minutes | LSM6DSO16IS warmed by 2.4 to 2.8 °C after power-on | Still, recorded from a cold start |
| `ScaleAsymmetry` | all | 0.05 % | LSM6DSO16IS gyro against a better one: 0.06 % | Turntable, both directions |
| `SizeEffect` | all | 1 mm | Size of the chips | Fast spinning on a turntable |
| `VibrationRectification` | all | 0.0005 deg/s/g², 1 mg/g² | Datasheets of [three gyros](https://www.analog.com/en/resources/technical-articles/gyro-mechanical-performance.html): 0.0001 to 0.005. [ADXL355](https://www.analog.com/media/en/technical-documentation/data-sheets/adxl354_adxl355.pdf): under 64 mg/g². [MPU-9250 on a shaker](https://doi.org/10.5281/zenodo.3885131), along one axis: under 0.0001 and 0.1 | The same sensor on a shaker table, along all axes |
| `SupplyBias` | bmi088 accel, bmi160 | 2 mg/V, 0.03 deg/s/V | Datasheets of the other two sensors | Still, while the supply voltage changes |
| `SupplyScale` | adis16448, bmi088 accel | 0.01 %/V | BMI160 datasheet | Turntable, while the supply voltage changes |
| `ScaleFactor` | bmi088 accel | 0.5 % | 100 LSM6DSR: 0.4 % low to 1.7 % high; BMI160 datasheet: 1.3 % | Still, resting on each of its six sides |
| `FrameMisalignment` | gyro of bmi088, bmi160 | 0.4°, 0.15° | Accelerometer in the same chip: 0.5°, 0.17° | Turntable, about each axis |
| `HardIron`, `SoftIron` for a car | adis16448 | 15 µT, 3 % | Race cars: 1 to 65 µT per axis, typically 14. The distortion is that of a drone | The same, for your own car |
| Magnetic field along the road | `vehicles.car` | 1 µT, changing over 1 s | Twelve dashboards on a quiet road: 0.6 to 1.0 µT. Race cars: 1.2 µT | Magnetometer on a car in a city, with a reference for its heading |
| Sideways part of a landing | `vehicles.drone` | Up to a third of the knock | A guess | Landings, with the IMU fixed to the frame |
| Gravel, cobblestone and dirt roads | `vehicles.car` | 2, 2.1 and 3 times paved | See above | IMU in several cars on roads of a known kind |
| Second and third harmonic | `MotorVibration` | 0.3 and 0.1 of the first | A guess | IMU log of a drone at 1 kHz or more, with its motor speeds |
| `HardIron`, `SoftIron` for a drone | adis16448 | 10 µT, 3 % | Settings of 756 compasses in [ArduPilot logs](https://doi.org/10.5281/zenodo.11525490): typically 6 to 12 µT per axis, 5 % and 2 % | Your own vehicle, turned in all directions |
| Timestamp jitter, lost packets | all | 0.02 ms, 0.1 % | [TwinIMU](https://doi.org/10.5281/zenodo.24505925)'s logger: 0.002 ms, none. Log of a [hexacopter](https://doi.org/10.5281/zenodo.7648996): 0.3 ms, 8 % | A log of your own system |
| Clock drift | all | 10 ppm | Quartz clocks are usually sold as within 20 ppm | Same, against a GPS clock |
| Clock offset, delay | all | 1 ms, 1 ms ± 0.1 ms | A guess | Same, with a trigger signal |

Sources: BMI160 from TUM VI; LSM6DSO16IS from
[TwinIMU](https://doi.org/10.5281/zenodo.24505925) (Tognocchi et al., CC BY 4.0).

### Left out of the IMU

- **Spikes**, single readings that are far off. They depend on the wiring more than on the sensor.
- **Magnetometer hysteresis**, too small to notice in the Earth's field.
- **Ageing, humidity and loud sound**, which can shift the bias, and lasting shifts after a hard
  knock. No recording was found to model them.
