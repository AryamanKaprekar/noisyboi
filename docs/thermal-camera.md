# Thermal camera

Everything sends out heat radiation, and warm things more than cold ones. A thermal camera makes a picture
of it. It needs no light, so people and animals stand out at night. Its pixels are tiny plates that
warm up and cool down, which explains most of its errors.

| Word | Meaning |
|---|---|
| Emissivity | How well a surface sends out heat, 0 to 1. Skin, clothes, asphalt, plants and paint are about 0.95. Bare metal is 0.1 to 0.3 and mirrors its surroundings instead |
| Noise (NETD) | The smallest difference in temperature that stands out from the noise, such as 20 mK (0.02 °C) |
| Correction | Each pixel slowly starts to read high or low, which looks like grain and stripes. Every few minutes the camera closes a shutter, which you can hear click, and starts afresh. The image freezes meanwhile |
| Gray picture | The camera spreads its 256 grays over whatever is in view. When something hot appears, all else can change its gray. Use `temperature` or `raw` if this is a problem |

- **Glass is opaque.** A thermal camera can't look through a window or windshield. Give glass the
  temperature of its surface in your image.
- **The sky is cold**: from about -40 °C when clear to near that of the air under clouds. Put this in your
  image, with infinite `depth`.
- If your simulator has no temperatures, choose one for each kind of object. For a night at 5 °C, for
  example: road 7, plants 4, buildings 8, clothes 15, faces 32, tires of a moving car 25 °C.

The file has three sections: `light` for the air and the lens, `pixels` for the sensor, and `image` for the
gray picture. Numbers in kelvin hold for something at 25 °C. The same noise counts for more degrees on
colder things, as they send out less.

```python
from noisyboi import Environment, load

thermal = load("boson_plus_640")
shot = thermal.apply(t, temperature, depth=depth, env=Environment(air_temperature=5), seed=1)
shot.image.values  # gray picture from 0 to 255, warm is bright
shot.temperature.values  # what the camera believes, in degrees C
```

`examples/thermal.py` looks for a person at night, in clear air and in fog.

## Models

| File | Sensor |
|---|---|
| `boson_plus_640` | FLIR Boson+ 640; start with this one for cars and drones. Its noise was compared with a real one |
| `lepton_3_5` | FLIR Lepton 3.5, with only 160 x 120 pixels, for small robots |
| `pir_uc_605` | InfraTec PIR uc 605, an industrial one with noise measured on a real one |

## Input

Pass one image at a time:

| Input | Shape | Meaning | If you leave it out |
|---|---|---|---|
| `t` | one number | seconds since the camera was switched on | required |
| `temperature` | (h, w) | °C of each surface | required |
| `emissivity` | one number, or (h, w) | how well a surface sends out heat ([see below](#thermal-camera)) | `temperature` is what each surface looks like |
| `previous` | the last result | the camera remembers when it corrected its pixels, freezes while it does, and adapts its contrast slowly. `burst` can lose several frames in a row | each frame stands alone |
| `correct` | `True` | close the shutter now | only when it is due |
| `depth`, `focal`, `velocity`, `turn_rate`, `flow`, `unit` | | as for a camera | as for a camera. Without `depth`, clear air takes no heat away either |

An image with more pixels than the sensor is averaged down to the sensor's own width, so the result is
smaller. This is worth it: small warm things then fade as they do in reality.

Recorded data already contains one sensor's noise, so use simulated or heavily smoothed data.

## Errors

"Needs `Environment`" means that an error only shows up once you describe the
[surroundings](surroundings.md#thermal-camera). mK is a thousandth of a kelvin, and one kelvin (K) is as much as one
°C.

| Where it comes from | Errors |
|---|---|
| The sensor itself (`intrinsic`) | [LensDistortion](#lensdistortion), [LensBlur](#lensblur), [ThermalHalo](#thermalhalo), [ThermalGain](#thermalgain), [ThermalNoise](#thermalnoise), [ThermalLines](#thermallines), [ThermalAccuracy](#thermalaccuracy), [DeadPixels](#deadpixels) |
| Its surroundings (`environment`) | [ThermalHaze](#thermalhaze), [ThermalRain](#thermalrain), [ThermalSnow](#thermalsnow), [ThermalDirt](#thermaldirt), [ThermalDrops](#thermaldrops), [PixelDrift](#pixeldrift), [ColumnDrift](#columndrift), [RowDrift](#rowdrift), [ShadingDrift](#shadingdrift) |
| Its electronics and program (`system`) | [RollingShutter](#rollingshutter), [ThermalLag](#thermallag), [Sharpen](#sharpen) |

Below, the left picture is clean and the right one is the same with only this one error. White is warm.
Those of an even wall enlarge the contrast enormously: the title says how many kelvin there are from black
to white. For comparison, a person is about 20 K warmer than a cold street. `Compression`, which
is [described for the camera](camera.md#compression), works here too.

### ThermalHaze

Air takes away some heat and adds its own, so distant things look as warm as the air. In thick fog, heat gets no
further than light. In thin fog it gets much further. It needs `depth`, and `Environment`: set `fog_visibility`,
`dust_visibility`, `rain`, `snow`, `air_temperature` or `air_humidity`.

![ThermalHaze: clean data, and the same with this error](images/thermal-camera/ThermalHaze.webp)

```yaml
# boson_plus_640, light
- ThermalHaze
```

- `thick` (300 m), `thin` (600 m): the visibility below which heat gets no further than light, and above which it
  gets `better` (4) times as far.
- `dust` (2): how many times further heat gets than light through dust.
- `rain`, `rain_power`, `snow`, `snow_power`, `wet_snow`, `wet_snow_power`: the loss in rain and snow, as in
  [`Haze`](camera.md#haze).

### ThermalRain

Drops near the camera are as warm as the air and leave faint streaks. Even a cloudburst hardly shows. It needs `Environment`: set
`rain`.

![ThermalRain: clean data, and the same with this error](images/thermal-camera/ThermalRain.webp)

```yaml
# boson_plus_640, light
- ThermalRain
```

- `nearest`, `most`, `number`, `slope`, `slope_power`, `smallest`, `largest`: as for
  [`RainStreaks`](camera.md#rainstreaks). `brightness` does nothing here, since the air sets how warm drops are.

### ThermalSnow

Flakes near the camera are never warmer than 0 °C, so they are dark spots in front of anything warm. It
needs `Environment`: set `snow`.

![ThermalSnow: clean data, and the same with this error](images/thermal-camera/ThermalSnow.webp)

```yaml
# boson_plus_640, light
- ThermalSnow
```

- `nearest`, `most`, `water`, `smallest`, `largest`, `fall_speed`: as for
  [`SnowFlakes`](camera.md#snowflakes). `brightness` does nothing here, since the air sets how cold flakes are.

### RollingShutter

Each row is read a little later than the one above, so upright things lean over when the camera turns. It
needs `velocity`, `turn_rate` or `flow`.

![RollingShutter: clean data, and the same with this error](images/thermal-camera/RollingShutter.webp)

```yaml
# boson_plus_640, light
- RollingShutter
```

It has no settings of its own.

### ThermalLag

Each pixel is a tiny plate that needs about a hundredth of a second to warm up and cool down. Whatever
moves drags a tail behind it. It needs `velocity`, `turn_rate` or `flow`.

![ThermalLag: clean data, and the same with this error](images/thermal-camera/ThermalLag.webp)

```yaml
# boson_plus_640, light
- ThermalLag
```

- `samples` (16): how many moments are averaged. More is smoother and slower.

How long the pixels take is `time_constant` in the file.

### ThermalDirt

Dirt on the lens hides heat and sends out its own. The image gets flatter, in soft patches. It needs
`Environment`: set `lens_dirt`.

![ThermalDirt: clean data, and the same with this error](images/thermal-camera/ThermalDirt.webp)

```yaml
# boson_plus_640, light
- ThermalDirt
```

- `patchiness` (0.6): how much the patches differ.

### ThermalDrops

Heat doesn't pass through water. Each drop on the lens is a blurred spot as warm as the air. It needs
`Environment`: set `lens_drops`.

![ThermalDrops: clean data, and the same with this error](images/thermal-camera/ThermalDrops.webp)

```yaml
# boson_plus_640, light
- ThermalDrops
```

- `size` (0.05): their typical radius, as a share of the height of the image.
- `spread` (0.45): how much their sizes differ.
- `core` (0.5): the share of a drop that is fully opaque, before it fades out to the edge.

### LensDistortion

The lens bends straight lines, most of all near the edges.

![LensDistortion: clean data, and the same with this error](images/thermal-camera/LensDistortion.webp)

```yaml
# boson_plus_640, light
- LensDistortion: {k1: -0.02}
```

- `k1`, `k2`, `k3` (0): the bending, with the same meaning as in OpenCV and ROS.
- `red`, `blue` (0): only for a camera with colors.

### LensBlur

No lens is perfectly sharp. With so few pixels, small warm things fade into what is around them.

![LensBlur: clean data, and the same with this error](images/thermal-camera/LensBlur.webp)

```yaml
# boson_plus_640, light
- LensBlur: {center: 0.5, corners: 0.8}
```

- `center`, `corners`: how blurred the image is there, in pixels.

### ThermalHalo

Some heat scatters in the lens. Something very hot, such as a flame or an exhaust, seems to warm whatever is around
it.

![ThermalHalo: clean data, and the same with this error](images/thermal-camera/ThermalHalo.webp)

```yaml
# boson_plus_640, light
- ThermalHalo: {share: 1 %}
```

- `share`: how much of the heat scatters.
- `size` (0.05): how far, as a share of the height of the image.

### ThermalGain

Some pixels react more strongly to heat than others. The camera corrects this for things as warm as its own
shutter, so the grain comes back on things that are much hotter or colder.

![ThermalGain: clean data, and the same with this error](images/thermal-camera/ThermalGain.webp)

```yaml
# boson_plus_640, pixels
- ThermalGain: {sigma: 0.07 %}
```

- `sigma`: how much pixels differ.

### PixelDrift

After each correction, the pixels slowly start to read high or low again, each in its own way. This leaves a fixed
grain that grows until the next click of the shutter.

![PixelDrift: clean data, and the same with this error](images/thermal-camera/PixelDrift.webp)

```yaml
# boson_plus_640, pixels
- PixelDrift: {after: 8 mK, time: 0.9 mK/sqrt(s), heat: 10 mK/K}
```

- `after`, `fixed`, `time`, `heat`: see [how the pattern grows](#how-the-fixed-pattern-grows).

### ColumnDrift

Each column of pixels has its own amplifier, which drifts too. This leaves upright stripes, the most typical
flaw of a thermal image.

![ColumnDrift: clean data, and the same with this error](images/thermal-camera/ColumnDrift.webp)

```yaml
# boson_plus_640, pixels
- ColumnDrift: {after: 6 mK, time: 0.6 mK/sqrt(s), heat: 4 mK/K}
```

- `after`, `fixed`, `time`, `heat`: see [how the pattern grows](#how-the-fixed-pattern-grows).

### RowDrift

The same for rows, as level stripes.

![RowDrift: clean data, and the same with this error](images/thermal-camera/RowDrift.webp)

```yaml
# boson_plus_640, pixels
- RowDrift: {after: 6 mK, time: 0.3 mK/sqrt(s)}
```

- `after`, `fixed`, `time`, `heat`: see [how the pattern grows](#how-the-fixed-pattern-grows).

### ShadingDrift

The camera also sees the heat of its own housing and lens. As it warms up, wide soft patches and brighter or darker
corners appear.

![ShadingDrift: clean data, and the same with this error](images/thermal-camera/ShadingDrift.webp)

```yaml
# boson_plus_640, pixels
- ShadingDrift: {after: 20 mK, time: 2 mK/sqrt(s), heat: 100 mK/K}
```

- `after`, `fixed`, `time`, `heat`: see [how the pattern grows](#how-the-fixed-pattern-grows).
- `corners` (0.8), `patches` (0.6): how much each makes up. Their squares should add up to 1.

### ThermalNoise

Every reading varies a little from frame to frame. This is the number that datasheets call NETD.

![ThermalNoise: clean data, and the same with this error](images/thermal-camera/ThermalNoise.webp)

```yaml
# boson_plus_640, pixels
- ThermalNoise: {sigma: 18 mK, spread: 0.04, corners: 0.84, kept: 0.05, memory: 0.5 s}
```

- `sigma`: the noise.
- `spread`: how much pixels differ.
- `corners`: how much of the heat reaches the corners through the lens. Less gives more noise there.
- `kept`, `memory`: this share of the noise changes slowly, over about this time, so frames in quick succession are alike.

### ThermalLines

Pixels that are read together share some noise, so faint stripes flicker over the image.

![ThermalLines: clean data, and the same with this error](images/thermal-camera/ThermalLines.webp)

```yaml
# boson_plus_640, pixels
- ThermalLines: {rows: 6.4 mK, columns: 2 mK, image: 1 mK}
```

- `rows`, `columns`, `image`: how much a whole row, a whole column and the whole image vary.

### ThermalAccuracy

The camera reads all of the image too warm or too cold, by a degree or two. That doesn't matter for finding a person, but
it does for measuring fever.

![ThermalAccuracy: clean data, and the same with this error](images/thermal-camera/ThermalAccuracy.webp)

```yaml
# boson_plus_640, pixels
- ThermalAccuracy: {offset: {sigma: 1.5 K}, scale: {sigma: 1 %}, heat: {sigma: 0.2 K/K}}
```

- `offset`: the error at the temperature of the camera, the same for everything.
- `scale`: what comes on top for each degree that something is hotter than the camera.
- `heat`: what comes on top for each degree that the camera has warmed since its last correction.

### DeadPixels

Some pixels don't work. The camera knows most of them and fills them in from their neighbors. The few that it
missed are dots that never move.

![DeadPixels: clean data, and the same with this error](images/thermal-camera/DeadPixels.webp)

```yaml
# boson_plus_640, pixels
- DeadPixels: {share: 0.3 %, missed: 1 ppm, error: 3 K}
```

- `share`: how many don't work.
- `missed`: how many the camera has missed.
- `error`: by how much these are off.

### Sharpen

The camera makes edges stand out in the gray picture. Thin bright and dark lines appear beside them.
`temperature` stays as it is.

![Sharpen: clean data, and the same with this error](images/thermal-camera/Sharpen.webp)

```yaml
# boson_plus_640, image
- Sharpen: {amount: 0.3}
```

- `amount`: how strongly.
- `radius` (1): how wide, in pixels.

The `transport` section adds the clock, the delay and lost packets, with the same settings as
[for the IMU](imu.md#transport). A lost packet is a whole frame. For `burst`, pass the last result as `previous`,
also if that frame was lost.

### How the fixed pattern grows

`PixelDrift`, `ColumnDrift`, `RowDrift` and `ShadingDrift` have the same settings. They add up as the root of
the sum of squares.

- `after`: what is left right after a correction. It differs each time.
- `fixed` (0): what no correction removes.
- `time`: what grows with the square root of the time since the last correction.
- `heat`: what grows with each degree that the camera has warmed up or cooled down since the last
  correction.

Pass `previous`, so that the camera knows when it last corrected itself.

## How close is it to a real sensor?

Temperatures become radiation by Planck's law, the errors are added to that, and the camera turns the sum
back into temperatures.

**Noise of `pir_uc_605`: checked.** [Rackwitz et al.](https://doi.org/10.5281/zenodo.20486757) (CC BY 4.0)
filmed a small wind turbine blade in front of a warm plate, on three days. The values come from the first day, except that
the grain that no correction removes (14 mK) needed the second day too. The comparison uses the still plate.
The third day was looked at only once, at the end.

| On the plate, model divided by real | Second day | Third day |
|---|---|---|
| Noise of a pixel, between frames in a row | 0.99 to 1.00 | 1.01 |
| Noise of a pixel, between frames 0.08 s apart | 0.95 to 0.96 | 0.97 |
| Noise of a pixel, between frames 0.8 s apart | 0.98 to 1.00 | 1.00 to 1.01 |
| Fixed grain | 0.99 to 1.06 | 0.99 to 1.01 |
| Noise of columns, of rows | 0.84 to 0.89, 0.95 to 0.99 | 0.94 to 0.96, 0.98 to 0.99 |
| Jumps of the whole image | 0.75 to 1.11 | 0.57 to 0.79 |

Part of the noise is the same in frames 40 ms apart, probably because the camera smooths over time.

**Tails behind moving things: checked** on the same camera. The turning blade leaves the exponential tail of
the model. It fits a time constant of 12.8 ms on the first day, and 11.9 ms on the third day at a higher speed. The
file has 12.5 ms, between the two.

**Noise of `boson_plus_640`: checked, but only in relation to the datasheet.** Two of these cameras filmed a plain
wall for 20 seconds, 2.7 s after a correction
([Ramanagopal et al.](https://huggingface.co/datasets/mani-ramanagopal/subtle-heat-flows), CC BY 4.0, needs a login).
The recording has no temperatures. So the noise of a pixel is taken to be the 20 mK of the datasheet, and
everything else follows from that. If a camera is better or worse, all of these grow or shrink together. The values come from the first 10 s
of the first camera. The other 10 s were looked at only once, at the end:

| On the wall, model divided by real | Last 10 s |
|---|---|
| Noise of a pixel, between frames in a row and 8 s apart | 0.97 |
| Fixed grain | 1.06 |
| Fixed stripes, upright and level | 0.93 to 0.95, 0.96 to 0.97 |
| New noise of columns, of rows | 0.96, 1.00 |
| Slow change of columns over 8 s | 0.46 |
| Jumps of the whole image | 0.98 |

So upright stripes wander too little. The wall had no large patches of known temperature, so shading is not
checked. How the stripes and the grain grow after the first 20 s is a guess that continues what was seen.

The second camera had the grain of the first, within 10 %. It ran with the camera's own noise filters
on, which is how FLIR ships the older Boson, and probably this one. On the still wall they left a third of the noise,
which then changed slowly. The file is for filters off, as the recording doesn't show what they do when
things move. For a camera that stands still, use
`ThermalNoise: {sigma: 5.5 mK, spread: 0.04, corners: 0.84, kept: 1, memory: 0.25 s}`, leave out `ThermalLines` and
halve `ColumnDrift` and `RowDrift`.

**`lepton_3_5`: not checked.** Noise, time constant, range and correction times come from its datasheet,
and the rest is assumed. Public recordings of a Lepton are only compressed pictures. For the Boson+, the
time constant, range and correction times are also only from the datasheet.

**Not checked:** weather, dirt, warming up, dead pixels and the gray picture. Loss in clear air follows
[FLIR's formula](https://rdrr.io/github/gtatters/Thermimage/man/raw2temp.html). For fog,
[FLIR](https://www.flir.com/discover/rd-science/can-thermal-imaging-see-through-fog-and-rain/) says
that heat gets about four times as far as light at 610 m visibility, and no further at 300 m or less. The
model fades from one to the other.

### Assumed values for the thermal camera

These are marked `assumed` in the files, and set a little **below** the error to expect. If you have a
recording from the last column, please open an issue.

| Error | Value | Where it comes from | What would settle it |
|---|---|---|---|
| `PixelDrift`, `ColumnDrift` of `lepton_3_5` | 15 mK, 8 mK after a correction | Below those measured on the PIR uc 605 | An even wall for 10 minutes, raw |
| `ShadingDrift` | 20 to 40 mK, and 0.1 to 0.15 K for each kelvin | Guesses | The same while the camera warms up |
| `ThermalAccuracy` | 1.5 K and 1 % | The datasheets say within 5 K or 5 % | Water of known temperature |
| `ThermalGain` | 0.07 to 0.2 % | Guesses. For the Boson+, more would give too much grain on the wall, if that was at 22 °C | Even surfaces, cold and hot |
| `ThermalNoise` in the corners, `ThermalLines` of `lepton_3_5` | 0.8 of the heat, 4 mK | Guesses | An even wall |
| `DeadPixels` | 0.3 %, and 1 to 5 in a million missed | The datasheets allow 1 %. Neither Boson+ had a missed one | An even wall |
| `LensBlur`, `ThermalHalo` | 0.5 to 1 pixel, 1 % | The center of the Lepton is from its datasheet, the rest guesses | A slanted warm edge, and something hot |
| `LensDistortion` of the larger two | under 1 % | Guesses; depends on the lens | Your own calibration |
| `readout_time` | 16 to 35 ms | The time between two images inside the camera | A fast warm object |
| `correction_time` of the larger two | 0.3 to 0.5 s | The datasheet of the Boson+ says less than 1 s | A log of when the image freezes |
| `least_span`, `linear_share`, `settling` | 4 K, 20 %, 0.2 to 0.3 s | Guesses | Raw and gray picture of the same scene |
| Heat in dust | gets twice as far as light | A guess | Both kinds of camera in dust |
| Clock, delay, lost packets | 1 ms, 10 ppm, 15 to 40 ms, 0.1 % | Guesses, like those for the IMU | A log of your own system |

### Left out of the thermal camera

- **The sun**, which can leave a mark in the pixels for minutes. Put it in your image as something hot.
- **Reflections** of other objects. Shiny surfaces mirror only the sky.
- **Switching to the wider range** for fires. Set `range` yourself, together with a larger noise.
- **Wet surfaces**, which look colder and more even.
- **Focus** that changes with heat, and things that are too close.
- **Tails of lamps and flames that switch off.** Only motion leaves a tail.
- **Cooled thermal cameras**, which are faster and quieter.
