# Camera

A camera sensor is a grid of millions of tiny buckets. During the exposure, the light that falls into each sets
electrons free. The camera then counts them, turns the counts into numbers, and processes those into an
image that looks nice. Noise and mistakes come in at each of these steps.

| Word | Meaning |
|---|---|
| Exposure | How long the buckets collect light. Longer gives a brighter image with less noise, but more motion blur |
| Gain | How much the camera multiplies its readings in dim light. The noise gets multiplied too |
| Shutter | A global shutter exposes all rows at once. A rolling one, in most cheap cameras, starts each row a little after the one above |
| HDR | An HDR camera takes several exposures and joins them, to see into the shade and into the sun at once |
| Linear | Numbers in proportion to the light. In an ordinary image they are not: half the light gives about 188 of 255 |

```python
from noisyboi import Environment, load

camera = load("imx477")
shot = camera.apply(t, image, unit="left", env=Environment(illuminance=500), seed=1)
shot.image.values  # noisy image, whole numbers from 0 to 255
shot.raw.values  # what the sensor itself reads, before it becomes an image
```

`examples/camera.py` drives out of a tunnel into fog and rain. For an HDR camera, load `ar0231at` and pass
an image with lights above 1 and `linear=True`; `examples/hdr_camera.py` compares it with a single exposure.

## Models

| File | Sensor | Shutter |
|---|---|---|
| `imx477` | Raspberry Pi High Quality Camera; start with this one for drones and robots | rolling |
| `imx219` | Raspberry Pi Camera Module 2, small and noisy | rolling |
| `bfs_51s5c` | FLIR Blackfly S BFS-U3-51S5C, an industrial camera, as on the Boreas test car | global |
| `ar0231at` | onsemi AR0231AT, an HDR sensor for cars, 120 dB with three exposures | rolling |

## Input

Pass one image at a time:

| Input | Shape | Meaning | If you leave it out |
|---|---|---|---|
| `t` | one number | seconds since the camera was switched on | required |
| `image` | (h, w, 3) | red first; 0 to 255, or 0 to 1 | required |
| `linear` | `True` | `image` is proportional to the light: 1 is white, and lamps go far above | it is an ordinary image, so lamps are no brighter than paper |
| `unit` | name or number | which camera on the robot this is | two of the same kind get the same noise |
| `depth` | (h, w) | m along the view, infinite for the sky | no fog, and no haze from rain and snow |
| `focal` | one number | focal length of your image, in pixels | that of the real lens |
| `velocity`, `turn_rate` | (3,) | the camera's own motion, m/s and rad/s, forward, left and up | no motion blur or skew. `velocity` also needs `depth` |
| `flow` | (h, w, 2) | how fast each pixel moves right and down, pixels/s; use it if other things move | only the camera's own motion counts |
| `margin` | one number | pixels on each side of your image to cut off at the end ([see below](#wide-lenses-and-fast-turns)) | the last pixels repeat where something from beyond the edge should show |
| `leds` | (h, w) | 0, or a number for each LED lamp, such as a traffic light, the same in every frame | LEDs don't flicker |
| `previous` | the last result | makes auto exposure lag, as when you leave a tunnel, and lets `burst` lose several frames in a row | it adapts at once, and frames are lost one by one |
| `exposure`, `gain` | one number each | s, and 1 or more | auto exposure |

Use the same `seed` for every frame of a run: hot pixels stay in place and the noise is new each time.
Give each camera its own `unit`. Set `illuminance` in `Environment`, as it decides how much noise there
is. The image keeps the brightness of yours, unless there is too little light for that. If a frame is lost, `shot.delivered`
is False and the image is black. A real program would still show the frame before. Turn off the
noise, blur, lens effects and auto exposure of your simulator, or you get them twice. For images from CARLA, see
[the example converter](../examples/sim_converter/README.md).

An image smaller than the sensor counts as the whole view, scaled down, which averages most of the noise
away. For one cut out of the middle, set `smaller_images: cropped`. A frame takes about 1 s for each
megapixel, and up to 5 s on a laptop, so scale down where you can. If the lens bends the image, `camera.distort(points, shape)`
moves your labels along.

### Wide lenses and fast turns

A lens that bends the image, a rolling shutter and motion blur show things from just beyond the edge of your image. Render it
larger, and say by how much with `margin`:

```python
import numpy as np
from noisyboi import load

m = 60  # pixels on each side
focal = 960 / (2 * np.tan(np.radians(90) / 2))  # of the final image, 960 wide and 90 degrees
wide = 2 * np.degrees(np.arctan((960 + 2 * m) / 2 / focal))  # set your simulator to this angle
image = my_simulator.render(960 + 2 * m, 540 + 2 * m, wide)
shot = load("imx477").apply(0.0, image, focal=focal, margin=m, seed=1)  # 960 x 540
```

The built-in cameras see 51 to 81 degrees from left to right. The settings of `LensDistortion` belong to such a lens. For
a wider view, use those of your own lens.

### HDR

An HDR camera merges several exposures, so it takes up to three times as long. It only differs from
other cameras where the image goes above 1, and it needs `flow`, or your own motion, to show ghosts.
These can look pink or green, as the exposures are merged before the colors are balanced.

## Errors

"Needs `Environment`" means that an error only shows up once you describe the
[surroundings](surroundings.md#camera). The most important setting there is `illuminance`, the light on the scene:
the less there is, the more noise you see.

| Where it comes from | Errors |
|---|---|
| The sensor itself (`intrinsic`) | [LensDistortion](#lensdistortion), [LensBlur](#lensblur), [LensGlare](#lensglare), [Vignetting](#vignetting), [PixelGain](#pixelgain), [ShotNoise](#shotnoise), [ReadNoise](#readnoise), [RowNoise](#rownoise), [PixelOffset](#pixeloffset) |
| Its surroundings (`environment`) | [Haze](#haze), [RainStreaks](#rainstreaks), [SnowFlakes](#snowflakes), [LampFlicker](#lampflicker), [LedFlicker](#ledflicker), [LensDirt](#lensdirt), [LensDrops](#lensdrops), [SunVeil](#sunveil), [DarkCurrent](#darkcurrent), [HotPixels](#hotpixels) |
| Its electronics and program (`system`) | [RollingShutter](#rollingshutter), [MotionBlur](#motionblur), [Digitizer](#digitizer), [BlackCorrection](#blackcorrection), [DefectCorrection](#defectcorrection), [ShadingCorrection](#shadingcorrection), [WhiteBalance](#whitebalance), [Denoise](#denoise), [ToneMap](#tonemap), [Sharpen](#sharpen), [Compression](#compression) |

A file lists them in four sections: `light` for the air and the lens, `electrons` for the pixels,
and `color` and `image` for the processing before and after the brightness curve. The color filters and
filling in the missing colors are always there. The result of a camera doesn't list what each error
added, as that would take gigabytes: run it with and without one, and the other noise stays the same.

Below, the left picture is clean and the right one is the same with only this one error. Some enlarge the error
to make it visible, and then say so.

### Haze

Fog, dust, rain and snow fade distant things into the color of the sky. It needs `depth`, and `Environment`: set
`fog_visibility`, `dust_visibility`, `rain` or `snow`.

![Haze: clean data, and the same with this error](images/camera/Haze.webp)

```yaml
# imx477, light
- Haze
```

- `rain` (0.001076), `rain_power` (0.67): the light lost per metre in rain, `rain * mm/h ** rain_power`.
- `snow` (0.00555), `snow_power` (1.38): the same for dry snow.
- `wet_snow` (0.00388), `wet_snow_power` (0.72): the same for snow that melts as it falls.

### RainStreaks

Drops near the camera fall fast, so each leaves a faint streak. Most rain is hard to see in a real image, and
so it is here. It needs `Environment`: set `rain`.

![RainStreaks: clean data, and the same with this error](images/camera/RainStreaks.webp)

```yaml
# imx477, light
- RainStreaks
```

- `nearest` (0.3 m): no drop is closer than this.
- `brightness` (0.9): how bright a drop is, compared with the brightest tenth of the image.
- `number` (8000), `slope` (4.1), `slope_power` (-0.21): how many drops there are of each size. Heavier rain has
  larger ones.
- `smallest` (0.5 mm), `largest` (6 mm): their sizes.
- `most` (20,000): the most drops drawn in one image. Raise it for a cloudburst in a wide view, but it takes longer.

### SnowFlakes

Flakes are larger and slower than drops, so they are plain to see, and those near the lens are big soft
spots. It needs `Environment`: set `snow`.

![SnowFlakes: clean data, and the same with this error](images/camera/SnowFlakes.webp)

```yaml
# imx477, light
- SnowFlakes
```

- `nearest` (0.3 m), `brightness` (0.9), `most` (20,000): as for `RainStreaks`.
- `water` (0.5): the water in one flake, in mg. Less gives more flakes for the same mm/h.
- `smallest` (2 mm), `largest` (8 mm): their sizes.
- `fall_speed` (1 m/s): how fast they fall.

### LampFlicker

Lamps on mains power get brighter and darker 100 or 120 times a second. A rolling shutter shows this as bands
across the image, and a global one as frames of different brightness. It needs `Environment`: set
`flicker`, and `flicker_frequency` if it isn't 100 Hz.

![LampFlicker: clean data, and the same with this error](images/camera/LampFlicker.webp)

```yaml
# imx477, light
- LampFlicker
```

It has no settings of its own. An exposure of a whole number of flickers hides it, as in reality.

### LedFlicker

LED traffic lights and signs switch on and off too fast for the eye. A short exposure can miss the moment they are on, so a red
light looks dark. It needs `leds`, which marks these lamps in your image.

![LedFlicker: clean data, and the same with this error](images/camera/LedFlicker.webp)

```yaml
# imx477, light
- LedFlicker: {frequency: 100 Hz, spread: 10 %, share: 30 %}
```

- `frequency`: how often they switch.
- `spread`: how much lamps differ from that.
- `share`: how much of the time they are on.

### RollingShutter

Each row is exposed a little later than the one above. When the camera or an object moves sideways, upright
things lean over. It needs `velocity`, `turn_rate` or `flow`.

![RollingShutter: clean data, and the same with this error](images/camera/RollingShutter.webp)

```yaml
# imx477, light
- RollingShutter
```

It has no settings of its own. How long it takes from the first row to the last is `readout_time` in the file,
and 0 means a global shutter.

### MotionBlur

What moves during the exposure is smeared, most of all in dim light, when exposures are long. It needs
`velocity`, `turn_rate` or `flow`, or `angular_vibration` in `Environment` for a shaking camera.

![MotionBlur: clean data, and the same with this error](images/camera/MotionBlur.webp)

```yaml
# imx477, light
- MotionBlur
```

- `samples` (9): how many moments are averaged. More is smoother and slower.

### LensDirt

Dust and smears on the lens are far out of focus. You don't see the specks, but soft dark patches and a paler image. It
needs `Environment`: set `lens_dirt`.

![LensDirt: clean data, and the same with this error](images/camera/LensDirt.webp)

```yaml
# imx477, light
- LensDirt
```

- `scatter` (0.5): the share of the blocked light that spreads over the image instead of being lost.
- `patchiness` (0.6): how much the patches differ.

### LensDrops

Each drop on the lens is a tiny lens itself, and shows a small blurred picture of the whole scene, upside
down. It needs `Environment`: set `lens_drops`. Rain doesn't set it for you.

![LensDrops: clean data, and the same with this error](images/camera/LensDrops.webp)

```yaml
# imx477, light
- LensDrops
```

- `size` (0.03): their typical radius, as a share of the height of the image.
- `spread` (0.45): how much their sizes differ.
- `blur` (0.08): how blurred the picture in them is.
- `rim` (0.4): how dark their edge is.

### LensDistortion

The lens bends straight lines, most of all near the edges. Wide lenses make lines bulge outwards.

![LensDistortion: clean data, and the same with this error](images/camera/LensDistortion.webp)

```yaml
# imx477, light
- LensDistortion: {k1: -0.05, red: 0.0002, blue: -0.0002}
```

- `k1`, `k2`, `k3` (0): the bending, with the same meaning as in OpenCV and ROS. A negative `k1` gives a barrel shape.
- `red`, `blue`: how much larger these colors appear than green, which gives colored edges in the corners.

`camera.distort(points, shape)` moves your labels along.

### LensBlur

No lens is perfectly sharp, and all are less so in the corners.

![LensBlur: clean data, and the same with this error](images/camera/LensBlur.webp)

```yaml
# imx477, light
- LensBlur: {center: 0.8, corners: 1.5}
```

- `center`, `corners`: how blurred the image is there, in pixels of the sensor.

### LensGlare

Some light scatters inside the lens. Bright lamps get a halo, and the whole image gets a pale veil that
makes black look gray. Pass a `linear` image with lamps above 1, or lamps are no brighter than paper.

![LensGlare: clean data, and the same with this error](images/camera/LensGlare.webp)

```yaml
# imx477, light
- LensGlare: {halo: 1 %, veil: 1 %}
```

- `halo`, `veil`: the share of the light that goes into each.
- `size` (0.03): how wide the halo is, as a share of the height of the image.
- `far_share` (0.3), `far_size` (4): this share of the halo reaches so many times further.

### SunVeil

A low sun shines into the lens and lays a bright veil over the image, so that dark things disappear. It
needs `Environment`: set `sunlight` and `sun_direction`.

![SunVeil: clean data, and the same with this error](images/camera/SunVeil.webp)

```yaml
# imx477, light
- SunVeil: {strength: 0.15, angle: 15 deg}
```

- `strength`: the veil with the sun in the middle of the view, where 1 is white.
- `angle`: how quickly it fades as the sun moves out of view.

### Vignetting

The corners get less light than the middle.

![Vignetting: clean data, and the same with this error](images/camera/Vignetting.webp)

```yaml
# imx477, light
- Vignetting: {corners: 0.63}
```

- `corners`: the light there, compared with the middle.

### PixelGain

Some pixels are a little more sensitive than others, always the same ones. In a bright even area this looks
like fine grain that never moves.

![PixelGain: clean data, and the same with this error](images/camera/PixelGain.webp)

```yaml
# imx477, electrons
- PixelGain: {sigma: 0.5 %}
```

- `sigma`: how much they differ.

### DarkCurrent

Heat sets electrons free even without light. In long exposures or a hot camera, dark areas get brighter and noisier. It
grows with `temperature` in `Environment`. Most cameras take the average off again, see
[BlackCorrection](#blackcorrection).

![DarkCurrent: clean data, and the same with this error](images/camera/DarkCurrent.webp)

```yaml
# imx477, electrons
- DarkCurrent: {rate: 1 e/s, doubling: 7 degC, spread: 0.5}
```

- `rate`: electrons per second at 25 °C.
- `doubling`: this many degrees more give twice as much.
- `spread`: how much pixels differ.

### HotPixels

A few faulty pixels collect far more of this than the others. They show up as bright dots in the dark, always in the same
places. They grow with `temperature` in `Environment`.

![HotPixels: clean data, and the same with this error](images/camera/HotPixels.webp)

```yaml
# imx477, electrons
- HotPixels: {share: 20 ppm, rate: 100 e/s}
```

- `share`: how many pixels are like this. ppm is a millionth.
- `rate`, `doubling`: as for `DarkCurrent`.
- `spread` (1.2): how much they differ from each other.

Cameras replace the worst of them before they scale an image down. So if your image is smaller than the sensor, those that
[DefectCorrection](#defectcorrection) would find are left out here.

### ShotNoise

Light arrives as single photons, like rain on a roof, so equal pixels catch a different number. This is most
of the grain in a dim image, and no camera can avoid it.

![ShotNoise: clean data, and the same with this error](images/camera/ShotNoise.webp)

```yaml
# imx477, electrons
- ShotNoise
```

It has no settings, because it is a law of physics. More light helps: four times as much halves it.

### ReadNoise

Counting the electrons adds a little noise of its own. It matters in the darkest areas.

![ReadNoise: clean data, and the same with this error](images/camera/ReadNoise.webp)

```yaml
# imx477, electrons
- ReadNoise: {sigma: 1.49 e, later: 2.68 e, spread: 0.3}
```

- `sigma`: the noise before the amplifier, in electrons (e).
- `later`: the noise after it, which matters less at high gain.
- `spread`: how much pixels differ. A few are far noisier than the rest.

### RowNoise

The pixels of a row are read at the same time, so they share some noise. In the dark it shows as faint level
stripes that change with every frame.

![RowNoise: clean data, and the same with this error](images/camera/RowNoise.webp)

```yaml
# imx477, electrons
- RowNoise: {sigma: 0.1 e, later: 0.2 e}
```

- `sigma`, `later`: as for `ReadNoise`.

### PixelOffset

Each pixel, and each column, starts from a slightly different level. It is the same in every frame, and looks
like a faint pattern of upright stripes in the dark.

![PixelOffset: clean data, and the same with this error](images/camera/PixelOffset.webp)

```yaml
# imx477, electrons
- PixelOffset: {pixels: 0.3 e, columns: 0.05 e}
```

- `pixels`, `columns`: how much they differ, in electrons.

### BlackCorrection

Some pixels at the edge of the sensor are covered. The camera takes what they read off all others, so that black stays black in a
hot camera. Without it, the image gets a purple tint, as red and blue are turned up more than green. The grain of the
`DarkCurrent` stays.

![BlackCorrection: clean data, and the same with this error](images/camera/BlackCorrection.webp)

```yaml
# imx477, electrons
- BlackCorrection
```

- `share` (1): how much of the average it takes off.

### Digitizer

The camera turns electrons into whole numbers. What is too bright gets cut off at the highest number, so
clouds and lamps become plain white.

![Digitizer: clean data, and the same with this error](images/camera/Digitizer.webp)

```yaml
# imx477, electrons
- Digitizer: {bits: 12, black: 6.25 %}
```

- `bits`: 12 bits give 4096 steps.
- `black`: the number of a black pixel, as a share of the highest. It leaves room for noise below black.

### DefectCorrection

The camera replaces single pixels that stand out from all their neighbors. This removes hot pixels, but also
tiny lights such as stars.

![DefectCorrection: clean data, and the same with this error](images/camera/DefectCorrection.webp)

```yaml
# imx477, electrons
- DefectCorrection: {threshold: 30 e}
```

- `threshold`: how far a pixel must stand out, in electrons.
- `sigmas` (4): and by how many times the noise of the light.

### ShadingCorrection

The camera brightens the dark corners again. The noise there gets brighter too.

![ShadingCorrection: clean data, and the same with this error](images/camera/ShadingCorrection.webp)

```yaml
# imx477, color
- ShadingCorrection: {corners: 0.63, share: 0.5}
```

- `corners`: the light in the corners before, as in `Vignetting`.
- `share`: how much of the loss it makes up for.

### WhiteBalance

The camera guesses the color of the light, so that white looks white. The guess is a little off, which tints
the image.

![WhiteBalance: clean data, and the same with this error](images/camera/WhiteBalance.webp)

```yaml
# imx477, color
- WhiteBalance: {error: {sigma: 3 %}}
```

- `error`: how far red and blue are off, each on its own.

### Denoise

The camera smooths areas where it sees no detail. Grain turns into soft blotches of color, and fine
texture such as asphalt disappears.

![Denoise: clean data, and the same with this error](images/camera/Denoise.webp)

```yaml
# imx477, color
- Denoise: {strength: 0.4, color: 0.7}
```

- `strength`, `color`: how much, for brightness and for color. 0 is none.
- `read_noise` (3): how much noise it expects in the dark, in electrons.
- `window` (5), `color_window` (7): how many pixels across it averages.

### ToneMap

An HDR camera sees far brighter things than an image can show. It squeezes them in, so the sky keeps its
clouds, but contrast gets flat and lamps get dark halos.

![ToneMap: clean data, and the same with this error](images/camera/ToneMap.webp)

```yaml
# ar0231at, color
- ToneMap: {knee: 0.6, local: 0.5, radius: 2 %}
```

- `knee`: the brightness from which it squeezes, where 1 is white.
- `local`: how much this follows the surroundings of a pixel. More keeps detail in bright areas and gives
  stronger halos.
- `radius`: how far the halos reach, as a share of the width of the image.
- `begin` (1.25): an image without anything brighter than this stays as it is.

### Sharpen

The camera makes edges stand out. Thin bright and dark lines appear beside them.

![Sharpen: clean data, and the same with this error](images/camera/Sharpen.webp)

```yaml
# imx477, image
- Sharpen: {amount: 0.3, radius: 1}
```

- `amount`: how strongly.
- `radius`: how wide, in pixels.

### Compression

JPEG and video throw away detail to save space. This leaves small squares and smears around edges.

![Compression: clean data, and the same with this error](images/camera/Compression.webp)

```yaml
# imx477, image
- Compression: {quality: 93}
```

- `quality`: 1 to 100, as in most programs.

The `transport` section adds the clock, the delay and lost packets, with the same settings as
[for the IMU](imu.md#transport). A lost packet is a whole frame. For `burst`, pass the last result as `previous`,
also if that frame was lost.

Ghosts of an HDR camera, and the jump in noise between two exposures, have no entry, because they follow from
`exposures` and `exposure_ratio` in the file.

## How close is it to a real sensor?

The model counts the electrons in each pixel, adds the noise of the sensor, and then turns the readings
into an image as a camera does. This spreads the noise over neighboring pixels and colors, and makes
dark areas noisier than bright ones.

**Noise of `bfs_51s5c`: checked in daylight.** The [Boreas](https://arxiv.org/abs/2203.10168) test car
(CC BY 4.0) carries this camera. The comparison uses even patches in 8 to 12 frames in a row, averaged
over 4 x 4 pixels, as the published images went through JPEG. The noise comes from the maker's test and
was not fitted. Four drives showed that the images are `curve: linear` without a color matrix; with
that, the model has 0.83 to 1.16 times the real noise. Four other drives, looked at only once at the
end, gave 0.85 to 1.33 times, so the model is a little too noisy in bright areas.

**Night and dark areas of `bfs_51s5c`: checked** on three night drives of Boreas, while the car was parked. With
the JPEG and the black level of those images (see the file), the model has 0.66 to 1.26 times the real noise in
red and green, and 0.45 to 0.8 times in blue. These frames were looked at only once; the gain of the camera isn't
published and was fitted on others. In almost black areas JPEG removes most of the model's noise, but not of the real one.

**How noise looks after processing: partly checked** on smartphones. The
[SIDD](https://abdokamel.github.io/sidd/) dataset (MIT) has noisy photos beside clean ones, which are
averages of many. For each of 29 photos the amount of light was fitted on one half of its patches, and the
other half compared. Colors depend on the camera and the lamp, because `white_balance` also turns up
the noise. In the photos, red has 1.18 and blue 1.40 times the noise of green. With `imx219`, a sensor made
for phones, it is 1.30 and 1.34. With `imx477` in daylight, red has 1.83 times, as its red gain is much higher. Under
lamps red needs less gain and blue more, so set `white_balance` for your light (examples are in the file).
Blue noise is less alike between neighboring pixels than in the photos (0.4 to 0.5, real 0.64).

**Noise of `imx477`: measured by others** on [one camera](https://www.strollswithmydog.com/pi-hq-cam-sensor-performance/).
The tuning file of Raspberry Pi agrees with it on the electrons that a pixel holds, within 5 %. For `imx219`
that file is the only source, so its read noise is assumed. Dark corners, colors and black level of both
also come from these files.

**Merging of `ar0231at`: checked on another camera.** A [set of raw photos](https://zenodo.org/records/8169091)
(Ivo Ihrke, CC BY 4.0) shows one still scene at six exposure times on a Canon 5D Mark II. Noise was fitted on the left half of
two pairs. On the right half, two photos with a ratio of 16 were merged and compared with a third. In flat
patches the model has 0.95 to 1.02 times the real noise where the long exposure is used (324 patches), and
0.99 to 1.01 times where the short one is (692). A group of 73 patches at a tenth of full brightness gave
only 0.46, and none of them passed a stricter test for flatness, so the likely cause is detail in the
picture. No patch near the change between the two was flat enough to compare. The noise of the
AR0231AT itself comes from its [datasheet](https://datasheet.chipsmall.com/AR0231AT7C00XUEA0-DRBR/107759.pdf) and was
not measured, and no recording of ghosts or flickering LEDs was found that could be compared here.

**Finished images of `ar0231at`: too quiet in dark areas.** The [A2D2](https://www.a2d2.audi) test car (CC BY-ND 4.0) has
six cameras with this sensor, but with clear instead of green filters, and unknown processing and exposure.
`Sharpen` and `Denoise` follow one stop of the car. At two other stops, looked at only once, the model has
0.55 to 1.2 times the real noise in bright areas, but only 0.2 to 0.5 times in dark and medium ones, at an assumed
5,000 lux. With the earlier values it was 0.3 to 0.95 and 0.2 to 0.4. The real camera probably
captured far less light than the model assumes.

**Not checked:** everything else. Motion, rolling shutter, flicker, fog and shot noise follow from geometry
and physics. The look of rain, snow, drops, dirt, glare, sharpening and noise reduction is only
plausible.

### Assumed values for the camera

These are marked `assumed` in the files, and set a little **below** the error to expect, so the
noise is more likely too small than too large. If you have a recording from the last column, please
open an issue.

| Error | Value | Where it comes from | What would settle it |
|---|---|---|---|
| `ReadNoise` of imx219 | 1.8 and 2.5 electrons | Near the IMX477 | Dark frames at several gains |
| `ReadNoise` spread | 0.3 | [ELD](https://arxiv.org/abs/2003.12751) found long tails, without a number to use | 100 dark frames |
| `RowNoise` | 0.1 to 0.2 electrons | The same study describes it; none was seen on an IMX477 | Same |
| `PixelGain`, `PixelOffset` | 0.5 to 0.8 %, 0.3 to 0.5 electrons | Typical of modern sensors; offsets of [two sensors like the IMX250](https://pmc.ncbi.nlm.nih.gov/articles/PMC9783237) were larger | Photos of an evenly lit wall, and dark frames |
| `DarkCurrent`, `HotPixels` | 1 to 2 electrons/s, 20 to 50 in a million | Guesses. Both double every 7 °C | Dark frames of 1 s, cold and warm |
| `BlackCorrection` | all of the average | The [AR0231AT](https://datasheet.chipsmall.com/AR0231AT7C00XUEA0-DRBR/107759.pdf) does this by default, and the [IMX477](https://www.welectron.com/mediafiles/productimg/arducam/Image_Sensor/IMX477-DS.pdf) has a circuit for it. How exact it is, isn't published | Dark frames, cold and hot |
| `sensitivity` | 900, 1000 and 170 electrons/lux/s | Pixel size, lens and efficiency. For imx219 from its tuning file | A white sheet with a light meter beside it |
| `LensBlur` | 0.5 to 0.8 pixels, 0.8 to 1.5 in the corners | Guesses | Photo of a slanted black edge |
| `LensDistortion` of the Raspberry Pi cameras | under 2 % | Guesses; set your own from a calibration | Your own calibration |
| `LensGlare`, `SunVeil` | 0.5 to 1 %, 10 to 15 % | Guesses | Lamps at night, and a low sun |
| `Vignetting` of bfs_51s5c | 70 % in the corners | A guess; depends on the lens | Photo of an evenly lit wall |
| `white_balance` of bfs_51s5c | 1.6 and 1.5 | A guess; the maker's test covers only three colors of light | Raw photo of a gray card |
| `WhiteBalance` error | 2 to 3 % | A guess | Gray card in different light |
| `Denoise`, `Sharpen`, `Compression` of the Raspberry Pi cameras | 0.4 and 0.7, 0.3, quality 93 | Guesses | Raw and finished image of the same photo |
| `readout_time` of imx477 | 80 ms at full size | It sends at most 10 full images per second. Other modes are faster | A flickering lamp |
| `longest_exposure`, `settling` | 10 to 33 ms, 0.2 to 0.3 s | Guesses; you can set the first on a real one | A log of your own camera |
| `ReadNoise` of ar0231at | 1.5 and 4.5 electrons | Chosen so that the range is the 120 dB of the datasheet | Dark frames at several gains |
| `sensitivity` of ar0231at | 1900 electrons/lux/s | Datasheet, behind an assumed lens at f/2 | A white sheet with a light meter beside it |
| Colors of ar0231at | gains of 1.8 and 1.6, and a matrix | Guesses | Raw photo of a color chart |
| `ToneMap` | from 0.6, half of it local | A guess; every maker has its own | Raw and finished image of the same scene |
| Change between exposures | from 80 to 95 % of the highest reading | A guess; the datasheet gives no numbers | Raw values of a smooth ramp |
| `LedFlicker` | 100 Hz, on for 30 % of the time | Lamps differ a lot | Video of the lamp with a short exposure |
| Rain and snow | drops after Marshall and Palmer, flakes of 2 to 8 mm | Common formulas | Video with a rain gauge beside the camera |
| Light lost in wet snow | `wet_snow` of `Haze` | [ITU-R P.1814](https://www.itu.int/rec/R-REC-P.1814/en), also used for the LiDAR | The same |
| Clock, delay, lost packets | 1 ms, 10 ppm, 15 to 30 ms, 0.1 % | Guesses, like those for the IMU | A log of your own system |

### Left out of the camera

- **Other kinds of HDR**, with large and small pixels or two gains at once, which have fewer ghosts. The mode
  of the AR0231AT against flickering LEDs is left out as well.
- **Things out of focus** because they are close, and autofocus.
- **Rays and ghost images** around lamps and the sun.
- **Changes of the lens** with heat or knocks, and the difference between two lenses.
- **Things that motion uncovers.** Blur and skew only move what is in your image, so edges can smear.
