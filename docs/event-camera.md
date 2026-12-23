# Event camera

An event camera has no frames. Each pixel watches the light on its own, and reports within a fraction of a
millisecond when it changes by about a quarter. Such a report is an event: which pixel, when, and whether it got
brighter or darker. Where nothing moves, there is no data at all.

This makes it very fast, and good with bright sun and deep shade in one scene. In return it can't see a still
scene, and dim light makes it slow and noisy.

![An ordinary image of a street, and the events of 20 ms of driving](images/event-camera/events.webp)

```python
from noisyboi import load

event_camera = load("evk4")
result = None
for t, image, depth in my_simulator:
    result = event_camera.apply(
        t, image, depth=depth, velocity=[15, 0, 0], previous=result, env=env, seed=1
    )
    result["events"].t, result.x, result.y, result.polarity  # 1 brighter, -1 darker
```

`examples/events.py` moves past a row of posts by day and by night.

## Models

| File | Sensor |
|---|---|
| `evk4` | Prophesee EVK4 with the Sony IMX636, 1280 x 720; start with this one |
| `davis346` | iniVation DAVIS346, 346 x 260, older and used in much research |
| `genx320` | Prophesee GENX320, tiny, 320 x 320, for small drones and robots |

## Input

| Input | Shape | Meaning | If you leave it out |
|---|---|---|---|
| `t` | one number | seconds since the camera was switched on | required |
| `image` | (h, w, 3) or (h, w) | as for a camera, in color or gray | required |
| `previous` | the last result | what each pixel remembers. Pass it every time | this is the first image, which gives no events |
| `linear`, `unit`, `depth`, `focal`, `velocity`, `turn_rate`, `flow` | | as for a camera | as for a camera, but see below for motion |

**How many images per second?** The camera works in microseconds, but your simulator doesn't have to:

- **With the motion passed** (`flow`, or `depth` with `velocity` and `turn_rate`), 25 to 100 images per second
  are enough. The camera moves each image along until the next one. Things that move by themselves, such as
  other cars, need `flow`.
- **Without it**, nothing may move by more than about one pixel between two images. That takes 1000 images per second
  for things that cross the image at 1000 pixels per second. The camera warns if far more than that changes.
- Lamps that blink are only seen if your images show it. For lamps on mains power, use `flicker`.

Pass `linear` images if you can. Ordinary ones have only 256 steps, and lamps are no brighter than paper.
At 1280 x 720, 20 ms of driving take about 3 s to compute, no matter how many images that is. Scale down
where you can.

## Errors

"Needs `Environment`" means that an error only shows up once you describe the
[surroundings](surroundings.md#event-camera). `illuminance`, the light on the scene, matters most: with less light, pixels get
slower and send more false events, until in near darkness they hardly react at all.

| Where it comes from | Errors |
|---|---|
| The sensor itself (`intrinsic`) | [LensDistortion](#lensdistortion), [LensBlur](#lensblur), [LensGlare](#lensglare), [Vignetting](#vignetting), [ThresholdSpread](#thresholdspread), [PixelSpeed](#pixelspeed), [LightNoise](#lightnoise), [DeadTime](#deadtime), [BusyPixels](#busypixels), [SilentPixels](#silentpixels) |
| Its surroundings (`environment`) | [Haze](#haze), [LensDirt](#lensdirt), [LensDrops](#lensdrops), [SunVeil](#sunveil), [FallingDrops](#fallingdrops), [LampFlicker](#lampflicker), [DarkLight](#darklight), [Leak](#leak) |
| Its electronics and program (`system`) | [EventJitter](#eventjitter), [LostEvents](#lostevents) |

A file has the sections `light` for the air and the lens, `pixels` for what each pixel is like, and `events`
for sending them. `brighter` and `darker` set how much the light has to change. Waiting for the readout, and
losing events when too many come at once, follow from `readout_rate` or `row_time`. `result.cause` says
where each event came from: "scene", "leak" or "noise".

There is no setting for the range of brightness (120 dB or more in the datasheets) or for how far it sees: the
first follows from `DarkLight`, and the second from the lens and the size of things in your image.

Below, blue is an event for brighter and orange one for darker. The left picture is clean, and the right one is the same
with only this one error. The car drives at 12 m/s and the pictures show 20 ms, unless they say otherwise. Some
enlarge the error to make it visible, and then say so.

### Haze

Fog, dust, rain and snow fade distant things into the color of the sky. Edges lose contrast, so far fewer pixels react. It
needs `depth`, and `Environment`: set `fog_visibility`, `dust_visibility`, `rain` or `snow`.

![Haze: clean data, and the same with this error](images/event-camera/Haze.webp)

```yaml
# evk4, light
- Haze
```

- `rain`, `rain_power`, `snow`, `snow_power`, `wet_snow`, `wet_snow_power`: as for
  [a camera](camera.md#haze).

### LensDirt

Behind a dirty patch the contrast is lower, and pixels stop reacting. It needs `Environment`: set `lens_dirt`.

![LensDirt: clean data, and the same with this error](images/event-camera/LensDirt.webp)

```yaml
# evk4, light
- LensDirt
```

- `scatter`, `patchiness`: as for [a camera](camera.md#lensdirt).

### LensDrops

Each drop on the lens shows a small blurred picture of the scene, upside down, so its events move the other way. It
needs `Environment`: set `lens_drops`.

![LensDrops: clean data, and the same with this error](images/event-camera/LensDrops.webp)

```yaml
# evk4, light
- LensDrops
```

- `size`, `spread`, `blur`, `rim`: as for [a camera](camera.md#lensdrops).

### LensDistortion

The lens bends straight lines, most of all near the edges.

![LensDistortion: clean data, and the same with this error](images/event-camera/LensDistortion.webp)

```yaml
# evk4, light
- LensDistortion: {k1: -0.05, k2: 0.09}
```

- `k1`, `k2`, `k3`, `red`, `blue`: as for [a camera](camera.md#lensdistortion).

### LensBlur

Edges are slightly soft, so the light changes more slowly as they pass, and faint ones give no event.

![LensBlur: clean data, and the same with this error](images/event-camera/LensBlur.webp)

```yaml
# evk4, light
- LensBlur: {center: 0.5, corners: 0.8}
```

- `center`, `corners`: as for [a camera](camera.md#lensblur).

### LensGlare

Light from bright lamps scatters in the lens. It hides small changes in dark areas, which then give no events.

![LensGlare: clean data, and the same with this error](images/event-camera/LensGlare.webp)

```yaml
# evk4, light
- LensGlare: {halo: 0.5 %, veil: 0.5 %}
```

- `halo`, `veil`, `size`, `far_share`, `far_size`: as for [a camera](camera.md#lensglare).

### SunVeil

A low sun lays a veil over the view that hides small changes. It needs `Environment`: set `sunlight` and
`sun_direction`.

![SunVeil: clean data, and the same with this error](images/event-camera/SunVeil.webp)

```yaml
# evk4, light
- SunVeil: {strength: 0.1, angle: 15 deg}
```

- `strength`, `angle`: as for [a camera](camera.md#sunveil).

### Vignetting

The corners get less light. That changes nothing by day, because only the relative change counts, but at night the
corners go quiet first. The picture is of a street at night, with `PixelSpeed` in both halves.

![Vignetting: clean data, and the same with this error](images/event-camera/Vignetting.webp)

```yaml
# evk4, light
- Vignetting: {corners: 0.7}
```

- `corners`: the light there, compared with the middle.

### FallingDrops

Drops and flakes near the camera move fast, so each draws a trail of events. In heavy snow these can outnumber
those of the scene. It needs `Environment`: set `rain` or `snow`.

![FallingDrops: clean data, and the same with this error](images/event-camera/FallingDrops.webp)

```yaml
# evk4, light
- FallingDrops
```

- `nearest` (0.3 m), `furthest` (4 m): the distances between which they are drawn.
- `brightness` (0.9): how bright they are, compared with the brightest tenth of the image.
- `most` (20,000): the most that are drawn, to save time.
- `rain_number`, `rain_slope`, `rain_slope_power`, `rain_smallest`, `rain_largest`: as for
  [`RainStreaks`](camera.md#rainstreaks).
- `snow_water`, `snow_fall_speed`, `snow_smallest`, `snow_largest`: as for
  [`SnowFlakes`](camera.md#snowflakes).

### LampFlicker

Lamps on mains power get brighter and darker 100 or 120 times a second, and every pixel reports it, even in a scene where nothing
moves. This can fill the whole readout. It needs `Environment`: set `flicker`.

![LampFlicker: clean data, and the same with this error](images/event-camera/LampFlicker.webp)

```yaml
# evk4, light
- LampFlicker
```

It has no settings of its own.

### ThresholdSpread

Some pixels need a slightly larger change than others before they report. The events of an edge come out
ragged.

![ThresholdSpread: clean data, and the same with this error](images/event-camera/ThresholdSpread.webp)

```yaml
# evk4, pixels
- ThresholdSpread: {brighter: 0.02, darker: 0.02}
```

- `brighter`, `darker`: how much pixels differ. The change itself is set at the top of the file.

### PixelSpeed

A pixel takes a moment to follow the light, and far longer in the dark. By day this is a small delay. At night
fast things pass too quickly to be seen.

![PixelSpeed: clean data, and the same with this error](images/event-camera/PixelSpeed.webp)

```yaml
# evk4, pixels
- PixelSpeed: {per_lux: 100 Hz/lux, highest: 5 kHz, spread: 0.1}
```

- `per_lux`: the frequency that pixels can follow, for each lux on the sensor.
- `highest`: the most they can follow in bright light.
- `spread`: how much pixels differ.

### DarkLight

A small current flows even without light, as if there were always a faint glow. In near darkness it hides all
other changes. It grows with `temperature` in `Environment`.

![DarkLight: clean data, and the same with this error](images/event-camera/DarkLight.webp)

```yaml
# evk4, pixels
- DarkLight: {light: 0.01 lux}
```

- `light`: how bright that glow is, on the sensor at 25 °C.
- `doubling` (7 °C): this many degrees more give twice as much.

### LightNoise

Light arrives as single photons. In dim light their number varies so much that pixels report changes that
never happened.

![LightNoise: clean data, and the same with this error](images/event-camera/LightNoise.webp)

```yaml
# evk4, pixels
- LightNoise: {electrons: 180000 e/lux/s, excess: 1, floor: 0.025}
```

- `electrons`: how many a pixel collects for each lux on the sensor and each second. More gives less noise.
- `excess`: noise from the electronics, compared with that of the photons.
- `floor`: noise that stays in bright light.

### Leak

A pixel slowly forgets how bright it was, and then reports "brighter" although nothing changed. Each pixel of
the older `davis346` does this about every 100 s, which makes 900 false events per second for the whole camera. The
`evk4` hardly ever does.

![Leak: clean data, and the same with this error](images/event-camera/Leak.webp)

```yaml
# evk4, pixels
- Leak: {rate: 0.0003 Hz}
```

- `rate`: false events per second for each pixel at 25 °C.
- `doubling` (8 °C): this many degrees more give twice as many.
- `per_lux` (0): what comes on top for each lux on the sensor.
- `spread` (0.5): how much pixels differ.

### DeadTime

After each event a pixel is blind for a moment. When the light changes quickly, it sends fewer events and
later ones.

![DeadTime: clean data, and the same with this error](images/event-camera/DeadTime.webp)

```yaml
# evk4, pixels
- DeadTime: {time: 80 us, spread: 0.1}
```

- `time`: how long.
- `spread`: how much pixels differ.

### BusyPixels

A few faulty pixels send events all the time, always the same ones.

![BusyPixels: clean data, and the same with this error](images/event-camera/BusyPixels.webp)

```yaml
# evk4, pixels
- BusyPixels: {share: 5 ppm, rate: 10 Hz}
```

- `share`: how many are like this. ppm is a millionth.
- `rate`: their typical number of events per second.
- `spread` (1.2): how much they differ from each other.

### SilentPixels

A few pixels never send anything.

![SilentPixels: clean data, and the same with this error](images/event-camera/SilentPixels.webp)

```yaml
# evk4, pixels
- SilentPixels: {share: 5 ppm}
```

- `share`: how many.

### EventJitter

The electronics need a moment to send each event, and not always the same one. Timestamps are late and a little
uneven.

![EventJitter: clean data, and the same with this error](images/event-camera/EventJitter.webp)

```yaml
# evk4, events
- EventJitter: {delay: 20 us, sigma: 5 us}
```

- `delay`: how late they are.
- `sigma`: how much that varies.

### LostEvents

Single events that get lost at random on the way out. No sensor is known for this, so it is 0 in the
built-in files. Events that are lost because too many come at once follow from `readout_rate` or `row_time`
instead.

![LostEvents: clean data, and the same with this error](images/event-camera/LostEvents.webp)

```yaml
# evk4, events
- LostEvents: {share: 0 %}
```

- `share`: how many are lost.

The `transport` section adds the clock, the delay and lost packets, with the same settings as
[for the IMU](imu.md#transport).

## How close is it to a real sensor?

Each pixel follows the logarithm of the light with a filter that is slower in dim light, and compares it with
the level at its last event. Noise, leaks and the readout act on that, so false events aren't simply
scattered over the image.

**`evk4`: checked on recordings by day and by night.** [M3ED](https://registry.opendata.aws/m3ed) (CC BY-SA 4.0) has two of
these cameras on a car, a drone and a walking robot. Values were fitted to eleven pieces of a few seconds. Ten
others were looked at only once, at the end. The model saw the gray images of a camera beside it, 25 per second,
moved along by their optical flow:

| Held back, moving | Events, model divided by real | How alike the pattern over the image is (1 is the same) | Share of brighter events, model and real |
|---|---|---|---|
| Car by day | 0.67 | 0.67 | 0.58, 0.49 |
| Drone by day | 0.95 | 0.87 | 0.53, 0.53 |
| Drone indoors | 0.97 | 0.77 | 0.53, 0.53 |
| Robot by day | 0.76 | 0.53 | 0.58, 0.56 |
| Car by night | 0.81 | 0.92 | 0.60, 0.50 |
| Drone by night | 0.51 | 0.97 | 0.62, 0.48 |

| Held back, false events in quiet areas, per pixel and second | Model | Real |
|---|---|---|
| Robot by day | 0.007 | 0.010 |
| Drone indoors | 0.19 | 0.15 |
| Car by night | 0.019 | 0.011 |
| Drone by night | 0.013 | 0.11 |

So expect too few events rather than too many, most of all at night. Nobody measured the light in these places, so it was assumed
(50,000 lux by day, 750 indoors, 25 to 50 by night), and the images hide what is too dark or too fast for
them. Some of the real events in quiet areas may be small movements.

**`genx320`: false events checked, the rest not.** Indoor [gesture recordings](https://doi.org/10.5281/zenodo.25204306)
(CC BY 4.0) of two people have 0.024 to 0.048 false events per pixel and second. Values were fitted to the first
person, and the model gives 0.03 at an assumed 500 lux. About 0.5 % of the real pixels are busy all the time; the
model has 0.3 %. In both, most false events come in pairs, one brighter and one darker.

**`davis346`: checked on a car and a drone.** [MVSEC](https://arxiv.org/abs/1801.10202) (CC BY-SA 4.0) has this
camera in both, set differently, so `load("davis346", vehicle="car")` is more sensitive than the default for drones.
Seven pieces were looked at only once, after fitting others:

| Held back, moving | Events, model divided by real |
|---|---|
| Drone indoors, two pieces | 1.95, 1.10 |
| Car by day, three pieces | 1.70, 1.20, 1.28 |
| Car by night, two pieces | 0.84, 0.62 |

Standing still, quiet pixels of MVSEC have 0.016 false events per second indoors, 0.024 by day and 0.04 to 0.09 by
night. The model has 0.02 to 0.05. The light was assumed here, too (20,000 lux by day, 500 indoors, 30 by night). A
[drone in Seville](https://doi.org/10.5281/zenodo.3929689) (CC BY 4.0) flies so slowly in places that few real events
are left; there, the model gives 1.8 to 10 times too many. The settings of these cameras vary a lot, so set `brighter` and `darker` for yours.

**Not checked:** weather, dirt, lens errors, vibration, heat and flickering lamps.

### Assumed values for the event camera

These are marked `assumed` in the files, and set a little **below** the error to expect. If you have a
recording from the last column, please open an issue.

| Error | Value | Where it comes from | What would settle it |
|---|---|---|---|
| `brighter`, `darker` of the two Prophesee cameras | 25 %, 20 % | The maker's nominal value. A [lab test](https://www.preprints.org/manuscript/202608.1052) found 12 % on one IMX636. Both can be set | A lamp whose brightness ramps slowly |
| `brighter`, `darker` of `davis346` | 120 %, 55 %; car: 90 %, 30 % | Fitted to MVSEC, with assumed light. The maker reaches 14 and 22 % | Same |
| `PixelSpeed` of the other two | 60 and 100 Hz/lux, at most 500 Hz and 5 kHz | Like the EVK4, and between the values of v2e | A blinking LED at several levels of light |
| `DarkLight` | 0.01 to 0.02 lux | Below the limits of 0.05 to 0.1 lux in the datasheets | The same, almost dark |
| `ThresholdSpread` of `genx320` | 0.02 | Like the EVK4 | A lamp that ramps slowly |
| `Leak` of `genx320`; doubling every 8 °C of all | 0.0003 Hz | Like the EVK4, which hardly leaks; typical of silicon | A covered camera, cold and warm |
| `DeadTime` of `davis346` and `genx320` | 0.5 and 0.1 ms | Guesses. Can be set | A fast large step of light |
| `BusyPixels` of `evk4`, `SilentPixels` | 5 to 20 in a million | Guesses | A still scene for a minute, and an even flash |
| `EventJitter` | 20 to 50 µs, ±5 to 20 µs | Less than the total delay in the datasheets | A blinking LED with exact times |
| `longest_wait` | 10 ms | A guess | A flash over the whole view |
| `LensBlur`, `LensGlare`, `SunVeil`, `Vignetting`, `f_number` | as for the cameras | Guesses; depend on the lens | A turning slanted edge, lamps at night |
| `LensDistortion` of the smaller two | about 1 % | Guesses | Your own calibration |
| `FallingDrops` | drops up to 4 m away | The same formulas as for the cameras | A recording in rain |
| Clock, delay, lost packets | 1 ms, 10 ppm, 1 ms, 0.1 % | Guesses, like those for the IMU | A log of your own system |

### Left out of the event camera

- **Noise filters and limits on the number of events** inside the camera, which the IMX636 has.
- **Presets of the maker** that trade speed for noise. Change `PixelSpeed`, `LightNoise` and the thresholds instead.
- **Infrared light**, which these cameras also see, and color.
- **Neighboring pixels that disturb each other**, and events that arrive out of order.
- **What motion uncovers** between two images. It fades in, so pass more images for fast things that are close.
- **The ordinary images of the DAVIS346.** Use a `Camera` for them.
