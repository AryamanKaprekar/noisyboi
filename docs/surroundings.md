# Surroundings

Weather, light, temperature and shaking come from an `Environment`, which you pass with every call. Leave
it out for calm, clear air at 25 °C.

```python
from noisyboi import Environment, Series, load, vehicles

env = Environment(temperature=40, rain=10)
env = Environment(temperature=Series(times, values))  # changes over time
env = vehicles.car(speed=15, road="paved", rain=10)  # a ride, with its shaking, in the rain
```

A `Series` counts time on the same clock as the `t` of your data, and keeps its first and last value outside its
times.

Each sensor only reacts to what matters to it, so one environment can serve all of them.

## What each sensor reacts to

| | IMU | GNSS | LiDAR | Radar | Camera | Thermal camera | Event camera |
|---|---|---|---|---|---|---|---|
| Temperature of the sensor | yes | | yes | yes | yes | yes | yes |
| Rain and snow | | | yes | yes | yes | yes | yes |
| Wet or dry snow | | | yes | yes | yes | yes | yes |
| Fog | | | yes | yes | yes | yes | yes |
| Dust | | | yes | | yes | yes | yes |
| Wind | | | speed of drops in 4D | speed of drops | drops and flakes | drops and flakes | drops and flakes |
| Humidity, temperature of the air | | | | | | yes | |
| Sunlight | | | yes | | yes | | yes |
| Water or dirt on the sensor | | `signal_loss` | yes | yes | yes | yes | yes |
| Solar storms | | yes | | | | | |

These were left out on purpose:

- **Air pressure and altitude.** Nothing here needs them. At 3,000 m a LiDAR measures only about 1 cm
  differently at 100 m. For GNSS, the weather leaves about 0.2 m in height, which is already part of the measured
  `Atmosphere` error, and RTK cancels it. No built-in sensor is a barometer.
- **Humidity**, for all but the thermal camera. Clean damp air costs light and radar waves almost nothing at
  these distances. For dew on a window, use `window_dirt`, `lens_drops` or `cover_water`.
- **Oxygen**, which weakens 60 GHz radar by up to
  [15 dB/km](https://dl.ifip.org/db/conf/wons/wons2021/1570697032.pdf). That is 0.24 dB over the 8 m of the
  `iwr6843`, and already part of its rated range.
- **Wind that moves the vehicle.** It belongs in your clean motion, because the sensor measures it correctly.
- **A wet road for radar**, which mirrors more. No measurements were found; set `mirrored` of `GroundBounce`.
- **Shimmering hot air**, and the focus of a lens that changes with heat.

## IMU

| Setting | Meaning |
|---|---|
| `temperature` | of the sensor itself, in °C |
| `vibration`, `angular_vibration` | shaking, in m/s² and rad/s: `MotorVibration`, `RoadVibration`, or the RMS for each axis. See [car or drone](simulation.md#car-or-drone) |
| `magnetic_disturbance` | changing magnetic field from outside, in tesla |
| `supply_deviation` | supply voltage minus the nominal one, in V |

## GNSS

The defaults are an open sky on a calm day.

| Setting | Meaning |
|---|---|
| `sky_mask` | trees or buildings hide the sky up to this angle; above 50 degrees `neo_m8n` loses its position |
| `reflections` | signals bouncing off buildings: about 0.4 for San Francisco by car, 0.7 for a European street on foot, 1 for Hong Kong, about 7 for its deepest streets |
| `signal_loss` | signals weakened by something in the way, in dB (see below) |
| `jamming` | interference that drowns the signals, in dB; it adds to `signal_loss` |
| `ionosphere` | 1 on an ordinary day, 2 to 3 in a solar storm (assumed). `neo_m8p` doesn't react to it |
| `spoofing` | a false offset sent by an attacker, in m |
| `base_distance` | distance to the RTK base station, in m |
| `correction_age` | time since the last RTK correction arrived, in s; above 60 s only metres are left |

Typical `signal_loss`: 11 dB under a tree
([Goldhirsh and Vogel](https://courses.ece.ubc.ca/571s/MobSatSysHandbook.pdf)), 3 to 9 dB on a
dashboard instead of the roof
([eight vehicles](https://www.lstelcom.com/fileadmin/content/lst/marketing/media/in-car-mobile-signal-attenuation-report.pdf),
measured at a slightly higher frequency), and about 5 dB with 2 mm of water on the antenna
([study](https://doi.org/10.1007/s00190-018-1147-x)). Use either this or `sky_mask` for the same
tree, not both.

## LiDAR

The default is a clear, dry night.

| Setting | Meaning |
|---|---|
| `rain`, `snow` | mm/h, for snow of melted water; 2 is light rain, 10 heavy and 50 a cloudburst |
| `snow_wetness` | 0 for dry snow (the default) to 1 for snow that melts as it falls. For the same mm/h (above about 0.6), dry snow takes more light, and wet snow weakens a radar more than rain does |
| `wind` | which way the air blows, in m/s forward, left and up of the sensor. It carries drops, flakes, fog and dust |
| `fog_visibility`, `dust_visibility` | how far one can see, in m |
| `sunlight`, `sun_direction` | 0 at night to 1 in full midday sun; direction towards the sun, in the sensor's axes |
| `wetness` | 0 dry to 1 soaked surfaces. Rain doesn't set this for you |
| `window_dirt` | share of the sensor's window covered by dirt, drops or ice: about 0.45 for water drops or oil, 0.6 to 0.85 for wet soil; dew blinds it (above 0.9) |
| `other_lidars` | how many other LiDARs are in view |
| `temperature`, `angular_vibration` | as for the IMU |

## Radar

A radar uses the same `rain`, `snow`, `snow_wetness`, `wind`, `fog_visibility` and `temperature`, and two more:

| Setting | Meaning |
|---|---|
| `cover_water` | thickness of the water on the radar's cover, in m. 5e-5 (0.05 mm) already costs several dB. Rain doesn't set this for you |
| `other_radars` | how many other radars are around. One that points at you from 20 m counts for 10 to 40 |

## Camera

A camera uses the same `rain`, `snow`, `snow_wetness`, `wind`, `fog_visibility`, `dust_visibility`, `sunlight`, `sun_direction`,
`temperature` and `angular_vibration`, and these:

| Setting | Meaning |
|---|---|
| `illuminance` | light on the scene, in lux. Full sun is about 100,000, overcast 10,000 (the default), an office 500, a lit street 10 |
| `flicker`, `flicker_frequency` | how deeply lamps on mains power flicker, 0 to 1, and 100 or 120 Hz |
| `lens_drops` | share of the view behind drops. Rain doesn't set this for you |
| `lens_dirt` | share of the light that dirt takes, 0 to 1 |

## Thermal camera

A thermal camera uses the same `rain`, `snow`, `snow_wetness`, `wind`, `fog_visibility`, `dust_visibility`, `lens_drops`, `lens_dirt`,
`temperature` (of the camera itself) and `angular_vibration`, and these:

| Setting | Meaning |
|---|---|
| `air_temperature` | °C. Fog, rain and drops on the lens look this warm |
| `air_humidity` | 0 to 1. Damp warm air hides distant heat |
| `sky_temperature` | °C, for what surfaces with a low `emissivity` mirror |

## Event camera

An event camera uses the same settings as a camera. `illuminance` matters most: with less light, pixels get slower
and send more false events, until in near darkness they hardly react at all.
