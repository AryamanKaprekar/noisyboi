from dataclasses import dataclass

import numpy as np
import pytest

from noisyboi import (
    ChannelSpec,
    ConfigError,
    Environment,
    Random,
    Sensor,
    Stage,
    builtin_configs,
    builtin_text,
    load,
    parse,
)
from noisyboi.units import DPS, MG, UG, G, parse_quantity


@pytest.mark.parametrize(
    ("text", "expected", "value"),
    [
        ("20 mg", "m/s^2", 20 * MG),
        ("160 µg/sqrt(Hz)", "m/s^2/sqrt(Hz)", 160 * UG),
        ("0.015 deg/s/g", "rad/s/g", 0.015 * DPS / G),
        ("0.66 deg/sqrt(h)", "rad/s/sqrt(Hz)", 0.66 * DPS / 60),
        ("40 ppm/degC", "1/degC", 40e-6),
        ("-1e-3", "m/s^2", -1e-3),
        (5, "T", 5),
    ],
)
def test_quantities(text, expected, value):
    assert parse_quantity(text, expected) == pytest.approx(value)


@pytest.mark.parametrize("name", builtin_configs())
def test_builtin_configs_load(name):
    assert load(name).name.lower().replace("-", "_") == name


def test_file_with_some_channels(tmp_path):
    path = tmp_path / "mine.yaml"
    path.write_text("""
sensor: IMU
internal_rate: 1 kHz
accel:
  output_rate: 100 Hz
  errors:
    - Bias: {offset: [1 mg, 2 mg, 3 mg]}
    - WhiteNoise: {density: 1e-3}
    - ScaleFactor: {error: {sigma: 1 %, mean: 2 %}}
transport: {delay: 5 ms, dropout: 1 %}
""")
    imu = load(path)
    assert list(imu.channels) == ["accel"] and imu.channels["accel"].output_rate == 100
    bias, noise, scale = imu.pipeline("accel").stages
    np.testing.assert_allclose(bias.offset, [MG, 2 * MG, 3 * MG])
    assert noise.density == 1e-3 and scale.error == Random(0.01, 0.02)
    assert imu.transport.delay == 0.005 and imu.transport.dropout == 0.01


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("gyro: {errors: [{Bias: {offset: 1 mg}}]}", "gyro > Bias.offset.*wrong kind of unit"),
        ("gyro: {errors: [{Bias: {offset: 1 furlong}}]}", "Unknown unit"),
        ("gyro: {errors: [{Bias: {ofset: 1}}]}", "unknown settings.*ofset.*offset"),
        ("gyro: {errors: [Bias]}", "missing settings.*offset"),
        ("gyro: {errors: [Wobble]}", "Unknown gyro error 'Wobble'.*custom"),
        ("gyro: {errors: [Vibration, Vibration]}", "gyro: Stage names must be unique"),
        ("gyro: {errors: {Bias: 1}}", "must be a list"),
        ("compass: {}", "Unknown key 'compass'"),
        ("transport: {dropout: 200 %}\ngyro:", "transport: dropout"),
        ("", "at least one channel"),
    ],
)
def test_mistakes_are_explained(body, message):
    with pytest.raises(ConfigError, match=message):
        parse(f"sensor: IMU\n{body}")


def test_unknown_source():
    with pytest.raises(ConfigError, match="neither a file"):
        load("mpu9999")
    with pytest.raises(ConfigError, match="Unknown sensor"):
        parse("sensor: Sonar")


@dataclass(frozen=True)
class Doubler(Stage):
    group = "intrinsic"
    units = {"extra": "x"}
    extra: float
    mode: str = "plain"

    def apply(self, x, ctx):
        return 2 * x + self.extra


def test_custom_stage(motion):
    t, gyro, _ = motion
    text = "sensor: IMU\ngyro: {errors: [{Doubler: {extra: 1 deg/s, mode: fancy}}]}"
    imu = parse(text, custom=[Doubler])
    assert imu.pipeline("gyro").stages[0].mode == "fancy"
    np.testing.assert_allclose(imu.apply(t, gyro=gyro).gyro.values, 2 * gyro + DPS)


def test_custom_stage_replaces_a_builtin(motion):
    @dataclass(frozen=True)
    class WhiteNoise(Stage):
        group = "intrinsic"
        density: float

        def apply(self, x, ctx):
            return x + 7

    imu = parse("sensor: IMU\ngyro: {errors: [{WhiteNoise: {density: 1}}]}", custom=[WhiteNoise])
    out = imu.apply(motion[0], gyro=motion[1]).gyro
    np.testing.assert_allclose(out.values, out.clean + 7)
    assert len(parse(builtin_text(), custom=[WhiteNoise]).channels) == 3


def test_custom_sensor():
    @dataclass(frozen=True)
    class Barometer(Sensor):
        specs = {"pressure": ChannelSpec(1, "Pa")}

    @dataclass(frozen=True)
    class Humid(Stage):
        group = "environment"

        def apply(self, x, ctx):
            return x + ctx.env["humidity"][:, None]

    text = "sensor: Barometer\npressure: {errors: [Humid, {Bias: {offset: 10}}]}"
    baro = parse(text, custom=[Barometer, Humid])
    t = np.arange(10) / 10
    out = baro.apply(t, pressure=np.full(10, 1e5), env=Environment(extra={"humidity": 3}))
    np.testing.assert_allclose(out.pressure.values, np.full((10, 1), 100013))


def test_default_sensors_use_every_error():
    """The default files double as the full list of errors, so keep them complete."""
    from noisyboi import errors

    sensors = [
        load(name)
        for name in (
            *("adis16448", "neo_m8n", "neo_m8p", "hdl_32e", "ars408", "cir304"),
            *("imx477", "ar0231at", "boson_plus_640", "evk4"),
        )
    ]
    used = {s.name for i in sensors for c in i.channels.values() for s in c.pipeline.stages}
    assert used == set(errors.__all__) - {"Transport"}
