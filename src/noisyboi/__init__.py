"""Turn clean sensor data into realistic noisy sensor data."""

from . import errors, from_carla, geo, units, vehicles
from .analysis import allan_deviation
from .config import ConfigError, builtin_configs, builtin_text, load, parse
from .core.echoes import EchoContext, Echoes, EchoSource
from .core.environment import Environment, MotorVibration, RandomVibration, Series, SineVibration
from .core.frame import FrameContext
from .core.heat import ThermalContext
from .core.params import Random, resolve
from .core.pipeline import Pipeline
from .core.pixels import MomentContext, Pixels
from .core.scan import ScanContext
from .core.sensor import Channel, ChannelResult, ChannelSpec, Result, Sensor
from .core.stage import Context, Stage
from .errors.system import Transport
from .sensors.camera import Camera, Frame
from .sensors.events import EventCamera, Events
from .sensors.gnss import GNSS
from .sensors.imu import IMU
from .sensors.lidar import LiDAR, ScanResult, estimate_incidence
from .sensors.patterns import Beams, Grid, Mirror, Pattern, Rings
from .sensors.radar import Radar, RadarResult
from .sensors.reflections import Surfaces, bounce, glass, mirror_images, water
from .sensors.targets import Scatterers, Wall, box_echoes, surface_rcs
from .sensors.thermal import ThermalCamera, ThermalFrame

__version__ = "0.22.0"

__all__ = [
    "Beams",
    "Camera",
    "Channel",
    "ChannelResult",
    "ChannelSpec",
    "ConfigError",
    "Context",
    "EchoContext",
    "EchoSource",
    "Echoes",
    "Environment",
    "EventCamera",
    "Events",
    "Frame",
    "FrameContext",
    "GNSS",
    "Grid",
    "IMU",
    "LiDAR",
    "Mirror",
    "MomentContext",
    "MotorVibration",
    "Pattern",
    "Pipeline",
    "Pixels",
    "Radar",
    "RadarResult",
    "Random",
    "RandomVibration",
    "Result",
    "Rings",
    "ScanContext",
    "ScanResult",
    "Scatterers",
    "Sensor",
    "Series",
    "SineVibration",
    "Stage",
    "Surfaces",
    "ThermalCamera",
    "ThermalContext",
    "ThermalFrame",
    "Transport",
    "Wall",
    "allan_deviation",
    "bounce",
    "box_echoes",
    "builtin_configs",
    "builtin_text",
    "errors",
    "estimate_incidence",
    "from_carla",
    "geo",
    "glass",
    "load",
    "mirror_images",
    "parse",
    "resolve",
    "surface_rcs",
    "units",
    "vehicles",
    "water",
]
