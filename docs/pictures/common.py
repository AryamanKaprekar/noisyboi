"""What the scripts for the pictures share: one error at a time, and one look."""

from __future__ import annotations

import io
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

from noisyboi import Pipeline, Sensor, Transport, load

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

IMAGES = Path(__file__).resolve().parent.parent / "images"
CLEAN, NOISY, FALSE, THIRD = "#9a9a9a", "#257de0", "#f47230", "#00b894"
INK, SOFT = "#191919", "#666666"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": SOFT,
        "axes.edgecolor": "#cccccc",
        "axes.titlesize": 9.5,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#eeeeee",
        "grid.linewidth": 0.7,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "lines.linewidth": 1.4,
    }
)


def only(sensor: Sensor | str, *names: str, vehicle: str = "drone", **changes) -> Sensor:
    """The sensor with nothing but these errors, and perfect otherwise.

    ``changes`` maps the name of an error to the settings to change in it, as a dictionary.
    """
    if isinstance(sensor, str):
        sensor = load(sensor, vehicle=vehicle)
    channels = {}
    found = set()
    for channel, c in sensor.channels.items():
        stages = []
        for stage in c.pipeline.stages:
            if stage.name in names:
                found.add(stage.name)
                stages.append(replace(stage, **changes.get(stage.name, {})))
        channels[channel] = replace(c, pipeline=Pipeline(stages))
    if missing := set(names) - found:
        raise ValueError(f"{sensor.name} has no {sorted(missing)}")
    return replace(sensor, channels=channels, transport=Transport())


def panels(*titles: str, size=(8, 2.6), widths=None, **kwargs):
    """A row of charts with a title each."""
    ratios: Mapping = {"width_ratios": widths} if widths else {}
    figure, axes = plt.subplots(
        1, len(titles), figsize=size, layout="constrained", gridspec_kw=ratios, **kwargs
    )
    axes = np.atleast_1d(axes)
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title)
    return figure, axes


def compare(ax, t, clean, noisy, unit: str, x: str = "time (s)", **style):
    """Clean data in gray, and what the sensor reports in blue."""
    ax.plot(t, clean, color=CLEAN, lw=2.4, label="clean")
    ax.plot(t, noisy, color=NOISY, label="with the error", **{"lw": 1.2, **style})
    ax.set(xlabel=x, ylabel=unit)
    above(ax)


def above(ax, **kwargs):
    """A legend beside the title, where it can't cover anything."""
    legend(ax, loc="lower right", bbox_to_anchor=(1.01, 0.99), ncols=4, columnspacing=1, **kwargs)


def legend(ax, **kwargs):
    ax.legend(**{"loc": "best", "handlelength": 1.4, "borderaxespad": 0.2, **kwargs})


def save(page: str, name: str, figure) -> None:
    """Save a chart, without loss."""
    buffer = io.BytesIO()
    figure.savefig(buffer, dpi=170, facecolor="white")
    plt.close(figure)
    _write(page, name, Image.open(buffer).convert("RGB"), lossless=True)


def screen(light: np.ndarray) -> np.ndarray:
    """Linear light, where 1 is white, as numbers from 0 to 255 for a screen."""
    x = np.clip(light, 0, 1)
    x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    return np.round(255 * x).astype(np.uint8)


def photos(page: str, name: str, *shown: tuple[str, np.ndarray], height: float = 2.55) -> None:
    """Save pictures side by side, each with a label. Gray or in color, from 0 to 255."""
    wide = [image.shape[1] / image.shape[0] for _, image in shown]
    size = (height - 0.25) * sum(wide) + 0.06 * (len(shown) - 1), height
    figure, axes = plt.subplots(
        1, len(shown), figsize=size, gridspec_kw={"width_ratios": wide, "wspace": 0.03}
    )
    for ax, (label, image) in zip(np.atleast_1d(axes), shown, strict=True):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="none", aspect="auto")
        ax.set_title(label)
        ax.set_axis_off()
    top = 1 - 0.25 / height
    figure.subplots_adjust(left=0, right=1, bottom=0, top=top)
    buffer = io.BytesIO()
    figure.savefig(buffer, dpi=170, facecolor="white")
    plt.close(figure)
    _write(page, name, Image.open(buffer).convert("RGB"), quality=80)


def _write(page: str, name: str, image: Image.Image, **options) -> None:
    folder = IMAGES / page
    folder.mkdir(parents=True, exist_ok=True)
    image.save(folder / f"{name}.webp", method=6, **options)
