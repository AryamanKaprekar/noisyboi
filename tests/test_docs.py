"""The documentation has every error with all its settings, no broken links, and code that runs."""

import ast
import re
import subprocess
import sys
from dataclasses import fields
from functools import cache
from pathlib import Path

import pytest

import noisyboi
from noisyboi import builtin_configs, load

ROOT = Path(__file__).resolve().parent.parent
PAGES = {
    "IMU": "imu",
    "GNSS": "gnss",
    "LiDAR": "lidar",
    "Radar": "radar",
    "Camera": "camera",
    "ThermalCamera": "thermal-camera",
    "EventCamera": "event-camera",
}
FILES = [
    ROOT / "README.md",
    *sorted((ROOT / "docs").glob("*.md")),
    *sorted((ROOT / "examples").rglob("*.md")),
]


@cache
def anchors(file: Path) -> set[str]:
    """The names that GitHub gives to the headings of a page."""
    text = re.sub(r"```.*?```", "", file.read_text(encoding="utf-8"), flags=re.S)
    headings = re.findall(r"^#+ (.+)$", text, flags=re.M)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}


@pytest.mark.parametrize("name", builtin_configs())
def test_every_error_is_explained(name):
    sensor = load(name)
    page = PAGES[type(sensor).__name__]
    text = (ROOT / "docs" / f"{page}.md").read_text(encoding="utf-8")
    for channel in sensor.channels.values():
        for error in channel.pipeline.stages:
            assert f"\n### {error.name}\n" in text, f"{page}.md lacks {error.name}"
            assert f"(images/{page}/{error.name}.webp)" in text
            section = text.split(f"\n### {error.name}\n")[1].split("\n### ")[0]
            shared = "#settings-that-several-errors-share" in section
            for setting in fields(error):
                assert f"`{setting.name}`" in section, f"{page}.md: {error.name}, {setting.name}"
            assert not shared or "\n### Settings that several errors share\n" in text


@pytest.mark.parametrize("file", FILES, ids=lambda f: f.name)
def test_links_lead_somewhere(file):
    text = re.sub(r"```.*?```", "", file.read_text(encoding="utf-8"), flags=re.S)
    for link in re.findall(r"\]\(([^)\s]+)\)", text):
        if link.startswith(("https://", "http://")):
            continue
        path, _, anchor = link.partition("#")
        target = (file.parent / path).resolve() if path else file
        assert target.exists(), link
        assert not anchor or anchor in anchors(target), link


def test_no_picture_is_left_over():
    text = "".join(file.read_text(encoding="utf-8") for file in FILES)
    for picture in (ROOT / "docs" / "images").rglob("*.webp"):
        assert f"{picture.parent.name}/{picture.name}" in text


@pytest.mark.parametrize("file", FILES, ids=lambda f: f.name)
def test_code_imports_what_it_uses(file):
    known = {"np", *noisyboi.__all__}
    imported = set()
    for block in re.findall(r"```python\n(.*?)```", file.read_text(encoding="utf-8"), flags=re.S):
        nodes = list(ast.walk(ast.parse(block)))
        for node in nodes:
            if isinstance(node, ast.Import | ast.ImportFrom):
                imported |= {name.asname or name.name for name in node.names}
        names = [node for node in nodes if isinstance(node, ast.Name)]
        used = {node.id for node in names if isinstance(node.ctx, ast.Load)}
        assert not (used & known) - imported


@pytest.mark.parametrize("file", sorted((ROOT / "examples").glob("*.py")), ids=lambda f: f.name)
def test_example_runs(file, tmp_path):
    run = subprocess.run([sys.executable, file], cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
