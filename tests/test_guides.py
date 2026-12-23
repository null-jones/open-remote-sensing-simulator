"""The worked examples of the guides run, and print what the pages say they print.

A page marks its blocks with HTML comments: ``<!-- file: NAME -->`` before a block saves it,
``<!-- run -->`` before a python block or an ``orss`` command runs it, ``<!-- output -->`` before
a text block is what the last run printed.
"""

import contextlib
import hashlib
import io
import re
import shlex
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from orss.cli.main import app
from orss.materials.taxonomy import load_taxonomy
from tests.geo.tiff_writer import GeoTiff

REPO = Path(__file__).resolve().parents[1]
BLOCK = re.compile(
    r"^<!-- (file: \S+|run|output) -->\n```(\w+)\n(.*?)^```", re.DOTALL | re.MULTILINE
)
NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?")


def hill(folder: Path) -> str:
    """The made-up 45 m hill of the terrain guide, as ``dem.tif``; its SHA-256."""
    step = 0.00001
    north = (300 - np.arange(601))[:, None] * step * 111_132
    east = (np.arange(601) - 300)[None, :] * step * 78_847
    height = 100 + 45 * np.exp(-((east + 30) ** 2 + (north - 10) ** 2) / (2 * 40**2))
    origin = (-30 - 300 * step, 45 + 300 * step)
    data = GeoTiff(
        height.astype(np.float32), scale=(step, step), origin=origin, raster_type=2
    ).bytes()
    (folder / "dem.tif").write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def assert_classes_exist(document: str) -> None:
    """``check`` without a material pack does not know a misspelt class, but ``run`` does."""
    for name in re.findall(r"class: ([a-z_]+\.[a-z0-9_]+)", document):
        assert name in load_taxonomy().classes, name


def run_command(source: str) -> str:
    printed = ""
    for line in source.strip().splitlines():
        program, *arguments = shlex.split(line, comments=True)
        assert program == "orss", line
        result = CliRunner().invoke(app, arguments)
        assert result.exit_code == 0, result.output
        printed += result.stdout
    return printed


def assert_same_output(printed: str, shown: str) -> None:
    """Equal text; numbers to 1e-3, since the last digit may differ between machines."""
    printed, shown = printed.rstrip(), shown.rstrip()
    assert NUMBER.sub("#", printed) == NUMBER.sub("#", shown)
    got = [float(n) for n in NUMBER.findall(printed)]
    want = [float(n) for n in NUMBER.findall(shown)]
    assert got == pytest.approx(want, rel=1e-3, abs=2e-3)


@pytest.mark.parametrize(
    "page", ["specs.md", "projects.md", "jobs.md", "products.md", "osm.md", "terrain.md"]
)
def test_the_guide_prints_what_it_says(
    page: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("ORSS_MATERIAL_PACK", "ORSS_OPENSPECLIB_DIR", "ORSS_ASSET_LIBRARY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    shutil.copy(REPO / "examples" / "sensors" / "aerial_rgbn.yaml", tmp_path / "sensor.yaml")
    sha = ""
    if page == "osm.md":
        shutil.copy(REPO / "tests" / "fixtures" / "hamlet.osm", tmp_path / "area.osm")
    if page == "terrain.md":
        sha = hill(tmp_path)
    namespace: dict[str, Any] = {"__name__": "guide"}
    printed: str | None = None
    compared = 0
    text = (REPO / "docs" / "guides" / page).read_text(encoding="utf-8")
    for marker, language, source in BLOCK.findall(text):
        if marker.startswith("file: "):
            assert_classes_exist(source)
            (tmp_path / marker.removeprefix("file: ")).write_text(
                source.replace("<the hash from step 2>", sha), encoding="utf-8"
            )
        elif marker == "output":
            assert printed is not None, "an output block with nothing run before it"
            assert_same_output(printed, source)
            compared += 1
        elif language == "python":
            with contextlib.redirect_stdout(io.StringIO()) as captured:
                exec(compile(source, page, "exec"), namespace)  # noqa: S102
            printed = captured.getvalue()
        else:
            printed = run_command(source)
    assert compared >= 1
