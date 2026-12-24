"""The worked examples of the guides run, and print what the pages say they print.

A page marks its blocks with HTML comments: ``<!-- file: NAME -->`` before a block saves it,
``<!-- run -->`` before a python block or an ``orss`` command runs it, ``<!-- output -->`` before
a text block is what the last run printed, ``<!-- models -->`` before the command that downloads
3D models: the test copies them from the folder ``ORSS_TEST_ASSET_LIBRARY`` names, and without one
checks that the next command refuses, naming that command, and stops there.
"""

import contextlib
import hashlib
import io
import os
import re
import shlex
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.geo.tiff_writer import GeoTiff
from typer.testing import CliRunner

from orss.cli.main import app
from orss.materials.taxonomy import load_taxonomy
from orss.scene.recipes.assets import AssetLibrary
from orss.services import models

REPO = Path(__file__).resolve().parents[1]
BLOCK = re.compile(
    r"^<!-- (file: \S+|run|output|models) -->\n```(\w+)\n(.*?)^```", re.DOTALL | re.MULTILINE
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
    """Every class a guide's file names exists, also in files that no command checks."""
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
    # the name of a terrain file holds a hash of its bytes, which another zlib may change
    hashed = re.compile(r"-elevation-[0-9a-f]{8}")
    printed, shown = (hashed.sub("-elevation-#", text).rstrip() for text in (printed, shown))
    assert NUMBER.sub("#", printed) == NUMBER.sub("#", shown)
    got = [float(n) for n in NUMBER.findall(printed)]
    want = [float(n) for n in NUMBER.findall(shown)]
    assert got == pytest.approx(want, rel=1e-3, abs=2e-3)


PAGES = ["specs.md", "projects.md", "jobs.md", "products.md", "osm.md", "terrain.md"]
#: Pages of WP-2.17b. They run without the measured data, as on a fresh checkout, and print only
#: what does not depend on it.
PAGES += ["own-sensor.md", "command-line.md", "read-results.md"]
WITH_EXAMPLES = ("command-line.md", "read-results.md")
MODELS_COMMAND = "orss data get models --scene scene.json"


@pytest.mark.parametrize("page", PAGES)
def test_the_guide_prints_what_it_says(
    page: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14p, point 3: as a user sees it, with published models on and an empty home.
    For terrain.md, WP-2.9c (6): from an elevation file to a checked scene by its commands."""
    run_guide(page, tmp_path, monkeypatch, None)


@pytest.mark.external
def test_the_osm_guide_after_the_models_are_fetched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14p, point 3: the steps after ``orss data get models``, with the real meshes."""
    folder = os.environ.get("ORSS_TEST_ASSET_LIBRARY")
    if not folder:
        pytest.skip("set ORSS_TEST_ASSET_LIBRARY to the assets' folder")
    run_guide("osm.md", tmp_path, monkeypatch, AssetLibrary.open([folder]))


def run_guide(
    page: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, library: AssetLibrary | None
) -> None:
    for name in (
        "ORSS_MATERIAL_PACK",
        "ORSS_OPENSPECLIB_DIR",
        "ORSS_ASSET_LIBRARY",
        "ORSS_PUBLISHED_MODELS",
        "XDG_DATA_HOME",
    ):
        monkeypatch.delenv(name, raising=False)
    for name in ("HOME", "USERPROFILE", "LOCALAPPDATA"):
        monkeypatch.setenv(name, str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    shutil.copy(REPO / "examples" / "sensors" / "aerial_rgbn.yaml", tmp_path / "sensor.yaml")
    sha = ""
    if page == "osm.md":
        shutil.copy(REPO / "tests" / "fixtures" / "hamlet.osm", tmp_path / "area.osm")
    if page == "terrain.md":
        sha = hill(tmp_path)
    if page in WITH_EXAMPLES:
        shutil.copytree(REPO / "examples", tmp_path / "examples")
    if page in (*WITH_EXAMPLES, "own-sensor.md"):
        for name, value in (
            ("ORSS_GAS_TABLE", ""),
            ("ORSS_SOLAR_SPECTRUM", "synthetic"),
            ("ORSS_MATERIAL_PACK", ""),
            ("ORSS_OPENSPECLIB_DIR", ""),
        ):
            monkeypatch.setenv(name, value)
    namespace: dict[str, Any] = {"__name__": "guide"}
    printed: str | None = None
    compared = 0
    before_models = False
    text = (REPO / "docs" / "guides" / page).read_text(encoding="utf-8")
    for marker, language, source in BLOCK.findall(text):
        if marker.startswith("file: "):
            assert_classes_exist(source)
            (tmp_path / marker.removeprefix("file: ")).write_text(
                source.replace("<the hash from step 1>", sha), encoding="utf-8", newline="\n"
            )
        elif marker == "models":
            assert source.strip() == MODELS_COMMAND
            before_models = True
            if library is not None:
                models.install_beside(tmp_path / "scene.json", library)
                before_models = False
        elif before_models and language == "bash":
            refused = CliRunner().invoke(app, shlex.split(source, comments=True)[1:])
            assert refused.exit_code == 1, refused.output
            assert f"`{MODELS_COMMAND}` gets them" in refused.output
            break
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
