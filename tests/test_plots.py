"""WP-2.17: the concept figures of the documentation (scripts/plots.py, docs/images/learn).

Drawing needs only the committed numbers, so these tests need no data and no renderer. That the
numbers are still what ORSS computes is the ``external`` test at the end.
"""

import importlib
import json
import math
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
plots = importlib.import_module("plots")
frame = importlib.import_module("plot_figures._frame")

FIGURES = plots.figures()
EACH = pytest.mark.parametrize("name", sorted(FIGURES))
SVG = "{http://www.w3.org/2000/svg}"


def _file(name: str, theme: Any) -> Path:
    return Path(plots.OUTPUT) / f"{name}-{theme.name}.svg"


@EACH
def test_the_committed_figure_is_what_the_script_draws(name: str) -> None:
    for theme in frame.THEMES:
        committed = _file(name, theme).read_text("utf-8")
        assert not plots.differs(committed, plots.drawn(FIGURES[name], theme)[1]), (
            f"{name}: run `mise exec -- uv run python scripts/plots.py {name}`"
        )


def test_a_moved_line_or_another_word_is_noticed() -> None:
    old = '<path d="M10 20.5L30 40"/><text x="1">grass</text>'
    assert not plots.differs(old, old.replace("20.5", "20.6"))
    assert plots.differs(old, old.replace("20.5", "21"))
    assert plots.differs(old, old.replace("grass", "water"))


@EACH
def test_no_text_is_small_cut_off_or_on_other_text(name: str) -> None:
    canvas, _ = plots.drawn(FIGURES[name], frame.LIGHT)
    assert canvas.width == frame.WIDTH
    for text, left, top, right, bottom in canvas.texts:
        assert left >= 0, text
        assert right <= canvas.width, text
        assert top >= 0, text
        assert bottom <= canvas.height, text
    for i, (text, left, top, right, bottom) in enumerate(canvas.texts):
        for other, left2, top2, right2, bottom2 in canvas.texts[i + 1 :]:
            apart = right <= left2 or right2 <= left or bottom <= top2 or bottom2 <= top
            assert apart, f"{text!r} on {other!r}"


@EACH
def test_the_file_is_plain_svg_in_the_themes_colours(name: str) -> None:
    for theme in frame.THEMES:
        text = _file(name, theme).read_text("utf-8")
        root = ET.fromstring(text)  # noqa: S314 - our own file
        allowed = {theme.background, theme.ink, theme.muted, theme.line, theme.accent, "none"}
        allowed |= {*theme.series, "#000000", "#ffffff"}  # the last two frame a part of a picture
        for element in root.iter():
            assert element.tag.removeprefix(SVG) in {
                "svg", "title", "desc", "rect", "path", "text", "circle", "image",
            }  # fmt: skip
            for paint in ("fill", "stroke"):
                assert element.get(paint, "none") in allowed
            if size := element.get("font-size"):
                assert float(size) >= frame.SMALL
        links = re.findall(r'href="(.{0,30})', text)
        assert all(link.startswith("data:image/png;base64,") for link in links)
        assert len(text) < 200_000


@EACH
def test_a_figure_says_what_it_answers_and_is_on_its_page(name: str) -> None:
    figure = FIGURES[name]
    assert figure.question.endswith("?")
    assert len(figure.alt) > 80
    page = ROOT / "docs" / figure.page
    if not page.is_file():
        assert figure.page in (ROOT / "docs/development/design/documentation.md").read_text("utf-8")
        return
    text = page.read_text("utf-8")
    for theme in frame.THEMES:
        assert f"images/learn/{name}-{theme.name}.svg" in text
    if figure.credit:
        assert figure.credit in text


def test_the_air_figure_agrees_with_published_optical_depths() -> None:
    """At 550 nm: Rayleigh 0.0972 (Bodhaine et al. 1999, J. Atmos. Oceanic Technol. 16, 1854, sea
    level), ozone 0.030 (332 DU of mid-latitude summer at 3.3e-21 cm2), and the preset's aerosol.
    5 % is for the 5 nm grid, the pressure and the rounding of these depths."""
    data = json.loads((plots.OUTPUT / "numbers" / "air.json").read_text("utf-8"))
    at = data["wavelength_nm"].index(550)
    path = 1 / math.cos(math.radians(data["sun_zenith_deg"])) + 1
    for name, aerosol in (("clear", 0.1), ("hazy", 0.5)):
        expected = math.exp(-(0.0972 + 0.030 + aerosol) * path)
        assert data[name]["straight_through"][at] == pytest.approx(expected, rel=0.05, abs=0)


def test_a_band_records_a_value_between_the_least_and_the_most_of_the_grass_in_it() -> None:
    data = json.loads((plots.OUTPUT / "numbers" / "bands.json").read_text("utf-8"))
    nm, grass = data["grass"]["wavelength_nm"], data["grass"]["reflectance"]
    for sensor in data["sensors"].values():
        for band in sensor["bands"]:
            low, high = band["wavelength_nm"][0] - 5, band["wavelength_nm"][-1] + 5
            inside = [r for w, r in zip(nm, grass, strict=True) if low <= w <= high]
            assert min(inside) * 0.999 <= band["reflectance"] <= max(inside) * 1.001


def test_the_shares_of_a_pixel_make_a_whole() -> None:
    data = json.loads((plots.OUTPUT / "numbers" / "pixel-size.json").read_text("utf-8"))
    assert sum(data["shares"].values()) == pytest.approx(1.0, abs=1e-3)  # four digits each


@pytest.mark.external
@pytest.mark.parametrize("name", sorted(set(FIGURES) - {"pixel-size"}))
def test_the_numbers_are_still_what_orss_computes(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1 % and a floor of 0.0005: what a reader could see, not the last digits. The figure finds
    the data as a run does, so conftest's empty and synthetic settings are taken away."""
    names = ("MATERIAL_PACK", "OPENSPECLIB_DIR", "GAS_TABLE", "SOLAR_SPECTRUM")
    for variable in (f"ORSS_{name}" for name in names):
        if os.environ.get(variable) in ("", "synthetic"):
            monkeypatch.delenv(variable)
    try:
        new = FIGURES[name].compute()
    except SystemExit as missing:
        pytest.skip(str(missing))
    old = plots.numbers(FIGURES[name])

    def compare(a: Any, b: Any, where: str) -> None:
        if isinstance(a, dict):
            assert a.keys() == b.keys(), where
            for key in a:
                compare(a[key], b[key], f"{where}/{key}")
        elif isinstance(a, list):
            assert len(a) == len(b), where
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                compare(x, y, f"{where}/{i}")
        elif isinstance(a, str):
            assert a == b, where
        else:
            assert a == pytest.approx(b, rel=0.01, abs=5e-4), where

    compare(new, old, name)


def test_the_numbers_of_every_figure_are_in_git() -> None:
    """A folder that .gitignore leaves out works for its author and for nobody else."""
    listed = subprocess.run(
        ["git", "ls-files", "docs/images/learn/numbers"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )  # fmt: skip
    if listed.returncode:
        pytest.skip("not a git checkout")
    assert {Path(p).stem for p in listed.stdout.split()} == set(FIGURES)
