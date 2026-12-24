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


def _numbers(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        (plots.OUTPUT / "numbers" / f"{name}.json").read_text("utf-8")
    )
    return data


def test_the_light_path_agrees_with_closed_forms() -> None:
    """The sun against a black body at the IAU 2015 nominal 5772 K (Prsa et al. 2016, AJ 152, 41):
    the sun is within 6 % of it in the red. The electrons against the textbook radiometric
    equation with the camera's stated values, the band taken as a box of its FWHM (10 %: a Gaussian
    response holds 6 % more than the box). The digital number is the
    electrons over full well / 1023, plus a
    small offset."""
    data = _numbers("light-path")
    h, c, k = 6.62607015e-34, 299792458.0, 1.380649e-23
    nm = data["band_centre_nm"]
    wavelength_m = nm * 1e-9
    planck = 2 * h * c**2 / wavelength_m**5 / math.expm1(h * c / (wavelength_m * k * 5772.0))
    solid = (6.957e8 / (1.495978707e11 * data["earth_sun_distance_au"])) ** 2
    assert data["sun"] == pytest.approx(math.pi * planck * solid * 1e-9, rel=0.06, abs=0)

    assert 0 < data["ground"] < data["sun"] * math.cos(math.radians(data["solar_zenith_deg"]))
    assert data["leaving"] * math.pi / data["ground"] < 0.1  # grass is dark in the red
    assert data["surviving"] < data["leaving"]
    total = data["surviving"] + data["air_light"]
    assert data["at_sensor"] == pytest.approx(total, rel=1e-3, abs=0)

    aperture_m2 = math.pi * (0.100 / 2) ** 2  # the made-up camera's stated values
    pixel_sr = (5.0 / 500_000) ** 2
    width_nm = 30.0
    photons = data["at_sensor"] * width_nm * wavelength_m / (h * c)
    electrons = 0.005 * 0.6 * 0.8 * aperture_m2 * pixel_sr * photons
    assert data["electrons"] == pytest.approx(electrons, rel=0.1, abs=0)

    offset = data["number"] - data["electrons"] / (50_000 / 1023)
    assert 1 <= offset <= 6
    assert data["bits"] == 10


def test_the_two_times_of_day_have_the_suns_height_of_spherical_astronomy() -> None:
    """cos z = sin(lat) sin(dec) + cos(lat) cos(dec) cos(hour angle), at the June solstice
    (declination 23.44 degrees) in London, where the sun is due south at 12:02 UTC (equation of
    time on 21 June about -1.7 minutes). 0.3 degrees for these roundings."""
    data = _numbers("radiance-reflectance")
    for name, hour in (("morning", 10.5), ("evening", 17.0)):
        hour_angle = math.radians(15 * (hour - (12 + 2 / 60)))
        cos_z = math.sin(math.radians(51.5)) * math.sin(math.radians(23.44)) + math.cos(
            math.radians(51.5)
        ) * math.cos(math.radians(23.44)) * math.cos(hour_angle)
        zenith = math.degrees(math.acos(cos_z))
        assert data[name]["solar_zenith_deg"] == pytest.approx(zenith, abs=0.3)
    # In the near infrared, where the air does little, the light follows the cosine of the sun's
    # angle, less a little for the longer way through the air in the evening.
    at = data["wavelength_nm"].index(865)
    cosines = [math.cos(math.radians(data[n]["solar_zenith_deg"])) for n in ("morning", "evening")]
    ratio = data["evening"]["radiance"][at] / data["morning"]["radiance"][at]
    assert 0.85 * cosines[1] / cosines[0] < ratio < cosines[1] / cosines[0]


def test_the_water_over_sand_follows_beer_and_lambert_with_published_absorption() -> None:
    """Pure water absorbs 0.624 per metre at 700 nm (Pope and Fry 1997, Appl. Opt. 36, 8710).
    Light goes down at the refracted angle of the sun and up again: exp(-a d (1/mu + 1)). The
    surface lets (1 - F)^2 through, F about 2 %, and the radiance widens by n^2 on leaving.
    10 % for the bounces between bottom and surface and the other table of water that ORSS uses."""
    data = _numbers("spectra")
    at = data["wavelength_nm"].index(700)
    n = 1.33
    mu = math.sqrt(1 - (math.sin(math.radians(data["sun_zenith_deg"])) / n) ** 2)
    through = (1 - 0.021) * (1 - 0.020) / n**2
    expected = through * math.exp(-0.624 * data["water_depth_m"] * (1 / mu + 1))
    assert data["water"][at] / data["sand"][at] == pytest.approx(expected, rel=0.1, abs=0)
    assert data["water"][data["wavelength_nm"].index(900)] < 0.001  # a is about 7 per metre
    red, infrared = data["wavelength_nm"].index(670), data["wavelength_nm"].index(850)
    assert data["grass"][infrared] > 4 * data["grass"][red]  # the red edge of vegetation


def test_the_blur_keeps_the_finest_stripes_about_as_the_stated_mtf_says() -> None:
    """A square pixel passes 2 / pi of the finest stripes (Boreman 2001, chapter 2); the optics'
    share is what the line's shares, with alternating signs, give. Their product is the system
    MTF at Nyquist: ESA's measured 0.32 for Sentinel-2A band 4 across the line. Whole pixel
    taps only approach a blur narrower than a pixel, at most 0.077 off (the limit
    blur_kernel states), and here always on the sharp side."""
    data = _numbers("blur")
    rows = {row["name"]: row["share"] for row in data["rows"]}
    middle = len(rows["No blur"]) // 2
    assert rows["No blur"] == [1.0 if i == middle else 0.0 for i in range(2 * middle + 1)]
    for name, mtf in (
        ("Sentinel-2A, as measured", 0.32),
        ("A softer camera (made up)", data["softer_mtf"]),
    ):
        stripes = sum(share * (-1) ** (i - middle) for i, share in enumerate(rows[name]))
        assert mtf <= stripes * 2 / math.pi <= mtf + 0.077, name
        assert rows[name] == pytest.approx(rows[name][::-1], abs=1e-3)
    for row in rows.values():
        assert sum(row) == pytest.approx(1.0, abs=0.01)  # blur moves light, it loses none
    assert rows["A softer camera (made up)"][middle] < rows["Sentinel-2A, as measured"][middle]


def test_the_sun_heights_and_the_light_on_the_ground_follow_published_rules() -> None:
    """Spherical astronomy for the sun's height (declination 23.44 degrees on 21 June, hour
    angle 15 degrees an hour from noon), and Haurwitz's (1945) clear-sky global irradiance,
    1098 cos z exp(-0.059 / cos z) W m-2, for the light on flat ground, of which the 375 to
    2500 nm drawn hold about 90 % (ASTM E490: 7 % of sunlight lies below, 3 % above). 1 degree
    for the equation of time and longitude; 12 % for the light, about the scatter of models."""
    data = _numbers("sun-height")
    latitude, declination = math.radians(51.5), math.radians(23.44)
    for hour, height in zip((7, 9, 12), data["heights_deg"], strict=True):
        cosine = math.sin(latitude) * math.sin(declination) + math.cos(latitude) * math.cos(
            declination
        ) * math.cos(math.radians(15 * (hour - 12)))
        assert height == pytest.approx(math.degrees(math.asin(cosine)), abs=1.0)
    for zenith, light in zip(data["zenith_deg"], data["light_w_m2"], strict=True):
        cosine = math.cos(math.radians(zenith))
        haurwitz = 1098 * cosine * math.exp(-0.059 / cosine)
        assert light == pytest.approx(0.9 * haurwitz, rel=0.12, abs=0), zenith


def test_the_cameras_noise_is_what_counting_statistics_give() -> None:
    """Electrons arrive as a Poisson count, so their noise is sqrt(S); reading and rounding add
    fixed amounts (20 electrons; a step of full well / 1023 over sqrt 12, Sheppard 1898). S
    itself against the radiometric equation with the camera's stated values (10 % for the
    band's shape)."""
    data = _numbers("sensor-noise")
    h, c = 6.62607015e-34, 2.99792458e8
    per_radiance = (
        0.005 * 0.6 * 0.8 * math.pi * 0.05**2 * (5.0 / 500_000) ** 2 * 30 * 665e-9 / (h * c)
    )
    for i, electrons in enumerate(data["electrons"]):
        assert electrons == pytest.approx(per_radiance * data["radiance"][i], rel=0.1, abs=0)
        assert data["light"][i] == pytest.approx(100 / math.sqrt(electrons), rel=0.01, abs=0)
        reading = 100 * math.sqrt(20**2 + 10 * 0.005) / electrons
        assert data["reading"][i] == pytest.approx(reading, rel=0.01, abs=0)
        rounding = 100 * 50_000 / 1023 / math.sqrt(12) / electrons
        assert data["rounding"][i] == pytest.approx(rounding, rel=0.01, abs=0)
        parts = math.hypot(data["light"][i], data["reading"][i], data["rounding"][i])
        assert data["total"][i] == pytest.approx(parts, rel=0.01, abs=0)


def test_the_noise_of_the_simulator_falls_as_one_over_the_root_of_the_samples() -> None:
    """Bounds from sampling theory. Random paths give a noise of 1 / sqrt(N): four times the
    samples, half the noise. ORSS draws them from scrambled Sobol sequences, which can do better
    but not beyond 1 / N here (Owen 1997, a factor 4 a step). 1.7 and 4.0 leave room for the
    scatter of a noise measured over one shadow."""
    data = _numbers("samples")
    assert data["samples"] == [8, 32, 128, 512]
    noise = data["noise"]
    for more, fewer in zip(noise[1:], noise, strict=False):
        assert 1.7 < fewer / more < 4.0
    assert noise[0] / noise[-1] > 8 * 0.9  # never slower than the square-root law


def test_the_cars_of_the_labels_cover_what_cars_of_their_size_cover() -> None:
    """Six parked cars of about 4.5 m by 1.8 m are 49 m2 of a 19.2 m square, 13 %; less where
    the square cuts a car."""
    data = _numbers("labels")
    assert data["ground_m"] == pytest.approx(19.2)
    assert 0.05 < data["car_share"] < 0.16
    assert 0 < data["shadow_share"] < 0.5
    assert 0 < data["asphalt_share"] < 1 - data["car_share"]


def test_the_pixel_sizes_are_the_published_ones() -> None:
    """ESA for Sentinel-2 (10 to 60 m) and WorldView Legion (0.34 and 1.36 m), USGS for Landsat 8
    (15 and 30 m), Safran and Wyvern for theirs; a parking line is 0.1 m (UK Traffic Signs
    Manual) and a car 4 to 5 m."""
    data = _numbers("see-what")
    sizes = {name: (finest, coarse) for name, finest, coarse in data["sensors"]}
    assert sizes["WorldView Legion"] == (0.34, 1.36)
    assert sizes["SEEING 230"] == (1.03, 2.06)
    assert sizes["Dragonette"] == (5.3, 5.3)
    assert sizes["Sentinel-2"] == (10.0, 60.0)
    assert sizes["Landsat 8"][1] == 30.0
    things = dict(data["things"])
    assert things["a painted line"] == 0.1
    assert 3.5 < things["a car"] < 5.2 < things["a lorry"]


def test_every_test_with_a_known_answer_has_its_dot_inside_the_limit() -> None:
    """The report's own headline: 27 tests, all passed. And one answer by hand: a flat plate of
    reflectance 0.5 under a sun overhead has 0.5 / pi per unit irradiance."""
    data = _numbers("known-answers")
    report = (ROOT / "docs/science/validation/l1-report.md").read_text("utf-8")
    assert f"all {len(data['tests'])} tests run agree" in report
    assert len(set(data["tests"])) == len(data["tests"]) == 27
    assert all(0 <= share < 1 for share in data["share_of_limit"])
    assert f"| {0.5 / math.pi:.5f} |" in report


def test_quick_is_at_most_320_pixels_and_faster_than_full() -> None:
    """What docs/guides/running.md states of a preview."""
    data = _numbers("quick-full")
    assert data["columns"] == [320, 640]
    assert data["seconds"][0] < data["seconds"][1]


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
                if key != "seconds":  # a time is of the computer it was measured on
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


def test_red_light_is_lost_in_water_as_the_published_absorption_says() -> None:
    """Beer-Lambert with pure water's measured absorption at 700 nm, 0.624 per metre (Pope and
    Fry 1997, Appl. Opt. 36, 8710), over the path of a sun 30 degrees from the zenith and a view
    straight down, the water's index 1.34. 15 % is for the 5 % between published absorptions
    over 8 m of path and the little light that crosses the water twice more."""
    data = _numbers("water-depth")
    at = data["wavelength_nm"].index(700)
    one, three, ten = (data["clear"][data["depth_m"].index(d)][at] for d in (1, 3, 10))
    per_metre = 1 / math.cos(math.asin(math.sin(math.radians(30)) / 1.34)) + 1
    assert three / one == pytest.approx(math.exp(-0.624 * per_metre * 2), rel=0.15, abs=0)
    assert ten < 0.05 * three  # what is left is the glow of the water itself
    blue = data["wavelength_nm"].index(450)
    assert data["clear"][-1][blue] > 100 * data["clear"][-1][at]  # red goes first
