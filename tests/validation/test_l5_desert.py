"""WP-2.16b "Desert": the limits A1 to A4 of the design, the uncertainty table and the dark water.

The arithmetic is tested on made-up ground values with a known answer. The real result needs the
mast's values, which are not committed while their licence is not settled; those tests are
``external`` and read the local files.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from validation.l5 import compare, crops, desert, figure, jp2, lake, metadata, prepare

from orss.geo.frames import to_utm
from orss.osm import Polygon

ROOT = Path(__file__).resolve().parents[2]
STORED = ROOT / "validation" / "l5" / "stored"
DN, OFFSET, QUANTIFICATION = 3000, -1000, 10000
SEEN = 0.2  # (DN + OFFSET) / QUANTIFICATION


def _made_up(differences: dict[str, float]) -> tuple[Any, ...]:
    """A flat window of reflectance 0.2, a mast, and a simulation off by ``differences``."""
    crop = {
        "bands": {
            b: {"resolution_m": 10, "values": np.full((54, 54), DN, dtype=np.uint16)}
            for b in desert.BANDS
        }
    }
    scene = {"offsets": dict.fromkeys(desert.BANDS, OFFSET), "quantification": QUANTIFICATION}
    mast = {"reflectance": 0.21, "u_random": 0.01, "u_systematic": 0.02}
    ground = {"bands": {b: (None if b == "B12" else mast) for b in desert.BANDS}}
    sim = {}
    for b in desert.BANDS:
        value = SEEN * (1 + differences.get(b, 0.0))
        half = lambda h, v=value: [v * (1 + h), v * (1 - h)]  # noqa: E731
        sim[b] = {
            "simulated": value,
            # without gas the ratio of B08 moves by 10 %, so A4 holds
            "no_gas": value * (1.1 if b == "B08" else 1.0),
            "nominal_response": value,
            "stated_ground": value,
            "one_exponent": value,
            "perturbed": {
                "ground": [value * (1 + desert.GROUND_STEP)],  # a slope of one
                "aod": half(0.003),
                "ssa": half(0.004),
                "asymmetry": half(0.012),
                "water": half(0.006),
                "ozone": half(0.008),
                "pressure": half(0.002),
            },
        }
    return crop, scene, ground, sim


def test_the_uncertainty_table_is_made_of_the_files_own_values() -> None:
    """WP-2.16b uncertainty: each component from a known perturbation; the ground's from the
    mast's random and systematic values."""
    result = compare.compare(*_made_up({}))
    parts = result["bands"]["B02"]["uncertainty"]
    assert parts["ground"] == pytest.approx(math.hypot(0.01, 0.02), rel=1e-9, abs=0)
    assert parts["aerosol"] == pytest.approx(0.013, rel=1e-9, abs=0)  # 3, 4, 12 thousandths
    assert parts["gases"] == pytest.approx(0.010, rel=1e-9, abs=0)
    assert parts["pressure"] == pytest.approx(0.002, rel=1e-9, abs=0)
    assert parts["calibration"] == 0.03
    assert parts["polarisation"] == 0.007
    assert parts["mast_to_pixel"] == 0.031
    rest = 0.0005 + 0.03**2 + 0.013**2 + 0.01**2 + 0.002**2 + 0.007**2
    assert parts["combined"] == pytest.approx(math.sqrt(rest + 0.031**2), rel=1e-9, abs=0)
    assert parts["combined_as_fixed"] == pytest.approx(math.sqrt(rest + 0.015**2), rel=1e-9, abs=0)
    assert result["bands"]["B01"]["polarisation_bias"] == -0.011
    assert result["bands"]["B02"]["measured"] == pytest.approx(SEEN, rel=1e-12, abs=0)


def test_a1_to_a4_pass_on_a_simulation_that_agrees() -> None:
    """WP-2.16b A1, A2, A3, A4: 2 % everywhere passes all four."""
    result = compare.compare(*_made_up(dict.fromkeys(desert.BANDS, 0.02)))
    lim = result["limits"]
    assert [lim[a]["pass"] for a in ("A1", "A2", "A3", "A4")] == [True] * 4
    assert lim["A2"]["mean_abs_difference"] == pytest.approx(0.02, rel=1e-9, abs=0)
    assert lim["A3"]["largest"] == pytest.approx(0.0, abs=1e-12)


def test_a1_and_a3_fail_on_one_band_off_and_a2_on_all_bands_off() -> None:
    """WP-2.16b A1, A2, A3: a band 20 % off fails A1 and A3; all 6 % off fails A2 only."""
    one = compare.compare(*_made_up({"B04": 0.2}))["limits"]
    assert not one["A1"]["pass"]
    assert [b for b, ok in one["A1"]["bands"].items() if not ok] == ["B04"]
    assert not one["A3"]["pass"]
    assert one["A2"]["pass"]  # the mean is 2 %
    every = compare.compare(*_made_up(dict.fromkeys(desert.BANDS, 0.06)))["limits"]
    assert not every["A2"]["pass"]
    assert every["A3"]["pass"]


def test_the_wider_budget_does_not_loosen_a1() -> None:
    """WP-2.16b A1: a band between twice the fixed and twice the widened uncertainty fails."""
    parts = compare.compare(*_made_up({}))["bands"]["B05"]["uncertainty"]
    between = parts["combined_as_fixed"] + parts["combined"]
    result = compare.compare(*_made_up({"B05": between}))
    assert result["limits"]["A1"]["bands"]["B05"] is False


def test_a4_fails_when_leaving_out_the_gases_changes_nothing() -> None:
    """WP-2.16b A4."""
    crop, scene, ground, sim = _made_up({"B04": 0.01})
    for band in desert.BANDS:
        sim[band]["no_gas"] = sim[band]["simulated"]
    assert not compare.compare(crop, scene, ground, sim)["limits"]["A4"]["pass"]


def _numbers(value: Any) -> list[float]:
    """Every number in a JSON value (truth values are not numbers)."""
    if isinstance(value, dict):
        found = [n for v in value.values() for n in _numbers(v)]
        if {"measured", "difference"} <= set(value):  # a product that gives a value back
            found.append(value["measured"] * (1 + value["difference"]))
        return found
    if isinstance(value, list):
        return [n for v in value for n in _numbers(v)]
    if isinstance(value, bool) or not isinstance(value, int | float):
        return []
    return [float(value)]


def test_what_is_committed_is_verdicts_and_whole_percents() -> None:
    """WP-2.16b: nothing a reflectance can be computed from reaches stored/."""
    made = compare.publishable(compare.compare(*_made_up({"B03": 0.013})))
    committed = json.loads((STORED / "desert_results.json").read_text("utf-8"))
    for public in (made, committed):
        assert set(public) == {"satellite", "main_reading", "readings"}
        assert set(public["readings"]) == {"pointing", "stated"}
        for reading in public["readings"].values():
            assert all(isinstance(n, float) and n == int(n) for n in _numbers(reading))
            assert set(reading["limits"]) == {"A1", "A2", "A3", "A4"}
            for name, band in reading["bands"].items():
                expected = {"judged", "A1", "A3"} if name in compare.JUDGED else {"judged"}
                assert set(band) == expected
                assert all(isinstance(v, bool) for v in band.values())
    table = compare.table(compare.compare(*_made_up({})))
    assert "B02" in table
    assert "stated" in table


def test_the_committed_verdicts_hold_together() -> None:
    """WP-2.16b A1 to A4: Sentinel-2B, both readings, and A1 the judged bands' verdicts."""
    committed = json.loads((STORED / "desert_results.json").read_text("utf-8"))
    assert committed["satellite"] == desert.read("gobabeb_scene.json")["spacecraft"]
    assert committed["satellite"] == "Sentinel-2B"
    for reading in committed["readings"].values():
        judged = [reading["bands"][b] for b in compare.JUDGED]
        assert reading["limits"]["A1"] == all(b["A1"] for b in judged)
        assert reading["limits"]["A3"] == all(b["A3"] for b in judged)
        low, high = reading["lowest_difference_percent"], reading["highest_difference_percent"]
        assert low <= reading["mean_difference_percent"] <= high


def test_the_dark_water_range_is_committed() -> None:
    """WP-2.16b dark water: a black lake, with black and with grass all round, on every band."""
    predicted = json.loads((STORED / "dark_water_predicted.json").read_text("utf-8"))["bands"]
    assert set(predicted) == set(desert.BANDS)
    for band in desert.BANDS:
        assert predicted[band]["black_around"] >= 0.0
    # grass is bright in the near infrared and lights a black lake through the air
    assert predicted["B08"]["grass_around"] > 1.5 * predicted["B08"]["black_around"]


def test_the_lake_opens_only_after_the_prediction_is_committed(tmp_path: Path) -> None:
    """WP-2.16b dark water: the study area stays sealed, and the lake until the prediction is in."""
    window = tmp_path / "utrecht_water.json"
    window.write_text(
        json.dumps({"site": "utrecht_water", "window": {}, "bands": {}, "detectors": {}}), "utf-8"
    )
    prediction = tmp_path / "predicted.json"
    prediction.write_text("{}", "utf-8")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    with pytest.raises(jp2.SealedImageError, match="not committed"):
        crops.read_lake_crop(window, prediction)
    study = tmp_path / "utrecht_study.json"
    study.write_text(json.dumps({"site": "utrecht_study", "bands": {}}), "utf-8")
    with pytest.raises(jp2.SealedImageError, match="not the lake"):
        crops.read_lake_crop(study, prediction)
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "add", "predicted.json"], check=True)
    subprocess.run([*git, "commit", "-qm", "p", "--no-gpg-sign", "--no-verify"], check=True)
    crop, commit = crops.read_lake_crop(window, prediction)
    assert crop["site"] == "utrecht_water"
    assert len(commit) == 40
    prediction.write_text("{ }", "utf-8")
    with pytest.raises(jp2.SealedImageError, match="not committed"):
        crops.read_lake_crop(window, prediction)


def _square(half_m: float) -> tuple[tuple[float, float], ...]:
    return ((-half_m, -half_m), (half_m, -half_m), (half_m, half_m), (-half_m, half_m))


def test_only_pixels_wholly_in_the_water_are_used() -> None:
    """WP-2.16b dark water: a made-up square lake with an island."""
    x = np.array([0.0, 100.0, 400.0])
    island = Polygon(_square(200.0), (_square(50.0)[::-1],))
    assert list(lake.inside_water(x, np.zeros(3), [island])) == [False, True, False]
    easting, northing, *_ = to_utm(52.144, 5.084, zone=31, south=False)
    east, north = float(easting), float(northing)
    window = crops.Window(round(east / 60) * 60 - 300, round(north / 60) * 60 + 300, 10, 10)
    mask = lake.water_pixels(window, 32631, 60, [Polygon(_square(150.0))])
    # a 300 m square holds at most 4 pixels of 60 m with half a pixel of margin each side
    assert 1 <= mask.sum() <= 9
    assert not mask[0].any()
    crop = {
        "window": {"west_m": window.west_m, "north_m": window.north_m, "rows_60m": 10,
                   "cols_60m": 10},
        "epsg": 32631,
        "bands": {
            b: {"resolution_m": 60, "values": np.where(mask, DN, 9000)} for b in desert.BANDS
        },
    }  # fmt: skip
    scene = {"offsets": dict.fromkeys(desert.BANDS, OFFSET), "quantification": QUANTIFICATION}
    out = lake.statistics(crop, scene, [Polygon(_square(150.0))])
    assert out["B01"]["median"] == pytest.approx(SEEN, rel=1e-12, abs=0)  # no shore pixel
    assert out["B01"]["pixels"] == int(mask.sum())


def _product_xml(u: float, peak: int) -> str:
    entries = "".join(
        f'<Spectral_Information bandId="{i}" physicalBand="{band}"><RESOLUTION>10</RESOLUTION>'
        "<Wavelength><MIN>400</MIN><MAX>402</MAX></Wavelength><Spectral_Response><STEP>1</STEP>"
        f"<VALUES>{' '.join('1' if k == peak else '0.5' for k in range(3))}</VALUES>"
        "</Spectral_Response></Spectral_Information>"
        for i, band in enumerate(metadata.BANDS)
    )
    offsets = "".join(f'<RADIO_ADD_OFFSET band_id="{i}">-{i}</RADIO_ADD_OFFSET>' for i in range(13))
    solar = "".join(f'<SOLAR_IRRADIANCE bandId="{i}">1</SOLAR_IRRADIANCE>' for i in range(13))
    return (
        '<?xml version="1.0"?><P><SPACECRAFT_NAME>Sentinel-2X</SPACECRAFT_NAME>'
        "<QUANTIFICATION_VALUE>9999</QUANTIFICATION_VALUE>"
        f"{offsets}<U>{u}</U>{solar}{entries}</P>"
    )


def test_responses_and_u_come_from_the_products_own_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.16b: the scene the solver is given takes satellite, responses, U and offsets from
    the product's ``MTD_MSIL1C.xml``: change the file and they change."""

    class Grid:
        ulx_m, uly_m = 0.0, 0.0

        def at(self, east: float, south: float) -> tuple[float, float]:
            return (30.0, 40.0)

    class Tile:
        sensing_time, epsg = "t", 32633
        sun = Grid()
        grids = {10: Grid()}  # noqa: RUF012
        view = {band: {1: Grid()} for band in metadata.BANDS}  # noqa: RUF012

    monkeypatch.setattr(metadata, "read_tile", lambda path: Tile())
    detectors = {band: np.ones((2, 2)) for band in metadata.BANDS}
    for u, peak in ((0.97, 0), (1.03, 2)):
        (tmp_path / "MTD_MSIL1C.xml").write_text(_product_xml(u, peak), "utf-8")
        scene = prepare.scene(tmp_path, (0.0, 0.0), detectors)
        assert scene["spacecraft"] == "Sentinel-2X"
        assert scene["earth_sun_distance_au"] == pytest.approx(u**-0.5, rel=1e-12, abs=0)
        assert scene["quantification"] == 9999
        assert scene["offsets"]["B02"] == -1
        assert int(np.argmax(scene["bands"]["B8A"]["response"])) == peak


def test_the_figure_is_drawn_from_the_full_results() -> None:
    """WP-2.16b figure: a mark per band in both themes, and no file under docs/."""
    data = figure.numbers(compare.compare(*_made_up({"B04": 0.2})))
    for theme in (figure.LIGHT, figure.DARK):
        canvas = figure.draw(data, theme)
        svg = canvas.svg(figure.QUESTION, figure.ALT)
        assert svg.count("<circle") == 5 * len(desert.BANDS)
        assert all(left >= 0 and right <= canvas.width for _, left, _, right, _ in canvas.texts)


@pytest.mark.external
def test_the_real_comparison_matches_what_is_committed() -> None:
    """WP-2.16b A1 to A4 on the real mast values (local files)."""
    if not (desert.derived_dir() / "desert_simulation.json").is_file():
        pytest.skip("the mast's values are not here (validation.l5.prepare and desert make them)")
    full = compare.compare_stored()
    committed = json.loads((STORED / "desert_results.json").read_text("utf-8"))
    assert compare.publishable(full) == committed
    assert all(v["uncertainty"]["ground"] > 0.01 for v in full["bands"].values())


@pytest.mark.external
def test_no_stored_file_holds_a_value_of_the_mast() -> None:
    """WP-2.16b: the local ground values and every value simulated from them are searched for
    in every stored file (to 1 in 10^6, which a copied value meets and chance does not)."""
    folder = desert.derived_dir()
    if not (folder / "desert_simulation.json").is_file():
        pytest.skip("the mast's values are not here")
    ground = json.loads((folder / "gobabeb_ground.json").read_text("utf-8"))
    simulation = json.loads((folder / "desert_simulation.json").read_text("utf-8"))["gobabeb"]
    secrets = [
        entry[key]
        for reading in ("stated", "pointing")
        for entry in ground[reading]["bands"].values()
        if entry is not None
        for key in ("reflectance", "u_systematic")
    ]
    secrets += _numbers(simulation)
    secret = np.sort([v for v in secrets if v > 1e-3])
    for path in sorted(STORED.glob("*.json")):
        stored = np.array(
            [v for v in _numbers(json.loads(path.read_text("utf-8"))) if v % 1.0], dtype=float
        )
        near = np.searchsorted(secret, stored * (1 - 1e-6))
        hit = (near < secret.size) & (
            secret[np.minimum(near, secret.size - 1)] <= stored * (1 + 1e-6)
        )
        assert not hit.any(), f"{path.name} holds {int(hit.sum())} values of the mast"


@pytest.mark.external
def test_the_solver_gives_the_stored_prediction_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-2.16b: ORSS itself, one band of the dark water, against the committed number."""
    for name in ("ORSS_SOLAR_SPECTRUM", "ORSS_GAS_TABLE"):  # the suite hides the data
        monkeypatch.delenv(name, raising=False)
    model = desert.Model()
    scene = desert.read("utrecht_scene.json")
    response, support = desert.measured_response(scene["bands"]["B02"])
    air = desert.cabauw_air(desert.read("air.json"))
    value = model.band(response, support, scene, "B02", air, ground=0.0, environment=0.0)
    stored = json.loads((STORED / "dark_water_predicted.json").read_text("utf-8"))
    assert value == pytest.approx(stored["bands"]["B02"]["black_around"], rel=0.005, abs=0)
