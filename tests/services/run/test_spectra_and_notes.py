"""WP-1.10a: spectra from a material pack, what is recorded about them, and the run's notes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.materials.viewkit import Spec, make_pack
from tests.services.run.conftest import RunWriter, plate_scene, sensor_document

from orss.core import SpectralGrid
from orss.errors import SpecValidationError
from orss.io import read_zarr
from orss.materials import MaterialPack
from orss.render.materials import constant_curve
from orss.scene.spec import ClassSpectrum
from orss.services.run import open_materials, run_file
from orss.services.run.api import default_output_dir
from orss.services.run.materials import RunSpectra

GRID = SpectralGrid(np.arange(400.0, 1001.0, 5.0))


@pytest.fixture(scope="module")
def pack() -> MaterialPack:
    def flat(level: float) -> np.ndarray:
        return np.full(GRID.size, level)

    return make_pack(
        GRID,
        [
            Spec(flat(0.1), class_name="pavement.asphalt_aged"),
            Spec(flat(0.4), class_name="soil.dry.loam"),
            Spec(flat(0.2), class_name="soil.dry.sandy"),
        ],
    )


def _scene(reflectance: Any, **extra: Any) -> dict[str, Any]:
    return {**plate_scene(), "materials": {"grey": {"reflectance": reflectance}}, **extra}


def _run(write_run: RunWriter, scene: dict[str, Any], **run: Any) -> Path:
    outputs = ["radiance", "surface_reflectance"]
    return write_run(scene, sensor_document(pixels=16), outputs=outputs, **run)


def _summary(out: Path) -> dict[str, Any]:
    return dict(json.loads((out / "summary.json").read_text()))


def _surface(out: Path) -> np.ndarray:
    layer = read_zarr(out / "product.zarr")["surface_reflectance"]
    return np.asarray(layer.read_block(slice(None), slice(None)))


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ({"type": "class", "class": "pavement.asphalt_aged"}, (0.1,)),
        ({"type": "class", "class": "soil.dry.*"}, (0.4, 0.2)),
        ({"type": "library", "spectrum_ids": ["c1:s0001"]}, (0.4,)),
    ],
)
def test_pack_spectra_reach_the_cube_with_their_licence(
    write_run: RunWriter,
    tmp_path: Path,
    pack: MaterialPack,
    source: dict[str, Any],
    expected: tuple[float, ...],
) -> None:
    out = tmp_path / "out"
    run_file(_run(write_run, _scene(source)), out, materials=pack)
    seen = _surface(out)
    # one spectrum is drawn, flat, so the truth is that level everywhere (float32 rounding)
    assert min(abs(float(seen.mean()) - level) for level in expected) < 1e-6
    assert float(np.ptp(seen)) < 1e-6
    provenance = read_zarr(out / "product.zarr").provenance
    assert provenance is not None
    record = provenance.to_dict()
    assert [s["license"] for s in record["spectra"]] == ["CC0-1.0"]
    assert record["extra"]["material_pack_sha256"] == pack.content_sha256
    assert _summary(out)["materials"]["grey"].startswith("library:")


def test_a_saved_pack_is_found_through_the_environment(
    write_run: RunWriter, tmp_path: Path, pack: MaterialPack, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = tmp_path / "pack.parquet"
    pack.save(saved)
    monkeypatch.setenv("ORSS_MATERIAL_PACK", str(saved))
    scene = _scene({"type": "class", "class": "soil.dry.loam"})
    run_file(_run(write_run, scene), tmp_path / "out")
    assert (tmp_path / "out" / "product.zarr").is_dir()
    opened = open_materials(saved)
    assert opened is not None
    assert opened.content_sha256 == pack.content_sha256
    monkeypatch.delenv("ORSS_MATERIAL_PACK")
    monkeypatch.delenv("ORSS_OPENSPECLIB_DIR", raising=False)
    assert open_materials(None) is None


@pytest.mark.parametrize(
    "source",
    [
        {"type": "class", "class": "roof.metal_sheet"},
        {"type": "library", "spectrum_ids": ["c1:absent"]},
    ],
)
def test_a_spectrum_the_pack_lacks_is_refused(
    write_run: RunWriter, tmp_path: Path, pack: MaterialPack, source: dict[str, Any]
) -> None:
    with pytest.raises(SpecValidationError, match="there is no"):
        run_file(_run(write_run, _scene(source)), tmp_path / "out", materials=pack)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("reflectance", "level"),
    [
        (0.25, 0.25),
        ({"type": "tabulated", "wavelength_nm": [500, 600], "values": [0.35, 0.35]}, 0.35),
        ({"type": "class", "class": "soil.dry.loam"}, 0.4),
        ({"type": "library", "spectrum_ids": ["c1:s0002"]}, 0.2),
    ],
)
def test_described_surroundings_are_used_and_recorded(
    write_run: RunWriter,
    tmp_path: Path,
    pack: MaterialPack,
    reflectance: Any,
    level: float,
) -> None:
    surroundings = {"name": "fields", "reflectance": reflectance}
    run = _run(
        write_run, plate_scene(), atmosphere="midlatitude_summer_clear", surroundings=surroundings
    )
    out = tmp_path / "out"
    run_file(run, out, materials=pack)
    provenance = read_zarr(out / "product.zarr").provenance
    assert provenance is not None
    assert "fields" in json.dumps(provenance.to_dict()["extra"]["surroundings"])
    summary = _summary(out)
    assert "(surroundings)" in summary["materials"]
    assert not any("own mean" in note for note in summary["key_warnings"])


def test_notes_name_the_illustrative_spectra_and_the_missing_physics(
    write_run: RunWriter, tmp_path: Path
) -> None:
    run = _run(write_run, plate_scene(), atmosphere="midlatitude_summer_clear")
    out = tmp_path / "out"
    report = run_file(run, out)
    notes = " ".join(report.notes)
    assert "Illustrative spectra, not measurements, for: grey." in notes
    assert "No gas absorption" in notes
    assert "synthetic" in notes
    assert "own mean" in notes
    assert _summary(out)["key_warnings"] == list(report.notes)
    assert f"  * {report.notes[0]}" in report.lines(verbose=True)
    assert report.lines()[-1].startswith("Picture: ")


def test_a_table_is_marked_illustrative_and_its_held_ends_are_warned(
    write_run: RunWriter, tmp_path: Path
) -> None:
    # the table covers the bands (430 to 870 nm) but not the grid the run asks for
    table = {"type": "tabulated", "wavelength_nm": [420, 880], "values": [0.3, 0.3]}
    grid = {"start_nm": 400, "stop_nm": 900, "step_nm": 1}
    report = run_file(_run(write_run, _scene(table), spectral_grid=grid), tmp_path / "out")
    assert any("end values" in text for text in report.warnings)
    assert _summary(tmp_path / "out")["materials"]["grey"].startswith("illustrative: table")


@pytest.mark.parametrize(
    ("scene_sun", "origin", "acquisition", "told"),
    [
        # the run's angles replace the scene's: both are named
        (None, None, {"solar_zenith_deg": 20, "solar_azimuth_deg": 90}, "zenith 40.0"),
        # the same angles again: nothing to tell
        (None, None, {"solar_zenith_deg": 40, "solar_azimuth_deg": 150}, None),
        # a time in the run replaces angles in the scene
        (
            None,
            None,
            {"time_utc": "2024-06-21T12:00:00Z", "place": {"latitude_deg": 0, "longitude_deg": 0}},
            "time and place",
        ),
        # a time in the run replaces a time in the scene
        (
            {"type": "time", "time_utc": "2024-06-21T09:00:00Z"},
            {"latitude_deg": 51.5, "longitude_deg": 0.0},
            {"time_utc": "2024-06-21T12:00:00Z"},
            "time and place",
        ),
    ],
)
def test_a_sun_replaced_by_the_run_is_warned_with_both_values(
    write_run: RunWriter,
    tmp_path: Path,
    scene_sun: dict[str, Any] | None,
    origin: dict[str, Any] | None,
    acquisition: dict[str, Any],
    told: str | None,
) -> None:
    scene = plate_scene()
    if scene_sun:
        scene |= {"sun": scene_sun, "origin": origin}
    report = run_file(
        _run(write_run, scene, acquisition=acquisition), tmp_path / "out", preview=True
    )
    warned = [text for text in report.warnings if text.startswith("scene:/sun:")]
    if told is None:
        assert warned == []
        return
    assert len(warned) == 1
    assert told in warned[0]
    assert warned[0].count("zenith") == 2
    assert any("sun" in note and "not used" in note for note in report.notes)


def test_default_output_directory_is_named_after_the_run() -> None:
    assert default_output_dir("a/yard.run.yaml") == Path("outputs/yard")
    assert default_output_dir("yard.run.json", preview=True) == Path("outputs/yard-preview")


@pytest.mark.parametrize(
    ("grid_nm", "needed_nm"),
    # the transfer grid reaches past the pack, and its last bin overlaps a band at the end
    [((981.0, 991.0, 1001.0, 1011.0), (994.0, 1000.0)), ((389.0, 399.0, 409.0), (400.0, 406.0))],
)
def test_a_band_at_the_end_of_the_pack_can_use_its_spectra(
    pack: MaterialPack, grid_nm: tuple[float, ...], needed_nm: tuple[float, float]
) -> None:
    spectra = RunSpectra(np.array(grid_nm), pack, [needed_nm], lambda: None)
    spectra.check(ClassSpectrum(type="class", **{"class": "soil.dry.loam"}), "scene", "/x")
    value = spectra.draw("soil.dry.loam", np.random.default_rng(1)).values
    assert value == pytest.approx(np.full(len(grid_nm), 0.4), rel=1e-6, abs=0)


# WP-2.3g: nothing is extrapolated without a record


def _edge_pack() -> MaterialPack:
    """Two soils on 400 to 1000 nm: one rising to the end, one bright that stops at 940 nm."""
    grid = SpectralGrid(np.arange(400.0, 1001.0, 5.0))
    wavelength = grid.wavelength_nm
    rising = 0.2 + 0.4 * (wavelength - 400.0) / 600.0
    short = np.where(wavelength <= 940.0, 0.9, np.nan)
    return make_pack(
        grid,
        [
            Spec(rising, class_name="soil.dry.loam"),
            Spec(short, class_name="soil.dry.loam"),
        ],
    )


#: a coarse transfer grid whose last points lie past the pack, as a 50 nm step gives
_COARSE = np.arange(466.0, 1067.0, 50.0)
_LOAM = ClassSpectrum(type="class", **{"class": "soil.dry.loam"})


def test_a_band_near_the_end_is_not_cut_short_by_the_transfer_grid() -> None:
    """Under strict_spectra a spectrum that ends before the band is not used, and one band mean
    is the pack's."""
    pack = _edge_pack()
    band = (978.0, 998.0)
    spectra = RunSpectra(_COARSE, pack, [(506.0, 526.0), band], lambda: None, strict=True)
    spectra.check(_LOAM, "scene", "/x")
    fine = np.linspace(*band, 201)
    for seed in range(8):
        drawn = spectra.draw("soil.dry.loam", np.random.default_rng(seed))
        mean = np.interp(fine, drawn.wavelength_nm, drawn.values).mean()
        truth = np.interp(fine, pack.grid.wavelength_nm, pack.values[0]).mean()
        # the transfer grid is coarse: linear interpolation of a ramp that ends at 1000 nm
        assert mean == pytest.approx(truth, abs=0.01)
    assert [s.id for s in spectra.spectra] == [pack.records[0].spectrum_id]
    assert spectra.gap_fills == ()


def test_a_band_past_the_pack_is_recorded_and_refused_when_strict() -> None:
    pack = _edge_pack()
    needed = [(506.0, 526.0), (985.0, 1015.0)]
    spectra = RunSpectra(_COARSE, pack, needed, lambda: None)
    spectra.spectrum(pack.records[0].spectrum_id)
    (held,) = [f for f in spectra.gap_fills if f["method"] == "end_value_held"]
    assert held["range_nm"] == [1000.0, 1015.0]
    assert held["spectrum_id"] == pack.records[0].spectrum_id
    assert any("holds its end value" in w.message for w in spectra.warnings)

    strict = RunSpectra(_COARSE, pack, needed, lambda: None, strict=True)
    with pytest.raises(SpecValidationError, match=r"band 2 \(985 to 1015 nm\) reads beyond"):
        strict.check(_LOAM, "scene", "/x")


def test_the_low_end_of_the_pack_is_treated_alike() -> None:
    pack = _edge_pack()
    grid = np.arange(387.0, 600.0, 50.0)
    inside = RunSpectra(grid, pack, [(402.0, 422.0)], lambda: None, strict=True)
    inside.check(_LOAM, "scene", "/x")
    past = RunSpectra(grid, pack, [(390.0, 410.0)], lambda: None)
    past.spectrum(pack.records[0].spectrum_id)
    assert [f["range_nm"] for f in past.gap_fills] == [[390.0, 400.0]]


@pytest.mark.parametrize("strict", [False, True])
def test_bands_wholly_beyond_the_pack_are_refused_by_name(strict: bool) -> None:
    pack = _edge_pack()
    spectra = RunSpectra(
        np.array([1100.0, 1150.0]), pack, [(1110.0, 1130.0)], lambda: None, strict=strict
    )
    with pytest.raises(SpecValidationError, match=r"material pack \(400 to 1000 nm\)"):
        spectra.check(_LOAM, "scene", "/x")


def test_an_estimated_end_reaches_what_the_run_grid_reads() -> None:
    """A spectrum that ends at 985 nm, a band to 984 nm, and a transfer grid whose 990 nm
    point serves it: the estimate must reach that point too."""
    grid = SpectralGrid(np.arange(400.0, 1001.0, 5.0))
    short = np.where(grid.wavelength_nm <= 980.0, 0.3, np.nan)
    pack = make_pack(grid, [Spec(short, class_name="soil.dry.loam")])
    spectra = RunSpectra(np.arange(410.0, 991.0, 20.0), pack, [(970.0, 983.0)], lambda: None)
    spectra.check(_LOAM, "scene", "/x")
    value = spectra.draw("soil.dry.loam", np.random.default_rng(1)).values
    assert value[-1] == pytest.approx(0.3, abs=0.01)
    (filled,) = spectra.gap_fills
    assert filled["range_nm"][1] >= 990.0


def test_a_spectrum_that_ends_before_the_pack_is_recorded_as_held_from_its_own_end() -> None:
    pack = _edge_pack()  # the second spectrum ends at 940 nm
    needed = [(506.0, 526.0), (1010.0, 1020.0)]
    spectra = RunSpectra(_COARSE, pack, needed, lambda: None)
    spectra.spectrum(pack.records[1].spectrum_id)
    (held,) = [f for f in spectra.gap_fills if f["method"] == "end_value_held"]
    assert held["range_nm"] == [940.0, 1020.0]


def test_the_whole_spectrum_is_the_same_whatever_the_run_asks_for(pack: MaterialPack) -> None:
    """What caps a brightness map must not depend on the run's wavelengths."""
    spectrum_id = pack.records[0].spectrum_id
    found = []
    for needed_nm in ((450.0, 500.0), (450.0, 900.0)):
        grid_nm = np.arange(needed_nm[0], needed_nm[1] + 1.0, 10.0)
        spectra = RunSpectra(grid_nm, pack, [needed_nm], lambda: None)
        found.append(spectra.whole(spectra.spectrum(spectrum_id)))
    np.testing.assert_array_equal(found[0].wavelength_nm, pack.grid.wavelength_nm)
    np.testing.assert_array_equal(found[0].values, found[1].values)
    grey = constant_curve(0.5)
    assert spectra.whole(grey) is grey
