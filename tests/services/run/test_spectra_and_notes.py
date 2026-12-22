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
