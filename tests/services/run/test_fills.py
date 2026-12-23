"""WP-2.0e in a run: estimated values are recorded and noted, ``strict_spectra`` refuses them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.materials.viewkit import Spec, make_pack
from tests.services.run.conftest import RunWriter, band_list, plate_scene, sensor_document

from orss.core import SpectralGrid
from orss.errors import SpecValidationError
from orss.instrument.spec.models import CORE_SUPPORT_LOG2
from orss.io import read_zarr
from orss.materials import MaterialPack
from orss.scene.spec import ClassSpectrum, LibrarySpectrum
from orss.services.run import run_file
from orss.services.run.fills import fill_brief, fill_note
from orss.services.run.materials import RunSpectra

GRID = SpectralGrid(np.arange(400.0, 1001.0, 5.0))


def pack_missing(low_nm: float, high_nm: float) -> MaterialPack:
    """One flat 0.4 soil that is unmeasured from ``low_nm`` to ``high_nm``."""
    w = GRID.wavelength_nm
    values = np.where((w >= low_nm) & (w <= high_nm), np.nan, 0.4)
    return make_pack(GRID, [Spec(values, class_name="soil.dry.loam")])


def _run(write_run: RunWriter, **run: Any) -> Path:
    scene = {
        **plate_scene(),
        "materials": {"grey": {"reflectance": {"type": "class", "class": "soil.dry.loam"}}},
    }
    outputs = ["radiance", "surface_reflectance"]
    return write_run(scene, sensor_document(pixels=8), outputs=outputs, **run)


def test_a_short_gap_is_filled_recorded_noted_and_reaches_no_product_as_nan(
    write_run: RunWriter, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    run_file(_run(write_run), out, materials=pack_missing(840.0, 860.0))  # under the 850 nm band
    product = read_zarr(out / "product.zarr")
    for name in ("radiance", "surface_reflectance"):
        data = np.asarray(product[name].read_block(slice(None), slice(None)))
        assert np.isfinite(data).all(), name
    label = np.asarray(product["surface_reflectance"].read_block(slice(None), slice(None)))
    np.testing.assert_allclose(label, 0.4, rtol=0, atol=1e-6)  # a line between equal values
    provenance = product.provenance
    assert provenance is not None
    (fill,) = provenance.to_dict()["extra"]["gap_fills"]
    assert fill["class"] == "soil.dry.loam"
    assert fill["spectrum_id"] == "c1:s0000"
    assert fill["range_nm"] == [837.5, 862.5]
    assert fill["method"] == "linear"
    assert fill["typical_error_p95"] > 0
    notes = " ".join(json.loads((out / "summary.json").read_text())["warnings"])
    assert "surface_reflectance label in band 3 hold estimated values" in notes
    assert "strict_spectra" in notes


def test_strict_spectra_refuses_instead(write_run: RunWriter, tmp_path: Path) -> None:
    with pytest.raises(SpecValidationError, match="no spectrum of class"):
        run_file(
            _run(write_run, strict_spectra=True),
            tmp_path / "out",
            materials=pack_missing(840.0, 860.0),
        )


def test_a_gap_one_step_over_the_limit_is_refused(write_run: RunWriter, tmp_path: Path) -> None:
    with pytest.raises(SpecValidationError, match="no spectrum of class"):
        run_file(_run(write_run), tmp_path / "out", materials=pack_missing(825.0, 875.0))


def test_a_complete_spectrum_gives_no_note(write_run: RunWriter, tmp_path: Path) -> None:
    out = tmp_path / "out"
    run_file(_run(write_run), out, materials=pack_missing(0.0, 0.0))
    provenance = read_zarr(out / "product.zarr").provenance
    assert provenance is not None
    assert provenance.to_dict()["extra"]["gap_fills"] == []
    assert "estimate" not in " ".join(json.loads((out / "summary.json").read_text())["warnings"])


class _Band:
    def __init__(self, low_nm: float, high_nm: float) -> None:
        self.support = (low_nm, high_nm)

    def support_nm(self, log2_level: float) -> tuple[float, float]:
        assert log2_level == CORE_SUPPORT_LOG2  # a log2 level, not a response
        return self.support


@pytest.mark.parametrize(("altitude_m", "said"), [(120.0, True), (2999.0, True), (8000.0, False)])
def test_a_low_sensor_is_told_which_water_vapour_bands_hold_filled_values(
    altitude_m: float, said: bool
) -> None:
    fill = {
        "class": "surface.lawn",
        "spectrum_id": "c1:s0000",
        "range_nm": [1787.5, 1972.5],
        "typical_error_p95": 0.007,
        "typical_error_p95_vapour": 0.044,
        "level": 0.2,
    }
    bands = [
        _Band(540.0, 560.0),
        _Band(1780.0, 1800.0),
        _Band(1870.0, 1880.0),
        _Band(1975.0, 1990.0),
    ]
    note = fill_note([fill], bands, altitude_m)
    assert note is not None
    assert "in bands 2-3 hold estimated values" in note
    assert ("water-vapour bands 2-3 are not opaque and contain filled spectra" in note) == said
    assert ("there typically wrong by up to 0.044" in note) == said


def test_a_fill_that_no_band_reads_is_still_noted() -> None:
    fill = {
        "class": "surface.lawn",
        "spectrum_id": "c1:s0000",
        "range_nm": [2402.5, 2500.0],
        "typical_error_p95": None,
    }
    note = fill_note([fill], [_Band(540.0, 560.0)], 500.0)
    assert note is not None
    assert "no band reads it" in note
    assert "percentile" not in note
    assert fill_note([], [], 500.0) is None
    assert fill_brief([], []) is None
    brief = fill_brief([fill], [_Band(540.0, 560.0)])
    assert brief is not None
    assert "no band reads the estimates" in brief


def test_the_note_quotes_the_largest_error_and_the_level_it_belongs_to() -> None:
    fills = [
        {
            "class": "surface.lawn",
            "spectrum_id": f"c1:s{i}",
            "range_nm": [2402.5, 2500.0],
            "typical_error_p95": error,
            "level": level,
            "quantity": quantity,
        }
        for i, (error, level, quantity) in enumerate(
            [(0.01, 0.11, "reflectance"), (0.05, 0.22, "reflectance"), (None, 0.3, "transmittance")]
        )
    ]
    note = fill_note(fills, [_Band(2400.0, 2450.0)], 8000.0)
    assert note is not None
    assert "up to 0.050 in reflectance" in note
    assert "is about 0.22" in note
    assert "leaf transmittance is not measured" in note


def test_a_gap_on_the_shoulder_of_a_band_is_in_its_bands(
    write_run: RunWriter, tmp_path: Path
) -> None:
    # band 850/20 reads 830 to 870 nm down to a response of 2^-4; the gap starts at 860 nm
    scene = {
        **plate_scene(),
        "materials": {"grey": {"reflectance": {"type": "class", "class": "soil.dry.loam"}}},
    }
    sensor = sensor_document(pixels=8)
    sensor["bands"] = band_list([(850.0, 20.0)])
    run = write_run(scene, sensor, outputs=["radiance", "surface_reflectance"])
    report = run_file(run, tmp_path / "out", materials=pack_missing(860.0, 880.0))
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    (note,) = [n for n in summary["key_warnings"] if "estimate" in n]
    assert "in band 1 hold estimated values" in note
    assert note in " ".join(summary["warnings"])
    (line,) = [x for x in report.lines() if "estimate" in x]
    assert line.strip() == (
        "* 1 spectrum was completed by estimate; band 1 uses it (strict_spectra: true refuses)."
    )


def two_soils() -> MaterialPack:
    """A complete 0.4 soil and a 0.2 one with a short gap at 850 nm."""
    w = GRID.wavelength_nm
    short = np.where((w >= 840.0) & (w <= 860.0), np.nan, 0.2)
    return make_pack(
        GRID,
        [
            Spec(np.full(w.size, 0.4), class_name="soil.dry.loam"),
            Spec(short, class_name="soil.dry.loam"),
            Spec(short, class_name="soil.dry.sandy"),
        ],
    )


def resolver(pack: MaterialPack, *, strict: bool = False) -> RunSpectra:
    return RunSpectra(GRID.wavelength_nm, pack, [(830.0, 870.0)], lambda: None, strict=strict)


@pytest.mark.parametrize("class_id", ["soil.dry.loam", "soil.dry.*"])
def test_a_class_with_complete_spectra_draws_only_from_them(class_id: str) -> None:
    pack = two_soils()
    for seed in range(20):
        drawn = resolver(pack).draw(class_id, np.random.default_rng(seed))
        before = resolver(pack, strict=True).draw(class_id, np.random.default_rng(seed))
        assert drawn.key == before.key == "pack:c1:s0000"


def test_a_class_with_no_complete_spectrum_draws_a_completed_one() -> None:
    spectra = resolver(two_soils())
    assert spectra.draw("soil.dry.sandy", np.random.default_rng(1)).key == "pack:c1:s0002"
    assert [f["spectrum_id"] for f in spectra.gap_fills] == ["c1:s0002"]


def test_an_explicit_id_may_be_a_completed_spectrum() -> None:
    spectra = resolver(two_soils())
    spectra.check(LibrarySpectrum(type="library", spectrum_ids=("c1:s0001",)), "scene", "/m")
    np.testing.assert_allclose(spectra.spectrum("c1:s0001").values, 0.2, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    ("source", "strict", "said"),
    [
        (
            ClassSpectrum.model_validate({"type": "class", "class": "soil.dry.sandy"}),
            True,
            "set strict_spectra: false",
        ),
        (
            LibrarySpectrum(type="library", spectrum_ids=("c1:s0002",)),
            True,
            "set strict_spectra: false",
        ),
    ],
)
def test_a_strict_refusal_names_the_missing_range_and_what_would_work(
    source: ClassSpectrum | LibrarySpectrum, strict: bool, said: str
) -> None:
    with pytest.raises(SpecValidationError) as error:
        resolver(two_soils(), strict=strict).check(source, "scene", "/m")
    message = error.value.issues[0].message
    assert "c1:s0002" in message
    assert "not measured over 830 to 870 nm" in message
    assert said in message
    assert "material pack with a spectrum measured there" in message


def test_a_refusal_past_the_limit_names_the_range_and_the_limit() -> None:
    source = ClassSpectrum.model_validate({"type": "class", "class": "soil.dry.loam"})
    with pytest.raises(SpecValidationError) as error:
        resolver(pack_missing(825.0, 875.0)).check(source, "scene", "/m")
    message = error.value.issues[0].message
    assert "unmeasured from 822.5 to 877.5 nm" in message
    assert "gap is filled up to 50 nm" in message
    assert "strict_spectra" not in message


def test_a_transmittance_fill_says_its_error_is_not_measured() -> None:
    w = GRID.wavelength_nm
    leaf = np.where((w >= 840.0) & (w <= 860.0), np.nan, 0.3)
    pack = make_pack(GRID, [Spec(leaf, class_name="vegetation.leaf_grass")])
    spectra = RunSpectra(GRID.wavelength_nm, pack, [(830.0, 870.0)], lambda: pack)
    spectra._pairs = {"c1:s0000": "c1:s0000"}
    assert spectra.transmittance(spectra.spectrum("c1:s0000")) is not None
    by_quantity = {f["quantity"]: f for f in spectra.gap_fills}
    assert by_quantity["reflectance"]["typical_error_p95"] is not None
    assert by_quantity["transmittance"]["typical_error_p95"] is None
    assert by_quantity["transmittance"]["typical_error_note"] == "not measured"


@pytest.mark.parametrize(
    ("ids", "note_says", "brief_says"),
    [
        (
            ["a"],
            "1 spectrum (soil) lacks some wavelengths this run needs and was",
            "1 spectrum was",
        ),
        (
            ["a", "b"],
            "2 spectra (soil) lack some wavelengths this run needs and were",
            "2 spectra were",
        ),
    ],
)
def test_the_note_agrees_with_the_number_of_spectra(
    ids: list[str], note_says: str, brief_says: str
) -> None:
    fills = [{"spectrum_id": i, "class": "soil", "range_nm": [545.0, 550.0]} for i in ids]
    bands = [_Band(540.0, 560.0), _Band(542.0, 560.0)]
    note = fill_note(fills, bands, 8000.0)
    brief = fill_brief(fills, bands)
    assert note is not None
    assert brief is not None
    assert note.startswith(note_says)
    assert "in bands 1-2 hold" in note
    assert brief.startswith(brief_says)
    assert ("bands 1-2 use it" if len(ids) == 1 else "bands 1-2 use them") in brief
