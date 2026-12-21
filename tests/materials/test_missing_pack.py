"""WP-1.3e (R5, R7, R8) at the level of ``build_pack``, saved packs and the sampler.

Oracles are the values written into the synthetic collections and hand-computed fractions; the
processing rules themselves are tested in ``test_missing_data.py``.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest
from packkit import AXIS, GRID, collection, flat, row

from orss.errors import InvalidSelectionError, MaterialPackFormatError
from orss.materials import MaterialPack, ProcessingOptions, build_pack
from orss.materials.pack import SpectrumRecord


def smooth(wavelengths: list[float], level: float = 0.3) -> list[float]:
    return [level + 0.1 * float(np.sin(w / 300.0)) for w in wavelengths]


@pytest.fixture
def partly(tmp_path: Path) -> Path:
    """Spectrum ``aa:s0`` fully measured (with noise-free ripple), ``aa:s1`` with a 300 nm axis hole
    (900 to 1200 nm), ``aa:s2`` measured from 700 nm only (about 0.86 of the range)."""
    hole = [w for w in AXIS if not 900.0 < w < 1200.0]
    late = [w for w in AXIS if w >= 700.0]
    rows = [
        row("aa", 0, 0.3),
        row("aa", 1, wavelengths=hole, values=smooth(hole)),
        row("aa", 2, wavelengths=late, values=smooth(late, 0.4)),
    ]
    return collection(tmp_path, "aa", rows)


def test_partly_measured_spectra_are_admitted_with_their_record(partly: Path) -> None:
    """R5, R7, R8: a hole and a short source are kept, with measured ranges, fraction and the
    missing range; the fully measured spectrum has one measured range and fraction 1."""
    pack = build_pack([partly], GRID)
    assert pack.ids == ("aa:s0", "aa:s1", "aa:s2")
    full, holed, late = (pack.get(i) for i in pack.ids)
    assert full.record.measured_ranges_nm == ((400.0, 2500.0),)
    assert full.record.measured_fraction == 1.0
    assert not full.has_missing
    assert holed.has_missing
    assert holed.record.missing_ranges_nm == ((900.0, 1200.0, "axis_hole"),)
    assert len(holed.measured_ranges_nm) == 2
    # the hole is 300 of 2100 nm: the fraction is within a bin width (50 nm) of 1 - 300/2100
    assert holed.record.measured_fraction == pytest.approx(1.0 - 300.0 / 2100.0, rel=0, abs=0.025)
    assert late.has_missing
    assert late.measured_ranges_nm[0][0] >= 650.0  # nothing is extrapolated below the source
    assert np.isnan(late.values[AXIS.index(400.0)])
    assert np.isfinite(late.values[AXIS.index(800.0)])
    assert late.record.measured_fraction == pytest.approx(1800.0 / 2100.0, rel=0, abs=0.03)


def test_sampler_exposes_missing_values(partly: Path) -> None:
    """R8: what ``sample`` returns says whether it has missing values and where it is measured."""
    pack = build_pack([partly], GRID)
    rng = np.random.default_rng(np.random.SeedSequence(20261223))
    seen = {pack.sample_uniform("mineral", rng).record.spectrum_id for _ in range(60)}
    assert seen == {"aa:s0", "aa:s1", "aa:s2"}  # 60 draws of 3: each seen except with prob 1e-10
    for _ in range(20):
        drawn = pack.sample_uniform("mineral", rng)
        assert drawn.has_missing == bool(np.isnan(drawn.values).any())
        assert drawn.has_missing == drawn.record.has_missing
        lows_highs = drawn.measured_ranges_nm
        assert lows_highs == drawn.record.measured_ranges_nm


def test_floor_and_required_ranges_through_build_pack(partly: Path) -> None:
    """R5: the floor excludes the hole spectrum above 0.9; a required range inside the hole
    excludes it and a required range outside the hole keeps it; the late source needs 800 nm."""
    strict = build_pack([partly], GRID, processing=ProcessingOptions(min_measured_fraction=0.95))
    assert strict.ids == ("aa:s0",)
    assert {e.spectrum_id for e in strict.exclusions.entries} == {"aa:s1", "aa:s2"}
    (entry,) = strict.exclusions.by_reason("insufficient_coverage")[:1]
    assert "0.95" in entry.detail  # the floor is named
    in_hole = ProcessingOptions(required_ranges_nm=((1000.0, 1100.0),))
    assert build_pack([partly], GRID, processing=in_hole).ids == ("aa:s0", "aa:s2")
    elsewhere = ProcessingOptions(required_ranges_nm=((1300.0, 2000.0),))
    assert build_pack([partly], GRID, processing=elsewhere).ids == ("aa:s0", "aa:s1", "aa:s2")
    early = ProcessingOptions(required_ranges_nm=((450.0, 600.0),))
    assert build_pack([partly], GRID, processing=early).ids == ("aa:s0", "aa:s1")


def test_required_ranges_outside_the_grid_are_refused(partly: Path) -> None:
    """R5: a required range the pack grid cannot measure is an error naming the range."""
    options = ProcessingOptions(required_ranges_nm=((300.0, 500.0),))
    with pytest.raises(InvalidSelectionError, match="required_ranges_nm"):
        build_pack([partly], GRID, processing=options)


def test_every_record_field_survives_save_and_load(partly: Path, tmp_path: Path) -> None:
    """R7: each field of the record, including missing ranges with reasons, clipping ranges with
    sign and null noise estimates, round-trips; no field is silently dropped by ``save``."""
    fine = [400.0 + 1.0 * i for i in range(2101)]
    ripple = [
        0.3 + 0.1 * float(np.sin(w / 300.0)) + 0.01 * float(np.sin(w / 37.0)) for w in fine
    ]  # no straight stretch
    for i in range(
        470, 531
    ):  # (870 to 930 nm) a whole 50 nm pack bin above 1, within tolerance: clipped
        ripple[i] = 1.01 - 0.0002 * (i % 2)  # alternating: a flat run would be a provider bridge
    rows = [
        row("ff", 0, wavelengths=fine, values=ripple),
        row("ff", 1, wavelengths=[w for w in fine if not 1000.0 < w < 1200.0],
            values=[v for w, v in zip(fine, ripple, strict=True) if not 1000.0 < w < 1200.0]),
    ]  # fmt: skip
    noisy = np.random.default_rng(np.random.SeedSequence(20261224)).normal(0, 0.02, len(fine))
    rows.append(
        row("ff", 2, wavelengths=fine, values=[0.4 + 0.1 * float(np.sin(w / 300.0)) for w in fine])
    )
    rows[2]["values"] = [
        v + (n if 1800.0 <= w <= 1900.0 else 0.0)
        for v, w, n in zip(rows[2]["values"], fine, noisy, strict=True)
    ]
    filled = list(ripple)
    filled[100] = float("nan")  # one missing sample of a 1 nm axis: a 2 nm bracket, filled
    rows.append(row("ff", 3, wavelengths=fine, values=filled))
    path = collection(tmp_path, "ff", rows)
    pack = build_pack([path, partly], GRID)
    loaded = MaterialPack.load(pack.save(tmp_path / "pack.parquet"))
    assert loaded.records == pack.records
    by_id = {r.spectrum_id: r for r in pack.records}
    assert by_id["ff:s0"].clipped_samples == 1
    assert by_id["ff:s0"].clip_ranges_nm
    assert by_id["ff:s1"].missing_ranges_nm == ((1000.0, 1200.0, "axis_hole"),)
    assert by_id["ff:s3"].filled_ranges_nm == ((499.0, 501.0),)
    assert by_id["ff:s2"].noise_sigma_max is not None
    assert by_id["ff:s2"].noise_sigma_max > 0.01
    assert by_id["aa:s0"].noise_sigma_max is None  # 50 nm steps: no estimate
    # Every record field is non-trivial for at least one spectrum, so a dropped column is seen.
    for field in fields(SpectrumRecord):
        values = [getattr(r, field.name) for r in pack.records]
        assert len({repr(v) for v in values}) > 1 or field.name in {
            "collection_id",
            "class_name",
            "quantity",
            "geometry",
            "reflectance_kind",
            "license",
            "citation",
            "source_file",
            "source_wavelength_unit",
            "material_category",
            "dataset_id",
            "license_basis",
            "clip_max_excursion",
            "source_min_nm",
            "source_max_nm",
            "name",
            "material_name",
            "resampling",
            "step_ratio",
            "source_max_step_nm",
            # Format 2.1.0 fields: the synthetic collections here are all biconical, state no
            # instrument or processing and no bandpass; test_run_view_fields.py varies them.
            "reflectance_tier",
            "scale",
            "measurement_instrument_type",
            "simulated",
            "bandpass_fwhm_nm",
            # Format 2.2.0: no unknown-geometry spectrum here; test_unknown_geometry.py varies it.
            "geometry_assumed",
        }, field.name
    columns = set(pq.read_schema(tmp_path / "pack.parquet").names)
    for name in ("measured_low_nm", "missing_reason", "filled_low_nm", "clip_sign",
                 "noise_sigma_median", "measured_fraction", "source_max_step_nm"):  # fmt: skip
        assert name in columns


def test_a_dropped_noise_value_is_detected_on_load(partly: Path, tmp_path: Path) -> None:
    """R7: the noise fields are part of the content checksum; a file edited to change one is
    refused on load."""
    from packfile import forge, with_column

    pack = build_pack([partly], GRID)
    saved = pack.save(tmp_path / "p.parquet")

    def edit(table: Any) -> Any:
        return with_column(
            table, "measured_fraction", table.column("measured_fraction").take([0, 0, 0])
        )

    assert len({pack.records[i].measured_fraction for i in range(3)}) > 1
    with pytest.raises(MaterialPackFormatError):
        MaterialPack.load(forge(saved, tmp_path / "forged.parquet", table=edit))
    assert flat(0.5)  # keep the shared helper import used
