"""WP-1.3h item 1: the record fields a renderer needs (pack format 2.1.0).

Oracles: the tier and scale tables are written out here by hand from the review's text (the
tests do not read them from the implementation); resampling counts and ranges are worked out
from the rule of ``docs/science/physics/materials.md`` 4.5; the bandpass conversions are the
closed-form ``lambda = 1e7 / nu``; the previous format is a file written by the 2.0.0 code
(``fixtures/pack_2_0_0.parquet``) with the values the 2.0.0 code reported (``.json``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from packfile import forge, read_parts, with_column
from packkit import FINE_AXIS, GRID, collection, curved, rich_collections, row
from synthetic import make_footer, make_row, write_collection

from orss.errors import MaterialPackFormatError, PackVersionError
from orss.materials import (
    SCALES,
    TIERS,
    MaterialPack,
    ReasonCode,
    Selection,
    build_pack,
    measurement_scale,
    reflectance_tier,
    tier_info,
)
from orss.materials.pack import PACK_FORMAT_VERSION
from orss.materials.processing import bandpass_median_nm

FIXTURES = Path(__file__).parent / "fixtures"


# ------------------------------------------------------------------------- tiers and scales


@pytest.mark.parametrize(
    ("geometry", "tier"),
    [
        ("directional_hemispherical", "A"),
        ("bihemispherical", "A"),
        ("biconical", "B"),
        ("hemispherical_conical", "C"),
        ("hemispherical_directional", "D"),
        ("bidirectional", "unknown"),
        ("directional", "unknown"),
        ("unknown", "unknown"),
        ("not a geometry", "unknown"),
    ],
)
def test_tier_of_each_geometry(geometry: str, tier: str) -> None:
    """WP-1.3h item 1: the tier follows the geometry (A albedo-like, B laboratory biconical, C
    field hemispherical-conical, D image-derived), by the scientific review's table."""
    assert reflectance_tier(geometry) == tier


def test_tier_table_carries_the_expected_error_and_the_sources() -> None:
    """WP-1.3h item 1: each tier states the expected Lambertian error; the numbers are the
    review's (B about +14%, C up to about 14%; A 'a few percent' read as 3%; D not quantified)."""
    assert set(TIERS) == {"A", "B", "C", "D", "unknown"}
    assert TIERS["A"].nominal_fraction == pytest.approx(0.03, rel=1e-12, abs=0)
    assert TIERS["B"].nominal_fraction == pytest.approx(0.14, rel=1e-12, abs=0)
    assert TIERS["C"].nominal_fraction == pytest.approx(0.14, rel=1e-12, abs=0)
    assert TIERS["D"].nominal_fraction is None
    assert "14%" in TIERS["B"].expected_error
    assert "leaves" in TIERS["B"].expected_error
    assert "off nadir" in TIERS["C"].expected_error
    assert "mixed pixels" in TIERS["D"].expected_error
    assert "a few percent" in TIERS["A"].expected_error
    assert tier_info("B") is TIERS["B"]
    with pytest.raises(KeyError):
        tier_info("E")
    # Every OpenSpecLib geometry is in exactly one tier.
    seen = [g for t in TIERS.values() for g in t.geometries]
    assert len(seen) == len(set(seen)) == 8


@pytest.mark.parametrize(
    ("geometry", "instrument", "scale"),
    [
        # rule 3-5: the geometry decides when no instrument type does
        ("directional_hemispherical", None, "sample"),
        ("bihemispherical", None, "sample"),
        ("biconical", None, "sample"),
        ("biconical", "field_spectrometer", "sample"),  # a leaf clip on a field spectrometer
        ("hemispherical_conical", None, "canopy"),
        ("hemispherical_conical", "field_spectrometer", "canopy"),
        ("hemispherical_directional", None, "canopy"),
        ("bidirectional", None, "unknown"),
        ("directional", None, "unknown"),
        ("unknown", None, "unknown"),
        ("unknown", "field_spectrometer", "unknown"),
        # rule 1: an imaging spectrometer measures pixels
        ("unknown", "imaging_spectrometer", "canopy"),
        ("hemispherical_conical", "imaging_spectrometer", "canopy"),
        ("biconical", "Imaging_Spectrometer", "canopy"),  # case-insensitive
        # rule 2: a laboratory instrument measures samples; a field geometry contradicts it
        ("biconical", "ftir", "sample"),
        ("directional", "ftir", "sample"),
        ("unknown", "laboratory_spectrometer", "sample"),
        ("directional_hemispherical", "laboratory_spectrometer", "sample"),
        ("hemispherical_conical", "laboratory_spectrometer", "unknown"),
        ("hemispherical_directional", "ftir", "unknown"),
    ],
)
def test_scale_rule(geometry: str, instrument: str | None, scale: str) -> None:
    """WP-1.3h item 1: the documented scale rule, case by case; ``unknown`` wherever the data
    do not say."""
    assert measurement_scale(geometry, instrument) == scale
    assert scale in SCALES


# ----------------------------------------------------------------- fields from a built pack


def _extras(
    instruments: list[str | None],
    processing: list[list[str] | None],
    bandpass: list[list[float] | None] | None = None,
) -> dict[str, pa.Array]:
    extra: dict[str, pa.Array] = {
        "measurement_instrument_type": pa.array(instruments, pa.string()),
        "measurement_processing": pa.array(processing, pa.list_(pa.string())),
    }
    if bandpass is not None:
        extra["bandpass_fwhm"] = pa.array(bandpass, pa.list_(pa.float32()))
    return extra


def _write(tmp_path: Path, rows: list[dict[str, Any]], extra: dict[str, pa.Array]) -> Path:
    footer = make_footer(id="fx")
    footer["extensions"] = (
        ["measurement", "bandpass"] if "bandpass_fwhm" in extra else ["measurement"]
    )
    return write_collection(tmp_path / "fx.parquet", rows, footer=footer, extra_columns=extra)


def test_a_built_pack_records_tier_scale_instrument_simulated_and_bandpass(tmp_path: Path) -> None:
    """WP-1.3h item 1: ``reflectance_tier``, ``scale``, ``measurement_instrument_type``,
    ``simulated`` (True, False or None as the source states) and the median bandpass in nm are
    copied or derived from the source row."""
    n = len(make_row(0)["wavelengths"])
    levels = [0.2, 0.3, 0.4, 0.5]
    geometries = [
        "directional_hemispherical",
        "biconical",
        "hemispherical_conical",
        "hemispherical_directional",
    ]
    rows = [
        make_row(
            i,
            id=f"fx:s{i}",
            collection="fx",
            geometry=geometries[i],
            values=[levels[i] + 1e-3 * (j % 2) for j in range(n)],
        )
        for i in range(4)
    ]
    extra = _extras(
        [
            "laboratory_spectrometer",
            "field_spectrometer",
            "field_spectrometer",
            "imaging_spectrometer",
        ],
        [["measured"], None, ["measured", "smoothed"], ["measured", "simulated"]],
        [[8.0] * n, None, [10.0] * 20 + [30.0] * (n - 20), [float("nan")] * n],
    )
    path = _write(tmp_path, rows, extra)
    pack = build_pack([path], GRID, selection=Selection(include_simulated=True))
    by_id = {r.spectrum_id: r for r in pack.records}
    expected = {
        "fx:s0": ("A", "sample", "laboratory_spectrometer", False, 8.0),
        "fx:s1": ("B", "sample", "field_spectrometer", None, None),
        # 20 samples of 10 and 23 of 30 inside the pack range: the median is 30.
        "fx:s2": ("C", "canopy", "field_spectrometer", False, 30.0),
        "fx:s3": ("D", "canopy", "imaging_spectrometer", True, None),  # all-NaN bandpass: none
    }
    for spectrum_id, (tier, scale, instrument, simulated, bandpass) in expected.items():
        record = by_id[spectrum_id]
        assert record.reflectance_tier == tier, spectrum_id
        assert record.scale == scale, spectrum_id
        assert record.measurement_instrument_type == instrument, spectrum_id
        assert record.simulated is simulated, spectrum_id
        assert record.bandpass_fwhm_nm == bandpass, spectrum_id
    loaded = MaterialPack.load(pack.save(tmp_path / "p.parquet"))
    assert loaded.records == pack.records  # every new field survives save and load
    assert loaded == pack


def test_simulated_spectra_are_excluded_by_default_and_kept_on_request(tmp_path: Path) -> None:
    """WP-1.3h item 1: a spectrum whose source row is flagged ``simulated`` is excluded by
    default (reason ``simulated_excluded``); ``include_simulated=True`` keeps it; a row that
    states no processing is not flagged and is kept."""
    n = len(make_row(0)["wavelengths"])
    rows = [
        make_row(
            i,
            id=f"fx:s{i}",
            collection="fx",
            values=[0.2 + 0.1 * i + 1e-3 * (j % 2) for j in range(n)],
        )
        for i in range(3)
    ]
    extra = _extras(
        ["ftir"] * 3,
        [["simulated"], ["measured"], None],
    )
    path = _write(tmp_path, rows, extra)
    default = build_pack([path], GRID)
    assert default.ids == ("fx:s1", "fx:s2")
    (entry,) = default.exclusions.by_reason(ReasonCode.SIMULATED_EXCLUDED)
    assert entry.spectrum_id == "fx:s0"
    assert "include_simulated" in entry.detail
    assert default.metadata["selection"]["include_simulated"] is False
    everything = build_pack([path], GRID, selection=Selection(include_simulated=True))
    assert everything.ids == ("fx:s0", "fx:s1", "fx:s2")
    assert everything.metadata["selection"]["include_simulated"] is True
    with pytest.raises(Exception, match="include_simulated"):
        Selection(include_simulated="yes")  # type: ignore[arg-type]


def test_unknown_geometry_is_excluded_unless_listed_and_then_has_unknown_tier(
    tmp_path: Path,
) -> None:
    """WP-1.3h item 1: the default geometry allowlist is unchanged: ``unknown`` geometry is
    excluded without the opt-in, and with it the tier and (with no instrument) scale are
    ``unknown``."""
    n = len(make_row(0)["wavelengths"])
    rows = [
        make_row(
            0,
            id="fx:s0",
            collection="fx",
            geometry="unknown",
            values=[0.3 + 1e-3 * (j % 2) for j in range(n)],
        ),
        make_row(
            1,
            id="fx:s1",
            collection="fx",
            geometry="bidirectional",
            values=[0.4 + 1e-3 * (j % 2) for j in range(n)],
        ),
        make_row(
            2,
            id="fx:s2",
            collection="fx",
            geometry="biconical",
            values=[0.5 + 1e-3 * (j % 2) for j in range(n)],
        ),
    ]
    path = write_collection(tmp_path / "g.parquet", rows, footer=make_footer(id="fx"))
    assert build_pack([path], GRID).ids == ("fx:s2",)
    allowed = Selection(geometries=frozenset({"biconical", "unknown", "bidirectional"}))
    pack = build_pack([path], GRID, selection=allowed)
    by_id = {r.spectrum_id: r for r in pack.records}
    assert (by_id["fx:s0"].reflectance_tier, by_id["fx:s0"].scale) == ("unknown", "unknown")
    assert (by_id["fx:s1"].reflectance_tier, by_id["fx:s1"].scale) == ("unknown", "unknown")
    assert (by_id["fx:s2"].reflectance_tier, by_id["fx:s2"].scale) == ("B", "sample")


# ----------------------------------------------------------------------------- bandpass


def test_bandpass_median_in_nm_for_each_unit() -> None:
    """WP-1.3h item 1: the bandpass summary is the median over the pack range, in nm. Oracles:
    nm unchanged; um x 1000; cm-1 from ``lambda = 1e7 / nu`` so ``d(lambda) = 1e7 dnu / nu^2``
    (1e7 * 100 / 10000^2 = 10 nm at 1000 nm); zero, NaN and out-of-range samples do not count."""
    axis = np.array([400.0, 500.0, 600.0, 700.0, 3000.0])
    width = np.array([4.0, np.nan, 8.0, 0.0, 99.0], dtype=np.float32)
    # Inside 400-2500 nm: 4 and 8 (NaN and 0 skipped; 3000 nm is outside): median 6.
    assert bandpass_median_nm(axis, width, "nm", 400.0, 2500.0) == 6.0
    assert bandpass_median_nm(axis / 1000.0, width / 1000.0, "um", 400.0, 2500.0) == pytest.approx(
        6.0, rel=1e-6, abs=0
    )
    nu = np.array([10000.0, 5000.0])  # 1000 nm and 2000 nm
    dnu = np.array([100.0, 25.0])  # 10 nm and 1e7 * 25 / 25e6 = 10 nm
    assert bandpass_median_nm(nu, dnu.astype(np.float32), "cm-1", 400.0, 2500.0) == pytest.approx(
        10.0, rel=1e-6, abs=0
    )
    assert bandpass_median_nm(axis, None, "nm", 400.0, 2500.0) is None
    assert (
        bandpass_median_nm(axis, np.full(5, np.nan, dtype=np.float32), "nm", 400.0, 2500.0) is None
    )
    assert bandpass_median_nm(axis, width, "furlong", 400.0, 2500.0) is None


# ---------------------------------------------------------- resampling counts and ranges


def test_counts_and_point_value_ranges_follow_the_resampling_rule(tmp_path: Path) -> None:
    """WP-1.3h item 1: ``bin_mean_count``, ``point_value_count`` and ``point_value_ranges_nm``
    by the rule of 4.5, worked out by hand.

    * A source on the pack grid: one sample per bin, so every value is a point value:
      43 point values, one range, the whole grid (400 to 2500 nm).
    * A 5 nm source from 400 to 2500 nm on the 50 nm grid: the two end bins reach past the
      source (375 to 425 nm and 2475 to 2525 nm), so the end values are point values and the
      41 others bin means; the point ranges are the end half bins 400-425 and 2475-2500 nm.
    """
    on_grid = row("fx", 0, 0.3)
    fine = make_row(
        1,
        id="fx:s1",
        collection="fx",
        wavelengths=FINE_AXIS,
        values=[curved(0.4, w) for w in FINE_AXIS],
    )
    pack = build_pack([collection(tmp_path, "fx", [on_grid, fine])], GRID)
    first, second = pack.records
    assert (first.bin_mean_count, first.point_value_count) == (0, 43)
    assert first.point_value_ranges_nm == ((400.0, 2500.0),)
    assert first.resampling == "point_value"
    assert (second.bin_mean_count, second.point_value_count) == (41, 2)
    assert second.point_value_ranges_nm == ((400.0, 425.0), (2475.0, 2500.0))
    assert second.resampling == "mixed"
    for record in pack.records:  # the share the record has always had
        assert record.step_ratio == pytest.approx(
            record.bin_mean_count / (record.bin_mean_count + record.point_value_count),
            rel=1e-12,
            abs=0,
        )


# ------------------------------------------------------------- dataset shares in metadata


def test_dataset_shares_hand_count(tmp_path: Path) -> None:
    """WP-1.3h item 3: per class, the number and share of spectra from each dataset are in the
    pack metadata, derived from the records and never stored. Hand count for the ``rich``
    collections: vegetation has aa/(no dataset) 1, aa/dsa 1, aa/dsb 1 and bb/(no dataset) 3."""
    a, b = rich_collections(tmp_path)
    pack = build_pack([a, b], GRID)
    shares = pack.metadata["class_dataset_shares"]
    assert set(shares) == set(pack.classes) == {"mineral", "soil", "vegetation", "water"}
    veg = shares["vegetation"]
    assert veg == {
        "aa/(no dataset)": {"spectra": 1, "share": 1 / 6},
        "aa/dsa": {"spectra": 1, "share": 1 / 6},
        "aa/dsb": {"spectra": 1, "share": 1 / 6},
        "bb/(no dataset)": {"spectra": 3, "share": 3 / 6},
    }
    assert shares["water"] == {"bb/(no dataset)": {"spectra": 2, "share": 1.0}}
    # Derived, never stored: not in the footer, and a pack built from the metadata keeps it.
    saved = pack.save(tmp_path / "p.parquet")
    footer = json.loads(pq.read_metadata(saved).metadata[b"orss_material_pack"])
    assert "class_dataset_shares" not in footer
    assert MaterialPack.load(saved).metadata["class_dataset_shares"] == shares


# --------------------------------------------------------- the previous minor version loads


def _expected_2_0() -> dict[str, Any]:
    return json.loads((FIXTURES / "pack_2_0_0.json").read_text(encoding="utf-8"))


def test_a_pack_of_format_2_0_0_loads_as_the_current_format() -> None:
    """WP-1.3h item 1: a file written by the 2.0.0 code loads. Its records keep what it
    recorded; the new fields are filled as documented: the tier from the geometry, the
    resampling counts from the bin-mean share and the finite count, the scale ``unknown``, no
    instrument type, simulated flag or bandpass, and point-value ranges not recorded (None).
    The upgraded pack reads as the current version, with a content hash of its own."""
    expected = _expected_2_0()
    pack = MaterialPack.load(FIXTURES / "pack_2_0_0.parquet")
    assert pack.metadata["pack_format_version"] == PACK_FORMAT_VERSION == "2.2.0"
    assert list(pack.ids) == expected["ids"]
    assert {c: list(pack.members(c)) for c in pack.classes} == expected["classes"]
    assert pack.content_sha256 != expected["content_sha256"]  # the encoding has more columns
    for record, values in zip(pack.records, pack.values, strict=True):
        assert record.geometry == expected["geometry"][record.spectrum_id]
        assert record.reflectance_tier == reflectance_tier(record.geometry)
        assert record.scale == "unknown"
        assert record.measurement_instrument_type is None
        assert record.simulated is None
        assert record.bandpass_fwhm_nm is None
        assert record.point_value_ranges_nm is None
        finite = int(np.isfinite(values).sum())
        assert record.bin_mean_count + record.point_value_count == finite
        assert record.bin_mean_count == round(expected["step_ratio"][record.spectrum_id] * finite)
        assert record.has_missing is expected["has_missing"][record.spectrum_id]


def test_an_upgraded_pack_saves_as_the_current_format_and_round_trips(tmp_path: Path) -> None:
    """WP-1.3h item 1: saving an upgraded pack writes format 2.1.0 and loads back equal."""
    pack = MaterialPack.load(FIXTURES / "pack_2_0_0.parquet")
    again = MaterialPack.load(pack.save(tmp_path / "up.parquet"))
    assert again == pack
    assert again.records == pack.records


def test_a_format_2_0_0_file_is_still_checked_against_its_own_hash(tmp_path: Path) -> None:
    """WP-1.3h item 1: the recorded hash of an old file is verified with the old encoding: a
    value changed without recomputing it is refused; with the hash recomputed (the hash is not
    tamper protection) the file loads."""
    source = FIXTURES / "pack_2_0_0.parquet"

    def edit(table: pa.Table) -> pa.Table:
        return with_column(table, "name", pa.array(["x"] * table.num_rows, pa.string()))

    with pytest.raises(MaterialPackFormatError, match="checksum"):
        MaterialPack.load(forge(source, tmp_path / "bad.parquet", table=edit))
    ok = MaterialPack.load(forge(source, tmp_path / "ok.parquet", table=edit, rehash=True))
    assert {r.name for r in ok.records} == {"x"}


def test_a_greater_minor_than_this_reader_is_refused(tmp_path: Path) -> None:
    """WP-1.3h item 1: the version rule: a file of a greater minor version (2.2.0) is refused,
    naming both versions, even with a valid hash; the current minor (2.2.x) is accepted."""
    pack = build_pack([collection(tmp_path, "fx", [row("fx", 0, 0.3)])], GRID)
    path = pack.save(tmp_path / "p.parquet")
    newer = forge(
        path,
        tmp_path / "n.parquet",
        footer=lambda f: f.update(pack_format_version="2.3.0"),
        rehash=True,
    )
    with pytest.raises(PackVersionError, match="minor version 3") as caught:
        MaterialPack.load(newer)
    assert caught.value.file_version == "2.3.0"
    assert caught.value.reader_version == "2.2.0"
    same = forge(
        path,
        tmp_path / "s.parquet",
        footer=lambda f: f.update(pack_format_version="2.2.9"),
        rehash=True,
    )
    assert MaterialPack.load(same).ids == pack.ids


# ---------------------------------------------------- the new fields are checked on load


@pytest.mark.parametrize(
    ("column", "change", "message"),
    [
        ("reflectance_tier", lambda v: "A" if v != "A" else "B", "reflectance_tier"),
        ("scale", lambda v: "planet", "scale"),
        ("bin_mean_count", lambda v: v + 1, "must equal"),
        ("point_value_count", lambda v: v + 1, "must equal"),
    ],
)
def test_inconsistent_new_fields_are_refused_even_with_the_hash_recomputed(
    tmp_path: Path, column: str, change: Any, message: str
) -> None:
    """WP-1.3h item 1: a forged pack that recomputes the hash still has to be self-consistent:
    the tier is the geometry's, the scale is a known one and the counts add up to the finite
    values."""
    a, b = rich_collections(tmp_path)
    path = build_pack([a, b], GRID).save(tmp_path / "p.parquet")
    values = read_parts(path).spectra.column(column).to_pylist()
    values[0] = change(values[0])
    forged = forge(
        path,
        tmp_path / "f.parquet",
        table=lambda t: with_column(t, column, pa.array(values, t.schema.field(column).type)),
        rehash=True,
    )
    with pytest.raises(MaterialPackFormatError, match=message):
        MaterialPack.load(forged)


def test_point_value_ranges_must_be_ordered_and_recorded_consistently(tmp_path: Path) -> None:
    """WP-1.3h item 1: ranges that overlap, or that exist where ``point_ranges_recorded`` is
    False, are refused (hash recomputed)."""
    path = build_pack([collection(tmp_path, "fx", [row("fx", 0, 0.3)])], GRID).save(
        tmp_path / "p.parquet"
    )

    def lists(low: list[float], high: list[float]) -> Any:
        def edit(table: pa.Table) -> pa.Table:
            table = with_column(
                table, "point_value_low_nm", pa.array([low], pa.list_(pa.float64()))
            )
            return with_column(
                table, "point_value_high_nm", pa.array([high], pa.list_(pa.float64()))
            )

        return edit

    for low, high in (([500.0, 400.0], [600.0, 450.0]), ([500.0], [500.0])):
        forged = forge(path, tmp_path / "o.parquet", table=lists(low, high), rehash=True)
        with pytest.raises(MaterialPackFormatError, match="increasing, disjoint"):
            MaterialPack.load(forged)

    def unrecorded(table: pa.Table) -> pa.Table:
        return with_column(table, "point_ranges_recorded", pa.array([False], pa.bool_()))

    forged = forge(path, tmp_path / "u.parquet", table=unrecorded, rehash=True)
    with pytest.raises(MaterialPackFormatError, match="not recorded"):
        MaterialPack.load(forged)
