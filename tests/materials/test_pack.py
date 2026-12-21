"""Tests for orss.materials.pack (WP-1.3c, acceptance criteria 8 to 10).

Oracles are the values written into the synthetic collection files, the SHA-256 computed with
``hashlib`` in the test, and the binomial standard error for the sampling checks.
"""

from __future__ import annotations

import hashlib
import json
import random
import socket
import tempfile
from collections.abc import Callable
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from packkit import AXIS, FINE_AXIS, GRID, NASA, USGS, USGS_NAME, N, collection, flat, row
from reviewed_refs import REVIEWED_DEFINITIONS
from synthetic import make_footer, make_row

import orss
from orss.core import SpectralGrid
from orss.errors import (
    MaterialError,
    MaterialPackFormatError,
    PackExistsError,
    UnknownMaterialClassError,
    UnknownSpectrumError,
)
from orss.materials import (
    ClassRule,
    ExclusionReport,
    MaterialPack,
    PackSpectrum,
    ProcessingOptions,
    ReasonCode,
    SpectrumRecord,
    build_pack,
)
from orss.materials.pack import PACK_FOOTER_KEY, PACK_FORMAT_VERSION

HYPOTHESIS = settings(max_examples=30, deadline=None, database=None, derandomize=True)


def bits(values: np.ndarray) -> np.ndarray:
    """The float32 array as unsigned integers, so NaN compares equal to NaN, bit for bit."""
    return np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)


def assert_same_pack(a: MaterialPack, b: MaterialPack) -> None:
    """Every part of two packs is identical: arrays bit for bit, records, metadata, classes."""
    assert np.array_equal(a.grid.wavelength_nm, b.grid.wavelength_nm)
    assert np.array_equal(bits(a.values), bits(b.values))
    assert a.values.dtype == b.values.dtype == np.float32
    assert a.records == b.records
    assert a.metadata == b.metadata
    assert a.classes == b.classes
    assert {c: a.members(c) for c in a.classes} == {c: b.members(c) for c in b.classes}
    assert a.content_sha256 == b.content_sha256
    assert a == b


# ---------------------------------------------------------------- a rich synthetic pack


def rich_inputs(tmp_path: Path) -> tuple[Path, Path]:
    """Two collections with licence definitions, dataset citations and every kind of processing.

    ``aa``: s0 mineral CC-BY-4.0; s1 vegetation under a footer-defined LicenseRef with a
    dataset citation; s2 vegetation with a dataset that has no citation of its own; s3 a 5 nm
    spectrum with a 10 nm gap and two clipped pack values; s4 soil, directional-hemispherical.
    ``bb``: three vegetation and two water spectra.
    """
    footer_a = make_footer(
        id="aa",
        license_refs={USGS: dict(REVIEWED_DEFINITIONS[USGS])},
        citation="Collection AA citation.",
    )
    footer_a["datasets"] = {
        "dsa": {"title": "A", "citation": "Dataset A citation.", "spectra_included": 1},
        "dsb": {"title": "B", "spectra_included": 1},
    }
    fine = [0.3 + 1.0e-5 * (w - 400.0) for w in FINE_AXIS]  # a straight line
    fine[FINE_AXIS.index(1000.0)] = float("nan")
    for w in range(470, 531, 5):  # a whole 50 nm pack bin above 1: clipped after averaging
        fine[FINE_AXIS.index(float(w))] = 1.015
    for w in range(570, 631, 5):  # and one below 0
        fine[FINE_AXIS.index(float(w))] = -0.01
    rows_a = [
        row("aa", 0, 0.2),
        row(
            "aa",
            1,
            0.3,
            material_category="vegetation",
            material_name="Veg grass",
            license=USGS,
            dataset_id="dsa",
        ),
        row(
            "aa",
            2,
            0.4,
            material_category="vegetation",
            material_name="Veg oak",
            license="MIT",
            dataset_id="dsb",
        ),
        make_row(
            3,
            id="aa:s3",
            collection="aa",
            wavelengths=FINE_AXIS,
            values=fine,
            license="CC0-1.0",
            material_category="vegetation",
            material_name="Veg fine",
        ),
        row(
            "aa",
            4,
            0.5,
            material_category="soil",
            geometry="directional_hemispherical",
            license="Apache-2.0",
        ),
    ]
    rows_b = [
        row("bb", i, 0.1 + 0.1 * i, material_category="vegetation", material_name=f"Veg {i}")
        for i in range(3)
    ] + [
        row("bb", i, 0.6 + 0.05 * i, material_category="water", material_name=f"Lake {i}")
        for i in (3, 4)
    ]
    return (
        collection(tmp_path, "aa", rows_a, footer=footer_a),
        collection(tmp_path, "bb", rows_b),
    )


@pytest.fixture
def rich(tmp_path: Path) -> tuple[MaterialPack, Path, Path]:
    a, b = rich_inputs(tmp_path)
    return build_pack([a, b], GRID), a, b


# ---------------------------------------------------------------- AC8: classes and sampling


def test_default_class_is_the_material_category(rich: tuple[MaterialPack, Path, Path]) -> None:
    """WP-1.3 AC8: with no rules a spectrum's class is its material_category, and a class
    holds many spectra."""
    pack = rich[0]
    assert pack.classes == ("mineral", "soil", "vegetation", "water")
    assert pack.members("vegetation") == ("aa:s1", "aa:s2", "aa:s3", "bb:s0", "bb:s1", "bb:s2")
    assert pack.members("water") == ("bb:s3", "bb:s4")
    assert pack.members("mineral") == ("aa:s0",)
    assert all(r.class_name == r.material_category for r in pack.records)


def test_class_rules_override_category_in_order(tmp_path: Path) -> None:
    """WP-1.3 AC8: ordered rules on category and name override the default; the first
    matching rule wins; a rule matching nothing creates no class."""
    a, b = rich_inputs(tmp_path)
    rules = [
        ClassRule("grass", name_patterns=("*grass*",)),
        ClassRule("trees", categories=frozenset({"vegetation"}), name_patterns=("Veg o*",)),
        ClassRule("wet", categories=frozenset({"water"})),
        ClassRule("everything_veg", categories=frozenset({"vegetation"})),
        ClassRule("never", name_patterns=("no such material",)),
    ]
    pack = build_pack([a, b], GRID, class_rules=rules)
    assert pack.members("grass") == ("aa:s1",)
    assert pack.members("trees") == ("aa:s2",)
    assert pack.members("wet") == ("bb:s3", "bb:s4")
    assert pack.members("everything_veg") == ("aa:s3", "bb:s0", "bb:s1", "bb:s2")
    assert pack.classes == ("everything_veg", "grass", "mineral", "soil", "trees", "wet")
    with pytest.raises(UnknownMaterialClassError):
        pack.members("never")
    # Rules are applied to the same spectra whatever the order of the files.
    assert build_pack([b, a], GRID, class_rules=rules) == pack


def test_classes_partition_the_spectra(rich: tuple[MaterialPack, Path, Path]) -> None:
    """WP-1.3 AC8: every spectrum is in exactly one class, and no class is empty."""
    pack = rich[0]
    seen: list[str] = []
    for name in pack.classes:
        members = pack.members(name)
        assert members, f"class {name} is empty"
        assert all(pack.get(m).record.class_name == name for m in members)
        seen += members
    assert sorted(seen) == list(pack.ids)
    assert len(set(seen)) == len(seen)


def five_member_pack(tmp_path: Path) -> MaterialPack:
    rows = [row("aa", i, 0.1 * (i + 1)) for i in range(5)]
    return build_pack([collection(tmp_path, "aa", rows)], GRID)


def test_sampling_is_reproducible_per_seed(tmp_path: Path) -> None:
    """WP-1.3 AC8: the same seed gives the same sequence of draws; draws are members of the
    class; sampling does not change the pack."""
    pack = five_member_pack(tmp_path)
    before = pack.content_sha256

    def draws(seed: int) -> list[str]:
        rng = np.random.default_rng(seed)
        return [pack.sample("mineral", rng).record.spectrum_id for _ in range(50)]

    assert draws(11) == draws(11)
    assert set(draws(11)) <= set(pack.members("mineral"))
    assert pack.content_sha256 == before


def test_different_seeds_give_different_draws(tmp_path: Path) -> None:
    """WP-1.3 AC8: different seeds give different sequences. For two seeds the chance that
    30 uniform draws over 5 members coincide is 5**-30 (about 1e-21); the seeds are spawned
    from a SeedSequence, not consecutive integers."""
    pack = five_member_pack(tmp_path)
    seeds = np.random.SeedSequence(20260101).spawn(20)
    sequences = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        sequences.append(tuple(pack.sample("mineral", rng).record.spectrum_id for _ in range(30)))
    assert len(set(sequences)) == len(sequences)
    assert len({s[0] for s in sequences}) > 1


def test_every_member_is_drawn_roughly_uniformly(tmp_path: Path) -> None:
    """WP-1.3 AC8: over many draws every member appears, with counts within 5 standard errors
    of uniform. With M = 5000 draws and p = 1/5 each count is Binomial(M, p): mean 1000,
    standard error sqrt(M p (1 - p)) = 28.3; the bound |z| < 5 is 141 draws. Seed derived with
    SeedSequence."""
    pack = five_member_pack(tmp_path)
    draws, p = 5000, 1 / 5
    rng = np.random.default_rng(np.random.SeedSequence(7).spawn(1)[0])
    counts = dict.fromkeys(pack.members("mineral"), 0)
    for _ in range(draws):
        counts[pack.sample("mineral", rng).record.spectrum_id] += 1
    standard_error = np.sqrt(draws * p * (1 - p))
    assert min(counts.values()) > 0
    for member, count in counts.items():
        assert abs(count - draws * p) < 5 * standard_error, (member, count)


def test_documented_draw_rule(tmp_path: Path) -> None:
    """WP-1.3 AC8: the docstring's rule: draw ``members[rng.integers(len(members))]`` over the
    class's ids in sorted order, so the same generator state gives the same spectrum."""
    pack = five_member_pack(tmp_path)
    members = pack.members("mineral")
    assert members == tuple(sorted(members))
    for seed in range(5):
        expected = members[int(np.random.default_rng(seed).integers(len(members)))]
        assert pack.sample("mineral", np.random.default_rng(seed)).record.spectrum_id == expected


def test_sampling_ignores_global_random_state(tmp_path: Path) -> None:
    """WP-1.3 AC8: neither ``numpy.random.seed`` nor Python's ``random`` affects a draw, and
    sampling does not consume either global state."""
    pack = five_member_pack(tmp_path)
    saved_numpy, saved_python = np.random.get_state(), random.getstate()
    try:
        results = []
        for global_seed in (1, 2, 3):
            np.random.seed(global_seed)
            random.seed(global_seed)
            rng = np.random.default_rng(99)
            results.append([pack.sample("mineral", rng).record.spectrum_id for _ in range(20)])
        assert results[0] == results[1] == results[2]
        np.random.seed(5)
        random.seed(5)
        numpy_state, python_state = np.random.get_state(), random.getstate()
        pack.sample("mineral", np.random.default_rng(1))
        after = np.random.get_state()
        assert numpy_state[0] == after[0]
        assert np.array_equal(numpy_state[1], after[1])
        assert numpy_state[2:] == after[2:]
        assert python_state == random.getstate()
    finally:
        np.random.set_state(saved_numpy)
        random.setstate(saved_python)


def test_sample_errors(rich: tuple[MaterialPack, Path, Path]) -> None:
    """WP-1.3 AC8: an unknown class raises UnknownMaterialClassError naming the classes; a
    non-Generator raises TypeError; a pack with no spectra has no class to sample."""
    pack = rich[0]
    rng = np.random.default_rng(0)
    with pytest.raises(UnknownMaterialClassError, match="no material class 'ice'") as info:
        pack.sample("ice", rng)
    assert "vegetation" in str(info.value)
    with pytest.raises(UnknownMaterialClassError):
        pack.sample(None, rng)  # type: ignore[arg-type]
    for bad in (np.random.RandomState(0), 12345, None):
        with pytest.raises(TypeError, match=r"numpy\.random\.Generator"):
            pack.sample("water", bad)  # type: ignore[arg-type]
    with pytest.raises(UnknownMaterialClassError):
        pack.members("ice")


def test_an_empty_class_cannot_exist(tmp_path: Path) -> None:
    """WP-1.3 AC8: classes come from the spectra, so none is empty: when every spectrum is
    refused the pack has no classes at all."""
    path = collection(tmp_path, "aa", [row("aa", 0, license="NOASSERTION")])
    pack = build_pack([path], GRID)
    assert len(pack) == 0
    assert pack.classes == ()
    assert pack.ids == ()
    assert pack.values.shape == (0, GRID.size)
    with pytest.raises(UnknownMaterialClassError):
        pack.sample("mineral", np.random.default_rng(0))
    assert len(pack.exclusions) == 1
    saved = pack.save(tmp_path / "empty.parquet")
    assert_same_pack(MaterialPack.load(saved), pack)


# ---------------------------------------------------------------- AC9: provenance


def test_spectrum_provenance_fields(rich: tuple[MaterialPack, Path, Path]) -> None:
    """WP-1.3 AC9: each spectrum records source id, class, name, category, geometry, licence,
    dataset citation and its processing, with the values written into the source files."""
    pack = rich[0]
    s1 = pack.get("aa:s1").record
    assert s1.spectrum_id == "aa:s1"
    assert s1.collection_id == "aa"
    assert s1.original_id == "orig1"
    assert (s1.name, s1.material_name) == ("Sample 1", "Veg grass")
    assert (s1.material_category, s1.class_name) == ("vegetation", "vegetation")
    assert (s1.quantity, s1.geometry, s1.reflectance_kind) == (
        "reflectance",
        "biconical",
        "reflectance_factor",
    )
    assert (s1.license, s1.license_basis) == (USGS, (USGS,))
    assert (s1.dataset_id, s1.citation) == ("dsa", "Dataset A citation.")
    assert s1.source_file == "aa.parquet"
    assert s1.source_wavelength_unit == "nm"
    assert (s1.source_min_nm, s1.source_max_nm, s1.source_samples) == (400.0, 2500.0, N)
    # Dataset without a citation falls back to the collection's; so does no dataset at all.
    assert pack.get("aa:s2").record.citation == "Collection AA citation."
    assert pack.get("aa:s0").record.citation == "Collection AA citation."
    assert pack.get("aa:s0").record.dataset_id is None
    assert pack.get("aa:s4").record.reflectance_kind == "albedo"


def test_processing_is_recorded_per_spectrum(rich: tuple[MaterialPack, Path, Path]) -> None:
    """WP-1.3 AC9, WP-1.3e R7: fills with their width, missing ranges with their reason, clipping
    (count, largest excursion, ranges, sign) and the resampling method are recorded for the
    spectrum they happened to, and only for it."""
    pack = rich[0]
    s3 = pack.get("aa:s3").record
    assert s3.filled_ranges_nm == ((995.0, 1005.0),)  # bracketing measured samples: width 10 nm
    assert s3.missing_ranges == ((1000.0, 1000.0, "not_finite"),)
    assert not s3.has_missing
    assert s3.measured_fraction == 1.0
    assert s3.measured_ranges_nm == ((400.0, 2500.0),)  # the whole pack range
    assert s3.clipped_samples == 2  # pack values, one per excursion, after averaging
    assert s3.clip_ranges == ((500.0, 500.0, 1), (600.0, 600.0, -1))
    # The larger excursion is 1.015 - 1 = 0.015; float32 stores 1.015 within 6e-8 (2**-24).
    assert s3.clip_max_excursion == pytest.approx(0.015, abs=1e-6)
    # WP-1.3f: bin means at the 41 interior points (full 50 nm bins, 11 samples each), point
    # values at the two end points (the end bins reach 25 nm beyond the 400 to 2500 nm source):
    # ``step_ratio`` is the bin-mean share 41 / 43.
    assert (s3.resampling, s3.source_samples) == ("mixed", len(FINE_AXIS))
    assert s3.step_ratio == pytest.approx(41.0 / 43.0, rel=1e-12, abs=0)
    assert s3.source_max_step_nm == 5.0
    assert s3.noise_sigma_median is None  # 5 nm steps are too coarse to separate noise (R1)
    s0 = pack.get("aa:s0").record
    assert (s0.resampling, s0.step_ratio) == ("point_value", 0.0)  # one source sample per bin
    assert (s0.filled_ranges_nm, s0.clipped_samples, s0.clip_max_excursion) == ((), 0, 0.0)
    assert (s0.noise_sigma_median, s0.noise_sigma_max) == (None, None)  # 50 nm steps: no estimate
    # The clipped values are inside [0, 1] in the pack.
    assert pack.get("aa:s3").values.min() >= 0.0
    assert pack.get("aa:s3").values.max() <= 1.0


def test_resampling_rule_is_decided_per_pack_value(tmp_path: Path) -> None:
    """WP-1.3 AC9 as changed by WP-1.3f: on a coarser pack grid (step 200 nm, source step 50 nm)
    the nine interior values are bin means and the two end values (their bins reach beyond the
    400 to 2400 nm source) point values; the same spectrum on the source's own grid has
    point values only."""
    path = collection(tmp_path, "aa", [row("aa", 0)])
    coarse = build_pack([path], SpectralGrid.regular(400.0, 2400.0, 200.0))
    assert coarse.records[0].resampling == "mixed"
    assert coarse.records[0].step_ratio == pytest.approx(9.0 / 11.0, rel=1e-12, abs=0)
    assert build_pack([path], GRID).records[0].resampling == "point_value"


def test_pack_level_provenance(rich: tuple[MaterialPack, Path, Path]) -> None:
    """WP-1.3 AC9: the pack records the grid, selection, licence policy, processing options,
    class rules, source file checksums, software version and licence definitions."""
    pack, path_a, path_b = rich
    meta = pack.metadata
    assert meta["grid_wavelength_nm"] == GRID.wavelength_nm.tolist()
    assert meta["selection"]["quantity"] == "reflectance"
    assert meta["selection"]["coverage_nm"] is None
    assert meta["required_coverage_nm"] is None  # WP-1.3e: no extent requirement by default
    assert meta["licence_policy"]["name"] == "commercial_redistributable"
    assert "CC-BY-4.0" in meta["licence_policy"]["allowed"]
    assert meta["licence_policy"]["allowed_refs"][USGS]["name"] == USGS_NAME
    assert meta["processing"]["max_gap_nm"] == 10.0
    assert meta["class_rules"] == []
    assert meta["software"] == {"name": "orss", "version": orss.__version__}
    assert meta["pack_format_version"] == PACK_FORMAT_VERSION
    assert [s["collection_id"] for s in meta["sources"]] == ["aa", "bb"]
    for source, path in zip(meta["sources"], (path_a, path_b), strict=True):
        assert source["file_name"] == path.name
        assert source["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert source["format_version"] == "1.0.0"
        assert source["num_rows"] == 5
    assert meta["licences_included"] == {
        "Apache-2.0": 1,
        "CC-BY-4.0": 6,
        "CC0-1.0": 1,
        "MIT": 1,
        USGS: 1,
    }


def test_licence_definitions_and_citations_travel_with_the_pack(
    rich: tuple[MaterialPack, Path, Path], tmp_path: Path
) -> None:
    """WP-1.3 AC9: a LicenseRef- defined in a source footer has its definition in the pack,
    and the collection and per-dataset citations do too; the complete source footer is kept;
    all of it survives save and load."""
    pack = rich[0]
    loaded = MaterialPack.load(pack.save(tmp_path / "rich.parquet"))
    for candidate in (pack, loaded):
        meta = candidate.metadata
        assert meta["licence_definitions"]["aa"] == {USGS: REVIEWED_DEFINITIONS[USGS]}
        assert meta["licence_definitions"]["bb"] == {}
        assert meta["citations"]["aa"] == {
            "collection": "Collection AA citation.",
            "datasets": {"dsa": "Dataset A citation.", "dsb": None},
        }
        assert meta["citations"]["bb"]["collection"] == "Synthetic, A. (2026). A test collection."
        footer = meta["sources"][0]["footer"]
        assert footer["collection"]["license_refs"][USGS]["name"] == USGS_NAME
        assert footer["datasets"]["dsa"]["citation"] == "Dataset A citation."


def test_unreviewed_licence_definition_is_not_admitted_and_is_reported(tmp_path: Path) -> None:
    """WP-1.3 AC9/AC11: the same LicenseRef- identifier with a different definition in
    another file is excluded, and the report says so (the definition is part of the decision)."""
    footer = make_footer(id="aa", license_refs={NASA: {"name": "Something else entirely"}})
    path = collection(tmp_path, "aa", [row("aa", 0, license=NASA)], footer=footer)
    pack = build_pack([path], GRID)
    assert len(pack) == 0
    (entry,) = pack.exclusions.entries
    assert entry.reason is ReasonCode.LICENCE_REF_DEFINITION_MISMATCH
    assert "Something else entirely" in entry.detail


# ---------------------------------------------------------------- AC10: round trip, determinism


def test_save_then_load_gives_an_equal_pack(
    rich: tuple[MaterialPack, Path, Path], tmp_path: Path
) -> None:
    """WP-1.3 AC10: save then load gives an equal pack: arrays bit for bit, every metadata
    field, class membership and provenance."""
    pack = rich[0]
    loaded = MaterialPack.load(pack.save(tmp_path / "pack.parquet"))
    assert_same_pack(loaded, pack)
    assert loaded.exclusions == pack.exclusions
    assert [r.filled_ranges_nm for r in loaded.records] == [
        r.filled_ranges_nm for r in pack.records
    ]
    assert loaded.get("aa:s1").record == pack.get("aa:s1").record
    assert repr(loaded) == repr(pack)


def test_building_twice_gives_identical_content_and_files(
    rich: tuple[MaterialPack, Path, Path], tmp_path: Path
) -> None:
    """WP-1.3 AC10: building twice from the same inputs gives identical content. The saved
    Parquet file is also byte-identical on the same machine and library versions (the writer
    is single-threaded for these row counts and stores no time stamp); this is asserted
    here, but only the content hash, not the file bytes, is promised across pyarrow versions."""
    _, a, b = rich
    first = build_pack([a, b], GRID)
    second = build_pack([b, a], GRID)
    assert_same_pack(first, second)
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    file_one = first.save(tmp_path / "x" / "pack.parquet")
    file_two = second.save(tmp_path / "y" / "pack.parquet")
    assert file_one.read_bytes() == file_two.read_bytes()


def test_nothing_machine_specific_is_stored(
    rich: tuple[MaterialPack, Path, Path], tmp_path: Path
) -> None:
    """WP-1.3 AC10: no timestamp, host name or absolute path is stored unless supplied; the
    same inputs in another directory give the same pack."""
    pack, a, b = rich
    saved = pack.save(tmp_path / "pack.parquet")
    footer = pq.read_schema(saved).metadata[PACK_FOOTER_KEY].decode()
    assert str(tmp_path) not in footer
    assert str(tmp_path.resolve()) not in footer
    assert socket.gethostname() not in footer
    assert pack.metadata["created"] is None
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    copies = [Path(shutil_copy(p, elsewhere)) for p in (a, b)]
    assert build_pack(copies, GRID) == pack
    stamped = build_pack([a, b], GRID, created="2026-02-03T04:05:06Z")
    assert stamped.metadata["created"] == "2026-02-03T04:05:06Z"
    assert stamped != pack
    assert stamped.records == pack.records


def shutil_copy(source: Path, directory: Path) -> str:
    target = directory / source.name
    target.write_bytes(source.read_bytes())
    return str(target)


def test_arrays_and_metadata_returned_by_the_pack_are_read_only(
    rich: tuple[MaterialPack, Path, Path],
) -> None:
    """WP-1.3 AC10: arrays returned by the pack are read-only, as are its attributes;
    mutating a returned metadata dict does not change the pack."""
    pack = rich[0]
    assert not pack.values.flags.writeable
    for view in (pack.get("aa:s0").values, pack.sample("water", np.random.default_rng(0)).values):
        assert not view.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            view[0] = 0.5
    assert not next(iter(pack)).values.flags.writeable
    assert not pack.grid.wavelength_nm.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        pack.values[0, 0] = 0.5
    with pytest.raises(AttributeError, match="immutable"):
        pack.values = pack.values  # type: ignore[misc]
    with pytest.raises(AttributeError, match="immutable"):
        del pack.grid
    with pytest.raises(FrozenInstanceError):
        pack.records[0].name = "x"  # type: ignore[misc]
    before = pack.content_sha256
    meta = pack.metadata
    meta["selection"]["quantity"] = "emissivity"
    assert pack.metadata["selection"]["quantity"] == "reflectance"
    assert pack.content_sha256 == before


def test_pack_copies_its_input_array() -> None:
    """WP-1.3 AC10: the constructor copies ``values``, so the caller's array cannot change
    the pack afterwards."""
    values = np.full((1, GRID.size), 0.5, dtype=np.float32)
    record = _record("aa:s0")
    pack = MaterialPack(GRID, values, [record], {})
    values[0, 0] = 0.9
    assert pack.values[0, 0] == np.float32(0.5)


def test_lookup_and_iteration(rich: tuple[MaterialPack, Path, Path]) -> None:
    """WP-1.3 AC10: lookup by id, iteration in id order, len, and the unknown-id error."""
    pack = rich[0]
    assert len(pack) == 10
    assert pack.ids == tuple(sorted(pack.ids))
    spectrum = pack.get("bb:s1")
    assert isinstance(spectrum, PackSpectrum)
    # bb:s1 is level 0.2 with the helper's 1e-3 ripple; float32 has relative error 6e-8.
    assert spectrum.values == pytest.approx(np.array(flat(0.2)), abs=1e-7)
    assert [s.record.spectrum_id for s in pack] == list(pack.ids)
    with pytest.raises(UnknownSpectrumError, match="no spectrum 'zz:s9'"):
        pack.get("zz:s9")
    with pytest.raises(UnknownSpectrumError):
        pack.get(None)  # type: ignore[arg-type]
    assert pack != "pack"
    assert pack == pack
    assert hash(pack) == hash(pack)


def test_render_ready_view_guarantees_range_and_no_nan(tmp_path: Path) -> None:
    """WP-1.3 AC10 (ADR 0001 decision 5), R8: a pack with a partly measured spectrum exposes the
    NaN in the full view; the render-ready view leaves that spectrum out, so its values are all
    finite and in [0, 1], and says so in the exclusion report."""
    levels = flat(0.4)
    wavelengths = [w for w in AXIS if not 940.0 < w < 1060.0]  # a hole in the axis: step 200 nm
    gappy_values = [v for w, v in zip(AXIS, levels, strict=True) if w in set(wavelengths)]
    rows = [
        row("aa", 0, 0.3),
        row("aa", 1, 0.5, wavelengths=wavelengths, values=gappy_values),
        row("aa", 2, 0.7),
    ]
    path = collection(tmp_path, "aa", rows)
    pack = build_pack([path], GRID)
    assert pack.ids == ("aa:s0", "aa:s1", "aa:s2")
    gappy = pack.get("aa:s1")
    assert np.isnan(gappy.values).sum() == 3  # exposed, exactly where it was
    assert np.isnan(gappy.values[AXIS.index(1000)])
    assert not pack.is_render_ready
    assert gappy.record.has_missing
    assert gappy.has_missing
    assert gappy.record.missing_ranges == ((900.0, 1100.0, "axis_hole"),)
    low, high = gappy.measured_ranges_nm
    assert low[0] == 400.0
    assert high[1] == 2500.0
    assert 900.0 <= low[1] <= 925.0
    assert 1075.0 <= high[0] <= 1100.0
    assert not pack.get("aa:s0").has_missing
    ready = pack.render_ready()
    assert ready.ids == ("aa:s0", "aa:s2")
    assert ready.is_render_ready
    assert np.isfinite(ready.values).all()
    assert ready.values.min() >= 0.0
    assert ready.values.max() <= 1.0
    (entry,) = ready.exclusions.entries
    assert (entry.spectrum_id, entry.reason) == ("aa:s1", ReasonCode.UNFILLED_GAP)
    assert "axis_hole" in entry.detail
    # The original is unchanged and its report has no such entry.
    assert len(pack) == 3
    assert len(pack.exclusions) == 0
    # Both survive save and load, with the NaN bit for bit.
    assert_same_pack(MaterialPack.load(pack.save(tmp_path / "full.parquet")), pack)
    assert_same_pack(MaterialPack.load(ready.save(tmp_path / "ready.parquet")), ready)
    # Class membership follows.
    assert ready.members("mineral") == ("aa:s0", "aa:s2")
    # With a floor above what the spectrum measures, the builder refuses it instead.
    refused = build_pack([path], GRID, processing=ProcessingOptions(min_measured_fraction=0.99))
    assert refused.ids == ("aa:s0", "aa:s2")
    assert refused.is_render_ready
    assert refused.exclusions.totals == {"insufficient_coverage": 1}
    assert refused.render_ready() is refused


def test_saving_does_not_overwrite_unless_asked(tmp_path: Path) -> None:
    """WP-1.3 AC10: save refuses to replace a file (PackExistsError) unless overwrite=True,
    leaves the existing file intact, and leaves no temporary file behind."""
    path = collection(tmp_path, "aa", [row("aa", 0)])
    pack = build_pack([path], GRID)
    target = tmp_path / "pack.parquet"
    pack.save(target)
    original = target.read_bytes()
    with pytest.raises(PackExistsError):
        pack.save(target)
    assert target.read_bytes() == original
    other = build_pack([path], GRID, created="2026-01-01T00:00:00Z")
    other.save(target, overwrite=True)
    assert MaterialPack.load(target) == other
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".")) == []


def test_failed_write_leaves_the_target_and_no_temporary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.3 AC10: if writing fails part way the existing file is untouched (the write is to
    a temporary sibling, renamed only on success) and the temporary is removed."""
    path = collection(tmp_path, "aa", [row("aa", 0)])
    pack = build_pack([path], GRID)
    target = tmp_path / "pack.parquet"
    pack.save(target)
    original = target.read_bytes()

    def explode(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(pq, "write_table", explode)
    with pytest.raises(OSError, match="disk full"):
        pack.save(target, overwrite=True)
    assert target.read_bytes() == original
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def test_file_layout_is_documented_parquet(
    rich: tuple[MaterialPack, Path, Path], tmp_path: Path
) -> None:
    """WP-1.3 AC10: a pack file is ordinary Parquet: one row per spectrum, values as
    fixed-size list<float32> of the grid's length, and the JSON footer under
    ``orss_material_pack`` that any reader can parse."""
    pack = rich[0]
    saved = pack.save(tmp_path / "pack.parquet")
    schema = pq.read_schema(saved)
    assert schema.field("values").type == pa.list_(pa.float32(), GRID.size)
    assert schema.field("spectrum_id").type == pa.string()
    assert schema.field("license_basis").type == pa.list_(pa.string())
    assert schema.field("has_missing").type == pa.bool_()
    assert schema.field("source_samples").type == pa.int64()
    assert schema.names[-1] == "values"
    table = pq.read_table(saved)
    assert table.num_rows == len(pack)
    assert table.column("spectrum_id").to_pylist() == list(pack.ids)
    footer = json.loads(schema.metadata[PACK_FOOTER_KEY])
    assert footer == pack.metadata
    assert footer["content_sha256"] == pack.content_sha256


# ---------------------------------------------------------------- constructor invariants


def _record(spectrum_id: str, *, has_missing: bool = False, **changes: Any) -> SpectrumRecord:
    fields: dict[str, Any] = {
        "spectrum_id": spectrum_id,
        "class_name": "mineral",
        "collection_id": "aa",
        "original_id": "o",
        "name": "n",
        "material_name": "m",
        "material_category": "mineral",
        "quantity": "reflectance",
        "geometry": "biconical",
        "reflectance_kind": "reflectance_factor",
        "license": "MIT",
        "license_basis": ("MIT",),
        "dataset_id": None,
        "citation": "c",
        "source_file": "aa.parquet",
        "source_wavelength_unit": "nm",
        "source_min_nm": 400.0,
        "source_max_nm": 2500.0,
        "source_samples": 3,
        "resampling": "interpolate",
        "step_ratio": 1.0,
        "source_max_step_nm": 5.0,
        "measured_ranges_nm": ((400.0, 2500.0),),
        "measured_fraction": 1.0,
        "missing_ranges": (),
        "filled_ranges_nm": (),
        "clipped_samples": 0,
        "clip_max_excursion": 0.0,
        "clip_ranges": (),
        "noise_sigma_median": None,
        "noise_sigma_max": None,
        "has_missing": has_missing,
    }
    fields.update(changes)
    return SpectrumRecord(**fields)


def test_constructor_refuses_inconsistent_content() -> None:
    """WP-1.3 AC10: the constructor checks the documented invariants: shape, sorted unique
    ids, values in [0, 1] or NaN, and has_missing agreeing with the NaN in the values."""
    good = np.full((2, GRID.size), 0.5, dtype=np.float32)
    records = [_record("aa:s0"), _record("aa:s1")]
    MaterialPack(GRID, good, records, {})
    with pytest.raises(MaterialPackFormatError, match="shape"):
        MaterialPack(GRID, good[:1], records, {})
    with pytest.raises(MaterialPackFormatError, match="shape"):
        MaterialPack(GRID, good[:, :-1], records, {})
    with pytest.raises(MaterialPackFormatError, match="sorted by id"):
        MaterialPack(GRID, good, records[::-1], {})
    with pytest.raises(MaterialPackFormatError, match="no duplicates"):
        MaterialPack(GRID, good, [records[0], records[0]], {})
    for bad_value in (1.5, -0.1, np.inf):
        bad = good.copy()
        bad[0, 3] = bad_value
        with pytest.raises(MaterialPackFormatError, match=r"\[0, 1\]"):
            MaterialPack(GRID, bad, records, {})
    nan = good.copy()
    nan[1, 2] = np.nan
    with pytest.raises(MaterialPackFormatError, match="has_missing"):
        MaterialPack(GRID, nan, records, {})
    MaterialPack(GRID, nan, [records[0], _record("aa:s1", has_missing=True)], {})
    with pytest.raises(MaterialPackFormatError, match="has_missing"):
        MaterialPack(GRID, good, [records[0], _record("aa:s1", has_missing=True)], {})


def test_pack_errors_are_material_errors_and_value_errors() -> None:
    """WP-1.3 AC8/AC10: the pack's exceptions derive from MaterialError so callers can catch
    them together; unknown names are also KeyError, format errors also ValueError."""
    assert issubclass(MaterialPackFormatError, (MaterialError, ValueError))
    assert issubclass(UnknownMaterialClassError, (MaterialError, KeyError))
    assert issubclass(UnknownSpectrumError, (MaterialError, KeyError))
    assert issubclass(PackExistsError, (MaterialError, FileExistsError))


# ---------------------------------------------------------------- hostile input to load


def rewrite(
    source: Path,
    target: Path,
    *,
    table: Callable[[pa.Table], pa.Table] | None = None,
    footer: Callable[[dict[str, Any]], Any] | None = None,
) -> Path:
    """Write a modified copy of a pack file: edit its table and/or its footer."""
    data = pq.read_table(source)
    meta = json.loads(data.schema.metadata[PACK_FOOTER_KEY])
    if footer is not None:
        replaced = footer(meta)
        meta = meta if replaced is None else replaced
    if table is not None:
        data = table(data)
    data = data.replace_schema_metadata({PACK_FOOTER_KEY: json.dumps(meta).encode()})
    pq.write_table(data, target)
    return target


def with_column(data: pa.Table, name: str, column: pa.Array | pa.ChunkedArray) -> pa.Table:
    return data.set_column(data.schema.get_field_index(name), name, column)


def values_column(array: np.ndarray, dtype: pa.DataType | None = None) -> pa.Array:
    dtype = pa.float32() if dtype is None else dtype
    return pa.FixedSizeListArray.from_arrays(
        pa.array(array.reshape(-1), type=dtype), array.shape[1]
    )


@pytest.fixture
def saved(tmp_path: Path) -> tuple[Path, MaterialPack]:
    pack = five_member_pack(tmp_path)
    return pack.save(tmp_path / "good.parquet"), pack


def test_load_refuses_a_missing_or_unreadable_file(tmp_path: Path, saved: Any) -> None:
    """WP-1.3 AC10: a missing file, a truncated file and a non-Parquet file each raise
    MaterialPackFormatError (a missing file is reported as not readable, not as OSError)."""
    good, _ = saved
    with pytest.raises(MaterialPackFormatError, match="not a readable Parquet file"):
        MaterialPack.load(tmp_path / "absent.parquet")
    data = good.read_bytes()
    for name, content in (
        ("half.parquet", data[: len(data) // 2]),
        ("head.parquet", data[:4]),
        ("empty.parquet", b""),
        ("text.parquet", b"this is not parquet at all\n" * 50),
        ("noend.parquet", data[:-1]),
    ):
        broken = tmp_path / name
        broken.write_bytes(content)
        with pytest.raises(MaterialPackFormatError, match="not a readable Parquet file"):
            MaterialPack.load(broken)


def test_load_refuses_a_collection_file_and_a_missing_footer(tmp_path: Path, saved: Any) -> None:
    """WP-1.3 AC10: an ordinary Parquet file, or a pack with its footer key removed, is
    refused with a message naming the footer."""
    good, _ = saved
    plain = tmp_path / "plain.parquet"
    pq.write_table(pa.table({"a": [1, 2, 3]}), plain)
    with pytest.raises(MaterialPackFormatError, match="orss_material_pack"):
        MaterialPack.load(plain)
    no_footer = tmp_path / "nofooter.parquet"
    pq.write_table(pq.read_table(good).replace_schema_metadata({}), no_footer)
    with pytest.raises(MaterialPackFormatError, match="orss_material_pack"):
        MaterialPack.load(no_footer)
    other_key = tmp_path / "otherkey.parquet"
    pq.write_table(pq.read_table(good).replace_schema_metadata({b"x": b"{}"}), other_key)
    with pytest.raises(MaterialPackFormatError, match="orss_material_pack"):
        MaterialPack.load(other_key)


@pytest.mark.parametrize(
    "raw",
    [b"not json", b"", b"\xff\xfe\x00", b"{", b"[]", b"3", b'"text"', b"null"],
)
def test_load_refuses_a_footer_that_is_not_a_json_object(
    tmp_path: Path, saved: Any, raw: bytes
) -> None:
    """WP-1.3 AC10: a footer that is not JSON, or not a JSON object, raises
    MaterialPackFormatError (never AttributeError or JSONDecodeError)."""
    good, _ = saved
    target = tmp_path / "bad.parquet"
    pq.write_table(pq.read_table(good).replace_schema_metadata({PACK_FOOTER_KEY: raw}), target)
    with pytest.raises(MaterialPackFormatError):
        MaterialPack.load(target)


@pytest.mark.parametrize("version", ["2.0.0", "0.9.0", "", None, 1, ["1.0.0"]])
def test_load_refuses_another_pack_format_version(
    tmp_path: Path, saved: Any, version: object
) -> None:
    """WP-1.3 AC10: a pack of another (or no) pack_format_version is refused, naming the
    version this ORSS reads."""
    good, _ = saved

    def edit(meta: dict[str, Any]) -> None:
        meta["pack_format_version"] = version

    bad = rewrite(good, tmp_path / "bad.parquet", footer=edit)
    with pytest.raises(MaterialPackFormatError, match="pack_format_version"):
        MaterialPack.load(bad)

    def drop(meta: dict[str, Any]) -> None:
        del meta["pack_format_version"]

    with pytest.raises(MaterialPackFormatError, match="pack_format_version"):
        MaterialPack.load(rewrite(good, tmp_path / "dropped.parquet", footer=drop))


def test_load_refuses_values_of_the_wrong_length_or_type(tmp_path: Path, saved: Any) -> None:
    """WP-1.3 AC10: a values column of the wrong list size, element type, nullability or
    type altogether raises MaterialPackFormatError."""
    good, pack = saved
    array = np.array(pack.values)
    cases: dict[str, Callable[[pa.Table], pa.Table]] = {
        "short": lambda t: with_column(t, "values", values_column(array[:, :-1])),
        "long": lambda t: with_column(
            t, "values", values_column(np.concatenate([array, array[:, :1]], axis=1))
        ),
        "float64": lambda t: with_column(t, "values", values_column(array, pa.float64())),
        "string": lambda t: with_column(t, "values", pa.array(["x"] * t.num_rows)),
        "scalar": lambda t: with_column(t, "values", pa.array(array[:, 0])),
        "ragged": lambda t: with_column(
            t,
            "values",
            pa.array(
                [list(map(float, r[: 5 + i])) for i, r in enumerate(array)], pa.list_(pa.float32())
            ),
        ),
        "null_element": lambda t: with_column(
            t,
            "values",
            pa.array([[None, *map(float, r[1:])] for r in array], pa.list_(pa.float32())),
        ),
        "null_row": lambda t: with_column(
            t,
            "values",
            pa.array([None, *[list(map(float, r)) for r in array[1:]]], pa.list_(pa.float32())),
        ),
    }
    for name, edit in cases.items():
        with pytest.raises(MaterialPackFormatError):
            MaterialPack.load(rewrite(good, tmp_path / f"{name}.parquet", table=edit))


def test_load_accepts_variable_length_list_values_of_the_right_length(
    tmp_path: Path, saved: Any
) -> None:
    """WP-1.3 AC10: a list<float32> (not fixed-size) column whose rows all have the grid's
    length is accepted, since any Parquet writer may produce it; the content hash still
    holds because it is over the values."""
    good, pack = saved
    array = np.array(pack.values)
    edit = lambda t: with_column(  # noqa: E731
        t, "values", pa.array([list(map(float, r)) for r in array], pa.list_(pa.float32()))
    )
    assert_same_pack(MaterialPack.load(rewrite(good, tmp_path / "var.parquet", table=edit)), pack)


def test_load_refuses_values_outside_the_range(tmp_path: Path, saved: Any) -> None:
    """WP-1.3 AC10: a file whose records say it has no missing values but whose spectrum has
    a value outside [0, 1] is refused (the render-ready guarantee cannot be forged); so is
    NaN that the records do not declare, and a value of infinity."""
    good, pack = saved
    for name, bad_value, match in (
        ("high", 1.5, r"\[0, 1\]"),
        ("low", -0.25, r"\[0, 1\]"),
        ("inf", np.inf, r"\[0, 1\]"),
        ("nan", np.nan, "has_missing"),
    ):
        array = np.array(pack.values)
        array[2, 7] = bad_value
        edit = lambda t, a=array: with_column(t, "values", values_column(a))  # noqa: E731
        with pytest.raises(MaterialPackFormatError, match=match):
            MaterialPack.load(rewrite(good, tmp_path / f"{name}.parquet", table=edit))


def test_load_refuses_a_changed_value_even_if_it_is_in_range(tmp_path: Path, saved: Any) -> None:
    """WP-1.3 AC10: any change to the content, even a valid value, breaks the content
    checksum."""
    good, pack = saved
    array = np.array(pack.values)
    array[0, 0] = np.float32(array[0, 0]) + np.float32(0.01)
    edit = lambda t: with_column(t, "values", values_column(array))  # noqa: E731
    with pytest.raises(MaterialPackFormatError, match="checksum"):
        MaterialPack.load(rewrite(good, tmp_path / "changed.parquet", table=edit))


def test_load_refuses_duplicate_or_unsorted_ids(tmp_path: Path, saved: Any) -> None:
    """WP-1.3 AC10: duplicate spectrum ids (rows repeated) and unsorted ids are refused,
    not silently merged or overwritten."""
    good, pack = saved
    n = len(pack)
    duplicated = rewrite(
        good, tmp_path / "dup.parquet", table=lambda t: t.take([0, 0, *range(1, n)])
    )
    with pytest.raises(MaterialPackFormatError, match="no duplicates"):
        MaterialPack.load(duplicated)
    reversed_rows = rewrite(
        good, tmp_path / "rev.parquet", table=lambda t: t.take(list(range(n))[::-1])
    )
    with pytest.raises(MaterialPackFormatError, match="sorted by id"):
        MaterialPack.load(reversed_rows)
    fewer = rewrite(good, tmp_path / "fewer.parquet", table=lambda t: t.slice(0, n - 1))
    with pytest.raises(MaterialPackFormatError, match="checksum"):
        MaterialPack.load(fewer)


def test_class_membership_is_derived_so_it_cannot_dangle(tmp_path: Path, saved: Any) -> None:
    """WP-1.3 AC8/AC10: the file stores no separate membership lists: a spectrum's class is its
    ``class_name`` column, so membership cannot refer to a missing spectrum. Editing a class
    name is caught by the content checksum."""
    good, pack = saved
    names = pa.array(["renamed"] + ["mineral"] * (len(pack) - 1))
    edit = lambda t: with_column(t, "class_name", names)  # noqa: E731
    with pytest.raises(MaterialPackFormatError, match="checksum"):
        MaterialPack.load(rewrite(good, tmp_path / "class.parquet", table=edit))
    footer = json.loads(pq.read_schema(good).metadata[PACK_FOOTER_KEY])
    assert "classes" not in footer
    assert "members" not in footer


@pytest.mark.parametrize(
    "column", ["spectrum_id", "values", "has_missing", "class_name", "measured_low_nm", "name"]
)
def test_load_refuses_a_missing_column(tmp_path: Path, saved: Any, column: str) -> None:
    """WP-1.3 AC10: a pack file lacking a required column raises MaterialPackFormatError."""
    good, _ = saved
    bad = rewrite(good, tmp_path / "bad.parquet", table=lambda t: t.drop_columns([column]))
    with pytest.raises(MaterialPackFormatError):
        MaterialPack.load(bad)


def test_load_refuses_wrongly_typed_or_null_metadata_columns(tmp_path: Path, saved: Any) -> None:
    """WP-1.3 AC10: a metadata column with nulls or the wrong type is refused (through the
    content checksum, since the record no longer equals what was hashed)."""
    good, pack = saved
    n = len(pack)
    cases = {
        "null_name": ("name", pa.array([None] * n, pa.string())),
        "int_name": ("name", pa.array(list(range(n)), pa.int64())),
        "text_samples": ("source_samples", pa.array(["x"] * n, pa.string())),
        "null_flag": ("has_missing", pa.array([None] * n, pa.bool_())),
    }
    for name, (column, array) in cases.items():
        edit = lambda t, c=column, a=array: with_column(t, c, a)  # noqa: E731
        with pytest.raises(MaterialPackFormatError):
            MaterialPack.load(rewrite(good, tmp_path / f"{name}.parquet", table=edit))


def test_load_refuses_a_tampered_footer(tmp_path: Path, saved: Any) -> None:
    """WP-1.3 AC10: editing the footer (selection, grid, checksum, exclusions) is refused:
    by the checksum, by grid validation, or by the report's own consistency check."""
    good, _ = saved

    def selection(meta: dict[str, Any]) -> None:
        meta["selection"]["quantity"] = "emissivity"

    def checksum(meta: dict[str, Any]) -> None:
        meta["content_sha256"] = "0" * 64

    def no_checksum(meta: dict[str, Any]) -> None:
        del meta["content_sha256"]

    def grid_order(meta: dict[str, Any]) -> None:
        meta["grid_wavelength_nm"] = meta["grid_wavelength_nm"][::-1]

    def grid_text(meta: dict[str, Any]) -> None:
        meta["grid_wavelength_nm"] = "400-2500"

    def grid_short(meta: dict[str, Any]) -> None:
        meta["grid_wavelength_nm"] = meta["grid_wavelength_nm"][:5]

    def no_grid(meta: dict[str, Any]) -> None:
        del meta["grid_wavelength_nm"]

    def no_exclusions(meta: dict[str, Any]) -> None:
        del meta["exclusions"]

    for edit in (
        selection,
        checksum,
        no_checksum,
        grid_order,
        grid_text,
        grid_short,
        no_grid,
        no_exclusions,
    ):
        bad = rewrite(good, tmp_path / f"{edit.__name__}.parquet", footer=edit)
        with pytest.raises(MaterialPackFormatError):
            MaterialPack.load(bad)


def test_load_refuses_a_report_whose_totals_disagree(tmp_path: Path) -> None:
    """WP-1.3 AC10/AC11: a pack that carries an exclusion report with wrong totals (written
    with a consistent content hash, as a hostile writer could) is refused on load."""
    path = collection(tmp_path, "aa", [row("aa", 0)])
    pack = build_pack([path], GRID)
    meta = pack.metadata
    meta["exclusions"] = {"totals": {"gap_too_wide": 3}, "excluded_licences": {}, "entries": []}
    forged = MaterialPack(pack.grid, pack.values, pack.records, meta)
    with pytest.raises(MaterialPackFormatError, match="totals"):
        MaterialPack.load(forged.save(tmp_path / "forged.parquet"))
    meta["exclusions"] = {"totals": {}, "excluded_licences": {}, "entries": [["a", "b", "c"]]}
    forged = MaterialPack(pack.grid, pack.values, pack.records, meta)
    with pytest.raises(MaterialPackFormatError):
        MaterialPack.load(forged.save(tmp_path / "forged2.parquet"))
    assert ExclusionReport.from_entries([]).to_dict()["entries"] == []


def test_load_names_the_file_in_the_error(tmp_path: Path) -> None:
    """WP-1.3 AC10: every load error names the file, for the user to find it."""
    bad = tmp_path / "named.parquet"
    bad.write_bytes(b"nope")
    with pytest.raises(MaterialPackFormatError, match=r"named\.parquet"):
        MaterialPack.load(bad)


# ---------------------------------------------------------------- AC10: hypothesis properties


@st.composite
def collections_of_rows(draw: st.DrawFn) -> tuple[list[dict[str, Any]], bool]:
    """A small collection ``pp`` whose rows are accepted or refused for many reasons."""
    count = draw(st.integers(min_value=1, max_value=8))
    rows = []
    for index in range(count):
        level = draw(st.floats(min_value=0.0, max_value=1.3))
        values = flat(level)
        for offset in range(draw(st.integers(min_value=0, max_value=3))):
            values[4 + offset] = float("nan")
        rows.append(
            row(
                "pp",
                index,
                values=values,
                material_category=draw(st.sampled_from(["mineral", "vegetation", "soil"])),
                geometry=draw(st.sampled_from(["biconical", "bidirectional"])),
                license=draw(st.sampled_from(["CC-BY-4.0", "MIT", "CC-BY-NC-4.0", "NOASSERTION"])),
                quantity=draw(st.sampled_from(["reflectance", "reflectance", "transmittance"])),
            )
        )
    return rows, draw(st.booleans())


@HYPOTHESIS
@given(data=collections_of_rows(), permutation=st.randoms(use_true_random=False))
def test_properties_of_built_packs(
    data: tuple[list[dict[str, Any]], bool], permutation: random.Random
) -> None:
    """WP-1.3 AC8/AC10/AC11 (property): for generated collections, the classes partition the
    accepted spectra; accepted plus excluded equals the input; save and load are inverse;
    the render-ready view has values in [0, 1] and no NaN; and the pack does not depend on the
    order of rows in the file."""
    rows, keep_gaps = data
    options = ProcessingOptions(max_gap_nm=20.0 if keep_gaps else 10.0)
    with tempfile.TemporaryDirectory() as name:
        directory = Path(name)
        (directory / "a").mkdir()
        (directory / "b").mkdir()
        path = collection(directory / "a", "pp", rows)
        pack = build_pack([path], GRID, processing=options)

        members = [m for c in pack.classes for m in pack.members(c)]
        assert sorted(members) == list(pack.ids)
        assert len(set(members)) == len(members)
        assert all(pack.members(c) for c in pack.classes)
        assert len(pack) + len(pack.exclusions) == len(rows)
        assert set(pack.ids).isdisjoint(e.spectrum_id for e in pack.exclusions.entries)

        loaded = MaterialPack.load(pack.save(directory / "pack.parquet"))
        assert_same_pack(loaded, pack)

        ready = pack.render_ready()
        assert np.isfinite(ready.values).all()
        assert ready.values.size == 0 or (ready.values.min() >= 0.0 and ready.values.max() <= 1.0)
        assert len(ready) + len(ready.exclusions) == len(rows)

        shuffled = list(rows)
        permutation.shuffle(shuffled)
        other = build_pack([collection(directory / "b", "pp", shuffled)], GRID, processing=options)
        assert other.records == pack.records
        assert np.array_equal(bits(other.values), bits(pack.values))
        assert other.exclusions == pack.exclusions


def test_the_property_generator_reaches_accepted_refused_and_gappy_cases() -> None:
    """Guard for the property test: the generator is not trivially satisfied. Over its
    domain it produces collections with accepted spectra, refused ones and NaN, found by
    sampling it with a derandomised hypothesis run."""
    seen = {"gaps": 0, "high": 0, "licence": 0, "geometry": 0}

    @settings(max_examples=60, deadline=None, database=None, derandomize=True)
    @given(data=collections_of_rows())
    def explore(data: tuple[list[dict[str, Any]], bool]) -> None:
        for r in data[0]:
            seen["gaps"] += any(v != v for v in r["values"])
            seen["high"] += r["values"][0] > 1.1
            seen["licence"] += r["license"] in ("NOASSERTION", "CC-BY-NC-4.0")
            seen["geometry"] += r["geometry"] == "bidirectional"

    explore()
    assert all(count > 0 for count in seen.values()), seen
