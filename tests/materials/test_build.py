"""Tests for orss.materials.build (WP-1.3c): the builder's decisions and its known bug.

Oracles are the values written into the synthetic collection files and the specification of
the rules in ``docs/science/physics/materials.md``; nothing is compared with the builder's earlier
output.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from packkit import (
    AXIS,
    GRID,
    REASONS_CATEGORIES,
    REASONS_NAMES,
    N,
    collection,
    curved,
    flat,
    reasons_collection,
    row,
    write_large_collection,
)
from synthetic import make_footer, make_row, write_collection

from orss.core import SpectralGrid
from orss.errors import DuplicateCollectionError, InvalidSelectionError
from orss.materials import (
    ANY_STATED,
    ClassRule,
    ProcessingOptions,
    ReasonCode,
    Selection,
    build_pack,
)
from orss.materials.collection import open_collection


def fine_axis_row(collection_id: str, values: list[float], axis: list[float]) -> dict:
    return make_row(
        0, id=f"{collection_id}:s0", collection=collection_id, wavelengths=axis, values=values
    )


def ramp(axis: list[float], level: float = 0.3) -> list[float]:
    """Nearly a straight line from ``level`` rising 1e-5 per nm (ripple 1e-3, period 107 nm): not
    constant, almost no curvature, and not exactly straight (WP-1.3i: a perfectly straight run
    of more than 20 nm is a provider's interpolation and is marked)."""
    return [level + 1.0e-5 * (w - 400.0) + 1.0e-3 * math.sin(w / 17.0) for w in axis]


def test_missing_run_that_vanishes_in_resampling_is_not_missing(tmp_path: Path) -> None:
    """WP-1.3 AC4/AC10 (regression, updated for WP-1.3e R3/R7): a missing run narrower than
    the pack grid step can vanish in resampling; ``has_missing`` follows the resampled row, the
    missing-range record stays as provenance.

    Source: 5 nm step, one NaN at 405 nm; ``max_gap_nm=1`` so it is not filled; pack grid 10
    nm, so both 400 and 410 nm are measured source samples and nothing is NaN there.
    """
    axis = [400.0 + 5.0 * i for i in range(421)]
    values = ramp(axis)
    values[axis.index(405.0)] = float("nan")
    path = write_collection(
        tmp_path / "fine.parquet",
        [fine_axis_row("fine", values, axis)],
        footer=make_footer(id="fine"),
    )
    pack = build_pack(
        [path],
        SpectralGrid.regular(400.0, 2500.0, 10.0),
        processing=ProcessingOptions(max_gap_nm=1.0),
    )
    (record,) = pack.records
    assert record.missing_ranges_nm == ((405.0, 405.0, "not_finite"),)  # provenance survives
    assert record.filled_ranges_nm == ()
    assert record.has_missing is False
    assert record.measured_fraction == 1.0
    assert not np.isnan(pack.values).any()
    assert pack.is_render_ready
    assert len(pack.exclusions) == 0
    assert pack.render_ready() is pack


def test_missing_run_that_survives_resampling_is_nan(tmp_path: Path) -> None:
    """WP-1.3 AC4/AC10, R3, R7: a missing run wider than a pack grid step shows as NaN in the
    full pack and ``has_missing`` is True; NaN lies exactly inside the run."""
    axis = [400.0 + 5.0 * i for i in range(421)]
    values = ramp(axis)
    for wavelength in (405.0, 410.0, 415.0, 420.0, 425.0, 430.0, 435.0, 440.0, 445.0):
        values[axis.index(wavelength)] = float("nan")  # missing between 400 and 450 nm
    path = write_collection(
        tmp_path / "fine.parquet",
        [fine_axis_row("fine", values, axis)],
        footer=make_footer(id="fine"),
    )
    pack = build_pack([path], SpectralGrid.regular(400.0, 2500.0, 10.0))
    (record,) = pack.records
    assert record.has_missing is True
    assert record.missing_ranges_nm == ((405.0, 445.0, "not_finite"),)
    assert record.filled_ranges_nm == ()  # bracket 50 nm is wider than the 10 nm limit
    wavelengths = pack.grid.wavelength_nm
    inside = (wavelengths > 400.0) & (wavelengths < 450.0)  # strictly inside the missing run
    assert np.isnan(pack.values[0][inside]).all()
    assert not np.isnan(pack.values[0][~inside]).any()


def test_builder_has_one_flag_per_row_even_if_other_rows_have_no_gap(tmp_path: Path) -> None:
    """WP-1.3 AC10: ``has_missing`` is decided per spectrum when rows are resampled together."""
    axis = [400.0 + 5.0 * i for i in range(421)]
    gappy = ramp(axis, 0.31)
    for wavelength in (405.0, 410.0, 415.0, 420.0, 425.0, 430.0, 435.0, 440.0, 445.0):
        gappy[axis.index(wavelength)] = float("nan")
    rows = [
        make_row(0, id="fine:a", collection="fine", wavelengths=axis, values=ramp(axis)),
        make_row(1, id="fine:b", collection="fine", wavelengths=axis, values=gappy),
    ]
    path = write_collection(tmp_path / "fine.parquet", rows, footer=make_footer(id="fine"))
    pack = build_pack([path], SpectralGrid.regular(400.0, 2500.0, 10.0))
    assert [r.has_missing for r in pack.records] == [False, True]
    ready = pack.render_ready()
    assert ready.ids == ("fine:a",)
    (entry,) = ready.exclusions.by_reason(ReasonCode.UNFILLED_GAP)
    assert entry.spectrum_id == "fine:b"
    assert "not_finite" in entry.detail
    assert "0.9" in entry.detail


# ---------------------------------------------------------------- AC11: the exclusion report


def test_every_reason_code_is_reported_for_its_spectrum(tmp_path: Path) -> None:
    """WP-1.3 AC11: one synthetic collection with a spectrum for every reason a file can
    cause; the exact set of (id, reason) pairs and the totals are as designed."""
    path, expected = reasons_collection(tmp_path)
    pack = build_pack(
        [path],
        GRID,
        selection=Selection(categories=REASONS_CATEGORIES, name_patterns=REASONS_NAMES),
    )
    report = pack.exclusions
    got = {(e.spectrum_id, str(e.reason)) for e in report.entries}
    want = {(sid, reason) for sid, reason in expected.items() if reason is not None}
    assert got == want
    assert set(pack.ids) == {sid for sid, reason in expected.items() if reason is None}
    # Accepted plus excluded is the number of input rows.
    assert len(pack) + len(report) == open_collection(path).num_rows == len(expected)
    # Totals by reason, written out by hand from the design of the collection.
    assert report.totals == {
        "category_not_selected": 1,
        "constant_values": 1,
        "geometry_not_allowed": 1,
        "insufficient_coverage": 2,
        "licence_noassertion": 1,
        "licence_not_allowed": 1,
        "licence_ref_definition_mismatch": 1,
        "name_not_selected": 1,
        "out_of_range": 1,
        "quantity_not_selected": 1,
        "scale_suspect": 1,
        "too_few_samples": 1,
    }
    assert report.excluded_licences == {
        "CC-BY-NC-4.0": 1,
        "LicenseRef-NASA-EOSDIS-Open": 1,
        "NOASSERTION": 1,
    }
    for entry in report.entries:
        assert entry.detail  # every exclusion says why
        assert entry.collection_id == "reasons"
    assert len(report.by_reason("insufficient_coverage")) == 2  # the floor, two ways


def test_reason_codes_outside_the_main_collection(tmp_path: Path) -> None:
    """WP-1.3 AC11: ``axis_unusable`` comes from a degenerate axis; ``unsupported_wavelength_unit``
    from a newer-minor (1.1) file with a unit this reader does not know (a 1.0 file with such a
    unit is refused by the reader); ``unfilled_gap`` from ``render_ready`` (tested in
    test_pack.py)."""
    # axis_unusable: two wavelengths one ulp apart cannot form a SpectralGrid (zero-width bin).
    axis = [400.0 + 200.0 * i for i in range(4)] + [float(np.nextafter(1000.0, 2000.0))]
    axis += [1200.0, 1400.0, 1600.0, 1800.0, 2000.0, 2200.0, 2500.0]
    axis.sort()
    degenerate = write_collection(
        tmp_path / "degenerate.parquet",
        [
            fine_axis_row(
                "degenerate", [0.3 + 0.01 * i + 0.02 * (i % 2) for i in range(len(axis))], axis
            )
        ],
        footer=make_footer(id="degenerate"),
    )
    pack = build_pack([degenerate], GRID)
    assert [(e.spectrum_id, str(e.reason)) for e in pack.exclusions.entries] == [
        ("degenerate:s0", "axis_unusable")
    ]
    # unsupported_wavelength_unit: allowed by the specification's forward-compatibility rule.
    footer = make_footer(id="newer")
    footer["format_version"] = "1.1.0"
    unit_row = row(
        "newer", 0, wavelength_unit="angstrom", wavelength_min_nm=400.0, wavelength_max_nm=2500.0
    )
    newer = collection(tmp_path, "newer", [unit_row, row("newer", 1)], footer=footer)
    pack = build_pack([newer], GRID)
    assert pack.ids == ("newer:s1",)
    (entry,) = pack.exclusions.entries
    assert (entry.spectrum_id, str(entry.reason)) == ("newer:s0", "unsupported_wavelength_unit")
    assert "angstrom" in entry.detail


def test_accepted_spectra_carry_their_processing_record(tmp_path: Path) -> None:
    """WP-1.3 AC9/AC11: accepted spectra from the reasons collection record what was done."""
    path, _ = reasons_collection(tmp_path)
    pack = build_pack(
        [path],
        GRID,
        selection=Selection(categories=REASONS_CATEGORIES, name_patterns=REASONS_NAMES),
    )
    clipped = pack.get("reasons:s5").record
    assert clipped.clipped_samples == 2
    assert clipped.clip_ranges_nm == ((450.0, 450.0, 1), (500.0, 500.0, -1))
    # float32 stores 1.01 as 1.00999999..., relative error <= 2**-24: abs 1e-6 is generous.
    assert clipped.clip_max_excursion == pytest.approx(0.01, abs=1e-6)
    assert pack.get("reasons:s5").values.max() == 1.0
    assert pack.get("reasons:s5").values.min() == 0.0
    filled = pack.get("reasons:s6").record
    assert filled.filled_ranges_nm == ((995.0, 1005.0),)
    assert filled.missing_ranges_nm == ((1000.0, 1000.0, "not_finite"),)
    assert not filled.has_missing
    # the nearly straight line of ``packkit.curved`` with the missing 1000 nm sample interpolated
    # linearly from its 5 nm neighbours, averaged over the symmetric 50 nm bin [975, 1025] nm: the
    # trapezoid sum over the 11 nodes written out here (float32 rounding 3e-8).
    nodes = np.arange(975.0, 1025.1, 5.0)
    node_values = np.array([curved(0.4, w) for w in nodes])
    node_values[5] = 0.5 * (node_values[4] + node_values[6])
    oracle = float(np.sum(0.5 * (node_values[:-1] + node_values[1:]) * 5.0) / 50.0)
    assert pack.get("reasons:s6").values[AXIS.index(1000)] == pytest.approx(oracle, rel=0, abs=1e-6)
    partly = pack.get("reasons:s7").record
    assert partly.has_missing
    assert partly.missing_ranges_nm == ((1000.0, 1150.0, "axis_hole"),)
    assert partly.measured_fraction == pytest.approx(1.0 - 150.0 / 2100.0, rel=0, abs=0.04)
    assert np.isnan(pack.get("reasons:s7").values[AXIS.index(1050)])
    assert np.isnan(pack.get("reasons:s7").values[AXIS.index(1100)])


# ---------------------------------------------------------------- order and input handling


def test_file_order_does_not_change_the_pack(tmp_path: Path) -> None:
    """WP-1.3 AC10: the order of input files does not matter: files are processed in
    collection-id order and spectra are sorted by id."""
    a = collection(tmp_path, "aa", [row("aa", i) for i in range(4)])
    b = collection(tmp_path, "bb", [row("bb", i) for i in range(3)])
    forward = build_pack([a, b], GRID)
    backward = build_pack([b, a], GRID)
    assert forward == backward
    assert forward.content_sha256 == backward.content_sha256
    assert forward.metadata["sources"] == backward.metadata["sources"]


def test_row_order_within_a_file_changes_only_the_file_checksum(tmp_path: Path) -> None:
    """WP-1.3 AC10: shuffling the rows of a file leaves spectra, values, classes and records
    unchanged; only the source file's own SHA-256 (a different file) differs, honestly."""
    rows = [row("aa", i) for i in range(6)]
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    # Same file name in two directories: the file name is recorded, the directory is not.
    one = collection(tmp_path / "x", "aa", rows)
    two = collection(tmp_path / "y", "aa", rows[::-1])
    pack_one = build_pack([one], GRID)
    pack_two = build_pack([two], GRID)
    assert pack_one.records == pack_two.records
    assert np.array_equal(pack_one.values, pack_two.values)
    assert pack_one.classes == pack_two.classes
    assert pack_one.exclusions == pack_two.exclusions
    sources_one = pack_one.metadata["sources"][0]
    sources_two = pack_two.metadata["sources"][0]
    assert sources_one["sha256"] != sources_two["sha256"]
    assert {k: v for k, v in sources_one.items() if k != "sha256"} == {
        k: v for k, v in sources_two.items() if k != "sha256"
    }


def test_same_collection_twice_is_refused_in_either_order(tmp_path: Path) -> None:
    """WP-1.3 AC10: ids carry the collection id, so a clash across files can only be the same
    collection in two files. That is refused (never merged or overwritten), in either order."""
    one = collection(tmp_path, "aa", [row("aa", 0)], file_name="one.parquet")
    two = collection(tmp_path, "aa", [row("aa", 0, 0.9)], file_name="two.parquet")
    with pytest.raises(DuplicateCollectionError, match="aa"):
        build_pack([one, two], GRID)
    with pytest.raises(DuplicateCollectionError, match="aa"):
        build_pack([two, one], GRID)
    with pytest.raises(DuplicateCollectionError):
        build_pack([one, one], GRID)


@pytest.mark.parametrize(
    "arguments",
    [
        {"paths": []},
        {"paths": "a.parquet"},
        {"grid": [400.0, 500.0]},
        {"grid": SpectralGrid.regular(0.4, 2.5, 0.1)},  # micrometres passed as nanometres
        {"selection": "reflectance"},
        {"policy": "any"},
        {"processing": 3},
        {"class_rules": ["vegetation"]},
        {"created": "yesterday"},
        {"selection": Selection(coverage_nm=(500.0, 2400.0))},  # does not contain the grid
    ],
)
def test_invalid_arguments_raise_invalid_selection(
    tmp_path: Path, arguments: dict[str, object]
) -> None:
    """WP-1.3 AC8/AC10: bad arguments raise InvalidSelectionError naming what is wrong."""
    path = collection(tmp_path, "aa", [row("aa", 0)])
    kwargs: dict[str, object] = {"paths": [path], "grid": GRID}
    kwargs.update(arguments)
    with pytest.raises(InvalidSelectionError):
        build_pack(**kwargs)  # type: ignore[arg-type]


def test_created_is_recorded_only_when_given(tmp_path: Path) -> None:
    """WP-1.3 AC10: no timestamp unless the caller supplies one."""
    path = collection(tmp_path, "aa", [row("aa", 0)])
    assert build_pack([path], GRID).metadata["created"] is None
    stamped = build_pack([path], GRID, created="2026-05-06T07:08:09Z")
    assert stamped.metadata["created"] == "2026-05-06T07:08:09Z"


def test_policy_and_class_rules_reach_the_pack(tmp_path: Path) -> None:
    """WP-1.3 AC8/AC9: the policy used and the class rules are recorded; ANY_STATED admits a
    non-commercial licence the default refuses."""
    rows = [
        row("aa", 0, license="CC-BY-NC-4.0", material_category="vegetation", material_name="Pine"),
        row("aa", 1, material_category="vegetation", material_name="Oak"),
        row("aa", 2, material_category="mineral", material_name="Pine-coloured rock"),
    ]
    path = collection(tmp_path, "aa", rows)
    rules = [ClassRule("conifer", name_patterns=("Pine*",), categories=frozenset({"vegetation"}))]
    default = build_pack([path], GRID, class_rules=rules)
    assert default.ids == ("aa:s1", "aa:s2")
    assert default.metadata["licence_policy"]["name"] == "commercial_redistributable"
    assert default.metadata["class_rules"] == [rules[0].to_dict()]
    assert default.classes == ("mineral", "vegetation")  # the rule matched only a refused one
    anything = build_pack([path], GRID, policy=ANY_STATED, class_rules=rules)
    assert anything.ids == ("aa:s0", "aa:s1", "aa:s2")
    assert anything.metadata["licence_policy"]["name"] == "any_stated"
    assert anything.members("conifer") == ("aa:s0",)
    assert anything.get("aa:s0").record.license == "CC-BY-NC-4.0"
    assert anything.metadata["licences_included"] == {"CC-BY-4.0": 2, "CC-BY-NC-4.0": 1}


def test_values_are_float32_on_the_pack_grid(tmp_path: Path) -> None:
    """WP-1.3 AC10: documented dtype: float32, one row per spectrum, one column per grid point."""
    path = collection(tmp_path, "aa", [row("aa", 0, 0.25)])
    pack = build_pack([path], GRID)
    assert pack.values.dtype == np.float32
    assert pack.values.shape == (1, GRID.size)
    # 0.25 is exact in binary floating point; the helper's spectrum alternates 0.25 and 0.251.
    assert set(pack.values[0].tolist()) == {0.25, float(np.float32(0.251))}


def test_flat_helper_matches_axis() -> None:
    """Guard the helper: the synthetic axis and the pack grid agree (so tests are exact)."""
    assert len(flat(0.5)) == N == GRID.size
    assert np.array_equal(GRID.wavelength_nm, np.array(AXIS))


# ---------------------------------------------------------------- scale and streaming

_SCALE_SCRIPT = """
import json, resource, sys, time
from pathlib import Path
from orss.core import SpectralGrid
from orss.materials import build_pack
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
start = time.perf_counter()
pack = build_pack([Path(sys.argv[1])], SpectralGrid.regular(400.0, 2500.0, 1.0))
seconds = time.perf_counter() - start
after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(json.dumps({
    "seconds": seconds, "peak_delta": after - before, "accepted": len(pack),
    "excluded": len(pack.exclusions), "values_bytes": int(pack.values.nbytes),
}))
"""


def test_reader_streams_row_groups_instead_of_retaining_the_file(tmp_path: Path) -> None:
    """WP-1.3 AC10 (scale): the builder reads the file in batches: while every row of a ~90 MB
    file is read, pyarrow's allocated buffers stay at a few row groups, well under the file size.

    Regression: with pyarrow's default read-ahead (``pre_buffer=True``) the allocation grew
    with the file (measured 1.4 times its size at 45 MB), so memory scaled with the library, not
    with a row group. Now it is about 22 MB whatever the file size (measured at 45 MB and 90
    MB). The bound, 40% of the file (36 MB here), sits between the two.
    """
    import pyarrow as pa

    path = tmp_path / "stream.parquet"
    info = write_large_collection(path, "stream", 6000)
    file_bytes = path.stat().st_size
    peak = 0
    count = 0
    for _ in open_collection(path).rows():
        count += 1
        if count % 100 == 0:
            peak = max(peak, pa.total_allocated_bytes())
    assert count == info["rows"]
    assert peak < 0.4 * file_bytes, (peak, file_bytes)


@pytest.mark.slow
def test_realistic_size_build_time_and_memory(tmp_path: Path) -> None:
    """WP-1.3 scale: about 20,000 spectra of 500 to 5000 samples in row groups of 250 are built
    onto a 400 to 2500 nm 1 nm grid in a fresh process; the numbers are printed (run with ``-s``)
    and bounded generously.

    Bounds: 180 s (measured about 7 to 15 s) and 2.5 GB additional peak RSS (measured 0.8 to 1.2
    GB for a 158 MB result). They exist to catch an order-of-magnitude regression, for example
    holding every source spectrum at once (20,000 x 2,750 x 8 bytes = 440 MB for the values
    alone, plus Python objects), not to benchmark.
    """
    path = tmp_path / "scale.parquet"
    info = write_large_collection(path, "scale", 20000)
    result = subprocess.run(
        [sys.executable, "-I", "-c", _SCALE_SCRIPT, str(path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    )
    measured = json.loads(result.stdout)
    # ru_maxrss is bytes on macOS and kilobytes on Linux.
    peak_bytes = measured["peak_delta"] * (1 if sys.platform == "darwin" else 1024)
    print(  # noqa: T201
        f"\nscale: {info['rows']} spectra, file {path.stat().st_size / 1e6:.0f} MB, "
        f"build {measured['seconds']:.1f} s, peak additional RSS {peak_bytes / 1e6:.0f} MB, "
        f"result {measured['values_bytes'] / 1e6:.0f} MB"
    )
    assert measured["accepted"] + measured["excluded"] == info["rows"]
    # every 20th is non-commercial, every 50th percent-scaled: 1000 + 400 - 200 overlap = 1200
    assert measured["excluded"] == info["refused"] == 1200
    assert measured["seconds"] < 180.0
    assert peak_bytes < 2.5e9


def test_flushing_in_small_groups_gives_the_same_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.3 AC10 (scale): spectra are resampled in groups as they are read (512 at a time);
    the group size does not change the result. Forced to 2 with a mix of source axes."""
    fine = [400.0 + 5.0 * i for i in range(421)]
    rows = [row("aa", i, 0.1 + 0.05 * i) for i in range(4)] + [
        make_row(
            i, id=f"aa:s{i}", collection="aa", wavelengths=fine, values=ramp(fine, 0.1 * (i - 3))
        )
        for i in range(4, 8)
    ]
    path = collection(tmp_path, "aa", rows)
    reference = build_pack([path], GRID)
    monkeypatch.setattr("orss.materials.build._FLUSH_ROWS", 2)
    small = build_pack([path], GRID)
    assert len(reference) == 8
    assert small == reference
    assert {r.resampling for r in small.records} == {"point_value", "mixed"}
