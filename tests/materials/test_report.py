"""Tests for orss.materials.report (WP-1.3c, acceptance criterion 11)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from packkit import GRID, REASONS_CATEGORIES, REASONS_NAMES, reasons_collection

from orss.errors import MaterialPackFormatError
from orss.materials import (
    Exclusion,
    ExclusionReport,
    MaterialPack,
    ReasonCode,
    Selection,
    build_pack,
)
from orss.materials.report import MAX_DETAIL, truncate


def make(spectrum_id: str, reason: ReasonCode, licence: str = "CC-BY-4.0") -> Exclusion:
    return Exclusion(spectrum_id, spectrum_id.split(":")[0], reason, licence, "because")


def test_totals_count_each_reason_and_sort_by_code() -> None:
    """WP-1.3 AC11: totals by reason are the number of entries per code, sorted by code."""
    report = ExclusionReport.from_entries(
        [
            make("aa:s3", ReasonCode.OUT_OF_RANGE),
            make("aa:s1", ReasonCode.GAP_TOO_WIDE),
            make("aa:s2", ReasonCode.OUT_OF_RANGE),
        ]
    )
    assert report.totals == {"gap_too_wide": 1, "out_of_range": 2}
    assert list(report.totals) == ["gap_too_wide", "out_of_range"]
    assert len(report) == 3
    assert [e.spectrum_id for e in report.entries] == ["aa:s1", "aa:s2", "aa:s3"]


def test_empty_report() -> None:
    """WP-1.3 AC11: an empty report has no totals and round-trips."""
    report = ExclusionReport.from_entries([])
    assert report.totals == {}
    assert report.excluded_licences == {}
    assert len(report) == 0
    assert ExclusionReport.from_dict(report.to_dict()) == report


def test_excluded_licences_counts_only_licence_reasons() -> None:
    """WP-1.3 AC11: ``excluded_licences`` counts spectra the licence policy refused, not
    those refused for other reasons that happen to carry a licence."""
    report = ExclusionReport.from_entries(
        [
            make("aa:s1", ReasonCode.LICENCE_NOT_ALLOWED, "CC-BY-NC-4.0"),
            make("aa:s2", ReasonCode.LICENCE_NOT_ALLOWED, "CC-BY-NC-4.0"),
            make("aa:s3", ReasonCode.LICENCE_NOASSERTION, "NOASSERTION"),
            make("aa:s4", ReasonCode.LICENCE_REF_DEFINITION_MISMATCH, "LicenseRef-X"),
            make("aa:s5", ReasonCode.OUT_OF_RANGE, "CC-BY-4.0"),
        ]
    )
    assert report.excluded_licences == {
        "CC-BY-NC-4.0": 2,
        "LicenseRef-X": 1,
        "NOASSERTION": 1,
    }


def test_by_reason_accepts_code_or_string_and_rejects_unknown() -> None:
    """WP-1.3 AC11: by_reason takes a ReasonCode or its string; an unknown code is an error."""
    report = ExclusionReport.from_entries([make("aa:s1", ReasonCode.SCALE_SUSPECT)])
    assert report.by_reason("scale_suspect") == report.by_reason(ReasonCode.SCALE_SUSPECT)
    assert len(report.by_reason(ReasonCode.OUT_OF_RANGE)) == 0
    with pytest.raises(ValueError, match="not a valid ReasonCode"):
        report.by_reason("no_such_reason")


def test_json_round_trip_of_a_real_report(tmp_path: Path) -> None:
    """WP-1.3 AC11: the report is plain JSON data and reads back equal."""
    path, _ = reasons_collection(tmp_path)
    pack = build_pack(
        [path],
        GRID,
        selection=Selection(categories=REASONS_CATEGORIES, name_patterns=REASONS_NAMES),
    )
    report = pack.exclusions
    text = json.dumps(report.to_dict())  # raises for anything not JSON-compatible
    assert ExclusionReport.from_dict(json.loads(text)) == report
    assert all(isinstance(item, str) for entry in report.to_dict()["entries"] for item in entry)
    # And through a saved pack.
    saved = pack.save(tmp_path / "pack.parquet")
    assert MaterialPack.load(saved).exclusions == report


def test_exclusion_list_form_round_trips_and_validates_the_reason() -> None:
    """WP-1.3 AC11: an Exclusion is ``[id, collection, reason, licence, detail]``."""
    entry = make("aa:s1", ReasonCode.GAP_TOO_WIDE)
    assert entry.to_list() == ["aa:s1", "aa", "gap_too_wide", "CC-BY-4.0", "because"]
    assert Exclusion.from_list(entry.to_list()) == entry
    with pytest.raises(MaterialPackFormatError, match="exclusion reason 'made_up'"):
        Exclusion.from_list(["aa:s1", "aa", "made_up", "MIT", "x"])


def test_from_dict_refuses_totals_that_disagree_with_the_entries() -> None:
    """WP-1.3 AC11: a report whose stored totals do not match its entries is refused."""
    data = ExclusionReport.from_entries([make("aa:s1", ReasonCode.GAP_TOO_WIDE)]).to_dict()
    data["totals"] = {"gap_too_wide": 2}
    with pytest.raises(ValueError, match="totals"):
        ExclusionReport.from_dict(data)
    data = ExclusionReport.from_entries(
        [make("aa:s1", ReasonCode.LICENCE_NOT_ALLOWED, "CC-BY-NC-4.0")]
    ).to_dict()
    data["excluded_licences"] = {}
    with pytest.raises(ValueError, match="totals"):
        ExclusionReport.from_dict(data)


def test_every_reason_code_has_a_distinct_string_value() -> None:
    """WP-1.3 AC11: reason codes are distinct lower-case strings (the form stored on disk)."""
    values = [str(code) for code in ReasonCode]
    assert len(set(values)) == len(values)
    assert all(v == v.lower() and " " not in v for v in values)
    assert ReasonCode("unfilled_gap") is ReasonCode.UNFILLED_GAP


def test_detail_is_capped() -> None:
    """WP-1.3 AC11: a long detail is truncated to MAX_DETAIL characters, ending in an
    ellipsis; a short one is untouched."""
    assert truncate("short") == "short"
    long = "x" * (MAX_DETAIL + 50)
    cut = truncate(long)
    assert len(cut) == MAX_DETAIL
    assert cut.endswith("…")
    assert truncate("y" * MAX_DETAIL) == "y" * MAX_DETAIL


def test_every_reason_code_has_a_description_and_only_the_gap_reason_is_legacy() -> None:
    """WP-1.3j item 10: each ReasonCode member carries a description for language-model-facing
    messages; ``GAP_TOO_WIDE`` is kept for reading old packs and marked legacy."""
    for code in ReasonCode:
        assert len(code.description) > 20
        assert code.description.islower() or code.description[0].islower()
    assert [c for c in ReasonCode if c.is_legacy] == [ReasonCode.GAP_TOO_WIDE]
    assert ReasonCode("gap_too_wide") is ReasonCode.GAP_TOO_WIDE  # old packs still read
