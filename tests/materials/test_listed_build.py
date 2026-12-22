"""WP-faster-pack: a pack made from a list of ids examines those spectra only; the audit
examines every row."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from orss.core import SpectralGrid
from orss.errors import MaterialPackFormatError
from orss.materials import ClassRule, MaterialPack, build_pack
from orss.materials.report import ExclusionReport

from .synthetic import make_footer, make_row, write_collection

_GRID = SpectralGrid.regular(400, 2500, 10)
_WAVELENGTHS = [float(w) for w in range(350, 2501, 2)]


def _values(phase: int) -> list[float]:
    return [0.3 + 0.1 * float(np.sin(w / 170.0 + phase)) for w in _WAVELENGTHS]


@pytest.fixture
def release(tmp_path: Path) -> list[Path]:
    """Two collections: rows that pass, one that fails on its metadata, one on its data."""
    paths = []
    for collection, count in (("slum", 4), ("madlib", 3)):
        rows = [
            make_row(
                i,
                id=f"{collection}:s{i}",
                collection=collection,
                wavelengths=_WAVELENGTHS,
                values=_values(i),
                quantity="transmittance" if i == 2 else "reflectance",
            )
            for i in range(count)
        ]
        rows.append(
            make_row(
                count,
                id=f"{collection}:flat",
                collection=collection,
                wavelengths=_WAVELENGTHS,
                values=[0.2] * len(_WAVELENGTHS),
            )
        )
        paths.append(
            write_collection(
                tmp_path / f"{collection}.parquet", rows, footer=make_footer(id=collection)
            )
        )
    return paths


_IDS = ["slum:s0", "slum:s2", "slum:flat", "madlib:s1", "madlib:none"]
_RULES = [ClassRule(class_name="soil.sand", name_patterns=["*"])]


def _builds(release: list[Path]) -> tuple[MaterialPack, MaterialPack, MaterialPack]:
    full = build_pack(release, _GRID, class_rules=_RULES)
    fast = build_pack(release, _GRID, class_rules=_RULES, spectrum_ids=_IDS)
    audit = build_pack(release, _GRID, class_rules=_RULES, spectrum_ids=_IDS, examine_all=True)
    return full, fast, audit


def test_the_kept_spectra_are_the_same_to_the_bit(release: list[Path]) -> None:
    full, fast, audit = _builds(release)
    assert fast.ids == audit.ids == ("madlib:s1", "slum:s0")
    assert fast.values.tobytes() == audit.values.tobytes()
    assert fast.records == audit.records == tuple(full.get(i).record for i in fast.ids)
    assert fast.metadata["attributions"] == audit.metadata["attributions"]
    assert fast.metadata["licences_included"] == audit.metadata["licences_included"]


def test_the_report_counts_what_was_not_examined(release: list[Path]) -> None:
    full, fast, audit = _builds(release)
    rows = sum(s["num_rows"] for s in fast.metadata["sources"])
    # listed and left out: examined, with the reason the full examination gives
    assert [e.spectrum_id for e in fast.exclusions.entries] == ["slum:flat", "slum:s2"]
    reasons = {e.spectrum_id: e for e in audit.exclusions.entries}
    assert all(reasons[e.spectrum_id] == e for e in fast.exclusions.entries)
    assert fast.exclusions.not_examined == rows - 4
    # the audit is the full examination, the unlisted then left out by name
    assert audit.exclusions.not_examined == 0
    assert len(audit.exclusions) == rows - 2
    assert audit == full.subset(fast.ids)


def test_class_rule_matches_count_the_examined_spectra(release: list[Path]) -> None:
    full, fast, audit = _builds(release)
    assert fast.metadata["class_rule_matches"] == [2]
    assert audit.metadata["class_rule_matches"] == full.metadata["class_rule_matches"] == [5]


def test_the_count_survives_saving_and_subsetting(release: list[Path], tmp_path: Path) -> None:
    _, fast, _ = _builds(release)
    loaded = MaterialPack.load(fast.save(tmp_path / "fast.parquet"))
    assert loaded == fast
    assert loaded.exclusions.not_examined == fast.exclusions.not_examined
    small = loaded.subset(["slum:s0"])
    assert small.exclusions.not_examined == fast.exclusions.not_examined
    assert len(small.exclusions) == len(fast.exclusions) + 1


def test_a_full_build_says_nothing_about_it(release: list[Path]) -> None:
    full, _, audit = _builds(release)
    for pack in (full, audit):
        assert "not_examined" not in pack.metadata["exclusions"]


@pytest.mark.parametrize("change", [-1, 1])
def test_a_wrong_count_is_refused(release: list[Path], change: int) -> None:
    _, fast, _ = _builds(release)
    meta = fast.metadata
    meta["exclusions"]["not_examined"] += change
    with pytest.raises(MaterialPackFormatError, match="not examined"):
        MaterialPack(fast.grid, fast.values, fast.records, meta)


@pytest.mark.parametrize("bad", [-1, 1.5, "3", True])
def test_the_count_is_a_whole_number(bad: object) -> None:
    data = json.loads(json.dumps(ExclusionReport.from_entries([]).to_dict()))
    data["not_examined"] = bad
    with pytest.raises(MaterialPackFormatError, match="not_examined"):
        ExclusionReport.from_dict(data)
