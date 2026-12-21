"""WP-1.3k: the owner's decisions on the default pack, on synthetic collections.

Item 1: the ECOSTRESS terms and MPL-2.0 are admitted, and every pack that holds such spectra
records the citations and notice they require (pack format 2.2.0).
Item 2: laboratory spectra of unknown geometry are admitted as reflectance factors with a
``geometry_assumed`` flag that a run can exclude; field and simulated ones are not.
Item 4: class rules match on subcategory, collection, description, full name, ``extra``,
foreoptic and scale, with an ``unless`` block.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from packfile import forge
from reviewed_refs import REVIEWED_DEFINITIONS
from synthetic import make_footer, make_row, write_collection

from orss.core import SpectralGrid
from orss.errors import (
    InvalidBuildRequestError,
    InvalidRunRequestError,
    InvalidSelectionError,
    MaterialPackFormatError,
)
from orss.materials import (
    ANY_STATED,
    COMMERCIAL_REDISTRIBUTABLE,
    ClassRule,
    MaterialPack,
    ReasonCode,
    RuleCriteria,
    Selection,
    SkipReason,
    SpectrumFacts,
    assign_class,
    build_pack,
    build_request_json_schema,
    is_laboratory_measurement,
    lacks_water_bands,
    parse_build_request,
    reflectance_tier,
    required_attributions,
)
from orss.materials.attributions import BALDRIDGE_2009

GRID = SpectralGrid.regular(500.0, 2400.0, 100.0)
ECO = "LicenseRef-ECOSTRESS-Terms"
MEERDINK = "Meerdink, S.K., Hook, S.J., Roberts, D.A., Abbott, E.A., 2019. Test citation."


def write(
    tmp_path: Path,
    collection_id: str,
    rows: list[dict[str, Any]],
    *,
    columns: dict[str, list[Any]] | None = None,
    **footer: Any,
) -> Path:
    """A collection with the optional measurement, sample and material columns given."""
    arrays = {}
    for name, values in (columns or {}).items():
        kind = pa.string()
        arrays[name] = pa.array(values, kind)
    meta = make_footer(id=collection_id, **footer)
    meta["extensions"] = ["material", "sample", "measurement"]
    items = [
        {**r, "id": f"{collection_id}:s{i}", "collection": collection_id}
        for i, r in enumerate(rows)
    ]
    return write_collection(
        tmp_path / f"{collection_id}.parquet", items, footer=meta, extra_columns=arrays
    )


def rows(n: int, **overrides: Any) -> list[dict[str, Any]]:
    return [make_row(i, **overrides) for i in range(n)]


# ------------------------------------------------------------------ item 1: licences


def test_item1_ecostress_terms_are_admitted_only_with_the_reviewed_definition() -> None:
    """Item 1: the default policy admits LicenseRef-ECOSTRESS-Terms with the definition read from
    v0.3.0 (name, text and url whole), and not with a changed text or none."""
    reviewed = REVIEWED_DEFINITIONS[ECO]
    assert COMMERCIAL_REDISTRIBUTABLE.decide(ECO, {ECO: reviewed}).admitted
    changed = {**reviewed, "text": reviewed["text"] + " Not for commercial use."}
    assert not COMMERCIAL_REDISTRIBUTABLE.decide(ECO, {ECO: changed}).admitted
    assert not COMMERCIAL_REDISTRIBUTABLE.decide(ECO, {}).admitted


def test_item1_mpl_2_0_is_admitted_exactly() -> None:
    """Item 1: MPL-2.0 is admitted by the default policy; other MPL texts are not."""
    assert COMMERCIAL_REDISTRIBUTABLE.decide("MPL-2.0", {}).admitted
    assert not COMMERCIAL_REDISTRIBUTABLE.decide("MPL-1.1", {}).admitted
    assert not COMMERCIAL_REDISTRIBUTABLE.decide("MPL-2.0 AND CC-BY-NC-4.0", {}).admitted


def eco_pack(tmp_path: Path) -> MaterialPack:
    path = write(
        tmp_path,
        "eco",
        rows(2, license=ECO),
        license=ECO,
        citation=MEERDINK,
        license_refs={ECO: REVIEWED_DEFINITIONS[ECO]},
        url="https://speclib.jpl.nasa.gov",
    )
    return build_pack([path], GRID)


def test_item1_a_pack_with_ecostress_spectra_records_both_citations(tmp_path: Path) -> None:
    """Item 1: the pack's attributions name the library's citation (as OpenSpecLib's footer gives
    it) and Baldridge et al. 2009, the collections and the number of spectra."""
    pack = eco_pack(tmp_path)
    assert len(pack) == 2
    (entry,) = pack.metadata["attributions"]
    assert entry["licence"] == ECO
    assert entry["collections"] == ["eco"]
    assert entry["spectra"] == 2
    assert entry["citations"] == [MEERDINK, BALDRIDGE_2009]
    assert "Baldridge" in BALDRIDGE_2009
    assert "113, 711-715" in BALDRIDGE_2009
    assert "Remote Sensing of Environment" in BALDRIDGE_2009
    assert entry["licence_url"] == "https://speclib.jpl.nasa.gov"
    assert "citation" in entry["notice"]


def test_item1_a_pack_with_slum_spectra_records_the_mpl_notice(tmp_path: Path) -> None:
    """Item 1: MPL-2.0 spectra stay under MPL-2.0: the notice says so, gives the licence URL
    and where the source is."""
    path = write(
        tmp_path,
        "slum",
        rows(3, license="MPL-2.0"),
        license="MPL-2.0",
        citation="Kotthaus et al. test citation.",
        url="https://doi.org/10.5281/zenodo.4263842",
    )
    pack = build_pack([path], GRID)
    (entry,) = pack.metadata["attributions"]
    assert entry["licence"] == "MPL-2.0"
    assert entry["licence_url"] == "https://www.mozilla.org/en-US/MPL/2.0/"
    assert entry["spectra"] == 3
    assert entry["source_urls"] == ["https://doi.org/10.5281/zenodo.4263842"]
    assert "remain under the Mozilla Public License 2.0" in entry["notice"]
    assert "https://doi.org/10.5281/zenodo.4263842" in entry["notice"]
    assert entry["citations"] == ["Kotthaus et al. test citation."]


def test_item1_a_pack_without_such_spectra_has_no_attributions(tmp_path: Path) -> None:
    path = write(tmp_path, "plain", rows(2))
    assert build_pack([path], GRID).metadata["attributions"] == []


def test_item1_attributions_count_only_the_spectra_in_the_pack(tmp_path: Path) -> None:
    """Item 1: a spectrum that is excluded (here: wrong quantity) is not counted; if none is
    left there is no attribution."""
    path = write(
        tmp_path,
        "eco",
        [make_row(0, license=ECO), make_row(1, license=ECO, quantity="emissivity")],
        license=ECO,
        citation=MEERDINK,
        license_refs={ECO: REVIEWED_DEFINITIONS[ECO]},
    )
    pack = build_pack([path], GRID)
    assert pack.metadata["attributions"][0]["spectra"] == 1


def test_item1_any_stated_and_or_expressions_follow_the_same_rule(tmp_path: Path) -> None:
    """Item 1: attribution follows the licence that admitted the spectrum (the first admitted
    operand of an OR, every operand of an AND), not the policy: ``MPL-2.0 OR CC0-1.0`` is
    admitted as MPL-2.0 by the default policy and so is attributed; ``CC0-1.0 OR MPL-2.0`` is
    admitted as CC0-1.0 and is not; ANY_STATED records the whole expression and attributes it."""
    first = write(tmp_path, "or1", rows(1, license="MPL-2.0 OR CC0-1.0"))
    assert [a["licence"] for a in build_pack([first], GRID).metadata["attributions"]] == ["MPL-2.0"]
    second = write(tmp_path, "or2", rows(1, license="CC0-1.0 OR MPL-2.0"))
    assert build_pack([second], GRID).metadata["attributions"] == []
    loose = build_pack([second], GRID, policy=ANY_STATED)
    assert [a["licence"] for a in loose.metadata["attributions"]] == ["MPL-2.0"]
    both = write(tmp_path, "and", rows(1, license="CC0-1.0 AND MPL-2.0"))
    assert [a["licence"] for a in build_pack([both], GRID).metadata["attributions"]] == ["MPL-2.0"]
    assert required_attributions([("x", ("MPL-2.0+",))], [_source("x")])[0]["licence"] == "MPL-2.0"


def _source(collection_id: str) -> dict[str, Any]:
    return {
        "collection_id": collection_id,
        "footer": {"collection": {"citation": "c", "url": "https://u"}},
    }


def test_item1_load_refuses_a_footer_that_leaves_out_the_attribution(tmp_path: Path) -> None:
    """Item 1: even with the content hash recomputed, a pack whose footer drops what its licences
    require is refused on load, naming ``attributions``."""
    pack = eco_pack(tmp_path)
    path = pack.save(tmp_path / "p.parquet")
    assert MaterialPack.load(path) == pack
    forged = forge(
        path, tmp_path / "f.parquet", footer=lambda f: f.update(attributions=[]), rehash=True
    )
    with pytest.raises(MaterialPackFormatError, match="attributions"):
        MaterialPack.load(forged)
    edited = forge(
        path,
        tmp_path / "g.parquet",
        footer=lambda f: f["attributions"][0].update(citations=["x"]),
        rehash=True,
    )
    with pytest.raises(MaterialPackFormatError, match="attributions"):
        MaterialPack.load(edited)


def test_item1_render_ready_keeps_the_attributions_of_the_kept_spectra(tmp_path: Path) -> None:
    """Item 1: render_ready drops partly measured spectra and recomputes the attributions, so a
    pack whose only MPL-2.0 spectrum is partly measured loses that attribution."""
    base = make_row(0)["values"]
    gap = [float("nan") if 8 <= k <= 10 else v for k, v in enumerate(base)]
    path = write(
        tmp_path,
        "mix",
        [make_row(0, license="CC0-1.0"), make_row(1, license="MPL-2.0", values=gap)],
        license="CC0-1.0",
    )
    pack = build_pack([path], GRID)
    assert len(pack) == 2
    assert pack.metadata["attributions"][0]["spectra"] == 1
    ready = pack.render_ready()
    assert len(ready) == 1
    assert ready.metadata["attributions"] == []


def test_item1_a_2_1_pack_is_upgraded_with_derived_attributions(tmp_path: Path) -> None:
    """Item 1 / version rule: a file of format 2.1.x (no ``attributions`` key, no
    ``geometry_assumed`` column) loads as 2.2.0 with the attributions derived from its records."""
    pack = eco_pack(tmp_path)
    path = pack.save(tmp_path / "p.parquet")

    def older(f: dict[str, Any]) -> None:
        f.update(pack_format_version="2.1.1")
        del f["attributions"]
        del f["class_rule_matches"]

    old = forge(
        path,
        tmp_path / "old.parquet",
        footer=older,
        table=lambda t: t.drop_columns(["geometry_assumed"]),
        rehash=True,
    )
    loaded = MaterialPack.load(old)
    assert loaded.format_version == "2.1.1"
    assert loaded.metadata["pack_format_version"] == "2.2.0"
    assert loaded.metadata["attributions"] == pack.metadata["attributions"]
    assert not any(r.geometry_assumed for r in loaded.records)


# ------------------------------------------------------------------ item 2: unknown geometry


@pytest.mark.parametrize(
    ("instrument", "laboratory", "venue", "expected"),
    [
        ("laboratory_spectrometer", None, None, True),
        ("ftir", None, None, True),
        ("field_spectrometer", "USGS Spectroscopy Lab", None, True),  # ASD used in a lab
        (None, "JHU", None, True),
        ("field_spectrometer", None, None, False),  # a field instrument, no laboratory named
        (None, None, None, False),
        ("field_spectrometer", "  ", None, False),  # a blank laboratory is none
        ("imaging_spectrometer", "Some Lab", None, False),
        ("laboratory_spectrometer", None, "outdoor", False),  # the venue overrides
        ("laboratory_spectrometer", "Lab", "airborne", False),
        ("field_spectrometer", None, "laboratory", True),
        ("field_spectrometer", None, "Indoors", True),
        ("field_spectrometer", "Lab", "greenhouse", False),
        ("ftir", None, "field", False),
        ("field_spectrometer", None, "spaceborne", False),
    ],
)
def test_item2_what_identifies_a_laboratory_measurement(
    instrument: str | None, laboratory: str | None, venue: str | None, expected: bool
) -> None:
    """Item 2: the rule of ``is_laboratory_measurement`` (venue first, then instrument type, then
    a named laboratory)."""
    assert is_laboratory_measurement(instrument, laboratory, venue) is expected


def unknown_rows(tmp_path: Path) -> Path:
    """Six rows of unknown geometry (lab ASD, lab FTIR, field, imaging, simulated lab) and one
    biconical."""
    geometry = ["unknown"] * 6 + ["biconical"]
    instrument = [
        "field_spectrometer",
        "ftir",
        "field_spectrometer",
        "imaging_spectrometer",
        "laboratory_spectrometer",
        "laboratory_spectrometer",
        "laboratory_spectrometer",
    ]
    laboratory = ["Lab", None, None, "Lab", "Lab", "Lab", "Lab"]
    venue = [None, None, "outdoor", "airborne", None, None, None]
    processing = [None, None, None, None, None, "simulated", None]
    data = [make_row(i, geometry=g) for i, g in enumerate(geometry)]
    arrays: dict[str, list[Any]] = {
        "measurement_instrument_type": instrument,
        "measurement_laboratory": laboratory,
        "measurement_venue": venue,
    }
    meta = make_footer(id="unk")
    meta["extensions"] = ["material", "sample", "measurement"]
    return write_collection(
        tmp_path / "unk.parquet",
        [{**r, "id": f"unk:s{i}", "collection": "unk"} for i, r in enumerate(data)],
        footer=meta,
        extra_columns={
            **{k: pa.array(v, pa.string()) for k, v in arrays.items()},
            "measurement_processing": pa.array(
                [None if p is None else [p] for p in processing], pa.list_(pa.string())
            ),
        },
    )


def test_item2_laboratory_spectra_of_unknown_geometry_are_admitted_and_flagged(
    tmp_path: Path,
) -> None:
    """Item 2: measured laboratory spectra of unknown geometry (a lab ASD with a named laboratory,
    an FTIR) are admitted as reflectance factors with ``geometry_assumed``; the field one, the
    airborne image one and the simulated one are not; the biconical one is unflagged."""
    pack = build_pack([unknown_rows(tmp_path)], GRID)
    flags = {r.spectrum_id: r.geometry_assumed for r in pack.records}
    assert flags == {
        "unk:s0": True,
        "unk:s1": True,
        "unk:s4": True,
        "unk:s6": False,
    }
    by_id = {r.spectrum_id: r for r in pack.records}
    for sid in ("unk:s0", "unk:s1", "unk:s4"):
        record = by_id[sid]
        assert record.geometry == "unknown"  # the source's value is kept
        assert record.reflectance_kind == "reflectance_factor"
        assert record.reflectance_tier == "B"
        assert record.scale == "sample"
    assert by_id["unk:s6"].reflectance_kind == "reflectance_factor"
    excluded = {e.spectrum_id: e.reason for e in pack.exclusions.entries}
    assert excluded["unk:s2"] is ReasonCode.GEOMETRY_NOT_ALLOWED  # field instrument, no lab
    assert excluded["unk:s3"] is ReasonCode.GEOMETRY_NOT_ALLOWED  # imaging
    assert excluded["unk:s5"] is ReasonCode.GEOMETRY_NOT_ALLOWED  # simulated stays excluded
    assert "laboratory" in next(
        e.detail for e in pack.exclusions.entries if e.spectrum_id == "unk:s2"
    )


def test_item2_the_option_can_turn_it_off_and_a_listed_unknown_is_not_flagged(
    tmp_path: Path,
) -> None:
    """Item 2: ``assume_laboratory_geometry=False`` restores the old exclusion; listing
    ``unknown`` in the geometries admits every such spectrum as it is, unflagged."""
    path = unknown_rows(tmp_path)
    off = build_pack([path], GRID, selection=Selection(assume_laboratory_geometry=False))
    assert [r.spectrum_id for r in off.records] == ["unk:s6"]
    from orss.materials import DEFAULT_GEOMETRIES

    listed = build_pack(
        [path], GRID, selection=Selection(geometries=DEFAULT_GEOMETRIES | {"unknown"})
    )
    assert not any(r.geometry_assumed for r in listed.records)
    assert {r.reflectance_tier for r in listed.records if r.geometry == "unknown"} == {"unknown"}
    assert len(listed) == 6  # all but the simulated one


def test_item2_selection_round_trips_and_a_legacy_selection_excludes_unknown() -> None:
    """Item 2: the option is recorded; a selection recorded without it excluded unknown
    geometry."""
    sel = Selection(assume_laboratory_geometry=False)
    assert Selection.from_dict(sel.to_dict()) == sel
    legacy = Selection().to_dict()
    del legacy["assume_laboratory_geometry"]
    assert Selection.from_dict(legacy).assume_laboratory_geometry is False
    assert Selection().assume_laboratory_geometry is True
    with pytest.raises(InvalidSelectionError, match="assume_laboratory_geometry"):
        Selection(assume_laboratory_geometry="yes")  # type: ignore[arg-type]


def test_item2_the_tier_of_an_assumed_geometry_is_b_and_only_for_unknown() -> None:
    assert reflectance_tier("unknown", True) == "B"
    assert reflectance_tier("unknown") == "unknown"
    assert reflectance_tier("hemispherical_conical", True) == "C"


def test_item2_a_run_can_exclude_assumed_geometry(tmp_path: Path) -> None:
    """Item 2: ``for_run`` keeps spectra of assumed geometry by default and leaves them out with
    ``include_geometry_assumed=False``, counting them with reason ``geometry_assumed_excluded``."""
    pack = build_pack([unknown_rows(tmp_path)], GRID)
    needed = [(600.0, 2000.0)]
    kept = pack.for_run(GRID, needed)
    assert len(kept) == 4
    view = pack.for_run(GRID, needed, include_geometry_assumed=False)
    assert [r.spectrum_id for r in view.records] == ["unk:s6"]
    reasons = {s.spectrum_id: s.reason for s in view.skipped}
    assert reasons == {
        "unk:s0": SkipReason.GEOMETRY_ASSUMED_EXCLUDED,
        "unk:s1": SkipReason.GEOMETRY_ASSUMED_EXCLUDED,
        "unk:s4": SkipReason.GEOMETRY_ASSUMED_EXCLUDED,
    }
    assert "include_geometry_assumed=False" in SkipReason.GEOMETRY_ASSUMED_EXCLUDED.description
    with pytest.raises(InvalidRunRequestError, match="include_geometry_assumed"):
        pack.for_run(GRID, needed, include_geometry_assumed="no")  # type: ignore[arg-type]


def test_item2_the_flag_survives_save_and_load_and_is_checked(tmp_path: Path) -> None:
    """Item 2: ``geometry_assumed`` is a record column of format 2.2.0; a file whose flag
    contradicts its geometry or tier is refused even with a recomputed hash."""
    pack = build_pack([unknown_rows(tmp_path)], GRID)
    path = pack.save(tmp_path / "p.parquet")
    loaded = MaterialPack.load(path)
    assert [r.geometry_assumed for r in loaded.records] == [
        r.geometry_assumed for r in pack.records
    ]
    assert loaded == pack

    def flip(table: pa.Table) -> pa.Table:
        flags = table.column("geometry_assumed").to_pylist()
        flags[-1] = True  # the biconical one claims to be assumed
        return table.set_column(
            table.schema.get_field_index("geometry_assumed"),
            "geometry_assumed",
            pa.array(flags, pa.bool_()),
        )

    bad = forge(path, tmp_path / "bad.parquet", table=flip, rehash=True)
    with pytest.raises(MaterialPackFormatError, match="geometry_assumed"):
        MaterialPack.load(bad)


# ------------------------------------------------------------------ item 4: class rules


def facts(**kw: Any) -> SpectrumFacts:
    base: dict[str, Any] = {"material_category": "man_made", "material_name": "Road asphalt"}
    base.update(kw)
    return SpectrumFacts(**base)


def test_item4_each_criterion_matches_alone_and_a_missing_field_does_not() -> None:
    """Item 4: every new criterion matches on its own and a spectrum without the field does not
    match; every criterion a rule sets must match."""
    cases: list[tuple[ClassRule, dict[str, Any], dict[str, Any]]] = [
        (
            ClassRule("a", subcategories=frozenset({"Road Asphalt"})),
            {"material_subcategory": "road asphalt"},  # case-insensitive
            {"material_subcategory": "Concrete"},
        ),
        (
            ClassRule("a", collections=frozenset({"slum"})),
            {"collection_id": "slum"},
            {"collection_id": "ecostress"},
        ),
        (
            ClassRule("a", description_patterns=("*Status: New*",)),
            {"sample_description": "Concrete. Status: New. Dimensions"},
            {"sample_description": "Concrete. Status: Weathered."},
        ),
        (
            ClassRule("a", full_name_patterns=("*hyperion*",)),
            {"name": "Corn, critical stage (EO-1 Hyperion, USA)"},
            {"name": "Corn (DESIS)"},
        ),
        (
            ClassRule("a", extra={"aqueous_state": ["Dry"]}),
            {"extra": {"aqueous_state": "Dry"}},
            {"extra": {"aqueous_state": "Wet"}},
        ),
        (
            ClassRule("a", foreoptics=frozenset({"integrating sphere"})),
            {"measurement_foreoptic": "Integrating Sphere"},
            {"measurement_foreoptic": "leaf clip"},
        ),
        (
            ClassRule("a", scales=frozenset({"canopy"})),
            {"scale": "canopy"},
            {"scale": "sample"},
        ),
    ]
    for rule, good, bad in cases:
        assert rule.matches(facts(**good)), rule
        assert not rule.matches(facts(**bad)), rule
        assert not rule.matches(facts()), rule  # the field is absent: no match


def test_item4_all_criteria_must_match_and_first_match_wins() -> None:
    rules = (
        ClassRule(
            "new_asphalt",
            subcategories=frozenset({"Road asphalt"}),
            description_patterns=("*Status: New*",),
        ),
        ClassRule("asphalt", subcategories=frozenset({"Road asphalt"})),
    )
    new = {"material_subcategory": "Road asphalt", "sample_description": "x Status: New. y"}
    old = {"material_subcategory": "Road asphalt", "sample_description": "x Status: Weathered."}
    assert assign_class(rules, facts(**new)) == "new_asphalt"
    assert assign_class(rules, facts(**old)) == "asphalt"
    assert assign_class(rules, facts()) == "man_made"
    only_one = {"material_subcategory": "Road asphalt"}  # description missing: first rule fails
    assert assign_class(rules, facts(**only_one)) == "asphalt"


def test_item4_extra_needs_every_key_and_matches_values_as_text() -> None:
    rule = ClassRule("x", extra={"a": ["1*"], "b": ["true", "x?"]})
    assert rule.matches(facts(extra={"a": 12, "b": True}))
    assert rule.matches(facts(extra={"a": "10", "b": "xy"}))
    assert not rule.matches(facts(extra={"a": 12}))  # b is missing
    assert not rule.matches(facts(extra={"a": 2, "b": True}))
    assert ClassRule("y", extra={"l": ["[[]1*"]}).matches(facts(extra={"l": [1, 2]}))
    assert not rule.matches(facts(extra=None))


def test_item4_unless_is_a_list_of_blocks_any_one_of_which_excludes() -> None:
    """M1: each ``unless`` block leaves out the spectra that match all its criteria; any block is
    enough; a spectrum that lacks the tested field is not left out."""
    rule = ClassRule(
        "dry_hdpe",
        name_patterns=("*hdpe*",),
        unless=[
            RuleCriteria(extra={"aqueous_state": ["Submerged", "Floating", "Wet"]}),
            RuleCriteria(extra={"pixel_coverage_percent": ["?", "??", "0.*"]}),
        ],
    )

    def hdpe(**extra: Any) -> SpectrumFacts:
        return facts(material_name="HDPE sheet", extra=extra or None)

    assert rule.matches(hdpe(aqueous_state="Dry"))
    assert rule.matches(hdpe())  # no extra: no block matches
    assert rule.matches(hdpe(aqueous_state="Dry", pixel_coverage_percent=100))
    for state in ("Submerged", "Floating", "Wet"):
        assert not rule.matches(hdpe(aqueous_state=state))  # first block alone
    for cover in (0.1, 1, 80):
        assert not rule.matches(hdpe(aqueous_state="Dry", pixel_coverage_percent=cover))
    both = ClassRule(
        "r",
        categories=frozenset({"man_made"}),
        unless=[RuleCriteria(scales={"canopy"}, collections={"ghisa"})],
    )
    assert both.matches(facts(scale="canopy", collection_id="x"))  # only one criterion of two
    assert not both.matches(facts(scale="canopy", collection_id="ghisa"))
    rules = (rule, ClassRule("wet_plastic", categories=frozenset({"man_made"})))
    assert assign_class(rules, hdpe(aqueous_state="Wet")) == "wet_plastic"


def test_item4_a_single_unless_object_is_refused_naming_the_field() -> None:
    """M1: only the list form; a single block (object or RuleCriteria) is an error."""
    block = {"extra": {"aqueous_state": ["Wet"]}}
    with pytest.raises(InvalidSelectionError, match="unless must be a list"):
        ClassRule.from_dict(
            {"class_name": "x", "categories": ["soil"], "name_patterns": None, "unless": block}
        )
    with pytest.raises(InvalidSelectionError, match="unless must be a non-empty list"):
        ClassRule("x", categories={"soil"}, unless=RuleCriteria(scales={"sample"}))  # type: ignore[arg-type]
    with pytest.raises(InvalidSelectionError, match="unless must be a non-empty list"):
        ClassRule("x", categories={"soil"}, unless=[])
    with pytest.raises(InvalidBuildRequestError) as caught:
        parse_build_request(
            {"class_rules": [{"class_name": "x", "categories": ["soil"], "unless": block}]}
        )
    (issue,) = caught.value.issues
    assert issue.startswith("class_rules[0].unless: unless must be a list")
    description = build_request_json_schema()["$defs"]["ClassRuleRequest"]["properties"]["unless"]
    assert "HDPE" in description["description"]


def test_item4_validation_names_the_problem() -> None:
    with pytest.raises(InvalidSelectionError, match="needs at least one criterion"):
        ClassRule("x")
    with pytest.raises(InvalidSelectionError, match="unless alone is not enough"):
        ClassRule("x", unless=[RuleCriteria(scales=frozenset({"sample"}))])
    with pytest.raises(InvalidSelectionError, match="at least one criterion"):
        RuleCriteria()
    with pytest.raises(InvalidSelectionError, match="scales"):
        ClassRule("x", scales=frozenset({"giant"}))
    with pytest.raises(InvalidSelectionError, match="extra"):
        ClassRule("x", extra={"": ["a"]})
    with pytest.raises(InvalidSelectionError, match="extra"):
        ClassRule("x", extra={"k": []})
    with pytest.raises(InvalidSelectionError, match="collections"):
        ClassRule("x", collections=frozenset({"Bad Id"}))
    with pytest.raises(InvalidSelectionError, match="every unless block"):
        ClassRule("x", categories={"soil"}, unless=[{"scales": ["sample"]}])  # type: ignore[list-item]
    with pytest.raises(InvalidSelectionError, match="unless"):
        ClassRule.from_dict(
            {"class_name": "x", "categories": ["soil"], "name_patterns": None, "unless": {}}
        )


def test_item4_rules_round_trip_through_dict_and_request_and_schema() -> None:
    rule = ClassRule(
        "new_asphalt",
        categories=frozenset({"man_made"}),
        subcategories=frozenset({"Road asphalt"}),
        collections=frozenset({"slum"}),
        description_patterns=("*Status: New*",),
        full_name_patterns=("*A00*",),
        extra={"k": ["v*"]},
        foreoptics=frozenset({"contact probe"}),
        scales=frozenset({"sample"}),
        unless=[RuleCriteria(extra=(("aqueous_state", ("Wet",)),))],
    )
    assert ClassRule.from_dict(rule.to_dict()) == rule
    assert ClassRule.from_dict(json.loads(json.dumps(rule.to_dict()))) == rule
    old = {"class_name": "soil", "categories": ["soil"], "name_patterns": None}
    assert ClassRule.from_dict(old) == ClassRule("soil", categories=frozenset({"soil"}))

    request = parse_build_request(
        {
            "class_rules": [
                {
                    "class_name": "new_asphalt",
                    "categories": ["man_made"],
                    "subcategories": ["Road asphalt"],
                    "collections": ["slum"],
                    "description_patterns": ["*Status: New*"],
                    "full_name_patterns": ["*A00*"],
                    "extra": {"k": ["v*"]},
                    "foreoptics": ["contact probe"],
                    "scales": ["sample"],
                    "unless": [{"extra": {"aqueous_state": ["Wet"]}}],
                }
            ]
        }
    )
    assert request.to_arguments().class_rules == (rule,)

    schema = build_request_json_schema()
    properties = schema["$defs"]["ClassRuleRequest"]["properties"]
    for name in (
        "subcategories",
        "collections",
        "description_patterns",
        "full_name_patterns",
        "extra",
        "foreoptics",
        "scales",
        "unless",
    ):
        assert name in properties, name
        assert properties[name]["description"]
    assert "ClassCriteriaRequest" in schema["$defs"]
    sel = schema["$defs"]["SelectionRequest"]["properties"]["assume_laboratory_geometry"]
    assert sel["default"] is True


def test_item4_request_errors_name_the_field_path() -> None:
    for data, fragment in (
        ({"class_rules": [{"class_name": "x", "scales": ["huge"]}]}, "class_rules[0].scales[0]"),
        (
            {"class_rules": [{"class_name": "x", "categories": ["soil"], "unless": {}}]},
            "class_rules[0].unless",
        ),
        (
            {
                "class_rules": [
                    {"class_name": "x", "categories": ["soil"], "unless": [{"colour": "red"}]}
                ]
            },
            "class_rules[0].unless[0].colour: unknown field; valid fields: ['categories'",
        ),
        (
            {"class_rules": [{"class_name": "x", "categories": ["soil"], "colour": "red"}]},
            "class_rules[0].colour",
        ),
    ):
        with pytest.raises(InvalidBuildRequestError) as caught:
            parse_build_request(data)
        assert any(fragment in issue for issue in caught.value.issues), caught.value.issues


def test_item4_a_request_builds_classes_from_the_new_criteria(tmp_path: Path) -> None:
    """Item 4 end to end: the reader exposes name, extra, foreoptic, subcategory and description,
    build_pack assigns classes with them, and the rules are recorded in the pack."""
    n = 5
    data = [make_row(i, material_category="man_made", name=f"Plate {i}") for i in range(n)]
    columns = {
        "material_subcategory": ["Road asphalt"] * 3 + ["Concrete"] * 2,
        "sample_description": [
            "A. Status: New.",
            "B. Status: Weathered.",
            "C. Status: New.",
            "D. Status: New.",
            None,
        ],
        "measurement_foreoptic": ["contact probe"] * 4 + [None],
    }
    extras = [json.dumps({"aqueous_state": s}) for s in ("Dry", "Dry", "Wet", "Dry", "Dry")]
    meta = make_footer(id="rules")
    meta["extensions"] = ["material", "sample", "measurement"]
    path = write_collection(
        tmp_path / "rules.parquet",
        [{**r, "id": f"rules:s{i}", "collection": "rules"} for i, r in enumerate(data)],
        footer=meta,
        extra_columns={
            **{k: pa.array(v, pa.string()) for k, v in columns.items()},
            "extra": pa.array(extras, pa.string()),
        },
    )
    request = {
        "class_rules": [
            {
                "class_name": "asphalt_new",
                "subcategories": ["Road asphalt"],
                "description_patterns": ["*Status: New*"],
                "unless": [{"extra": {"aqueous_state": ["Wet"]}}],
            },
            {"class_name": "asphalt_other", "subcategories": ["Road asphalt"]},
            {"class_name": "probe_concrete", "foreoptics": ["contact probe"]},
            {"class_name": "sample_scale", "scales": ["sample"], "full_name_patterns": ["plate 4"]},
        ]
    }
    pack = build_pack([path], GRID, request=request)
    classes = {r.spectrum_id: r.class_name for r in pack.records}
    assert classes == {
        "rules:s0": "asphalt_new",
        "rules:s1": "asphalt_other",  # weathered
        "rules:s2": "asphalt_other",  # new, but wet: left out of the first rule
        "rules:s3": "probe_concrete",  # concrete with a contact probe
        "rules:s4": "sample_scale",  # no foreoptic, full name "Plate 4", biconical -> sample
    }
    recorded = pack.metadata["class_rules"]
    assert recorded[0]["unless"] == [
        {
            **dict.fromkeys(RuleCriteria.__dataclass_fields__),
            "extra": {"aqueous_state": ["Wet"]},
        }
    ]
    assert recorded[0]["subcategories"] == ["Road asphalt"]


def test_item4_the_reader_exposes_the_new_fields(tmp_path: Path) -> None:
    from orss.materials import open_collection

    meta = make_footer(id="rd")
    meta["extensions"] = ["material", "sample", "measurement"]
    path = write_collection(
        tmp_path / "rd.parquet",
        [
            {**make_row(0), "id": "rd:s0", "collection": "rd"},
            {**make_row(1), "id": "rd:s1", "collection": "rd"},
        ],
        footer=meta,
        extra_columns={
            "measurement_laboratory": pa.array(["Lab", None], pa.string()),
            "measurement_venue": pa.array(["laboratory", None], pa.string()),
            "measurement_foreoptic": pa.array(["leaf clip", None], pa.string()),
            "material_subcategory": pa.array(["Sub", None], pa.string()),
            "sample_description": pa.array(["Desc", None], pa.string()),
            "extra": pa.array(['{"k": 1}', None], pa.string()),
        },
    )
    first, second = list(open_collection(path).rows())
    assert (first.measurement_laboratory, first.measurement_venue) == ("Lab", "laboratory")
    assert first.measurement_foreoptic == "leaf clip"
    assert (first.material_subcategory, first.sample_description) == ("Sub", "Desc")
    assert first.extra == {"k": 1}
    assert second.extra is None
    assert second.measurement_foreoptic is None
    assert np.isfinite(first.values).all()


# ------------------------------------------------------------------ review fixes


def test_h1_a_spectrum_lacking_both_water_bands_is_sunlit() -> None:
    """H1: more than 30% missing in both 1360-1410 and 1820-1930 nm; a band with no sample
    (range does not reach it) never refuses."""
    nm = np.arange(400.0, 2501.0, 10.0)
    values = np.full(nm.shape, 0.3)
    first = np.flatnonzero((nm >= 1360) & (nm <= 1410))  # 6 samples
    second = np.flatnonzero((nm >= 1820) & (nm <= 1930))  # 12 samples

    def holes(a: int, b: int) -> np.ndarray:
        out = values.copy()
        out[first[:a]] = np.nan
        out[second[:b]] = np.nan
        return out

    assert not lacks_water_bands(nm, values)
    assert lacks_water_bands(nm, holes(6, 12))
    assert not lacks_water_bands(nm, holes(6, 0))  # one band alone is not the signature
    assert not lacks_water_bands(nm, holes(0, 12))
    assert not lacks_water_bands(nm, holes(1, 12))  # 17% of the first band
    assert lacks_water_bands(nm, holes(2, 4))  # 33% and 33%
    assert not lacks_water_bands(nm, holes(2, 3))  # 25% of the second
    ten = np.concatenate([np.arange(1360.0, 1370.0), np.arange(1820.0, 1830.0)])
    exactly = np.where(np.arange(20) % 10 < 3, np.nan, 0.3)  # 30% of each: not "more than"
    assert not lacks_water_bands(ten, exactly)
    short = nm[nm <= 1700]  # reaches the first band only
    assert not lacks_water_bands(short, np.full(short.shape, np.nan))


@pytest.mark.parametrize(
    ("instrument_type", "laboratory", "venue", "instrument", "sunlit", "expected"),
    [
        ("field_spectrometer", "USGS", None, "ASDFRa", True, False),
        ("field_spectrometer", "USGS", None, "ASDFRa", False, True),
        ("laboratory_spectrometer", "USGS", None, "BECKa", True, True),  # rule 4
        (None, "USGS", None, None, True, True),  # the band test is for field spectrometers
        ("field_spectrometer", "USGS", "indoors", "ASDFRa", True, True),  # rule 2, not rule 5
        ("field_spectrometer", "USGS", None, "AVIRISb", False, False),
        ("laboratory_spectrometer", "USGS", None, "aviris-ng", False, False),
        ("ftir", None, "laboratory", "AVIRIS", False, False),
        ("field_spectrometer", None, "indoors", "AVIRIS", False, False),
    ],
)
def test_h1_field_work_and_aviris_are_not_laboratory_measurements(
    instrument_type: str | None,
    laboratory: str | None,
    venue: str | None,
    instrument: str | None,
    sunlit: bool,
    expected: bool,
) -> None:
    got = is_laboratory_measurement(instrument_type, laboratory, venue, instrument, sunlit)
    assert got is expected


def test_h1_the_build_applies_the_band_test_and_the_instrument_name(tmp_path: Path) -> None:
    """H1 end to end, with the axis in micrometres: a field ASD with both bands missing is
    excluded, one with data is admitted, an AVIRIS spectrum is excluded."""
    axis = [0.35 + 0.01 * k for k in range(216)]  # um, 350 to 2500 nm
    gaps = [
        float("nan") if 1360 <= 1000 * w <= 1410 or 1820 <= 1000 * w <= 1930 else 0.3 for w in axis
    ]
    wavy = [0.3 + 0.1 * np.sin(0.05 * k) for k in range(len(axis))]
    gaps = [float("nan") if np.isnan(g) else w for g, w in zip(gaps, wavy, strict=True)]
    data = [
        make_row(i, geometry="unknown", wavelengths=axis, wavelength_unit="um", values=v)
        for i, v in enumerate((gaps, wavy, wavy))
    ]
    path = write(
        tmp_path,
        "h1",
        data,
        columns={
            "measurement_instrument_type": ["field_spectrometer"] * 3,
            "measurement_laboratory": ["USGS"] * 3,
            "measurement_instrument": ["ASDFRa", "ASDFRa", "AVIRISb"],
        },
    )
    pack = build_pack([path], GRID)
    assert [r.spectrum_id for r in pack.records] == ["h1:s1"]
    excluded = {e.spectrum_id: e.reason for e in pack.exclusions.entries}
    assert excluded == {
        "h1:s0": ReasonCode.GEOMETRY_NOT_ALLOWED,
        "h1:s2": ReasonCode.GEOMETRY_NOT_ALLOWED,
    }


def set_cell(path: Path, out: Path, column: str, row: int, value: Any) -> Path:
    """``path`` with one cell replaced and the hash recomputed."""

    def table(t: pa.Table) -> pa.Table:
        values = t.column(column).to_pylist()
        values[row] = value
        index = t.schema.get_field_index(column)
        return t.set_column(index, column, pa.array(values, t.schema.field(index).type))

    return forge(path, out, table=table, rehash=True)


def test_m2_load_checks_the_geometry_against_the_recorded_selection(tmp_path: Path) -> None:
    """M2: each contradiction between the selection and the rows is refused, hash recomputed."""
    path = build_pack([unknown_rows(tmp_path)], GRID).save(tmp_path / "p.parquet")

    def selection(name: str, **changes: Any) -> Path:
        edit = lambda f: f["selection"].update(changes)  # noqa: E731
        return forge(path, tmp_path / name, footer=edit, rehash=True)

    unflagged = set_cell(path, tmp_path / "a0.parquet", "geometry_assumed", 0, False)
    unflagged = set_cell(unflagged, tmp_path / "a.parquet", "reflectance_tier", 0, "unknown")
    with pytest.raises(MaterialPackFormatError, match="does not list 'unknown'"):
        MaterialPack.load(unflagged)
    with pytest.raises(MaterialPackFormatError, match="assume_laboratory_geometry off"):
        MaterialPack.load(selection("b.parquet", assume_laboratory_geometry=False))
    listed = [*Selection().to_dict()["geometries"], "unknown"]
    with pytest.raises(MaterialPackFormatError, match="lists 'unknown'"):
        MaterialPack.load(selection("c.parquet", geometries=listed))
    with pytest.raises(MaterialPackFormatError, match="flagged simulated"):
        MaterialPack.load(set_cell(path, tmp_path / "d.parquet", "simulated", 0, True))
    with pytest.raises(MaterialPackFormatError, match="imaging spectrometer"):
        MaterialPack.load(
            set_cell(
                path,
                tmp_path / "e.parquet",
                "measurement_instrument_type",
                0,
                "imaging_spectrometer",
            )
        )


def test_m2_a_listed_unknown_geometry_still_loads(tmp_path: Path) -> None:
    selection = Selection(geometries=Selection().geometries | {"unknown"})
    pack = build_pack([unknown_rows(tmp_path)], GRID, selection=selection)
    assert MaterialPack.load(pack.save(tmp_path / "p.parquet")) == pack


def test_m3_the_pack_records_how_many_spectra_each_rule_matched(tmp_path: Path) -> None:
    """M3: the counts are of spectra in the pack, by first match; a rule that matches none shows
    0; render_ready keeps the build's counts; a 2.1 file does not have them (null)."""
    rules = [
        ClassRule("a", name_patterns=("Material 0",)),
        ClassRule("nothing", name_patterns=("zzz",)),
        ClassRule("b", categories={"mineral"}),
        ClassRule("shadowed", name_patterns=("Material 0",)),
    ]
    path = write(tmp_path, "m3", [*rows(3), make_row(3, quantity="emissivity")])
    pack = build_pack([path], GRID, class_rules=rules)
    assert pack.metadata["class_rule_matches"] == [1, 0, 2, 0]
    assert pack.render_ready().metadata["class_rule_matches"] == [1, 0, 2, 0]
    saved = pack.save(tmp_path / "p.parquet")
    assert MaterialPack.load(saved).metadata["class_rule_matches"] == [1, 0, 2, 0]
    for bad in ([1, 0, 2], [1, 0, 2, -1], [1, 0, 2, 9], [1, 0, 2, "0"], [1, 0, 2, True]):

        def edit(f: dict[str, Any], bad: list[Any] = bad) -> None:
            f.update(class_rule_matches=bad)

        forged = forge(saved, tmp_path / "bad.parquet", footer=edit, rehash=True)
        with pytest.raises(MaterialPackFormatError, match="class_rule_matches"):
            MaterialPack.load(forged)

    def older(f: dict[str, Any]) -> None:
        f.update(pack_format_version="2.1.1")
        del f["attributions"]
        del f["class_rule_matches"]

    old = forge(
        saved,
        tmp_path / "old.parquet",
        footer=older,
        table=lambda t: t.drop_columns(["geometry_assumed"]),
        rehash=True,
    )
    assert MaterialPack.load(old).metadata["class_rule_matches"] == [None] * 4


def test_item6_bad_extra_values_and_duplicate_keys_are_refused() -> None:
    for bad in (5, "x", [("a", ["1"])], (("a",),), {}):
        with pytest.raises(InvalidSelectionError, match="extra"):
            RuleCriteria(extra=bad)  # type: ignore[arg-type]
    with pytest.raises(InvalidSelectionError, match="more than once"):
        RuleCriteria(extra=(("a", ("1",)), ("a", ("2",))))
    text = '{"class_rules": [{"class_name": "x", "extra": {"k": ["1"], "k": ["2"]}}]}'
    with pytest.raises(InvalidBuildRequestError, match="more than once"):
        parse_build_request(text)


def test_item6_collection_ids_and_unknown_criteria_are_explained() -> None:
    with pytest.raises(InvalidBuildRequestError) as caught:
        parse_build_request({"class_rules": [{"class_name": "x", "collections": ["SLUM"]}]})
    (issue,) = caught.value.issues
    assert issue.startswith("class_rules[0].collections: ['SLUM'] are not collection ids")
    assert "'slum'" in issue
    for make in (
        lambda: parse_build_request({"class_rules": [{"class_name": "x", "polymer_type": ["a"]}]}),
        lambda: ClassRule.from_dict(
            {"class_name": "x", "categories": ["soil"], "name_patterns": None, "polymer": 1}
        ),
        lambda: RuleCriteria.from_dict({"polymer": 1}),
    ):
        with pytest.raises((InvalidBuildRequestError, InvalidSelectionError)) as error:
            make()
        assert "collections" in str(error.value)
        assert "use extra" in str(error.value)


def test_item6_attribution_matching_ignores_case() -> None:
    got = required_attributions(
        [("x", ("mpl-2.0",)), ("x", ("LicenseRef-ecostress-terms",))], [_source("x")]
    )
    assert [a["licence"] for a in got] == ["LicenseRef-ECOSTRESS-Terms", "MPL-2.0"]
