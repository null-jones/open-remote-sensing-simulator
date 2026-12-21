"""WP-1.3 AC2 (selection) and the class rules of AC8 (``ClassRule``, ``assign_class``).

Construction and matching rules are tested on :mod:`orss.materials.selection` directly. The
quantity, geometry, coverage, category and name filters are applied by ``build_pack``, so the
combined behaviour is tested through it on small synthetic files, reading the outcome from the
exclusion report.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synthetic import make_row, write_collection

from orss.core import SpectralGrid
from orss.errors import InvalidSelectionError
from orss.materials import build_pack
from orss.materials.report import ReasonCode
from orss.materials.selection import (
    ALBEDO_GEOMETRIES,
    DEFAULT_GEOMETRIES,
    REFLECTANCE_FACTOR_GEOMETRIES,
    SELECTABLE_QUANTITIES,
    ClassRule,
    ProcessingOptions,
    Selection,
    SpectrumFacts,
    assign_class,
    reflectance_kind,
)

GRID = SpectralGrid.regular(500.0, 1000.0, 50.0)


def axis(start: float, stop: float, step: float = 50.0) -> list[float]:
    """Samples start, start+step, ... below stop, then stop itself (so the end is exact)."""
    points = [float(x) for x in np.arange(start, stop, step)]
    return [*points, float(stop)]


def ripple(wavelengths: list[float]) -> list[float]:
    """0.3 with a ripple of 1e-3 (a constant spectrum is refused as ``constant_values``)."""
    return [0.3 + 1.0e-3 * float(np.sin(w / 37.0)) for w in wavelengths]


def spectrum_row(
    index: int, start: float = 400.0, stop: float = 1100.0, **kw: Any
) -> dict[str, Any]:
    wavelengths = axis(start, stop)
    return make_row(index, wavelengths=wavelengths, values=ripple(wavelengths), **kw)


def build(tmp_path: Path, rows: list[dict[str, Any]], **kwargs: Any):
    path = write_collection(tmp_path / "c.parquet", rows)
    return build_pack([path], GRID, **kwargs)


def excluded(pack: Any) -> dict[str, str]:
    return {e.spectrum_id: str(e.reason) for e in pack.exclusions.entries}


# ---------------------------------------------------------------- Selection: defaults


def test_selection_defaults() -> None:
    """WP-1.3 AC2: default quantity is reflectance, geometries are the documented allowlist,
    no category or name filter, coverage is the grid's span."""
    sel = Selection()
    assert sel.quantity == "reflectance"
    assert sel.geometries == DEFAULT_GEOMETRIES
    assert sel.categories is None
    assert sel.name_patterns is None
    assert sel.coverage_nm is None


def test_unknown_and_unsupported_geometries_not_in_default_allowlist() -> None:
    """WP-1.3 AC2: 'unknown' (and goniometric, 'directional') geometry is excluded by default."""
    assert "unknown" not in DEFAULT_GEOMETRIES
    assert "directional" not in DEFAULT_GEOMETRIES
    assert "bidirectional" not in DEFAULT_GEOMETRIES
    assert {"directional_hemispherical", "bihemispherical", "biconical"} <= DEFAULT_GEOMETRIES


def test_geometry_groups_are_disjoint_and_classified() -> None:
    """WP-1.3 AC2: albedo and reflectance-factor groups do not overlap; reflectance_kind names
    them."""
    assert ALBEDO_GEOMETRIES.isdisjoint(REFLECTANCE_FACTOR_GEOMETRIES)
    for geometry in ALBEDO_GEOMETRIES:
        assert reflectance_kind(geometry) == "albedo"
    for geometry in REFLECTANCE_FACTOR_GEOMETRIES:
        assert reflectance_kind(geometry) == "reflectance_factor"
    assert reflectance_kind("unknown") == "unknown"
    assert reflectance_kind("directional") == "directional"


def test_selectable_quantities_exclude_absorbance() -> None:
    """WP-1.3 AC2: absorbance is not a fraction and cannot be selected."""
    assert {"reflectance", "transmittance", "emissivity"} == SELECTABLE_QUANTITIES
    with pytest.raises(InvalidSelectionError):
        Selection(quantity="absorbance")


@pytest.mark.parametrize("quantity", sorted(SELECTABLE_QUANTITIES))
def test_each_selectable_quantity_constructs(quantity: str) -> None:
    """WP-1.3 AC2: reflectance, transmittance and emissivity are accepted."""
    assert Selection(quantity=quantity).quantity == quantity


@pytest.mark.parametrize(
    "kwargs",
    [
        {"quantity": "Reflectance"},
        {"quantity": "radiance"},
        {"quantity": ""},
        {"geometries": frozenset()},
        {"geometries": frozenset({"nadir"})},
        {"geometries": frozenset({"Biconical"})},
        {"geometries": "biconical"},
        {"geometries": 5},
        {"coverage_nm": (500.0,)},
        {"coverage_nm": (500.0, 400.0)},
        {"coverage_nm": (500.0, 500.0)},
        {"coverage_nm": (0.0, 500.0)},
        {"coverage_nm": (-1.0, 500.0)},
        {"coverage_nm": (float("nan"), 500.0)},
        {"coverage_nm": (400.0, float("inf"))},
        {"coverage_nm": ("a", "b")},
        {"coverage_nm": (True, 500.0)},
        {"coverage_nm": "ab"},
        {"categories": frozenset()},
        {"categories": frozenset({"plant"})},
        {"categories": "soil"},
        {"name_patterns": ()},
        {"name_patterns": ("",)},
        {"name_patterns": "asphalt*"},
        {"name_patterns": (1,)},
    ],
)
def test_invalid_selections_are_refused(kwargs: dict[str, Any]) -> None:
    """WP-1.3 AC2: each invalid value raises InvalidSelectionError, not a bare TypeError."""
    with pytest.raises(InvalidSelectionError):
        Selection(**kwargs)


def test_selection_normalises_inputs() -> None:
    """WP-1.3 AC2: sets, lists and ints are normalised to frozenset, tuple and float."""
    sel = Selection(
        geometries=frozenset(["biconical"]),
        coverage_nm=(400, 2500),  # type: ignore[arg-type]
        categories=frozenset({"soil", "rock"}),
        name_patterns=["a*", "b*"],  # type: ignore[arg-type]
    )
    assert sel.coverage_nm == (400.0, 2500.0)
    assert all(isinstance(x, float) for x in sel.coverage_nm or ())
    assert sel.name_patterns == ("a*", "b*")
    assert isinstance(sel.geometries, frozenset)


def test_selection_dict_round_trip() -> None:
    """WP-1.3 AC2/AC9: the selection recorded in a pack is JSON-ready, sorted, and invertible."""
    sel = Selection(
        quantity="emissivity",
        geometries=frozenset({"unknown", "biconical"}),
        coverage_nm=(400.0, 2500.0),
        categories=frozenset({"soil", "rock"}),
        name_patterns=("a*", "B?"),
    )
    data = sel.to_dict()
    assert data["geometries"] == ["biconical", "unknown"]
    assert data["categories"] == ["rock", "soil"]
    assert data["coverage_nm"] == [400.0, 2500.0]
    assert Selection.from_dict(data) == sel
    assert Selection.from_dict(Selection().to_dict()) == Selection()


def test_selection_is_frozen() -> None:
    """WP-1.3 AC2: a Selection cannot be changed after construction."""
    with pytest.raises(AttributeError):
        Selection().quantity = "emissivity"  # type: ignore[misc]


# ---------------------------------------------------------------- name patterns


def test_name_patterns_none_selects_everything() -> None:
    """WP-1.3 AC2: no pattern means every name passes."""
    assert Selection().name_selected("anything at all")


def test_name_patterns_are_case_insensitive_globs() -> None:
    """WP-1.3 AC2: patterns match case-insensitively (casefold), as documented."""
    sel = Selection(name_patterns=("asphalt*",))
    assert sel.name_selected("Asphalt road")
    assert sel.name_selected("ASPHALT")
    assert sel.name_selected("asphalt")
    assert not sel.name_selected("Old asphalt")


def test_name_patterns_match_the_whole_name() -> None:
    """WP-1.3 AC2: a pattern without wildcards must equal the whole name, not a substring."""
    sel = Selection(name_patterns=("olivine",))
    assert sel.name_selected("Olivine")
    assert not sel.name_selected("Olivine Fo89")
    assert not sel.name_selected("Fo89 Olivine")
    assert not sel.name_selected("")


def test_name_pattern_glob_syntax() -> None:
    """WP-1.3 AC2: '*' any run, '?' one character, '[...]' a set; any pattern may match."""
    sel = Selection(name_patterns=("a?c", "x[yz]*"))
    assert sel.name_selected("abc")
    assert not sel.name_selected("abbc")
    assert sel.name_selected("xy")
    assert sel.name_selected("XZ more")
    assert not sel.name_selected("xw")
    assert Selection(name_patterns=("*oak*",)).name_selected("White Oak leaf")


def test_name_pattern_special_characters_do_not_act_as_regex() -> None:
    """WP-1.3 AC2: '.', '+' and '(' are literal in a glob."""
    sel = Selection(name_patterns=("a.b", "c+d", "(e)"))
    assert sel.name_selected("a.b")
    assert not sel.name_selected("axb")
    assert sel.name_selected("C+D")
    assert sel.name_selected("(e)")


def test_name_pattern_unicode_casefold() -> None:
    """WP-1.3 AC2: case-insensitivity is casefold, so 'ß' matches 'SS'-style names as documented."""
    assert Selection(name_patterns=("straße",)).name_selected("STRASSE")


# ---------------------------------------------------------------- ProcessingOptions


def test_processing_options_defaults_and_round_trip() -> None:
    """WP-1.3 AC2: documented defaults, and a JSON round trip."""
    options = ProcessingOptions()
    assert options.max_gap_nm == 10.0  # WP-1.3e: was 20
    assert options.max_fill_error == 0.0025
    assert options.max_out_of_range_fraction == 0.05
    assert options.noise_threshold == 0.002
    assert options.noise_max_step_nm == 2.0
    assert options.min_measured_fraction == 0.55  # WP-1.3i item 2: was 0.6
    assert options.required_ranges_nm == ()
    assert options.min_source_samples == 10
    assert not hasattr(options, "keep_wide_gaps")  # removed by WP-1.3e (R5)
    assert options.clip_tolerance == 0.02
    assert options.scale_median_limit == 1.5
    assert not hasattr(options, "rebin_min_step_ratio")  # removed by WP-1.3f: per-point rule
    assert "rebin_min_step_ratio" not in options.to_dict()
    assert ProcessingOptions.from_dict(options.to_dict()) == options
    custom = ProcessingOptions(
        required_ranges_nm=[(500, 600), (900.0, 950.0)],  # type: ignore[arg-type]
        min_measured_fraction=0.9,
        noise_threshold=0.01,
    )
    assert custom.required_ranges_nm == ((500.0, 600.0), (900.0, 950.0))
    assert ProcessingOptions.from_dict(custom.to_dict()) == custom
    assert custom.to_dict()["required_ranges_nm"] == [[500.0, 600.0], [900.0, 950.0]]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_gap_nm": -1.0},
        {"max_gap_nm": float("nan")},
        {"max_gap_nm": float("inf")},
        {"max_gap_nm": "a"},
        {"max_fill_error": -0.001},
        {"max_fill_error": float("nan")},
        {"max_out_of_range_fraction": -0.1},
        {"max_out_of_range_fraction": 1.5},
        {"noise_threshold": 0.0},
        {"noise_max_step_nm": 0.0},
        {"min_measured_fraction": 0.0},
        {"min_measured_fraction": 1.5},
        {"min_source_samples": 1},
        {"min_source_samples": 2.5},
        {"min_source_samples": True},
        {"required_ranges_nm": [(600.0, 500.0)]},
        {"required_ranges_nm": [(500.0,)]},
        {"required_ranges_nm": [(float("nan"), 500.0)]},
        {"required_ranges_nm": "500-600"},
        {"clip_tolerance": -0.01},
        {"clip_tolerance": 0.5},
        {"scale_median_limit": 1.0},
        {"scale_median_limit": 1.02},  # must exceed 1 + clip_tolerance (0.02)
    ],
)
def test_invalid_processing_options_are_refused(kwargs: dict[str, Any]) -> None:
    """WP-1.3 AC5/AC6: invalid thresholds raise InvalidSelectionError."""
    with pytest.raises(InvalidSelectionError):
        ProcessingOptions(**kwargs)


def test_processing_option_boundaries_are_accepted() -> None:
    """WP-1.3 AC5/AC6: zero gap, zero tolerance and a limit just above 1+tol
    are valid."""
    ProcessingOptions(max_gap_nm=0.0, clip_tolerance=0.0)
    ProcessingOptions(clip_tolerance=0.1, scale_median_limit=1.2)
    with pytest.raises(InvalidSelectionError):
        ProcessingOptions(clip_tolerance=0.1, scale_median_limit=1.1)


# ---------------------------------------------------------------- ClassRule and assign_class


def test_default_class_is_the_material_category() -> None:
    """WP-1.3 AC8: with no rules, the class is the material_category."""
    assert assign_class((), SpectrumFacts("soil", "Brown loam")) == "soil"
    assert assign_class((), SpectrumFacts("npv", "Dry grass")) == "npv"


def test_unmatched_rules_fall_back_to_category() -> None:
    """WP-1.3 AC8: when no rule matches, the class is still the material_category."""
    rules = (ClassRule("Roads", name_patterns=("asphalt*",)),)
    assert assign_class(rules, SpectrumFacts("man_made", "Concrete")) == "man_made"


def test_rule_on_category_only() -> None:
    """WP-1.3 AC8: a category-only rule renames every spectrum of that category."""
    rules = (ClassRule("Bare", categories=frozenset({"soil", "rock"})),)
    assert assign_class(rules, SpectrumFacts("soil", "x")) == "Bare"
    assert assign_class(rules, SpectrumFacts("rock", "y")) == "Bare"
    assert assign_class(rules, SpectrumFacts("water", "z")) == "water"


def test_rule_on_name_only() -> None:
    """WP-1.3 AC8: a name-only rule applies to any category, matching case-insensitively."""
    rules = (ClassRule("Roads", name_patterns=("asphalt*", "*bitumen*")),)
    assert assign_class(rules, SpectrumFacts("man_made", "ASPHALT new")) == "Roads"
    assert assign_class(rules, SpectrumFacts("mineral", "Natural bitumen")) == "Roads"
    assert assign_class(rules, SpectrumFacts("man_made", "Concrete")) == "man_made"


def test_rule_on_both_needs_both_to_match() -> None:
    """WP-1.3 AC8: a rule with category and name matches only when both criteria match."""
    rules = (ClassRule("Roofs", categories=frozenset({"man_made"}), name_patterns=("*roof*",)),)
    assert assign_class(rules, SpectrumFacts("man_made", "Tile roof")) == "Roofs"
    assert assign_class(rules, SpectrumFacts("man_made", "Pavement")) == "man_made"
    assert assign_class(rules, SpectrumFacts("mineral", "Roof slate")) == "mineral"


def test_first_matching_rule_wins() -> None:
    """WP-1.3 AC8: ordered rules, first match wins; reversing the order changes the result."""
    specific = ClassRule("Asphalt", categories=frozenset({"man_made"}), name_patterns=("asphalt*",))
    general = ClassRule("Artificial", categories=frozenset({"man_made"}))
    assert (
        assign_class((specific, general), SpectrumFacts("man_made", "Asphalt fresh")) == "Asphalt"
    )
    assert (
        assign_class((general, specific), SpectrumFacts("man_made", "Asphalt fresh"))
        == "Artificial"
    )
    assert assign_class((specific, general), SpectrumFacts("man_made", "Concrete")) == "Artificial"


def test_rule_may_name_an_existing_category_as_its_class() -> None:
    """WP-1.3 AC8: a rule's class name may equal a category name (merging categories)."""
    rules = (ClassRule("soil", categories=frozenset({"rock"})),)
    assert assign_class(rules, SpectrumFacts("rock", "granite")) == "soil"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"class_name": ""},
        {"class_name": "has space", "categories": frozenset({"soil"})},
        {"class_name": "_lead", "categories": frozenset({"soil"})},
        {"class_name": "x" * 129, "categories": frozenset({"soil"})},
        {"class_name": "ok"},  # no criteria
        {"class_name": "ok", "categories": frozenset()},
        {"class_name": "ok", "categories": frozenset({"plant"})},
        {"class_name": "ok", "name_patterns": ()},
        {"class_name": "ok", "name_patterns": ("",)},
        {"class_name": "ok", "name_patterns": "abc"},
        {"class_name": 5, "categories": frozenset({"soil"})},
    ],
)
def test_invalid_class_rules_are_refused(kwargs: dict[str, Any]) -> None:
    """WP-1.3 AC8: malformed rules raise InvalidSelectionError."""
    with pytest.raises(InvalidSelectionError):
        ClassRule(**kwargs)


def test_class_name_maximum_length_is_accepted() -> None:
    """WP-1.3 AC8: a class name of exactly 128 characters is valid."""
    assert ClassRule("a" * 128, categories=frozenset({"soil"})).class_name == "a" * 128


def test_class_rule_dict_round_trip() -> None:
    """WP-1.3 AC8/AC9: rules are recorded in the pack and restored equal."""
    for rule in (
        ClassRule("A", categories=frozenset({"soil", "rock"})),
        ClassRule("B", name_patterns=("x*", "y?")),
        ClassRule("C", categories=frozenset({"water"}), name_patterns=("*lake*",)),
    ):
        assert ClassRule.from_dict(rule.to_dict()) == rule
    assert ClassRule("A", categories=frozenset({"soil", "rock"})).to_dict()["categories"] == [
        "rock",
        "soil",
    ]


# ---------------------------------------------------------------- Selection through build_pack


def test_quantity_selects_only_that_quantity(tmp_path: Path) -> None:
    """WP-1.3 AC2: only the selected quantity is packed; others are excluded as such."""
    rows = [
        spectrum_row(0, quantity="reflectance"),
        spectrum_row(1, quantity="emissivity"),
        spectrum_row(2, quantity="transmittance"),
        spectrum_row(3, quantity="absorbance"),
    ]
    pack = build(tmp_path, rows)
    assert pack.ids == ("synth:s0",)
    assert set(excluded(pack).values()) == {ReasonCode.QUANTITY_NOT_SELECTED}
    assert len(excluded(pack)) == 3
    pack = build(tmp_path, rows, selection=Selection(quantity="emissivity"))
    assert pack.ids == ("synth:s1",)


def test_geometry_allowlist_and_unknown(tmp_path: Path) -> None:
    """WP-1.3 AC2: geometries outside the allowlist are excluded; 'unknown' only if named."""
    rows = [
        spectrum_row(0, geometry="biconical"),
        spectrum_row(1, geometry="unknown"),
        spectrum_row(2, geometry="bidirectional"),
        spectrum_row(3, geometry="directional_hemispherical"),
    ]
    pack = build(tmp_path, rows)
    assert pack.ids == ("synth:s0", "synth:s3")
    assert excluded(pack) == {
        "synth:s1": ReasonCode.GEOMETRY_NOT_ALLOWED,
        "synth:s2": ReasonCode.GEOMETRY_NOT_ALLOWED,
    }
    named = Selection(geometries=frozenset({"unknown", "bidirectional"}))
    assert build(tmp_path, rows, selection=named).ids == ("synth:s1", "synth:s2")
    albedo_only = Selection(geometries=ALBEDO_GEOMETRIES)
    assert build(tmp_path, rows, selection=albedo_only).ids == ("synth:s3",)


@pytest.mark.parametrize(
    ("start", "stop", "kept"),
    [
        (500.0, 1000.0, True),  # the whole grid span
        (450.0, 1050.0, True),
        (550.0, 1000.0, True),  # one step short: measured 0.9 of the range, above the 0.55 floor
        (500.0, 950.0, True),
        (501.0, 1000.0, True),
        (500.0, 999.0, True),
        (800.0, 1000.0, False),  # measures about 0.4 of the range, below the floor
        (500.0, 700.0, False),
    ],
)
def test_default_coverage_is_a_floor_on_the_measured_fraction(
    tmp_path: Path, start: float, stop: float, kept: bool
) -> None:
    """WP-1.3 AC2 as changed by WP-1.3e (R5): there is no extent requirement by default; a
    spectrum is kept when it measures at least 55% of the pack range (WP-1.3i: was 60%; the old
    test asserted the exclusion of any spectrum short of the grid ends)."""
    options = ProcessingOptions(min_source_samples=2)  # the 50 nm test axes have few samples
    pack = build(tmp_path, [spectrum_row(0, start, stop)], processing=options)
    assert (len(pack) == 1) is kept
    if kept:
        assert pack.records[0].measured_fraction >= 0.55
    else:
        assert excluded(pack) == {"synth:s0": ReasonCode.INSUFFICIENT_COVERAGE}
        (entry,) = pack.exclusions.entries
        assert "0.55" in entry.detail  # the floor is named


def test_coverage_counts_measured_values_not_just_axis(tmp_path: Path) -> None:
    """WP-1.3 AC2, R5: NaN values do not count as coverage: NaN over 500 to 800 nm of the
    500 to 1000 nm range leaves 0.4 measured, below the floor."""
    wavelengths = axis(400.0, 1100.0)
    values = ripple(wavelengths)
    for i, w in enumerate(wavelengths):
        if w <= 800.0:
            values[i] = float("nan")
    row = make_row(0, wavelengths=wavelengths, values=values)
    pack = build(tmp_path, [row], processing=ProcessingOptions(min_source_samples=2))
    assert excluded(pack) == {"synth:s0": ReasonCode.INSUFFICIENT_COVERAGE}


@pytest.mark.parametrize(
    ("start", "stop", "kept"),
    [
        (450.0, 1050.0, True),
        (450.0, 1000.0, False),
        (500.0, 1050.0, False),
        (451.0, 1050.0, False),
        (450.0, 1049.0, False),
    ],
)
def test_explicit_coverage_is_enforced_at_both_ends(
    tmp_path: Path, start: float, stop: float, kept: bool
) -> None:
    """WP-1.3 AC2: coverage_nm=(450, 1050) is required of every spectrum, at both exact ends."""
    selection = Selection(coverage_nm=(450.0, 1050.0))
    pack = build(tmp_path, [spectrum_row(0, start, stop)], selection=selection)
    assert (len(pack) == 1) is kept


def test_coverage_must_contain_the_grid_span(tmp_path: Path) -> None:
    """WP-1.3 AC2: a coverage narrower than the grid is refused, since a pack never extrapolates."""
    path = write_collection(tmp_path / "c.parquet", [spectrum_row(0)])
    for coverage in ((550.0, 1000.0), (500.0, 950.0)):
        with pytest.raises(InvalidSelectionError):
            build_pack([path], GRID, selection=Selection(coverage_nm=coverage))
    build_pack([path], GRID, selection=Selection(coverage_nm=(500.0, 1000.0)))


def test_category_filter(tmp_path: Path) -> None:
    """WP-1.3 AC2: only listed categories are kept."""
    rows = [
        spectrum_row(0, material_category="soil"),
        spectrum_row(1, material_category="rock"),
        spectrum_row(2, material_category="vegetation"),
    ]
    pack = build(tmp_path, rows, selection=Selection(categories=frozenset({"soil", "vegetation"})))
    assert pack.ids == ("synth:s0", "synth:s2")
    assert excluded(pack) == {"synth:s1": ReasonCode.CATEGORY_NOT_SELECTED}


def test_name_filter(tmp_path: Path) -> None:
    """WP-1.3 AC2: name patterns select on material_name, case-insensitively."""
    rows = [
        spectrum_row(0, material_name="Asphalt, new"),
        spectrum_row(1, material_name="ASPHALT old"),
        spectrum_row(2, material_name="Concrete"),
    ]
    pack = build(tmp_path, rows, selection=Selection(name_patterns=("asphalt*",)))
    assert pack.ids == ("synth:s0", "synth:s1")
    assert excluded(pack) == {"synth:s2": ReasonCode.NAME_NOT_SELECTED}


def test_name_filter_does_not_look_at_the_display_name(tmp_path: Path) -> None:
    """WP-1.3 AC2: patterns apply to material_name, not to the display label 'name'."""
    rows = [spectrum_row(0, material_name="Concrete", name="Asphalt-like concrete")]
    pack = build(tmp_path, rows, selection=Selection(name_patterns=("asphalt*",)))
    assert len(pack) == 0


def test_all_criteria_combined(tmp_path: Path) -> None:
    """WP-1.3 AC2: a spectrum must pass every criterion; each failure is attributed to its own
    reason."""
    selection = Selection(
        quantity="reflectance",
        geometries=frozenset({"biconical"}),
        categories=frozenset({"soil"}),
        name_patterns=("loam*",),
        coverage_nm=(500.0, 1000.0),
    )
    rows = [
        spectrum_row(0, material_category="soil", material_name="Loam A"),  # kept
        spectrum_row(1, material_category="soil", material_name="Loam B", quantity="emissivity"),
        spectrum_row(2, material_category="soil", material_name="Loam C", geometry="unknown"),
        spectrum_row(3, material_category="rock", material_name="Loam D"),
        spectrum_row(4, material_category="soil", material_name="Clay"),
        spectrum_row(5, 550.0, 1000.0, material_category="soil", material_name="Loam E"),
    ]
    pack = build(tmp_path, rows, selection=selection)
    assert pack.ids == ("synth:s0",)
    assert excluded(pack) == {
        "synth:s1": ReasonCode.QUANTITY_NOT_SELECTED,
        "synth:s2": ReasonCode.GEOMETRY_NOT_ALLOWED,
        "synth:s3": ReasonCode.CATEGORY_NOT_SELECTED,
        "synth:s4": ReasonCode.NAME_NOT_SELECTED,
        "synth:s5": ReasonCode.INSUFFICIENT_COVERAGE,
    }


def test_class_rules_in_a_build(tmp_path: Path) -> None:
    """WP-1.3 AC8: build_pack applies ordered class rules; unmatched spectra take their category."""
    rows = [
        spectrum_row(0, material_category="man_made", material_name="Asphalt"),
        spectrum_row(1, material_category="man_made", material_name="Roof tile"),
        spectrum_row(2, material_category="soil", material_name="Loam"),
    ]
    rules = [
        ClassRule("Roads", name_patterns=("asphalt*",)),
        ClassRule("Built", categories=frozenset({"man_made"})),
    ]
    pack = build(tmp_path, rows, class_rules=rules)
    assert pack.classes == ("Built", "Roads", "soil")
    assert pack.members("Roads") == ("synth:s0",)
    assert pack.members("Built") == ("synth:s1",)
    assert pack.members("soil") == ("synth:s2",)
    reversed_pack = build(tmp_path, rows, class_rules=rules[::-1])
    assert reversed_pack.members("Built") == ("synth:s0", "synth:s1")


def test_required_range_entry_that_is_not_a_pair_is_refused() -> None:
    """WP-1.3f coverage: an entry that is a number, not a (low_nm, high_nm) pair, is refused with
    the entry in the message."""
    with pytest.raises(InvalidSelectionError, match=r"must be \(low_nm, high_nm\) pairs, got 5"):
        ProcessingOptions(required_ranges_nm=[5])  # type: ignore[list-item]
