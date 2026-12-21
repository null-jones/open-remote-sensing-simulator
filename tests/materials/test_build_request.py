"""WP-1.3j item 7: the build-request model, ``from_dict`` errors, the JSON Schema, and the
``missing_ranges_nm`` / ``clip_ranges_nm`` names of item 10.

Oracles: a pack built from a request equals the pack built from the dataclasses the request is
documented to mean (compared by content hash); error text is checked for the field path and the
valid choices written by hand from the vocabularies.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from packkit import GRID, collection, row

from orss.errors import InvalidBuildRequestError, InvalidSelectionError
from orss.materials import (
    ANY_STATED,
    BuildRequest,
    ClassRule,
    LicencePolicy,
    ProcessingOptions,
    Selection,
    build_pack,
    build_request_json_schema,
    parse_build_request,
)
from orss.materials.licence import LicenceRefPin
from orss.materials.request import render_build_request_schema


@pytest.fixture
def files(tmp_path: Path) -> list[Path]:
    rows = [
        row("aa", 0, 0.2, material_category="soil", material_name="Dry soil"),
        row("aa", 1, 0.4, material_category="vegetation", material_name="Grass"),
        row("aa", 2, 0.6, material_category="mineral", material_name="Quartz"),
    ]
    return [collection(tmp_path, "aa", rows)]


def test_a_request_builds_the_same_pack_as_the_dataclasses(files) -> None:
    """Item 7: ``build_pack(request=...)`` from a mapping, a JSON string and a model equals the
    pack built from the equivalent dataclasses."""
    data = {
        "selection": {"categories": ["soil", "vegetation"], "name_patterns": ["*s*"]},
        "processing": {"min_measured_fraction": 0.5},
        "class_rules": [{"class_name": "ground", "categories": ["soil"]}],
        "licence_policy": "any_stated",
        "created": "2026-01-01T00:00:00Z",
    }
    expected = build_pack(
        files,
        GRID,
        selection=Selection(categories=frozenset({"soil", "vegetation"}), name_patterns=("*s*",)),
        processing=ProcessingOptions(min_measured_fraction=0.5),
        class_rules=[ClassRule("ground", categories=frozenset({"soil"}))],
        policy=ANY_STATED,
        created="2026-01-01T00:00:00Z",
    )
    assert len(expected) > 0
    for request in (data, json.dumps(data), BuildRequest.model_validate(data)):
        assert build_pack(files, GRID, request=request).content_sha256 == expected.content_sha256
    # The defaults of the model are the defaults of the dataclasses.
    assert (
        build_pack(files, GRID, request={}).content_sha256 == build_pack(files, GRID).content_sha256
    )


def test_request_and_arguments_together_are_refused(files) -> None:
    """Item 7: giving both the request and a dataclass argument names the clash."""
    with pytest.raises(InvalidBuildRequestError, match="not both") as caught:
        build_pack(files, GRID, request={}, selection=Selection())
    assert "selection" in caught.value.issues[0]


@pytest.mark.parametrize(
    ("data", "path", "hint"),
    [
        ({"selektion": {}}, "selektion", "unknown field; valid fields: ['schema_version'"),
        ({"selection": {"quantity": "mass"}}, "selection.quantity", "one of ['emissivity'"),
        (
            {"selection": {"geometries": ["biconical", "wide"]}},
            "selection.geometries[1]",
            "a geometry must be one of",
        ),
        ({"selection": {"categories": ["rocks"]}}, "selection.categories[0]", "'soil'"),
        ({"selection": {"coverage_nm": [400.0]}}, "selection.coverage_nm", "at least 2 items"),
        ({"processing": {"clip_tolerance": 0.9}}, "processing.clip_tolerance", "less than 0.5"),
        ({"processing": {"max_gap": 3}}, "processing.max_gap", "valid fields: ['max_gap_nm'"),
        ({"processing": {"min_source_samples": 1.5}}, "processing.min_source_samples", "integer"),
        ({"class_rules": [{"categories": ["soil"]}]}, "class_rules[0].class_name", "missing"),
        ({"class_rules": [{"class_name": "x"}]}, "class_rules[0]", "needs at least one criterion"),
        ({"licence_policy": "public"}, "licence_policy", "commercial_redistributable"),
        ({"schema_version": "9.0.0"}, "schema_version", "1.0.0"),
        (
            {"selection": {"include_simulated": "yes"}},
            "selection.include_simulated",
            "valid boolean",
        ),
        ({"processing": {"noise_threshold": float("nan")}}, "processing.noise_threshold", "finite"),
    ],
)
def test_errors_name_the_field_path_and_what_is_valid(data, path, hint) -> None:
    """Item 7: every error starts with the field path (``selection.geometries[1]``) and says
    what would be valid; the exception is the package's, with ``issues``."""
    with pytest.raises(InvalidBuildRequestError) as caught:
        parse_build_request(data)
    issues = caught.value.issues
    assert any(i.startswith(path + ":") and hint in i for i in issues), issues
    assert isinstance(caught.value, ValueError)


def test_all_problems_are_listed_and_non_objects_are_refused() -> None:
    """Item 7: two bad fields give two issues; a list, a bad JSON string and None are refused."""
    with pytest.raises(InvalidBuildRequestError) as caught:
        parse_build_request({"selection": {"quantity": "x"}, "licence_policy": "y"})
    assert len(caught.value.issues) == 2
    for bad in ([1], "{not json", None, 3):
        with pytest.raises(InvalidBuildRequestError):
            parse_build_request(bad)


def test_values_only_the_dataclasses_refuse_are_reported_with_their_section() -> None:
    """Item 7: ``scale_median_limit`` must exceed 1 + clip_tolerance, a cross-field rule only the
    dataclass checks; the request error names the section."""
    request = parse_build_request(
        {"processing": {"clip_tolerance": 0.4, "scale_median_limit": 1.2}}
    )
    with pytest.raises(InvalidBuildRequestError, match=r"^processing: .*scale_median_limit"):
        request.to_arguments()
    bad_rule = parse_build_request({"class_rules": [{"class_name": "-x", "categories": ["soil"]}]})
    with pytest.raises(InvalidBuildRequestError, match=r"class_rules\[0\]: .*class_name"):
        bad_rule.to_arguments()
    bad_selection = parse_build_request({"selection": {"coverage_nm": [900.0, 800.0]}})
    with pytest.raises(InvalidBuildRequestError, match=r"^selection: .*coverage_nm"):
        bad_selection.to_arguments()


def test_the_json_schema_is_complete_and_deterministic() -> None:
    """Item 7: the schema is draft 2020-12, has ``extra`` forbidden (additionalProperties false)
    at every level, a title and a description on every property, enums for the vocabularies, and
    renders to identical text twice; schema_version is a constant."""
    schema = build_request_json_schema()
    assert schema["$schema"].endswith("2020-12/schema")
    assert schema["additionalProperties"] is False
    assert schema["properties"]["schema_version"]["const"] == "1.0.0"
    for definition in [schema, *schema["$defs"].values()]:
        assert definition["additionalProperties"] is False
        for name, prop in definition["properties"].items():
            assert prop["title"], name
            assert prop.get("description") or "$ref" in prop or name == "schema_version", name
    geometry = schema["$defs"]["SelectionRequest"]["properties"]["geometries"]
    assert "biconical" in json.dumps(geometry)
    assert schema["properties"]["licence_policy"]["enum"] == [
        "commercial_redistributable",
        "any_stated",
    ]
    assert render_build_request_schema() == render_build_request_schema()
    assert json.loads(render_build_request_schema()) == schema


def test_from_dict_raises_the_packages_error_naming_the_field() -> None:
    """Item 7: ``LicencePolicy.from_dict`` and ``LicenceRefPin.from_dict`` raise
    InvalidSelectionError naming a missing or unknown key, never KeyError."""
    good = ANY_STATED.to_dict()
    assert LicencePolicy.from_dict(good) == ANY_STATED
    broken = {k: v for k, v in good.items() if k != "allowed_refs"}
    with pytest.raises(InvalidSelectionError, match=r"missing \['allowed_refs'\]"):
        LicencePolicy.from_dict(broken)
    with pytest.raises(InvalidSelectionError, match=r"unknown \['colour'\]"):
        LicencePolicy.from_dict({**good, "colour": 1})
    with pytest.raises(InvalidSelectionError, match="must be an object"):
        LicencePolicy.from_dict([1])  # type: ignore[arg-type]
    with pytest.raises(InvalidSelectionError, match="allowed_refs must be an object"):
        LicencePolicy.from_dict({**good, "allowed_refs": [1]})
    with pytest.raises(InvalidSelectionError, match=r"pin: missing \['release'\]"):
        LicenceRefPin.from_dict(
            {"name": "n", "url": "u", "text_sha256": "a", "definition_sha256": "b"}
        )


def test_record_range_names_carry_the_unit() -> None:
    """WP-1.11 item 1: the record fields are ``missing_ranges_nm`` and ``clip_ranges_nm``; the
    unitless names are gone (no alias), and the pack file's columns are unchanged."""
    import dataclasses

    import numpy as np
    from viewkit import Spec, make_pack

    from orss.core import SpectralGrid
    from orss.materials import SpectrumRecord

    grid = SpectralGrid.regular(400.0, 500.0, 10.0)
    pack = make_pack(grid, [Spec(0.3 + 0.1 * np.sin(grid.wavelength_nm / 20.0))])
    record = pack.records[0]
    assert record.missing_ranges_nm == ()
    assert record.clip_ranges_nm == ()
    names = {f.name for f in dataclasses.fields(SpectrumRecord)}
    assert {"missing_ranges_nm", "clip_ranges_nm"} <= names
    assert not {"missing_ranges", "clip_ranges"} & names
    assert not hasattr(record, "missing_ranges")
    assert not hasattr(record, "clip_ranges")
    fields = {f: getattr(record, f) for f in names}
    fields["missing_ranges_nm"] = ((1.0, 2.0, "x"),)
    assert SpectrumRecord(**fields).missing_ranges_nm == ((1.0, 2.0, "x"),)
    with pytest.raises(TypeError):
        SpectrumRecord(**{**fields, "missing_ranges": ()})


def test_the_request_model_covers_every_processing_option_with_the_same_default() -> None:
    """Integration of WP-1.3i and WP-1.3j: every field of ProcessingOptions is a field of the
    request model, and an empty request gives exactly the dataclass defaults, so the two
    cannot drift apart when an option is added."""
    import dataclasses

    from orss.materials.request import ProcessingRequest

    assert {f.name for f in dataclasses.fields(ProcessingOptions)} == set(
        ProcessingRequest.model_fields
    )
    assert ProcessingRequest().to_options() == ProcessingOptions()
