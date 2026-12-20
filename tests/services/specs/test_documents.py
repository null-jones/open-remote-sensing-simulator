"""Document services: kind selection, check versus load, files, line numbers (WP-1.2 AC6, AC7)."""

import json
from pathlib import Path

import pytest

from orss.errors import OrssError, SpecLoadError, SpecValidationError
from orss.scene.spec import SceneSpec
from orss.services.specs.codes import IssueCode
from orss.services.specs.documents import (
    check_data,
    check_text,
    dump_text,
    format_for_path,
    kind_of,
    load_file,
    load_text,
    read_bounded,
    validate_data,
)
from orss.services.specs.issues import Issue

ATMOSPHERE = "kind: atmosphere\nschema_version: 0\nmodel: {type: none}\n"
SCENE_YAML = """\
kind: scene
schema_version: 0
sun:
  type: angles
  solar_zenith_deg: 123.0
  solar_azimuth_deg: 0
ground:
  material: soil
materials:
  soil:
    reflectance: {type: constant, reflectance: 0.2}
"""


def codes(issues: tuple[Issue, ...]) -> list[tuple[str, str, IssueCode]]:
    return [(i.document, i.path, i.code) for i in issues]


def test_kind_selects_the_model() -> None:
    """WP-1.2 AC1: the 'kind' field selects the document model."""
    spec = load_text(ATMOSPHERE)
    assert kind_of(spec) == "atmosphere"
    assert check_text(ATMOSPHERE).ok


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ({"schema_version": 0}, [("", "/kind", IssueCode.UNKNOWN_KIND)]),
        ({"kind": "thing"}, [("", "/kind", IssueCode.UNKNOWN_KIND)]),
        ({"kind": 5}, [("", "/kind", IssueCode.UNKNOWN_KIND)]),
        ([1, 2], [("", "", IssueCode.NOT_A_DOCUMENT)]),
        ("scene", [("", "", IssueCode.NOT_A_DOCUMENT)]),
        (None, [("", "", IssueCode.NOT_A_DOCUMENT)]),
    ],
)
def test_unknown_kind(data: object, expected: list[tuple[str, str, IssueCode]]) -> None:
    """WP-1.2 AC6: a document without a known kind is reported at /kind."""
    result = check_data(data)
    assert result.spec is None
    assert codes(result.issues) == expected


def test_unknown_kind_message_lists_kinds() -> None:
    """WP-1.2 AC6: the message lists the valid kinds."""
    (issue,) = check_data({}).issues
    assert issue.message == "is required and must be one of 'scene', 'sensor', 'atmosphere', 'run'"


def test_expected_kind() -> None:
    """WP-1.2 AC6: when a caller expects one kind, another kind is wrong_kind."""
    result = check_text(ATMOSPHERE, kind="scene")
    assert codes(result.issues) == [("scene", "/kind", IssueCode.WRONG_KIND)]
    # A missing or invalid kind is reported by the expected model itself.
    result = check_data({"schema_version": 0, "model": {"type": "none"}}, "atmosphere")
    assert codes(result.issues) == [("atmosphere", "/kind", IssueCode.REQUIRED)]
    result = check_data(
        {"kind": "atmos", "schema_version": 0, "model": {"type": "none"}}, "atmosphere"
    )
    assert codes(result.issues) == [("atmosphere", "/kind", IssueCode.INVALID_CHOICE)]


def test_issues_carry_yaml_lines() -> None:
    """WP-1.2 AC6: issues from YAML text point at the source line."""
    result = check_text(SCENE_YAML)
    (issue,) = result.issues
    assert (issue.path, issue.code, issue.line) == (
        "/sun/solar_zenith_deg",
        IssueCode.OUT_OF_RANGE,
        5,
    )
    assert str(issue) == (
        "scene:/sun/solar_zenith_deg (line 5): "
        "must be between 0 and 90 degrees; got 123.0 [out_of_range]"
    )
    # A missing field points at the line of its parent.
    result = check_text(SCENE_YAML.replace("  solar_azimuth_deg: 0\n", ""))
    lines = {i.path: i.line for i in result.issues}
    assert lines["/sun/solar_azimuth_deg"] == 3


def test_json_text() -> None:
    """WP-1.2 AC7: JSON text is checked the same way, without line numbers for model issues."""
    data = {"kind": "atmosphere", "schema_version": 0, "model": {"type": "none", "x": 1}}
    result = check_text(json.dumps(data), text_format="json")
    assert codes(result.issues) == [("atmosphere", "/model/x", IssueCode.UNKNOWN_FIELD)]
    assert result.issues[0].line is None
    spec = load_text(json.dumps({**data, "model": {"type": "none"}}), text_format="json")
    assert kind_of(spec) == "atmosphere"


def test_check_never_raises_load_raises() -> None:
    """WP-1.2: check_* returns issues; load_* and validate_data raise specific errors."""
    assert codes(check_text("a: [").issues) == [("", "", IssueCode.SYNTAX_ERROR)]
    with pytest.raises(SpecLoadError):
        load_text("a: [")
    with pytest.raises(SpecValidationError) as caught:
        load_text(SCENE_YAML)
    assert isinstance(caught.value, OrssError)
    assert codes(caught.value.issues) == [
        ("scene", "/sun/solar_zenith_deg", IssueCode.OUT_OF_RANGE)
    ]
    assert "1 problem found" in str(caught.value)
    with pytest.raises(SpecValidationError):
        validate_data({"kind": "nope"})
    assert isinstance(
        validate_data(
            json.loads(
                json.dumps({"kind": "atmosphere", "schema_version": 0, "model": {"type": "none"}})
            )
        ),
        object,
    )


def test_error_message_lists_at_most_twenty() -> None:
    """WP-1.2: the exception text summarises long issue lists."""
    issues = [Issue("scene", f"/x/{i}", IssueCode.REQUIRED, "is required") for i in range(25)]
    text = str(SpecValidationError(issues))
    assert text.startswith("25 problems found:")
    assert "... and 5 more" in text


def test_unknown_text_format() -> None:
    """WP-1.2: only yaml and json are formats."""
    with pytest.raises(ValueError, match="text_format"):
        check_text("{}", text_format="toml")  # type: ignore[arg-type]
    spec = load_text(ATMOSPHERE)
    with pytest.raises(ValueError, match="text_format"):
        dump_text(spec, "toml")  # type: ignore[arg-type]


def test_structure_checked_before_models() -> None:
    """WP-1.2: deep Python data is refused before pydantic sees it."""
    deep: object = 1
    for _ in range(10_000):
        deep = {"a": deep}
    result = check_data({"kind": "scene", "x": deep})
    assert codes(result.issues)[0][2] == IssueCode.TOO_DEEP


# --------------------------------------------------------------------------- files


def test_load_file_by_suffix(tmp_path: Path) -> None:
    """WP-1.2 AC7: .yaml, .yml and .json files are read by suffix."""
    (tmp_path / "a.yaml").write_text(ATMOSPHERE, encoding="utf-8")
    (tmp_path / "b.YML").write_text(ATMOSPHERE, encoding="utf-8")
    data = {"kind": "atmosphere", "schema_version": 0, "model": {"type": "none"}}
    (tmp_path / "c.json").write_text(json.dumps(data), encoding="utf-8")
    for name in ("a.yaml", "b.YML", "c.json"):
        assert kind_of(load_file(tmp_path / name, "atmosphere")) == "atmosphere"
    assert format_for_path(Path("x.Json")) == "json"


def test_load_file_errors(tmp_path: Path) -> None:
    """WP-1.2: unsupported suffixes, missing files and oversize files are load errors."""
    with pytest.raises(SpecLoadError) as caught:
        load_file(tmp_path / "a.toml")
    assert caught.value.issues[0].code == IssueCode.UNSUPPORTED_FILE_TYPE
    with pytest.raises(SpecLoadError) as caught:
        load_file(tmp_path / "missing.yaml")
    assert caught.value.issues[0].code == IssueCode.REFERENCE_NOT_FOUND
    with pytest.raises(SpecLoadError) as caught:
        read_bounded(tmp_path)  # a directory
    assert caught.value.issues[0].code == IssueCode.REFERENCE_NOT_FOUND


def test_load_file_reads_bounded_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-1.2: a huge file is not read whole; it is refused as too_large."""
    from orss.services.specs import documents, serialization

    monkeypatch.setattr(documents, "MAX_DOCUMENT_BYTES", 64)
    monkeypatch.setattr(serialization, "MAX_DOCUMENT_BYTES", 64)
    path = tmp_path / "big.yaml"
    path.write_text("a: '" + "x" * 10_000 + "'\n", encoding="utf-8")
    assert len(read_bounded(path)) == 65
    with pytest.raises(SpecLoadError) as caught:
        load_file(path)
    assert caught.value.issues[0].code == IssueCode.TOO_LARGE


def test_dump_omits_defaults_and_keeps_order() -> None:
    """WP-1.2 AC7: the canonical dump keeps model field order and omits default values."""
    spec = load_text(
        "kind: scene\nschema_version: 0\n"
        "materials: {b: {reflectance: {type: constant, reflectance: 1}},"
        " a: {reflectance: {type: constant, reflectance: 0}, brdf: {type: lambertian}}}\n"
        "ground: {material: a, semantic_class: ground}\n"
        "sun: {type: angles, solar_zenith_deg: 0, solar_azimuth_deg: 0}\n"
    )
    assert isinstance(spec, SceneSpec)
    assert dump_text(spec) == (
        "kind: scene\n"
        "schema_version: 0\n"
        "sun:\n  type: angles\n  solar_zenith_deg: 0.0\n  solar_azimuth_deg: 0.0\n"
        "ground:\n  material: a\n"
        "materials:\n"
        "  a:\n    reflectance:\n      type: constant\n      reflectance: 0.0\n"
        "  b:\n    reflectance:\n      type: constant\n      reflectance: 1.0\n"
    )
