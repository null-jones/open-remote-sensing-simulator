"""Document services: kinds, check versus load, files, lines, sources, migration (WP-1.2)."""

import json
import os
from pathlib import Path
from typing import Any

import pytest

from orss.errors import OrssError, SpecLoadError, SpecValidationError
from orss.scene.spec import SceneSpec
from orss.services.specs import migrations
from orss.services.specs.documents import (
    check_data,
    check_file,
    check_text,
    dump_text,
    format_for_path,
    kind_of,
    load_file,
    load_text,
    read_bounded,
    validate_data,
)
from orss.specs.codes import IssueCode, Severity
from orss.specs.issues import Issue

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
    reflectance: {type: constant, value: 0.2}
"""


def codes(issues: tuple[Issue, ...]) -> list[tuple[str, str, IssueCode]]:
    return [(i.document, i.path, i.code) for i in issues]


def test_kind_selects_the_model() -> None:
    """WP-1.2 AC1: the 'kind' field selects the document model."""
    assert kind_of(load_text(ATMOSPHERE)) == "atmosphere"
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


def test_expected_kind() -> None:
    """WP-1.2 AC6: when a caller expects one kind, another kind is wrong_kind."""
    assert codes(check_text(ATMOSPHERE, kind="scene").issues) == [
        ("scene", "/kind", IssueCode.WRONG_KIND)
    ]
    result = check_data({"schema_version": 0, "model": {"type": "none"}}, "atmosphere")
    assert codes(result.issues) == [("atmosphere", "/kind", IssueCode.REQUIRED)]
    result = check_data(
        {"kind": "atmos", "schema_version": 0, "model": {"type": "none"}}, "atmosphere"
    )
    assert codes(result.issues) == [("atmosphere", "/kind", IssueCode.INVALID_CHOICE)]


def test_unsupported_version() -> None:
    """WP-1.2: a newer schema_version is unsupported_version, not a confusing choice error."""
    result = check_text(ATMOSPHERE.replace("schema_version: 0", "schema_version: 1"))
    assert codes(result.issues) == [
        ("atmosphere", "/schema_version", IssueCode.UNSUPPORTED_VERSION)
    ]
    assert "reads schema_version 0" in result.issues[0].message


def test_migration_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-1.2: a registered migration upgrades an old document before validation."""
    assert migrations.MIGRATIONS == {}

    def from_v7(data: dict[str, object]) -> dict[str, object]:
        model = dict(data["model"])  # type: ignore[call-overload]
        model["type"] = "none" if model.pop("kind_of_air") == "vacuum" else "?"
        return {**data, "schema_version": 0, "model": model}

    monkeypatch.setitem(migrations.MIGRATIONS, ("atmosphere", 7), from_v7)
    old = {"kind": "atmosphere", "schema_version": 7, "model": {"kind_of_air": "vacuum"}}
    assert check_data(old).ok
    assert migrations.migrate([1]) == [1]
    monkeypatch.setitem(
        migrations.MIGRATIONS, ("atmosphere", 0), lambda d: {**d, "schema_version": 0}
    )
    with pytest.raises(RuntimeError, match="cycle"):
        migrations.migrate({"kind": "atmosphere", "schema_version": 0})


def test_issues_carry_yaml_lines_and_source() -> None:
    """WP-1.2 AC6: issues from YAML text point at the source line and name their source."""
    result = check_text(SCENE_YAML, source="scenes/x.yaml")
    (issue,) = result.issues
    assert (issue.path, issue.code, issue.line, issue.source) == (
        "/sun/solar_zenith_deg",
        IssueCode.OUT_OF_RANGE,
        5,
        "scenes/x.yaml",
    )
    assert str(issue) == (
        "scene:/sun/solar_zenith_deg (line 5): error: must be at least 0 and less than 90 degrees; "
        "got 123.0 [out_of_range]"
    )
    result = check_text(SCENE_YAML.replace("  solar_azimuth_deg: 0\n", ""))
    assert {i.path: i.line for i in result.issues}["/sun/solar_azimuth_deg"] == 3
    assert check_text("a: [", source="s.yaml").issues[0].source == "s.yaml"


def test_warnings_do_not_make_a_document_invalid() -> None:
    """WP-1.2: a check with only warnings is ok and returns the model; load drops the warnings."""
    text = SCENE_YAML.replace("123.0", "85.0")
    result = check_text(text)
    assert result.ok
    assert result.spec is not None
    assert [(i.code, i.severity) for i in result.warnings] == [
        (IssueCode.HIGH_ZENITH, Severity.WARNING)
    ]
    assert result.errors == ()
    assert isinstance(load_text(text), SceneSpec)


def test_json_text() -> None:
    """WP-1.2 AC7: JSON text is checked the same way, without line numbers for model issues."""
    data = {"kind": "atmosphere", "schema_version": 0, "model": {"type": "none", "x": 1}}
    result = check_text(json.dumps(data), text_format="json")
    assert codes(result.issues) == [("atmosphere", "/model/x", IssueCode.UNKNOWN_FIELD)]
    assert result.issues[0].line is None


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
    with pytest.raises(SpecValidationError):
        validate_data({"kind": "nope"})


@pytest.mark.parametrize(
    "data",
    [
        {"kind": "run", "schema_version": 0, "seed": 10**5000},
        {"kind": "scene", "\ud800": 1},
        {"kind": "scene", "x": "\udfff"},
    ],
    ids=["5000-digit-seed", "surrogate-key", "surrogate-value"],
)
def test_check_data_never_raises_on_hostile_python_data(data: dict[str, object]) -> None:
    """WP-1.2: huge integers and unpaired surrogates become issues, not exceptions."""
    result = check_data(data)
    assert result.spec is None
    assert result.issues[0].code in (IssueCode.NUMBER_TOO_LONG, IssueCode.INVALID_UNICODE)


def test_error_message_lists_at_most_twenty() -> None:
    """WP-1.2: the exception text summarises long issue lists."""
    text = str(
        SpecValidationError([Issue("scene", f"/x/{i}", IssueCode.REQUIRED, "r") for i in range(25)])
    )
    assert text.startswith("25 problems found:")
    assert "... and 5 more" in text


def test_unknown_text_format() -> None:
    """WP-1.2: only yaml and json are formats."""
    with pytest.raises(ValueError, match="text_format"):
        check_text("{}", text_format="toml")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="text_format"):
        dump_text(load_text(ATMOSPHERE), "toml")  # type: ignore[arg-type]


def test_structure_checked_before_models() -> None:
    """WP-1.2: deep Python data is refused before pydantic sees it."""
    deep: object = 1
    for _ in range(10_000):
        deep = {"a": deep}
    assert codes(check_data({"kind": "scene", "x": deep}).issues)[0][2] == IssueCode.TOO_DEEP


# --------------------------------------------------------------------------- files


def test_load_file_by_suffix(tmp_path: Path) -> None:
    """WP-1.2 AC7: .yaml, .yml and .json files are read by suffix; issues name the file."""
    (tmp_path / "a.yaml").write_text(ATMOSPHERE, encoding="utf-8")
    (tmp_path / "b.YML").write_text(ATMOSPHERE, encoding="utf-8")
    data = {"kind": "atmosphere", "schema_version": 0, "model": {"type": "none"}}
    (tmp_path / "c.json").write_text(json.dumps(data), encoding="utf-8")
    for name in ("a.yaml", "b.YML", "c.json"):
        assert kind_of(load_file(tmp_path / name, "atmosphere")) == "atmosphere"
    assert format_for_path(Path("x.Json")) == "json"
    (tmp_path / "bad.yaml").write_text(SCENE_YAML, encoding="utf-8")
    result = check_file(tmp_path / "bad.yaml")
    assert result.issues[0].source == str(tmp_path / "bad.yaml")


def test_load_file_errors(tmp_path: Path) -> None:
    """WP-1.2: unsupported suffixes, missing files and directories are load errors."""
    for path, code in (
        (tmp_path / "a.toml", IssueCode.UNSUPPORTED_FILE_TYPE),
        (tmp_path / "missing.yaml", IssueCode.REFERENCE_NOT_FOUND),
    ):
        with pytest.raises(SpecLoadError) as caught:
            load_file(path)
        assert caught.value.issues[0].code == code
        assert check_file(path).issues[0].code == code
    (tmp_path / "dir.yaml").mkdir()
    with pytest.raises(SpecLoadError) as caught:
        read_bounded(tmp_path / "dir.yaml")
    assert caught.value.issues[0].code in (IssueCode.INVALID_PATH, IssueCode.REFERENCE_NOT_FOUND)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
def test_fifo_is_refused_without_blocking(tmp_path: Path, hang_guard: Any) -> None:
    """WP-1.2: a FIFO named as a spec file is refused at once, not read (10 s watchdog)."""
    fifo = tmp_path / "run.yaml"
    os.mkfifo(fifo)
    with hang_guard(10), pytest.raises(SpecLoadError) as caught:
        load_file(fifo)
    assert caught.value.issues[0].code == IssueCode.INVALID_PATH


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
        "materials: {b: {reflectance: {type: constant, value: 1}},"
        " a: {reflectance: {type: constant, value: 0}, brdf: {type: lambertian}}}\n"
        "ground: {material: a, semantic_class: ground, type: flat}\n"
        "sun: {type: angles, solar_zenith_deg: 0, solar_azimuth_deg: 0, earth_sun_distance_au: 1}\n"
        "objects: null\n"
    )
    assert dump_text(spec) == (
        "kind: scene\n"
        "schema_version: 0\n"
        "sun:\n  type: angles\n  solar_zenith_deg: 0.0\n  solar_azimuth_deg: 0.0\n"
        "ground:\n  material: a\n"
        "materials:\n"
        "  a:\n    reflectance:\n      type: constant\n      value: 0.0\n"
        "  b:\n    reflectance:\n      type: constant\n      value: 1.0\n"
    )
