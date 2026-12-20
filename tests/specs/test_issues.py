"""Issue conversion: JSON pointers, codes, messages, values, ordering and capping (WP-1.2 AC6)."""

import json
from typing import Annotated, Literal

import pytest
from pydantic import Field, Strict, ValidationError, field_validator

from orss.specs.base import FiniteFloat, SpecModel, unit_of
from orss.specs.codes import IssueCode, Severity
from orss.specs.issues import (
    MAX_ISSUES,
    MAX_VALUE_CHARS,
    Issue,
    cap_issues,
    issues_from_validation_error,
    json_pointer,
    sort_issues,
    summarize_value,
)


class Leaf(SpecModel):
    """A union member."""

    type: Literal["leaf"]
    weight_kg: FiniteFloat = Field(default=1.0, gt=0)


class Other(SpecModel):
    """Another union member."""

    type: Literal["other"]


class Root(SpecModel):
    """Containers of every kind."""

    items: tuple[Leaf, ...] = ()
    table: dict[str, Leaf] = Field(default_factory=dict)
    choice: Annotated[Leaf | Other, Field(discriminator="type")] | None = None
    flag: Annotated[bool, Strict()] = False
    note: str = ""

    @field_validator("note")
    @classmethod
    def _no_x(cls, value: str) -> str:
        if value == "x":
            raise ValueError("x is not allowed")
        return value


def convert(data: object) -> list[Issue]:
    with pytest.raises(ValidationError) as caught:
        Root.model_validate(data)
    return issues_from_validation_error(caught.value, Root, "root")


def test_union_tags_are_not_in_the_path() -> None:
    """WP-1.2 AC6: pydantic's union tag is dropped so the path matches the document."""
    (issue,) = convert({"choice": {"type": "leaf", "weight_kg": -1}})
    assert (issue.path, issue.code) == ("/choice/weight_kg", IssueCode.OUT_OF_RANGE)


def test_paths_through_lists_and_dicts() -> None:
    """WP-1.2 AC6: list indices and escaped mapping keys appear in the pointer."""
    found = convert(
        {
            "items": [{"type": "leaf"}, {"type": "leaf", "weight_kg": 0}],
            "table": {"a/b~c": {"type": "x"}},
        }
    )
    assert [(i.path, i.code) for i in found] == [
        ("/items/1/weight_kg", IssueCode.OUT_OF_RANGE),
        ("/table/a~1b~0c/type", IssueCode.INVALID_CHOICE),
    ]


def test_json_pointer_escaping() -> None:
    """WP-1.2 AC6: RFC 6901 escaping of '~' and '/'; the root is the empty string."""
    assert json_pointer([]) == ""
    assert json_pointer(["a", 0, "b/c", "d~e", "~1"]) == "/a/0/b~1c/d~0e/~01"


def test_unknown_field_suggestion_is_the_contract() -> None:
    """WP-1.2 AC6: an unknown field lists the valid fields, with a suggestion."""
    (issue,) = convert({"choice": {"type": "leaf", "weight": 2}})
    assert (issue.path, issue.code) == ("/choice/weight", IssueCode.UNKNOWN_FIELD)
    assert issue.message == (
        "'weight' is not a field here; valid fields are type, weight_kg; did you mean 'weight_kg'?"
    )
    (issue,) = convert({"zzz": 1})
    assert "did you mean" not in issue.message


@pytest.mark.parametrize(
    ("data", "path"),
    [
        ({"items": "x"}, "/items"),
        ({"flag": "yes"}, "/flag"),
        ({"table": [1]}, "/table"),
        ({"choice": 3}, "/choice"),
        ({"items": [5]}, "/items/0"),
        ({"note": 5}, "/note"),
    ],
)
def test_wrong_types(data: dict[str, object], path: str) -> None:
    """WP-1.2 AC6: a wrong type is reported at its path."""
    assert [(i.path, i.code) for i in convert(data)] == [(path, IssueCode.WRONG_TYPE)]


def test_wrong_type_values_print_as_json() -> None:
    """WP-1.2 AC6: values in messages are JSON (double quotes, true/false/null)."""
    messages = {i.path: i.message for i in convert({"items": "x", "note": True})}
    assert messages["/items"].endswith('got string "x"')
    assert messages["/note"].endswith("got boolean true")


def test_other_errors_fall_back_to_invalid_value() -> None:
    """WP-1.2 AC6: errors without a specific mapping keep pydantic's message."""
    (issue,) = convert({"note": "x"})
    assert (issue.path, issue.code) == ("/note", IssueCode.INVALID_VALUE)


# --------------------------------------------------------------------------- values


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        (True, True),
        (3, 3),
        (2**53, 2**53),
        (2**53 + 1, str(2**53 + 1)),
        (2.5, 2.5),
        (float("nan"), "nan"),
        (float("-inf"), "-inf"),
        ("short", "short"),
        ([1, 2.5, "a", None, True], '[1, 2.5, "a", null, true]'),
        ((1.0, 2.0), "[1.0, 2.0]"),
        ({"a": [1]}, '{"a": [1]}'),
    ],
)
def test_summarize_values_as_json(value: object, expected: object) -> None:
    """WP-1.2 AC6: values are JSON scalars; lists and mappings are JSON text."""
    assert summarize_value(value) == expected


def test_summarize_bounds_size() -> None:
    """WP-1.2 AC6: long, huge and nested values are truncated to MAX_VALUE_CHARS safely."""
    long = summarize_value("x" * 10_000)
    assert isinstance(long, str)
    assert len(long) == MAX_VALUE_CHARS == 120
    assert long.endswith("\u2026")
    exact = summarize_value("y" * MAX_VALUE_CHARS)
    assert exact == "y" * MAX_VALUE_CHARS
    huge = summarize_value(10**5000)  # cannot be printed under the default int-to-str limit
    assert huge == "<integer of about 5001 digits>"
    assert summarize_value([10**5000]) == "<list too large to show>"
    deep: object = 1
    for _ in range(10_000):
        deep = [deep]
    nested = summarize_value(deep)
    assert isinstance(nested, str)
    assert len(nested) <= MAX_VALUE_CHARS


def test_issue_fields_always_encode() -> None:
    """WP-1.2: unpaired surrogates in any text field are escaped."""
    issue = Issue(
        "scene", "/a\ud800", IssueCode.REQUIRED, "bad \udfff", "v\ud800", source="s\ud800"
    )
    text = json.dumps(issue.to_dict(), ensure_ascii=False)
    text.encode("utf-8")
    assert "\\ud800" in issue.path


# --------------------------------------------------------------------------- ordering and capping


def test_sorting_is_natural_and_stable() -> None:
    """WP-1.2 AC6: by document, path (numeric indices), errors before warnings, then code."""
    issues = [
        Issue("scene", "/objects/10/id", IssueCode.REQUIRED, "m"),
        Issue("scene", "/objects/2/id", IssueCode.REQUIRED, "m"),
        Issue("run", "/seed", IssueCode.REQUIRED, "m"),
        Issue("scene", "", IssueCode.NOT_A_DOCUMENT, "m"),
        Issue("scene", "/objects/2/id", IssueCode.HIGH_ZENITH, "m", severity=Severity.WARNING),
        Issue("scene", "/objects/2/id", IssueCode.DUPLICATE_ID, "m"),
    ]
    ordered = [(i.document, i.path, str(i.code)) for i in sort_issues(issues)]
    assert ordered == [
        ("run", "/seed", "required"),
        ("scene", "", "not_a_document"),
        ("scene", "/objects/2/id", "duplicate_id"),
        ("scene", "/objects/2/id", "required"),
        ("scene", "/objects/2/id", "high_zenith"),
        ("scene", "/objects/10/id", "required"),
    ]
    assert sort_issues(reversed(issues)) == sort_issues(issues)


def test_cap_issues() -> None:
    """WP-1.2: at most MAX_ISSUES issues; the last says how many more."""
    assert MAX_ISSUES == 1000
    many = [Issue("scene", f"/x/{i}", IssueCode.REQUIRED, "m") for i in range(2500)]
    capped = cap_issues(many)
    assert len(capped) == MAX_ISSUES
    last = capped[-1]
    assert (last.code, last.value, last.severity) == (
        IssueCode.TOO_MANY_ISSUES,
        1501,
        Severity.ERROR,
    )
    assert cap_issues(many[:1000]) == many[:1000]
    warnings = [Issue("s", "", IssueCode.HIGH_ZENITH, "w", severity=Severity.WARNING)] * 3
    assert cap_issues(warnings, limit=2)[-1].severity is Severity.WARNING


def test_issue_to_dict_and_str() -> None:
    """WP-1.2 AC6: issues serialise to JSON with a fixed key order."""
    issue = Issue("scene", "/a", IssueCode.REQUIRED, "is required", None, 3, source="x.yaml")
    assert list(issue.to_dict()) == [
        "document",
        "source",
        "path",
        "line",
        "severity",
        "code",
        "message",
        "value",
    ]
    assert issue.to_dict()["severity"] == "error"
    assert str(Issue("run", "", IssueCode.TOO_DEEP, "deep")) == "run:/: error: deep [too_deep]"


@pytest.mark.parametrize(
    ("name", "unit"),
    [
        ("solar_zenith_deg", "degrees"),
        ("center_nm", "nm"),
        ("altitude_m", "m"),
        ("focal_length_mm", "mm"),
        ("pixel_pitch_um", "µm"),
        ("integration_time_s", "s"),
        ("water_vapour_cm", "cm"),
        ("ozone_du", "DU"),
        ("surface_pressure_hpa", "hPa"),
        ("earth_sun_distance_au", "AU"),
        ("full_well_electrons", "electrons"),
        ("dark_current_electrons_per_s", "electrons/s"),
        ("gain_electrons_per_dn", "electrons/DN"),
        ("aod_550nm", ""),
        ("value", ""),
        (None, ""),
    ],
)
def test_units_from_field_names(name: str | None, unit: str) -> None:
    """WP-1.2 AC1, AC6: messages derive units from the field-name suffix convention."""
    assert unit_of(name) == unit
