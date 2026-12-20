"""Issue conversion: JSON pointers, codes, messages, values and ordering (WP-1.2 AC6)."""

import json
from typing import Annotated, Literal

import pytest
from pydantic import Field, Strict, ValidationError, field_validator

from orss.services.specs.base import FiniteFloat, SpecModel
from orss.services.specs.codes import IssueCode
from orss.services.specs.issues import (
    MAX_VALUE_CHARS,
    Issue,
    issues_from_validation_error,
    json_pointer,
    sort_issues,
    summarize_value,
    unit_of,
)


class Leaf(SpecModel):
    type: Literal["leaf"]
    weight_kg: FiniteFloat = Field(default=1.0, gt=0)


class Other(SpecModel):
    type: Literal["other"]


class Root(SpecModel):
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
    assert issue.path == "/choice/weight_kg"


def test_paths_through_lists_and_dicts() -> None:
    """WP-1.2 AC6: list indices and mapping keys appear in the pointer."""
    issues = convert(
        {
            "items": [{"type": "leaf"}, {"type": "leaf", "weight_kg": 0}],
            "table": {"a/b~c": {"type": "x"}},
        }
    )
    assert [i.path for i in issues] == ["/items/1/weight_kg", "/table/a~1b~0c/type"]


def test_json_pointer_escaping() -> None:
    """WP-1.2 AC6: RFC 6901 escaping of '~' and '/'; the root is the empty string."""
    assert json_pointer([]) == ""
    assert json_pointer(["a", 0, "b/c", "d~e"]) == "/a/0/b~1c/d~0e"


def test_unknown_field_names_valid_fields() -> None:
    """WP-1.2 AC6: an unknown field lists the valid fields of its model, with a suggestion."""
    (issue,) = convert({"choice": {"type": "leaf", "weight": 2}})
    assert (issue.path, issue.code) == ("/choice/weight", IssueCode.UNKNOWN_FIELD)
    assert (
        issue.message == "'weight' is not a field here; valid fields are type, weight_kg; "
        "did you mean 'weight_kg'?"
    )
    assert issue.value == 2
    (issue,) = convert({"zzz": 1})
    assert "did you mean" not in issue.message


def test_wrong_types_say_what_is_expected() -> None:
    """WP-1.2 AC6: a wrong type names the expected type and what was given."""
    messages = {
        i.path: i.message for i in convert({"items": "x", "flag": "yes", "table": [1], "choice": 3})
    }
    assert messages["/items"] == "must be a list; got string 'x'"
    assert messages["/flag"] == "must be true or false; got string 'yes'"
    assert messages["/table"] == "must be a mapping of ids to entries; got a list of 1 items"
    assert messages["/choice"] == "must be a mapping with a 'type' field; got integer 3"
    (issue,) = convert({"items": [5]})
    assert issue.message == "must be a mapping with fields type, weight_kg; got integer 5"
    (issue,) = convert({"note": None})
    assert issue.message == "must be a string; got null"


def test_other_errors_fall_back_to_invalid_value() -> None:
    """WP-1.2 AC6: errors without a specific mapping keep pydantic's message."""
    (issue,) = convert({"note": "x"})
    assert (issue.path, issue.code) == ("/note", IssueCode.INVALID_VALUE)
    assert "x is not allowed" in issue.message


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        (True, True),
        (3, 3),
        (2**53, 2**53),
        (2.5, 2.5),
        (float("nan"), "nan"),
        (float("-inf"), "-inf"),
        ("short", "short"),
    ],
)
def test_summarize_scalars(value: object, expected: object) -> None:
    """WP-1.2 AC6: values are JSON scalars; non-finite floats become strings."""
    assert summarize_value(value) == expected


def test_summarize_bounds_size() -> None:
    """WP-1.2 AC6: long and nested values are truncated safely."""
    long = summarize_value("x" * 10_000)
    assert isinstance(long, str)
    assert len(long) == MAX_VALUE_CHARS
    big = summarize_value(10**200)
    assert isinstance(big, str)
    assert len(big) <= MAX_VALUE_CHARS
    deep: object = 1
    for _ in range(10_000):
        deep = [deep]
    nested = summarize_value(deep)
    assert isinstance(nested, str)
    assert len(nested) <= MAX_VALUE_CHARS
    assert isinstance(summarize_value({"a": list(range(1000))}), str)
    json.dumps([summarize_value(v) for v in (deep, 10**200, float("nan"))])


def test_sorting_is_natural_and_stable() -> None:
    """WP-1.2 AC6: issues sort by document, then path with numeric indices, then code."""
    issues = [
        Issue("scene", "/objects/10/id", IssueCode.REQUIRED, "m"),
        Issue("scene", "/objects/2/id", IssueCode.REQUIRED, "m"),
        Issue("run", "/seed", IssueCode.REQUIRED, "m"),
        Issue("scene", "", IssueCode.NOT_A_DOCUMENT, "m"),
        Issue("scene", "/objects/2/id", IssueCode.DUPLICATE_ID, "m"),
    ]
    ordered = [(i.document, i.path, str(i.code)) for i in sort_issues(issues)]
    assert ordered == [
        ("run", "/seed", "required"),
        ("scene", "", "not_a_document"),
        ("scene", "/objects/2/id", "duplicate_id"),
        ("scene", "/objects/2/id", "required"),
        ("scene", "/objects/10/id", "required"),
    ]
    assert sort_issues(reversed(issues)) == sort_issues(issues)


def test_issue_to_dict() -> None:
    """WP-1.2 AC6: issues serialise to JSON with a fixed key order."""
    issue = Issue("scene", "/a", IssueCode.REQUIRED, "is required", None, 3)
    assert json.dumps(issue.to_dict()) == (
        '{"document": "scene", "path": "/a", "code": "required", "message": "is required", '
        '"value": null, "line": 3}'
    )
    assert str(Issue("run", "", IssueCode.TOO_DEEP, "deep")) == "run:/: deep [too_deep]"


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
        ("full_well_electrons", "electrons"),
        ("dark_current_electrons_per_s", "electrons/s"),
        ("gain_electrons_per_dn", "electrons/DN"),
        ("aod_550nm", ""),
        ("reflectance", ""),
        (None, ""),
    ],
)
def test_units_from_field_names(name: str | None, unit: str) -> None:
    """WP-1.2 AC1, AC6: messages derive units from the field-name suffix convention."""
    assert unit_of(name) == unit
