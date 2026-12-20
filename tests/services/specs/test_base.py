"""Shared spec types and rules: strict scalars, ids, paths, text, vectors, timestamps (WP-1.2).

Each type is exercised through a small throwaway model and the same issue conversion the real
documents use, so the assertions are on the stable ``path`` and ``code``.
"""

from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import Field, ValidationError

from orss.services.specs.base import (
    Description,
    FiniteFloat,
    Id,
    Name,
    RelativePath,
    SchemaVersion0,
    SpecModel,
    SpectrumId,
    StrictInt,
    UtcTimestamp,
    Vec3,
    check_unique,
    suffix_extension,
)
from orss.services.specs.codes import IssueCode
from orss.services.specs.issues import Issue, issues_from_validation_error


class Sample(SpecModel):
    """Every shared type in one model; all fields optional so each test sets one."""

    ident: Id | None = None
    path: RelativePath | None = None
    name: Name | None = None
    text: Description | None = None
    spectrum: SpectrumId | None = None
    when: UtcTimestamp | None = None
    vec: Vec3 | None = None
    number: FiniteFloat | None = Field(default=None, ge=0, le=90)
    count: StrictInt | None = None
    version: SchemaVersion0 | None = None


def problems(**fields: object) -> list[tuple[str, IssueCode]]:
    with pytest.raises(ValidationError) as caught:
        Sample.model_validate(fields)
    return [(i.path, i.code) for i in issues_from_validation_error(caught.value, Sample, "test")]


def issues(**fields: object) -> list[Issue]:
    with pytest.raises(ValidationError) as caught:
        Sample.model_validate(fields)
    return issues_from_validation_error(caught.value, Sample, "test")


# --------------------------------------------------------------------------- model base


def test_models_are_frozen() -> None:
    """WP-1.2 AC1: spec models are immutable."""
    sample = Sample(ident="a")
    with pytest.raises(ValidationError):
        sample.ident = "b"  # type: ignore[misc]


def test_unknown_field_rejected() -> None:
    """WP-1.2 AC1: extra="forbid" rejects fields the model does not define."""
    assert problems(idnet="a") == [("/idnet", IssueCode.UNKNOWN_FIELD)]
    (issue,) = issues(idnet="a")
    assert "did you mean 'ident'?" in issue.message


# --------------------------------------------------------------------------- strict scalars


@pytest.mark.parametrize(
    ("value", "code"),
    [
        ("1.5", IssueCode.WRONG_TYPE),
        (True, IssueCode.WRONG_TYPE),
        (None, None),
        (float("nan"), IssueCode.NOT_FINITE),
        (float("inf"), IssueCode.NOT_FINITE),
        (float("-inf"), IssueCode.NOT_FINITE),
        (-0.1, IssueCode.OUT_OF_RANGE),
        (90.000001, IssueCode.OUT_OF_RANGE),
        (1e308, IssueCode.OUT_OF_RANGE),
    ],
)
def test_finite_float_is_strict(value: object, code: IssueCode | None) -> None:
    """WP-1.2 AC1, AC6: numbers are not strings or booleans, and NaN and infinity are rejected."""
    if code is None:
        assert Sample.model_validate({"number": value}).number is None
    else:
        assert problems(number=value) == [("/number", code)]


def test_float_bounds_are_inclusive_and_ints_are_accepted() -> None:
    """WP-1.2 AC6: bounds ge/le include the end points; an integer is a valid float."""
    assert Sample(number=0).number == 0.0
    assert Sample(number=90).number == 90.0
    assert isinstance(Sample(number=45).number, float)


def test_range_message_states_both_bounds_and_the_value() -> None:
    """WP-1.2 AC6: an out-of-range message says what is valid and what was given."""
    (issue,) = issues(number=123.0)
    assert issue.message == "must be between 0 and 90; got 123.0"
    assert issue.value == 123.0


@pytest.mark.parametrize("value", [3.0, True, "3", 3.5])
def test_strict_int_rejects_non_integers(value: object) -> None:
    """WP-1.2 AC1: integers are never coerced from floats, booleans or strings."""
    assert problems(count=value) == [("/count", IssueCode.WRONG_TYPE)]


def test_schema_version_rejects_false_and_other_versions() -> None:
    """WP-1.2 AC1: schema_version 0 is not satisfied by false (which equals 0 in Python) or 1."""
    assert Sample(version=0).version == 0
    assert problems(version=False) == [("/version", IssueCode.WRONG_TYPE)]
    assert problems(version=1) == [("/version", IssueCode.INVALID_CHOICE)]
    assert problems(version="0") == [("/version", IssueCode.INVALID_CHOICE)]


# --------------------------------------------------------------------------- ids


@pytest.mark.parametrize("value", ["a", "grass", "b8a", "car_1", "red-paint", "a" * 64])
def test_valid_ids(value: str) -> None:
    """WP-1.2: the id rule accepts lowercase ASCII letters, digits, '_' and '-' from a letter."""
    assert Sample(ident=value).ident == value


@pytest.mark.parametrize(
    "value",
    [
        "",
        "a" * 65,
        "Grass",
        "1band",
        "_x",
        "-x",
        "car 1",
        "car.1",
        "car/1",
        "gr\u0430ss",  # Cyrillic a: looks like "grass"
        "ﬁne",  # ligature
        "caf\u00e9",
        "a\x00",
        "a\n",
    ],
)
def test_invalid_ids(value: str) -> None:
    """WP-1.2: anything else, including Unicode look-alikes, is an invalid_id."""
    assert problems(ident=value) == [("/ident", IssueCode.INVALID_ID)]


def test_id_message_explains_the_rule() -> None:
    """WP-1.2 AC6: the id message states the rule and the reason."""
    (issue,) = issues(ident="Grass")
    assert "lowercase letters" in issue.message
    assert "does not start with a lowercase letter" in issue.message
    (issue,) = issues(ident="gr\u0430ss")
    assert "contains '\u0430'" in issue.message
    (issue,) = issues(ident="a" * 70)
    assert "70 characters" in issue.message
    (issue,) = issues(ident="")
    assert "is empty" in issue.message


def test_id_must_be_a_string() -> None:
    """WP-1.2: ids are strings, never numbers."""
    assert problems(ident=12) == [("/ident", IssueCode.WRONG_TYPE)]


# --------------------------------------------------------------------------- spectrum ids


@pytest.mark.parametrize("value", ["usgs_splib07:grass_dry", "ecostress:veg/1.2", "A1"])
def test_valid_spectrum_ids(value: str) -> None:
    """WP-1.2 AC2: spectral-library ids are opaque printable ASCII tokens."""
    assert Sample(spectrum=value).spectrum == value


@pytest.mark.parametrize("value", ["", ":x", "with space", "x" * 257, "caf\u00e9:x", "a\tb"])
def test_invalid_spectrum_ids(value: str) -> None:
    """WP-1.2 AC2: empty, spaced, non-ASCII or overlong library ids are rejected."""
    assert problems(spectrum=value) == [("/spectrum", IssueCode.INVALID_SPECTRUM_ID)]


# --------------------------------------------------------------------------- paths


@pytest.mark.parametrize(
    "value", ["car.obj", "meshes/car.obj", "a/b/c/d.ply", "_x/y-1.GLB", "x" * 255]
)
def test_valid_relative_paths(value: str) -> None:
    """WP-1.2: relative POSIX paths of portable characters are accepted."""
    assert Sample(path=value).path == value


@pytest.mark.parametrize(
    ("value", "code"),
    [
        ("/etc/passwd", IssueCode.ABSOLUTE_PATH),
        ("~/x.obj", IssueCode.ABSOLUTE_PATH),
        ("C:/x.obj", IssueCode.ABSOLUTE_PATH),
        ("c:x.obj", IssueCode.ABSOLUTE_PATH),
        ("https://example.com/x.obj", IssueCode.URL_NOT_ALLOWED),
        ("file:x.obj", IssueCode.URL_NOT_ALLOWED),
        ("s3://bucket/x.obj", IssueCode.URL_NOT_ALLOWED),
        ("../x.obj", IssueCode.PATH_TRAVERSAL),
        ("a/../../x.obj", IssueCode.PATH_TRAVERSAL),
        ("a/..", IssueCode.PATH_TRAVERSAL),
        ("..", IssueCode.PATH_TRAVERSAL),
        ("a\\x.obj", IssueCode.INVALID_PATH),
        ("..\\x.obj", IssueCode.INVALID_PATH),
        ("a\x00.obj", IssueCode.INVALID_PATH),
        ("a\n.obj", IssueCode.INVALID_PATH),
        ("a\u202e.obj", IssueCode.INVALID_PATH),
        ("", IssueCode.INVALID_PATH),
        ("./x.obj", IssueCode.INVALID_PATH),
        ("a//x.obj", IssueCode.INVALID_PATH),
        ("a/", IssueCode.INVALID_PATH),
        (".hidden/x.obj", IssueCode.INVALID_PATH),
        ("a b.obj", IssueCode.INVALID_PATH),
        ("me\u0161h.obj", IssueCode.INVALID_PATH),
        ("x" * 256, IssueCode.INVALID_PATH),
        ("a/" * 600, IssueCode.INVALID_PATH),
    ],
)
def test_unsafe_paths_rejected(value: str, code: IssueCode) -> None:
    """WP-1.2: absolute paths, URLs, '..', backslashes, NUL and non-portable names are rejected."""
    assert problems(path=value) == [("/path", code)]


def test_path_message_says_what_is_valid() -> None:
    """WP-1.2 AC6: path messages give a valid example and the reason."""
    (issue,) = issues(path="../x.obj")
    assert "relative POSIX path such as 'meshes/car.obj'" in issue.message
    assert "'..'" in issue.message


@pytest.mark.parametrize(
    ("path", "suffix"),
    [("a/b.OBJ", ".obj"), ("a.b/c", ""), ("x.tar.gz", ".gz"), ("noext", ""), ("a/.x", "")],
)
def test_suffix_extension(path: str, suffix: str) -> None:
    """Helper: lowercase extension of the last path component."""
    assert suffix_extension(path) == suffix


# --------------------------------------------------------------------------- free text


def test_text_accepts_unicode_and_newlines_where_allowed() -> None:
    """WP-1.2: names and descriptions may be any language; descriptions may span lines."""
    assert Sample(name="Champ de bl\u00e9 \u2014 \u5c71").name is not None
    assert Sample(text="line one\nline two\tend").text == "line one\nline two\tend"


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("name", "two\nlines", IssueCode.INVALID_TEXT),
        ("name", "bell\x07", IssueCode.INVALID_TEXT),
        ("name", "evil\u202ename", IssueCode.INVALID_TEXT),
        ("name", "x" * 201, IssueCode.WRONG_LENGTH),
        ("text", "nul\x00", IssueCode.INVALID_TEXT),
        ("text", "rtl\u2067", IssueCode.INVALID_TEXT),
        ("text", "x" * 4001, IssueCode.WRONG_LENGTH),
        ("name", 5, IssueCode.WRONG_TYPE),
    ],
)
def test_text_rejects_control_and_bidi_characters(
    field: str, value: object, code: IssueCode
) -> None:
    """WP-1.2: control and bidirectional-override characters, and overlong text, are rejected."""
    assert problems(**{field: value}) == [(f"/{field}", code)]


# --------------------------------------------------------------------------- vectors


def test_vec3_requires_exactly_three_numbers() -> None:
    """WP-1.2 AC6: a vector of the wrong length says how many items it needs."""
    assert Sample(vec=[1, 2, 3]).vec == (1.0, 2.0, 3.0)
    for bad in ([1, 2], [1, 2, 3, 4], []):
        assert problems(vec=bad) == [("/vec", IssueCode.WRONG_LENGTH)]
    (issue,) = issues(vec=[1, 2])
    assert issue.message == "must be a list of exactly 3 numbers [x, y, z]; got 2 items"
    assert problems(vec=[1, "2", 3]) == [("/vec/1", IssueCode.WRONG_TYPE)]
    assert problems(vec=[1, float("nan"), 3]) == [("/vec/1", IssueCode.NOT_FINITE)]
    assert problems(vec="xyz") == [("/vec", IssueCode.WRONG_TYPE)]


# --------------------------------------------------------------------------- timestamps


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2024-06-21T10:30:00Z", datetime(2024, 6, 21, 10, 30, tzinfo=UTC)),
        ("2024-06-21T10:30:00+00:00", datetime(2024, 6, 21, 10, 30, tzinfo=UTC)),
        ("2024-06-21T10:30:00.25Z", datetime(2024, 6, 21, 10, 30, 0, 250000, tzinfo=UTC)),
    ],
)
def test_utc_timestamps(text: str, expected: datetime) -> None:
    """WP-1.2 AC2: UTC times are ISO 8601 ending in Z or +00:00."""
    assert Sample(when=text).when == expected


@pytest.mark.parametrize(
    "value",
    [
        "2024-06-21T10:30:00",
        "2024-06-21T10:30:00+02:00",
        "2024-06-21 10:30:00Z",
        "2024-06-21T10:30Z",
        "2024-02-30T10:30:00Z",
        "2024-06-21T25:00:00Z",
        "21/06/2024",
        1718965800,
        1718965800.0,
        True,
        datetime(2024, 6, 21, 10, 30),
        datetime(2024, 6, 21, 10, 30, tzinfo=timezone(timedelta(hours=2))),
    ],
)
def test_invalid_timestamps(value: object) -> None:
    """WP-1.2 AC2: local times, other offsets, numbers and impossible dates are rejected."""
    assert problems(when=value) == [("/when", IssueCode.INVALID_TIMESTAMP)]


def test_timestamp_serialises_as_utc_z() -> None:
    """WP-1.2 AC7: a timestamp is written back in one canonical UTC form."""
    sample = Sample(when=datetime(2024, 6, 21, 10, 30, tzinfo=UTC))
    assert sample.model_dump(mode="json")["when"] == "2024-06-21T10:30:00Z"
    fraction = Sample(when="2024-06-21T10:30:00.123400+00:00")
    assert fraction.model_dump(mode="json")["when"] == "2024-06-21T10:30:00.1234Z"


# --------------------------------------------------------------------------- helpers


def test_check_unique() -> None:
    """Helper: uniqueness of hashable values."""
    assert check_unique([1, 2, 3])
    assert not check_unique(["a", "b", "a"])
