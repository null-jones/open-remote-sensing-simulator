"""Shared spec types and rules: strict scalars, ids, paths, spectrum ids, text, timestamps (WP-1.2).

Each type is exercised through a small throwaway model and the same issue conversion the real
documents use, so the assertions are on the stable ``path`` and ``code``.
"""

from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import Field, ValidationError

from orss.specs.base import (
    Description,
    FiniteFloat,
    Id,
    Name,
    Problem,
    RelativePath,
    SchemaVersion,
    SpecModel,
    SpectrumId,
    StrictInt,
    UtcTimestamp,
    field_title,
    range_problems,
    safe_count,
    suffix_extension,
)
from orss.specs.codes import IssueCode
from orss.specs.issues import Issue, issues_from_validation_error


class Block(SpecModel):
    """A nested optional block with defaults."""

    level: FiniteFloat = 1.0


class Sample(SpecModel):
    """Every shared type in one model; all fields optional so each test sets one."""

    ident: Id | None = None
    path: RelativePath | None = None
    name: Name | None = None
    text: Description | None = None
    spectrum: SpectrumId | None = None
    when: UtcTimestamp | None = None
    number: FiniteFloat | None = Field(default=None, ge=0, le=90)
    count: StrictInt | None = None
    version: SchemaVersion | None = None
    block: Block = Block()


def issues(**fields: object) -> list[Issue]:
    with pytest.raises(ValidationError) as caught:
        Sample.model_validate(fields)
    return issues_from_validation_error(caught.value, Sample, "test")


def problems(**fields: object) -> list[tuple[str, IssueCode]]:
    return [(i.path, i.code) for i in issues(**fields)]


# --------------------------------------------------------------------------- model base


def test_models_are_frozen() -> None:
    """WP-1.2 AC1: spec models are immutable."""
    sample = Sample(ident="a")
    with pytest.raises(ValidationError):
        sample.ident = "b"  # type: ignore[misc]


def test_unknown_field_rejected_with_suggestion() -> None:
    """WP-1.2 AC1: extra="forbid" rejects fields the model does not define."""
    (issue,) = issues(idnet="a")
    assert (issue.path, issue.code) == ("/idnet", IssueCode.UNKNOWN_FIELD)
    assert "did you mean 'ident'?" in issue.message


def test_null_block_means_default() -> None:
    """WP-1.2: an optional block given as null takes its default."""
    assert Sample.model_validate({"block": None}).block == Block()
    # A field whose default is null stays null.
    assert Sample.model_validate({"ident": None}).ident is None


# --------------------------------------------------------------------------- strict scalars


@pytest.mark.parametrize(
    ("value", "code"),
    [
        ("1.5", IssueCode.WRONG_TYPE),
        (True, IssueCode.WRONG_TYPE),
        (float("nan"), IssueCode.NOT_FINITE),
        (float("inf"), IssueCode.NOT_FINITE),
        (float("-inf"), IssueCode.NOT_FINITE),
        (-0.1, IssueCode.OUT_OF_RANGE),
        (90.000001, IssueCode.OUT_OF_RANGE),
        (1e308, IssueCode.OUT_OF_RANGE),
    ],
)
def test_finite_float_is_strict(value: object, code: IssueCode) -> None:
    """WP-1.2 AC1, AC6: numbers are not strings or booleans, and NaN and infinity are rejected."""
    assert problems(number=value) == [("/number", code)]


def test_float_bounds_are_inclusive_and_ints_are_accepted() -> None:
    """WP-1.2 AC6: bounds ge/le include the end points; an integer is a valid float."""
    assert Sample(number=0).number == 0.0
    assert Sample(number=90).number == 90.0
    assert isinstance(Sample(number=45).number, float)


def test_range_message_is_the_contract() -> None:
    """WP-1.2 AC6: an out-of-range message states both bounds and the value."""
    (issue,) = issues(number=123.0)
    assert issue.message == "must be between 0 and 90; got 123.0"
    assert issue.value == 123.0


@pytest.mark.parametrize("value", [3.0, True, "3", 3.5])
def test_strict_int_rejects_non_integers(value: object) -> None:
    """WP-1.2 AC1: integers are never coerced from floats, booleans or strings."""
    assert problems(count=value) == [("/count", IssueCode.WRONG_TYPE)]


@pytest.mark.parametrize(
    ("value", "code"),
    [
        (False, IssueCode.WRONG_TYPE),
        (0.0, IssueCode.WRONG_TYPE),
        ("0", IssueCode.WRONG_TYPE),
        (1, IssueCode.UNSUPPORTED_VERSION),
        (-1, IssueCode.UNSUPPORTED_VERSION),
    ],
)
def test_schema_version_is_a_strict_supported_integer(value: object, code: IssueCode) -> None:
    """WP-1.2 AC1: schema_version is the integer 0; other integers are unsupported_version."""
    assert Sample(version=0).version == 0
    assert problems(version=value) == [("/version", code)]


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
        "gr\u0430ss",
        "\ufb01ne",
        "caf\u00e9",
        "a\x00",
    ],
)
def test_invalid_ids(value: str) -> None:
    """WP-1.2: anything else, including Unicode look-alikes, is an invalid_id."""
    assert problems(ident=value) == [("/ident", IssueCode.INVALID_ID)]


def test_id_message_names_the_reason() -> None:
    """WP-1.2 AC6: the id message states the rule and the reason."""
    assert "does not start with a lowercase letter" in issues(ident="Grass")[0].message
    assert "contains '\u0430'" in issues(ident="gr\u0430ss")[0].message
    assert "70 characters" in issues(ident="a" * 70)[0].message
    assert "is empty" in issues(ident="")[0].message


# --------------------------------------------------------------------------- spectrum ids


@pytest.mark.parametrize(
    "value", ["usgs_splib07:grass_dry", "ecostress:veg/tree-1.2", "a:B", "x" + "y" * 60 + ":z"]
)
def test_valid_spectrum_ids(value: str) -> None:
    """WP-1.2 AC2: spectral-library ids are 'collection:local_id'."""
    assert Sample(spectrum=value).spectrum == value


@pytest.mark.parametrize(
    "value",
    [
        "",
        "nocolon",
        ":x",
        "Usgs:x",
        "usgs:",
        "usgs:a/../../etc/passwd",
        "usgs:..",
        "http://evil/x",
        "usgs://x",
        "usgs:a//b",
        "usgs:a/",
        "usgs:with space",
        "usgs:dot.",
        "usgs:caf\u00e9",
        "usgs:a:b",
        "usgs:con",
        "usgs:" + "x" * 300,
    ],
)
def test_invalid_spectrum_ids(value: str) -> None:
    """WP-1.2 AC2: no traversal, no URL, conservative characters, bounded length."""
    assert problems(spectrum=value) == [("/spectrum", IssueCode.INVALID_SPECTRUM_ID)]


# --------------------------------------------------------------------------- paths


@pytest.mark.parametrize(
    "value", ["car.obj", "meshes/car.obj", "a/b/c/d.ply", "_x/y-1.GLB", "x" * 255, "console.obj"]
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
        ("..", IssueCode.PATH_TRAVERSAL),
        ("a\\x.obj", IssueCode.INVALID_PATH),
        ("a\x00.obj", IssueCode.INVALID_PATH),
        ("a\n.obj", IssueCode.INVALID_PATH),
        ("a\u202e.obj", IssueCode.INVALID_PATH),
        ("a\u200b.obj", IssueCode.INVALID_PATH),
        ("", IssueCode.INVALID_PATH),
        ("./x.obj", IssueCode.INVALID_PATH),
        ("a//x.obj", IssueCode.INVALID_PATH),
        ("a/", IssueCode.INVALID_PATH),
        (".hidden/x.obj", IssueCode.INVALID_PATH),
        ("a b.obj", IssueCode.INVALID_PATH),
        ("me\u0161h.obj", IssueCode.INVALID_PATH),
        ("x.obj.", IssueCode.INVALID_PATH),
        ("dir./x.obj", IssueCode.INVALID_PATH),
        ("CON", IssueCode.INVALID_PATH),
        ("nul.yaml", IssueCode.INVALID_PATH),
        ("a/com1.obj", IssueCode.INVALID_PATH),
        ("Lpt9.ply", IssueCode.INVALID_PATH),
        ("com0", IssueCode.INVALID_PATH),
        ("a/COM0.obj", IssueCode.INVALID_PATH),
        ("lpt0.txt", IssueCode.INVALID_PATH),
        ("x" * 256, IssueCode.INVALID_PATH),
        ("a/" * 512 + "b", IssueCode.INVALID_PATH),
    ],
)
def test_unsafe_paths_rejected(value: str, code: IssueCode) -> None:
    """WP-1.2: absolute paths, URLs, '..', backslashes, NUL and non-portable names are rejected."""
    assert problems(path=value) == [("/path", code)]


def test_path_length_limit_is_exact() -> None:
    """WP-1.2: 1024 characters are accepted, 1025 are not."""
    ok = ("a" * 200 + "/") * 4 + "b" * 220  # 1024 characters
    assert len(ok) == 1024
    assert Sample(path=ok).path == ok
    assert problems(path=ok + "c") == [("/path", IssueCode.INVALID_PATH)]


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
    assert Sample(name="Champ de bl\u00e9 \u2014 \u5c71").name == "Champ de bl\u00e9 \u2014 \u5c71"
    assert Sample(text="line one\nline two\tend").text == "line one\nline two\tend"


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("name", "", IssueCode.INVALID_TEXT),
        ("name", "   ", IssueCode.INVALID_TEXT),
        ("text", " \n\t", IssueCode.INVALID_TEXT),
        ("name", "two\nlines", IssueCode.INVALID_TEXT),
        ("name", "bell\x07", IssueCode.INVALID_TEXT),
        ("name", "evil\u202ename", IssueCode.INVALID_TEXT),
        ("name", "zero\u200bwidth", IssueCode.INVALID_TEXT),
        ("name", "joined\u2060word", IssueCode.INVALID_TEXT),
        ("name", "line\u2028sep", IssueCode.INVALID_TEXT),
        ("text", "para\u2029sep", IssueCode.INVALID_TEXT),
        ("name", "\ufeffbom", IssueCode.INVALID_TEXT),
        ("name", "non\ufdd0char", IssueCode.INVALID_TEXT),
        ("name", "non\uffffchar", IssueCode.INVALID_TEXT),
        ("name", "private\ue000use", IssueCode.INVALID_TEXT),
        # WP-1.2b: names with nothing to see (fillers, braille blank, a lone combining mark)
        ("name", "\u3164", IssueCode.INVALID_TEXT),
        ("name", "\u2800", IssueCode.INVALID_TEXT),
        ("name", "\u115f\u1160", IssueCode.INVALID_TEXT),
        ("name", "\uffa0", IssueCode.INVALID_TEXT),
        ("name", "\u0301", IssueCode.INVALID_TEXT),
        ("name", "\u0301\u0302\u20dd", IssueCode.INVALID_TEXT),
        ("name", " \u3164 \u2800\u00a0", IssueCode.INVALID_TEXT),
        ("text", "\n\u3164\t", IssueCode.INVALID_TEXT),
        ("name", "x" * 201, IssueCode.WRONG_LENGTH),
        ("text", "nul\x00", IssueCode.INVALID_TEXT),
        ("text", "x" * 4001, IssueCode.WRONG_LENGTH),
        ("name", 5, IssueCode.WRONG_TYPE),
    ],
)
def test_text_rule(field: str, value: object, code: IssueCode) -> None:
    """WP-1.2: blank text and control, format, separator, private and unassigned characters fail."""
    assert problems(**{field: value}) == [(f"/{field}", code)]


@pytest.mark.parametrize(
    "value", ["a", "e\u0301", "\u3164x", "\u2800a\u2800", "\u00e9", "\u0301a", "\u4e2d\u6587", "1"]
)
def test_names_with_a_visible_character_are_accepted(value: str) -> None:
    """WP-1.2b: one visible character is enough, with or without fillers and combining marks."""
    assert Sample(name=value).name == value


# --------------------------------------------------------------------------- timestamps


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2024-06-21T10:30:00Z", datetime(2024, 6, 21, 10, 30, tzinfo=UTC)),
        ("2024-06-21T10:30:00+00:00", datetime(2024, 6, 21, 10, 30, tzinfo=UTC)),
        ("2024-06-21T10:30:00.123456Z", datetime(2024, 6, 21, 10, 30, 0, 123456, tzinfo=UTC)),
    ],
)
def test_utc_timestamps(text: str, expected: datetime) -> None:
    """WP-1.2 AC2: UTC times are ISO 8601 ending in Z or +00:00, up to 6 fractional digits."""
    assert Sample(when=text).when == expected


@pytest.mark.parametrize(
    "value",
    [
        "2024-06-21T10:30:00",
        "2024-06-21T10:30:00+02:00",
        "2024-06-21 10:30:00Z",
        "2024-06-21T10:30Z",
        "2024-06-21T10:30:00.1234567Z",
        "2024-02-30T10:30:00Z",
        "2024-06-21T25:00:00Z",
        1718965800,
        1718965800.0,
        True,
        datetime(2024, 6, 21, 10, 30),
        datetime(2024, 6, 21, 10, 30, tzinfo=timezone(timedelta(hours=2))),
    ],
)
def test_invalid_timestamps(value: object) -> None:
    """WP-1.2 AC2: local times, other offsets, 7 fractional digits and numbers are rejected."""
    assert problems(when=value) == [("/when", IssueCode.INVALID_TIMESTAMP)]


def test_timestamp_serialises_as_utc_z() -> None:
    """WP-1.2 AC7: a timestamp is written back in one canonical UTC form."""
    sample = Sample(when=datetime(2024, 6, 21, 10, 30, tzinfo=UTC))
    assert sample.model_dump(mode="json")["when"] == "2024-06-21T10:30:00Z"
    fraction = Sample(when="2024-06-21T10:30:00.123400+00:00")
    assert fraction.model_dump(mode="json")["when"] == "2024-06-21T10:30:00.1234Z"


# --------------------------------------------------------------------------- helpers


@pytest.mark.parametrize(
    ("name", "title"),
    [
        ("solar_zenith_deg", "Solar zenith (degrees)"),
        ("fwhm_nm", "FWHM (nm)"),
        ("gsd_m", "GSD (m)"),
        ("brdf", "BRDF"),
        ("aod_550nm", "AOD at 550 nm"),
        ("spectrum_ids", "Spectrum IDs"),
        ("time_utc", "Time UTC"),
        ("earth_sun_distance_au", "Earth sun distance (AU)"),
        ("values", "Values"),
    ],
)
def test_field_titles(name: str, title: str) -> None:
    """WP-1.2 AC8: form labels are readable, with units and acronyms."""
    assert field_title(name) == title


def test_safe_count() -> None:
    """WP-1.2: counts from user ratios never overflow."""
    assert safe_count(3.7, 10) == 3
    assert safe_count(10.99, 10) == 10
    assert safe_count(11.0, 10) == 11
    assert safe_count(float("inf"), 10) == 11
    assert safe_count(float("nan"), 10) == 11
    assert safe_count(1e300, 10) == 11


def test_range_problems() -> None:
    """WP-1.2: shared range rule (start < stop, whole steps, bounded count)."""
    assert range_problems(400, 411.2, 0.1, 1000, "bands") == []  # 111.99999999999989 steps
    (problem,) = range_problems(400, 400.05, 0.1, 1000, "bands")
    assert (problem.path, problem.code) == (("stop_nm",), IssueCode.INVALID_RANGE)
    (problem,) = range_problems(400, 2500, 5e-324, 1000, "bands")
    assert (problem.path, problem.code) == (("step_nm",), IssueCode.TOO_MANY)
    (problem,) = range_problems(500, 400, 1, 1000, "bands")
    assert problem.code == IssueCode.INVALID_RANGE


def test_problem_render_related() -> None:
    """WP-1.2: a problem's related location is rendered as a full pointer."""
    problem = Problem(("b",), IssueCode.DUPLICATE_ID, "first at {related}", related=("a/x", 0))
    assert problem.render(("root",)) == "first at /root/a~1x/0"
    assert Problem(("b",), IssueCode.REQUIRED, "plain").render() == "plain"


def test_reference_count_limit() -> None:
    """WP-1.2: metadata holds at most 50 references."""
    from orss.specs.base import Metadata

    assert len(Metadata(references=["r"] * 50).references) == 50
    with pytest.raises(ValidationError) as caught:
        Metadata.model_validate({"references": ["r"] * 51})
    (issue,) = issues_from_validation_error(caught.value, Metadata, "test")
    assert (issue.path, issue.code) == ("/references", IssueCode.WRONG_LENGTH)
