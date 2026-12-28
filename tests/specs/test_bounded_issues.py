"""WP-1.2b: every issue is bounded where it is created; work stops once the list is full."""

import json
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

from orss.scene.spec.models import SceneSpec
from orss.specs import issues as issues_module
from orss.specs.base import (
    MAX_LISTED_NAMES,
    MAX_NAME_CHARS,
    MAX_SEGMENT_CHARS,
    Metadata,
    name_listing,
    pointer_of,
    shorten_name,
)
from orss.specs.codes import IssueCode, Severity
from orss.specs.issues import (
    MAX_ISSUES,
    MAX_MESSAGE_CHARS,
    MAX_PATH_CHARS,
    MAX_VALUE_CHARS,
    TRUNCATION_MARK,
    Issue,
    IssueSink,
    add_validation_issues,
    cap_issues,
    summarize_value,
)
from orss.specs.limits import sanitize

# --------------------------------------------------------------------------- message and path


def test_message_is_truncated_with_a_visible_mark() -> None:
    """WP-1.2b: an Issue cuts a long message to MAX_MESSAGE_CHARS and says so."""
    issue = Issue("scene", "", IssueCode.INVALID_VALUE, "x" * 5_000_000)
    assert len(issue.message) == MAX_MESSAGE_CHARS
    assert issue.message.endswith(TRUNCATION_MARK)
    short = Issue("scene", "", IssueCode.INVALID_VALUE, "y" * MAX_MESSAGE_CHARS)
    assert short.message == "y" * MAX_MESSAGE_CHARS  # at the limit: untouched


def test_message_with_surrogates_stays_bounded_after_escaping() -> None:
    """WP-1.2b: escaping unpaired surrogates (6 characters each) cannot push it over the limit."""
    issue = Issue("scene", "", IssueCode.INVALID_VALUE, "\ud800" * 900)
    assert len(issue.message) <= MAX_MESSAGE_CHARS
    json.dumps(issue.to_dict()).encode("utf-8")


def test_long_path_segments_are_abbreviated() -> None:
    """WP-1.2b: a segment over MAX_SEGMENT_CHARS keeps a prefix, a marker and its length."""
    key = "k" * 400_000
    issue = Issue("scene", f"/objects/{key}/size", IssueCode.UNKNOWN_FIELD, "m")
    first, second, third = issue.path.split("/")[1:]
    assert (first, third) == ("objects", "size")
    assert second.startswith("k" * 64)
    assert "400000 chars" in second
    assert len(second) <= MAX_SEGMENT_CHARS
    keep = "k" * MAX_SEGMENT_CHARS
    assert Issue("scene", f"/{keep}", IssueCode.UNKNOWN_FIELD, "m").path == f"/{keep}"
    assert Issue("scene", f"/{keep}x", IssueCode.UNKNOWN_FIELD, "m").path != f"/{keep}x"


def test_pointer_of_abbreviates_and_agrees_with_issue() -> None:
    """WP-1.2b: pointer_of and Issue abbreviate the same way, so line lookups still match."""
    parts = ["objects", "a/b" * 100, 3]
    pointer = pointer_of(parts)
    assert len(pointer) < 200
    assert "~1" in pointer  # the prefix is escaped
    assert Issue("scene", pointer, IssueCode.REQUIRED, "m").path == pointer
    assert pointer_of(["a/b", "c~d"]) == "/a~1b/c~0d"


def test_a_very_deep_path_keeps_its_ends() -> None:
    """WP-1.2b: a path over MAX_PATH_CHARS drops its middle segments but keeps both ends."""
    segments = [f"s{i}" + "x" * 100 for i in range(30)]
    issue = Issue("scene", "/" + "/".join(segments), IssueCode.REQUIRED, "m")
    assert len(issue.path) <= MAX_PATH_CHARS
    assert issue.path.startswith("/s0x")
    assert issue.path.endswith(segments[-1])
    assert "segments omitted" in issue.path


def test_value_is_truncated_for_every_kind_of_value() -> None:
    """WP-1.2b: value is at most MAX_VALUE_CHARS for strings, long keys, lists and nesting."""
    big = "z" * 1_000_000
    for value in (
        big,
        {big: 1},
        {"a": {big: [big]}},
        [big] * 5,
        list(range(1_000_000)),
        (big,),
        {"k": "\ud800" * 500},
    ):
        shown = summarize_value(value)
        assert isinstance(shown, str)
        assert len(shown) <= MAX_VALUE_CHARS
        Issue("scene", "", IssueCode.REQUIRED, "m", shown).to_dict()
    assert len(Issue("scene", "", IssueCode.REQUIRED, "m", big).to_dict()["value"]) <= (  # type: ignore[arg-type]
        MAX_VALUE_CHARS
    )


def test_summarizing_a_huge_container_does_not_encode_all_of_it() -> None:
    """WP-1.2b: summarising a 2-million-item list stops encoding once enough text exists."""
    import time

    def seconds(work: Callable[[], object]) -> float:
        best = float("inf")
        for _ in range(3):
            start = time.process_time()
            work()
            best = min(best, time.process_time() - start)
        return best

    huge = list(range(2_000_000))
    # Measured about 0.1 ms against 150 ms for encoding all of it, on any machine a factor of
    # about 1000; compared with each other so that the speed of the machine does not matter.
    assert seconds(lambda: summarize_value(huge)) < 0.1 * seconds(lambda: json.dumps(huge))


# --------------------------------------------------------------------------- listings


def test_name_listing_cuts_each_name_and_caps_the_listing() -> None:
    """WP-1.2b: at most MAX_LISTED_NAMES names, each at most MAX_NAME_CHARS, then a count."""
    names = ["n" * 10_000 + str(i) for i in range(500)]
    listing = name_listing(names)
    assert len(listing) < MAX_LISTED_NAMES * (MAX_NAME_CHARS + 6) + 40
    assert listing.count("'") == 2 * MAX_LISTED_NAMES
    assert "(500 in all)" in listing
    assert name_listing(["a", "b"]) == "'a', 'b'"
    assert name_listing(["a", "b"], quote=False) == "a, b"
    assert len(shorten_name("x" * 1000)) == MAX_NAME_CHARS
    assert shorten_name("short") == "short"


def test_unknown_field_message_lists_bounded_names() -> None:
    """WP-1.2b: an unknown-field message stays short however long the bad name is."""
    with pytest.raises(ValidationError) as caught:
        Metadata.model_validate({"n" * 100_000: 1})
    (item,) = caught.value.errors(include_url=False)
    (issue,) = issues_module.issues_from_validation_error(caught.value, Metadata, "scene")
    assert item["loc"][0] == "n" * 100_000
    assert issue.code is IssueCode.UNKNOWN_FIELD
    assert len(issue.message) < 300
    assert len(issue.path) < 100


# --------------------------------------------------------------------------- sink and cap


def test_cap_issues_at_least_marks_the_count_as_a_lower_bound() -> None:
    """WP-1.2b: a list cut short while collected says "at least"."""
    many = [Issue("s", f"/{i}", IssueCode.REQUIRED, "m") for i in range(5)]
    (*_, summary) = cap_issues(many, limit=3, at_least=True)
    assert summary.message.startswith("at least 3 more issues")
    assert len(cap_issues(many[:2], limit=3, at_least=True)) == 3  # even a short list is marked


def test_sink_counts_instead_of_keeping_and_summarises_with_the_right_severity() -> None:
    """WP-1.2b: past the limit issues are only counted; the summary's severity follows them."""
    warning = Issue("s", "/w", IssueCode.HIGH_ZENITH, "m", severity=Severity.WARNING)
    error = Issue("s", "/e", IssueCode.REQUIRED, "m")
    sink = IssueSink(3)
    for issue in (error, error, warning):
        sink.add(issue)
    assert sink.full
    sink.add(warning)
    sink.omit(warnings=2)
    result = sink.result()
    assert len(result) == 3
    assert result[-1].code is IssueCode.TOO_MANY_ISSUES
    assert result[-1].severity is Severity.WARNING  # what was left out was only warnings
    assert result[-1].value == 4  # one warning kept slot 3 was displaced + 1 + 2 omitted
    sink = IssueSink(3)
    for issue in (warning, warning, warning):
        sink.add(issue)
    sink.omit(errors=1)
    assert sink.result()[-1].severity is Severity.ERROR  # an omitted error makes it an error
    unlimited = IssueSink(None)
    for _ in range(2000):
        unlimited.add(error)
    assert len(unlimited.result()) == 2000


def test_conversion_stops_at_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-1.2b: only MAX_ISSUES pydantic errors are converted; the rest are counted."""
    data: dict[str, Any] = {f"unknown_{i}": i for i in range(5000)}
    with pytest.raises(ValidationError) as caught:
        Metadata.model_validate(data)
    converted = 0
    original = issues_module._convert

    def counting(*args: Any) -> list[Issue]:
        nonlocal converted
        converted += 1
        return original(*args)

    monkeypatch.setattr(issues_module, "_convert", counting)
    sink = IssueSink(MAX_ISSUES)
    add_validation_issues(caught.value, Metadata, "scene", sink)
    assert converted == MAX_ISSUES
    result = sink.result()
    assert len(result) == MAX_ISSUES
    assert result[-1].code is IssueCode.TOO_MANY_ISSUES
    assert result[-1].value == 5000 - (MAX_ISSUES - 1)
    assert result[-1].severity is Severity.ERROR


# --------------------------------------------------------------------------- sanitize


def scene_data(**changes: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "kind": "scene",
        "schema_version": 0,
        "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 0},
        "ground": {"material": "x"},
        "materials": {"x": {"reflectance": {"type": "constant", "value": 0.1}}},
    }
    data.update(changes)
    return data


def test_sanitize_returns_unchanged_data_as_it_is() -> None:
    """WP-1.2b: nothing over a limit, no long key: the very same object comes back."""
    data = scene_data(objects={"a": {"material": "x"}})
    cleaned, oversize = sanitize(SceneSpec, data)
    assert cleaned is data
    assert oversize == []
    assert sanitize(SceneSpec, [1, 2]) == ([1, 2], [])


@pytest.mark.parametrize(
    ("changes", "path", "limit"),
    [
        ({"objects": {f"o{i}": {} for i in range(5001)}}, ("objects",), 5000),
        (
            {"materials": {f"m{i}": {} for i in range(1001)}},
            ("materials",),
            1000,
        ),
        (
            {
                "materials": {
                    "x": {
                        "reflectance": {
                            "type": "tabulated",
                            "wavelength_nm": [1.0] * 10_001,
                            "values": [0.5] * 3,
                        }
                    }
                }
            },
            ("materials", "x", "reflectance", "wavelength_nm"),
            10_000,
        ),
        (
            {
                "materials": {
                    "x": {
                        "reflectance": {
                            "type": "library",
                            "spectrum_ids": ["a:b"] * 1001,
                        }
                    }
                }
            },
            ("materials", "x", "reflectance", "spectrum_ids"),
            1000,
        ),
        ({"metadata": {"references": ["r"] * 51}}, ("metadata", "references"), 50),
    ],
    ids=["objects", "materials", "wavelengths", "library-ids", "references"],
)
def test_sanitize_removes_over_long_collections(
    changes: dict[str, Any], path: tuple[str, ...], limit: int
) -> None:
    """WP-1.2b: an over-long collection is reported and removed; its entries are not validated."""
    data = scene_data(**changes)
    cleaned, oversize = sanitize(SceneSpec, data)
    assert [(o.path, o.limit) for o in oversize] == [(path, limit)]
    assert oversize[0].length == limit + 1
    node: Any = cleaned
    for key in path[:-1]:
        node = node[key]
    assert path[-1] not in node
    node = data
    for key in path[:-1]:
        node = node[key]
    assert path[-1] in node  # the input is never modified


def test_sanitize_abbreviates_long_keys_and_keeps_colliding_ones_apart() -> None:
    """WP-1.2b: keys over MAX_SEGMENT_CHARS become their path form; equal abbreviations differ."""
    first, second = "k" * 1000, "k" * 1000
    assert first == second  # the same text twice cannot happen in a mapping...
    a, b = "a" * 200 + "1", "a" * 200 + "2"  # ...but these two share prefix and length
    cleaned, _ = sanitize(SceneSpec, scene_data(objects={a: {}, b: {}, "ok": {}}))
    keys = list(cleaned["objects"])  # type: ignore[index]
    assert len(keys) == 3
    assert len(set(keys)) == 3
    assert keys[2] == "ok"
    assert all(len(k) <= MAX_SEGMENT_CHARS for k in keys)
    assert keys[0] == pointer_of([a])[1:]


def test_sanitize_follows_union_variants_and_ignores_unknown_ones() -> None:
    """WP-1.2b: a limit inside a tagged union applies only when the tag is known."""
    bands = {"type": "list", "items": [{"id": "a"}] * 5000}
    from orss.instrument.spec.models import SensorSpec

    _, oversize = sanitize(SensorSpec, {"bands": bands})
    assert [o.path for o in oversize] == [("bands", "items")]
    _, none = sanitize(SensorSpec, {"bands": {"type": "nonsense", "items": [{}] * 5000}})
    assert none == []
    _, none = sanitize(SensorSpec, {"bands": {"items": [{}] * 5000}})
    assert none == []


# --------------------------------------------------------------------------- collectors stop


def test_raw_problem_collectors_stop_after_limit_plus_one() -> None:
    """WP-1.2b: reference and duplicate collectors stop at limit + 1 problems, not at the end."""
    objects = {f"o{i}": {"material": f"unknown{i}", "instance_id": 7} for i in range(3000)}
    data = scene_data(objects=objects)
    problems = SceneSpec.raw_problems(data, 10)
    assert len(problems) == 11
    assert len(SceneSpec.raw_problems(data, 100)) == 101
    assert len(SceneSpec.raw_problems(data)) == MAX_ISSUES + 1
    assert len(SceneSpec.raw_problems(scene_data(), 10)) == 0
    from orss.instrument.spec.models import SensorSpec

    items = [{"id": "same", "center_nm": 500, "fwhm_nm": 1}] * 50
    sensor = {"bands": {"type": "list", "items": items}}
    assert len(SensorSpec.raw_problems(sensor, 5)) == 6
    from orss.atmosphere.spec.models import AtmosphereSpec
    from orss.services.specs.run import RunSpec

    assert AtmosphereSpec.raw_problems({"model": {}}, 5) == []
    assert RunSpec.raw_problems({"outputs": ["radiance"] * 80}, 5)[:6] != []
    assert len(RunSpec.raw_problems({"outputs": ["radiance"] * 80}, 5)) <= 6


def test_a_combined_problem_error_summarises_only_a_few_problems() -> None:
    """WP-1.2b: raise_problems puts at most 5 problems in its own message (all stay in ctx)."""
    from pydantic_core import PydanticCustomError

    from orss.specs.base import Problem, raise_problems

    problems = [Problem(("a", i), IssueCode.INVALID_VALUE, "bad") for i in range(5000)]
    with pytest.raises(PydanticCustomError) as caught:
        raise_problems(problems)
    assert len(caught.value.message()) < 1000
    assert "and 4995 more" in caught.value.message()
    assert len(caught.value.context["problems"]) == 5000  # type: ignore[index]


def test_a_list_cut_short_names_the_errors_before_the_warnings() -> None:
    """An error among more warnings than are listed is not hidden behind "and 5 more"; the
    issues themselves keep their order."""
    from orss.errors import SpecValidationError

    warned = [
        Issue("scene", f"/materials/m{i}", IssueCode.INVALID_VALUE, "w", severity=Severity.WARNING)
        for i in range(24)
    ]
    wrong = Issue("scene", "/objects/z", IssueCode.INVALID_VALUE, "the real problem")
    said = SpecValidationError([*warned, wrong])
    assert "the real problem" in str(said).splitlines()[1]
    assert "... and 5 more" in str(said)
    assert said.issues[-1] is wrong


def test_too_short_after_failed_items_counts_as_no_issue() -> None:
    """WP-1.2b: the cheap counter agrees with the converter for "too short after validation"."""
    from orss.specs.issues import _issue_count

    failed_items = {"type": "too_short", "input": [1, 2], "ctx": {"min_length": 2}}
    assert _issue_count(failed_items) == 0
    short = {"type": "too_short", "input": [1], "ctx": {"min_length": 2}}
    assert _issue_count(short) == 1
    problems = {"type": "cross_field", "ctx": {"problems": (1, 2, 3)}}
    assert _issue_count(problems) == 3
    assert _issue_count({"type": "missing"}) == 1
