"""WP-1.8 AC3: JSON Patch (RFC 6902) and merge patch (RFC 7386) edits, dry run, issues."""

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from orss.errors import (
    DocumentNotFoundError,
    InvalidPatchError,
    PatchPathError,
    PatchTestFailedError,
    RevisionConflictError,
)
from orss.services.projects import (
    apply_json_patch,
    apply_merge_patch,
    document_history,
    get_document,
    patch_document,
    save_document,
)

# ---- RFC 6902 Appendix A examples (the RFC is the independent oracle) -------------------

RFC6902_CASES: list[tuple[str, Any, list[dict[str, Any]], Any]] = [
    (
        "A.1 add object member",
        {"foo": "bar"},
        [{"op": "add", "path": "/baz", "value": "qux"}],
        {"foo": "bar", "baz": "qux"},
    ),
    (
        "A.2 add array element",
        {"foo": ["bar", "baz"]},
        [{"op": "add", "path": "/foo/1", "value": "qux"}],
        {"foo": ["bar", "qux", "baz"]},
    ),
    (
        "A.3 remove member",
        {"baz": "qux", "foo": "bar"},
        [{"op": "remove", "path": "/baz"}],
        {"foo": "bar"},
    ),
    (
        "A.4 remove element",
        {"foo": ["bar", "qux", "baz"]},
        [{"op": "remove", "path": "/foo/1"}],
        {"foo": ["bar", "baz"]},
    ),
    (
        "A.5 replace",
        {"baz": "qux", "foo": "bar"},
        [{"op": "replace", "path": "/baz", "value": "boo"}],
        {"baz": "boo", "foo": "bar"},
    ),
    (
        "A.6 move value",
        {"foo": {"bar": "baz", "waldo": "fred"}, "qux": {"corge": "grault"}},
        [{"op": "move", "from": "/foo/waldo", "path": "/qux/thud"}],
        {"foo": {"bar": "baz"}, "qux": {"corge": "grault", "thud": "fred"}},
    ),
    (
        "A.7 move element",
        {"foo": ["all", "grass", "cows", "eat"]},
        [{"op": "move", "from": "/foo/1", "path": "/foo/3"}],
        {"foo": ["all", "cows", "eat", "grass"]},
    ),
    (
        "A.8 test success",
        {"baz": "qux", "foo": ["a", 2, "c"]},
        [
            {"op": "test", "path": "/baz", "value": "qux"},
            {"op": "test", "path": "/foo/1", "value": 2},
        ],
        {"baz": "qux", "foo": ["a", 2, "c"]},
    ),
    (
        "A.10 add nested",
        {"foo": "bar"},
        [{"op": "add", "path": "/child", "value": {"grandchild": {}}}],
        {"foo": "bar", "child": {"grandchild": {}}},
    ),
    (
        "A.11 ignore unrecognised element",
        {"foo": "bar"},
        [{"op": "add", "path": "/baz", "value": "qux", "xyz": 123}],
        {"foo": "bar", "baz": "qux"},
    ),
    (
        "A.14 escape ~",
        {"/": 9, "~1": 10},
        [{"op": "test", "path": "/~01", "value": 10}],
        {"/": 9, "~1": 10},
    ),
    (
        "A.16 add array value",
        {"foo": ["bar"]},
        [{"op": "add", "path": "/foo/-", "value": ["abc", "def"]}],
        {"foo": ["bar", ["abc", "def"]]},
    ),
    (
        "copy",
        {"a": {"b": 1}},
        [{"op": "copy", "from": "/a", "path": "/c"}],
        {"a": {"b": 1}, "c": {"b": 1}},
    ),
    ("replace root", {"a": 1}, [{"op": "replace", "path": "", "value": {"z": 2}}], {"z": 2}),
]


@pytest.mark.parametrize(
    ("label", "doc", "ops", "expected"), RFC6902_CASES, ids=[c[0] for c in RFC6902_CASES]
)
def test_json_patch_rfc6902_examples(label: str, doc: Any, ops: list, expected: Any) -> None:
    original = copy.deepcopy(doc)
    assert apply_json_patch(doc, ops) == expected
    assert doc == original  # the input is never modified


def test_json_patch_copy_does_not_alias() -> None:
    result = apply_json_patch(
        {"a": {"b": 1}},
        [{"op": "copy", "from": "/a", "path": "/c"}, {"op": "replace", "path": "/c/b", "value": 2}],
    )
    assert result == {"a": {"b": 1}, "c": {"b": 2}}


RFC6902_ERRORS = [
    (
        "A.9 test failure",
        {"baz": "qux"},
        [{"op": "test", "path": "/baz", "value": "bar"}],
        PatchTestFailedError,
        "is 'qux', not the expected 'bar'",
    ),
    (
        "A.12 add to missing parent",
        {"foo": "bar"},
        [{"op": "add", "path": "/baz/bat", "value": "qux"}],
        PatchPathError,
        "no key 'baz'",
    ),
    (
        "A.15 test types",
        {"/": 9, "~1": 10},
        [{"op": "test", "path": "/~01", "value": "10"}],
        PatchTestFailedError,
        "not the expected '10'",
    ),
    (
        "true is not 1",
        {"a": 1},
        [{"op": "test", "path": "/a", "value": True}],
        PatchTestFailedError,
        "not the expected True",
    ),
]


@pytest.mark.parametrize(
    ("label", "doc", "ops", "error", "match"), RFC6902_ERRORS, ids=[c[0] for c in RFC6902_ERRORS]
)
def test_json_patch_rfc6902_errors(
    label: str, doc: Any, ops: list, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        apply_json_patch(doc, ops)


def test_missing_path_errors_list_what_exists_at_the_parent() -> None:
    doc = {"metadata": {"name": "n", "description": "d"}, "bands": [1, 2, 3]}
    with pytest.raises(PatchPathError) as info:
        apply_json_patch(doc, [{"op": "replace", "path": "/metadata/nmae", "value": "x"}])
    message = str(info.value)
    assert "operation 0 (replace)" in message
    assert "'/metadata/nmae'" in message
    assert "/metadata is an object with keys: 'name', 'description'" in message
    with pytest.raises(
        PatchPathError, match=r"/bands is an array of 3 items; valid indexes are 0-2"
    ):
        apply_json_patch(doc, [{"op": "remove", "path": "/bands/7"}])
    with pytest.raises(PatchPathError, match=r"no key 'zzz'.*root"):
        apply_json_patch(doc, [{"op": "remove", "path": "/zzz"}])
    with pytest.raises(PatchPathError, match="not an index"):
        apply_json_patch(doc, [{"op": "replace", "path": "/bands/x", "value": 1}])
    with pytest.raises(PatchPathError, match="not an object or array"):
        apply_json_patch(doc, [{"op": "replace", "path": "/bands/0/deep", "value": 1}])
    with pytest.raises(PatchPathError, match="not a valid position"):
        apply_json_patch(doc, [{"op": "add", "path": "/bands/9", "value": 1}])
    with pytest.raises(PatchPathError, match=r"array of 0 items|it is empty"):
        apply_json_patch({"a": []}, [{"op": "remove", "path": "/a/0"}])
    with pytest.raises(PatchPathError, match="more"):
        apply_json_patch({str(i): i for i in range(40)}, [{"op": "remove", "path": "/nope"}])
    with pytest.raises(PatchPathError, match="cannot add"):
        apply_json_patch({"a": 1}, [{"op": "add", "path": "/a/b", "value": 1}])


def test_malformed_patches_are_refused_with_examples() -> None:
    cases = [
        ({"op": "add"}, "must be a list of operation objects"),
        ([5], "operation 0 must be an object"),
        ([{"op": "frobnicate", "path": "/a"}], "'op' must be one of add, remove"),
        ([{"op": "add", "value": 1}], "'path' is required"),
        ([{"op": "add", "path": "/a"}], "'value' is required"),
        ([{"op": "move", "path": "/a"}], "'from' is required"),
        ([{"op": "add", "path": "a", "value": 1}], "not a JSON Pointer"),
        ([{"op": "remove", "path": ""}], "cannot remove the whole document"),
        ([{"op": "move", "from": "/a", "path": "/a/b"}], "into its own child"),
    ]
    for ops, match in cases:
        with pytest.raises(InvalidPatchError, match=match):
            apply_json_patch({"a": {}}, ops)


# ---- RFC 7386 Appendix A -------------------------------------------------------------------

RFC7386_CASES: list[tuple[Any, Any, Any]] = [
    ({"a": "b"}, {"a": "c"}, {"a": "c"}),
    ({"a": "b"}, {"b": "c"}, {"a": "b", "b": "c"}),
    ({"a": "b"}, {"a": None}, {}),
    ({"a": "b", "b": "c"}, {"a": None}, {"b": "c"}),
    ({"a": ["b"]}, {"a": "c"}, {"a": "c"}),
    ({"a": "c"}, {"a": ["b"]}, {"a": ["b"]}),
    ({"a": {"b": "c"}}, {"a": {"b": "d", "c": None}}, {"a": {"b": "d"}}),
    ({"a": [{"b": "c"}]}, {"a": [1]}, {"a": [1]}),
    (["a", "b"], ["c", "d"], ["c", "d"]),
    ({"a": "b"}, ["c"], ["c"]),
    ({"a": "foo"}, None, None),
    ({"a": "foo"}, "bar", "bar"),
    ({"e": None}, {"a": 1}, {"e": None, "a": 1}),
    ([1, 2], {"a": "b", "c": None}, {"a": "b"}),
    ({}, {"a": {"bb": {"ccc": None}}}, {"a": {"bb": {}}}),
]


@pytest.mark.parametrize(("doc", "patch", "expected"), RFC7386_CASES)
def test_merge_patch_rfc7386_examples(doc: Any, patch: Any, expected: Any) -> None:
    original, original_patch = copy.deepcopy(doc), copy.deepcopy(patch)
    assert apply_merge_patch(doc, patch) == expected
    assert doc == original
    assert patch == original_patch


# ---- patching documents in a project ------------------------------------------------------


@pytest.fixture
def saved(root: Path, run_text: str, scene_text: str) -> Path:
    save_document(root, "scene", "flat_site", scene_text)
    save_document(root, "run", "main", run_text)
    return root


def test_json_patch_saves_a_validated_revision(saved: Path) -> None:
    result = patch_document(
        saved,
        "run",
        "main",
        [
            {"op": "replace", "path": "/seed", "value": 99},
            {"op": "add", "path": "/outputs/-", "value": "material_id"},
        ],
        author="claude",
        message="new seed",
    )
    assert result.valid
    assert result.saved
    assert result.changed
    assert not result.dry_run
    assert result.revision is not None
    assert result.revision.number == 2
    assert result.revision.author == "claude"
    assert result.revision.parent_id is not None
    assert result.document["seed"] == 99  # type: ignore[index]
    assert result.text is not None
    assert "seed: 99" in result.text
    assert get_document(saved, "run", "main").text == result.text
    assert result.issues == ()


def test_merge_patch_saves(saved: Path) -> None:
    result = patch_document(
        saved,
        "run",
        "main",
        {"samples_per_pixel": 128, "metadata": {"name": "Renamed"}},
        patch_format="merge_patch",
    )
    assert result.saved
    text = get_document(saved, "run", "main").text
    assert "samples_per_pixel: 128" in text
    assert "Renamed" in text


def test_patch_given_as_a_json_string(saved: Path) -> None:
    result = patch_document(
        saved, "run", "main", json.dumps([{"op": "replace", "path": "/seed", "value": 4}])
    )
    assert result.saved
    with pytest.raises(InvalidPatchError, match="not valid JSON"):
        patch_document(saved, "run", "main", "[{")


def test_an_invalid_result_returns_issues_and_saves_nothing(saved: Path) -> None:
    result = patch_document(
        saved, "run", "main", [{"op": "replace", "path": "/samples_per_pixel", "value": 0}]
    )
    assert not result.valid
    assert not result.saved
    assert result.revision is None
    assert result.text is None
    assert result.document["samples_per_pixel"] == 0  # type: ignore[index]
    issue = result.issues[0]
    assert (issue.severity, issue.path, issue.code) == (
        "error",
        "/samples_per_pixel",
        "out_of_range",
    )
    assert "between 1 and 65536" in issue.message  # says what would be valid
    assert document_history(saved, "run", "main").total == 1
    assert "nothing was saved" in result.message


def test_a_patch_that_breaks_a_cross_document_rule_returns_issues(saved: Path) -> None:
    result = patch_document(
        saved,
        "run",
        "main",
        [{"op": "replace", "path": "/scene/path", "value": "scenes/ghost.yaml"}],
    )
    assert not result.valid
    assert result.issues[0].code == "reference_not_found"
    assert result.issues[0].path == "/scene/path"


def test_merge_patch_replacing_the_document_with_a_scalar_is_reported_not_raised(
    saved: Path,
) -> None:
    result = patch_document(saved, "run", "main", '"oops"', patch_format="merge_patch")
    assert not result.valid
    assert result.issues[0].code == "not_a_document"


def test_dry_run_returns_the_result_without_saving(saved: Path) -> None:
    before = get_document(saved, "run", "main")
    result = patch_document(
        saved, "run", "main", [{"op": "replace", "path": "/seed", "value": 5}], dry_run=True
    )
    assert result.dry_run
    assert result.valid
    assert result.changed
    assert not result.saved
    assert result.revision is None
    assert result.text is not None
    assert "seed: 5" in result.text
    assert "Dry run" in result.message
    assert get_document(saved, "run", "main") == before
    assert document_history(saved, "run", "main").total == 1
    invalid = patch_document(
        saved, "run", "main", [{"op": "replace", "path": "/seed", "value": -1}], dry_run=True
    )
    assert not invalid.valid
    assert invalid.issues


def test_a_no_op_patch_creates_no_revision(saved: Path) -> None:
    current = get_document(saved, "run", "main")
    result = patch_document(saved, "run", "main", [{"op": "test", "path": "/kind", "value": "run"}])
    assert result.valid
    assert not result.changed
    assert not result.saved
    assert "No change" in result.message
    assert document_history(saved, "run", "main").total == 1
    assert get_document(saved, "run", "main") == current


def test_patch_paths_that_do_not_exist_raise_with_the_parents_keys(saved: Path) -> None:
    with pytest.raises(PatchPathError, match=r"no key 'seeed'.*'seed'"):
        patch_document(saved, "run", "main", [{"op": "replace", "path": "/seeed", "value": 1}])
    assert document_history(saved, "run", "main").total == 1


def test_patch_base_revision_must_be_current(saved: Path) -> None:
    patch_document(saved, "run", "main", [{"op": "replace", "path": "/seed", "value": 6}])
    with pytest.raises(RevisionConflictError, match="current revision is"):
        patch_document(
            saved, "run", "main", [{"op": "replace", "path": "/seed", "value": 7}], base_revision=1
        )
    assert patch_document(
        saved, "run", "main", [{"op": "replace", "path": "/seed", "value": 7}], base_revision=2
    ).saved


def test_patch_of_a_missing_document_and_bad_format(saved: Path) -> None:
    with pytest.raises(DocumentNotFoundError):
        patch_document(saved, "run", "ghost", [])
    with pytest.raises(InvalidPatchError, match="patch_format"):
        patch_document(saved, "run", "main", [], patch_format="xml")  # type: ignore[arg-type]
