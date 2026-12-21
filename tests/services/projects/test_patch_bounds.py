"""WP-1.8c items 3, 4 (patch part) and 5 (patch part): a patch is bounded, strict and cannot
raise anything but an ``orss.errors`` class."""

import json
import tracemalloc
from pathlib import Path

import pytest

from orss.errors import InvalidPatchError, OrssError, PatchPathError
from orss.services.projects import (
    apply_json_patch,
    apply_merge_patch,
    patch_document,
    save_document,
)
from orss.services.projects.patching import MAX_PATCH_OPERATIONS, load_patch_text, parse_pointer
from orss.services.specs.serialization import MAX_DEPTH, MAX_NODES


def _document() -> dict[str, object]:
    return {"a": {"b": list(range(2000)), "c": "x" * 1000}, "d": [{"e": i} for i in range(500)]}


def test_twenty_copy_operations_cannot_exhaust_memory() -> None:
    """Item 3: 20 ``copy`` operations of a growing subtree reached 778 MB before the fix."""
    doc = _document()
    ops = [{"op": "add", "path": "/big", "value": {"k": list(range(10))}}]
    ops += [{"op": "copy", "from": "/", "path": f"/big/copy{i}"} for i in range(20)]
    ops[1:] = [{"op": "copy", "from": "", "path": f"/big/copy{i}"} for i in range(20)]
    tracemalloc.start()
    try:
        with pytest.raises(InvalidPatchError, match=r"values|bytes|deep"):
            apply_json_patch(doc, ops)
        peak_mib = tracemalloc.get_traced_memory()[1] / (1 << 20)
    finally:
        tracemalloc.stop()
    # Python-level allocations only, and deterministic (unlike ru_maxrss, a process-wide
    # high-water mark that depends on what ran earlier). Bounded: tens of MiB at most; the
    # unbounded version grew past 700 MiB.
    assert peak_mib < 150


def test_doubling_a_subtree_stops_at_the_node_limit() -> None:
    doc = {"x": list(range(1000))}
    ops = [{"op": "copy", "from": "/x", "path": f"/y{i}"} for i in range(500)]
    with pytest.raises(InvalidPatchError, match=str(MAX_NODES)):
        apply_json_patch(doc, ops)


def test_the_number_of_operations_is_bounded() -> None:
    ops = [{"op": "test", "path": "", "value": {}}] * (MAX_PATCH_OPERATIONS + 1)
    with pytest.raises(InvalidPatchError, match="at most 500"):
        apply_json_patch({}, ops)
    assert apply_json_patch({}, ops[:MAX_PATCH_OPERATIONS]) == {}


def test_remove_and_replace_release_budget() -> None:
    """Size is tracked, not only grown: a patch that shrinks then grows stays valid."""
    doc = {"x": list(range(100_000))}
    ops = [
        {"op": "remove", "path": "/x"},
        {"op": "add", "path": "/y", "value": list(range(100_000))},
        {"op": "replace", "path": "/y", "value": 1},
        {"op": "add", "path": "/z", "value": list(range(100_000))},
    ]
    assert apply_json_patch(doc, ops)["y"] == 1


def test_a_patch_value_nested_deeper_than_the_document_limit_is_refused() -> None:
    value: object = 1
    for _ in range(MAX_DEPTH + 5):
        value = [value]
    with pytest.raises(InvalidPatchError, match="levels deep"):
        apply_json_patch({}, [{"op": "add", "path": "/x", "value": value}])
    with pytest.raises(InvalidPatchError, match="levels deep"):
        apply_merge_patch({}, {"x": value})


def test_hostile_nesting_cannot_raise_recursion_error() -> None:
    """Item 4: 200,000 brackets, as text and as an in-memory object."""
    text = "[" * 200_000 + "]" * 200_000
    with pytest.raises(InvalidPatchError):
        load_patch_text(text)
    value: object = []
    for _ in range(50_000):
        value = [value]
    with pytest.raises(InvalidPatchError):
        apply_json_patch({}, [{"op": "add", "path": "/x", "value": value}])
    with pytest.raises(InvalidPatchError):
        apply_merge_patch({}, {"x": value})


def test_a_cyclic_value_is_refused_not_looped() -> None:
    cycle: list[object] = []
    cycle.append(cycle)
    with pytest.raises(InvalidPatchError):
        apply_json_patch({}, [{"op": "add", "path": "/x", "value": cycle}])


@pytest.mark.parametrize(
    "value",
    [{1, 2}, b"bytes", (1, 2), {"k": {3}}, float("nan"), float("inf"), 10**5000, object()],
    ids=["set", "bytes", "tuple", "nested_set", "nan", "inf", "huge_int", "object"],
)
def test_values_that_are_not_json_are_invalid_patches(value: object) -> None:
    """Item 4: sets and bytes reached pydantic and raised ValidationError."""
    with pytest.raises(InvalidPatchError):
        apply_json_patch({"a": 1}, [{"op": "add", "path": "/b", "value": value}])
    with pytest.raises(InvalidPatchError):
        apply_merge_patch({"a": 1}, {"b": value})


def test_non_string_merge_keys_are_invalid_patches() -> None:
    with pytest.raises(InvalidPatchError, match="keys must be strings"):
        apply_merge_patch({"a": 1}, {1: "x"})
    with pytest.raises(InvalidPatchError, match="keys must be strings"):
        apply_json_patch({}, [{"op": "add", "path": "/k", "value": {2: 3}}])


def test_huge_array_index_is_a_path_error_not_a_value_error() -> None:
    """Item 4: ``int("9" * 5000)`` raised ValueError (the integer digit limit)."""
    index = "9" * 2000  # under the 2048-character pointer limit, over any sane index
    with pytest.raises(PatchPathError) as info:
        apply_json_patch({"a": [1, 2]}, [{"op": "replace", "path": f"/a/{index}", "value": 1}])
    assert len(str(info.value)) < 1000  # the message does not echo 2000 digits
    with pytest.raises(PatchPathError):
        apply_json_patch({"a": [1]}, [{"op": "add", "path": f"/a/{index}", "value": 1}])
    with pytest.raises(PatchPathError):
        apply_json_patch({"a": [1]}, [{"op": "remove", "path": f"/a/{index}"}])


@pytest.mark.parametrize(
    "text", ['[{"op":"test","path":"/a","value":NaN}]', "[Infinity]", "[-Infinity]"]
)
def test_json_patch_text_with_nan_or_infinity_is_refused(text: str) -> None:
    """Item 5: ``NaN`` and ``Infinity`` are not JSON."""
    with pytest.raises(InvalidPatchError, match=r"NaN|Infinity"):
        load_patch_text(text)


def test_duplicate_keys_in_patch_text_are_refused() -> None:
    with pytest.raises(InvalidPatchError, match="repeats the key 'op'"):
        load_patch_text('[{"op":"add","op":"remove","path":"/a"}]')


@pytest.mark.parametrize("pointer", ["/a~2b", "/a~", "/~", "/~/x", "/a~~0", "/a~01~"])
def test_rfc_6901_bad_escapes_are_errors(pointer: str) -> None:
    """Item 5: ``~`` must be followed by 0 or 1; ``~2`` and a trailing ``~`` are errors."""
    with pytest.raises(InvalidPatchError, match="'~' must be followed by 0 or 1"):
        parse_pointer(pointer)


def test_rfc_6901_good_escapes_still_work() -> None:
    assert parse_pointer("/a~0b/c~1d/~01/~10") == ["a~b", "c/d", "~1", "/0"]
    assert parse_pointer("") == []
    assert parse_pointer("/") == [""]


def test_overlong_pointer_is_refused() -> None:
    with pytest.raises(InvalidPatchError, match="too long"):
        parse_pointer("/" + "a" * 5000)
    with pytest.raises(InvalidPatchError, match="too long"):  # a 5000-digit index
        apply_json_patch({"a": [1]}, [{"op": "remove", "path": "/a/" + "9" * 5000}])


def test_patch_document_with_hostile_json_text(root: Path, scene_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    for text in ("[" * 200_000, '[{"op":"remove","path":"/seed","value":NaN}]'):
        with pytest.raises(InvalidPatchError):
            patch_document(root, "scene", "flat", text)


def test_every_patch_failure_is_an_orss_error(root: Path, scene_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    hostile: list[object] = [
        [{"op": "add", "path": "/metadata/name", "value": {1, 2}}],
        [{"op": "add", "path": "/a~2", "value": 1}],
        {"metadata": {"name": b"x"}},
        json.dumps([{"op": "replace", "path": "/objects/" + "9" * 5000, "value": 1}]),
    ]
    for patch in hostile:
        fmt = "merge_patch" if isinstance(patch, dict) else "json_patch"
        with pytest.raises(OrssError):
            patch_document(root, "scene", "flat", patch, patch_format=fmt)  # type: ignore[arg-type]


def test_many_individually_small_adds_stop_at_the_running_total() -> None:
    """Item 3: each value is under the limit; only the running total of the document is over."""
    ops = [{"op": "add", "path": f"/k{i}", "value": list(range(5000))} for i in range(60)]
    with pytest.raises(
        InvalidPatchError, match=r"the document would have \d+ values and \d+ bytes"
    ):
        apply_json_patch({}, ops)
    assert len(apply_json_patch({}, ops[:30])) == 30  # 150,000 values: within the limit


def test_an_oversized_copy_is_refused_before_it_is_copied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Item 3: the check comes first, so the refused copy never allocates the duplicate."""
    import copy

    calls: list[int] = []
    real = copy.deepcopy

    def counting(value: object, *args: object) -> object:
        calls.append(1)
        return real(value, *args)  # type: ignore[arg-type]

    monkeypatch.setattr("orss.services.projects.patching.copy.deepcopy", counting)
    doc = {"x": list(range(150_000))}
    with pytest.raises(InvalidPatchError, match="copying '/x'"):
        apply_json_patch(doc, [{"op": "copy", "from": "/x", "path": "/y"}])
    assert calls == [1]  # only the up-front copy of the input document
