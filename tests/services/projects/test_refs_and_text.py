"""WP-1.8c items 5 and 12: strict JSON results, safe author/message text, exact revision
references, and the cases the mutation run showed untested."""

import hashlib
import json
import threading
from pathlib import Path

import pytest

from orss.errors import (
    InvalidProjectError,
    RevisionConflictError,
    RevisionNotFoundError,
)
from orss.services.projects import (
    DocumentContent,
    PatchResult,
    diff_documents,
    document_history,
    get_document,
    patch_document,
    save_document,
    verify_project,
)
from orss.services.projects import _store as store
from orss.services.projects.models import SAFE_INTEGER, strict_json

_RUN = """\
kind: run
schema_version: 0
scene: {path: scenes/flat.yaml}
sensor: {preset: sentinel2a_msi}
atmosphere: {preset: midlatitude_summer_clear}
seed: %d
outputs: [radiance]
"""


def _assert_strict_json(model: object) -> object:
    """The JSON form has no NaN/Infinity and no integer a JavaScript client would round."""

    def refuse(constant: str) -> None:
        raise AssertionError(f"non-strict JSON constant {constant}")

    text = model.model_dump_json()  # type: ignore[attr-defined]
    data = json.loads(text, parse_constant=refuse)

    def walk(value: object) -> None:
        if isinstance(value, bool):
            return
        if isinstance(value, int):
            assert abs(value) <= SAFE_INTEGER, value
        elif isinstance(value, dict):
            for v in value.values():
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)

    walk(data)
    json.dumps(model.model_dump(mode="json"), allow_nan=False)  # type: ignore[attr-defined]
    return data


# ---------------------------------------------------------------------- large integers


@pytest.fixture
def run_project(root: Path, scene_text: str) -> Path:
    save_document(root, "scene", "flat", scene_text)
    return root


def test_integers_beyond_2_pow_53_are_kept_in_text_and_stringified_in_data(
    run_project: Path,
) -> None:
    """Item 5: the document keeps the exact integer; JSON data fields give a string and say so."""
    big = 2**62 + 1
    save_document(run_project, "run", "main", _RUN % big)
    content = get_document(run_project, "run", "main")
    assert f"seed: {big}" in content.text  # exact, in the canonical text
    assert isinstance(content.data, dict)
    assert content.data["seed"] == str(big)
    assert content.stringified_integers == ("/seed",)
    _assert_strict_json(content)
    ordinary = save_document(run_project, "run", "ordinary", _RUN % 12345)
    assert ordinary.created
    plain = get_document(run_project, "run", "ordinary")
    assert isinstance(plain.data, dict)
    assert plain.data["seed"] == 12345
    assert plain.stringified_integers == ()


def test_patch_and_diff_results_are_strict_json_for_large_integers(run_project: Path) -> None:
    big = 2**60
    save_document(run_project, "run", "main", _RUN % 1)
    result: PatchResult = patch_document(
        run_project, "run", "main", [{"op": "replace", "path": "/seed", "value": big}]
    )
    assert result.saved
    assert isinstance(result.document, dict)
    assert result.document["seed"] == str(big)
    assert result.stringified_integers == ("/seed",)
    _assert_strict_json(result)
    diff = diff_documents(run_project, "run", "main", 1, 2)
    assert [c.after for c in diff.changes] == [str(big)]
    assert diff.stringified_integers == ("/seed",)
    _assert_strict_json(diff)


def test_strict_json_helper_refuses_non_finite_numbers_and_stringifies_big_ints() -> None:
    assert strict_json({"a": [1, 2**53 - 1, -(2**53) - 1, True, None, "x", 0.5]}) == (
        {"a": [1, 2**53 - 1, str(-(2**53) - 1), True, None, "x", 0.5]},
        ("/a/2",),
    )
    assert strict_json({"a": SAFE_INTEGER, "b": SAFE_INTEGER + 1})[1] == ("/b",)
    for bad in (float("nan"), float("inf"), {1, 2}, b"x"):
        with pytest.raises(ValueError, match=r"non-finite|not JSON"):
            strict_json({"k": bad})


def test_every_result_model_round_trips_as_strict_json(run_project: Path, scene_text: str) -> None:
    save_document(run_project, "run", "main", _RUN % 2**61)
    results = [
        get_document(run_project, "run", "main"),
        diff_documents(run_project, "run", "main", 1, 1),
        patch_document(run_project, "run", "main", [], dry_run=True),
        document_history(run_project, "run", "main"),
        verify_project(run_project),
    ]
    for result in results:
        _assert_strict_json(result)
        assert type(result).model_validate_json(result.model_dump_json()) == result


# ---------------------------------------------------------------------- author and message


@pytest.mark.parametrize(
    "bad",
    [
        "a\x00b",
        "a\x1bb",
        "a\u202eb",  # right-to-left override
        "a\u2066b",  # left-to-right isolate
        "a\u200fb",  # right-to-left mark
        "a\u061cb",  # Arabic letter mark
        "a\u2028b",  # line separator
        "a\u2029b",
        "a\u0085b",  # next line
        "a\ud800b",  # lone surrogate
        "a\x7fb",
    ],
    ids=lambda s: f"U+{ord(s[1]):04X}",
)
def test_control_and_bidirectional_characters_are_refused_in_author_and_message(
    root: Path, scene_text: str, bad: str
) -> None:
    with pytest.raises(InvalidProjectError, match=r"author.*U\+"):
        save_document(root, "scene", "flat", scene_text, author=bad)
    with pytest.raises(InvalidProjectError, match=r"message.*U\+"):
        save_document(root, "scene", "flat", scene_text, message=bad)
    with pytest.raises(InvalidProjectError):
        patch_document(root, "scene", "flat", [], author=bad)


def test_message_may_have_newlines_and_tabs_but_the_author_may_not(
    root: Path, scene_text: str
) -> None:
    result = save_document(
        root,
        "scene",
        "flat",
        scene_text,
        author="Ana \U0001f469\u200d\U0001f52c Pérez",  # a ZWJ emoji sequence is allowed
        message="line one\n\tline two ✓",
    )
    assert result.revision is not None
    assert result.revision.message == "line one\n\tline two ✓"
    with pytest.raises(InvalidProjectError, match="author"):
        save_document(root, "scene", "other", scene_text, author="a\nb")
    with pytest.raises(InvalidProjectError, match="message"):
        save_document(root, "scene", "other", scene_text, message="a\rb")


# ---------------------------------------------------------------------- revision references


@pytest.fixture
def three(root: Path, scene_text: str) -> Path:
    save_document(root, "scene", "flat", scene_text)
    for i in (2, 3):
        save_document(
            root,
            "scene",
            "flat",
            scene_text.replace("Flat calibration", f"Flat {i}"),
            base_revision=i - 1,
        )
    return root


@pytest.mark.parametrize(
    "ref", ["\u0663", "\u00b2", "\u0661", "\uff11", " 1", "1 ", "+1", "1.0", "-1"]
)
def test_only_ascii_digits_are_a_revision_number(three: Path, ref: str) -> None:
    """Item 5: ``str.isdigit`` accepts Arabic-Indic digits and superscripts (``int`` then
    accepts or crashes on them); only ``[0-9]`` is a number."""
    with pytest.raises(RevisionNotFoundError, match="not a revision number or id"):
        get_document(three, "scene", "flat", ref)
    assert get_document(three, "scene", "flat", "2").revision.number == 2


def test_revision_ids_are_case_insensitive(three: Path) -> None:
    history = document_history(three, "scene", "flat")
    oldest = history.revisions[-1]
    for ref in (oldest.revision_id.upper(), oldest.revision_id[:12].upper(), oldest.revision_id):
        assert get_document(three, "scene", "flat", ref).revision.number == 1
    # also as a base: the full id in upper case is the current revision
    head = history.revisions[0]
    saved = save_document(
        three,
        "scene",
        "flat",
        get_document(three, "scene", "flat").text.replace("Flat 3", "Flat 4"),
        base_revision=head.revision_id.upper(),
    )
    assert saved.revision is not None
    assert saved.revision.number == 4


def test_a_7_hex_digit_prefix_is_refused(three: Path) -> None:
    """Item 12: the shortest accepted prefix is 8 characters."""
    head = document_history(three, "scene", "flat").revisions[0]
    prefix = head.revision_id[:7]
    with pytest.raises(RevisionNotFoundError, match="at least 8 hexadecimal"):
        get_document(three, "scene", "flat", prefix if not prefix.isdigit() else "abcdef0")
    assert get_document(three, "scene", "flat", head.revision_id[:8]).revision.number == 3


def test_an_ambiguous_prefix_says_it_matches_several(
    root: Path, scene_text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 12: force two revisions to share their first 8 hex digits (a real collision would
    take 2**16 saves) by making the record id depend only on the number."""

    def fake_id(body: dict[str, object]) -> str:
        return "abcdef01" + hashlib.sha256(str(body["number"]).encode()).hexdigest()[:56]

    monkeypatch.setattr(store, "_record_id", fake_id)
    save_document(root, "scene", "flat", scene_text)
    save_document(
        root, "scene", "flat", scene_text.replace("Flat calibration", "Flat 2"), base_revision=1
    )
    for ref in ("abcdef01", "ABCDEF01", "abcdef01" + fake_id({"number": 1})[8:12]):
        if ref == "abcdef01" + fake_id({"number": 1})[8:12]:
            assert get_document(root, "scene", "flat", ref).revision.number == 1  # unique
        else:
            with pytest.raises(RevisionNotFoundError, match="matches several"):
                get_document(root, "scene", "flat", ref)
    # the same prefix as a base is not silently taken to mean the head either
    with pytest.raises(RevisionNotFoundError, match="matches several"):
        save_document(
            root,
            "scene",
            "flat",
            scene_text.replace("Flat calibration", "Flat 3"),
            base_revision="abcdef01",
        )


def test_a_prefix_that_matches_nothing_names_the_current_revision(three: Path) -> None:
    with pytest.raises(RevisionNotFoundError, match="the current revision is"):
        get_document(three, "scene", "flat", "0" * 8 + "ffff")


# ---------------------------------------------------------------------- identical saves


def test_saving_the_head_content_without_a_base_is_a_conflict(root: Path, scene_text: str) -> None:
    """Item 5: docs/projects.md says saving an existing document without ``base_revision`` is a
    conflict, never an overwrite; that holds even when the content equals the head."""
    save_document(root, "scene", "flat", scene_text)
    with pytest.raises(RevisionConflictError) as info:
        save_document(root, "scene", "flat", scene_text)
    assert info.value.current_number == 1
    again = save_document(root, "scene", "flat", scene_text, base_revision=1)
    assert not again.created
    assert "No change" in again.message
    # a stale base with identical content is a conflict as well
    save_document(
        root, "scene", "flat", scene_text.replace("Flat calibration", "Flat 2"), base_revision=1
    )
    with pytest.raises(RevisionConflictError):
        save_document(root, "scene", "flat", scene_text, base_revision=1)  # old content, old base


# ---------------------------------------------------------------------- item 12: concurrency


def test_after_concurrent_saves_the_store_verifies_and_the_view_is_current(
    root: Path, atmosphere_text: str
) -> None:
    """Item 12: threads contending for revisions; afterwards ``verify_project().ok`` and the
    ``documents/`` view equals ``get_document().text``."""
    save_document(root, "atmosphere", "a", atmosphere_text)
    errors: list[BaseException] = []

    def worker(index: int) -> None:
        try:
            for i in range(6):
                while True:
                    current = get_document(root, "atmosphere", "a")
                    try:
                        patch_document(
                            root,
                            "atmosphere",
                            "a",
                            {"metadata": {"name": f"w{index} s{i}"}},
                            patch_format="merge_patch",
                            base_revision=current.revision.revision_id,
                        )
                        break
                    except RevisionConflictError:
                        continue
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert document_history(root, "atmosphere", "a").total == 1 + 4 * 6
    assert verify_project(root).ok
    view = (root / "documents" / "atmospheres" / "a.yaml").read_text("utf-8")
    assert view == get_document(root, "atmosphere", "a").text


def test_document_content_is_a_result_model() -> None:
    assert DocumentContent.model_fields["data"].is_required() is False
