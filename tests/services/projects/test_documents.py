"""WP-1.8 AC2: documents with validated saves, immutable revisions, history, diff, restore."""

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pytest

from orss.errors import (
    DocumentNotFoundError,
    InvalidDocumentNameError,
    InvalidProjectError,
    RevisionConflictError,
    RevisionNotFoundError,
)
from orss.services.projects import (
    diff_documents,
    document_history,
    get_document,
    list_documents,
    restore_revision,
    save_document,
    verify_project,
)
from orss.services.specs.documents import check_text, dump_text

from .conftest import FakeClock


def _rename(text: str, name: str) -> str:
    return text.replace("name: ", f"name: {name} / ", 1)


def test_save_creates_an_immutable_revision_with_hash_author_message_time(
    root: Path, scene_text: str, clock: FakeClock
) -> None:
    """AC2: content hash (SHA-256 of canonical bytes), UTC timestamp, author, message."""
    result = save_document(
        root, "scene", "flat", scene_text, author="alice", message="initial", clock=clock
    )
    assert result.created
    rev = result.revision
    assert rev.number == 1
    assert rev.parent_id is None
    assert (rev.author, rev.message) == ("alice", "initial")
    stored = get_document(root, "scene", "flat")
    expected = hashlib.sha256(stored.text.encode("utf-8")).hexdigest()
    assert rev.text_hash == expected
    checked = check_text(stored.text, kind="scene")
    assert checked.spec is not None
    assert rev.content_hash == hashlib.sha256(dump_text(checked.spec).encode()).hexdigest()
    assert rev.size_bytes == len(stored.text.encode("utf-8"))
    assert rev.timestamp_utc.tzinfo is not None
    assert rev.timestamp_utc.utcoffset().total_seconds() == 0  # type: ignore[union-attr]
    assert rev.timestamp_utc.year == 2026
    assert stored.is_current
    assert (root / "revisions" / "objects" / f"{expected}.yaml").read_text("utf-8") == stored.text
    assert (root / "documents" / "scenes" / "flat.yaml").read_text("utf-8") == stored.text


def test_the_stored_text_is_canonical_and_valid(root: Path, scene_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    text = get_document(root, "scene", "flat").text
    assert check_text(text, kind="scene").ok
    save_document(root, "scene", "flat", text, base_revision=1)  # canonical form is a fixed point
    assert document_history(root, "scene", "flat").total == 1


def test_json_input_is_stored_as_canonical_yaml(root: Path, scene_text: str) -> None:
    import json

    from orss.services.specs.documents import parse_text

    data = parse_text(scene_text, "yaml").data
    a = save_document(root, "scene", "a", json.dumps(data), text_format="json")
    b = save_document(root, "scene", "b", scene_text)
    assert a.revision.content_hash == b.revision.content_hash
    c = save_document(root, "scene", "c", data)  # type: ignore[arg-type]
    assert c.revision.content_hash == a.revision.content_hash


def test_an_invalid_document_is_refused_and_nothing_is_saved(root: Path, scene_text: str) -> None:
    bad = scene_text.replace("kind: scene", "kind: scene\nsurprise: 1")
    refused = save_document(root, "scene", "flat", bad)
    assert not refused.valid
    assert not refused.created
    assert refused.revision is None
    assert refused.previous_revision_id is None
    assert "Nothing was saved" in refused.message
    assert any(i.path == "/surprise" for i in refused.issues)
    assert list_documents(root).documents == ()
    assert list((root / "revisions" / "objects").iterdir()) == []
    assert list((root / "revisions" / "scenes").iterdir()) == []
    assert not save_document(root, "scene", "flat", "a: [unclosed").valid
    wrong_kind = save_document(root, "sensor", "x", scene_text)
    assert not wrong_kind.valid
    assert any("expected a 'sensor'" in i.message for i in wrong_kind.issues)


def test_invalid_save_leaves_the_current_revision(root: Path, scene_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    refused = save_document(root, "scene", "flat", "kind: scene\n", base_revision=1)
    assert not refused.valid
    head = document_history(root, "scene", "flat").revisions[0]
    assert refused.previous_revision_id == head.revision_id  # names the revision left in place
    assert document_history(root, "scene", "flat").total == 1


def test_unchanged_content_creates_no_revision_and_says_so(root: Path, scene_text: str) -> None:
    first = save_document(root, "scene", "flat", scene_text, author="a")
    again = save_document(root, "scene", "flat", scene_text, base_revision=1, author="b")
    assert not again.created
    assert again.revision == first.revision
    assert "No change" in again.message
    assert "no revision was created" in again.message
    assert document_history(root, "scene", "flat").total == 1


def test_second_save_links_to_the_parent(root: Path, scene_text: str) -> None:
    first = save_document(root, "scene", "flat", scene_text)
    second = save_document(root, "scene", "flat", _rename(scene_text, "v2"), base_revision=1)
    assert second.created
    assert second.revision.number == 2
    assert second.revision.parent_id == first.revision.revision_id
    assert second.previous_revision_id == first.revision.revision_id
    assert second.revision.revision_id != first.revision.revision_id


def test_stale_base_is_a_conflict_naming_the_current_revision(root: Path, scene_text: str) -> None:
    first = save_document(root, "scene", "flat", scene_text)
    second = save_document(root, "scene", "flat", _rename(scene_text, "v2"), base_revision=1)
    with pytest.raises(RevisionConflictError) as info:
        save_document(
            root,
            "scene",
            "flat",
            _rename(scene_text, "v3"),
            base_revision=first.revision.revision_id,
        )
    assert info.value.current_revision_id == second.revision.revision_id
    assert info.value.current_number == 2
    assert second.revision.revision_id in str(info.value)
    assert "Nothing was saved" in str(info.value)
    assert document_history(root, "scene", "flat").total == 2


def test_existing_document_needs_a_base(root: Path, scene_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    with pytest.raises(RevisionConflictError, match="no base_revision"):
        save_document(root, "scene", "flat", _rename(scene_text, "x"))


def test_new_document_with_a_base_is_refused(root: Path, scene_text: str) -> None:
    with pytest.raises(DocumentNotFoundError, match="omit base_revision"):
        save_document(root, "scene", "flat", scene_text, base_revision=1)


def test_base_can_be_number_id_or_prefix(root: Path, scene_text: str) -> None:
    r1 = save_document(root, "scene", "flat", scene_text).revision
    r2 = save_document(
        root, "scene", "flat", _rename(scene_text, "2"), base_revision=r1.revision_id
    )
    r3 = save_document(
        root, "scene", "flat", _rename(scene_text, "3"), base_revision=r2.revision.revision_id[:10]
    )
    r4 = save_document(root, "scene", "flat", _rename(scene_text, "4"), base_revision=3)
    r5 = save_document(root, "scene", "flat", _rename(scene_text, "5"), base_revision="4")
    assert [r.revision.number for r in (r3, r4, r5)] == [3, 4, 5]


def test_unknown_base_is_not_found(root: Path, scene_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    for bad, match in [
        (7, "no revision 7"),
        ("deadbeef", "no revision with id"),
        ("zz", "not a revision number"),
    ]:
        with pytest.raises(RevisionNotFoundError, match=match):
            save_document(root, "scene", "flat", _rename(scene_text, "x"), base_revision=bad)
    with pytest.raises(RevisionNotFoundError, match="number"):
        save_document(root, "scene", "flat", _rename(scene_text, "x"), base_revision=1.5)  # type: ignore[arg-type]
    with pytest.raises(RevisionNotFoundError):
        save_document(root, "scene", "flat", _rename(scene_text, "x"), base_revision=True)  # type: ignore[arg-type]


def test_get_old_revision_and_missing_document(root: Path, scene_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    save_document(root, "scene", "flat", _rename(scene_text, "v2"), base_revision=1)
    old = get_document(root, "scene", "flat", revision=1)
    assert not old.is_current
    assert "v2" not in old.text
    assert get_document(root, "scene", "flat", revision=2).is_current
    with pytest.raises(DocumentNotFoundError, match=r"existing scene documents: 'flat'"):
        get_document(root, "scene", "nope")
    with pytest.raises(InvalidProjectError, match="document kind must be one of"):
        get_document(root, "scenes", "flat")


def test_list_and_history(root: Path, scene_text: str, sensor_text: str, clock: FakeClock) -> None:
    save_document(root, "sensor", "uav", sensor_text, clock=clock)
    save_document(root, "scene", "b", scene_text, clock=clock)
    save_document(root, "scene", "a", scene_text, clock=clock)
    save_document(
        root,
        "scene",
        "a",
        _rename(scene_text, "2"),
        base_revision=1,
        clock=clock,
        author="z",
        message="m2",
    )
    listing = list_documents(root)
    assert [(d.kind, d.name, d.revision_count) for d in listing.documents] == [
        ("scene", "a", 2),
        ("scene", "b", 1),
        ("sensor", "uav", 1),
    ]
    assert [d.name for d in list_documents(root, "sensor").documents] == ["uav"]
    history = document_history(root, "scene", "a")
    assert [r.number for r in history.revisions] == [2, 1]
    assert history.total == 2
    assert history.revisions[0].author == "z"
    assert [r.number for r in document_history(root, "scene", "a", limit=1).revisions] == [2]
    assert document_history(root, "scene", "a", limit=1).total == 2
    for bad in (0, -1, True, "2"):
        with pytest.raises(InvalidProjectError, match="limit"):
            document_history(root, "scene", "a", limit=bad)  # type: ignore[arg-type]
    with pytest.raises(DocumentNotFoundError):
        document_history(root, "scene", "zzz")


def test_author_and_message_are_checked(root: Path, scene_text: str) -> None:
    for kwargs, match in [
        ({"author": ""}, "must not be empty"),
        ({"author": "a\nb"}, "control"),
        ({"author": "x" * 201}, "at most 200"),
        ({"author": 3}, "must be a string"),
        ({"message": "m" * 2001}, "at most 2000"),
        ({"message": "bad\x00"}, "control"),
        ({"message": "\ud800"}, "control"),
    ]:
        with pytest.raises(InvalidProjectError, match=match):
            save_document(root, "scene", "flat", scene_text, **kwargs)  # type: ignore[arg-type]
    ok = save_document(root, "scene", "flat", scene_text, message="line1\nline2\tx")
    assert ok.revision.message == "line1\nline2\tx"


def test_invalid_names_never_reach_the_disk(root: Path, scene_text: str) -> None:
    for name in ("../evil", "Con", "a b"):
        with pytest.raises(InvalidDocumentNameError):
            save_document(root, "scene", name, scene_text)
    assert not any((root.parent / "evil").exists() for _ in [0])


def test_diff_is_structured_by_json_pointer_and_textual(root: Path, scene_text: str) -> None:
    from orss.services.specs.documents import parse_text

    save_document(root, "scene", "flat", scene_text)
    data = parse_text(scene_text, "yaml").data
    assert isinstance(data, dict)
    data["metadata"] = {"name": "Renamed", "references": ["doi:10.0/x"]}  # description removed
    save_document(root, "scene", "flat", data, base_revision=1)  # type: ignore[arg-type]
    diff = diff_documents(root, "scene", "flat", 1)
    assert not diff.identical
    by_path = {c.path: c for c in diff.changes}
    assert by_path["/metadata/name"].op == "changed"
    assert by_path["/metadata/name"].after == "Renamed"
    assert by_path["/metadata/references"].op == "added"
    assert by_path["/metadata/references"].after == ["doi:10.0/x"]
    assert by_path["/metadata/references"].before is None
    assert by_path["/metadata/description"].op == "removed"
    assert by_path["/metadata/description"].after is None
    assert "-  name:" in diff.unified_diff
    assert "+  name: Renamed" in diff.unified_diff
    assert diff.unified_diff.startswith("--- scenes/flat.yaml@1\n+++ scenes/flat.yaml@2\n")
    assert diff.from_revision.number == 1
    assert diff.to_revision.number == 2


def test_diff_of_a_revision_with_itself_is_identical(root: Path, scene_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    diff = diff_documents(root, "scene", "flat", 1, 1)
    assert diff.identical
    assert diff.changes == ()
    assert diff.unified_diff == ""


def test_diff_removed_values_and_lists(root: Path, atmosphere_text: str) -> None:
    from orss.services.projects.documents import _changes

    out: list = []
    _changes(
        {"a": 1, "b": [1, 2, 3], "c": {"d": True}}, {"b": [1, 5], "c": {"d": 1}, "e": 0}, "", out
    )
    got = {(c.op, c.path) for c in out}
    assert got == {
        ("removed", "/a"),
        ("changed", "/b/1"),
        ("removed", "/b/2"),
        ("changed", "/c/d"),  # True is not 1
        ("added", "/e"),
    }
    out = []
    _changes({"a/b": {"~": 1}}, {"a/b": {"~": 2}}, "", out)
    assert out[0].path == "/a~1b/~0"  # RFC 6901 escaping
    out = []
    _changes([1], [1, 2], "", out)
    assert [(c.op, c.path) for c in out] == [("added", "/1")]
    out = []
    _changes({"x": 1}, {"x": 1.0}, "", out)
    assert out == []


def test_restore_creates_a_new_revision_equal_to_the_old_one(root: Path, scene_text: str) -> None:
    first = save_document(root, "scene", "flat", scene_text).revision
    save_document(root, "scene", "flat", _rename(scene_text, "v2"), base_revision=1)
    restored = restore_revision(root, "scene", "flat", 1, author="bob")
    assert restored.created
    assert restored.revision.number == 3
    assert restored.revision.content_hash == first.content_hash
    assert restored.revision.restored_from == first.revision_id
    assert restored.revision.revision_id != first.revision_id
    assert restored.revision.message == "Restore revision 1"
    assert document_history(root, "scene", "flat").total == 3
    assert get_document(root, "scene", "flat").text == get_document(root, "scene", "flat", 1).text
    assert "Restored" in restored.message


def test_restore_of_the_current_content_is_a_no_op(root: Path, scene_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    result = restore_revision(root, "scene", "flat", 1)
    assert not result.created
    assert "No change" in result.message


def test_restore_can_require_a_base(root: Path, scene_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    save_document(root, "scene", "flat", _rename(scene_text, "v2"), base_revision=1)
    with pytest.raises(RevisionConflictError):
        restore_revision(root, "scene", "flat", 1, base_revision=1)
    assert restore_revision(root, "scene", "flat", 1, base_revision=2).created
    with pytest.raises(RevisionNotFoundError):
        restore_revision(root, "scene", "flat", 99)


def test_restore_revalidates(root: Path, scene_text: str) -> None:
    """An old run revision whose scene reference no longer exists cannot be restored blindly."""
    save_document(root, "scene", "flat", scene_text)
    run = (
        "kind: run\nschema_version: 0\nscene: {path: scenes/flat.yaml}\n"
        "sensor: {preset: sentinel2a_msi}\natmosphere: {preset: us_standard_clear}\nseed: 1\n"
    )
    save_document(root, "run", "r", run)
    save_document(root, "run", "r", run.replace("seed: 1", "seed: 2"), base_revision=1)
    # Make revision 1's referenced scene vanish by pointing the run at a missing one.
    (root / "revisions" / "scenes" / "flat").rename(root / "revisions" / "scenes" / "hidden_flat")
    refused = restore_revision(root, "run", "r", 1)
    assert not refused.valid
    assert not refused.created
    assert any("no scene document 'flat'" in i.message for i in refused.issues)
    assert "revision 1 was not restored" in refused.message


def test_verify_project_ok_and_repairs_the_view(root: Path, scene_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    assert verify_project(root).ok
    view = root / "documents" / "scenes" / "flat.yaml"
    view.write_text("tampered")
    result = verify_project(root)
    assert not result.ok
    assert "does not match the current revision 1" in result.problems[0]
    assert verify_project(root, repair_views=True).repaired == ("documents/scenes/flat.yaml",)
    assert verify_project(root).ok
    view.unlink()
    assert not verify_project(root).ok
    assert verify_project(root, repair_views=True).repaired


def test_clock_is_injected_and_utc(root: Path, scene_text: str) -> None:
    fixed = datetime(2030, 5, 6, 7, 8, 9, tzinfo=UTC)
    result = save_document(root, "scene", "flat", scene_text, clock=lambda: fixed)
    assert result.revision.timestamp_utc == fixed


def test_unusual_kinds_and_roots(root: Path) -> None:
    with pytest.raises(InvalidProjectError):
        list_documents(root, "nonsense")
    with pytest.raises(InvalidProjectError):
        get_document(root, 5, "x")  # type: ignore[arg-type]
