"""WP-1.8 AC2/AC6: damage to the store is detected by hash, never read as good data."""

import json
from pathlib import Path

import pytest

from orss.errors import CorruptRevisionError, RevisionNotFoundError
from orss.services.projects import (
    describe_project,
    diff_documents,
    document_history,
    get_document,
    list_documents,
    patch_document,
    restore_revision,
    save_document,
    verify_project,
)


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


def _blob(root: Path, number: int) -> Path:
    h = document_history(root, "scene", "flat").revisions[3 - number].content_hash
    return root / "revisions" / "objects" / f"{h}.yaml"


def _record(root: Path, number: int) -> Path:
    return root / "revisions" / "scenes" / "flat" / f"{number:06d}.json"


def test_a_corrupted_content_file_is_detected_by_its_hash(three: Path) -> None:
    blob = _blob(three, 2)
    data = bytearray(blob.read_bytes())
    data[10] ^= 0x01  # one flipped bit
    blob.write_bytes(bytes(data))
    with pytest.raises(CorruptRevisionError) as info:
        get_document(three, "scene", "flat", revision=2)
    message = str(info.value)
    assert blob.name in message
    assert "corrupted" in message
    assert "SHA-256" in message
    assert get_document(three, "scene", "flat", revision=1).revision.number == 1  # others intact
    with pytest.raises(CorruptRevisionError):
        diff_documents(three, "scene", "flat", 2, 3)
    problems = verify_project(three).problems
    assert len(problems) == 1
    assert blob.name in problems[0]


def test_a_missing_content_file_is_reported(three: Path) -> None:
    _blob(three, 3).unlink()
    with pytest.raises(CorruptRevisionError, match="missing"):
        get_document(three, "scene", "flat")
    with pytest.raises(CorruptRevisionError):
        restore_revision(three, "scene", "flat", 3)
    with pytest.raises(CorruptRevisionError):
        patch_document(three, "scene", "flat", [])


def test_a_corrupted_head_content_blocks_saving_unless_it_differs(
    three: Path, scene_text: str
) -> None:
    _blob(three, 3).write_bytes(b"garbage")
    # The head's recorded hash is compared without reading the file: a save of different
    # content is still possible and appends a good revision on top of the damaged one.
    result = save_document(
        three, "scene", "flat", scene_text.replace("Flat calibration", "Flat 9"), base_revision=3
    )
    assert result.revision.number == 4
    assert verify_project(three).ok is False


def test_a_tampered_record_is_detected(three: Path) -> None:
    path = _record(three, 2)
    data = json.loads(path.read_text("utf-8"))
    data["author"] = "mallory"
    path.write_text(json.dumps(data))
    with pytest.raises(CorruptRevisionError, match="hashes to"):
        document_history(three, "scene", "flat")
    with pytest.raises(CorruptRevisionError):
        get_document(three, "scene", "flat", revision=2)
    assert not verify_project(three).ok


def test_a_tampered_head_record_blocks_reads_and_saves(three: Path, scene_text: str) -> None:
    path = _record(three, 3)
    data = json.loads(path.read_text("utf-8"))
    data["message"] = "forged"
    path.write_text(json.dumps(data))
    with pytest.raises(CorruptRevisionError):
        get_document(three, "scene", "flat")
    with pytest.raises(CorruptRevisionError):
        save_document(three, "scene", "flat", scene_text, base_revision=3)


def test_unparseable_and_misplaced_records(three: Path) -> None:
    _record(three, 2).write_text("{not json")
    with pytest.raises(CorruptRevisionError, match="damaged"):
        document_history(three, "scene", "flat")
    _record(three, 2).write_text(json.dumps([1, 2]))
    with pytest.raises(CorruptRevisionError, match="damaged"):
        document_history(three, "scene", "flat")
    _record(three, 2).write_text(json.dumps({"revision_id": "0" * 64, "x": 1}))
    with pytest.raises(CorruptRevisionError, match="damaged"):
        document_history(three, "scene", "flat")


def test_a_record_copied_to_another_slot_is_detected(three: Path) -> None:
    _record(three, 1).write_bytes(_record(three, 2).read_bytes())
    with pytest.raises(CorruptRevisionError, match="describes scene 'flat' revision 2, not"):
        document_history(three, "scene", "flat")


def test_a_record_with_invalid_fields_is_detected(three: Path) -> None:
    from orss.services.projects._store import _record_id

    path = _record(three, 3)
    data = json.loads(path.read_text("utf-8"))
    data.pop("revision_id")
    data["content_hash"] = "nothex"
    data["revision_id"] = _record_id(data)  # a consistent forgery still fails the field rules
    path.write_text(json.dumps(data))
    with pytest.raises(CorruptRevisionError, match="content_hash"):
        get_document(three, "scene", "flat")


def test_a_gap_in_the_sequence_is_detected(three: Path) -> None:
    _record(three, 2).unlink()
    with pytest.raises(CorruptRevisionError, match="not a continuous sequence"):
        document_history(three, "scene", "flat")
    with pytest.raises(CorruptRevisionError, match=r"000002\.json"):
        get_document(three, "scene", "flat")
    assert not verify_project(three).ok


def test_a_broken_parent_link_is_detected(three: Path) -> None:
    from orss.services.projects._store import _record_id

    path = _record(three, 2)
    data = json.loads(path.read_text("utf-8"))
    data.pop("revision_id")
    data["parent_id"] = "f" * 64  # re-signed, but the parent is not revision 1
    data["revision_id"] = _record_id(data)
    path.write_text(json.dumps(data))
    with pytest.raises(CorruptRevisionError, match=r"history was altered|names parent"):
        document_history(three, "scene", "flat")


def test_other_documents_are_unaffected(three: Path, atmosphere_text: str) -> None:
    save_document(three, "atmosphere", "clear", atmosphere_text)
    _record(three, 2).write_text("x")
    assert get_document(three, "atmosphere", "clear").revision.number == 1
    assert verify_project(three).revisions_checked == 1
    # Listing reads only each head (so it stays fast with long histories); damage to an older
    # record is found by verify_project, shown above, and by reading that revision.
    assert list_documents(three).documents[0].problem is None
    _record(three, 3).write_text("x")
    # One damaged document does not break the listing of the others (item 7): it is listed with
    # a problem.
    listing = list_documents(three)
    by_name = {d.name: d for d in listing.documents}
    assert by_name["clear"].problem is None
    assert by_name["flat"].problem is not None
    assert by_name["flat"].current is None
    assert describe_project(three).problems


def test_a_healed_blob_after_resave(three: Path, scene_text: str) -> None:
    """Saving content whose blob exists but is damaged replaces the blob (content addressing)."""
    first_blob = _blob(three, 1)
    first_blob.write_bytes(b"junk")
    save_document(three, "scene", "flat", scene_text, base_revision=3)  # equals revision 1 content
    assert verify_project(three).ok
    assert get_document(three, "scene", "flat", revision=1).text == first_blob.read_text("utf-8")


def test_revision_not_found_messages(three: Path) -> None:
    with pytest.raises(RevisionNotFoundError, match="numbered 1-3"):
        get_document(three, "scene", "flat", revision=0)
    with pytest.raises(RevisionNotFoundError, match="no revision 0"):
        get_document(three, "scene", "flat", revision="0")
