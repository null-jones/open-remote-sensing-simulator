"""WP-1.8c item 7: saves compare with the head instead of reading the history; history,
document and project listings are paginated; one damaged document does not hide the others."""

from pathlib import Path

import pytest

from orss.errors import InvalidProjectError
from orss.services.projects import _store as store
from orss.services.projects import (
    create_project,
    describe_project,
    document_history,
    list_documents,
    list_projects,
    patch_document,
    restore_revision,
    save_document,
)
from orss.services.projects import documents as documents_module


@pytest.fixture
def seven(root: Path, atmosphere_text: str) -> Path:
    save_document(root, "atmosphere", "a", atmosphere_text)
    for i in range(2, 8):
        patch_document(
            root, "atmosphere", "a", {"metadata": {"name": f"n{i}"}}, patch_format="merge_patch"
        )
    return root


def test_history_pages_newest_first_with_cursor_and_total(seven: Path) -> None:
    first = document_history(seven, "atmosphere", "a", limit=3)
    assert [r.number for r in first.revisions] == [7, 6, 5]
    assert first.total == 7
    assert first.next_cursor == 5
    second = document_history(seven, "atmosphere", "a", limit=3, before=first.next_cursor)
    assert [r.number for r in second.revisions] == [4, 3, 2]
    assert second.next_cursor == 2
    last = document_history(seven, "atmosphere", "a", limit=3, before=second.next_cursor)
    assert [r.number for r in last.revisions] == [1]
    assert last.next_cursor is None
    whole = document_history(seven, "atmosphere", "a", limit=7)
    assert [r.number for r in whole.revisions] == [7, 6, 5, 4, 3, 2, 1]
    assert whole.next_cursor is None
    assert document_history(seven, "atmosphere", "a", before=100).revisions[0].number == 7
    assert document_history(seven, "atmosphere", "a", before=1).revisions == ()


def test_history_default_page_is_bounded(root: Path, atmosphere_text: str) -> None:
    save_document(root, "atmosphere", "a", atmosphere_text)
    assert document_history(root, "atmosphere", "a").next_cursor is None
    with pytest.raises(InvalidProjectError, match="1 to 1000"):
        document_history(root, "atmosphere", "a", limit=1001)


def test_history_reads_only_the_page(seven: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Item 7: the cost of a page is the page, not the length of the history."""
    reads: list[int] = []
    real = store.read_record

    def counting(layout: store.Layout, kind: str, name: str, number: int):  # type: ignore[no-untyped-def]
        reads.append(number)
        return real(layout, kind, name, number)

    monkeypatch.setattr(store, "read_record", counting)
    document_history(seven, "atmosphere", "a", limit=2)
    # the head (read to find it), then the page's other records and one more for the parent link
    assert sorted(reads) == [5, 6, 7]


def test_history_checks_the_parent_links_inside_the_page(seven: Path) -> None:
    import json

    from orss.errors import CorruptRevisionError
    from orss.services.projects._store import _record_id

    path = seven / "revisions" / "atmospheres" / "a" / "000005.json"
    data = json.loads(path.read_text())
    data.pop("revision_id")
    data["parent_id"] = "f" * 64
    data["revision_id"] = _record_id(data)
    path.write_text(json.dumps(data))
    with pytest.raises(CorruptRevisionError, match="altered"):
        document_history(seven, "atmosphere", "a", limit=3)  # 7, 6, 5 and the link 5 -> 4


def test_a_save_compares_the_base_with_the_head_without_reading_history(
    seven: Path, atmosphere_text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 7: a save at 100,000 revisions took 6.6 s because the base was resolved by reading
    every record. With a number or a full id the history is not read at all."""

    def forbidden(*_a: object, **_k: object) -> None:
        raise AssertionError("the whole history was read")

    monkeypatch.setattr(store, "read_history", forbidden)
    monkeypatch.setattr(documents_module, "read_history", forbidden)
    head = document_history(seven, "atmosphere", "a", limit=1).revisions[0]
    for how in ("id", "number", "text number", "upper id"):
        base: str | int = {
            "id": head.revision_id,
            "number": head.number,
            "text number": str(head.number),
            "upper id": head.revision_id.upper(),
        }[how]
        patched = patch_document(
            seven,
            "atmosphere",
            "a",
            {"metadata": {"name": f"by {how}"}},
            patch_format="merge_patch",
            base_revision=base,
        )
        assert patched.saved
        head = patched.revision  # type: ignore[assignment]
    text = list_documents(seven).documents[0]
    assert text.revision_count == head.number  # also without reading the history


def test_listing_uses_the_head_number_not_the_history(
    seven: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads: list[int] = []
    real = store.read_record

    def counting(layout: store.Layout, kind: str, name: str, number: int):  # type: ignore[no-untyped-def]
        reads.append(number)
        return real(layout, kind, name, number)

    monkeypatch.setattr(store, "read_record", counting)
    listing = list_documents(seven)
    assert listing.documents[0].revision_count == 7
    assert reads == [7]
    assert describe_project(seven).revision_total == 7
    assert reads == [7, 7]


# ---------------------------------------------------------------------- documents


@pytest.fixture
def many(root: Path, scene_text: str, sensor_text: str) -> Path:
    for n in ("c", "a", "b"):
        save_document(root, "scene", n, scene_text)
    for n in ("y", "x"):
        save_document(root, "sensor", n, sensor_text)
    return root


def test_documents_paginate_by_kind_then_name(many: Path) -> None:
    page = list_documents(many, limit=2)
    assert [(d.kind, d.name) for d in page.documents] == [("scene", "a"), ("scene", "b")]
    assert page.total == 5
    assert page.next_cursor == "scene/b"
    seen = [(d.kind, d.name) for d in page.documents]
    while page.next_cursor:
        page = list_documents(many, limit=2, after=page.next_cursor)
        assert page.total == 5
        seen += [(d.kind, d.name) for d in page.documents]
    assert seen == [
        ("scene", "a"),
        ("scene", "b"),
        ("scene", "c"),
        ("sensor", "x"),
        ("sensor", "y"),
    ]
    assert list_documents(many, "sensor", limit=1).next_cursor == "sensor/x"
    assert list_documents(many, "run").documents == ()


@pytest.mark.parametrize("after", ["", "nokind", "run/x", "planet/x"])
def test_a_bad_document_cursor_is_refused_or_empty(many: Path, after: str) -> None:
    if after in ("", "nokind", "planet/x"):
        with pytest.raises(InvalidProjectError):
            list_documents(many, after=after)
    else:
        assert list_documents(many, after=after).documents == ()


def test_one_damaged_document_does_not_break_the_listing(many: Path) -> None:
    (many / "revisions" / "scenes" / "b" / "000001.json").write_text("{broken")
    listing = list_documents(many)
    by_name = {(d.kind, d.name): d for d in listing.documents}
    assert len(by_name) == 5
    assert by_name[("scene", "b")].problem is not None
    assert "damaged" in by_name[("scene", "b")].problem  # type: ignore[operator]
    assert by_name[("scene", "b")].current is None
    assert by_name[("scene", "b")].revision_count is None
    healthy = [d for d in listing.documents if d.problem is None]
    assert len(healthy) == 4
    assert all(d.revision_count == 1 for d in healthy)
    description = describe_project(many)
    assert any("scene 'b'" in p for p in description.problems)
    assert description.revision_total == 4


def test_restore_still_works_after_pagination_changes(seven: Path) -> None:
    assert restore_revision(seven, "atmosphere", "a", 1).revision.number == 8  # type: ignore[union-attr]


# ---------------------------------------------------------------------- projects


def test_list_projects_skips_non_projects_before_applying_the_limit(tmp_path: Path) -> None:
    """Item 7: a real project was hidden behind 1,001 empty directories."""
    for i in range(1001):
        (tmp_path / f"a{i:04d}").mkdir()
    create_project(tmp_path / "zz_real", "Real")
    found = list_projects(tmp_path, limit=1000)
    assert [p.name for p in found.projects] == ["Real"]
    assert not found.truncated
    assert found.next_cursor is None


def test_list_projects_pages_with_truncated_and_cursor(tmp_path: Path) -> None:
    for name in ("p3", "p1", "p5", "p2", "p4"):
        create_project(tmp_path / name, name)
    for i in range(30):
        (tmp_path / f"e{i:02d}").mkdir()  # not projects: never counted
    (tmp_path / ".hidden").mkdir()
    first = list_projects(tmp_path, limit=2)
    assert [p.name for p in first.projects] == ["p1", "p2"]
    assert first.truncated
    assert first.next_cursor == "p2"
    second = list_projects(tmp_path, limit=2, after=first.next_cursor)
    assert [p.name for p in second.projects] == ["p3", "p4"]
    third = list_projects(tmp_path, limit=2, after=second.next_cursor)
    assert [p.name for p in third.projects] == ["p5"]
    assert not third.truncated
    assert third.next_cursor is None
    exact = list_projects(tmp_path, limit=5)
    assert len(exact.projects) == 5
    assert not exact.truncated  # exactly the limit: nothing more to show


def test_unreadable_projects_count_towards_the_page_and_are_reported(tmp_path: Path) -> None:
    create_project(tmp_path / "good", "Good")
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "project.yaml").write_text("kind: nonsense\n")
    found = list_projects(tmp_path)
    assert [p.name for p in found.projects] == ["Good"]
    assert len(found.problems) == 1
    assert found.problems[0].startswith("bad:")
    assert list_projects(tmp_path, limit=1).truncated


@pytest.mark.parametrize("limit", [0, -1, 1001, True, "3", 2.5])
def test_bad_limits_are_refused(tmp_path: Path, limit: object) -> None:
    with pytest.raises(InvalidProjectError, match="limit must be an integer from 1 to 1000"):
        list_projects(tmp_path, limit=limit)  # type: ignore[arg-type]
