"""Hand edits of documents/, the users of a document, warnings on a snapshot, patch retries."""

from pathlib import Path
from typing import Any

import pytest

from orss.errors import DocumentEditedError, DocumentNotFoundError, RevisionConflictError
from orss.services.projects import (
    create_project,
    discard_document_edit,
    document_history,
    documents,
    file_edits,
    get_document,
    patch_document,
    restore_revision,
    runs_using,
    save_document,
    snapshot_run,
    take_in_edits,
)

SCENE = """\
kind: scene
schema_version: 0
sun: {type: angles, solar_zenith_deg: 30, solar_azimuth_deg: 180}
ground: {material: soil}
materials:
  soil: {reflectance: {type: constant, value: 0.2}}
"""
RUN = """\
kind: run
schema_version: 0
scene: {path: scenes/main.yaml}
sensor: {preset: sentinel2a_msi}
atmosphere: {preset: us_standard_clear}
seed: 1
"""


@pytest.fixture
def root(tmp_path: Path) -> Path:
    create_project(tmp_path / "p", "P")
    assert save_document(tmp_path / "p", "scene", "main", SCENE).created
    return tmp_path / "p"


def _view(root: Path, name: str = "main") -> Path:
    return root / "documents" / "scenes" / f"{name}.yaml"


def _hand_edit(root: Path, zenith: str = "20.0") -> str:
    text = (
        _view(root)
        .read_text("utf-8")
        .replace("solar_zenith_deg: 30,", f"solar_zenith_deg: {zenith},")
    )
    _view(root).write_text(f"# mine\n{text}", "utf-8")
    return _view(root).read_text("utf-8")


def _change(root: Path, **kwargs: Any) -> None:
    patch_document(
        root,
        "scene",
        "main",
        {"sun": {"solar_azimuth_deg": 90}},
        patch_format="merge_patch",
        **kwargs,
    )


@pytest.mark.parametrize("dry_run", [False, True])
def test_no_save_overwrites_a_hand_edit(root: Path, dry_run: bool) -> None:
    edited = _hand_edit(root)
    with pytest.raises(DocumentEditedError, match="take_in_edits"):
        _change(root, dry_run=dry_run)
    with pytest.raises(DocumentEditedError):
        save_document(
            root, "scene", "main", SCENE.replace("0.2", "0.3"), base_revision=1, dry_run=dry_run
        )
    assert _view(root).read_text("utf-8") == edited
    [found] = file_edits(root)
    assert (found.kind, found.name, found.revision, found.holds_revision) == (
        "scene",
        "main",
        1,
        None,
    )


def test_a_restore_does_not_overwrite_a_hand_edit(root: Path) -> None:
    _change(root)
    text = _view(root).read_text("utf-8")
    _view(root).write_text(text + "# mine\n", "utf-8")
    with pytest.raises(DocumentEditedError):
        restore_revision(root, "scene", "main", 1)


def test_take_in_makes_the_edit_a_revision(root: Path) -> None:
    edited = _hand_edit(root)
    saved = take_in_edits(root, "scene", "main", author="me")
    assert saved.created
    assert saved.revision is not None
    assert saved.revision.number == 2
    assert "solar_zenith_deg: 20.0" in get_document(root, "scene", "main").text
    kept = [p.read_text("utf-8") for p in (root / "revisions" / "objects").iterdir()]
    assert edited in kept
    assert file_edits(root) == ()
    assert not take_in_edits(root, "scene", "main").created


def test_an_edit_of_comments_only_is_taken_in_as_a_revision(root: Path) -> None:
    """WP-2.0c: a comment-only edit is kept, and means what it meant before."""
    _view(root).write_text("# note\n" + _view(root).read_text("utf-8"), "utf-8")
    saved = take_in_edits(root, "scene", "main")
    assert saved.created
    assert saved.revision is not None
    assert (
        saved.revision.content_hash
        == document_history(root, "scene", "main").revisions[1].content_hash
    )
    assert file_edits(root) == ()
    assert _view(root).read_text("utf-8").startswith("# note\n")


def test_an_edit_of_line_ends_only_is_no_revision(root: Path) -> None:
    """WP-2.0c: line ends are normalised, so a CRLF copy of the file is no change."""
    _view(root).write_bytes(_view(root).read_bytes().replace(b"\n", b"\r\n"))
    saved = take_in_edits(root, "scene", "main")
    assert not saved.created
    assert file_edits(root) == ()
    assert b"\r" not in _view(root).read_bytes()


def test_an_invalid_edit_is_reported_and_left(root: Path) -> None:
    edited = _hand_edit(root, "120")
    result = take_in_edits(root, "scene", "main")
    assert not result.valid
    assert result.issues[0].path == "/sun/solar_zenith_deg"
    assert _view(root).read_text("utf-8") == edited


def test_discard_puts_the_revision_back_and_keeps_the_text(root: Path) -> None:
    edited = _hand_edit(root)
    result = discard_document_edit(root, "scene", "main")
    assert "revisions/objects" in result.message
    assert _view(root).read_text("utf-8") == get_document(root, "scene", "main").text
    assert edited in [p.read_text("utf-8") for p in (root / "revisions" / "objects").iterdir()]
    assert "No change" in discard_document_edit(root, "scene", "main").message


def test_a_file_written_by_hand_is_not_overwritten_and_can_be_taken_in(root: Path) -> None:
    _view(root, "new").write_text(SCENE, "utf-8")
    with pytest.raises(DocumentEditedError):
        save_document(root, "scene", "new", SCENE.replace("0.2", "0.3"))
    [found] = file_edits(root)
    assert found.revision is None
    assert take_in_edits(root, "scene", "new").created
    with pytest.raises(DocumentNotFoundError):
        take_in_edits(root, "scene", "absent")


def test_an_old_copy_is_replaced_and_said_so(root: Path) -> None:
    old = _view(root).read_bytes()  # byte for byte: Windows would rewrite the line ends
    _change(root)
    _view(root).write_bytes(old)
    [found] = file_edits(root)
    assert found.holds_revision == 1
    saved = save_document(root, "scene", "main", SCENE.replace("0.2", "0.3"), base_revision=2)
    assert [w.code for w in saved.warnings] == ["view_replaced"]


def test_runs_using_names_only_the_runs_that_refer(root: Path) -> None:
    assert save_document(root, "run", "uses", RUN).created
    assert save_document(root, "scene", "other", SCENE).created
    assert save_document(root, "run", "else", RUN.replace("main", "other")).created
    assert runs_using(root, "scene", "main") == ("uses",)
    assert runs_using(root, "sensor", "main") == ()
    assert runs_using(root, "run", "uses") == ()


def test_a_snapshot_carries_warnings_and_so_does_its_failure(root: Path) -> None:
    high = SCENE.replace("solar_zenith_deg: 30", "solar_zenith_deg: 85")
    assert save_document(root, "scene", "main", high, base_revision=1).created
    assert save_document(root, "run", "main", RUN).created
    assert [w.code for w in snapshot_run(root, "main").warnings] == ["high_zenith"]


def test_a_missing_mesh_warns_and_a_present_one_does_not(root: Path) -> None:
    meshed = SCENE + (
        "objects:\n  o: {geometry: {type: mesh, path: meshes/a.obj}, material: soil, "
        "semantic_class: x, instance_id: 1}\n"
    )
    saved = save_document(root, "scene", "main", meshed, base_revision=1)
    assert [w.code for w in saved.warnings] == ["mesh_not_found"]
    mesh = root / "documents" / "scenes" / "meshes" / "a.obj"
    mesh.parent.mkdir()
    mesh.write_text("v 0 0 0\n", "utf-8")
    again = save_document(root, "scene", "other", meshed)
    assert again.warnings == ()


def test_a_patch_without_a_base_is_applied_again_after_a_lost_race(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = documents._patch_once
    calls: list[int] = []

    def lose_once(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        if len(calls) == 1:
            raise RevisionConflictError("lost", current_revision_id="x", current_number=2)
        return real(*args, **kwargs)

    monkeypatch.setattr(documents, "_patch_once", lose_once)
    _change(root)
    assert len(calls) == 2
    calls.clear()
    with pytest.raises(RevisionConflictError):
        _change(root, base_revision=2)
