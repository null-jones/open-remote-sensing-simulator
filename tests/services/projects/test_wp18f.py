"""WP-1.8f: the project-store side of the review fixes (flags, delete races, busy hook,
snapshot validation, error leaks, pagination, result consistency, patch weighing, text checks,
the import surface and the mutation survivors)."""

import errno
import os
import shutil
import threading
from pathlib import Path
from typing import Any

import pytest

import orss.services as services
from orss import _os
from orss.errors import (
    DocumentEditedError,
    InvalidPatchError,
    InvalidProjectError,
    OrssError,
    ProjectBusyError,
    ProjectIOError,
    ProjectNotEmptyError,
    ProjectNotFoundError,
    RevisionConflictError,
    RevisionNotFoundError,
    SpecValidationError,
    UnsafePathError,
)
from orss.services.projects import (
    Workspace,
    apply_json_patch,
    apply_merge_patch,
    describe_project,
    diff_documents,
    document_history,
    get_document,
    list_documents,
    open_project,
    patch_document,
    resolve_in_project,
    restore_revision,
    save_document,
    snapshot_run,
    verify_project,
)
from orss.services.projects import _store as store
from orss.services.projects import documents as documents_module
from orss.services.projects.patching import parse_pointer
from orss.services.specs.serialization import MAX_DEPTH, MAX_NODES

RUN = """\
kind: run
schema_version: 0
scene: {path: scenes/flat.yaml}
sensor: {path: sensors/uav.yaml}
atmosphere: {preset: midlatitude_summer_clear}
seed: 3
outputs: [radiance]
"""
ROOT_USER = not hasattr(os, "geteuid") or os.geteuid() == 0


@pytest.fixture
def ws(tmp_path: Path) -> Workspace:
    return Workspace(tmp_path / "ws", create=True)


@pytest.fixture
def full(root: Path, scene_text: str, sensor_text: str) -> Path:
    save_document(root, "scene", "flat", scene_text)
    save_document(root, "sensor", "uav", sensor_text)
    save_document(root, "run", "main", RUN)
    return root


# ---------------------------------------------------------------------- item 1: flags


@pytest.mark.parametrize("value", ["false", "true", "", 1, 0, None, "no", [], 1.0])
def test_delete_force_must_be_a_boolean(ws: Workspace, scene_text: str, value: object) -> None:
    """W1: ``force="false"`` is truthy and used to delete a non-empty project."""
    ws.create("alpha", "Alpha")
    save_document(ws.path("alpha"), "scene", "flat", scene_text)
    with pytest.raises(InvalidProjectError, match="force"):
        ws.delete("alpha", force=value)  # type: ignore[arg-type]
    assert get_document(ws.path("alpha"), "scene", "flat").revision.number == 1


def test_every_boolean_argument_is_checked(
    ws: Workspace, root: Path, scene_text: str, tmp_path: Path
) -> None:
    save_document(root, "scene", "flat", scene_text)
    for bad in ("false", 1, None):
        with pytest.raises(InvalidProjectError, match="dry_run"):
            save_document(root, "scene", "flat", scene_text, dry_run=bad)  # type: ignore[arg-type]
        with pytest.raises(InvalidProjectError, match="dry_run"):
            patch_document(root, "scene", "flat", [], dry_run=bad)  # type: ignore[arg-type]
        with pytest.raises(InvalidProjectError, match="repair_views"):
            verify_project(root, repair_views=bad)  # type: ignore[arg-type]
        with pytest.raises(InvalidProjectError, match="filled"):
            diff_documents(root, "scene", "flat", 1, filled=bad)  # type: ignore[arg-type]
        with pytest.raises(InvalidProjectError, match="create"):
            Workspace(tmp_path / "w2", create=bad)  # type: ignore[arg-type]
    assert not (tmp_path / "w2").exists()


# ---------------------------------------------------------------------- items 2 and 3: delete


def test_a_save_that_returned_before_the_rename_is_counted(
    ws: Workspace, scene_text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """W2: the count happens after the rename, so a save landing between a check and the rename
    cannot vanish: here a save completes just before the rename and the delete refuses."""
    ws.create("alpha", "Alpha")
    directory = ws.path("alpha")
    real_rename = Path.rename
    done: list[bool] = []

    def rename(self: Path, target: str | os.PathLike[str]) -> Path:
        if self == directory and not done:
            done.append(True)
            save_document(directory, "scene", "flat", scene_text)  # lands before the rename
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(ProjectNotEmptyError, match="1 document"):
        ws.delete("alpha")
    monkeypatch.undo()
    assert get_document(ws.path("alpha"), "scene", "flat").revision.number == 1  # renamed back
    assert [p.name for p in ws.root.iterdir()] == ["alpha"]  # no trash left


def test_a_save_into_a_project_that_is_deleted_mid_save_fails_cleanly(
    ws: Workspace, scene_text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """W2: a save that writes its record after the delete's rename must not report success."""
    ws.create("alpha", "Alpha")
    directory = ws.path("alpha")
    real = store._write_hint

    def hint_then_delete(*args: object, **kwargs: object) -> None:
        real(*args, **kwargs)  # type: ignore[arg-type]
        ws.delete("alpha", force=True)  # gone right after the record was linked

    monkeypatch.setattr(store, "_write_hint", hint_then_delete)
    with pytest.raises(ProjectNotFoundError, match="deleted while this save"):
        save_document(directory, "scene", "flat", scene_text)
    monkeypatch.undo()
    assert list(ws.root.iterdir()) == []


def test_a_save_never_follows_the_project_to_the_name_a_delete_gives_it(
    ws: Workspace, scene_text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14e: Windows resolves a path by opening it and reading the name the handle has
    then. A delete renaming the project away in between must not hand the save the hidden name:
    what it wrote there would be removed although it was reported as saved."""
    ws.create("alpha", "Alpha")
    directory = ws.path("alpha")
    trash = ws.root / ".deleting-alpha-0"
    real = Path.resolve

    def renamed_while_resolving(self: Path, strict: bool = False) -> Path:
        if self == directory and directory.exists():
            directory.rename(trash)
            return trash
        return real(self, strict)

    monkeypatch.setattr(Path, "resolve", renamed_while_resolving)
    save_document(directory, "scene", "flat", scene_text)
    monkeypatch.undo()
    shutil.rmtree(trash, ignore_errors=True)  # the delete goes on: it had counted nothing
    assert get_document(directory, "scene", "flat").revision.number == 1


def test_a_project_path_is_built_from_the_name_given(
    ws: Workspace, scene_text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14e: with the project renamed away just before its path is resolved, the save says
    so instead of writing under the hidden name."""
    ws.create("alpha", "Alpha")
    directory = ws.path("alpha")
    trash = ws.root / ".deleting-alpha-0"
    real = Path.resolve

    def renamed_first(self: Path, strict: bool = False) -> Path:
        if self == directory.parent and directory.exists():
            directory.rename(trash)
        return real(self, strict)

    monkeypatch.setattr(Path, "resolve", renamed_first)
    with pytest.raises(ProjectNotFoundError):
        save_document(directory, "scene", "flat", scene_text)
    monkeypatch.undo()
    assert [p.name for p in ws.root.iterdir()] == [trash.name]
    assert not list(trash.rglob("*.json.tmp"))
    assert not list((trash / "revisions" / "scenes").iterdir())


TRIALS = 120


def test_a_concurrent_saver_never_loses_a_save_to_a_non_forced_delete(
    tmp_path: Path, scene_text: str
) -> None:
    """W2, ``TRIALS`` trials with a saver and a deleter released together, the deleter after a
    varying delay. Guarantee: a non-forced delete never succeeds when a save returned success
    (and then the project holds the document); a save that did not succeed raised an
    ``OrssError``."""
    ws = Workspace(tmp_path / "w", create=True)
    outcomes = {"saved_kept": 0, "deleted": 0}
    for trial in range(TRIALS):
        slug = f"p{trial}"
        ws.create(slug, slug)
        root = ws.path(slug)
        start = threading.Barrier(2)
        result: dict[str, object] = {}

        def saver(
            root: Path = root,
            start: threading.Barrier = start,
            result: dict[str, object] = result,
        ) -> None:
            start.wait()
            try:
                save_document(root, "scene", "flat", scene_text)
                result["save"] = "ok"
            except OrssError as exc:
                result["save"] = exc

        thread = threading.Thread(target=saver)
        thread.start()
        start.wait()
        for _ in range(trial % 40 * 200):  # a varying head start for the saver
            pass
        try:
            ws.delete(slug)
            deleted = True
        except ProjectNotEmptyError:
            deleted = False
        thread.join()
        if deleted:
            outcomes["deleted"] += 1
            assert result["save"] != "ok", f"trial {trial}: a successful save was deleted"
            assert isinstance(result["save"], OrssError)
            assert not (ws.root / slug).exists()
        else:
            outcomes["saved_kept"] += 1
            assert result["save"] == "ok"
            assert get_document(ws.path(slug), "scene", "flat").revision.number == 1
    assert sum(outcomes.values()) == TRIALS
    assert [p.name for p in ws.root.iterdir() if p.name.startswith(".deleting")] == []


def test_delete_asks_the_busy_hook_after_the_rename_and_before_the_removal(
    ws: Workspace, scene_text: str
) -> None:
    ws.create("alpha", "Alpha")
    seen: list[tuple[str, bool, bool]] = []

    def busy(slug: str) -> bool:
        seen.append((slug, (ws.root / slug).exists(), any(ws.root.glob(".deleting-alpha-*"))))
        return True

    save_document(ws.path("alpha"), "scene", "flat", scene_text)
    with pytest.raises(ProjectBusyError, match="in use") as info:
        ws.delete("alpha", force=True, busy=busy)
    assert info.value.code == "project_busy"
    assert seen == [("alpha", False, True)]  # renamed away, not yet removed
    assert get_document(ws.path("alpha"), "scene", "flat").revision.number == 1  # put back
    assert [p.name for p in ws.root.iterdir()] == ["alpha"]
    calls: list[str] = []
    result = ws.delete("alpha", force=True, busy=lambda slug: calls.append(slug) or False)
    assert (result.deleted, calls) == (True, ["alpha"])
    assert list(ws.root.iterdir()) == []


def test_the_busy_hook_is_not_asked_when_the_delete_is_refused_anyway(
    ws: Workspace, scene_text: str
) -> None:
    ws.create("alpha", "Alpha")
    save_document(ws.path("alpha"), "scene", "flat", scene_text)
    with pytest.raises(ProjectNotEmptyError):
        ws.delete("alpha", busy=lambda slug: pytest.fail("asked"))


def test_a_failing_busy_hook_puts_the_project_back(ws: Workspace) -> None:
    ws.create("alpha", "Alpha")

    def broken(slug: str) -> bool:
        raise RuntimeError("hook bug")

    with pytest.raises(RuntimeError, match="hook bug"):  # a bug is not hidden
        ws.delete("alpha", busy=broken)
    assert ws.open("alpha").slug == "alpha"


def test_delete_returns_a_result_model(ws: Workspace) -> None:
    ws.create("alpha", "Alpha")
    result = ws.delete("alpha")
    assert (result.slug, result.deleted, result.documents) == ("alpha", True, 0)
    assert type(result).model_validate_json(result.model_dump_json()) == result


# ---------------------------------------------------------------------- item 5: snapshot


def test_snapshot_run_refuses_an_inconsistent_pinned_set(full: Path) -> None:
    snapshot_run(full, "main")  # consistent now
    narrow = [
        {
            "op": "replace",
            "path": "/materials/grass/reflectance",
            "value": {"type": "tabulated", "wavelength_nm": [500, 600], "values": [0.1, 0.2]},
        }
    ]
    patched = patch_document(full, "scene", "flat", narrow)
    assert patched.saved  # a scene on its own is valid; only the run's set is not
    with pytest.raises(SpecValidationError) as info:
        snapshot_run(full, "main")
    assert info.value.issues
    assert all(i.is_error for i in info.value.issues)


def test_snapshot_run_that_keeps_changing_raises_a_conflict(
    full: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = documents_module.head_revision

    def moving(layout: store.Layout, kind: str, name: str):  # type: ignore[no-untyped-def]
        info = real(layout, kind, name)
        if kind == "run" and info is not None:
            return info.model_copy(update={"revision_id": "f" * 64})
        return info

    monkeypatch.setattr(documents_module, "head_revision", moving)
    with pytest.raises(RevisionConflictError, match="kept changing") as caught:
        snapshot_run(full, "main")
    assert caught.value.current_number == 1


def test_snapshot_retries_when_a_pinned_document_changes(
    full: Path, scene_text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = documents_module._check_pinned_set
    calls: list[int] = []

    def check(layout: store.Layout, run: object, pins: object) -> object:
        found = real(layout, run, pins)  # type: ignore[arg-type]
        if not calls:
            save_document(
                full, "scene", "flat", scene_text.replace("Flat calibration", "X"), base_revision=1
            )
        calls.append(1)
        return found

    monkeypatch.setattr(documents_module, "_check_pinned_set", check)
    snap = snapshot_run(full, "main")
    assert len(calls) == 2
    assert snap.scene.revision is not None
    assert snap.scene.revision.number == 2


# ---------------------------------------------------------------------- item 6: leaks


@pytest.mark.skipif(ROOT_USER, reason="root and Windows ignore permissions")
def test_resolve_in_project_wraps_permission_errors(root: Path) -> None:
    (root / "outputs" / "a").mkdir()
    (root / "outputs" / "a").chmod(0o000)
    try:
        with pytest.raises(ProjectIOError) as info:
            resolve_in_project(root, "outputs", "a/b/c")
    finally:
        (root / "outputs" / "a").chmod(0o755)
    assert isinstance(info.value.__cause__, PermissionError)
    assert str(root) not in str(info.value)


def test_resolve_in_project_bounds_the_path_before_the_system_sees_it(root: Path) -> None:
    with pytest.raises(UnsafePathError, match="at most 16 components"):
        resolve_in_project(root, "outputs", "/".join(["d"] * 17))
    with pytest.raises(UnsafePathError, match="1024 characters"):
        resolve_in_project(root, "outputs", "/".join(["a" * 120] * 9))
    assert resolve_in_project(root, "outputs", "/".join(["d"] * 16)).name == "d"


@pytest.mark.skipif(ROOT_USER, reason="root and Windows ignore permissions")
def test_an_unreadable_record_is_a_project_io_error(root: Path, scene_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    record = root / "revisions" / "scenes" / "flat" / "000001.json"
    record.chmod(0o000)
    try:
        with pytest.raises(ProjectIOError) as info:
            get_document(root, "scene", "flat")
    finally:
        record.chmod(0o644)
    assert "revisions/scenes/flat/000001.json" in str(info.value)
    assert str(root) not in str(info.value)


@pytest.mark.skipif(ROOT_USER, reason="root and Windows ignore permissions")
def test_an_unreadable_content_file_is_a_project_io_error(root: Path, scene_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    head = document_history(root, "scene", "flat").revisions[0]
    blob = root / "revisions" / "objects" / f"{head.text_hash}.yaml"
    blob.chmod(0o000)
    try:
        with pytest.raises(ProjectIOError):
            get_document(root, "scene", "flat")
    finally:
        blob.chmod(0o644)


def test_a_path_like_whose_fspath_raises_is_an_invalid_project() -> None:
    class Hostile:
        def __fspath__(self) -> str:
            raise RuntimeError("boom")

    with pytest.raises(InvalidProjectError, match="__fspath__"):
        open_project(Hostile())  # type: ignore[arg-type]
    with pytest.raises(InvalidProjectError, match="__fspath__"):
        Workspace(Hostile())  # type: ignore[arg-type]


def test_messages_hold_no_absolute_paths(root: Path, ws: Workspace, tmp_path: Path) -> None:
    messages: list[str] = []
    for call in (
        lambda: open_project(tmp_path / "nothing"),
        lambda: open_project(tmp_path),
        lambda: ws.path("missing"),
        lambda: get_document(root, "scene", "missing"),
        lambda: ws.create("x", "X") and ws.create("x", "X"),
    ):
        with pytest.raises(OrssError) as info:
            call()
        messages.append(str(info.value))
    (root / "outputs").rmdir()
    with pytest.raises(OrssError) as damaged:
        open_project(root)
    messages.append(str(damaged.value))
    for text in messages:
        assert str(tmp_path) not in text, text


# ---------------------------------------------------------------------- item 7: workspace


def test_workspace_lists_only_directories_with_valid_slugs(ws: Workspace) -> None:
    from orss.services.projects import create_project

    ws.create("good", "Good")
    create_project(ws.root / "My Project", "Bad slug")  # a project, but not addressable
    create_project(ws.root / "UPPER", "Bad slug")
    create_project(ws.root / ".deleting-x-1", "Hidden")
    listed = ws.list()
    assert [p.slug for p in listed.projects] == ["good"]
    assert listed.total == 1
    assert listed.problems == ()


def test_workspace_results_never_carry_a_server_path(ws: Workspace, scene_text: str) -> None:
    ws.create("alpha", "Alpha")
    save_document(ws.path("alpha"), "scene", "flat", scene_text)
    results = [ws.open("alpha"), ws.describe("alpha"), ws.list()]
    results.append(ws.delete("alpha", force=True))  # type: ignore[arg-type]
    for result in results:
        assert str(ws.root) not in result.model_dump_json()


def test_workspace_errors_hide_the_root(ws: Workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    ws.create("alpha", "Alpha")
    (ws.root / "alpha" / "outputs").rmdir()
    with pytest.raises(OrssError) as info:
        ws.describe("alpha")
    assert str(ws.root) not in str(info.value)


def test_workspace_cursors_are_not_interchangeable_with_path_listings(
    ws: Workspace, tmp_path: Path
) -> None:
    from orss.services.projects import list_projects

    for slug in ("a", "b", "c"):
        ws.create(slug, slug)
    cursor = ws.list(limit=1).next_cursor
    assert cursor is not None
    with pytest.raises(InvalidProjectError, match="different listing"):
        list_projects(ws.root, cursor=cursor)


# ---------------------------------------------------------------------- item 8: consistency


def test_save_and_patch_agree_on_invalid_input(root: Path, scene_text: str) -> None:
    """Decision: invalid content is a result (``valid=False`` plus issues), never an exception,
    for save, patch and restore alike."""
    save_document(root, "scene", "flat", scene_text)
    saved = save_document(
        root,
        "scene",
        "flat",
        scene_text.replace("solar_zenith_deg: 35", "solar_zenith_deg: 400"),
        base_revision=1,
    )
    patched = patch_document(
        root, "scene", "flat", [{"op": "replace", "path": "/sun/solar_zenith_deg", "value": 400}]
    )
    for result in (saved, patched):
        assert not result.valid
        assert result.revision is None
        assert any(i.path == "/sun/solar_zenith_deg" for i in result.issues)
    assert patched.changed
    assert not patched.saved
    assert document_history(root, "scene", "flat").total == 1


def test_a_no_op_returns_the_head_revision_from_save_and_patch(root: Path, scene_text: str) -> None:
    first = save_document(root, "scene", "flat", scene_text)
    head = first.revision
    assert head is not None
    again = save_document(root, "scene", "flat", scene_text, base_revision=1)
    noop = patch_document(
        root, "scene", "flat", [{"op": "replace", "path": "/sun/solar_zenith_deg", "value": 35}]
    )
    assert again.revision == head
    assert noop.revision == head
    assert not noop.changed
    assert not noop.saved
    assert noop.valid
    dry = patch_document(root, "scene", "flat", [], dry_run=True)
    assert dry.revision == head
    assert not dry.changed
    merged = patch_document(root, "scene", "flat", {}, patch_format="merge_patch")
    assert (merged.changed, merged.revision) == (False, head)


def test_restore_of_invalid_content_is_a_result_too(root: Path, scene_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    save_document(root, "scene", "flat", scene_text.replace("Flat", "Other"), base_revision=1)
    assert restore_revision(root, "scene", "flat", 1).valid


# ---------------------------------------------------------------------- item 9: patch weight


def test_a_valid_saved_document_of_many_floats_can_be_patched() -> None:
    """The old weight (24 bytes per float) refused this document, which is 0.7 MB of JSON."""
    doc = {"values": [0.5] * 180_000}
    result = apply_json_patch(doc, [{"op": "add", "path": "/note", "value": "x"}])
    assert result["note"] == "x"
    assert len(result["values"]) == 180_000


def test_a_document_over_the_patch_limits_is_named(root: Path) -> None:
    doc = {"values": list(range(MAX_NODES + 10))}
    with pytest.raises(InvalidPatchError, match=r"scene 'big' is itself over the patch limits"):
        apply_json_patch(doc, [], label="scene 'big'")
    with pytest.raises(InvalidPatchError, match=r"scene 'big' is itself over"):
        apply_merge_patch(doc, {}, label="scene 'big'")


def test_growing_a_document_past_the_limit_names_it_and_its_size() -> None:
    doc = {"text": "x" * 3_000_000}
    ops = [{"op": "add", "path": "/more", "value": "y" * 1_500_000}]
    with pytest.raises(
        InvalidPatchError, match=r"scene 'flat' would have \d+ values and \d+ bytes"
    ):
        apply_json_patch(doc, ops, label="scene 'flat'")


# ---------------------------------------------------------------------- item 10: text, ids


@pytest.mark.parametrize(
    "char", ["\u200b", "\u200c", "\u200d", "\u2060", "\ufeff", "\U000e0041", "\u00ad", "\u202e"]
)
@pytest.mark.parametrize("field", ["author", "message"])
def test_invisible_characters_are_refused_in_author_and_message(
    root: Path, scene_text: str, field: str, char: str
) -> None:
    with pytest.raises(InvalidProjectError, match=field):
        save_document(root, "scene", "flat", scene_text, **{field: f"ab{char}cd"})  # type: ignore[arg-type]
    with pytest.raises(InvalidProjectError, match=field):
        patch_document(root, "scene", "flat", [], **{field: f"ab{char}cd"})  # type: ignore[arg-type]


def test_a_full_id_finds_an_old_revision_without_reading_the_history(
    full: Path, scene_text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for n in (2, 3, 4):
        save_document(
            full, "scene", "flat", scene_text.replace("Flat", f"V{n}"), base_revision=n - 1
        )
    old = document_history(full, "scene", "flat", limit=4).revisions[-1]  # revision 1

    def forbidden(*_a: object, **_k: object) -> None:
        raise AssertionError("the whole history was read")

    monkeypatch.setattr(store, "read_history", forbidden)
    assert get_document(full, "scene", "flat", revision=old.revision_id).revision.number == 1
    assert get_document(full, "scene", "flat", revision=old.revision_id.upper()).revision == old
    monkeypatch.undo()
    # a wrong or missing hint is only a hint: the scan still finds the revision
    hint_dir = full / "revisions" / "scenes" / "flat" / ".ids"
    (hint_dir / old.revision_id).write_text("3")  # points at the wrong record
    assert get_document(full, "scene", "flat", revision=old.revision_id).revision.number == 1
    (hint_dir / old.revision_id).write_text("junk")
    assert get_document(full, "scene", "flat", revision=old.revision_id).revision.number == 1
    (hint_dir / old.revision_id).unlink()
    assert get_document(full, "scene", "flat", revision=old.revision_id).revision.number == 1
    assert verify_project(full).ok  # the hints are not part of the integrity check
    assert list_documents(full).problems == ()


# ---------------------------------------------------------------------- item 11: surface


def test_services_exports_everything_adapters_need() -> None:
    import orss.services.projects as projects

    missing = set(projects.__all__) - set(services.__all__)
    assert not missing
    for name in ("Problem", "FieldError", "ServiceErrorInfo", "error_info", "Workspace"):
        assert name in services.__all__
        assert getattr(services, name) is not None
    assert services.resolve_in_project is projects.resolve_in_project
    assert services.check_slug is projects.check_slug
    assert services.Problem is projects.Problem


def test_services_getattr_caches_the_resolved_name() -> None:
    services.__dict__.pop("DocumentList", None)
    assert "DocumentList" not in vars(services)
    value = services.DocumentList
    assert vars(services)["DocumentList"] is value
    with pytest.raises(AttributeError):
        services.no_such_name  # noqa: B018


# ---------------------------------------------------------------------- item 12: survivors


def test_a_501_operation_patch_is_refused_and_500_is_accepted() -> None:
    ops = [{"op": "add", "path": "/k", "value": 1}] * 501
    with pytest.raises(InvalidPatchError, match="501 operations"):
        apply_json_patch({}, ops)
    assert apply_json_patch({}, ops[:500]) == {"k": 1}


def test_three_one_and_a_half_megabyte_adds_stop_at_operation_two() -> None:
    ops = [{"op": "add", "path": f"/s{i}", "value": "x" * 1_500_000} for i in range(3)]
    with pytest.raises(InvalidPatchError, match=r"operation 2 \(add\)"):
        apply_json_patch({}, ops)
    assert len(apply_json_patch({}, ops[:2])) == 2


def test_the_integer_digit_boundary() -> None:
    limit = 10**30
    with pytest.raises(InvalidPatchError, match="more than 30 digits"):
        apply_json_patch({}, [{"op": "add", "path": "/n", "value": limit}])
    with pytest.raises(InvalidPatchError, match="more than 30 digits"):
        apply_json_patch({}, [{"op": "add", "path": "/n", "value": -limit}])
    assert apply_json_patch({}, [{"op": "add", "path": "/n", "value": limit - 1}]) == {
        "n": limit - 1
    }


def _nested(levels: int) -> object:
    value: object = 1
    for _ in range(levels):
        value = [value]
    return value


def test_the_depth_boundary_of_an_added_value() -> None:
    # at "/x" the value sits one level down, so MAX_DEPTH - 1 more levels still fit
    assert apply_json_patch({}, [{"op": "add", "path": "/x", "value": _nested(MAX_DEPTH - 1)}])
    for levels in (MAX_DEPTH, MAX_DEPTH + 1, MAX_DEPTH + 2):
        with pytest.raises(InvalidPatchError, match="levels deep"):
            apply_json_patch({}, [{"op": "add", "path": "/x", "value": _nested(levels)}])


def test_a_trailing_tilde_is_not_a_pointer() -> None:
    with pytest.raises(InvalidPatchError, match="'~' must be followed by 0 or 1"):
        parse_pointer("/a~")
    assert parse_pointer("/a~0") == ["a~"]


def test_a_merge_that_passes_the_node_limit_is_refused() -> None:
    document = {"a": list(range(150_000))}
    patch = {"b": list(range(100_000))}  # each fits, together they do not
    with pytest.raises(InvalidPatchError, match=str(MAX_NODES)):
        apply_merge_patch(document, patch)
    assert len(apply_merge_patch(document, {"b": [1]})) == 2


def test_a_save_with_the_full_head_id_never_reads_the_history(
    root: Path, scene_text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    head = save_document(root, "scene", "flat", scene_text).revision
    assert head is not None

    def forbidden(*_a: object, **_k: object) -> None:
        raise AssertionError("the history was read")

    monkeypatch.setattr(store, "read_history", forbidden)
    monkeypatch.setattr(documents_module, "read_history", forbidden)
    saved = save_document(
        root, "scene", "flat", scene_text.replace("Flat", "Other"), base_revision=head.revision_id
    )
    assert saved.created


def test_a_zero_padded_number_is_a_revision_number(root: Path, scene_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    save_document(root, "scene", "flat", scene_text.replace("Flat", "Two"), base_revision=1)
    assert get_document(root, "scene", "flat", revision="0000001").revision.number == 1
    with pytest.raises(RevisionNotFoundError):  # eight digits read as an id prefix, not a number
        get_document(root, "scene", "flat", revision="00000001")


def test_describe_project_lists_problems_as_text(root: Path, scene_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    (root / "revisions" / "scenes" / "notes.txt").write_text("x")
    assert any("notes.txt" in p for p in describe_project(root).problems)


def test_an_invalid_patch_that_changes_nothing_reports_changed_false(
    full: Path,
) -> None:
    """A head that no longer validates (its scene is gone) stays unchanged by an empty patch."""
    shutil.rmtree(full / "revisions" / "scenes" / "flat")
    result = patch_document(full, "run", "main", [])
    assert not result.valid
    assert not result.changed
    changed = patch_document(full, "run", "main", [{"op": "replace", "path": "/seed", "value": 9}])
    assert not changed.valid
    assert changed.changed


def test_delete_retries_a_removal_that_a_late_writer_disturbed(
    ws: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws.create("alpha", "Alpha")
    real = shutil.rmtree
    calls: list[int] = []

    def flaky(path: Path) -> None:
        calls.append(1)
        if len(calls) < 3:
            raise OSError(errno.ENOTEMPTY, "Directory not empty")
        real(path)

    monkeypatch.setattr(shutil, "rmtree", flaky)
    assert ws.delete("alpha").deleted
    assert len(calls) == 3
    assert list(ws.root.iterdir()) == []


def test_delete_that_cannot_remove_names_the_hidden_directory_without_its_path(
    ws: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws.create("alpha", "Alpha")

    def stuck(path: Path) -> None:
        raise OSError(errno.ENOTEMPTY, "Directory not empty")

    monkeypatch.setattr(shutil, "rmtree", stuck)
    with pytest.raises(ProjectIOError, match=r"\.deleting-alpha-") as info:
        ws.delete("alpha")
    assert str(ws.root) not in str(info.value)


@pytest.mark.parametrize("failures", [1, 2, 99])
def test_a_hand_edit_that_cannot_be_read_for_a_moment_is_not_written_over(
    root: Path, scene_text: str, monkeypatch: pytest.MonkeyPatch, failures: int
) -> None:
    """WP-2.14e: a virus scanner holding the file must not make a save lose the edit in it.
    Every read after the first (the check) fails ``failures`` times."""
    first = save_document(root, "scene", "town", scene_text).revision
    view = root / "documents" / "scenes" / "town.yaml"
    edited = view.read_text() + "# by hand\n"
    view.write_text(edited)
    real_os_open, real_path_open = _os.open, Path.open
    seen = [0]

    def fail(path: object) -> None:
        if Path(str(path)) == view.resolve():
            seen[0] += 1
            if 1 < seen[0] <= 1 + failures:
                raise PermissionError(13, "in use")

    def os_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        fail(path)
        return real_os_open(path, flags, *args, **kwargs)

    def path_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        fail(self)
        return real_path_open(self, *args, **kwargs)

    monkeypatch.setattr(_os, "open", os_open)
    monkeypatch.setattr(Path, "open", path_open)
    with pytest.raises(DocumentEditedError):
        save_document(
            root, "scene", "town", scene_text + "# again\n", base_revision=first.revision_id
        )
    monkeypatch.undo()
    assert view.read_text() == edited
