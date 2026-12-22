"""WP-1.8c item 11: record versions, ``data`` in ``get_document``, a filled-in diff, a dry-run
save, and ``snapshot_run``."""

import json
from pathlib import Path

import pytest
import yaml

from orss.errors import (
    CorruptRevisionError,
    DocumentNotFoundError,
    RevisionConflictError,
    SpecValidationError,
    UnsupportedProjectVersionError,
)
from orss.services.projects import (
    RunSnapshot,
    describe_project,
    diff_documents,
    document_history,
    get_document,
    list_documents,
    open_project,
    patch_document,
    save_document,
    snapshot_run,
    verify_project,
)
from orss.services.projects import _store as store
from orss.services.specs.documents import check_text, dump_text

RUN = """\
kind: run
schema_version: 0
scene: {path: scenes/flat.yaml}
sensor: {path: sensors/uav.yaml}
atmosphere: {preset: midlatitude_summer_clear}
seed: 3
outputs: [radiance]
"""


# ---------------------------------------------------------------------- record_version


def _resign(path: Path, **changes: object) -> None:
    data = json.loads(path.read_text())
    data.pop("revision_id")
    data.update(changes)
    data["revision_id"] = store._record_id(data)
    path.write_text(json.dumps(data))


def test_new_records_carry_a_record_version(root: Path, scene_text: str) -> None:
    """Version 1 while the stored text is the canonical form, which every ORSS reads."""
    checked = check_text(scene_text, kind="scene")
    assert checked.spec is not None
    for name, text, version in (("plain", dump_text(checked.spec), 1), ("own", scene_text, 2)):
        saved = save_document(root, "scene", name, text)
        assert saved.revision is not None
        assert saved.revision.record_version == version
        record = json.loads((root / "revisions" / "scenes" / name / "000001.json").read_text())
        assert record["record_version"] == version
        assert ("text_hash" in record) is (version == 2)


def test_a_record_from_a_newer_orss_is_not_called_damaged(root: Path, scene_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    path = root / "revisions" / "scenes" / "flat" / "000001.json"
    # a newer ORSS may add fields and change the hash rule: it need not even verify here
    data = json.loads(path.read_text())
    data["record_version"] = 3
    data["a_field_from_the_future"] = [1]
    path.write_text(json.dumps(data))
    for call in (
        lambda: get_document(root, "scene", "flat"),
        lambda: document_history(root, "scene", "flat"),
        lambda: save_document(root, "scene", "flat", scene_text, base_revision=1),
    ):
        with pytest.raises(UnsupportedProjectVersionError, match="newer ORSS") as info:
            call()
        assert info.value.found == 3
        assert info.value.supported == 2
        assert not isinstance(info.value, CorruptRevisionError)
    assert list_documents(root).documents[0].problem is not None
    problems = verify_project(root).problems
    assert len(problems) == 1
    assert "record_version 3" in problems[0]
    assert "upgrade ORSS" in problems[0]


def test_a_record_without_a_version_is_version_1(root: Path, scene_text: str) -> None:
    """Records written before the field existed still verify."""
    checked = check_text(scene_text, kind="scene")
    assert checked.spec is not None
    save_document(root, "scene", "flat", dump_text(checked.spec))
    path = root / "revisions" / "scenes" / "flat" / "000001.json"
    data = json.loads(path.read_text())
    data.pop("record_version")
    data.pop("revision_id")
    data["revision_id"] = store._record_id(data)
    path.write_text(json.dumps(data))
    assert get_document(root, "scene", "flat").revision.record_version == 1


@pytest.mark.parametrize("version", [0, -1, "2", None, 1.5, True])
def test_a_bad_record_version_is_damage(root: Path, scene_text: str, version: object) -> None:
    save_document(root, "scene", "flat", scene_text)
    _resign(root / "revisions" / "scenes" / "flat" / "000001.json", record_version=version)
    with pytest.raises(CorruptRevisionError):
        get_document(root, "scene", "flat")


def test_a_manifest_from_a_newer_orss_is_a_specific_error(root: Path) -> None:
    manifest = root / "project.yaml"
    manifest.write_text(manifest.read_text().replace("schema_version: 0", "schema_version: 4"))
    with pytest.raises(UnsupportedProjectVersionError, match="schema_version 4") as info:
        open_project(root)
    assert (info.value.found, info.value.supported) == (4, 0)
    with pytest.raises(UnsupportedProjectVersionError):
        describe_project(root)


# ---------------------------------------------------------------------- data and filled diff


def test_get_document_returns_data_with_defaults_filled_in(
    root: Path, scene_text: str, run_text: str
) -> None:
    save_document(root, "scene", "flat_site", scene_text)
    save_document(root, "run", "main", yaml.safe_load(run_text))  # data: stored canonical
    content = get_document(root, "run", "main")
    assert "samples_per_pixel" not in content.text  # 64 is the default: omitted when canonical
    assert isinstance(content.data, dict)
    assert content.data["samples_per_pixel"] == 64
    # a defaulted field is absent from the canonical text but present in data
    assert "transfer_step_nm" not in content.text
    assert "transfer_step_nm" in content.data
    assert content.data_issues == ()
    assert content.data["seed"] == 20241221


def test_every_pointer_in_data_is_one_a_patch_can_address(
    root: Path, run_text: str, repo_root: Path
) -> None:
    """``data`` is what ``patch_document`` addresses: patch a defaulted field found in it."""
    save_document(
        root, "scene", "flat_site", (repo_root / "examples/scenes/flat_site.yaml").read_text()
    )
    save_document(root, "run", "main", run_text)
    data = get_document(root, "run", "main").data
    assert isinstance(data, dict)
    assert "transfer_step_nm" in data
    result = patch_document(
        root, "run", "main", [{"op": "replace", "path": "/transfer_step_nm", "value": 2.0}]
    )
    assert result.valid
    assert result.saved


def test_data_is_null_with_issues_when_the_stored_text_no_longer_validates(
    root: Path, scene_text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_document(root, "scene", "flat", scene_text)
    import orss.services.projects.documents as documents

    real = documents.check_text

    def newer_rules(text: str, **kw: object):  # type: ignore[no-untyped-def]
        result = real(text, **kw)  # type: ignore[arg-type]
        return type(result)(None, tuple(result.issues) or (_issue(),))

    def _issue():  # type: ignore[no-untyped-def]
        from orss.specs.codes import IssueCode
        from orss.specs.issues import Issue

        return Issue("scene", "/sun", IssueCode.OUT_OF_RANGE, "no longer valid", 1)

    monkeypatch.setattr(documents, "check_text", newer_rules)
    content = get_document(root, "scene", "flat")
    assert content.data is None
    assert content.data_issues[0].message == "no longer valid"
    assert content.text.startswith("#") or "kind: scene" in content.text  # the text is returned


def test_diff_can_compare_the_filled_in_form(root: Path, run_text: str, repo_root: Path) -> None:
    save_document(
        root, "scene", "flat_site", (repo_root / "examples/scenes/flat_site.yaml").read_text()
    )
    save_document(root, "run", "main", run_text)
    patch_document(
        root, "run", "main", [{"op": "replace", "path": "/transfer_step_nm", "value": 2.5}]
    )
    canonical = diff_documents(root, "run", "main", 1, 2)
    assert not canonical.filled
    assert [c.path for c in canonical.changes] == ["/transfer_step_nm"]
    assert canonical.changes[0].op == "added"  # absent in revision 1's text (a default)
    filled = diff_documents(root, "run", "main", 1, 2, filled=True)
    assert filled.filled
    [change] = filled.changes
    assert (change.op, change.path, change.after) == ("changed", "/transfer_step_nm", 2.5)
    assert change.before == get_document(root, "run", "main", 1).data["transfer_step_nm"]  # type: ignore[index]
    # that pointer is exactly what a patch addresses
    assert patch_document(
        root, "run", "main", [{"op": "test", "path": change.path, "value": 2.5}], dry_run=True
    ).valid


# ---------------------------------------------------------------------- dry run


def test_dry_run_reports_without_saving(root: Path, scene_text: str) -> None:
    dry = save_document(root, "scene", "flat", scene_text, dry_run=True)
    assert dry.dry_run
    assert dry.valid
    assert not dry.created
    assert dry.revision is None
    assert "would be saved as revision 1" in dry.message
    assert dry.issues == ()
    with pytest.raises(DocumentNotFoundError):
        get_document(root, "scene", "flat")
    assert not (root / "revisions" / "scenes" / "flat").exists()
    assert list((root / "revisions" / "objects").iterdir()) == []


def test_dry_run_of_an_invalid_document_lists_the_issues_instead_of_raising(
    root: Path, scene_text: str
) -> None:
    dry = save_document(
        root,
        "scene",
        "flat",
        scene_text.replace("solar_zenith_deg: 35", "solar_zenith_deg: 400"),
        dry_run=True,
    )
    assert not dry.valid
    assert dry.dry_run
    assert any(i.severity == "error" and i.path == "/sun/solar_zenith_deg" for i in dry.issues)
    assert "not valid" in dry.message
    real = save_document(  # the same document, really saved: the same shape, not dry
        root,
        "scene",
        "flat",
        scene_text.replace("solar_zenith_deg: 35", "solar_zenith_deg: 400"),
    )
    assert not real.valid
    assert not real.dry_run
    assert real.issues == dry.issues
    assert list_documents(root).documents == ()


def test_dry_run_checks_the_base_and_knows_about_no_change(root: Path, scene_text: str) -> None:
    save_document(root, "scene", "flat", scene_text)
    with pytest.raises(RevisionConflictError):
        save_document(root, "scene", "flat", scene_text, dry_run=True)  # no base
    same = save_document(root, "scene", "flat", scene_text, base_revision=1, dry_run=True)
    assert same.valid
    assert same.revision is not None
    assert "no revision would be created" in same.message
    changed = save_document(
        root,
        "scene",
        "flat",
        scene_text.replace("Flat calibration", "Flat 2"),
        base_revision=1,
        dry_run=True,
    )
    assert "would be saved as revision 2" in changed.message
    assert document_history(root, "scene", "flat").total == 1


# ---------------------------------------------------------------------- snapshot_run


@pytest.fixture
def full(root: Path, scene_text: str, sensor_text: str) -> Path:
    save_document(root, "scene", "flat", scene_text)
    save_document(root, "sensor", "uav", sensor_text)
    save_document(root, "run", "main", RUN)
    return root


def test_snapshot_run_pins_the_run_and_what_it_references(full: Path, scene_text: str) -> None:
    snap = snapshot_run(full, "main")
    assert snap.run.number == 1
    assert snap.scene.source == "document"
    assert snap.scene.reference == "scenes/flat.yaml"
    assert snap.scene.revision is not None
    assert snap.scene.revision.number == 1
    assert snap.sensor.revision is not None
    assert snap.sensor.revision.name == "uav"
    assert (snap.atmosphere.source, snap.atmosphere.reference) == (
        "preset",
        "midlatitude_summer_clear",
    )
    assert snap.atmosphere.revision is None
    assert RunSnapshot.model_validate_json(snap.model_dump_json()) == snap


def test_a_snapshot_stays_readable_after_the_documents_change(full: Path, scene_text: str) -> None:
    snap = snapshot_run(full, "main")
    pinned = snap.scene.revision
    assert pinned is not None
    save_document(
        full, "scene", "flat", scene_text.replace("Flat calibration", "Changed"), base_revision=1
    )
    again = snapshot_run(full, "main")
    assert again.scene.revision is not None
    assert again.scene.revision.number == 2
    old = get_document(full, "scene", "flat", revision=pinned.revision_id)
    assert old.revision.number == 1
    assert "Flat calibration" in old.text
    assert not old.is_current


def test_snapshot_run_errors(root: Path, scene_text: str, sensor_text: str) -> None:
    with pytest.raises(DocumentNotFoundError, match="no run document 'main'"):
        snapshot_run(root, "main")
    save_document(root, "scene", "flat", scene_text)
    save_document(root, "sensor", "uav", sensor_text)
    save_document(root, "run", "main", RUN)
    # a reference to a document that is not there: remove its revisions
    import shutil

    shutil.rmtree(root / "revisions" / "scenes" / "flat")
    with pytest.raises(DocumentNotFoundError, match="no scene document 'flat'"):
        snapshot_run(root, "main")


def test_snapshot_run_of_a_run_that_no_longer_validates(
    full: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the rules tightened since the run was saved, the snapshot says why and returns nothing."""
    import orss.services.projects.documents as documents
    from orss.specs.codes import IssueCode
    from orss.specs.issues import Issue

    real = documents.check_text
    problem = Issue("run", "/seed", IssueCode.OUT_OF_RANGE, "no longer valid", 3)
    monkeypatch.setattr(
        documents, "check_text", lambda text, **kw: type(real(text, **kw))(None, (problem,))
    )
    with pytest.raises(SpecValidationError, match="no longer valid"):
        snapshot_run(full, "main")
