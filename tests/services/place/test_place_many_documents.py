"""WP-2.17i point 1 (tests named wp217i): a project with more documents than one page of the
listing, and an undo that meets what it did not make."""

import json
from pathlib import Path

import pytest
from tests.services.place.test_place_scene import kept, parameters

from orss.errors import RevisionConflictError, TargetExistsError
from orss.services import place_commit
from orss.services.place_job import make_place_scene
from orss.services.place_request import AUTHOR, MESSAGE, SENSOR
from orss.services.projects import (
    create_project,
    document_history,
    get_document,
    journal,
    save_document,
)

from .small_map import hamlet

pytestmark = pytest.mark.usefixtures("_no_asset_library")


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    create_project(root, "place")
    return root


def _fill(project: Path, *kinds: str) -> None:
    """Fifty copies of each kind, named to be listed before ``town`` and the camera."""
    for kind in kinds:
        source = SENSOR if kind == "sensor" else "town"
        text = get_document(project, kind, source).text
        for i in range(50):
            saved = save_document(project, kind, f"a{i:02d}", text)
            assert saved.valid, saved.issues


def _revisions(project: Path, kind: str, name: str) -> int:
    return document_history(project, kind, name, limit=1).revisions[0].number


@pytest.fixture
def town(project: Path) -> str:
    name = kept(project, hamlet().xml())
    make_place_scene(project, parameters(name, name="town"))
    return name


def test_wp217i_a_replace_among_51_runs_is_made_and_keeps_the_history(
    project: Path, town: str
) -> None:
    _fill(project, "run")
    make_place_scene(project, parameters(town, name="town", seed=4, replace=True))
    assert _revisions(project, "run", "town") == 2


def test_wp217i_a_taken_name_among_51_scenes_is_refused_at_once(project: Path, town: str) -> None:
    _fill(project, "scene")
    with pytest.raises(TargetExistsError, match="scene 'town' already"):
        make_place_scene(project, parameters(town, name="town", seed=4))
    make_place_scene(project, parameters(town, name="town", seed=4, replace=True))
    assert _revisions(project, "scene", "town") == 2


def test_wp217i_the_camera_among_51_sensors_is_found_and_stays(project: Path, town: str) -> None:
    _fill(project, "sensor")
    make_place_scene(project, parameters(town, name="other"))
    assert _revisions(project, "sensor", SENSOR) == 1


def test_wp217i_an_undo_leaves_a_run_the_job_did_not_make(
    project: Path, town: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever the job believes was there before, it removes only what it wrote: here it is
    told that there was no run, and the run there has its author, message and number."""
    before = get_document(project, "run", "town").revision.revision_id
    real = place_commit.head
    monkeypatch.setattr(
        place_commit,
        "head",
        lambda root, kind, name: None if kind == "run" else real(root, kind, name),
    )
    with pytest.raises(RevisionConflictError):
        make_place_scene(project, parameters(town, name="town", seed=4, replace=True))
    assert get_document(project, "run", "town").revision.revision_id == before


def _record(project: Path, documents: list[list[object]]) -> None:
    record = {"author": AUTHOR, "message": MESSAGE, "documents": documents}
    (project / "cache" / "unfinished-write.json").write_text(json.dumps(record))


@pytest.mark.parametrize(
    "documents",
    [
        [["run", "town", None]],  # a record without the revision ids
        [["run", "town", None, 7, 7]],  # damaged
    ],
)
def test_wp217i_an_undo_that_cannot_be_sure_leaves_everything_and_says_so(
    project: Path, town: str, documents: list[list[object]]
) -> None:
    _record(project, documents)
    (said,) = journal.undo(project)
    assert "cannot be told: nothing was removed or changed" in said
    assert _revisions(project, "run", "town") == 1
    assert not (project / "cache" / "unfinished-write.json").exists()


def test_wp217i_what_was_saved_over_the_jobs_revision_is_left_and_said(
    project: Path, town: str
) -> None:
    mine = get_document(project, "run", "town")
    save_document(
        project, "run", "town", mine.text + "# mine\n", base_revision=1,
        author=AUTHOR, message=MESSAGE,
    )  # fmt: skip
    _record(project, [["run", "town", None, mine.revision.revision_id]])
    (said,) = journal.undo(project)
    assert "was saved again" in said
    assert _revisions(project, "run", "town") == 2


def test_wp217i_an_id_that_was_announced_but_never_written_removes_nothing(
    project: Path, town: str
) -> None:
    """A job killed just before writing, and someone else's revision of the same number."""
    _record(project, [["run", "town", None, "0" * 64]])
    assert journal.undo(project) == ()
    assert _revisions(project, "run", "town") == 1
