"""WP-1.8 AC1: a project is a directory with a documented layout; create, open, list, describe."""

from pathlib import Path

import pytest

from orss.errors import (
    InvalidProjectError,
    ProjectExistsError,
    ProjectNotFoundError,
    UnsafePathError,
    UnsupportedProjectVersionError,
)
from orss.services.projects import (
    create_project,
    describe_project,
    list_projects,
    open_project,
    save_document,
)

from .conftest import FakeClock


def test_create_makes_the_documented_layout(tmp_path: Path, clock: FakeClock) -> None:
    """AC1: manifest with schema_version, documents, revisions, outputs, cache."""
    summary = create_project(
        tmp_path / "p", "Alpha", "desc", clock=clock, id_factory=lambda: "cd" * 16
    )
    root = tmp_path / "p"
    for sub in ("documents", "revisions", "outputs", "cache"):
        assert (root / sub).is_dir()
    for plural in ("scenes", "sensors", "atmospheres", "runs"):
        assert (root / "documents" / plural).is_dir()
        assert (root / "revisions" / plural).is_dir()
    assert (root / "revisions" / "objects").is_dir()
    manifest = (root / "project.yaml").read_text("utf-8")
    assert "kind: project" in manifest
    assert "schema_version: 0" in manifest
    assert summary.project_id == "cd" * 16
    assert summary.name == "Alpha"
    assert summary.created_utc.isoformat() == "2026-01-02T03:04:05+00:00"
    assert summary.root == str(root.resolve())


def test_create_into_an_existing_empty_directory(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    create_project(tmp_path / "empty", "E")
    assert open_project(tmp_path / "empty").name == "E"


def test_create_refuses_a_project_and_a_non_empty_directory(tmp_path: Path) -> None:
    create_project(tmp_path / "p", "A")
    with pytest.raises(ProjectExistsError, match="already exists and is not an empty directory"):
        create_project(tmp_path / "p", "B")
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x.txt").write_text("x")
    with pytest.raises(ProjectExistsError, match="not an empty directory"):
        create_project(tmp_path / "full", "B")
    (tmp_path / "file").write_text("x")
    with pytest.raises(ProjectExistsError):
        create_project(tmp_path / "file", "B")
    assert open_project(tmp_path / "p").name == "A"


def test_create_cleans_up_when_the_manifest_is_invalid(tmp_path: Path) -> None:
    with pytest.raises(InvalidProjectError, match="name"):
        create_project(tmp_path / "bad", "")
    assert not (tmp_path / "bad").exists()


def test_create_validates_arguments(tmp_path: Path) -> None:
    with pytest.raises(InvalidProjectError, match="parent directory"):
        create_project(tmp_path / "missing" / "p", "A")
    with pytest.raises(InvalidProjectError, match="NUL"):
        create_project("a\x00b", "A")
    with pytest.raises(InvalidProjectError, match="name"):
        create_project(tmp_path / "p", "bad\x00name")
    with pytest.raises(InvalidProjectError, match="description"):
        create_project(tmp_path / "p2", "ok", "x" * 5000)
    with pytest.raises(InvalidProjectError, match="project_id"):
        create_project(tmp_path / "p3", "ok", id_factory=lambda: "short")


def test_open_errors_say_what_is_wrong(tmp_path: Path) -> None:
    with pytest.raises(ProjectNotFoundError, match="not a directory"):
        open_project(tmp_path / "nothing")
    (tmp_path / "plain").mkdir()
    with pytest.raises(ProjectNotFoundError, match=r"no project\.yaml"):
        open_project(tmp_path / "plain")
    with pytest.raises(InvalidProjectError, match="NUL"):
        open_project("x\x00")
    with pytest.raises(InvalidProjectError):
        open_project(123)  # type: ignore[arg-type]


def test_open_refuses_an_invalid_manifest(root: Path) -> None:
    manifest = root / "project.yaml"
    manifest.write_text(
        manifest.read_text("utf-8").replace("schema_version: 0", "schema_version: 9")
    )
    with pytest.raises(UnsupportedProjectVersionError, match=r"schema_version 9"):
        open_project(root)  # newer ORSS: not "damaged" (WP-1.8c item 11)
    manifest.write_text("kind: project\nsurprise: 1\n")
    with pytest.raises(InvalidProjectError, match="surprise"):
        open_project(root)
    manifest.write_text("a: [unclosed\n")
    with pytest.raises(InvalidProjectError, match="cannot read"):
        open_project(root)
    manifest.write_text("x: 1\n" * 20000)
    with pytest.raises(InvalidProjectError, match="cannot read"):
        open_project(root)


def test_open_refuses_a_damaged_layout(root: Path) -> None:
    (root / "outputs").rmdir()
    with pytest.raises(InvalidProjectError, match="'outputs' is missing"):
        open_project(root)


def test_list_projects(tmp_path: Path, clock: FakeClock) -> None:
    create_project(tmp_path / "b", "Bravo", clock=clock)
    create_project(tmp_path / "a", "Alpha", clock=clock)
    (tmp_path / "not_a_project").mkdir()
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "project.yaml").write_text("nonsense: true\n")
    (tmp_path / "a_file").write_text("x")
    (tmp_path / "link_to_a").symlink_to(tmp_path / "a")
    result = list_projects(tmp_path)
    assert [p.name for p in result.projects] == ["Alpha", "Bravo"]
    assert len(result.problems) == 1
    assert result.problems[0].message.startswith("broken: ")
    assert result.problems[0].path == "broken"
    with pytest.raises(InvalidProjectError, match="not an existing directory"):
        list_projects(tmp_path / "nope")
    with pytest.raises(InvalidProjectError):
        list_projects("\x00")


def test_describe_project(
    root: Path, scene_text: str, atmosphere_text: str, clock: FakeClock
) -> None:
    save_document(root, "scene", "flat", scene_text, clock=clock)
    save_document(root, "atmosphere", "clear", atmosphere_text, clock=clock)
    save_document(
        root,
        "atmosphere",
        "clear",
        atmosphere_text.replace("Clear", "Very clear"),
        base_revision=1,
        clock=clock,
    )
    (root / "outputs" / "x").mkdir()
    description = describe_project(root)
    assert description.manifest.name == "Test project"
    assert [(d.kind, d.name, d.revision_count) for d in description.documents] == [
        ("scene", "flat", 1),
        ("atmosphere", "clear", 2),
    ]
    assert description.revision_total == 3
    assert description.outputs_entries == 1
    assert description.cache_entries == 0
    assert "project.yaml" in description.layout
    assert any(key.startswith("revisions/") for key in description.layout)


def test_a_symlinked_project_directory_is_refused(tmp_path: Path, root: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "cache").rmdir()
    (root / "cache").symlink_to(outside)
    with pytest.raises(UnsafePathError, match="symbolic link"):
        open_project(root)


def test_a_symlinked_manifest_is_refused(tmp_path: Path, root: Path) -> None:
    real = tmp_path / "elsewhere.yaml"
    real.write_text((root / "project.yaml").read_text("utf-8"))
    (root / "project.yaml").unlink()
    (root / "project.yaml").symlink_to(real)
    with pytest.raises(InvalidProjectError, match="regular file"):
        open_project(root)


def test_losing_a_creation_race_does_not_delete_the_winners_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another creator commits its manifest first: the loser must leave the project alone."""
    from orss.errors import TargetExistsError
    from orss.services.projects import lifecycle

    target = tmp_path / "raced"

    def winner_got_there_first(directory: Path, name: str, *, overwrite: bool) -> object:
        (Path(directory) / name).write_text("winner's manifest")
        raise TargetExistsError("exists")

    monkeypatch.setattr(lifecycle, "atomic_file", winner_got_there_first)
    with pytest.raises(ProjectExistsError, match="already a project"):
        create_project(target, "Loser")
    assert (target / "project.yaml").read_text() == "winner's manifest"
    assert (target / "documents").is_dir()
