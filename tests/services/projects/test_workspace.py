"""WP-1.8c item 8: a workspace addresses projects by slug and confines every operation to its
root, so an HTTP or MCP adapter never handles a raw path."""

from pathlib import Path

import pytest

from orss.errors import (
    InvalidProjectError,
    ProjectExistsError,
    ProjectNotEmptyError,
    ProjectNotFoundError,
    UnsafePathError,
)
from orss.services.projects import (
    Workspace,
    check_slug,
    get_document,
    list_documents,
    resolve_in_project,
    save_document,
)


@pytest.fixture
def ws(tmp_path: Path) -> Workspace:
    return Workspace(tmp_path / "ws", create=True)


def test_create_open_list_describe(ws: Workspace, scene_text: str) -> None:
    created = ws.create("alpha", "Alpha", "first")
    assert created.slug == "alpha"
    assert created.root == ""  # a workspace never tells a client where a project is on disk
    ws.create("beta", "Beta")
    assert ws.open("alpha").name == "Alpha"
    listed = ws.list()
    assert [p.slug for p in listed.projects] == ["alpha", "beta"]
    assert ws.describe("alpha").manifest.description == "first"
    assert ws.describe("alpha").slug == "alpha"
    assert ws.describe("alpha").root == ""
    # the path from the workspace is what the document functions take
    root = ws.path("alpha")
    save_document(root, "scene", "flat", scene_text)
    assert get_document(root, "scene", "flat").revision.number == 1
    assert ws.describe("alpha").documents[0].name == "flat"
    assert resolve_in_project(ws.path("alpha"), "outputs", "r/x").is_relative_to(ws.root)


def test_list_pages(ws: Workspace) -> None:
    for slug in ("a", "b", "c"):
        ws.create(slug, slug)
    first = ws.list(limit=2)
    assert [p.slug for p in first.projects] == ["a", "b"]
    assert first.has_more
    assert first.total == 3
    assert [p.slug for p in ws.list(limit=2, cursor=first.next_cursor).projects] == ["c"]


@pytest.mark.parametrize(
    "slug",
    [
        "",
        ".",
        "..",
        "../x",
        "a/b",
        "/etc",
        "a\\b",
        "A",
        "caf\u00e9",
        "-x",
        "_x",
        "x" * 65,
        "con",
        "nul",
        "com1",
        "a\x00b",
        "~",
        "a b",
        ".hidden",
    ],
)
def test_bad_slugs_are_refused_everywhere(ws: Workspace, slug: str) -> None:
    with pytest.raises(InvalidProjectError, match="slug"):
        check_slug(slug)
    for call in (
        lambda: ws.create(slug, "x"),
        lambda: ws.open(slug),
        lambda: ws.path(slug),
        lambda: ws.describe(slug),
        lambda: ws.delete(slug),
    ):
        with pytest.raises(InvalidProjectError, match="slug"):
            call()
    assert list(ws.root.iterdir()) == []


@pytest.mark.parametrize("slug", [None, 3, b"x", ["a"]])
def test_slug_must_be_a_string(ws: Workspace, slug: object) -> None:
    with pytest.raises(InvalidProjectError, match="must be a string"):
        ws.path(slug)  # type: ignore[arg-type]


def test_uppercase_slug_suggests_lowercase(ws: Workspace) -> None:
    with pytest.raises(InvalidProjectError, match="did you mean 'alpha'"):
        ws.create("Alpha", "x")


def test_missing_project_lists_the_existing_ones(ws: Workspace) -> None:
    ws.create("alpha", "Alpha")
    with pytest.raises(ProjectNotFoundError, match="existing projects: 'alpha'"):
        ws.open("gamma")


def test_creating_twice_is_refused(ws: Workspace) -> None:
    ws.create("alpha", "Alpha")
    with pytest.raises(ProjectExistsError):
        ws.create("alpha", "Again")


def test_a_symlinked_project_is_refused_and_not_listed(ws: Workspace, tmp_path: Path) -> None:
    other = Workspace(tmp_path / "other", create=True)
    other.create("secret", "Secret")
    (ws.root / "link").symlink_to(other.root / "secret", target_is_directory=True)
    with pytest.raises(UnsafePathError, match="symbolic link"):
        ws.open("link")
    with pytest.raises(UnsafePathError):
        ws.delete("link", force=True)
    assert ws.list().projects == ()
    assert (other.root / "secret" / "project.yaml").exists()


def test_a_plain_directory_is_not_a_project(ws: Workspace) -> None:
    (ws.root / "plain").mkdir()
    (ws.root / "file").write_text("x")
    with pytest.raises(ProjectNotFoundError):
        ws.open("plain")
    with pytest.raises(ProjectNotFoundError, match="not a project directory"):
        ws.open("file")


def test_paths_never_leave_the_root(ws: Workspace) -> None:
    ws.create("alpha", "Alpha")
    assert ws.path("alpha").parent == ws.root


def test_delete_empty_needs_no_force_and_removes_everything(ws: Workspace) -> None:
    ws.create("alpha", "Alpha")
    result = ws.delete("alpha")
    assert result.deleted
    assert result.documents == 0
    assert list(ws.root.iterdir()) == []
    with pytest.raises(ProjectNotFoundError):
        ws.open("alpha")


def test_delete_refuses_a_project_with_content_unless_forced(
    ws: Workspace, scene_text: str
) -> None:
    ws.create("alpha", "Alpha")
    save_document(ws.path("alpha"), "scene", "flat", scene_text)
    with pytest.raises(ProjectNotEmptyError, match=r"1 document\(s\).*Nothing was deleted") as info:
        ws.delete("alpha")
    assert info.value.code == "project_not_empty"
    assert (ws.root / "alpha" / "project.yaml").exists()
    result = ws.delete("alpha", force=True)
    assert result.documents == 1
    assert list(ws.root.iterdir()) == []


def test_outputs_and_cache_count_as_content(ws: Workspace) -> None:
    ws.create("alpha", "Alpha")
    (ws.root / "alpha" / "outputs" / "run1").mkdir()
    with pytest.raises(ProjectNotEmptyError, match="1 entr"):
        ws.delete("alpha")
    (ws.root / "alpha" / "outputs" / "run1").rmdir()
    (ws.root / "alpha" / "cache" / "t.bin").write_text("x")
    with pytest.raises(ProjectNotEmptyError):
        ws.delete("alpha")


@pytest.mark.parametrize(
    "made", ["documents/scenes/mine.yaml", "documents/loose.yaml", "notes.txt", "photos/a.jpg"]
)
def test_files_made_by_hand_are_never_deleted_without_asking(ws: Workspace, made: str) -> None:
    ws.create("alpha", "Alpha")
    path = ws.root / "alpha" / made
    path.parent.mkdir(exist_ok=True)
    path.write_text("kind: scene\n")
    with pytest.raises(ProjectNotEmptyError, match=r"1 file\(s\) ORSS did not write"):
        ws.delete("alpha")
    assert path.read_text() == "kind: scene\n"
    assert ws.delete("alpha", force=True).deleted


def test_hidden_files_do_not_keep_an_empty_project(ws: Workspace) -> None:
    ws.create("alpha", "Alpha")
    (ws.root / "alpha" / "documents" / ".DS_Store").write_text("x")
    assert ws.delete("alpha").deleted


def test_delete_never_follows_links_inside_the_project(ws: Workspace, tmp_path: Path) -> None:
    ws.create("alpha", "Alpha")
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text("keep")
    (ws.root / "alpha" / "outputs" / "link").symlink_to(victim, target_is_directory=True)
    ws.delete("alpha", force=True)
    assert (victim / "keep.txt").read_text() == "keep"


def test_workspace_root_rules(tmp_path: Path) -> None:
    with pytest.raises(InvalidProjectError, match="does not exist"):
        Workspace(tmp_path / "missing")
    (tmp_path / "file").write_text("x")
    with pytest.raises(InvalidProjectError, match="not a directory"):
        Workspace(tmp_path / "file")
    with pytest.raises(InvalidProjectError):
        Workspace(None)  # type: ignore[arg-type]
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "via").symlink_to(real, target_is_directory=True)
    assert Workspace(tmp_path / "via").root == real.resolve()  # the operator may use a link
    assert Workspace(tmp_path / "real", create=True).root == real.resolve()  # exists: fine


def test_documents_are_addressed_through_the_workspace_path(ws: Workspace, scene_text: str) -> None:
    ws.create("a", "A")
    ws.create("b", "B")
    save_document(ws.path("a"), "scene", "flat", scene_text)
    assert [d.name for d in list_documents(ws.path("a")).documents] == ["flat"]
    assert list_documents(ws.path("b")).documents == ()
