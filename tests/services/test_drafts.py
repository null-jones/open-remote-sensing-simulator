"""Rejected documents kept as drafts."""

from pathlib import Path

import pytest

from orss.errors import DraftNotFoundError, InvalidPatchError
from orss.services.drafts import DRAFT_TTL_S, MAX_DRAFTS, DraftStore, patch_draft
from orss.services.projects import create_project, get_document

BAD = """\
kind: scene
schema_version: 0
sun: {type: angles, solar_zenith_deg: 120, solar_azimuth_deg: 180}
ground: {material: soil}
materials:
  soil: {reflectance: {type: constant, value: 0.2}}
"""


@pytest.fixture
def root(tmp_path: Path) -> Path:
    create_project(tmp_path / "p", "P")
    return tmp_path / "p"


def test_a_draft_is_patched_until_it_saves(root: Path) -> None:
    store = DraftStore()
    draft = store.keep(root, "scene", "main", BAD, None)
    assert draft is not None
    still = patch_draft(
        store,
        root,
        "scene",
        "main",
        draft,
        '{"sun": {"solar_zenith_deg": 100}}',
        patch_format="merge_patch",
    )
    assert not still.valid
    dry = patch_draft(
        store,
        root,
        "scene",
        "main",
        draft,
        [{"op": "replace", "path": "/sun/solar_zenith_deg", "value": 30}],
        dry_run=True,
    )
    assert dry.valid
    assert not dry.created
    saved = patch_draft(
        store,
        root,
        "scene",
        "main",
        draft,
        [{"op": "replace", "path": "/sun/solar_zenith_deg", "value": 30}],
    )
    assert saved.created
    assert (
        "solar_zenith_deg: 30, solar_azimuth_deg: 180}" in get_document(root, "scene", "main").text
    )
    with pytest.raises(DraftNotFoundError, match="send the whole document"):
        store.get(root, "scene", "main", draft)


def test_drafts_expire_and_are_bounded(root: Path) -> None:
    now = [0.0]
    store = DraftStore(clock=lambda: now[0])
    first = store.keep(root, "scene", "a", BAD, None)
    assert first is not None
    for index in range(MAX_DRAFTS):
        last = store.keep(root, "scene", f"b{index}", BAD, None)
    with pytest.raises(DraftNotFoundError):
        store.get(root, "scene", "a", first)
    assert last is not None
    assert store.get(root, "scene", f"b{MAX_DRAFTS - 1}", last).data["kind"] == "scene"
    with pytest.raises(DraftNotFoundError):
        store.get(root, "scene", "other", last)
    now[0] = DRAFT_TTL_S + 1
    with pytest.raises(DraftNotFoundError):
        store.get(root, "scene", f"b{MAX_DRAFTS - 1}", last)


@pytest.mark.parametrize("content", ["a: [", "just text", "x" * (4 * 1024 * 1024 + 1), 3])
def test_what_cannot_be_patched_is_not_kept(root: Path, content: object) -> None:
    assert DraftStore().keep(root, "scene", "a", content, None) is None


def test_an_unknown_patch_format_is_refused(root: Path) -> None:
    store = DraftStore()
    draft = store.keep(root, "scene", "main", BAD, None)
    assert draft is not None
    with pytest.raises(InvalidPatchError):
        patch_draft(store, root, "scene", "main", draft, [], patch_format="x")  # type: ignore[arg-type]


def test_a_draft_keeps_its_comments(root: Path) -> None:
    """WP-2.0c: fixing a rejected write does not lose what was written in it."""
    store = DraftStore()
    text = "# why\n" + BAD.replace("180}", "180}  # south")
    draft = store.keep(root, "scene", "main", text, None)
    assert draft is not None
    patch = [{"op": "replace", "path": "/sun/solar_zenith_deg", "value": 100}]
    still = patch_draft(store, root, "scene", "main", draft, patch)
    assert not still.valid
    patch = [{"op": "replace", "path": "/sun/solar_zenith_deg", "value": 30}]
    saved = patch_draft(store, root, "scene", "main", draft, patch)
    assert saved.created, saved.issues
    assert get_document(root, "scene", "main").text == text.replace(
        "solar_zenith_deg: 120", "solar_zenith_deg: 30"
    )


def test_a_draft_given_as_a_mapping_saves_canonical(root: Path) -> None:
    store = DraftStore()
    data = {"kind": "scene", "schema_version": 0}
    draft = store.keep(root, "scene", "main", data, None)
    assert draft is not None
    assert store.get(root, "scene", "main", draft).text is None
    bad = patch_draft(
        store, root, "scene", "main", draft, {"ground": {}}, patch_format="merge_patch"
    )
    assert not bad.valid
