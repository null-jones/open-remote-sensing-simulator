"""WP-2.11b2: an edit of one entry gives what editing and reading the whole text gives."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.services.projects.random_edits import SEED, patch, scene_text

from orss.errors import OrssError, SpecLoadError
from orss.services.projects import (
    create_project,
    documents,
    fastedit,
    patch_document,
    save_document,
)
from orss.services.projects.content import as_it_stands, canonical_form
from orss.services.projects.patching import apply_json_patch
from orss.services.projects.textpatch import patch_text
from orss.services.specs.documents import KnownScene, check_data, check_text, known_scene
from orss.services.specs.entry_marks import Marks
from orss.services.specs.scene_cache import SCENES

CHUNKS, TEXTS, PATCHES = 20, 25, 5


def _both_guards(text: str, operations: list[dict[str, Any]], current: Any) -> Any:
    """The quick way with the whole read-back and without it (as for long texts). Without it,
    nothing hides what the quick way alone gets wrong."""
    with pytest.MonkeyPatch.context() as patch_:
        patch_.setattr(fastedit, "GUARD_BYTES", 0)
        alone = fastedit.edit_one_entry(text, operations, current)
    reported: list[bool] = []
    with pytest.MonkeyPatch.context() as patch_:
        patch_.setattr(fastedit, "GUARD_BYTES", 2**62)
        patch_.setattr(fastedit, "_reported", reported)
        guarded = fastedit.edit_one_entry(text, operations, current)
    assert not reported, ("did not read back", text, operations)
    assert (alone is None) == (guarded is None), (text, operations)
    assert alone is None or alone[0] == guarded[0], (text, operations)
    return alone


def _checked(text: str, operations: list[dict[str, Any]]) -> tuple[str, bool]:
    """One edit both ways; the text to go on with, and whether the quick way took it."""
    head = check_text(text, kind="scene")
    assert head.spec is not None, (text, head.errors)
    current = head.spec.model_dump(mode="json")
    try:
        patched = apply_json_patch(current, operations)
    except OrssError:
        return text, False
    whole = check_data(patched, "scene")
    if whole.spec is None or not whole.ok:
        return text, False
    usual = patch_text(text, operations, current)
    quick = _both_guards(text, operations, current)
    if quick is None:
        read = None if usual is None else check_text(usual, kind="scene")
        usable = read is not None and read.ok
        return (usual if usable and usual is not None else text), False
    new_text, known = quick
    case = (text, operations)
    assert new_text == usual, case
    assert canonical_form(known.spec) == canonical_form(whole.spec), case
    # What was kept for the new text is what reading it afresh finds.
    kept = known_scene(new_text)
    assert kept is not None
    SCENES.clear()
    fresh = check_text(new_text, kind="scene")
    afresh = known_scene(new_text)
    assert fresh.ok, case
    assert afresh is not None, case
    assert kept.data == afresh.data, case
    assert kept.lines == afresh.lines, case
    assert kept.marks == afresh.marks, case
    return new_text, True


def _run_chunk(chunk: int) -> None:
    rng = np.random.default_rng(np.random.SeedSequence([SEED, chunk]))
    taken = 0
    for _ in range(TEXTS):
        text = scene_text(rng)
        for _ in range(PATCHES):  # one after the other: the marks move with the text
            filled = check_text(text, kind="scene").spec
            assert filled is not None, text
            text, quick = _checked(text, patch(rng, filled.model_dump(mode="json")))
            taken += quick
    # Not vacuous: at least a quarter of all edits took the quick way.
    assert taken > TEXTS * PATCHES // 4


@pytest.mark.parametrize("chunk", range(CHUNKS))
def test_random_edits_of_commented_texts(chunk: int) -> None:
    _run_chunk(chunk)


@pytest.mark.exhaustive
@pytest.mark.parametrize("chunk", range(CHUNKS, 20 * CHUNKS))
def test_many_more_random_edits(chunk: int) -> None:
    _run_chunk(chunk)


PLAIN = """\
kind: scene
schema_version: 0
sun: {type: angles, solar_zenith_deg: 40, solar_azimuth_deg: 160}
ground: {material: m0}
materials:
  m0:
    reflectance: 0.1
  m1:
    reflectance: 0.4
objects:
  car:
    geometry:
      type: box
      size_m: [4, 2, 1]
    material: m0
    semantic_class: vehicle
    instance_id: 1
  shed:
    geometry: {type: box, size_m: [1, 1, 1]}
    transform: {translation_m: [20, 0, 0]}
    material: m0
    semantic_class: building
    instance_id: 2
"""
TO_M1 = [{"op": "replace", "path": "/objects/car/material", "value": "m1"}]


def _quick(text: str, operations: list[dict[str, Any]]) -> object:
    spec = check_text(text, kind="scene").spec
    assert spec is not None, check_text(text, kind="scene").errors
    return fastedit.edit_one_entry(text, operations, spec.model_dump(mode="json"))


def test_the_plain_scene_takes_the_quick_way() -> None:
    assert _quick(PLAIN, TO_M1) is not None


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("kind: scene\n", "---\nkind: scene\n"),
        ("    material: m0\n", "    material: m0 #\ta tab\n"),
        ("    material: m0\n", "    material: m0 # << merge\n"),
        ("    material: m0\n", "    material: !!str m0\n"),
        ("ground: {material: m0}", "ground: {material: m0}\r"),
        ("objects:\n", "objects: # ...\n# ?\n  ? shed2\n  : {}\nx-old:\n"),
        ("    semantic_class: vehicle\n", "    semantic_class: >-\n      vehicle\n"),
        ("    instance_id: 1\n", "    instance_id: 1\n  # whose is this\n    \n"),
    ],
    ids=["marker", "tab", "merge", "tag", "cr", "explicit-key", "block-scalar", "comment"],
)
def test_text_that_could_read_differently_is_left_alone(old: str, new: str) -> None:
    text = PLAIN.replace(old, new, 1)
    assert text != PLAIN
    if not check_text(text, kind="scene").ok:
        return  # not a document at all: nothing to edit
    result = _quick(text, TO_M1)
    if "whose" in new:  # a shallow comment that ends the entry's lines is not part of them
        assert result is not None
    else:
        assert result is None


def test_an_entry_written_in_braces_is_left_alone() -> None:
    text = PLAIN.replace(
        """    geometry:
      type: box
      size_m: [4, 2, 1]
    material: m0
    semantic_class: vehicle
    instance_id: 1
""",
        """    {geometry: {type: box, size_m: [4, 2, 1]}, material: m0,
    semantic_class: vehicle, instance_id: 1}
""",
    )
    assert check_text(text, kind="scene").ok
    assert _quick(text, TO_M1) is None


@pytest.mark.parametrize(
    "operations",
    [
        [{"op": "remove", "path": "/objects/car"}],
        [{"op": "move", "from": "/objects/car", "path": "/objects/van"}],
        [{"op": "move", "from": "/objects/shed/material", "path": "/objects/car/material"}],
        [*TO_M1, {"op": "replace", "path": "/objects/shed/material", "value": "m1"}],
        [{"op": "replace", "path": "/materials/m0/reflectance", "value": 0.2}],
        [{"op": "replace", "path": "/sun/solar_zenith_deg", "value": 30}],
    ],
    ids=["remove-entry", "rename", "move", "two-entries", "referred-to", "outside-sections"],
)
def test_patches_that_reach_beyond_one_entry_take_the_usual_way(
    operations: list[dict[str, Any]],
) -> None:
    assert _quick(PLAIN, operations) is None


def test_a_material_nobody_names_is_edited_alone() -> None:
    operations = [{"op": "replace", "path": "/materials/m1/reflectance", "value": 0.2}]
    assert _quick(PLAIN, operations) is not None


def test_without_the_cache_there_is_no_quick_way(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORSS_SCENE_CACHE", "off")
    assert _quick(PLAIN, TO_M1) is None


def test_a_read_back_that_differs_is_reported_once_and_not_raised(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(fastedit, "GUARD_BYTES", 2**62)
    monkeypatch.setattr(fastedit, "_reported", [])
    real = fastedit.parse_yaml

    def wrong(source: str, *, document: str = "", **more: Any) -> Any:
        parsed = real(source, document=document, **more)
        if source.startswith("kind:"):  # the whole text, not the small document
            parsed.data["ground"]["material"] = "m1"
        return parsed

    spec = check_text(PLAIN, kind="scene").spec
    assert spec is not None
    current = spec.model_dump(mode="json")
    monkeypatch.setattr(fastedit, "parse_yaml", wrong)
    assert fastedit.edit_one_entry(PLAIN, TO_M1, current) is None
    assert fastedit.edit_one_entry(PLAIN, TO_M1, current) is None
    assert [r.message for r in caplog.records].count(
        "an edit of one entry did not read back; the whole text is edited"
    ) == 1


def test_a_patch_of_a_project_stores_the_same_either_way(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    taken: list[bool] = []

    def counted(*args: Any) -> object:
        result = fastedit.edit_one_entry(*args)
        taken.append(result is not None)
        return result

    stored = []
    for name, way in (("quick", counted), ("usual", lambda *args: None)):
        root = tmp_path / name
        create_project(root, name)
        assert save_document(root, "scene", "main", PLAIN).valid
        monkeypatch.setattr(documents, "edit_one_entry", way)
        result = patch_document(root, "scene", "main", TO_M1)
        assert result.revision is not None
        stored.append(
            (
                result.saved,
                result.text,
                result.revision.content_hash,
                result.issues,
                result.document,
            )
        )
    assert taken == [True]
    assert stored[0] == stored[1]


def _current(text: str) -> Any:
    spec = check_text(text, kind="scene").spec
    assert spec is not None
    return spec.model_dump(mode="json")


@pytest.mark.parametrize(
    ("shift_start", "shift_end"),
    [(0, -20), (-10, 0), (1, 0)],
    ids=["short", "early", "off-column"],
)
def test_marks_that_do_not_fit_the_entry_are_not_trusted(
    shift_start: int, shift_end: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    current = _current(PLAIN)
    real = fastedit.known_scene

    def wrong(text: str) -> KnownScene | None:
        known = real(text)
        assert known is not None
        key = ("objects", "car")
        start, end = known.marks.spans[key]
        spans = {**known.marks.spans, key: (start + shift_start, end + shift_end)}
        return replace(known, marks=Marks(spans))

    monkeypatch.setattr(fastedit, "known_scene", wrong)
    assert fastedit.edit_one_entry(PLAIN, TO_M1, current) is None


def test_an_edit_that_empties_a_mapping_with_comments_takes_the_usual_way() -> None:
    text = PLAIN.replace(
        "    transform: {translation_m: [20, 0, 0]}\n",
        "    transform:\n      # where it stands\n      translation_m: [20, 0, 0]\n",
    )
    operations = [{"op": "remove", "path": "/objects/shed/transform/translation_m"}]
    assert _quick(text, operations) is None


def test_a_patch_the_scene_cannot_take_is_not_edited() -> None:
    wrong = [{"op": "replace", "path": "/objects/car/material", "value": "nothing"}]
    assert _quick(PLAIN, wrong) is None
    merge: Any = {"objects": {"car": {"material": "m1"}}}
    assert fastedit.edit_one_entry(PLAIN, merge, _current(PLAIN)) is None


@pytest.mark.parametrize(
    "edited",
    [
        None,
        "objects:\n  car:\n    material: m1\n  other: 1\n",
        "objects:\n  car:\n material: m1\n",
        "objects:\n  car:\n    material: [m1\n",
        "objects:\n  car:\n    material: m1 # <<\n",
    ],
    ids=["no-layout", "second-entry", "column", "syntax", "merge-key"],
)
def test_an_edited_entry_that_is_not_one_entry_is_refused(
    edited: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    current = _current(PLAIN)
    monkeypatch.setattr(fastedit, "patch_text", lambda *args, **kwargs: edited)
    assert fastedit.edit_one_entry(PLAIN, TO_M1, current) is None


def test_a_new_text_that_cannot_be_read_back_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    current = _current(PLAIN)
    real = fastedit.parse_yaml

    def broken(source: str, *, document: str = "", **more: Any) -> Any:
        if source.startswith("kind:"):
            raise SpecLoadError([])
        return real(source, document=document, **more)

    monkeypatch.setattr(fastedit, "GUARD_BYTES", 2**62)
    monkeypatch.setattr(fastedit, "_reported", [True])
    monkeypatch.setattr(fastedit, "parse_yaml", broken)
    assert fastedit.edit_one_entry(PLAIN, TO_M1, current) is None


SCATTERED = (
    PLAIN
    + """\
scatter:
  trees:
    count: 2
    region: {type: rectangle, center_m: [0, 40], size_m: [20, 20]}
    choices:
    - geometry: {type: sphere, radius_m: 1}
      material: m0
      semantic_class: tree
"""
)


CHOICE = """\
    - geometry: {type: sphere, radius_m: 1}
      material: m0
      semantic_class: tree
"""
SHAPE, MATERIAL = "{type: sphere, radius_m: 1}", "material: m0\n      semantic_class"


def _explicit_choice(gap: str) -> str:
    """The scatter choice with its first key written "- ? geometry"."""
    pad = " " * (len(gap) + 5)
    rest = f"{pad}material: m0\n{pad}semantic_class: tree\n"
    return f"    -{gap}? geometry\n{pad}: {SHAPE}\n{rest}"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (CHOICE, _explicit_choice(" ")),
        (CHOICE, _explicit_choice("   ")),
        (SHAPE, "{? type: sphere, radius_m: 1}"),
        (SHAPE, "{type: sphere,\n        # which\n        ? radius_m: 1}"),
        (MATERIAL, "materials: [material: m0]\n      semantic_class"),
        (MATERIAL, "!<tag:yaml.org,2002:str> material: m0\n      semantic_class"),
    ],
    ids=[
        "dash-key",
        "dash-spaces-key",
        "key-in-braces",
        "after-comment",
        "pair-in-brackets",
        "tag",
    ],
)
def test_what_the_layout_editor_cannot_take_anywhere_is_left_alone(old: str, new: str) -> None:
    assert _quick(SCATTERED, TO_M1) is not None
    text = SCATTERED.replace(old, new, 1)
    assert text != SCATTERED
    checked = check_text(text, kind="scene")
    assert checked.ok, (text, checked.issues)
    assert _quick(text, TO_M1) is None


def test_data_that_is_not_what_the_lines_say_is_not_edited(monkeypatch: pytest.MonkeyPatch) -> None:
    """The entry's lines are read before the edit and must say what the whole text said."""
    current = _current(PLAIN)
    real = fastedit.known_scene

    def other(text: str) -> KnownScene | None:
        known = real(text)
        assert known is not None
        objects = dict(known.data["objects"])  # type: ignore[call-overload]
        objects["car"] = {**objects["car"], "instance_id": 7}
        return replace(known, data={**known.data, "objects": objects})

    monkeypatch.setattr(fastedit, "known_scene", other)
    assert fastedit.edit_one_entry(PLAIN, TO_M1, current) is None


def test_a_reading_that_is_not_the_patched_data_is_not_stored_as_it_stands() -> None:
    current = _current(PLAIN)
    meant = check_text(PLAIN, kind="scene").spec
    assert meant is not None
    quick = fastedit.edit_one_entry(PLAIN, TO_M1, current)
    assert quick is not None
    new_text, known = quick
    assert as_it_stands("scene", "main", meant, known.spec, new_text) is None
    assert as_it_stands("scene", "main", known.spec, known.spec, new_text) is not None


@pytest.mark.parametrize(
    "new",
    ["aXcdefg", "abXdeYg", "abXfg", "abXYefgh", "abcdefg"],
    ids=["before", "after", "lost", "longer", "not-replaced"],
)
def test_only_the_range_may_change(new: str) -> None:
    assert fastedit._only_the_range_changed("abcdefg", "abXYefg", 2, 4, "XY")
    assert not fastedit._only_the_range_changed("abcdefg", new, 2, 4, "XY")


def test_the_quick_way_can_be_switched_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORSS_FAST_EDITS", "off")
    assert _quick(PLAIN, TO_M1) is None
