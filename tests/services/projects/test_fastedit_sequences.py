"""Many edits one after another on one remembered document, which is never read afresh in
between: every text is the one the same edit gives on a document read anew, and what is
remembered about where entries stand is what a new read finds."""

from typing import Any

import numpy as np
import pytest
from tests.services.projects.random_edits import SEED, patch, scene_text

from orss.errors import OrssError
from orss.services.projects import fastedit
from orss.services.projects.patching import apply_json_patch
from orss.services.projects.textpatch import patch_text
from orss.services.specs.documents import check_data, check_text, known_scene
from orss.services.specs.entry_marks import Marks, entry_marks
from orss.services.specs.serialization import parse_yaml

SEQUENCES, STEPS, CHUNKS = 8, 30, 6
_TAILS = ("", "", "\n", "\n\n", "    # deeper\n", "  # level\n", "# left\n", "\n      # far\n\n")


def _spaced(rng: np.random.Generator, text: str) -> str:
    """``text`` with blank lines and comments after entries and after lines inside them."""
    lines = []
    for line in text.splitlines(keepends=True):
        lines.append(line)
        if line.startswith("    ") and rng.random() < 0.25:
            lines.append(_TAILS[int(rng.integers(len(_TAILS)))])
    return "".join(lines)


SCATTER = """\
scatter:
  trees:
    count: 2
    region: {type: rectangle, center_m: [0, 400], size_m: [20, 20]}
    choices:
    - geometry: {type: sphere, radius_m: 1}
      material: m0
      semantic_class: tree_oak

    - geometry: {type: sphere, radius_m: 2}
      material: m0
      semantic_class: tree_oak
"""


def _scattered(rng: np.random.Generator, filled: dict[str, Any]) -> list[dict[str, Any]]:
    """An edit of the scatter entry's list of choices."""
    choices = filled["scatter"]["trees"]["choices"]
    at = "/scatter/trees/choices"
    if len(choices) > 1 and rng.random() < 0.5:
        return [{"op": "remove", "path": f"{at}/{int(rng.integers(len(choices)))}"}]
    if rng.random() < 0.6:
        return [{"op": "add", "path": f"{at}/-", "value": choices[0]}]
    return [{"op": "replace", "path": "/scatter/trees/count", "value": int(rng.integers(1, 4))}]


def _operations(
    rng: np.random.Generator, filled: dict[str, Any], last: str
) -> list[dict[str, Any]]:
    """Mostly edits of the entry edited last or of a neighbour of it."""
    names = list(filled["objects"])
    at = names.index(last) if last in names else 0
    near = names[max(0, min(len(names) - 1, at + int(rng.integers(-1, 2))))]
    base, values = f"/objects/{near}", [float(np.round(v, 3)) for v in rng.uniform(0.5, 9, 3)]
    moved = [f"{base}/transform/translation_m", f"{base}/transform/rotation_deg"]
    if rng.random() < 0.5:
        moved.reverse()
    choices: list[dict[str, Any]] = [
        {"op": "remove", "path": f"{base}/transform"},
        {"op": "remove", "path": f"{base}/transform/rotation_deg"},
        {"op": "remove", "path": f"{base}/transform/translation_m"},
        {"op": "remove", "path": f"{base}/instance_id"},
        {"op": "add", "path": f"{base}/transform", "value": {"translation_m": values}},
        {"op": "add", "path": f"{base}/transform/rotation_deg", "value": [0, 0, values[0]]},
        {"op": "add", "path": f"{base}/instance_id", "value": int(rng.integers(1, 9))},
        {"op": "add", "path": f"{base}/geometry/size_m", "value": values},
        {"op": "move", "from": moved[0], "path": moved[1]},
        {"op": "move", "from": base, "path": f"/objects/moved_{near}"},
        {"op": "remove", "path": base},
        {"op": "add", "path": "/objects/new", "value": filled["objects"][near]},
    ]
    weights = np.array([2, 2, 2, 2, 2, 2, 2, 2, 1, 0.3, 0.3, 0.3])
    if rng.random() < 0.3:
        return patch(rng, filled)
    count = 1 if rng.random() < 0.8 else 2
    chosen = rng.choice(len(choices), count, p=weights / weights.sum())
    return [choices[int(i)] for i in chosen]


def _fresh_marks(text: str) -> Marks | None:
    found: list[Marks | None] = []
    parse_yaml(text, document="scene", composed=lambda t, n: found.append(entry_marks(t, n)))
    return found[0]


@pytest.mark.parametrize("chunk", range(CHUNKS))
def test_a_long_run_of_edits_is_what_fresh_reads_give(chunk: int) -> None:
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 1000 + chunk]))
    taken = longest = 0
    for _ in range(SEQUENCES):
        text, last, run = _spaced(rng, scene_text(rng) + SCATTER), "o1", 0
        for _ in range(STEPS):
            head = check_text(text, kind="scene")  # remembered, after a quick edit
            assert head.spec is not None, (text, head.errors)
            current = head.spec.model_dump(mode="json")
            if not current["objects"]:
                break
            operations = (
                _scattered(rng, current) if rng.random() < 0.25 else _operations(rng, current, last)
            )
            try:
                patched = apply_json_patch(current, operations)
            except OrssError:
                continue
            whole = check_data(patched, "scene")
            if whole.spec is None or not whole.ok:
                continue
            usual = patch_text(text, operations, current)  # reads the whole text
            quick = fastedit.edit_one_entry(text, operations, current)
            if quick is None:
                read = None if usual is None else check_text(usual, kind="scene")
                if usual is None or read is None or not read.ok:
                    continue
                text, run = usual, 0
            else:
                assert quick[0] == usual, (text, operations)
                text, run = quick[0], run + 1
                taken += 1
                longest = max(longest, run)
            kept = known_scene(text)
            if kept is not None:
                assert kept.marks == _fresh_marks(text), (text, operations)
            last = str(operations[0]["path"]).split("/")[2]
    # Not vacuous: many edits were quick, several of them one after another.
    assert taken >= 10, taken
    assert longest >= 4, longest


CHOICES = """\
kind: scene
schema_version: 0
sun: {type: angles, solar_zenith_deg: 40, solar_azimuth_deg: 160}
ground: {material: m0}
materials:
  m0:
    reflectance: 0.1
scatter:
  trees:
    count: 2
    region: {type: rectangle, center_m: [0, 40], size_m: [20, 20]}
    choices:
    - geometry: {type: sphere, radius_m: 1}
      material: m0
      semantic_class: tree_oak

    - geometry: {type: sphere, radius_m: 2}
      material: m0
      semantic_class: tree_oak

  shrubs:
    count: 1
    region: {type: rectangle, center_m: [40, 0], size_m: [5, 5]}
    choices:
    - geometry: {type: sphere, radius_m: 1}
      material: m0
      semantic_class: tree_oak
"""
CHOICE = {"geometry": {"type": "sphere", "radius_m": 3}, "material": "m0"}


def test_a_blank_line_left_at_the_end_of_an_edited_entry_is_not_taken_for_part_of_it() -> None:
    """Removing a list's last item leaves the blank line before it at the entry's end."""
    text = CHOICES
    steps: list[dict[str, Any]] = [
        {"op": "remove", "path": "/scatter/trees/choices/1"},
        {
            "op": "add",
            "path": "/scatter/trees/choices/-",
            "value": CHOICE | {"semantic_class": "a"},
        },
        {"op": "remove", "path": "/scatter/trees/choices/1"},
        {"op": "replace", "path": "/scatter/shrubs/count", "value": 3},
        {"op": "add", "path": "/scatter/trees/seed", "value": 4},
    ]
    for step in steps:
        head = check_text(text, kind="scene")
        assert head.spec is not None, (text, head.errors)
        current = head.spec.model_dump(mode="json")
        usual = patch_text(text, [step], current)
        quick = fastedit.edit_one_entry(text, [step], current)
        assert quick is not None, step
        assert quick[0] == usual, step
        text = quick[0]
        kept = known_scene(text)
        assert kept is not None
        assert kept.marks == _fresh_marks(text), step
