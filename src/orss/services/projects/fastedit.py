"""Editing one entry of a large scene without reading the whole text again.

The usual edit of a patch (:mod:`.textpatch`) reads the text into a syntax tree and the result
is read back and validated; for 5,000 objects that is over three seconds. When a JSON Patch
changes only the inside of one material, object or scatter entry, the same edit is made on a
small document that holds that entry alone, and the result is put back in its lines.

**Why the result reads as intended.** The entry's lines are those of the node marks of the
read that validated the text (:mod:`orss.services.specs.entry_marks`). A block entry starts a
line at its column, every other line of it is indented further, and what follows it is not. So
YAML reads the lines of the entry by themselves, and the text outside them as before, whatever
the entry holds. That is checked for the lines before and after the edit; the small document
must read back (before the edit) as the entry read from the whole text; the whole document with
the new entry in it is validated, and must have the canonical form of the patched data. For
texts under :data:`GUARD_BYTES` the whole new text is read back too.

**Longer texts** are not read back: their guard is what is checked for every text. The text
before and after the entry's lines is compared with the old one, character for character; the span
starts a line and what follows it is indented no further than the entry; the entry's first line
stays; the lines by themselves read as the entry did before the edit; and the document with the
edited entry is validated whole and compared with the patched data.

Anything else, and any doubt, is left to the usual path: ``None`` is returned. The environment
variable ``ORSS_FAST_EDITS=off`` leaves every edit to it.
"""

import json
import logging
import os
from typing import Any

import yaml

from orss.errors import SpecLoadError
from orss.services.projects.patching import parse_pointer
from orss.services.projects.textpatch import patch_text
from orss.services.specs.documents import KnownScene, check_known_data, known_scene
from orss.services.specs.entry_marks import (
    SECTIONS,
    Marks,
    entry_marks,
    lines_stay_inside,
    plain_enough,
)
from orss.services.specs.serialization import MAX_DOCUMENT_BYTES, parse_yaml
from orss.specs.issues import json_pointer

__all__ = ["GUARD_BYTES", "edit_one_entry"]

FAST_EDITS_VARIABLE = "ORSS_FAST_EDITS"
GUARD_BYTES = 200_000
"""A new text shorter than this is read back whole, where that costs little."""

_log = logging.getLogger(__name__)
_reported: list[bool] = []


def _same(a: object, b: object) -> bool:
    """The same data: types, key order and every float."""
    return json.dumps(a) == json.dumps(b)


def _entry_of(patch: object) -> tuple[str, str] | None:
    """The one entry that every operation of the JSON Patch ``patch`` works inside, if any."""
    if not isinstance(patch, list) or not patch:
        return None
    found: set[tuple[str, str]] = set()
    for operation in patch:
        if operation["op"] not in ("add", "replace", "remove", "test"):
            return None
        tokens = parse_pointer(operation["path"])
        if len(tokens) < 3 or tokens[0] not in SECTIONS:
            return None
        found.add((tokens[0], tokens[1]))
    return found.pop() if len(found) == 1 else None


def _named_elsewhere(data: object, section: str, name: str) -> bool:
    """Whether anything outside the entry holds its name as a value."""
    stack: list[object] = [data]
    own = data[section][name]  # type: ignore[index]
    while stack:
        node = stack.pop()
        if node is own:
            continue
        if isinstance(node, dict):
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
        elif node == name:
            return True
    return False


def _on_line_borders(text: str, start: int, end: int, column: int) -> bool:
    """Whether the span starts a line, and what follows it is not a part of the entry: the next
    line that says anything is indented no further than the entry."""
    if start and text[start - 1] != "\n":
        return False
    while end < len(text):
        stop = text.find("\n", end)
        stop = len(text) if stop < 0 else stop + 1
        line = text[end:stop].lstrip(" ")
        if line.strip() and not line.startswith("#"):
            return stop - end - len(line) <= column
        end = stop
    return True


def _only_the_range_changed(old: str, new: str, start: int, end: int, fragment: str) -> bool:
    """Whether ``new`` is ``old`` with ``old[start:end]`` replaced by ``fragment`` and not a
    character else. Cheap, so it is asked of texts of every length."""
    after = start + len(fragment)
    return new[:start] == old[:start] and new[start:after] == fragment and new[after:] == old[end:]


def _report() -> None:
    """Log, once, that a quick edit came out wrong. It is a bug, and the usual way hides it."""
    if not _reported:
        _reported.append(True)
        _log.error("an edit of one entry did not read back; the whole text is edited")


def _read_entry(
    section: str, name: str, text: str, marks: list[Marks | None] | None = None
) -> tuple[Any, dict[str, int]] | None:
    """The data and line numbers of a small document that must hold the entry and no other.
    With ``marks``, where the entry stands in it is appended."""

    def composed(read: str, root: yaml.Node) -> None:
        if marks is not None:
            marks.append(entry_marks(read, root))

    try:
        parsed = parse_yaml(text, document="scene", composed=composed)
    except SpecLoadError:
        return None
    data = parsed.data
    if not (
        isinstance(data, dict)
        and list(data) == [section]
        and isinstance(data[section], dict)
        and list(data[section]) == [name]
    ):
        return None
    return data[section][name], dict(parsed.lines)


def _new_lines(
    known: KnownScene,
    section: str,
    name: str,
    before: int,
    old: int,
    new: int,
    small: dict[str, int],
) -> dict[str, int]:
    """The line numbers after the entry, whose first line followed ``before`` lines, went from
    ``old`` lines to ``new``. In the small document that first line is line 2."""
    own = json_pointer([section, name])
    lines: dict[str, int] = {}
    for pointer, line in known.lines.items():
        if pointer != own and not pointer.startswith(own + "/"):
            lines[pointer] = line + new - old if line > before + old else line
    for pointer, line in small.items():
        if pointer == own or pointer.startswith(own + "/"):
            lines[pointer] = line - 1 + before
    return lines


def _new_marks(
    marks: Marks, key: tuple[str, str], length: int, small: Marks | None, head: int
) -> Marks:
    """The marks after the entry's lines became ``length`` characters. The entry's own span is
    the one a read of ``small``, whose first ``head`` characters open the section, gives it:
    an edit can leave a blank line at its end that is no part of it."""
    start, end = marks.spans[key]
    delta = length - (end - start)
    spans = {
        other: (a + delta, b + delta) if a > start else (a, b)
        for other, (a, b) in marks.spans.items()
    }
    own = None if small is None else small.spans.get(key)
    if own is None:  # not an entry that may be edited by itself
        del spans[key]
    else:
        spans[key] = (start + own[0] - head, start + own[1] - head)
    return Marks(spans)


def edit_one_entry(text: str, patch: object, current: Any) -> tuple[str, KnownScene] | None:
    """``text`` with the JSON Patch applied to the one entry it works inside, and what the new
    text says, already validated and remembered; or ``None`` to take the usual path.

    Args:
        text: the document as stored, which validates.
        patch: a JSON Patch that has already applied to ``current`` without an error.
        current: the document with every default filled in.

    What it returns is valid; whether it says what was meant (the canonical form of the
    patched data) is for the caller to compare.
    """
    if os.environ.get(FAST_EDITS_VARIABLE, "").strip().lower() in ("off", "0", "none"):
        return None
    key = _entry_of(patch)
    known = None if key is None else known_scene(text)
    if key is None or known is None or key not in known.marks.spans:
        return None
    section, name = key
    start, end = known.marks.spans[key]
    head, fragment = f"{section}:\n", text[start:end]
    column = len(fragment) - len(fragment.lstrip(" "))
    if not (
        lines_stay_inside(fragment, column) and _on_line_borders(text, start, end, column)
    ) or _named_elsewhere(known.data, section, name):
        return None
    before_edit = _read_entry(section, name, head + fragment)
    if before_edit is None or not _same(before_edit[0], known.data[section][name]):  # type: ignore[index]
        return None
    emptied: list[bool] = []
    small = patch_text(
        head + fragment, patch, {section: {name: current[section][name]}}, emptied=emptied
    )
    if small is None or emptied or not small.startswith(head):
        return None
    new_fragment = small[len(head) :]
    if (
        not lines_stay_inside(new_fragment, column)
        or new_fragment.split("\n", 1)[0] != fragment.split("\n", 1)[0]
        or not plain_enough(new_fragment)
    ):
        return None
    small_marks: list[Marks | None] = []
    after_edit = _read_entry(section, name, small, small_marks)
    new_text = text[:start] + new_fragment + text[end:]
    if after_edit is None or len(new_text.encode("utf-8")) > MAX_DOCUMENT_BYTES:
        return None
    if not _only_the_range_changed(text, new_text, start, end, new_fragment):
        _report()
        return None
    data = dict(known.data)
    data[section] = {**data[section], name: after_edit[0]}  # type: ignore[dict-item]
    if len(new_text) < GUARD_BYTES:
        try:
            read_back = parse_yaml(new_text, document="scene").data
        except SpecLoadError:
            read_back = None
        if not _same(read_back, data):
            _report()
            return None
    lines = _new_lines(
        known,
        section,
        name,
        text.count("\n", 0, start),
        fragment.count("\n"),
        new_fragment.count("\n"),
        after_edit[1],
    )
    marks = _new_marks(known.marks, key, len(new_fragment), small_marks[0], len(head))
    spec = check_known_data(new_text, data, lines, marks)
    if spec is None:
        return None
    return new_text, KnownScene(spec, data, lines, marks)
