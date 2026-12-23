"""Where the entries of a scene's ``materials``, ``objects`` and ``scatter`` stand in its text.

Taken from the node marks of the read that validates a text, and kept with it, so that an edit
of one entry need not read the whole text again (:mod:`orss.services.projects.fastedit`).
An entry's span is its lines: from the line of its key to the last line of its value, with the
comments indented further than the key that follow it (the lines
:mod:`orss.services.specs.layout` would call the entry's own).
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass

import yaml

__all__ = ["SECTIONS", "Marks", "entry_marks", "lines_stay_inside", "plain_enough"]
_EXPLICIT_KEY = re.compile(r"[{\[,](?:\s|#[^\n]*\n)*\?")
"""A "?" where a key in braces may start. A string can look like one; that only costs speed."""

SECTIONS = ("materials", "objects", "scatter")


@dataclass(frozen=True, slots=True)
class Marks:
    """``(section, name)`` to the ``(start, end)`` characters of the entry, in text order. Only
    entries that can be edited by themselves are listed."""

    spans: dict[tuple[str, str], tuple[int, int]]


def plain_enough(text: str) -> bool:
    """Whether ``text`` holds nothing that could make a part of it mean something else than it
    means in place: no tab, CR, byte-order mark, tag, merge key, explicit key or document
    marker. (Anchors and aliases are refused by the reader.) It errs on the side of "no"."""
    return not (
        any(part in text for part in ("\t", "\r", "!!", "!<", "<<", "\n---", "\n..."))
        or text.startswith(("\ufeff", "---", "..."))
        # an explicit key, also as the first of a list item ("- ? key")
        or any(line.lstrip(" -").startswith("?") for line in text.split("\n"))
    )


def lines_stay_inside(fragment: str, column: int) -> bool:
    """Whether ``fragment`` is whole lines of one entry at ``column``: the first at exactly that
    column, every other one indented further, comments too (their owner would be unclear)."""
    lines = fragment.split("\n")
    if lines.pop() != "" or not lines:
        return False
    indents = [len(line) - len(line.lstrip(" ")) for line in lines if line.strip()]
    return bool(indents) and indents[0] == column and all(i > column for i in indents[1:])


def _nodes(node: yaml.Node) -> Iterator[yaml.Node]:
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        if isinstance(current, yaml.MappingNode):
            stack.extend(part for pair in current.value for part in pair)
        elif isinstance(current, yaml.SequenceNode):
            stack.extend(current.value)


def _editable(text: str, node: yaml.Node) -> bool:
    return (
        isinstance(node, yaml.MappingNode)
        and not node.flow_style
        and not any(isinstance(n, yaml.ScalarNode) and n.style in ("|", ">") for n in _nodes(node))
    )


def entry_marks(text: str, root: yaml.Node) -> Marks | None:
    """The marks of the composed ``text``, or ``None`` if no entry of it may be edited alone."""
    if not (isinstance(root, yaml.MappingNode) and not root.flow_style and plain_enough(text)):
        return None
    # A "key: value" pair without braces inside brackets, or an explicit key inside braces:
    # the layout editor refuses such a document as a whole, and so must an edit of one of its
    # entries.
    if any(
        isinstance(node, yaml.MappingNode)
        and node.flow_style
        and (
            text[node.start_mark.index] != "{"
            or _EXPLICIT_KEY.search(text, node.start_mark.index, node.end_mark.index)
        )
        for node in _nodes(root)
    ):
        return None

    def line_start(position: int) -> int:
        return text.rfind("\n", 0, position) + 1

    spans: dict[tuple[str, str], tuple[int, int]] = {}
    top = root.value
    for place, (section_key, section) in enumerate(top):
        name = section_key.value
        if name not in SECTIONS or not isinstance(section, yaml.MappingNode) or section.flow_style:
            continue
        after = (
            line_start(top[place + 1][0].start_mark.index) if place + 1 < len(top) else len(text)
        )
        entries = section.value
        for index, (key, value) in enumerate(entries):
            at = key.start_mark.index
            start = line_start(at)
            stop = after
            if index + 1 < len(entries):
                stop = line_start(entries[index + 1][0].start_mark.index)
            column = at - start
            if text[start:at].strip() or not _editable(text, value):
                continue
            lines = text[start:stop].splitlines(keepends=True)
            while len(lines) > 1:
                last = lines[-1].lstrip(" ")
                shallow = len(lines[-1]) - len(last) <= column
                if last.strip() and not (last.startswith("#") and shallow):
                    break
                lines.pop()
            fragment = "".join(lines)
            if lines_stay_inside(fragment, column):
                spans[name, str(key.value)] = (start, start + len(fragment))
    return Marks(spans)
