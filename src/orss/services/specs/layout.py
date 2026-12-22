"""Editing the data of a YAML document while keeping its comments and layout.

The text is read into a concrete syntax tree whose pieces are slices of the text itself
(:func:`read_tree`): each entry of a block mapping or list keeps the comment lines that belong to
it, its ``key:`` or ``-``, and everything after that up to the next entry. :class:`Work` is the
same document as editable data that remembers which slice every value came from, and
:func:`render` writes it back: a value that did not change is its original slice, byte for byte,
and only what did change is written anew. The parser is the one that reads the document (the
same safe loader), so no second reading of YAML can disagree with the first.

**Which comment belongs to an entry** (it moves with the entry and goes when it is removed):

* the comment lines directly above it, with no blank line between, indented no further than
  the entry itself;
* the comment at the end of its own line or lines;
* comment lines inside its value, and comment lines after it that are indented further than it.

Every other comment (the header of the document, a comment followed by a blank line, one after
the last entry at the entry's own indentation) belongs to no entry and stays. In a flow
collection (``[a, b]``, ``{a: 1}``) a comment after the comma on the same line belongs to the
item before the comma, and a comment on its own line to the item after it.

A new value is written in the canonical style
(:func:`~orss.services.specs.serialization.dump_yaml`), in braces if the other entries of the
collection are.

The editor does not promise to handle every text the parser accepts: it raises
:class:`UnsupportedLayout` for one it cannot (explicit ``?`` keys, a ``key: value`` pair
without braces inside a list in brackets), and a caller must in any case parse the result and
compare it with the data it meant to write.
"""

import bisect
import difflib
import itertools
import json
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import yaml

from orss.services.specs.serialization import (
    _CanonicalDumper,
    _CoreLoader,
    _scalar,
    dump_yaml,
)

__all__ = [
    "Budget",
    "Slot",
    "UnsupportedLayout",
    "Work",
    "emptied_comments",
    "plain",
    "read_tree",
    "reconcile",
    "render",
]


_MAX_MATCHED_PAIRS = 250_000
"""Most (old item, new item) pairs compared to find which list items stayed."""


@dataclass(slots=True)
class Budget:
    """How many pairs of list items may still be compared, over a whole patch."""

    pairs: int = _MAX_MATCHED_PAIRS


class UnsupportedLayout(Exception):  # noqa: N818 - an internal signal, never raised to a caller
    """The text is laid out in a way this editor does not handle."""


# ---------------------------------------------------------------------- source tree


@dataclass(eq=False, slots=True)
class _Source:
    """A node of the text. ``start`` and ``end`` are character positions."""

    kind: str  # "map", "seq" or "scalar"
    start: int
    end: int
    value: object = None
    style: str | None = None
    flow: bool = False
    entries: list["_Block"] | list["_Flow"] = field(default_factory=list)
    column: int = 0  # of the entries of a block collection
    close: str = ""  # flow: the trivia before the closing bracket
    comma: bool = False  # flow: the last item has a trailing comma
    text: str = ""  # scalars and flow collections: the slice itself


@dataclass(eq=False, slots=True)
class _Block:
    """An entry of a block mapping or list."""

    key: str | None
    node: _Source
    column: int
    gap: str  # comments and blank lines before it that belong to no entry
    lead: str  # the comment lines that belong to it
    marker: str  # "key:" or "-"
    rest: str  # everything after the marker, to the end of the entry
    vs: int  # where the value starts and ends inside ``rest``
    ve: int


@dataclass(eq=False, slots=True)
class _Flow:
    """An item of a flow mapping or list: ``lead core after [,] eol``."""

    key: str | None
    node: _Source
    lead: str
    core: str
    vs: int
    after: str
    eol: str


class _Reader:
    def __init__(self, text: str) -> None:
        self.text = text
        self.starts = [0]
        at = text.find("\n")
        while at >= 0:
            self.starts.append(at + 1)
            at = text.find("\n", at + 1)

    @cached_property
    def dashes(self) -> dict[int, list[int]]:
        """Where each ``-`` of a block list is, by column (a second reading of the text, done
        only if there is such a list)."""
        found: dict[int, list[int]] = {}
        for token in yaml.scan(self.text, Loader=_CoreLoader):
            if isinstance(token, yaml.BlockEntryToken):
                index = token.start_mark.index
                found.setdefault(self.column(index), []).append(index)
        return found

    def line_start(self, pos: int) -> int:
        return self.starts[bisect.bisect_right(self.starts, pos) - 1]

    def column(self, pos: int) -> int:
        return pos - self.line_start(pos)

    def line_end(self, pos: int) -> int:
        """The position after the line that holds the character before ``pos``."""
        if pos > 0 and self.text[pos - 1] == "\n":
            return pos
        at = self.text.find("\n", pos)
        return len(self.text) if at < 0 else at + 1

    def tail_end(self, pos: int, column: int) -> int:
        """``pos`` plus the comment lines after it that are indented further than ``column``."""
        end = at = pos
        while at < len(self.text):
            after = self.line_end(at + 1)
            line = self.text[at:after]
            stripped = line.strip()
            if stripped:
                if not stripped.startswith("#") or len(line) - len(line.lstrip()) <= column:
                    break
                end = after
            at = after
        return end

    def lead_start(self, line_start: int, lowest: int, column: int) -> int:
        at = line_start
        while at > lowest:
            before = self.line_start(at - 1)
            line = self.text[before:at]
            if (
                before < lowest
                or not line.strip().startswith("#")
                or len(line) - len(line.lstrip()) > column
            ):
                break
            at = before
        return at

    # ------------------------------------------------------------------ nodes

    def inline(self, node: yaml.Node) -> _Source:
        """A scalar or a flow collection."""
        start, end = node.start_mark.index, node.end_mark.index
        if isinstance(node, yaml.ScalarNode):
            if node.style in ("|", ">"):
                body = self.text[start:end]
                if "+" not in body.split("\n", 1)[0].split("#")[0]:
                    end = start + len(_block_content(body)) + 1
            elif node.style is None and node.value == "":
                end = start
            value = _scalar(node, [], "")
            return _Source(
                "scalar", start, end, value=value, style=node.style, text=self.text[start:end]
            )
        return self.flow(node)

    def flow(self, node: yaml.Node) -> _Source:
        start, end = node.start_mark.index, node.end_mark.index
        kind = "map" if isinstance(node, yaml.MappingNode) else "seq"
        if self.text[start] != ("{" if kind == "map" else "["):
            raise UnsupportedLayout("a flow collection without brackets")
        source = _Source(kind, start, end, flow=True, text=self.text[start:end])
        pairs = node.value if kind == "map" else [(None, item) for item in node.value]
        spans: list[tuple[str | None, int, int, _Source]] = []
        for key_node, value_node in pairs:
            value = self.inline(value_node)
            first = value.start if key_node is None else key_node.start_mark.index
            key = None if key_node is None else str(key_node.value)
            spans.append((key, first, max(value.end, first), value))
        entries: list[_Flow] = []
        lead = self.text[start + 1 : spans[0][1]] if spans else ""
        source.close = "" if spans else self.text[start + 1 : end - 1]
        for index, (key, first, last, value) in enumerate(spans):
            following = spans[index + 1][1] if index + 1 < len(spans) else end - 1
            after, comma, eol, rest = _split_gap(self.text[last:following])
            entries.append(
                _Flow(
                    key,
                    value,
                    lead,
                    self.text[first:last],
                    value.start - first,
                    after,
                    eol,
                )
            )
            if index + 1 < len(spans):
                if not comma:
                    raise UnsupportedLayout("no comma between flow items")
                lead = rest
            else:
                source.close, source.comma = rest, comma
        source.entries = entries
        return source

    def block(self, node: yaml.Node, region: int, *, root: bool = False) -> _Source:
        kind = "map" if isinstance(node, yaml.MappingNode) else "seq"
        column = self.column(node.start_mark.index)
        entries: list[_Block] = []
        end = region
        if kind == "map":
            pairs = node.value
        else:
            dashes = self.dashes.get(column, [])
            first = bisect.bisect_left(dashes, node.start_mark.index)
            pairs = [(None, item) for item in node.value]
            if first + len(pairs) > len(dashes):
                raise UnsupportedLayout("a list without its dashes")
        for index, (key_node, value_node) in enumerate(pairs):
            if key_node is None:
                marker_at = dashes[first + index]
                after_marker = marker_at + 1
                key = None
            else:
                marker_at = key_node.start_mark.index
                after_marker = key_node.end_mark.index
                while after_marker < len(self.text) and self.text[after_marker] in " \t":
                    after_marker += 1
                if self.text[after_marker : after_marker + 1] != ":":
                    raise UnsupportedLayout("an explicit key")
                after_marker += 1
                key = str(key_node.value)
            line = self.line_start(marker_at)
            compact = self.text[line:marker_at].strip() != ""
            value = self.value(value_node, after_marker)
            content = self.line_end(max(value.end, after_marker))
            own_end = self.tail_end(content, column)
            if compact:
                begin = lead_end = marker_at
            else:
                begin, lead_end = self.lead_start(line, end, column), line
                if root and index == 0 and begin == 0:
                    begin = line  # on the first line of the file: a licence or a title
            entries.append(
                _Block(
                    key,
                    value,
                    column,
                    gap=self.text[end:begin],
                    lead=self.text[begin:lead_end],
                    marker=self.text[marker_at:after_marker],
                    rest=self.text[after_marker:own_end],
                    vs=value.start - after_marker,
                    ve=max(value.end, value.start) - after_marker,
                )
            )
            end = own_end
        return _Source(kind, region, end, column=column, entries=entries)

    def value(self, node: yaml.Node, after_marker: int) -> _Source:
        if isinstance(node, yaml.ScalarNode) or getattr(node, "flow_style", False):
            source = self.inline(node)
            if source.start < after_marker:  # an empty value marked before its marker
                source.start = source.end = after_marker
            return source
        first = node.start_mark.index
        line_break = self.text.find("\n", after_marker, first)
        return self.block(node, first if line_break < 0 else line_break + 1)


def _block_content(body: str) -> str:
    """A ``|`` or ``>`` block without the blank lines that are not part of its value: a line of
    spaces indented further than the block's text is content."""
    lines = body.split("\n")
    text = next((line for line in lines[1:] if line.strip()), "")
    indent = len(text) - len(text.lstrip(" "))
    while len(lines) > 1 and not lines[-1].strip() and len(lines[-1]) <= indent:
        lines.pop()
    return "\n".join(lines)


def _split_gap(segment: str) -> tuple[str, bool, str, str]:
    """``(before the comma, was there one, comment on the comma's line, what follows)`` for the
    text between two flow items (or the last item and the closing bracket)."""
    at = 0
    while at < len(segment) and segment[at] != ",":
        if segment[at] == "#":
            newline = segment.find("\n", at)
            at = len(segment) if newline < 0 else newline
        elif not segment[at].isspace():
            raise UnsupportedLayout("unexpected text between flow items")
        else:
            at += 1
    comma = at < len(segment)
    before, rest = (segment[:at], segment[at + 1 :]) if comma else ("", segment)
    newline = rest.find("\n")
    if newline >= 0 and rest[:newline].lstrip().startswith("#"):
        return before, comma, rest[: newline + 1], rest[newline + 1 :]
    return before, comma, "", rest


# ---------------------------------------------------------------------- work tree


@dataclass(eq=False, slots=True)
class Work:
    """A value being edited. ``src`` is the text it came from (``None``: written anew)."""

    kind: str
    src: _Source | None = None
    value: object = None
    keys: dict[str, "Slot"] = field(default_factory=dict)
    items: list["Slot"] = field(default_factory=list)

    @property
    def slots(self) -> list[tuple[str | None, "Slot"]]:
        if self.kind == "map":
            return list(self.keys.items())
        return [(None, slot) for slot in self.items]


@dataclass(eq=False, slots=True)
class Slot:
    """A place in a collection; ``entry`` is the entry of the text it occupies, if any."""

    node: Work
    entry: "_Block | _Flow | None" = None


def fresh(value: object) -> Work:
    """``value`` as a node that has no text yet."""
    if isinstance(value, dict):
        return Work("map", keys={str(k): Slot(fresh(v)) for k, v in value.items()})
    if isinstance(value, list | tuple):
        return Work("seq", items=[Slot(fresh(v)) for v in value])
    return Work("scalar", value=value)


def _from_source(src: _Source) -> Work:
    node = Work(src.kind, src, src.value)
    for entry in src.entries:
        slot = Slot(_from_source(entry.node), entry)
        if src.kind == "map":
            node.keys[str(entry.key)] = slot
        else:
            node.items.append(slot)
    return node


def plain(node: Work) -> Any:
    """The data of a node."""
    if node.kind == "map":
        return {key: plain(slot.node) for key, slot in node.keys.items()}
    if node.kind == "seq":
        return [plain(slot.node) for slot in node.items]
    return node.value


def _same_scalar(a: object, b: object) -> bool:
    """Whether writing ``b`` in place of ``a`` would change nothing (``150`` is ``150.0``)."""
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str):
        return type(a) is type(b) and a == b
    if a == 0 and b == 0:
        return math.copysign(1.0, a) == math.copysign(1.0, b)
    return a == b


def _key(value: object) -> str:
    return json.dumps(value, sort_keys=True)


def reconcile(
    slot: Slot, value: object, filled: object = None, budget: Budget | None = None
) -> None:
    """Make ``slot`` hold ``value``, keeping the text of every part that stays the same: common
    keys are reconciled in turn, and list items are matched by their content.

    Args:
        filled: what the slot means now, with defaults filled in. A key the text leaves out
            stays left out if ``value`` only repeats what it already means.
        budget: what matching list items may still cost (shared by the operations of a patch).
    """
    node = slot.node
    budget = Budget() if budget is None else budget
    if node.kind == "map" and isinstance(value, dict):
        for key in [k for k in node.keys if k not in value]:
            del node.keys[key]
        means = filled if isinstance(filled, dict) else {}
        if "type" in value and value["type"] != means.get("type"):
            means = {}  # another variant has other defaults
        for key, item in value.items():
            if key in node.keys:
                reconcile(node.keys[key], item, means.get(key), budget)
            elif not (key in means and _key(means[key]) == _key(item)):
                node.keys[key] = Slot(fresh(item))
    elif node.kind == "seq" and isinstance(value, list):
        old = node.items
        opcodes = _align([_key(plain(s.node)) for s in old], [_key(v) for v in value], budget)
        was = filled if isinstance(filled, list) else []
        items: list[Slot] = []
        for tag, i1, i2, j1, j2 in opcodes:
            if tag == "equal":
                items += old[i1:i2]
                continue
            for offset, item in enumerate(value[j1:j2]):
                if i1 + offset < i2:
                    at = i1 + offset
                    reconcile(old[at], item, was[at] if at < len(was) else None, budget)
                    items.append(old[at])
                else:
                    items.append(Slot(fresh(item)))
        node.items = items
    elif not (
        node.kind == "scalar"
        and not isinstance(value, dict | list)
        and _same_scalar(node.value, value)
    ):
        slot.node = fresh(value)


def _align(old: list[str], new: list[str], budget: Budget) -> list[tuple[str, int, int, int, int]]:
    """Opcodes (as :class:`difflib.SequenceMatcher` gives them) that turn ``old`` into ``new``.
    Lists come from untrusted patches and matching is quadratic at worst, so long differing
    middles are paired by position."""
    start = 0
    while start < min(len(old), len(new)) and old[start] == new[start]:
        start += 1
    end = 0
    while end < min(len(old), len(new)) - start and old[-1 - end] == new[-1 - end]:
        end += 1
    i2, j2 = len(old) - end, len(new) - end
    middle = [("replace", start, i2, start, j2)]
    if (i2 - start) * (j2 - start) <= budget.pairs:
        budget.pairs -= (i2 - start) * (j2 - start)
        matcher = difflib.SequenceMatcher(None, old[start:i2], new[start:j2], autojunk=False)
        middle = [
            (tag, a + start, b + start, c + start, d + start)
            for tag, a, b, c, d in matcher.get_opcodes()
        ]
    return [("equal", 0, start, 0, start), *middle, ("equal", i2, len(old), j2, len(new))]


# ---------------------------------------------------------------------- rendering


def _shift(text: str, delta: int, *, first: bool = True) -> str:
    """Indent (or outdent) the non-blank lines of ``text`` by ``delta`` columns."""
    if not delta or not text:
        return text
    lines = text.split("\n")
    for index in range(0 if first else 1, len(lines)):
        line = lines[index]
        if line.strip():
            spaces = len(line) - len(line.lstrip(" "))
            lines[index] = " " * delta + line if delta > 0 else line[min(spaces, -delta) :]
    return "\n".join(lines)


class _InlineDumper(_CanonicalDumper):
    """The canonical dumper with every list in brackets."""


_InlineDumper.add_representer(
    list,
    lambda dumper, data: dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True),
)


def _inline(value: object, style: str | None = None) -> str:
    """A scalar or a small collection on one line."""
    if isinstance(value, str) and ("\n" in value or style in ("'", '"')):
        style = '"' if "\n" in value else style
    else:
        style = None
    dumped: str = yaml.dump(
        value if style else [value],
        Dumper=_InlineDumper,
        default_flow_style=True,
        default_style=style,
        allow_unicode=True,
        sort_keys=False,
        width=1 << 30,
    )
    dumped = _readable(dumped.removesuffix("\n").removesuffix("\n..."))
    return dumped if style else dumped[1:-1]


_WIDE_ESCAPE = re.compile(r"(?<!\\)((?:\\\\)*)\\U([0-9A-F]{8})")


def _readable(dumped: str) -> str:
    """Characters beyond the basic plane (emoji) as themselves, not as ``\\U...`` escapes."""

    def shown(found: re.Match[str]) -> str:
        char = chr(int(found[2], 16))
        return found[1] + char if char.isprintable() else found[0]

    return _WIDE_ESCAPE.sub(shown, dumped)


def _literal(value: str, column: int, old: str) -> str | None:
    """``value`` as a ``|`` block in place of the block ``old``, or ``None`` when that style
    cannot hold it simply. The indentation of ``old`` is kept (at least ``column``), so that a
    comment that followed it does not become part of the new block."""
    body = value.rstrip("\n")
    ending = len(value) - len(body)
    # A value ending in blank lines needs "|+", which would also take any that follow it.
    if not body or body[0] in " \t\n" or "\r" in value or ending > 1:
        return None
    chomp = "" if ending else "-"
    indicator_line, *content = old.split("\n")
    first = next((line for line in content if line.strip()), "")
    column = max(len(first) - len(first.lstrip(" ")), column)
    comment = indicator_line[indicator_line.find("#") :] if "#" in indicator_line else ""
    lines = [" " * column + line if line else "" for line in body.split("\n")]
    head = f"|{chomp}" + (f"  {comment}" if comment else "")
    return "\n".join([head, *lines]) + "\n"


def _unchanged(node: Work, src: _Source) -> bool:
    if node.src is not src or len(node.slots) != len(src.entries):
        return False
    return all(
        _keeps(key, slot, entry) for (key, slot), entry in zip(node.slots, src.entries, strict=True)
    )


def _keeps(key: str | None, slot: Slot, entry: Any) -> bool:
    """Whether ``slot`` under ``key`` is still ``entry`` with the same value."""
    return (
        id(slot.entry) == id(entry)
        and (key is None or key == entry.key)
        and _unchanged(slot.node, entry.node)
    )


def _wants_block(node: Work, flow_siblings: bool) -> bool:
    """Whether a value written anew goes on the lines below its key."""
    if node.kind == "scalar" or not node.slots or flow_siblings:
        return False
    return node.kind == "map" or any(s.node.kind != "scalar" for s in node.items)


def _block_text(node: Work, column: int) -> str:
    return _shift(_readable(dump_yaml(plain(node))), column)


def _flow_siblings(src: _Source | None) -> bool:
    return src is not None and any(
        e.node.kind != "scalar" and e.node.flow and e.node.entries for e in src.entries
    )


def _render_block(node: Work, src: _Source) -> str:
    """The entries of a block collection, with the gaps of removed entries kept in place."""
    used = {id(slot.entry) for _, slot in node.slots}
    gaps: dict[int, str] = {}
    pending = ""
    top = ""  # before the first entry (a heading): it stays at the top, whatever comes first
    for index, entry in enumerate(src.entries):
        assert isinstance(entry, _Block)  # noqa: S101
        if index:
            pending += entry.gap
        else:
            top = entry.gap
        if id(entry) in used:
            gaps[id(entry)], pending = pending, ""
    flow_siblings = _flow_siblings(src)
    out = [top]
    for key, slot in node.slots:
        out.append(gaps.get(id(slot.entry), ""))
        out.append(_render_entry(key, slot, src.column, flow_siblings))
    out.append(pending)
    return "".join(out)


def _render_entry(key: str | None, slot: Slot, column: int, flow_siblings: bool) -> str:
    indent = " " * column
    marker = "-" if key is None else f"{_inline(key)}:"
    entry = slot.entry
    if isinstance(entry, _Block) and (entry.marker == "-") == (key is None):
        if key is not None and entry.key == key:
            marker = entry.marker
        delta = column - entry.column
        rest = _shift(_render_rest(slot.node, entry, flow_siblings), delta, first=False)
        return _shift(entry.lead, delta) + indent + marker + rest
    if isinstance(entry, _Flow) and _unchanged(slot.node, entry.node):
        return f"{indent}{marker} {entry.node.text}\n"
    if _wants_block(slot.node, flow_siblings):
        block = _block_text(slot.node, column + 2)
        if key is None:
            return f"{indent}{marker} {block.lstrip(' ')}"
        return f"{indent}{marker}\n{block}"
    return f"{indent}{marker} {_inline(plain(slot.node))}\n"


def _render_rest(node: Work, entry: _Block, flow_siblings: bool) -> str:
    """Everything after the marker of ``entry`` when it holds ``node``."""
    src = entry.node
    if _unchanged(node, src):
        return entry.rest
    before, old, after = (
        entry.rest[: entry.vs],
        entry.rest[entry.vs : entry.ve],
        entry.rest[entry.ve :],
    )
    block_source = src.kind != "scalar" and not src.flow
    if node.src is src and node.kind != "scalar":
        if block_source and node.slots:
            text = _render_block(node, src)
            compact = "\n" not in before
            return before + (text.lstrip(" ") if compact else text) + after
        if src.flow and (src.entries or not _wants_block(node, flow_siblings)):
            return before + _render_flow(node, src) + after
    if node.kind == "scalar" and src.kind == "scalar":
        literal: str | None = None
        folded = src.style == ">" and "\n" in str(node.value).rstrip("\n")
        if (src.style == "|" or folded) and isinstance(node.value, str):
            literal = _literal(node.value, entry.column + 2, old)
        written = literal or ""
        if literal is None:
            written = _inline(node.value, src.style)
            if old.endswith("\n"):
                written += "\n"
        return (before or " ") + written + after

    # The value changes its kind or shape: the comment on the entry's own line is kept.
    if block_source:
        head, _, _ = before.partition("\n")
        comment, tail = head.strip(), after
        comment = comment if comment.startswith("#") else ""
    elif old.endswith("\n"):
        comment, tail = "", after
    else:
        head, _, tail = after.partition("\n")
        comment = head.strip()
    note = f"  {comment}" if comment else ""
    column = entry.column + 2
    if _wants_block(node, flow_siblings):
        block = _block_text(node, column)
        if entry.marker == "-" and not comment:
            return " " + block.lstrip(" ") + tail
        return f"{note}\n{block}{tail}"
    return f" {_inline(plain(node))}{note}\n{tail}"


def _split_opening(lead: str) -> tuple[str, str]:
    """The text between a bracket and the first item: the comment on the bracket's own line
    (it stays with the bracket), and what belongs to the item."""
    head, newline, rest = lead.partition("\n")
    if newline and head.lstrip().startswith("#"):
        return head + newline, rest
    return "", lead


def _without_comments(lead: str, *, broken: bool) -> str:
    """The whitespace of ``lead``, for a new first item. ``broken``: the bracket's line has
    ended already."""
    if "#" not in lead:
        return lead
    indent = lead[lead.rfind("\n") + 1 :]
    return indent if broken else "\n" + indent


class _FlowStyle:
    """How the items of a flow collection are laid out, and where a new one goes."""

    def __init__(self, src: _Source) -> None:
        items = [e for e in src.entries if isinstance(e, _Flow)]
        broken = ["\n" in e.lead or bool(i and items[i - 1].eol) for i, e in enumerate(items)]
        starters = [e for e, starts in zip(items, broken, strict=True) if starts]
        self.indent: str | None = None
        if starters:
            self.indent = starters[-1].lead.rsplit("\n", 1)[-1]
        #: every item after the first is on a line of its own
        self.own_lines = bool(starters) and (all(broken[1:]) if len(items) > 1 else True)
        self.width = max(80, *(len(line) for line in src.text.split("\n")))

    def separator(self, written: str, item: str, after_comment: bool) -> str:
        """What goes between a comma and a new ``item``, after ``written``."""
        if self.indent is None:
            return " "
        if after_comment:
            return self.indent
        line = written[written.rfind("\n") + 1 :]
        if self.own_lines or len(line) + len(item) + 3 > self.width:
            return "\n" + self.indent
        return " "


def _render_flow(node: Work, src: _Source) -> str:
    slots = node.slots
    old = [e for e in src.entries if isinstance(e, _Flow)]
    known = {id(e) for e in old}
    style = _FlowStyle(src)
    bracket, opening = _split_opening(old[0].lead) if old else ("", "")
    written = ("{" if node.kind == "map" else "[") + bracket
    # Items that began a line because the one before them ends in a comment: they must go on
    # beginning one, whatever now comes before them.
    after_comment = {id(b) for a, b in itertools.pairwise(old) if a.eol}
    eol = ""
    for index, (key, slot) in enumerate(slots):
        entry = slot.entry
        if isinstance(entry, _Flow) and id(entry) in known:
            first = entry is old[0]
            lead = opening if first else entry.lead
            core = _flow_core(key, slot, entry)
            if not index:
                if not first and "#" not in lead:
                    lead = _without_comments(opening, broken=bool(bracket))
                elif written.endswith("\n"):
                    lead = lead.removeprefix("\n")
                elif not first and not lead.startswith("\n"):
                    lead = "\n" + lead
            elif "#" in lead:
                if eol:
                    lead = lead.removeprefix("\n")
                elif not lead.startswith("\n"):
                    lead = "\n" + lead
            elif eol:
                if "\n" not in lead:
                    lead = style.indent or lead
            elif first and not lead.strip():
                lead = style.separator(written, core, False)
            elif id(entry) in after_comment and "\n" not in lead:
                lead = "\n" + (style.indent or "")
            after, eol_next = entry.after, entry.eol
        else:
            core = _inline(plain(slot.node))
            if key is not None:
                core = f"{_inline(key)}: {core}"
            if index:
                lead = style.separator(written, core, bool(eol))
            else:
                lead = _without_comments(opening, broken=bool(bracket))
            after = eol_next = ""
        eol = eol_next
        comma = "," if index < len(slots) - 1 or src.comma else ""
        written += lead + core + after + comma + eol
    if old and old[-1].eol and not eol and "\n" not in src.close:
        written += "\n"  # the closing bracket was on a line of its own
    return written + src.close + ("}" if node.kind == "map" else "]")


def _flow_core(key: str | None, slot: Slot, entry: _Flow) -> str:
    src = entry.node
    head, old = entry.core[: entry.vs], entry.core[entry.vs :]
    if key is not None and key != entry.key:
        head = f"{_inline(key)}: "
    node = slot.node
    if _unchanged(node, src):
        return head + old
    if node.src is src and node.kind != "scalar":
        return head + _render_flow(node, src)
    if node.kind == "scalar":
        if head and not head.endswith((" ", "\t", "\n")):
            head += " "
        return head + _inline(node.value, src.style)
    return head + _inline(plain(node))


# ---------------------------------------------------------------------- public


@dataclass(frozen=True, slots=True)
class Tree:
    """A document read for editing: the text around its top collection, and its data."""

    root: Slot
    source: _Source
    before: str
    after: str


def read_tree(text: str) -> Tree:
    """Read ``text`` (a document that has already passed
    :func:`~orss.services.specs.serialization.parse_yaml`, with ``\\n`` line ends) for editing.

    Raises:
        UnsupportedLayout: the top value is not a mapping, or the layout is not handled.
    """
    reader = _Reader(text)
    node = yaml.compose(text, Loader=_CoreLoader)
    if not isinstance(node, yaml.MappingNode):
        raise UnsupportedLayout("the document is not a mapping")
    if node.flow_style:
        source = reader.flow(node)
        before, after = text[: source.start], text[source.end :]
    else:
        source = reader.block(node, 0, root=True)
        before, after = "", text[source.end :]
    return Tree(Slot(_from_source(source)), source, before, after)


def render(tree: Tree) -> str:
    """The text of ``tree`` as it now is (the original text if nothing changed)."""
    node, src = tree.root.node, tree.source
    if node.src is not src or node.kind != "map" or not node.keys:
        raise UnsupportedLayout("the top mapping was replaced")
    if src.flow:
        body = src.text if _unchanged(node, src) else _render_flow(node, src)
    else:
        body = _render_block(node, src)
    return tree.before + body + tree.after


_COMMENT = re.compile(r"(?m)(^|\s)#")


def emptied_comments(tree: Tree) -> bool:
    """Whether a list or mapping of ``tree`` is now empty and had comments inside it."""
    stack = [tree.root.node]
    while stack:
        node = stack.pop()
        stack.extend(slot.node for _, slot in node.slots)
        src = node.src
        if src is None or node.kind == "scalar" or node.slots or not src.entries:
            continue
        inside = (
            src.text
            if src.flow
            else "".join(e.gap + e.lead + e.rest for e in src.entries if isinstance(e, _Block))
        )
        if _COMMENT.search(inside):
            return True
    return False


def comment_lines(text: str) -> Iterator[str]:
    """The comments of a YAML text, found between the tokens (a ``#`` inside a value is part of
    the value, not a comment)."""
    end = 0
    for token in yaml.scan(text, Loader=_CoreLoader):
        between = text[end : token.start_mark.index]
        for line in between.split("\n"):
            if "#" in line:
                yield line[line.index("#") :].rstrip()
        end = max(end, token.end_mark.index)
    for line in text[end:].split("\n"):
        if "#" in line:
            yield line[line.index("#") :].rstrip()
