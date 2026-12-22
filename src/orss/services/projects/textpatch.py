"""Applying a patch to the text of a document, so that comments and layout survive it.

:func:`~orss.services.projects.patching.apply_json_patch` (or ``apply_merge_patch``) says what
the patched document *is* and raises for a patch that does not fit; it works on the document with
every default filled in. :func:`patch_text` repeats the same operations on the text, where fields
at their default are usually not written, and returns the new text. It does not check the
result: the caller parses it and compares it with the patched document before storing it.

* An operation on a value the text writes out changes that value only.
* An operation on a value the text leaves out (a default) writes the smallest part that is
  missing, taken from the filled-in document; removing such a value changes nothing.
* ``move`` takes the entry and its comments with it; renaming a key leaves the entry where it
  is. ``copy`` writes the value anew.
* Replacing a mapping or a list keeps the text of every part that stays the same.

See :mod:`orss.services.specs.layout` for which comments belong to an entry.
"""

from collections.abc import Sequence
from typing import Any, Literal

from orss.services.projects.patching import iterate_json_patch, parse_pointer
from orss.services.specs.layout import (
    Budget,
    Slot,
    UnsupportedLayout,
    Work,
    emptied_comments,
    fresh,
    plain,
    read_tree,
    reconcile,
    render,
)

__all__ = ["patch_text"]


def patch_text(
    text: str,
    patch: object,
    filled: object,
    *,
    patch_format: Literal["json_patch", "merge_patch"] = "json_patch",
    emptied: list[bool] | None = None,
) -> str | None:
    """``text`` with ``patch`` applied, or ``None`` if its layout cannot be edited.

    Args:
        text: the document as stored (``\\n`` line ends).
        patch: a patch that has already applied to ``filled`` without an error.
        filled: the document the patch addresses (the data of ``text``, with defaults).
        patch_format: ``"json_patch"`` or ``"merge_patch"``.
        emptied: if given, gets ``True`` appended when a collection with comments inside it was
            emptied, so that they are lost.
    """
    try:
        tree = read_tree(text)
        if patch_format == "merge_patch":
            _merge(tree.root, patch, filled)
        else:
            assert isinstance(patch, list)  # noqa: S101 - it has applied to ``filled``
            _Patcher(tree.root, patch, filled).run()
        if emptied is not None and emptied_comments(tree):
            emptied.append(True)
        return render(tree)
    except UnsupportedLayout:
        return None


def _child(node: Work, token: str) -> Slot | None:
    if node.kind == "map":
        return node.keys.get(token)
    if node.kind == "seq" and token.isdigit() and int(token) < len(node.items):
        return node.items[int(token)]
    return None


def _find(root: Slot, tokens: Sequence[str]) -> Slot | None:
    slot: Slot | None = root
    for token in tokens:
        slot = None if slot is None else _child(slot.node, token)
    return slot


def _lookup(data: Any, tokens: Sequence[str]) -> tuple[bool, Any]:
    for token in tokens:
        if isinstance(data, dict) and token in data:
            data = data[token]
        elif isinstance(data, list) and token.isdigit() and int(token) < len(data):
            data = data[int(token)]
        else:
            return False, None
    return True, data


def _without_nulls(value: Any) -> Any:
    """A filled-in value without the fields that are only unset."""
    if isinstance(value, dict):
        return {k: _without_nulls(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_without_nulls(v) for v in value]
    return value


class _Patcher:
    def __init__(self, root: Slot, operations: list[Any], filled: object) -> None:
        self.root = root
        self.operations = operations
        self.budget = Budget()
        self._states = iterate_json_patch(filled, operations)
        self._state = next(self._states)
        self._count = 0

    def after(self, count: int) -> object:
        """The filled-in document after the first ``count`` operations (``count`` may only
        grow from one call to the next; the result changes with the next call)."""
        while self._count < count:
            self._state = next(self._states)
            self._count += 1
        return self._state

    def parent(self, tokens: Sequence[str], count: int) -> Work | None:
        """The collection that holds ``tokens[-1]``. If the text does not write it out, the
        missing part is written as the document is after operation ``count`` (which covers
        the operation itself) and ``None`` is returned."""
        slot = self.root
        for depth, token in enumerate(tokens[:-1]):
            child = _child(slot.node, token)
            if child is None:
                self.write(slot, tokens[: depth + 1], count)
                return None
            slot = child
        if slot.node.kind == "scalar":
            self.write(None, tokens[:-1], count)
            return None
        return slot.node

    def write(self, parent: Slot | None, path: Sequence[str], count: int) -> None:
        """Make the value at ``path`` what it is after operation ``count``."""
        found, value = _lookup(self.after(count), path)
        if not found:
            return
        value = _without_nulls(value)
        target = _find(self.root, path)
        if target is not None:
            reconcile(target, value, budget=self.budget)
        elif parent is not None and parent.node.kind == "map":
            parent.node.keys[path[-1]] = Slot(fresh(value))
        else:
            raise UnsupportedLayout("a missing list item")

    def run(self) -> None:
        for index, operation in enumerate(self.operations):
            name, tokens = operation["op"], parse_pointer(operation["path"])
            count = index + 1
            if name == "test":
                continue
            if name == "remove":
                self.remove(tokens)
            elif name in ("add", "replace"):
                self.put(tokens, operation["value"], count, insert=name == "add")
            else:
                self.relocate(name, parse_pointer(operation["from"]), tokens, index)

    def remove(self, tokens: list[str]) -> Slot | None:
        """Take the entry out of the text; ``None`` if it is not written there."""
        holder = _find(self.root, tokens[:-1])
        if holder is None or _child(holder.node, tokens[-1]) is None:
            return None
        node = holder.node
        if node.kind == "map":
            return node.keys.pop(tokens[-1])
        return node.items.pop(int(tokens[-1]))

    def put(self, tokens: list[str], value: object, count: int, *, insert: bool) -> None:
        if not tokens:
            reconcile(self.root, value, self.after(count - 1), self.budget)
            return
        node = self.parent(tokens, count)
        if node is None:
            return
        last = tokens[-1]
        if node.kind == "map":
            if last in node.keys:
                means = _lookup(self.after(count - 1), tokens)[1]
                reconcile(node.keys[last], value, means, self.budget)
            else:
                node.keys[last] = Slot(fresh(value))
            return
        at = len(node.items) if last == "-" else int(last)
        if insert:
            node.items.insert(at, Slot(fresh(value)))
        else:
            means = _lookup(self.after(count - 1), tokens)[1]
            reconcile(node.items[at], value, means, self.budget)

    def relocate(self, name: str, source: list[str], tokens: list[str], index: int) -> None:
        """``move`` or ``copy``."""
        if name == "move" and source == tokens:
            return
        slot = _find(self.root, source)
        if slot is not None:
            value = plain(slot.node)
        else:
            value = _without_nulls(_lookup(self.after(index), source)[1])
        if name == "copy":
            self.put(tokens, value, index + 1, insert=True)
            return
        if slot is not None and tokens and source[:-1] == tokens[:-1]:
            holder = _find(self.root, source[:-1])
            assert holder is not None  # noqa: S101 - ``slot`` was found in it
            node = holder.node
            if node.kind == "map" and tokens[-1] not in node.keys:  # a rename, in place
                node.keys = {tokens[-1] if k == source[-1] else k: v for k, v in node.keys.items()}
                return
        moved = self.remove(source)
        if moved is None:
            self.put(tokens, value, index + 1, insert=True)
            return
        target = self.parent(tokens, index + 1) if tokens else None
        if target is None:
            if not tokens:
                reconcile(self.root, value, budget=self.budget)
            return
        if target.kind == "map":
            target.keys[tokens[-1]] = moved
        else:
            at = len(target.items) if tokens[-1] == "-" else int(tokens[-1])
            target.items.insert(at, moved)


def _merge(slot: Slot, patch: object, filled: object, budget: Budget | None = None) -> None:
    """RFC 7386 on the text. ``filled`` is the part of the filled-in document at ``slot``."""
    node = slot.node
    budget = Budget() if budget is None else budget
    if not isinstance(patch, dict) or node.kind != "map":
        if isinstance(patch, dict):
            old = filled if isinstance(filled, dict) else {}
            reconcile(slot, _without_nulls({**old, **patch}), filled, budget)
        else:
            reconcile(slot, patch, filled, budget)
        return
    old = filled if isinstance(filled, dict) else {}
    for key, value in patch.items():
        if value is None:
            node.keys.pop(key, None)
        elif key in node.keys:
            _merge(node.keys[key], value, old.get(key), budget)
        elif isinstance(value, dict):
            base = old.get(key)
            filled_in = {**base, **value} if isinstance(base, dict) else value
            node.keys[key] = Slot(fresh(_without_nulls(filled_in)))
        else:
            node.keys[key] = Slot(fresh(value))
