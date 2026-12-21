"""JSON Patch (RFC 6902) and JSON Merge Patch (RFC 7386) on plain data.

Both functions return a new document and never modify their input, so a failed patch leaves
nothing half-applied. Errors name the operation and path and, for a path that does not exist,
list what does exist at its parent, so a language model can correct the path.
"""

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

from orss.errors import InvalidPatchError, PatchPathError, PatchTestFailedError

__all__ = ["apply_json_patch", "apply_merge_patch", "parse_pointer"]

_OPS = ("add", "remove", "replace", "move", "copy", "test")
_INDEX = re.compile(r"0|[1-9][0-9]*")
_LISTED = 30


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into unescaped tokens (``""`` gives ``[]``)."""
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise InvalidPatchError(
            f"path {pointer!r} is not a JSON Pointer: it must be '' (the whole document) or "
            "start with '/', for example '/objects/0/name'"
        )
    return [t.replace("~1", "/").replace("~0", "~") for t in pointer[1:].split("/")]


def _pointer(tokens: Sequence[str]) -> str:
    return "".join("/" + t.replace("~", "~0").replace("/", "~1") for t in tokens)


def _show(value: object) -> str:
    text = repr(value)
    return text if len(text) <= 80 else text[:79] + "\u2026"


def _describe(container: object, at: Sequence[str]) -> str:
    where = _pointer(at) or "(the document root)"
    if isinstance(container, dict):
        keys = list(container)
        shown = ", ".join(repr(k) for k in keys[:_LISTED])
        more = f" and {len(keys) - _LISTED} more" if len(keys) > _LISTED else ""
        return f"{where} is an object with keys: {shown or '(none)'}{more}"
    if isinstance(container, list):
        top = f"valid indexes are 0-{len(container) - 1}" if container else "it is empty"
        return f"{where} is an array of {len(container)} items; {top}"
    return f"{where} is a {type(container).__name__} value, not an object or array"


def _step(container: Any, token: str, tokens: Sequence[str], depth: int, who: str) -> Any:
    """Child ``token`` of ``container`` (which sits at ``tokens[:depth]``) or a path error."""
    here = tokens[:depth]
    full = _pointer(tokens)
    if isinstance(container, dict):
        if token not in container:
            raise PatchPathError(
                f"{who}: path {full!r} does not exist: no key {token!r}; "
                f"{_describe(container, here)}"
            )
        return container[token]
    if isinstance(container, list):
        if not _INDEX.fullmatch(token) or int(token) >= len(container):
            raise PatchPathError(
                f"{who}: path {full!r} does not exist: {token!r} is not an index of the array; "
                f"{_describe(container, here)}"
            )
        return container[int(token)]
    raise PatchPathError(
        f"{who}: path {full!r} does not exist: cannot step into {token!r}; "
        f"{_describe(container, here)}"
    )


def _get(doc: Any, tokens: Sequence[str], who: str) -> Any:
    node = doc
    for depth, token in enumerate(tokens):
        node = _step(node, token, tokens, depth, who)
    return node


def _parent(doc: Any, tokens: Sequence[str], who: str) -> Any:
    return _get(doc, tokens[:-1], who)


def _add(doc: Any, tokens: list[str], value: Any, who: str) -> Any:
    if not tokens:
        return value
    parent = _parent(doc, tokens, who)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        if last == "-":
            parent.append(value)
        elif _INDEX.fullmatch(last) and int(last) <= len(parent):
            parent.insert(int(last), value)
        else:
            raise PatchPathError(
                f"{who}: cannot add at {_pointer(tokens)!r}: {last!r} is not a valid position; "
                f"use '-' to append or an index 0-{len(parent)}; "
                f"{_describe(parent, tokens[:-1])}"
            )
    else:
        raise PatchPathError(
            f"{who}: cannot add at {_pointer(tokens)!r}; {_describe(parent, tokens[:-1])}"
        )
    return doc


def _remove(doc: Any, tokens: list[str], who: str) -> Any:
    if not tokens:
        raise InvalidPatchError(f"{who}: cannot remove the whole document (path '')")
    _get(doc, tokens, who)  # existence, with a helpful message
    parent = _parent(doc, tokens, who)
    if isinstance(parent, dict):
        del parent[tokens[-1]]
    else:
        del parent[int(tokens[-1])]
    return doc


def _replace(doc: Any, tokens: list[str], value: Any, who: str) -> Any:
    if not tokens:
        return value
    _get(doc, tokens, who)
    parent = _parent(doc, tokens, who)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent[int(tokens[-1])] = value
    return doc


def _same(a: Any, b: Any) -> bool:
    """JSON equality: numbers compare by value, but ``true`` is not ``1``."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def _operation(op: object, index: int) -> Mapping[str, Any]:
    who = f"operation {index}"
    if not isinstance(op, Mapping):
        raise InvalidPatchError(
            f'{who} must be an object like {{"op": "replace", "path": "/x", '
            f'"value": 1}}; got {type(op).__name__}'
        )
    name = op.get("op")
    if name not in _OPS:
        raise InvalidPatchError(f"{who}: 'op' must be one of {', '.join(_OPS)}; got {_show(name)}")
    if not isinstance(op.get("path"), str):
        raise InvalidPatchError(
            f"{who} ({name}): 'path' is required and must be a JSON Pointer string"
        )
    if name in ("add", "replace", "test") and "value" not in op:
        raise InvalidPatchError(f"{who} ({name}): 'value' is required")
    if name in ("move", "copy") and not isinstance(op.get("from"), str):
        raise InvalidPatchError(f"{who} ({name}): 'from' is required and must be a JSON Pointer")
    return op


def apply_json_patch(document: object, operations: object) -> Any:
    """Apply an RFC 6902 JSON Patch and return the new document.

    ``operations`` is a list of objects with ``op`` (add, remove, replace, move, copy, test),
    ``path``, and ``value`` or ``from``. Operations apply in order; if any fails nothing is
    returned (the input is untouched).

    Raises:
        InvalidPatchError: the patch is malformed.
        PatchPathError: a path does not exist (the message lists what exists at its parent).
        PatchTestFailedError: a ``test`` operation did not match.
    """
    if not isinstance(operations, list):
        raise InvalidPatchError(
            "a JSON Patch must be a list of operation objects, for example "
            '[{"op": "replace", "path": "/seed", "value": 7}]; '
            f"got {type(operations).__name__}"
        )
    doc = copy.deepcopy(document)
    for index, raw in enumerate(operations):
        op = _operation(raw, index)
        name = op["op"]
        who = f"operation {index} ({name})"
        tokens = parse_pointer(op["path"])
        if name == "add":
            doc = _add(doc, tokens, copy.deepcopy(op["value"]), who)
        elif name == "remove":
            doc = _remove(doc, tokens, who)
        elif name == "replace":
            doc = _replace(doc, tokens, copy.deepcopy(op["value"]), who)
        elif name == "test":
            found = _get(doc, tokens, who)
            if not _same(found, op["value"]):
                raise PatchTestFailedError(
                    f"{who}: the value at {op['path']!r} is {_show(found)}, "
                    f"not the expected {_show(op['value'])}"
                )
        else:  # move, copy
            source = parse_pointer(op["from"])
            value = copy.deepcopy(_get(doc, source, who))
            if name == "move":
                if tokens[: len(source)] == source and len(tokens) > len(source):
                    raise InvalidPatchError(
                        f"{who}: cannot move {op['from']!r} into its own child {op['path']!r}"
                    )
                doc = _remove(doc, source, who)
            doc = _add(doc, tokens, value, who)
    return doc


def apply_merge_patch(document: object, patch: object) -> Any:
    """Apply an RFC 7386 JSON Merge Patch and return the new document.

    Objects merge recursively; a ``null`` value deletes the key; any other value (including a
    list) replaces. A patch that is not an object replaces the whole document. Because ``null``
    means delete, a merge patch cannot set a value to null: use a JSON Patch for that.
    """
    return _merge(copy.deepcopy(document), copy.deepcopy(patch))


def _merge(target: Any, patch: Any) -> Any:
    if not isinstance(patch, dict):
        return patch
    if not isinstance(target, dict):
        target = {}
    for key, value in patch.items():
        if value is None:
            target.pop(key, None)
        else:
            target[key] = _merge(target.get(key), value)
    return target
