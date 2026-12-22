"""JSON Patch (RFC 6902) and JSON Merge Patch (RFC 7386) on plain data.

Both functions return a new document and never modify their input, so a failed patch leaves
nothing half-applied. Errors name the operation and path and, for a path that does not exist,
list what does exist at its parent, so a language model can correct the path.

A patch is untrusted input, so it is bounded before anything is copied or built: at most
:data:`MAX_PATCH_OPERATIONS` operations, patch values that are plain JSON (objects with string
keys, arrays, strings, finite numbers, booleans, null) no deeper than the document limit, and a
document whose number of values and size are re-checked after every operation, so twenty
``copy`` operations cannot multiply a document into gigabytes. Size is the length of the value's
compact JSON text (within a byte or so per member of a container), so a saved document that is
within the limits can itself be patched. Every violation is an
:class:`~orss.errors.InvalidPatchError`.
"""

import copy
import difflib
import json
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NoReturn

from orss.errors import InvalidPatchError, PatchPathError, PatchTestFailedError
from orss.services.specs.serialization import MAX_DEPTH, MAX_DOCUMENT_BYTES, MAX_NODES
from orss.specs.base import MAX_INT_DIGITS

__all__ = [
    "MAX_PATCH_OPERATIONS",
    "apply_json_patch",
    "apply_merge_patch",
    "iterate_json_patch",
    "load_patch_text",
    "parse_pointer",
    "same_json",
]

MAX_PATCH_OPERATIONS = 500
"""A JSON Patch may hold at most this many operations."""

_OPS = ("add", "remove", "replace", "move", "copy", "test")
_INDEX = re.compile(r"0|[1-9][0-9]{0,8}")
_BAD_ESCAPE = re.compile(r"~(?![01])")
_MAX_POINTER_CHARS = 2048
_LISTED = 30
_INT_LIMIT = 10**MAX_INT_DIGITS


def _show(value: object) -> str:
    text = repr(value)
    return text if len(text) <= 80 else text[:79] + "\u2026"


# ---------------------------------------------------------------------- reading patch text


def load_patch_text(text: str) -> object:
    """Parse patch text as strict JSON: ``NaN``/``Infinity``, duplicate keys and nesting deeper
    than the document limit are refused.

    Raises:
        InvalidPatchError: the text is not acceptable JSON.
    """

    def constant(name: str) -> NoReturn:
        raise InvalidPatchError(
            f"the patch contains {name}, which is not valid JSON; use a finite number or null"
        )

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        found: dict[str, Any] = {}
        for key, value in items:
            if key in found:
                raise InvalidPatchError(f"the patch repeats the key {key!r} in one object")
            found[key] = value
        return found

    try:
        return json.loads(text, parse_constant=constant, object_pairs_hook=pairs)
    except InvalidPatchError:
        raise
    except RecursionError:
        raise InvalidPatchError(
            f"the patch nests objects or arrays more than about {MAX_DEPTH} levels"
        ) from None
    except ValueError as exc:
        raise InvalidPatchError(f"the patch is a string but not valid JSON: {exc}") from None


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into unescaped tokens (``""`` gives ``[]``).

    ``~`` must be followed by ``0`` (a literal ``~``) or ``1`` (a ``/``); ``~2`` and a trailing
    ``~`` are errors.

    Raises:
        InvalidPatchError: the pointer is malformed.
    """
    if len(pointer) > _MAX_POINTER_CHARS:
        raise InvalidPatchError(
            f"path of {len(pointer)} characters is too long; at most {_MAX_POINTER_CHARS}"
        )
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise InvalidPatchError(
            f"path {_show(pointer)} is not a JSON Pointer: it must be '' (the whole document) "
            "or start with '/', for example '/objects/0/name'"
        )
    if _BAD_ESCAPE.search(pointer):
        raise InvalidPatchError(
            f"path {_show(pointer)} is not a JSON Pointer: '~' must be followed by 0 or 1 "
            "('~0' is a literal '~', '~1' is a '/')"
        )
    return [t.replace("~1", "/").replace("~0", "~") for t in pointer[1:].split("/")]


def _pointer(tokens: Sequence[str]) -> str:
    return "".join("/" + t.replace("~", "~0").replace("/", "~1") for t in tokens)


# ---------------------------------------------------------------------- bounds


def _text_size(item: str) -> int:
    """Bytes of ``item`` as a compact JSON string (UTF-8). A text longer than the whole document
    limit is not escaped (its length alone is over the limit)."""
    if len(item) > MAX_DOCUMENT_BYTES:
        return len(item) + 2
    return len(json.dumps(item, ensure_ascii=False).encode("utf-8"))


def _weigh(value: object, who: str, *, extra_depth: int = 0) -> tuple[int, int]:
    """``(nodes, JSON bytes)`` of plain data; refuses anything that is not JSON.

    The size is that of the compact JSON text (``{"a":[1,2.5]}``): numbers and strings exactly,
    plus one comma per member of a container (one more than needed at most). Iterative (no
    recursion), so a hostile depth cannot overflow the stack, and it stops as soon as a limit
    is passed, so a hostile size cannot use memory or time. ``extra_depth`` is the depth of the
    place the value will be put.
    """
    nodes = size = 0
    stack: list[tuple[object, int]] = [(value, 1 + extra_depth)]
    while stack:
        if nodes > MAX_NODES or size > MAX_DOCUMENT_BYTES:
            raise InvalidPatchError(
                f"{who}: more than {MAX_NODES} values or {MAX_DOCUMENT_BYTES} bytes; "
                "use a smaller patch"
            )
        item, depth = stack.pop()
        nodes += 1
        if depth > MAX_DEPTH + 1:
            raise InvalidPatchError(
                f"{who}: nests objects and arrays more than {MAX_DEPTH} levels deep"
            )
        if item is None or isinstance(item, bool):
            size += 5
        elif isinstance(item, int):
            if abs(item) >= _INT_LIMIT:
                raise InvalidPatchError(f"{who}: an integer has more than {MAX_INT_DIGITS} digits")
            size += len(str(item))
        elif isinstance(item, float):
            if not math.isfinite(item):
                raise InvalidPatchError(
                    f"{who}: {item!r} is not a finite number; JSON has no NaN or Infinity"
                )
            size += len(repr(item))
        elif isinstance(item, str):
            size += _text_size(item)
        elif isinstance(item, list):
            size += 2 + len(item)
            stack.extend((child, depth + 1) for child in item)
        elif isinstance(item, dict):
            size += 2
            for key, child in item.items():
                if not isinstance(key, str):
                    raise InvalidPatchError(
                        f"{who}: object keys must be strings; got {type(key).__name__} {_show(key)}"
                    )
                size += _text_size(key) + 2
                stack.append((child, depth + 1))
        else:
            raise InvalidPatchError(
                f"{who}: {type(item).__name__} is not a JSON value; use objects, arrays, "
                "strings, numbers, booleans and null"
            )
    if nodes > MAX_NODES or size > MAX_DOCUMENT_BYTES:
        raise InvalidPatchError(
            f"{who}: more than {MAX_NODES} values or {MAX_DOCUMENT_BYTES} bytes; "
            "use a smaller patch"
        )
    return nodes, size


@dataclass(slots=True)
class _Budget:
    """Running size of the document being patched, checked after every operation."""

    nodes: int
    size: int
    label: str = "the document"

    def charge(self, nodes: int, size: int, who: str) -> None:
        self.nodes += nodes
        self.size += size
        if self.nodes > MAX_NODES or self.size > MAX_DOCUMENT_BYTES:
            raise InvalidPatchError(
                f"{who}: {self.label} would have {self.nodes} values and {self.size} bytes of "
                f"JSON after this operation, over the limit of {MAX_NODES} values or "
                f"{MAX_DOCUMENT_BYTES} bytes; use a smaller patch (or shrink {self.label} first)"
            )


# ---------------------------------------------------------------------- navigation


@dataclass(frozen=True, slots=True)
class _Op:
    """Which operation is running, for error messages and their structured details."""

    index: int
    name: str

    @property
    def who(self) -> str:
        return f"operation {self.index} ({self.name})"

    def path_error(
        self, message: str, path: Sequence[str] | str, container: object = None
    ) -> PatchPathError:
        return PatchPathError(
            message,
            op_index=self.index,
            op=self.name,
            path=path if isinstance(path, str) else _pointer(path),
            existing=_existing(container),
        )


def _existing(container: object) -> list[str]:
    if isinstance(container, dict):
        return [str(k) for k in list(container)[:_LISTED]]
    if isinstance(container, list) and container:
        return [f"0-{len(container) - 1}"]
    return []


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


def _did_you_mean(token: str, container: Mapping[str, object]) -> str:
    close = difflib.get_close_matches(token[:128], [str(k) for k in container], n=1)
    return f"; did you mean {close[0]!r}?" if close else ""


def _step(container: Any, token: str, tokens: Sequence[str], depth: int, op: _Op) -> Any:
    """Child ``token`` of ``container`` (which sits at ``tokens[:depth]``) or a path error."""
    here = tokens[:depth]
    full = _pointer(tokens)
    if isinstance(container, dict):
        if token not in container:
            raise op.path_error(
                f"{op.who}: path {_show(full)} does not exist: no key {token!r}; "
                f"{_describe(container, here)}{_did_you_mean(token, container)}",
                full,
                container,
            )
        return container[token]
    if isinstance(container, list):
        if not _INDEX.fullmatch(token) or int(token) >= len(container):
            raise op.path_error(
                f"{op.who}: path {_show(full)} does not exist: {_show(token)} is not an index of "
                f"the array; {_describe(container, here)}",
                full,
                container,
            )
        return container[int(token)]
    raise op.path_error(
        f"{op.who}: path {_show(full)} does not exist: cannot step into {token!r}; "
        f"{_describe(container, here)}",
        full,
        container,
    )


def _get(doc: Any, tokens: Sequence[str], op: _Op) -> Any:
    node = doc
    for depth, token in enumerate(tokens):
        node = _step(node, token, tokens, depth, op)
    return node


def _parent(doc: Any, tokens: Sequence[str], op: _Op) -> Any:
    return _get(doc, tokens[:-1], op)


def _check_place(tokens: Sequence[str], value_depth: int, op: _Op) -> None:
    if len(tokens) + value_depth > MAX_DEPTH + 1:
        raise InvalidPatchError(
            f"{op.who}: the value would be nested more than {MAX_DEPTH} levels deep"
        )


def _depth_of(value: Any) -> int:
    depth, stack = 0, [(value, 1)]
    while stack:
        item, level = stack.pop()
        depth = max(depth, level)
        if isinstance(item, dict):
            stack.extend((c, level + 1) for c in item.values())
        elif isinstance(item, list):
            stack.extend((c, level + 1) for c in item)
    return depth


def _add(doc: Any, tokens: list[str], value: Any, op: _Op, budget: _Budget) -> Any:
    nodes, size = _weigh(value, op.who, extra_depth=len(tokens))
    if not tokens:
        budget.nodes, budget.size = 0, 0
        budget.charge(nodes, size, op.who)
        return value
    parent = _parent(doc, tokens, op)
    last = tokens[-1]
    if isinstance(parent, dict):
        replaced = parent.get(last)
        if last in parent:
            old_nodes, old_size = _weigh(replaced, op.who)
            budget.charge(-old_nodes, -old_size, op.who)
        budget.charge(nodes, size + _text_size(last) + 2, op.who)
        parent[last] = value
    elif isinstance(parent, list):
        if last == "-":
            at = len(parent)
        elif _INDEX.fullmatch(last) and int(last) <= len(parent):
            at = int(last)
        else:
            raise op.path_error(
                f"{op.who}: cannot add at {_show(_pointer(tokens))}: {_show(last)} is not a valid "
                f"position; use '-' to append or an index 0-{len(parent)}; "
                f"{_describe(parent, tokens[:-1])}",
                tokens,
                parent,
            )
        budget.charge(nodes, size + 1, op.who)
        parent.insert(at, value)
    else:
        raise op.path_error(
            f"{op.who}: cannot add at {_show(_pointer(tokens))}; {_describe(parent, tokens[:-1])}",
            tokens,
            parent,
        )
    return doc


def _remove(doc: Any, tokens: list[str], op: _Op, budget: _Budget) -> Any:
    if not tokens:
        raise InvalidPatchError(f"{op.who}: cannot remove the whole document (path '')")
    old = _get(doc, tokens, op)  # existence, with a helpful message
    nodes, size = _weigh(old, op.who)
    parent = _parent(doc, tokens, op)
    member = _text_size(tokens[-1]) + 2 if isinstance(parent, dict) else 1
    budget.charge(-nodes, -size - member, op.who)
    if isinstance(parent, dict):
        del parent[tokens[-1]]
    else:
        del parent[int(tokens[-1])]
    return doc


def _replace(doc: Any, tokens: list[str], value: Any, op: _Op, budget: _Budget) -> Any:
    nodes, size = _weigh(value, op.who, extra_depth=len(tokens))
    if not tokens:
        budget.nodes, budget.size = 0, 0
        budget.charge(nodes, size, op.who)
        return value
    old = _get(doc, tokens, op)
    old_nodes, old_size = _weigh(old, op.who)
    budget.charge(nodes - old_nodes, size - old_size, op.who)
    parent = _parent(doc, tokens, op)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent[int(tokens[-1])] = value
    return doc


def same_json(a: Any, b: Any) -> bool:
    """JSON equality: numbers compare by value, but ``true`` is not ``1``."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_json(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_json(x, y) for x, y in zip(a, b, strict=True))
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


# ---------------------------------------------------------------------- public


def apply_json_patch(document: object, operations: object, *, label: str = "the document") -> Any:
    """Apply an RFC 6902 JSON Patch and return the new document.

    ``operations`` is a list of at most :data:`MAX_PATCH_OPERATIONS` objects with ``op`` (add,
    remove, replace, move, copy, test), ``path``, and ``value`` or ``from``. Operations apply in
    order; if any fails nothing is returned (the input is untouched). The document's number of
    values and JSON size are checked after every operation. ``label`` names the document in
    messages (``scene 'flat'``).

    Raises:
        InvalidPatchError: the patch is malformed or would make the document too large or deep,
            or the document itself is already over the patch limits (the message says so).
        PatchPathError: a path does not exist (the message lists what exists at its parent).
        PatchTestFailedError: a ``test`` operation did not match.
    """
    *_, patched = iterate_json_patch(document, operations, label=label)
    return patched


def iterate_json_patch(
    document: object, operations: object, *, label: str = "the document"
) -> Iterator[Any]:
    """:func:`apply_json_patch` one step at a time: yields a copy of ``document``, then the
    same copy after each operation in turn (changed in place), so that a caller can see the
    states in between without copying each one."""
    if not isinstance(operations, list):
        raise InvalidPatchError(
            "a JSON Patch must be a list of operation objects, for example "
            '[{"op": "replace", "path": "/seed", "value": 7}]; '
            f"got {type(operations).__name__}"
        )
    if len(operations) > MAX_PATCH_OPERATIONS:
        raise InvalidPatchError(
            f"the patch has {len(operations)} operations; at most {MAX_PATCH_OPERATIONS} are "
            "accepted, split it into several patches"
        )
    nodes, size = _weigh_document(document, label)
    budget = _Budget(nodes, size, label)
    doc = copy.deepcopy(document)
    yield doc
    for index, raw in enumerate(operations):
        spec = _operation(raw, index)
        op = _Op(index, spec["op"])
        tokens = parse_pointer(spec["path"])
        if op.name == "add":
            doc = _add(doc, tokens, copy.deepcopy(_checked(spec["value"], op)), op, budget)
        elif op.name == "remove":
            doc = _remove(doc, tokens, op, budget)
        elif op.name == "replace":
            doc = _replace(doc, tokens, copy.deepcopy(_checked(spec["value"], op)), op, budget)
        elif op.name == "test":
            _checked(spec["value"], op)
            found = _get(doc, tokens, op)
            if not same_json(found, spec["value"]):
                raise PatchTestFailedError(
                    f"{op.who}: the value at {spec['path']!r} is {_show(found)}, "
                    f"not the expected {_show(spec['value'])}",
                    op_index=op.index,
                    op=op.name,
                    path=spec["path"],
                )
        else:  # move, copy
            source = parse_pointer(spec["from"])
            found = _get(doc, source, op)
            if op.name == "move":
                if tokens[: len(source)] == source and len(tokens) > len(source):
                    raise InvalidPatchError(
                        f"{op.who}: cannot move {spec['from']!r} into its own child "
                        f"{spec['path']!r}"
                    )
                _check_place(tokens, _depth_of(found), op)
                value = found
                doc = _remove(doc, source, op, budget)
            else:
                nodes, size = _weigh(found, op.who)
                if budget.nodes + nodes > MAX_NODES or budget.size + size > MAX_DOCUMENT_BYTES:
                    raise InvalidPatchError(
                        f"{op.who}: copying {spec['from']!r} would make the document larger "
                        f"than {MAX_NODES} values or {MAX_DOCUMENT_BYTES} bytes"
                    )
                _check_place(tokens, _depth_of(found), op)
                value = copy.deepcopy(found)
            doc = _add(doc, tokens, value, op, budget)
        yield doc


def _weigh_document(document: object, label: str) -> tuple[int, int]:
    """Weigh the document to be patched; if it is over the patch limits say so and name it."""
    try:
        return _weigh(document, label)
    except InvalidPatchError as exc:
        raise InvalidPatchError(
            f"{label} is itself over the patch limits ({MAX_NODES} values or "
            f"{MAX_DOCUMENT_BYTES} bytes of JSON), so no patch can be applied to it: {exc}"
        ) from None


def _checked(value: object, op: _Op) -> Any:
    """``value`` after checking it is bounded plain JSON (before it is copied)."""
    _weigh(value, f"{op.who}: 'value'")
    return value


def apply_merge_patch(document: object, patch: object, *, label: str = "the document") -> Any:
    """Apply an RFC 7386 JSON Merge Patch and return the new document.

    Objects merge recursively; a ``null`` value deletes the key; any other value (including a
    list) replaces. A patch that is not an object replaces the whole document. Because ``null``
    means delete, a merge patch cannot set a value to null: use a JSON Patch for that. The patch
    must be plain JSON no deeper than the document limit, and the merged document is checked
    against the size limits.

    Raises:
        InvalidPatchError: the patch is not plain JSON, or the result would be too large.
    """
    _weigh_document(document, label)
    _weigh(patch, "the merge patch")
    result = _merge(copy.deepcopy(document), copy.deepcopy(patch))
    _weigh(result, f"the merged {label}")
    return result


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
