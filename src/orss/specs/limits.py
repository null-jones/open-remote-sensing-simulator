"""Bound a document before pydantic sees it: over-long collections and over-long keys.

Pydantic validates every entry of a collection before it checks the collection's
``max_length``, and it copies every key into the location of every error below
it. A document under the size limit can therefore make validation cost far more
than the document itself. :func:`sanitize` walks the raw data once, guided by
the model types, and returns a copy in which

- a mapping or list longer than its model's ``max_length`` is *removed* (and
  reported in :class:`Oversize`), so its entries are never validated;
- a mapping key longer than :data:`~orss.specs.base.MAX_SEGMENT_CHARS` characters
  is replaced by its abbreviation (the same text :func:`~orss.specs.base.pointer_of`
  prints for it). No key that long is valid anywhere in a spec, so the verdict is
  unchanged, and the issue paths are the ones they would have been.

Data that needs no change is returned as it is (no copy).
"""

import functools
import typing
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any, get_args, get_origin

import annotated_types
from pydantic import BaseModel, Discriminator

from orss.specs.base import MAX_SEGMENT_CHARS, abbreviate_segment
from orss.specs.issues import _union_variants, _unwrap

__all__ = ["Oversize", "sanitize"]


@dataclass(frozen=True, slots=True)
class Oversize:
    """A collection that was longer than its limit: where, how long, and the limit."""

    path: tuple[str | int, ...]
    length: int
    limit: int


@dataclass(frozen=True, slots=True, eq=False)
class _Plan:
    """What to look for at one position of a document: its limit and what is below it."""

    max_length: int | None = None
    fields: dict[str, "_Plan"] | None = None
    variants: dict[str, "_Plan | None"] | None = None
    item: "_Plan | None" = None
    select: Callable[[Any], Hashable] | None = None
    """The callable discriminator of a union whose members are not all told apart by 'type'."""


_DROP: Any = object()
_MAX_PLAN_DEPTH = 40


def _is_model(tp: object) -> typing.TypeGuard[type[BaseModel]]:
    return isinstance(tp, type) and issubclass(tp, BaseModel)


def _build(tp: Any, constraints: list[Any], depth: int = 0) -> _Plan | None:
    """The plan for a position of type ``tp``; ``None`` when nothing at or below it is limited."""
    if depth > _MAX_PLAN_DEPTH:  # pragma: no cover - the spec models are not recursive
        return None
    found = list(constraints)
    core = _unwrap(tp, found)
    max_length = next((c.max_length for c in found if isinstance(c, annotated_types.MaxLen)), None)
    plan = _Plan(max_length)
    if (tagged := _union_variants(core)) is not None:
        variants = {tag: _build(member, [], depth + 1) for tag, member in tagged.items()}
        if any(variants.values()):
            select = next(
                (
                    c.discriminator
                    for c in found
                    if isinstance(c, Discriminator) and callable(c.discriminator)
                ),
                None,
            )
            plan = _Plan(max_length, variants=variants, select=select)
    elif _is_model(core):
        plan = _model_plan(core, depth + 1) or plan
        if max_length is not None:  # pragma: no cover - no model has a length limit itself
            plan = _Plan(max_length, plan.fields)
    else:
        origin = get_origin(core)
        args = [a for a in get_args(core) if a is not Ellipsis]
        if origin in (tuple, list) and args:
            plan = _Plan(max_length, item=_build(args[0], [], depth + 1))
        elif origin is dict and len(args) == 2:
            plan = _Plan(max_length, item=_build(args[1], [], depth + 1))
    if plan.max_length is None and not plan.fields and not plan.variants and plan.item is None:
        return None
    return plan


@functools.cache
def _cached_model_plan(model: type[BaseModel]) -> _Plan | None:
    fields = {}
    for name, info in model.model_fields.items():
        sub = _build(info.annotation, list(info.metadata))
        if sub is not None:
            fields[name] = sub
    return _Plan(fields=fields) if fields else None


def _model_plan(model: type[BaseModel], depth: int = 0) -> _Plan | None:
    del depth
    return _cached_model_plan(model)


def _short_key(key: str, taken: set[str]) -> str:
    short = abbreviate_segment(key)
    n = 1
    base = short
    while short in taken:
        n += 1
        short = f"{base}#{n}"
    taken.add(short)
    return short


def _clean(
    node: object, plan: _Plan | None, path: tuple[str | int, ...], out: list[Oversize]
) -> Any:
    if isinstance(node, dict):
        if plan is not None and plan.variants is not None:
            tag = node.get("type") if plan.select is None else plan.select(node)
            plan = plan.variants.get(tag) if isinstance(tag, str) else None
        if plan is not None and plan.max_length is not None and len(node) > plan.max_length:
            out.append(Oversize(path, len(node), plan.max_length))
            return _DROP
        rebuilt: list[tuple[Any, Any]] = []
        changed = False
        taken: set[str] = set()
        for key, value in node.items():
            new_key = key
            if isinstance(key, str) and len(key) > MAX_SEGMENT_CHARS:
                while True:
                    new_key = _short_key(key, taken)
                    if new_key not in node:
                        break
                changed = True
            new_value = value
            if isinstance(value, dict | list | tuple):
                child = None
                if plan is not None:
                    child = plan.fields.get(new_key) if plan.fields is not None else plan.item
                new_value = _clean(value, child, (*path, new_key), out)
                if new_value is _DROP:
                    changed = True
                    continue
                changed = changed or new_value is not value
            rebuilt.append((new_key, new_value))
        return dict(rebuilt) if changed else node
    if isinstance(node, list | tuple):
        if plan is not None and plan.max_length is not None and len(node) > plan.max_length:
            out.append(Oversize(path, len(node), plan.max_length))
            return _DROP
        item_plan = plan.item if plan is not None else None
        items = []
        changed = False
        for index, value in enumerate(node):
            new_value = value
            if isinstance(value, dict | list | tuple):
                new_value = _clean(value, item_plan, (*path, index), out)
                if new_value is _DROP:  # pragma: no cover - no spec list holds limited lists
                    new_value = None
                changed = changed or new_value is not value
            items.append(new_value)
        return items if changed else node
    return node  # pragma: no cover - callers only pass containers


def sanitize(model: type[BaseModel], data: object) -> tuple[object, list[Oversize]]:
    """``data`` ready for ``model.model_validate``, and the collections that were removed.

    Safe for any depth the structure check allows (recursion is bounded by it).
    """
    if not isinstance(data, dict):
        return data, []
    out: list[Oversize] = []
    plan = _cached_model_plan(model)
    return _clean(data, plan, (), out), out
