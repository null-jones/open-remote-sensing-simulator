"""The form of a model that is hashed, and the mark of a field added after a hash was fixed.

Two hashes are taken over *every* field of a model, defaults included: the input hash of a run
(:mod:`orss.services.run.plan`) and the identity of a surface layer, from which its pattern is
seeded (:mod:`orss.scene.layered`). A new field would change both for every old document. So a
field that was added after a hash was fixed carries :class:`Added`, and is left out of that hash
while it says what documents said before it existed::

    seat: Annotated[Seat | None, Added(NEW_FIELD, neutral=None)] = Field(default=None, ...)

``neutral`` is the value that means "as before this field existed". It is usually the default,
but it stays when somebody later changes the default: the new default then enters the hash, as
it must, because it gives another picture. A field with no such value (a new *required* one)
must not be marked.

A field that changes nothing in the image, such as a record of where a scene came from, carries
:data:`NOT_IN_IMAGE` and is in no hashed form, whatever it holds::

    provenance: Annotated[SceneProvenance | None, NOT_IN_IMAGE] = Field(default=None, ...)

``tests/specs/test_hashed_fields.py`` holds the list of the fields that
existed when the mark was introduced and fails on an unmarked new one.

(The content hash of a saved document needs no mark: its canonical form leaves every field at
its default out.)

This module imports nothing heavier than pydantic.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from typing import Any

from pydantic import BaseModel

__all__ = [
    "INPUT_HASH",
    "LAYER_IDENTITY",
    "NEW_FIELD",
    "NOT_IN_IMAGE",
    "Added",
    "NotInImage",
    "hashed_form",
]

LAYER_IDENTITY = 0
"""The hashed form of a surface layer was fixed with the first document format."""
INPUT_HASH = 1
"""The input hash of runs was fixed later: it holds the fields marked ``Added(1, ...)``."""
NEW_FIELD = 2
"""The mark of every field added from now on: no existing hash holds it."""


@dataclass(frozen=True, slots=True)
class Added:
    """Annotated metadata of a field that did not always exist.

    ``since`` says after which hashed forms it came (:data:`NEW_FIELD` for a new field);
    ``neutral`` is the value, as the validated model holds it, that means what a document without
    the field meant.
    """

    since: int
    neutral: object


@dataclass(frozen=True, slots=True)
class NotInImage:
    """Annotated metadata of a field that no hashed form holds."""


NOT_IN_IMAGE = NotInImage()


@cache
def _fields(model: type[BaseModel]) -> tuple[tuple[str, str, Added | NotInImage | None], ...]:
    """``(attribute, dumped key, mark)`` of each field."""
    found = []
    for name, info in model.model_fields.items():
        mark = next((m for m in info.metadata if isinstance(m, Added | NotInImage)), None)
        found.append((name, info.serialization_alias or info.alias or name, mark))
    return tuple(found)


def _leave_out(value: object, data: object, form: int) -> None:
    """Delete from ``data`` (the dump of ``value``) the fields ``form`` does not hold."""
    if isinstance(value, BaseModel):
        if not isinstance(data, dict):
            return
        for name, key, mark in _fields(type(value)):
            if key not in data:
                continue
            item = getattr(value, name)
            later = isinstance(mark, Added) and mark.since > form and item == mark.neutral
            if later or isinstance(mark, NotInImage):
                del data[key]
            else:
                _leave_out(item, data[key], form)
    elif isinstance(value, Mapping):
        if isinstance(data, dict):
            for item, dumped in zip(value.values(), data.values(), strict=True):
                _leave_out(item, dumped, form)
    elif isinstance(value, tuple | list) and isinstance(data, list):
        for item, dumped in zip(value, data, strict=True):
            if isinstance(item, BaseModel | Mapping | tuple | list):
                _leave_out(item, dumped, form)


def hashed_form(model: BaseModel, form: int, *, exclude: set[str] | None = None) -> dict[str, Any]:
    """``model`` as the plain data that the hash ``form`` is taken over.

    The full dump (JSON types, aliases, defaults included), without the fields that were added
    after ``form`` was fixed (:data:`LAYER_IDENTITY`, :data:`INPUT_HASH`) and hold their neutral
    value, nor those marked :data:`NOT_IN_IMAGE`, at any depth. ``exclude``
    names fields of ``model`` itself to leave out.
    """
    data = model.model_dump(mode="json", by_alias=True, exclude=exclude)
    _leave_out(model, data, form)
    return data
