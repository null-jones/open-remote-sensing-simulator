"""Every field of a hashed document model is an old one or says what it means to be without it.

``hashed_fields.txt`` lists the fields that existed when :mod:`orss.specs.hashing` was written.
"""

import typing
from collections.abc import Iterable
from pathlib import Path
from typing import Annotated

import pytest
from pydantic import BaseModel

from orss.atmosphere.spec.models import AtmosphereSpec
from orss.instrument.spec.models import SensorSpec
from orss.scene.spec.models import SceneSpec
from orss.services.specs.run import RunSpec
from orss.specs.hashing import (
    INPUT_HASH,
    LAYER_IDENTITY,
    NEW_FIELD,
    NOT_IN_IMAGE,
    Added,
    NotInImage,
    hashed_form,
)

ROOTS = (SceneSpec, SensorSpec, AtmosphereSpec, RunSpec)
LISTED = Path(__file__).with_name("hashed_fields.txt")


def _types(annotation: object) -> Iterable[type[BaseModel]]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        yield annotation
    value = getattr(annotation, "__value__", None)  # a ``type X = ...`` alias
    if value is not None:
        yield from _types(value)
    for argument in typing.get_args(annotation):
        yield from _types(argument)


def _models(roots: Iterable[type[BaseModel]]) -> list[type[BaseModel]]:
    found: dict[type[BaseModel], None] = {}
    waiting = list(roots)
    while waiting:
        model = waiting.pop()
        if model in found:
            continue
        found[model] = None
        for info in model.model_fields.values():
            waiting.extend(_types(info.annotation))
    return list(found)


def _problems(roots: Iterable[type[BaseModel]], listed: set[str]) -> list[str]:
    problems = []
    for model in _models(roots):
        for name, info in model.model_fields.items():
            field = f"{model.__name__}.{name}"
            marks = [m for m in info.metadata if isinstance(m, Added | NotInImage)]
            if marks == [NOT_IN_IMAGE]:
                continue
            if not marks:
                if field in listed:
                    continue
                if info.is_required():
                    problems.append(
                        f"{field} is new and required. A required field has no value that means "
                        "'as before', so it must not be marked. On a model that old documents "
                        "use it breaks them: give it a default and mark it. On a model that is "
                        "new as a whole, add the line to tests/specs/hashed_fields.txt."
                    )
                else:
                    problems.append(
                        f"{field} is new and unmarked: it would change the input hash of every "
                        "run. Write it as Annotated[<type>, Added(NEW_FIELD, neutral=<the value "
                        "that means what a document without it meant>)] = Field(default=...) "
                        "(see orss.specs.hashing), or NOT_IN_IMAGE if it changes nothing in the "
                        "image. On a model that is new as a whole, you may add the line to "
                        "tests/specs/hashed_fields.txt instead."
                    )
            elif info.is_required():
                problems.append(
                    f"{field} is required and marked: a required field must not be marked."
                )
            elif (
                len(marks) != 1
                or not isinstance(marks[0], Added)
                or marks[0].since not in (INPUT_HASH, NEW_FIELD)
            ):
                problems.append(f"{field}: give one mark, Added(NEW_FIELD, neutral=...).")
    return problems


def test_every_field_is_listed_or_marked() -> None:
    listed = set(LISTED.read_text(encoding="utf-8").split())
    assert _problems(ROOTS, listed) == [], "\n".join(_problems(ROOTS, listed))


def test_the_list_names_fields_that_exist() -> None:
    """A stale line would let a field of the same name in unmarked."""
    have = {f"{m.__name__}.{name}" for m in _models(ROOTS) for name in m.model_fields}
    assert set(LISTED.read_text(encoding="utf-8").split()) - have == set()


def test_model_names_are_unique() -> None:
    names = [m.__name__ for m in _models(ROOTS)]
    assert len(names) == len(set(names))


def test_the_fields_that_were_later_are_the_ones_the_old_code_left_out() -> None:
    marked: dict[int, set[str]] = {INPUT_HASH: set(), NEW_FIELD: set()}
    for model in _models(ROOTS):
        for name, info in model.model_fields.items():
            for mark in info.metadata:
                if isinstance(mark, Added):
                    marked[mark.since].add(f"{model.__name__}.{name}")
    assert marked[NEW_FIELD] >= {"Acquisition.image_top_azimuth_deg", "RunSpec.strict_spectra"}
    assert marked[INPUT_HASH] == {
        "NoiseLayer.cluster",
        "NoiseLayer.strength",
        "NoiseLayer.spread",
        "NoiseLayer.modulation",
        "NoiseLayer.grain_m",
        "PatchesLayer.cluster",
        "PatchesLayer.strength",
        "PatchesLayer.edge_m",
        "CracksLayer.cluster",
        "PathsLayer.fade_m",
        "PathsLayer.vary",
        "PathsLayer.wander_m",
        "SpotsLayer.cluster",
        "SpotsLayer.edge_m",
    }


class _Inner(BaseModel):
    old: int = 0
    newer: Annotated[int, Added(NEW_FIELD, neutral=0)] = 0


class _Document(BaseModel):
    name: str
    inner: _Inner = _Inner()
    many: tuple[_Inner, ...] = ()
    keyed: dict[str, _Inner] = {}
    layer: Annotated[int, Added(INPUT_HASH, neutral=0)] = 0
    # the default is no longer what a document without the field meant
    flag: Annotated[bool, Added(NEW_FIELD, neutral=False)] = True
    record: Annotated[str, NOT_IN_IMAGE] = ""


def test_a_marked_field_is_left_out_while_it_says_what_was_said_before() -> None:
    plain = _Document(name="a", flag=False, many=(_Inner(),), keyed={"k": _Inner()})
    assert hashed_form(plain, INPUT_HASH) == {
        "name": "a",
        "inner": {"old": 0},
        "many": [{"old": 0}],
        "keyed": {"k": {"old": 0}},
        "layer": 0,
    }
    assert "layer" not in hashed_form(plain, LAYER_IDENTITY)
    set_ = _Document(name="a", inner=_Inner(newer=2), keyed={"k": _Inner(newer=3)}, layer=1)
    form = hashed_form(set_, LAYER_IDENTITY)
    assert form["inner"] == {"old": 0, "newer": 2}
    assert form["keyed"] == {"k": {"old": 0, "newer": 3}}
    assert form["layer"] == 1


def test_a_field_that_is_not_in_the_image_is_in_no_hash() -> None:
    for form in (LAYER_IDENTITY, INPUT_HASH):
        assert "record" not in hashed_form(_Document(name="a", record="from a map"), form)


def test_a_changed_default_enters_the_hash() -> None:
    assert hashed_form(_Document(name="a"), INPUT_HASH)["flag"] is True
    assert "flag" not in hashed_form(_Document(name="a", flag=False), INPUT_HASH)


class _Unmarked(BaseModel):
    seat: int = 0
    needed: int
    both: Annotated[int, Added(NEW_FIELD, neutral=0)]


class _Root(BaseModel):
    nested: dict[str, list[_Unmarked]]


@pytest.mark.parametrize(
    ("field", "advice"),
    [
        ("_Unmarked.seat", "Added(NEW_FIELD, neutral="),
        ("_Unmarked.needed", "must not be marked"),
        ("_Unmarked.both", "must not be marked"),
    ],
)
def test_an_unmarked_new_field_is_named_with_what_to_do(field: str, advice: str) -> None:
    found = [p for p in _problems([_Root], {"_Root.nested"}) if p.startswith(field)]
    assert len(found) == 1
    assert advice in found[0]
