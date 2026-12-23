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
NEUTRAL_IS_NOT_THE_DEFAULT: dict[str, str] = {
    "RunSpec.shadow_splits": "WP-1.10h: splitting is on by default and gives another picture",
}
"""Fields whose default changed after they were added, so that ``neutral`` (what a document
without the field meant) is no longer the default. Each with the change that did it."""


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


def _marked_inside(annotation: object) -> bool:
    """Whether a mark sits inside the type, where pydantic does not give it to the field."""
    if isinstance(annotation, Added | NotInImage):
        return True
    value = getattr(annotation, "__value__", None)
    inside = [*typing.get_args(annotation), *getattr(annotation, "__metadata__", ())]
    return any(_marked_inside(part) for part in [*inside, *([value] if value else [])])


def _problems(
    roots: Iterable[type[BaseModel]], listed: set[str], changed: Iterable[str] = ()
) -> list[str]:
    problems = []
    for model in _models(roots):
        for name, info in model.model_fields.items():
            field = f"{model.__name__}.{name}"
            marks = [m for m in info.metadata if isinstance(m, Added | NotInImage)]
            if _marked_inside(info.annotation):
                problems.append(
                    f"{field}: the mark must be outermost: write Annotated[<type> | None, "
                    "Added(...)], not Annotated[<type>, Added(...)] | None."
                )
                continue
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
            elif field not in changed:
                default = info.get_default(call_default_factory=True)
                neutral = marks[0].neutral
                # repr tells 1 from 1.0 inside a tuple as well
                if type(neutral) is not type(default) or repr(neutral) != repr(default):
                    problems.append(
                        f"{field}: neutral is {neutral!r} but the default is {default!r}. Give "
                        "the default itself, of the same type. Only if the default was changed "
                        "after the field was added does neutral keep the old value: then name "
                        "the field in NEUTRAL_IS_NOT_THE_DEFAULT."
                    )
    return problems


def test_every_field_is_listed_or_marked() -> None:
    listed = set(LISTED.read_text(encoding="utf-8").split())
    found = _problems(ROOTS, listed, NEUTRAL_IS_NOT_THE_DEFAULT)
    assert found == [], "\n".join(found)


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


class _Wrong(BaseModel):
    a_list: Annotated[tuple[float, float], Added(NEW_FIELD, neutral=[1.0, 1.0])] = (1.0, 1.0)
    none: Annotated[float, Added(NEW_FIELD, neutral=None)] = 0.0
    other: Annotated[float, Added(NEW_FIELD, neutral=0.5)] = 0.0
    integer: Annotated[tuple[float, float], Added(NEW_FIELD, neutral=(1, 1))] = (1.0, 1.0)
    inside: Annotated[int, Added(NEW_FIELD, neutral=None)] | None = None
    listed_inside: list[Annotated[int, NOT_IN_IMAGE]] = []
    right: Annotated[tuple[float, float], Added(NEW_FIELD, neutral=(2.0, 2.0))] = (2.0, 2.0)


@pytest.mark.parametrize(
    ("field", "advice"),
    [
        ("a_list", "neutral is"),
        ("none", "neutral is"),
        ("other", "neutral is"),
        ("integer", "neutral is"),
        ("inside", "outermost"),
        ("listed_inside", "outermost"),
        ("right", None),
    ],
)
def test_a_wrong_mark_is_named(field: str, advice: str | None) -> None:
    listed = {"_Wrong.listed_inside"}
    found = [p for p in _problems([_Wrong], listed) if p.startswith(f"_Wrong.{field}:")]
    assert len(found) == (0 if advice is None else 1)
    assert advice is None or advice in found[0]


def test_a_changed_default_is_allowed_only_by_name() -> None:
    found = _problems([_Wrong], set(), {"_Wrong.other"})
    assert not [p for p in found if p.startswith("_Wrong.other")]
