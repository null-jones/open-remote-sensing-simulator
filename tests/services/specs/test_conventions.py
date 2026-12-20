"""Conventions every spec model follows (WP-1.2 AC1).

Walks every model reachable from the four documents, so a new model or field that breaks a
convention fails here.
"""

import types
import typing
from typing import Annotated, Any, get_args, get_origin

import pytest
from pydantic import BaseModel

from orss.services.specs.base import SpecModel
from orss.services.specs.documents import SPEC_MODELS

# Numeric fields whose quantity has no unit. Everything else numeric must end in a unit suffix.
DIMENSIONLESS = {
    "reflectance",  # fraction 0-1
    "quantum_efficiency",  # fraction 0-1
    "transmission",  # fraction 0-1
    "aod_550nm",  # optical depth
    "scale",  # ratio
    "bit_depth",
    "columns",
    "rows",
    "instance_id",
    "samples_per_pixel",
    "seed",
    "schema_version",
}
UNIT_SUFFIXES = (
    "_deg",
    "_nm",
    "_m",
    "_mm",
    "_um",
    "_cm",
    "_s",
    "_du",
    "_hpa",
    "_electrons",
    "_electrons_per_s",
    "_electrons_per_dn",
)


def leaves(tp: Any) -> list[Any]:
    """The concrete types inside an annotation (through Annotated, unions and containers)."""
    origin = get_origin(tp)
    if origin is Annotated:
        return leaves(get_args(tp)[0])
    if origin in (typing.Union, types.UnionType, tuple, list, dict):
        return [leaf for arg in get_args(tp) if arg is not Ellipsis for leaf in leaves(arg)]
    if origin is typing.Literal:
        return [type(a) for a in get_args(tp)]
    return [tp]


def all_models() -> set[type[BaseModel]]:
    seen: set[type[BaseModel]] = set()
    stack: list[type[BaseModel]] = list(SPEC_MODELS.values())
    while stack:
        model = stack.pop()
        if model in seen:
            continue
        seen.add(model)
        for field in model.model_fields.values():
            stack.extend(
                t
                for t in leaves(field.annotation)
                if isinstance(t, type) and issubclass(t, BaseModel)
            )
    return seen


MODELS = sorted(all_models(), key=lambda m: m.__name__)


def test_walk_finds_the_models() -> None:
    """WP-1.2 AC1: the walk reaches nested models (sanity check of this test module)."""
    names = {m.__name__ for m in MODELS}
    assert {
        "SceneSpec",
        "Transform",
        "GaussianBand",
        "Detector",
        "StandardProfileAtmosphere",
        "RegularGrid",
    } <= names


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.__name__)
def test_model_config(model: type[BaseModel]) -> None:
    """WP-1.2 AC1: every model is a frozen SpecModel with extra="forbid" and no NaN/inf."""
    assert issubclass(model, SpecModel)
    assert model.model_config.get("extra") == "forbid"
    assert model.model_config.get("frozen") is True
    assert model.model_config.get("allow_inf_nan") is False
    assert model.__doc__


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.__name__)
def test_fields_have_descriptions_and_units(model: type[BaseModel]) -> None:
    """WP-1.2 AC1: every field is described, and numeric field names carry their unit."""
    for name, field in model.model_fields.items():
        assert field.description, f"{model.__name__}.{name} has no description"
        types_ = leaves(field.annotation)
        numeric = any(t in (int, float) for t in types_)
        if numeric and name not in DIMENSIONLESS:
            assert name.endswith(UNIT_SUFFIXES), f"{model.__name__}.{name} has no unit suffix"


@pytest.mark.parametrize(("kind", "model"), SPEC_MODELS.items())
def test_documents_have_kind_and_schema_version(kind: str, model: type[BaseModel]) -> None:
    """WP-1.2 AC1: each document has a required literal kind and schema_version."""
    fields = model.model_fields
    assert list(fields)[:3] == ["kind", "schema_version", "metadata"]
    assert fields["kind"].is_required()
    assert fields["schema_version"].is_required()
    assert get_args(fields["kind"].annotation) == (kind,)


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.__name__)
def test_union_variants_have_a_type_tag(model: type[BaseModel]) -> None:
    """WP-1.2 AC1: variant models carry a required literal 'type' so unions can grow additively."""
    if "type" in model.model_fields:
        field = model.model_fields["type"]
        assert field.is_required()
        assert get_origin(field.annotation) is typing.Literal
