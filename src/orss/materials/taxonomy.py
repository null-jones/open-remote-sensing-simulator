"""The material taxonomy and class rules shipped with the package (``catalog/*.yaml``).

:func:`load_taxonomy` and :func:`load_class_rules` read the versioned data; the asset
repository reads its class ids from here. Both files are validated: unknown fields are
refused, and a rule may not name an unknown or physical-model class (water, glass, metal).
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
from importlib.resources import files
from typing import Any, Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from orss.errors import InvalidBuildRequestError
from orss.materials.request import ClassRuleRequest
from orss.materials.selection import ClassRule

__all__ = [
    "MaterialClass",
    "Taxonomy",
    "class_rule_requests",
    "load_class_rules",
    "load_taxonomy",
    "parse_class_rules",
    "parse_taxonomy",
]

_CATALOG: Final = "catalog"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MaterialClass(_Model):
    """One leaf class of the taxonomy.

    Attributes:
        description: what the material is.
        transmittance_required: it transmits light, so a complete class also needs
            transmittance measured on the same sample.
        scale: ``"sample"`` (one sample, laboratory or contact) or ``"canopy"`` (canopy,
            field or image-pixel spectra; the ``surface.*`` classes).
        model: ``"reflectance"``, or ``"water"``, ``"glass"`` or ``"metal"`` for physical
            models, for which no reflectance spectrum may be used as a diffuse albedo.
        glossy: the surface has a specular lobe, so measurement geometries are not pooled.
    """

    description: str
    transmittance_required: bool
    scale: Literal["sample", "canopy"] = "sample"
    model: Literal["reflectance", "water", "glass", "metal"] = "reflectance"
    glossy: bool = False


class Taxonomy(_Model):
    """The versioned set of classes, ``{class id: MaterialClass}``."""

    schema_version: Literal["1.0.0"]
    version: int
    classes: dict[str, MaterialClass]


class _RuleFile(_Model):
    schema_version: Literal["1.0.0"]
    version: int
    rules: list[ClassRuleRequest]


def _read(name: str) -> Any:
    text = (files("orss.materials") / _CATALOG / name).read_text(encoding="utf-8")
    return yaml.safe_load(text)


def _invalid(what: str, exc: ValidationError) -> InvalidBuildRequestError:
    issues = tuple(
        f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors(include_url=False)
    )
    return InvalidBuildRequestError(f"invalid {what}: {'; '.join(issues[:8])}", issues=issues)


def parse_taxonomy(data: Mapping[str, Any]) -> Taxonomy:
    """Validate taxonomy data.

    Raises:
        InvalidBuildRequestError: a field is missing, unknown or invalid (``issues`` names it).
    """
    try:
        return Taxonomy.model_validate(data)
    except ValidationError as exc:
        raise _invalid("taxonomy", exc) from None


def parse_class_rules(data: Mapping[str, Any], taxonomy: Taxonomy) -> list[ClassRuleRequest]:
    """Validate a class-rule file against ``taxonomy``.

    Raises:
        InvalidBuildRequestError: invalid data, a rule naming a class that is not in the
            taxonomy or is a physical model, or a version differing from the taxonomy's.
    """
    try:
        parsed = _RuleFile.model_validate(data)
    except ValidationError as exc:
        raise _invalid("class rules", exc) from None
    issues: list[str] = []
    if parsed.version != taxonomy.version:
        issues.append(f"version: {parsed.version} differs from the taxonomy's {taxonomy.version}")
    for index, rule in enumerate(parsed.rules):
        cls = taxonomy.classes.get(rule.class_name)
        if cls is None:
            issues.append(f"rules[{index}].class_name: {rule.class_name!r} is not in the taxonomy")
        elif cls.model != "reflectance":
            issues.append(
                f"rules[{index}].class_name: {rule.class_name!r} is a physical {cls.model} model; "
                "no reflectance spectrum may be bound to it"
            )
    if issues:
        raise InvalidBuildRequestError(
            f"invalid class rules: {'; '.join(issues[:8])}", issues=tuple(issues)
        )
    return parsed.rules


@cache
def load_taxonomy() -> Taxonomy:
    """The taxonomy shipped with the package."""
    return parse_taxonomy(_read("taxonomy.yaml"))


@cache
def class_rule_requests() -> tuple[ClassRuleRequest, ...]:
    """The shipped class rules in their request (JSON) form, for a ``BuildRequest``."""
    return tuple(parse_class_rules(_read("class_rules.yaml"), load_taxonomy()))


def load_class_rules() -> tuple[ClassRule, ...]:
    """The shipped class rules, ready for :func:`orss.materials.build_pack`."""
    return tuple(rule.to_rule() for rule in class_rule_requests())
