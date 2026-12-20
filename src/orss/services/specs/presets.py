"""Sensor and atmosphere presets shipped with ORSS.

A preset is an ordinary spec document stored as package data:
``orss/instrument/spec/presets/<id>.yaml`` for sensors and
``orss/atmosphere/spec/presets/<id>.yaml`` for atmospheres. The file name
(without ``.yaml``) is the preset id and follows the id rule.
"""

import functools
import re
from importlib import resources
from typing import Literal

from orss.atmosphere.spec.models import AtmosphereSpec
from orss.errors import SpecValidationError
from orss.instrument.spec.models import SensorSpec
from orss.services.specs.base import ID_PATTERN
from orss.services.specs.codes import IssueCode
from orss.services.specs.documents import load_text
from orss.services.specs.issues import Issue

__all__ = ["PRESET_PACKAGES", "PresetKind", "list_presets", "load_preset"]

PresetKind = Literal["sensor", "atmosphere"]

PRESET_PACKAGES: dict[str, str] = {
    "sensor": "orss.instrument.spec",
    "atmosphere": "orss.atmosphere.spec",
}
"""Package whose ``presets/`` directory holds each kind's presets."""

_ID_RE = re.compile(ID_PATTERN)


def _directory(kind: PresetKind) -> resources.abc.Traversable:
    if kind not in PRESET_PACKAGES:
        raise ValueError(f"preset kind must be 'sensor' or 'atmosphere'; got {kind!r}")
    return resources.files(PRESET_PACKAGES[kind]).joinpath("presets")


@functools.cache
def list_presets(kind: PresetKind) -> tuple[str, ...]:
    """Ids of the presets of one kind, sorted."""
    return tuple(
        sorted(
            entry.name.removesuffix(".yaml")
            for entry in _directory(kind).iterdir()
            if entry.is_file() and entry.name.endswith(".yaml")
        )
    )


@functools.cache
def load_preset(kind: PresetKind, preset_id: str) -> SensorSpec | AtmosphereSpec:
    """Load and validate one preset.

    Raises :class:`~orss.errors.SpecValidationError` with code
    ``reference_not_found`` when there is no such preset.
    """
    available = list_presets(kind)
    if _ID_RE.fullmatch(preset_id) is None or preset_id not in available:
        raise SpecValidationError(
            [
                Issue(
                    kind,
                    "",
                    IssueCode.REFERENCE_NOT_FOUND,
                    f"there is no {kind} preset {preset_id[:80]!r}; available presets are "
                    f"{', '.join(repr(p) for p in available)}",
                    preset_id[:80],
                )
            ]
        )
    text = _directory(kind).joinpath(f"{preset_id}.yaml").read_bytes()
    spec = load_text(text, kind=kind)
    if not isinstance(spec, SensorSpec | AtmosphereSpec):  # pragma: no cover - kind is checked
        raise TypeError(f"preset {preset_id!r} is not a {kind} document")
    return spec
