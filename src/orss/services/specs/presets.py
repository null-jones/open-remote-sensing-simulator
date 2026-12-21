"""Sensor and atmosphere presets shipped with ORSS.

A preset is an ordinary spec document stored as package data (see
:mod:`.preset_catalog` for where). Issues found in a preset carry the source
``preset:<id>``.
"""

import functools

from orss.atmosphere.spec.models import AtmosphereSpec
from orss.errors import SpecValidationError
from orss.instrument.spec.models import SensorSpec
from orss.services.specs.documents import load_text
from orss.services.specs.preset_catalog import (
    PRESET_PACKAGES,
    PresetKind,
    list_presets,
    preset_file,
)
from orss.specs.base import name_listing
from orss.specs.codes import IssueCode
from orss.specs.issues import Issue

__all__ = ["PRESET_PACKAGES", "PresetKind", "list_presets", "load_preset"]


@functools.cache
def load_preset(kind: PresetKind, preset_id: str) -> SensorSpec | AtmosphereSpec:
    """Load and validate one preset.

    Raises :class:`~orss.errors.SpecValidationError` with code
    ``reference_not_found`` when there is no such preset.
    """
    available = list_presets(kind)
    if preset_id not in available:
        raise SpecValidationError(
            [
                Issue(
                    kind,
                    "",
                    IssueCode.REFERENCE_NOT_FOUND,
                    f"there is no {kind} preset {preset_id[:80]!r}; {kind} presets are "
                    f"{name_listing(available)}",
                    preset_id[:80],
                )
            ]
        )
    text = preset_file(kind, preset_id).read_bytes()
    spec = load_text(text, kind=kind, source=f"preset:{preset_id}")
    if not isinstance(spec, SensorSpec | AtmosphereSpec):  # pragma: no cover - kind is checked
        raise TypeError(f"preset {preset_id!r} is not a {kind} document")
    return spec
