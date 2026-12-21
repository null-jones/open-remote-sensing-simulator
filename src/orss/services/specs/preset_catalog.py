"""The ids of the sensor and atmosphere presets shipped with ORSS (no models imported).

A preset is an ordinary spec document stored as package data:
``orss/instrument/spec/presets/<id>.yaml`` for sensors and
``orss/atmosphere/spec/presets/<id>.yaml`` for atmospheres. The file name
without ``.yaml`` is the preset id. Kept separate from :mod:`.presets` so that
the run model can check preset ids without importing the document loader.
"""

import functools
from importlib import resources
from importlib.resources.abc import Traversable
from typing import Literal

__all__ = ["PRESET_PACKAGES", "PresetKind", "list_presets", "preset_file"]

PresetKind = Literal["sensor", "atmosphere"]

PRESET_PACKAGES: dict[str, str] = {
    "sensor": "orss.instrument.spec",
    "atmosphere": "orss.atmosphere.spec",
}
"""Package whose ``presets/`` directory holds each kind's presets."""


def _directory(kind: str) -> Traversable:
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


def preset_file(kind: PresetKind, preset_id: str) -> Traversable:
    """The package resource of a listed preset (check the id with :func:`list_presets` first)."""
    if preset_id not in list_presets(kind):
        raise KeyError(preset_id)
    return _directory(kind).joinpath(f"{preset_id}.yaml")
