"""Sensor spec: the declarative sensor document (see :mod:`orss.instrument.spec.models`).

Sensor presets are YAML documents in ``presets/`` next to this file; load them
with :func:`orss.services.specs.presets.load_preset`.
"""

from orss.instrument.spec.models import (
    BandList,
    Detector,
    FramingCamera,
    GaussianShape,
    GsdCamera,
    ListedBand,
    Optics,
    Platform,
    RegularBands,
    ResolvedBand,
    SensorSpec,
    SuperGaussianShape,
)

__all__ = [
    "BandList",
    "Detector",
    "FramingCamera",
    "GaussianShape",
    "GsdCamera",
    "ListedBand",
    "Optics",
    "Platform",
    "RegularBands",
    "ResolvedBand",
    "SensorSpec",
    "SuperGaussianShape",
]
