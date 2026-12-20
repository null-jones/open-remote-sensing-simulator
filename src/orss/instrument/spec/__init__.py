"""Sensor spec: the declarative sensor document (see :mod:`orss.instrument.spec.models`).

Sensor presets are YAML documents in ``presets/`` next to this file; load them
with :func:`orss.services.specs.presets.load_preset`.
"""

from orss.instrument.spec.models import (
    Band,
    BandList,
    Detector,
    FramingCamera,
    GaussianBand,
    GsdCamera,
    Optics,
    Platform,
    RegularBands,
    ResponseFileBands,
    SensorSpec,
)

__all__ = [
    "Band",
    "BandList",
    "Detector",
    "FramingCamera",
    "GaussianBand",
    "GsdCamera",
    "Optics",
    "Platform",
    "RegularBands",
    "ResponseFileBands",
    "SensorSpec",
]
