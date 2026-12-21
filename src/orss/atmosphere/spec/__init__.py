"""Atmosphere spec: the declarative atmosphere document (see :mod:`orss.atmosphere.spec.models`).

Atmosphere presets are YAML documents in ``presets/`` next to this file; load
them with :func:`orss.services.specs.presets.load_preset`.
"""

from orss.atmosphere.spec.models import AtmosphereSpec, NoAtmosphere, StandardProfileAtmosphere

__all__ = ["AtmosphereSpec", "NoAtmosphere", "StandardProfileAtmosphere"]
