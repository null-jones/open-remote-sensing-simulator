"""Spec documents: the versioned, declarative files that describe a simulation.

There are four top-level documents, each a pydantic model with a ``kind`` and a
``schema_version``:

- :class:`orss.scene.spec.SceneSpec`: what is on the ground and where the sun is.
- :class:`orss.instrument.spec.SensorSpec`: the bands, camera, platform, detector and optics.
- :class:`orss.atmosphere.spec.AtmosphereSpec`: the atmospheric state.
- :class:`orss.services.specs.run.RunSpec`: which scene, sensor and atmosphere to
  simulate, on what spectral grid, with which seed and outputs.

Modules in this package:

- :mod:`.base`: the shared model base, constrained types and the id and path rules.
- :mod:`.issues`: structured validation issues (path, code, value, message).
- :mod:`.serialization`: safe YAML and JSON loading and canonical dumping.
- :mod:`.documents`: load, validate and dump any document by ``kind``.
- :mod:`.crosscheck`: validation across a run's documents, and loading a run bundle.
- :mod:`.schema_export`: JSON Schema generation and export.
- :mod:`.presets`: the sensor and atmosphere presets shipped with ORSS.

This ``__init__`` imports nothing so that domain packages can import
:mod:`.base` without import cycles. Import from the submodules.
"""
