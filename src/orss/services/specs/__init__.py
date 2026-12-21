"""Spec services: loading, validating and dumping spec documents, presets and schemas.

The four top-level documents are pydantic models with a ``kind`` and a
``schema_version``:

- :class:`orss.scene.spec.SceneSpec`: what is on the ground and where the sun is.
- :class:`orss.instrument.spec.SensorSpec`: the bands, camera, platform, detector and optics.
- :class:`orss.atmosphere.spec.AtmosphereSpec`: the atmospheric state.
- :class:`orss.services.specs.run.RunSpec`: which scene, sensor and atmosphere to
  simulate, on what spectral grid, with which seed and outputs.

The model base, the id/path/text rules and the issue types live one layer down
in :mod:`orss.specs`. Modules here:

- :mod:`.serialization`: safe YAML and JSON reading and canonical dumping.
- :mod:`.migrations`: upgrades from older schema versions (none yet).
- :mod:`.documents`: load, validate and dump any document by ``kind``.
- :mod:`.acquisition`: the run's acquisition block and the values a run uses.
- :mod:`.crosscheck`: validation across a run's documents, and loading a run bundle.
- :mod:`.files`: reading referenced files safely.
- :mod:`.preset_catalog` and :mod:`.presets`: the presets shipped with ORSS.
- :mod:`.schema_export`: JSON Schema generation and export.

This ``__init__`` imports nothing; import from the submodules.
"""
