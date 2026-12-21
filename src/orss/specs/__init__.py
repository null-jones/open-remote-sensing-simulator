"""Spec foundations: the model base, the id, path and text rules, and structured issues.

The low layer under every spec document. Domain packages build their models on
:mod:`orss.specs.base`; validation problems become :class:`orss.specs.issues.Issue`
values with codes from :mod:`orss.specs.codes`. This package imports nothing
heavier than pydantic; loading, cross-document checks and presets live in
:mod:`orss.services.specs`.
"""
