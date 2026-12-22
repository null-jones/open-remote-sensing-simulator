"""Render: the path-history renderer and its output contract.

:class:`~orss.render.renderer.Renderer` traces a compiled scene once and expands the recorded
path histories into :class:`~orss.render.transfer.TransferBlock` tiles at any wavelengths;
:mod:`orss.render.assembly` turns those into at-sensor radiance. Ray intersection comes from
Embree or Mitsuba (:mod:`orss.render.intersect`), an optional extra: ``orss[render]``.
"""
