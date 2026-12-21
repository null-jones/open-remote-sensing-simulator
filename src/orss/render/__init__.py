"""Render: the render backend interface and its implementations.

Holds the backend interface (scene, atmosphere tables and camera rays in;
spectral radiance and truth AOVs out), the Mitsuba 3 backend in ``mitsuba/``
and, in a later phase, the fast trace-once renderer in ``fast/``.

The renderer's output is :class:`orss.render.transfer.TransferBlock`;
:mod:`orss.render.assembly` turns it into at-sensor radiance.
"""
