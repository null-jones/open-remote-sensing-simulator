"""The one interface between a run and a renderer.

A renderer is told the scene with every material already resolved to a reflectance spectrum on
the transfer grid, the camera, the sun and the sky shapes, and returns transfer and truth tiles.
:data:`DEFAULT_BACKEND` is the only place that names the implementation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.model import SkyBasis
from orss.render.transfer import TransferBlock
from orss.scene.spec import SceneSpec
from orss.services.geometry.camera import Camera

__all__ = [
    "RenderBackend",
    "RenderRequest",
    "RenderTile",
    "Renderer",
    "Surface",
    "Window",
    "default_backend",
]

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Surface:
    """What an object (or the ground) is made of and how it is labelled.

    Attributes:
        instance_id: 0 for the ground.
        class_index: index into the run's class names.
        reflectance: material slot (``None``: the whole object) to albedo on the transfer grid.
        material_index: the same slots to an index into the run's material names.
    """

    instance_id: int
    class_index: int
    reflectance: Mapping[str | None, FloatArray]
    material_index: Mapping[str | None, int]


@dataclass(frozen=True)
class RenderRequest:
    """Everything a renderer needs.

    ``scene`` is the expanded scene; ``surfaces`` is keyed by its object ids, ``ground`` is the
    flat ground at z = 0. ``base_dir / scene_dir`` is where mesh paths start.
    """

    scene: SceneSpec
    surfaces: Mapping[str, Surface]
    ground: Surface
    base_dir: Path
    scene_dir: str
    camera: Camera
    solar_zenith_deg: float
    solar_azimuth_deg: float
    sky_bases: tuple[SkyBasis, ...]
    wavelength_nm: FloatArray
    samples_per_pixel: int
    seed: int
    material_count: int


@dataclass(frozen=True)
class Window:
    """A block of pixels: first row and column, and size."""

    row: int
    column: int
    rows: int
    columns: int


@dataclass(frozen=True)
class RenderTile:
    """Transfer and truth of one window; truth arrays are ``(rows, columns[, k])``.

    Truth keys: ``instance_id``, ``class_index``, ``material_index`` (int32, the surface that
    covers most of the pixel, -1 for none), ``abundance`` (float32, ``material_count``),
    ``shadow_fraction``, ``height_m`` (float32, NaN where no surface is seen) and
    ``surface_reflectance`` (float32 on the transfer grid, the mean albedo of what is seen).
    """

    transfer: TransferBlock
    truth: Mapping[str, NDArray[np.generic]]


class Renderer(Protocol):
    """A scene prepared for rendering."""

    def render(self, window: Window) -> RenderTile:
        """Transfer and truth of ``window``; depends only on the request and the window."""
        ...


class RenderBackend(Protocol):
    """A renderer implementation."""

    name: str
    version: str

    def check(self, scene: SceneSpec) -> list[tuple[str, str]]:
        """``(json pointer, message)`` for everything in the scene this backend cannot render."""
        ...

    def prepare(self, request: RenderRequest) -> Renderer:
        """Build the scene."""
        ...


def default_backend() -> RenderBackend:
    """The renderer runs use. Swapping the implementation happens here."""
    from orss.services.run.standin import StandInBackend

    return StandInBackend()
