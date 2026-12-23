"""Glass and bare metal of a scene: which table of optical constants each takes, and the
reflectance at normal incidence that stands for it where only a colour or a truth value is
wanted (the renderer itself uses the full Fresnel reflectance, :mod:`orss.render.scene`)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from orss.render.materials import Curve, Specular
from orss.render.optical_constants import NAMED_CONSTANTS, named_constants
from orss.scene.spec.models import (
    ConstantSpectrum,
    GlassMaterial,
    Material,
    MetalMaterial,
    SpectrumSource,
    TabulatedSpectrum,
)

__all__ = [
    "SmoothMaterial",
    "constants_name",
    "interior_curve",
    "optical_grid",
    "reflectance_of",
    "specular_material",
]

SmoothMaterial = GlassMaterial | MetalMaterial

#: the wavelengths, nm, the Fresnel tables are made at: every 5 nm, over all that the
#: reflective sensors and the atmosphere use
_GRID_NM = np.arange(250.0, 3001.0, 5.0)


def constants_name(material: SmoothMaterial) -> str:
    """The name of its table in :data:`~orss.render.optical_constants.NAMED_CONSTANTS`."""
    if isinstance(material, GlassMaterial):
        return f"glass_{material.glass}"
    return material.metal


@lru_cache(maxsize=len(NAMED_CONSTANTS))
def optical_grid(name: str) -> NDArray[np.float64]:
    """The wavelengths, nm, of 250 to 3000 at which the table ``name`` has ``n`` and ``k``."""
    n, k = named_constants(name).evaluate(_GRID_NM)
    grid: NDArray[np.float64] = _GRID_NM[np.isfinite(n) & np.isfinite(k)]
    grid.flags.writeable = False
    return grid


def interior_curve(key: str, source: ConstantSpectrum | TabulatedSpectrum) -> Curve:
    if isinstance(source, ConstantSpectrum):
        return Curve(key, None, np.array([source.value]))
    return Curve(key, np.array(source.wavelength_nm), np.array(source.values))


def specular_material(key: str, material: SmoothMaterial) -> Specular:
    """What the renderer draws for ``material``; ``key`` names its spectra in the table."""
    name = constants_name(material)
    constants, grid = named_constants(name), optical_grid(name)
    if isinstance(material, MetalMaterial):
        return Specular.metal(key, constants, material.roughness, grid)
    return Specular.pane(
        key,
        constants,
        material.roughness,
        grid,
        thickness_mm=material.thickness_mm,
        interior=interior_curve(f"{key}:interior", material.interior),
    )


@lru_cache(maxsize=64)
def _normal_incidence(material_json: str, kind: type[SmoothMaterial]) -> TabulatedSpectrum:
    curve = specular_material("normal", kind.model_validate_json(material_json)).normal_incidence()
    assert curve.wavelength_nm is not None  # noqa: S101 - made on the optical grid
    known = np.isfinite(curve.values)
    return TabulatedSpectrum(
        type="tabulated",
        wavelength_nm=tuple(curve.wavelength_nm[known].tolist()),
        values=tuple(curve.values[known].tolist()),
    )


def reflectance_of(material: Material | GlassMaterial | MetalMaterial) -> SpectrumSource:
    """A material's reflectance spectrum; of glass and metal that at normal incidence, the
    interior behind a pane included."""
    if isinstance(material, Material):
        return material.reflectance
    return _normal_incidence(material.model_dump_json(), type(material))
