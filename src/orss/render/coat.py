"""A clear coat over a paint, as a :class:`~orss.render.materials.Gloss`.

The paint's reflectance spectrum ``R`` is what a spectrophotometer read on the coated panel: the
light reflected into the whole hemisphere, the coat's own reflection included, for light
:data:`MEASUREMENT_ANGLE_DEG` off the normal. The coat's reflection is taken out of it, so that
the coated surface returns exactly ``R`` under that light and nothing is counted twice::

    E = albedo of the lobe at 8 deg (GGX, Schlick's F, f0),  g = substrate factor of Gloss at 8 deg
    rho = (R - c E) / g          so that  c E + rho g = R

``c`` is the share of the paint that dirt leaves bare (1 when clean). ``R``, ``rho``, ``E``, ``g``
and ``f0`` are fractions. A paint darker than its coat's reflection (``R < c E``) cannot have been
measured through such a coat: there ``rho`` is 0 and ``f0`` is lowered until ``c E = R``.

Valid for a smooth dielectric coat (``f0`` up to :data:`MAX_F0`, ``alpha`` from 0.01) over an
opaque paint. Not modelled: flakes and colour that changes with angle, the narrowing of angles
inside the coat, absorption in the coat (it is in ``R``).

References: Fresnel reflectance of a dielectric, ``f0 = ((n - 1) / (n + 1))^2``; the lobe and the
substrate are those of :mod:`orss.render.gloss`. Method: docs/science/physics/rendering.md.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from orss.render.gloss import TABLE_SIZE, diffuse_table, lobe_albedo
from orss.render.materials import Curve, Gloss, Lambertian, Texture, constant_curve
from orss.scene.spec.models import Material as DocumentMaterial
from orss.scene.spec.models import SceneSpec

__all__ = ["MAX_F0", "MEASUREMENT_ANGLE_DEG", "coated_gloss", "is_coated", "opaque_surface"]

MEASUREMENT_ANGLE_DEG = 8.0
"""Incidence of the light under which paint spectra are read (the 8 degree geometry of
integrating spheres, CIE 15:2018)."""

MAX_F0 = 0.2


@lru_cache(maxsize=256)
def _lobe_at_measurement(alpha: float) -> tuple[float, float]:
    mu = np.array([math.cos(math.radians(MEASUREMENT_ANGLE_DEG))])
    white, schlick = lobe_albedo(alpha, mu)
    return float(white[0]), float(schlick[0])


def coated_gloss(
    reflectance: Curve,
    f0: float,
    alpha: float,
    *,
    cover: float = 0.0,
    scale: Texture | None = None,
) -> Gloss:
    """The coated paint of ``reflectance`` (fraction against nm).

    ``f0`` is the coat's reflectance at normal incidence (0 to :data:`MAX_F0`), ``alpha`` its GGX
    roughness (0.01 to 1), ``cover`` the share of the surface under dirt (0 to 1): there is no
    gloss on it, and ``reflectance`` is that of paint and dirt together. ``scale`` is a map over
    the paint under the coat.
    """
    if not 0 <= f0 <= MAX_F0 or not 0 <= cover <= 1:
        raise ValueError(f"f0 must be in [0, {MAX_F0}] and cover in [0, 1], got {f0}, {cover}")
    white, schlick = _lobe_at_measurement(alpha)
    clear = 1.0 - cover
    total = reflectance.values
    with np.errstate(divide="ignore", invalid="ignore"):
        holds = (total / clear - schlick) / (white - schlick) if clear > 0 else total * 0 + f0
    lowest = np.clip(holds, 0.0, f0)  # NaN (missing data) stays
    finite = lowest[np.isfinite(lowest)]
    largest = float(finite.max(initial=0.0))
    g, _ = diffuse_table(alpha, largest)
    mu = math.cos(math.radians(MEASUREMENT_ANGLE_DEG))
    grid = np.linspace(0.0, 1.0, TABLE_SIZE)
    g8 = float(np.interp(math.sqrt(mu), grid, g))
    albedo = lowest * white + (1.0 - lowest) * schlick
    rho = np.clip((total - clear * albedo) / g8, 0.0, np.minimum(total, 1.0))

    key = f"{reflectance.key}:coat:{f0!r}:{alpha!r}:{cover!r}"
    if finite.size == lowest.size and bool(np.all(lowest == f0)):
        coat = constant_curve(f0)
    else:
        coat = Curve(f"{key}:f0", reflectance.wavelength_nm, lowest)
    diffuse = Curve(f"{key}:diffuse", reflectance.wavelength_nm, rho)
    return Gloss(diffuse, coat, alpha, scale, albedo=reflectance, clear=clear)


def is_coated(scene: SceneSpec, name: str) -> bool:
    """Whether the material ``name`` has a coat."""
    entry = scene.materials.get(name)
    return isinstance(entry, DocumentMaterial) and entry.coat is not None


def opaque_surface(
    scene: SceneSpec,
    name: str,
    curve: Curve,
    notes: list[str],
    *,
    cover: float = 0.0,
    scale: Texture | None = None,
) -> Lambertian | Gloss:
    """What an opaque material is drawn with: matt, or its paint under its clear coat.

    ``name`` is the material of the scene (a part drawn from a class has none, and is matt),
    ``curve`` the spectrum the run draws it with. ``notes`` is told, once for each material,
    where the coat had to be made weaker (:func:`coated_gloss`).
    """
    entry = scene.materials.get(name)
    if not isinstance(entry, DocumentMaterial) or entry.coat is None:
        return Lambertian(curve, scale)
    f0 = entry.coat.normal_reflectance
    made = coated_gloss(curve, f0, entry.coat.roughness, cover=cover, scale=scale)
    note = (
        f"material {name!r}: at some wavelengths the spectrum is darker than the reflection of "
        f"a coat of {f0:g}; the coat reflects only what the spectrum holds there"
    )
    if bool(np.any(made.f0.values < f0 - 1e-12)) and note not in notes:
        notes.append(note)
    return made
