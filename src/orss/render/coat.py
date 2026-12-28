"""A clear coat over a paint, as a :class:`~orss.render.materials.Gloss`.

The paint's reflectance spectrum ``R`` is what a spectrophotometer read on the coated panel for
light :data:`MEASUREMENT_ANGLE_DEG` off the normal: the light reflected into the whole
hemisphere, the coat's own reflection included (``in_spectrum``, the default), or without it.
With ``E`` the albedo of the lobe at 8 degrees (GGX, Schlick's F, ``f0``) and ``g`` the
substrate factor of Gloss at 8 degrees, the clean paint under the coat has::

    rho_p = max(R - E, 0) / g          (R includes the reflection)
    rho_p = min(R, 1 - E) / g          (R does not)

so that ``E + rho_p g`` is ``max(R, E)``, or ``min(R + E, 1)``: the coat is counted once. Dirt of
reflectance ``D`` covering the share ``a`` lies on the coat, takes the lobe away from its share
and is mixed in after, so that a dark paint does not eat the dirt's colour::

    rho = (1 - a) rho_p + a D / g,      lobe factor c = 1 - a

``R``, ``D``, ``rho``, ``E``, ``g``, ``a`` and ``f0`` are fractions. The coat keeps ``f0`` at
every wavelength, so where a paint is darker than ``E`` the surface is brighter than its
spectrum.

Valid for a smooth dielectric coat (``f0`` up to :data:`MAX_F0`, ``alpha`` from
:data:`MIN_COAT_ALPHA`, below which a sun taken as a point is wrong by more than a few per cent)
over an opaque paint. Not modelled: flakes and colour that changes with angle, the narrowing of
angles inside the coat, absorption in the coat (it is in ``R``).

References: Fresnel reflectance of a dielectric, ``f0 = ((n - 1) / (n + 1))^2``; the lobe and the
substrate are those of :mod:`orss.render.gloss`. Method: docs/science/physics/rendering.md.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from orss.render.gloss import TABLE_SIZE, diffuse_table, lobe_albedo
from orss.render.materials import (
    Curve,
    Gloss,
    Lambertian,
    Texture,
    constant_curve,
    mixed_curve,
)
from orss.render.specular import CAUSTIC_ALPHA
from orss.scene.spec.models import Material as DocumentMaterial
from orss.scene.spec.models import SceneSpec

__all__ = [
    "MAX_F0",
    "MEASUREMENT_ANGLE_DEG",
    "MIN_COAT_ALPHA",
    "coated_gloss",
    "is_coated",
    "opaque_surface",
]

MEASUREMENT_ANGLE_DEG = 8.0
"""Incidence of the light under which paint spectra are read (the 8 degree geometry of
integrating spheres, CIE 15:2018)."""

MAX_F0 = 0.2
MIN_COAT_ALPHA = 0.02


@lru_cache(maxsize=256)
def _at_measurement(f0: float, alpha: float) -> tuple[float, float]:
    """``(E, g)`` of the coat at :data:`MEASUREMENT_ANGLE_DEG`."""
    mu = math.cos(math.radians(MEASUREMENT_ANGLE_DEG))
    white, schlick = lobe_albedo(alpha, np.array([mu]))
    g, _ = diffuse_table(alpha, f0)
    grid = np.linspace(0.0, 1.0, TABLE_SIZE)
    albedo = f0 * float(white[0]) + (1.0 - f0) * float(schlick[0])
    return albedo, float(np.interp(math.sqrt(mu), grid, g))


def coated_gloss(
    reflectance: Curve,
    f0: float,
    alpha: float,
    *,
    cover: float = 0.0,
    dirt: Curve | None = None,
    in_spectrum: bool = True,
    scale: Texture | None = None,
) -> Gloss:
    """The coated paint of ``reflectance`` (fraction against nm).

    ``f0`` is the coat's reflectance at normal incidence (0 to :data:`MAX_F0`), ``alpha`` its GGX
    roughness (:data:`MIN_COAT_ALPHA` to 1), ``cover`` the share of the surface under ``dirt``
    (0 to 1), ``in_spectrum`` whether ``reflectance`` includes the coat's own reflection.
    ``scale`` is a map over what lies under the lobe. A coat smoother than CAUSTIC_ALPHA carries
    its rougher twin (``Gloss.rough``), which paths meet after a diffuse bounce.
    """
    if not 0 <= f0 <= MAX_F0 or not 0 <= cover <= 1:
        raise ValueError(f"f0 must be in [0, {MAX_F0}] and cover in [0, 1], got {f0}, {cover}")
    if not MIN_COAT_ALPHA <= alpha <= 1:
        raise ValueError(f"alpha must be in [{MIN_COAT_ALPHA}, 1], got {alpha}")
    if cover > 0 and dirt is None:
        raise ValueError("a covered share needs the reflectance of the dirt")
    albedo, g = _at_measurement(f0, alpha)
    clear = 1.0 - cover
    under = reflectance if dirt is None else mixed_curve(reflectance, dirt, cover)
    grid = under.wavelength_nm

    def on_grid(curve: Curve) -> np.ndarray:
        return curve.values if grid is None else curve.evaluate(grid)

    paint = on_grid(reflectance) if clear > 0 else np.zeros_like(under.values)
    soil = on_grid(dirt) if dirt is not None and cover > 0 else np.zeros_like(under.values)
    if in_spectrum:
        clean = np.clip(paint - albedo, 0.0, None) / g
        whole = np.maximum(paint, albedo)
    else:
        clean = np.minimum(paint, 1.0 - albedo) / g
        whole = np.minimum(paint + albedo, 1.0)
    clean = np.clip(clean, 0.0, 1.0)  # NaN (missing data) stays
    rho = np.clip(clear * clean + cover * soil / g, 0.0, 1.0)
    total = np.clip(clear * whole + cover * soil, 0.0, 1.0)

    key = f"{under.key}:coat:{f0!r}:{alpha!r}:{cover!r}:{in_spectrum}"
    rough = None
    if alpha < CAUSTIC_ALPHA:
        rough = coated_gloss(
            reflectance,
            f0,
            CAUSTIC_ALPHA,
            cover=cover,
            dirt=dirt,
            in_spectrum=in_spectrum,
            scale=scale,
        )
    return Gloss(
        Curve(f"{key}:diffuse", grid, rho),
        constant_curve(f0),
        alpha,
        scale,
        albedo=Curve(f"{key}:albedo", grid, total),
        clear=clear,
        coat_albedo=clear * albedo,
        rough=rough,
    )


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
    dirt: Curve | None = None,
    scale: Texture | None = None,
) -> Lambertian | Gloss:
    """What an opaque material is drawn with: matt, or its paint under its clear coat.

    ``name`` is the material of the scene (a part drawn from a class has none, and is matt),
    ``curve`` its clean spectrum as the run draws it, ``dirt`` that of the dirt on the share
    ``cover``. ``notes`` is told, once for each material, where the surface is brighter than the
    spectrum (:func:`coated_gloss`).
    """
    entry = scene.materials.get(name)
    if not isinstance(entry, DocumentMaterial) or entry.coat is None:
        return Lambertian(curve if dirt is None else mixed_curve(curve, dirt, cover), scale)
    coat = entry.coat
    f0 = coat.normal_reflectance
    made = coated_gloss(
        curve,
        f0,
        coat.roughness,
        cover=cover,
        dirt=dirt,
        in_spectrum=coat.in_spectrum,
        scale=scale,
    )
    albedo, _ = _at_measurement(f0, coat.roughness)
    short = albedo - curve.values[np.isfinite(curve.values)]
    if coat.in_spectrum and cover < 1 and short.size and short.max() > 5e-4:
        note = (
            f"material {name!r}: its spectrum is darker than the reflection of its coat "
            f"({albedo:.3f}) at some wavelengths; there the surface is brighter than the "
            f"spectrum, by up to {short.max():.3f}"
        )
        if note not in notes:
            notes.append(note)
    return made
