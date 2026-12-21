"""What a pack spectrum measures: its reflectance tier and its measurement scale.

A pack value is used as a Lambertian reflectance. Whether that is a good model depends on how
the spectrum was measured (``docs/physics/materials.md`` section 6.8). This module derives two
labels from the source row, with documented rules:

* :func:`reflectance_tier`: ``"A"`` to ``"D"`` from the measurement geometry, with the expected
  error of using the spectrum as a Lambertian reflectance (:data:`TIERS`);
* :func:`measurement_scale`: ``"sample"``, ``"canopy"`` or ``"unknown"`` from the geometry and
  the instrument type; ``"unknown"`` wherever the data do not say.

Sources for the tiers (as given by the WP-1.3 scientific review): G. Schaepman-Strub et al.,
"Reflectance quantities in optical remote sensing: definitions and case studies", Remote
Sensing of Environment 103 (2006) 27-42; A. Hovi et al., Remote Sensing 10 (2018) 25.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

__all__ = [
    "SCALES",
    "TIERS",
    "ReflectanceTier",
    "measurement_scale",
    "reflectance_tier",
    "tier_info",
]

#: The values of a record's ``scale``.
SCALES: Final = ("sample", "canopy", "unknown")

_LABORATORY_INSTRUMENTS: Final = frozenset({"laboratory_spectrometer", "ftir"})
_IMAGING_INSTRUMENTS: Final = frozenset({"imaging_spectrometer"})


@dataclass(frozen=True, slots=True)
class ReflectanceTier:
    """One tier of the table in ``docs/physics/materials.md`` section 6.8.

    Attributes:
        tier: ``"A"``, ``"B"``, ``"C"``, ``"D"`` or ``"unknown"``.
        description: how spectra of this tier were measured.
        geometries: the OpenSpecLib ``geometry`` values that map to the tier.
        expected_error: the expected error of using the spectrum as a Lambertian reflectance,
            in words, with its source.
        nominal_fraction: a single number for that error (relative, fraction), or None where
            the sources give none: A: 0.03 (the review's "a few percent", read as 3 %);
            B and C: 0.14; D: None (larger than C, not quantified); unknown: None.
    """

    tier: str
    description: str
    geometries: frozenset[str]
    expected_error: str
    nominal_fraction: float | None


TIERS: Final = {
    "A": ReflectanceTier(
        "A",
        "albedo-like: directional-hemispherical or bihemispherical",
        frozenset({"directional_hemispherical", "bihemispherical"}),
        "a few percent (an albedo is the quantity a Lambertian surface has; the remaining error "
        "is calibration and the sun-angle dependence of the black-sky albedo; Schaepman-Strub "
        "et al. 2006)",
        0.03,
    ),
    "B": ReflectanceTier(
        "B",
        "laboratory biconical (contact probe, leaf clip, lamp)",
        frozenset({"biconical"}),
        "about +14% for leaves against an integrating sphere, less for powders (Hovi et al. "
        "2018; Schaepman-Strub et al. 2006)",
        0.14,
    ),
    "C": ReflectanceTier(
        "C",
        "field hemispherical-conical (sun and sky illumination, conical view)",
        frozenset({"hemispherical_conical"}),
        "up to about 14% against other illumination conditions, tens of percent off nadir or "
        "at low sun (Schaepman-Strub et al. 2006; Hovi et al. 2018)",
        0.14,
    ),
    "D": ReflectanceTier(
        "D",
        "image-derived hemispherical-directional (airborne or spaceborne pixel)",
        frozenset({"hemispherical_directional"}),
        "as tier C, plus residual atmosphere, mixed pixels and a 10 to 15 nm bandpass "
        "(Schaepman-Strub et al. 2006); not quantified",
        None,
    ),
    "unknown": ReflectanceTier(
        "unknown",
        "geometry not in tiers A to D (bidirectional, directional, unknown)",
        frozenset({"bidirectional", "directional", "unknown"}),
        "not known",
        None,
    ),
}

_TIER_OF: Final = {g: t.tier for t in TIERS.values() for g in t.geometries}


def reflectance_tier(geometry: str) -> str:
    """The tier of a spectrum from its measurement geometry.

    Mapping: ``directional_hemispherical`` and ``bihemispherical`` give ``"A"``;
    ``biconical`` ``"B"``; ``hemispherical_conical`` ``"C"``; ``hemispherical_directional``
    ``"D"``; ``bidirectional``, ``directional`` and ``unknown`` give ``"unknown"``.

    Args:
        geometry: an OpenSpecLib ``geometry`` value.

    Returns:
        ``"A"``, ``"B"``, ``"C"``, ``"D"`` or ``"unknown"``. Any string that is not an
        OpenSpecLib geometry gives ``"unknown"``.
    """
    return _TIER_OF.get(geometry, "unknown")


def tier_info(tier: str) -> ReflectanceTier:
    """The :class:`ReflectanceTier` of ``tier`` (a key of :data:`TIERS`).

    Raises:
        KeyError: no such tier.
    """
    return TIERS[tier]


def measurement_scale(geometry: str, instrument_type: str | None) -> str:
    """The scale at which a spectrum was measured, by the first matching rule.

    1. ``imaging_spectrometer`` instrument: ``"canopy"`` (a pixel of an image).
    2. A laboratory instrument (``laboratory_spectrometer``, ``ftir``): ``"sample"``, unless
       the geometry is a field or image geometry (``hemispherical_conical``,
       ``hemispherical_directional``), which contradicts it: ``"unknown"``.
    3. Geometry ``hemispherical_directional``: ``"canopy"`` (image-derived).
    4. Geometry ``hemispherical_conical``: ``"canopy"`` (field measurement in sun and sky).
    5. Geometry ``directional_hemispherical``, ``bihemispherical`` or ``biconical``:
       ``"sample"`` (an integrating sphere, or a contact probe or leaf clip on a sample).
    6. Anything else: ``"unknown"``. In particular ``bidirectional``, ``directional`` and
       ``unknown`` geometry with no instrument type that decides it.

    The rule uses no collection or dataset identity: the data give none that decides the
    scale. A leaf measured outdoors in sunlight with a field spectrometer (geometry
    hemispherical-conical) is labelled ``"canopy"`` although it may be a leaf: the label says
    how the measurement was made, and the documentation lists this as a known limit.

    Args:
        geometry: an OpenSpecLib ``geometry`` value.
        instrument_type: the row's ``measurement_instrument_type`` or None.

    Returns:
        One of :data:`SCALES`.
    """
    kind = instrument_type.casefold() if instrument_type is not None else None
    field_geometry = geometry in ("hemispherical_conical", "hemispherical_directional")
    if kind in _IMAGING_INSTRUMENTS:
        return "canopy"
    if kind in _LABORATORY_INSTRUMENTS:
        return "unknown" if field_geometry else "sample"
    if geometry in ("hemispherical_directional", "hemispherical_conical"):
        return "canopy"
    if geometry in ("directional_hemispherical", "bihemispherical", "biconical"):
        return "sample"
    return "unknown"
