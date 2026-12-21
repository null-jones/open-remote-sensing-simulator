"""What a pack spectrum measures: its reflectance tier and its measurement scale.

A pack value is used as a Lambertian reflectance. Whether that is a good model depends on how
the spectrum was measured (``docs/physics/materials.md`` section 5.2). This module derives two
labels from the source row, with documented rules:

* :func:`reflectance_tier`: ``"A"`` to ``"D"`` from the measurement geometry, with the expected
  error of using the spectrum as a Lambertian reflectance (:data:`TIERS`);
* :func:`measurement_scale`: ``"sample"``, ``"canopy"`` or ``"unknown"`` from the geometry and
  the instrument type; ``"unknown"`` wherever the data do not say.

Sources for the tiers (as given by the WP-1.3 scientific review; corrected in WP-1.3i against
the papers): G. Schaepman-Strub et al., "Reflectance quantities in optical remote sensing:
definitions and case studies", Remote Sensing of Environment 103 (2006) 27-42; A. Hovi et al.,
Remote Sensing 10 (2018) 25. What the numbers are, exactly:

* Schaepman-Strub et al. 2006: "up to 14 %" is the difference between the hemispherical-directional
  and the bidirectional reflectance factor at one MISR view angle, that is the effect of diffuse
  illumination on one quantity; the difference between bihemispherical and directional-
  hemispherical reflectance (albedos) is at most 2.7 % (5.1 % in one case). It is *not* the error
  of using an albedo as a Lambertian reflectance, which is the surface's anisotropy and can be
  tens of percent. No source was found for "tens of percent off nadir or at low sun": it is
  unsourced.
* Hovi et al. 2018: the leaf-clip reflectance averaged 14 % above that of a single integrating
  sphere over 400-1500 nm, for two broadleaf species; the range of the difference was -29 % to
  +41 %. It holds for those conditions only.

The ``nominal_fraction`` of a tier is a single number read from these sources for the sake of a
summary: it is a typical size of a quoted difference, not a bound on the error of a spectrum, and
nothing in the pack changes a value because of it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

__all__ = [
    "SCALES",
    "TIERS",
    "ReflectanceTier",
    "is_laboratory_measurement",
    "measurement_scale",
    "reflectance_tier",
    "tier_info",
]

#: The values of a record's ``scale``.
SCALES: Final = ("sample", "canopy", "unknown")

_LABORATORY_INSTRUMENTS: Final = frozenset({"laboratory_spectrometer", "ftir"})
_IMAGING_INSTRUMENTS: Final = frozenset({"imaging_spectrometer"})
#: ``measurement_venue`` values (OpenSpecLib v0.3.0 uses these eight) that say a spectrum was
#: not measured in a laboratory, and the two that say it was. Compared case-insensitively.
_NON_LABORATORY_VENUES: Final = frozenset(
    {"outdoor", "outdoors", "field", "airborne", "spaceborne", "greenhouse"}
)
_LABORATORY_VENUES: Final = frozenset({"laboratory", "indoors"})


@dataclass(frozen=True, slots=True)
class ReflectanceTier:
    """One tier of the table in ``docs/physics/materials.md`` section 5.2.

    Attributes:
        tier: ``"A"``, ``"B"``, ``"C"``, ``"D"`` or ``"unknown"``.
        description: how spectra of this tier were measured.
        geometries: the OpenSpecLib ``geometry`` values that map to the tier.
        expected_error: the expected error of using the spectrum as a Lambertian reflectance,
            in words, with its source.
        nominal_fraction: a single number for that error (relative, fraction), or None where
            the sources give none: A: 0.03 (the albedo-against-albedo difference, at most 2.7 %,
            5.1 % in one case; not the Lambertian error); B: 0.14 (Hovi et al. 2018, two
            broadleaf species, 400-1500 nm, range -29 to +41 %); C: 0.14 (the effect of diffuse
            illumination at one MISR angle, Schaepman-Strub et al. 2006; not a bound); D: None
            (larger than C, not quantified; sensor noise, see the table in the docs); unknown:
            None.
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
        "a few percent between the albedo quantities themselves (bihemispherical against "
        "directional-hemispherical: at most 2.7%, 5.1% in one case; Schaepman-Strub et al. 2006); "
        "this is not the error of using an albedo as a Lambertian reflectance, which is the "
        "surface's anisotropy and can be tens of percent",
        0.03,
    ),
    "B": ReflectanceTier(
        "B",
        "laboratory biconical (contact probe, leaf clip, lamp)",
        frozenset({"biconical"}),
        "about +14% for leaves against an integrating sphere (Hovi et al. 2018: leaf clip against "
        "one integrating sphere, two broadleaf species, 400-1500 nm, mean +14%, range -29% to "
        "+41%); powders are not covered by the source",
        0.14,
    ),
    "C": ReflectanceTier(
        "C",
        "field hemispherical-conical (sun and sky illumination, conical view)",
        frozenset({"hemispherical_conical"}),
        "up to about 14% is the effect of diffuse illumination (hemispherical-directional "
        "against bidirectional reflectance factor at one MISR view angle; Schaepman-Strub et al. "
        "2006); larger errors off nadir or at low sun are expected from anisotropy but are "
        "unsourced: no source was found",
        0.14,
    ),
    "D": ReflectanceTier(
        "D",
        "image-derived hemispherical-directional (airborne or spaceborne pixel)",
        frozenset({"hemispherical_directional"}),
        "as tier C, plus residual atmosphere, mixed pixels, a 10 to 15 nm bandpass and the "
        "sensor noise of the image (Hyperion SWIR about 0.007), which the noise screen cannot "
        "see at 10 nm sampling (Schaepman-Strub et al. 2006); not quantified",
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


def reflectance_tier(geometry: str, geometry_assumed: bool = False) -> str:
    """The tier of a spectrum from its measurement geometry.

    Mapping: ``directional_hemispherical`` and ``bihemispherical`` give ``"A"``;
    ``biconical`` ``"B"``; ``hemispherical_conical`` ``"C"``; ``hemispherical_directional``
    ``"D"``; ``bidirectional``, ``directional`` and ``unknown`` give ``"unknown"``. A
    laboratory spectrum of unknown geometry that was admitted as a reflectance factor
    (``geometry_assumed``) gives ``"B"``, the tier of the laboratory reflectance factor it was
    taken to be; the record's ``geometry_assumed`` flag says that this was assumed.

    Args:
        geometry: an OpenSpecLib ``geometry`` value.
        geometry_assumed: True for a laboratory spectrum of ``unknown`` geometry that was
            admitted as a reflectance factor (``Selection.assume_laboratory_geometry``).

    Returns:
        ``"A"``, ``"B"``, ``"C"``, ``"D"`` or ``"unknown"``. Any string that is not an
        OpenSpecLib geometry gives ``"unknown"``.
    """
    if geometry_assumed and geometry == "unknown":
        return "B"
    return _TIER_OF.get(geometry, "unknown")


def tier_info(tier: str) -> ReflectanceTier:
    """The :class:`ReflectanceTier` of ``tier`` (a key of :data:`TIERS`).

    Raises:
        KeyError: no such tier.
    """
    return TIERS[tier]


def is_laboratory_measurement(
    instrument_type: str | None, laboratory: str | None, venue: str | None
) -> bool:
    """True if OpenSpecLib's metadata say a spectrum was measured in a laboratory.

    By the first matching rule:

    1. ``measurement_venue`` is ``outdoor``, ``outdoors``, ``field``, ``airborne``,
       ``spaceborne`` or ``greenhouse``: False.
    2. ``measurement_venue`` is ``laboratory`` or ``indoors``: True.
    3. ``measurement_instrument_type`` is ``imaging_spectrometer``: False (a pixel of an image).
    4. ``measurement_instrument_type`` is ``laboratory_spectrometer`` or ``ftir``: True.
    5. Otherwise True if ``measurement_laboratory`` names a laboratory (a non-blank string),
       else False. A portable spectrometer (``field_spectrometer``) that a named laboratory
       reports having used with no venue given is taken as measured there: the instrument type
       says what the instrument is, not where it was used.

    The decision uses no collection or dataset identity. It is what admits a spectrum of
    unknown geometry (``Selection.assume_laboratory_geometry``); the record's
    ``geometry_assumed`` flag marks the assumption.

    Args:
        instrument_type: the row's ``measurement_instrument_type`` or None.
        laboratory: the row's ``measurement_laboratory`` or None.
        venue: the row's ``measurement_venue`` or None.
    """
    where = venue.strip().casefold() if venue is not None else None
    if where in _NON_LABORATORY_VENUES:
        return False
    if where in _LABORATORY_VENUES:
        return True
    kind = instrument_type.casefold() if instrument_type is not None else None
    if kind in _IMAGING_INSTRUMENTS:
        return False
    if kind in _LABORATORY_INSTRUMENTS:
        return True
    return laboratory is not None and bool(laboratory.strip())


def measurement_scale(
    geometry: str, instrument_type: str | None, geometry_assumed: bool = False
) -> str:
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
        geometry_assumed: True for a laboratory spectrum of unknown geometry admitted as a
            reflectance factor: its scale is ``"sample"`` (a laboratory sample), whatever the
            instrument type (an ASD spectrometer used in a laboratory is typed
            ``field_spectrometer``).

    Returns:
        One of :data:`SCALES`.
    """
    if geometry_assumed and geometry == "unknown":
        return "sample"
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
