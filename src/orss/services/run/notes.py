"""What a user must know before trusting a picture: the short list a run ends with, what each
material's spectrum is, and the warning that the run's sun replaced the scene's."""

from __future__ import annotations

from orss.atmosphere.sun import solar_position
from orss.render.setup import sun_angles_deg
from orss.scene.layered import used_spectra
from orss.scene.spec.models import (
    ClassSpectrum,
    ConstantSpectrum,
    LibrarySpectrum,
    Material,
    SunAngles,
    TabulatedSpectrum,
)
from orss.scene.spec.models import SpectrumSource as SpectrumSpec
from orss.services.run.materials import used_materials
from orss.services.specs.crosscheck import RunBundle
from orss.specs.codes import IssueCode, Severity
from orss.specs.issues import Issue

__all__ = ["ILLUSTRATIVE", "key_notes", "material_sources", "sun_override_warning"]

#: How the description of a spectrum that is not a measurement starts.
ILLUSTRATIVE = "illustrative"
#: Smallest difference of the two suns worth telling, degrees.
_SUN_TOLERANCE_DEG = 0.05


def _describe(source: SpectrumSpec) -> str:
    if isinstance(source, ConstantSpectrum):
        return f"{ILLUSTRATIVE}: constant {source.value:g} typed into the document, not measured"
    if isinstance(source, TabulatedSpectrum):
        return f"{ILLUSTRATIVE}: table typed into the document, not measured by this library"
    if isinstance(source, ClassSpectrum):
        return f"library: drawn from class {source.class_id} of the material pack"
    assert isinstance(source, LibrarySpectrum)  # noqa: S101
    return f"library: {', '.join(source.spectrum_ids)} of the material pack"


def material_sources(bundle: RunBundle) -> dict[str, str]:
    """What the reflectance of every material in use (and of the surroundings) is."""
    scene = bundle.expanded_scene
    found = {
        name: _describe(material.reflectance)
        for name in used_materials(scene)
        if isinstance(material := scene.materials[name], Material)
    }
    found.update({label: _describe(source) for label, source, _ in used_spectra(scene)[1]})
    if bundle.run.surroundings is not None:
        found["(surroundings)"] = _describe(bundle.run.surroundings.reflectance)
    return found


def key_notes(
    materials: dict[str, str],
    *,
    sun_override: str | None,
    no_gas_absorption: bool,
    synthetic_sun: bool,
    image_surroundings: bool,
    preview: bool,
) -> tuple[str, ...]:
    """The few things that most limit what the picture and the cube can be used for."""
    notes = []
    if preview:
        notes.append("Preview: coarse pixels, few samples; not for measurements.")
    illustrative = [n for n, text in materials.items() if text.startswith(ILLUSTRATIVE)]
    if illustrative:
        notes.append(
            f"Illustrative spectra, not measurements, for: {', '.join(sorted(illustrative))}."
        )
    if no_gas_absorption:
        notes.append("No gas absorption: water vapour, oxygen and ozone features are missing.")
    if synthetic_sun:
        notes.append("The solar spectrum is synthetic (a black body), not measured.")
    if image_surroundings:
        notes.append(
            "The image's own mean stands in for the surroundings; set run:/surroundings if "
            "they differ."
        )
    if sun_override:
        notes.append(f"{sun_override[0].upper()}{sun_override[1:]}.")
    return tuple(notes)


def sun_override_warning(bundle: RunBundle) -> Issue | None:
    """A warning when the run's time, place or angles give another sun than the scene states."""
    acquisition = bundle.acquisition
    names = ("solar_zenith_deg", "solar_azimuth_deg", "time_utc")
    from_run = [n for n in names if acquisition.sources.get(n, "").startswith("run:")]
    if not from_run:
        return None
    scene = bundle.scene
    sun = scene.sun
    if isinstance(sun, SunAngles):
        theirs = (sun.solar_zenith_deg, sun.solar_azimuth_deg)
    elif scene.origin is not None:
        position = solar_position(
            sun.time_utc,
            scene.origin.latitude_deg,
            scene.origin.longitude_deg,
            scene.origin.height_m,
        )
        theirs = (float(position.solar_zenith_deg), float(position.solar_azimuth_deg))
    else:
        return None
    ours = sun_angles_deg(acquisition)
    zenith = abs(ours[0] - theirs[0])
    azimuth = abs((ours[1] - theirs[1] + 180.0) % 360.0 - 180.0)
    if max(zenith, azimuth) <= _SUN_TOLERANCE_DEG:
        return None
    by = "time and place" if acquisition.time_utc is not None else "angles"
    return Issue(
        "scene",
        "/sun",
        IssueCode.NOT_HONOURED,
        f"the scene's sun (zenith {theirs[0]:.1f}, azimuth {theirs[1]:.1f} degrees) is not "
        f"used: the run's {by} (run:/acquisition) give zenith {ours[0]:.1f}, azimuth "
        f"{ours[1]:.1f} degrees",
        severity=Severity.WARNING,
    )
