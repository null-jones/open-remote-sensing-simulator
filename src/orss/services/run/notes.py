"""What a user must know before trusting a picture: the short list a run ends with, what each
material's spectrum is, and the warning that the run's sun replaced the scene's."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from orss._site import doc_url
from orss.atmosphere.sun import solar_position
from orss.render.assembly import MAX_TRANSFER_VALUE
from orss.render.optical_constants import NAMED_CONSTANTS
from orss.render.setup import sun_angles_deg
from orss.scene.layered import used_spectra
from orss.scene.smooth import constants_name
from orss.scene.spec import Mesh, Plane, SceneSpec
from orss.scene.spec.models import (
    ClassSpectrum,
    ConstantSpectrum,
    GlassMaterial,
    LibrarySpectrum,
    Material,
    MetalMaterial,
    SunAngles,
    TabulatedSpectrum,
)
from orss.scene.spec.models import SpectrumSource as SpectrumSpec
from orss.services.run.materials import used_materials
from orss.services.specs.crosscheck import RunBundle
from orss.specs.codes import IssueCode, Severity
from orss.specs.issues import Issue

__all__ = [
    "ILLUSTRATIVE",
    "Caveat",
    "assumed_heights_note",
    "brief_notes",
    "key_notes",
    "material_sources",
    "opaque_vegetation",
    "opaque_vegetation_text",
    "plain_blur",
    "plain_fills",
    "plain_names",
    "plain_noise",
    "plain_terrain",
    "sun_override_warning",
]

#: Words in a class name that say a thin surface may stand for foliage.
_FOLIAGE = re.compile(r"leaf|leaves|foliage|canop|tree|vegetation|crop|shrub|bush|hedge|plant")
#: Height below which a flat thing is ground cover, not foliage, metres.
_ON_THE_GROUND_M = 0.05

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


def _describe_coat(material: Material) -> str:
    coat = material.coat
    if coat is None:
        return ""
    how = (
        "taken out of the spectrum, not added"
        if coat.in_spectrum
        else "added to the spectrum, which was read without it"
    )
    return (
        f"; under a clear coat (normal reflectance {coat.normal_reflectance:g}, "
        f"roughness {coat.roughness:g}), {how}"
    )


def _describe_smooth(material: GlassMaterial | MetalMaterial) -> str:
    what = NAMED_CONSTANTS[constants_name(material)].label
    if isinstance(material, GlassMaterial):
        what = f"{material.thickness_mm:g} mm pane of {what}"
    else:
        what = f"clean {what}"
    return f"{what}, roughness {material.roughness:g}, from measured optical constants"


def plain_noise(text: str) -> str:
    """:func:`~orss.services.run.accuracy.noise_text` without the field it names."""
    return text.replace(" (samples_per_pixel)", "").replace(
        "samples per pixel", "light paths per pixel"
    )


def plain_fills(text: str) -> str:
    """:func:`~orss.services.run.fills.fill_note` without the fields and ids it names."""
    text = re.sub(
        r"(spectr(?:um|a) )\(([^)]*)\)",
        lambda m: f"{m[1]}({plain_names(m[2].split(', '))})",
        text,
    )
    for old, new in (
        (" (provenance 'gap_fills')", ""),
        ("surface_reflectance label", "reflectance"),
        (" Set strict_spectra: true to refuse these spectra instead.", ""),
    ):
        text = text.replace(old, new)
    return text


def plain_blur(text: str) -> str:
    """The note on sharpness without the fields it names."""
    return text.replace(" (optics.blur)", "").replace("aperture_diameter_mm", "the aperture")


def plain_terrain(text: str) -> str:
    """A note on the ground without the options it names."""
    return text.replace(" (--margin-m, or margin_m)", "")


def material_sources(bundle: RunBundle) -> dict[str, str]:
    """What the reflectance of every material in use (and of the surroundings) is."""
    scene = bundle.expanded_scene
    found = {
        name: _describe(material.reflectance) + _describe_coat(material)
        for name in used_materials(scene)
        if isinstance(material := scene.materials[name], Material)
    }
    found.update(
        {
            name: _describe_smooth(material)
            for name in used_materials(scene)
            if isinstance(material := scene.materials[name], GlassMaterial | MetalMaterial)
        }
    )
    found.update({label: _describe(source) for label, source, _ in used_spectra(scene)[1]})
    if bundle.run.surroundings is not None:
        found["(surroundings)"] = _describe(bundle.run.surroundings.reflectance)
    return found


@dataclass(frozen=True)
class Caveat:
    """One thing that limits a picture: ``code`` says which, for a viewer to title it.

    ``text`` may name fields, layers and ids; ``plain`` then says the same in everyday words,
    for a person looking at the picture, and is empty where ``text`` is already that."""

    code: str
    text: str
    severity: Literal["note", "caution"] = "note"
    plain: str = ""


#: Words that go before the noun of a material's id: ``grass_thin`` is "thin grass".
_BEFORE = frozenset(
    {
        "black",
        "blue",
        "dark",
        "dry",
        "green",
        "grey",
        "light",
        "lush",
        "new",
        "old",
        "polished",
        "red",
        "silver",
        "thin",
        "wet",
        "white",
        "yellow",
    }
)


def plain_names(ids: Sequence[str]) -> str:
    """Material or class ids as a person would say them, without repeats."""
    names = []
    for identifier in ids:
        words = identifier.removeprefix(f"{ILLUSTRATIVE}_").strip("()").split("_")
        if len(words) > 1 and words[-1] in _BEFORE:
            words.insert(0, words.pop())
        name = " ".join(words)
        if name and name not in names:
            names.append(name)
    return ", ".join(names)


def key_notes(
    materials: dict[str, str],
    *,
    sun_override: str | None,
    no_gas_absorption: bool,
    synthetic_sun: bool,
    image_surroundings: bool,
    preview: bool,
    gas_absent: tuple[str, ...] = (),
) -> tuple[Caveat, ...]:
    """The few things that most limit what the picture and the cube can be used for."""
    notes: list[Caveat] = []

    def add(
        code: str, text: str, severity: Literal["note", "caution"] = "note", plain: str = ""
    ) -> None:
        notes.append(Caveat(code, text, severity, plain))

    if preview:
        add(
            "preview",
            "Preview: coarse pixels, few samples; not for measurements.",
            "caution",
            "Quick preview: bigger pixels and more grain. Do not measure from it.",
        )
    illustrative = [n for n, text in materials.items() if text.startswith(ILLUSTRATIVE)]
    if illustrative:
        names = ", ".join(sorted(illustrative))
        add(
            "typed_spectra",
            f"Illustrative spectra, not measurements, for: {names}.",
            "caution",
            f"These surfaces have made-up colours, not measured ones: "
            f"{plain_names(sorted(illustrative))}.",
        )
    if no_gas_absorption:
        add(
            "no_gas_absorption",
            "No gas absorption: water vapour, oxygen and ozone features are missing.",
            "caution",
        )
    if gas_absent:
        add("gas_table_gaps", f"The gas table lacks: {'; '.join(gas_absent)}.")
    if synthetic_sun:
        add(
            "synthetic_sun",
            "The solar spectrum is synthetic (a black body), not measured.",
            "caution",
            "The sunlight is a smooth stand-in, not a measured spectrum of the sun.",
        )
    if image_surroundings:
        add(
            "surroundings",
            "The image's own mean stands in for the surroundings; set run:/surroundings if "
            "they differ.",
            plain="Light from beyond the picture is taken to look like the picture itself.",
        )
    if sun_override:
        add(
            "sun_from_run",
            f"{sun_override[0].upper()}{sun_override[1:]}.",
            plain="The sun is where the run's time and place put it, not where the scene says.",
        )
    return tuple(notes)


def opaque_vegetation(scene: SceneSpec) -> tuple[str, ...]:
    """Materials typed into the document (so without a transmittance) that are on planes or
    meshes whose class reads like foliage. A plane lying on the ground is ground cover and is
    not listed. Whether a mesh is a single leaf surface or a solid crown is not examined."""
    found = set()
    for item in scene.objects.values():
        geometry = item.geometry
        if not isinstance(geometry, Plane | Mesh) or not _FOLIAGE.search(item.semantic_class):
            continue
        tilted = any(item.transform.rotation_deg[:2])
        flat = isinstance(geometry, Plane) and not tilted
        if flat and item.transform.translation_m[2] <= _ON_THE_GROUND_M:
            continue
        for name in (item.material, *(item.slots or {}).values()):
            material = scene.materials.get(name) if name else None
            if isinstance(material, Material) and isinstance(
                material.reflectance, ConstantSpectrum | TabulatedSpectrum
            ):
                found.add(name)
    return tuple(sorted(n for n in found if n))


def opaque_vegetation_text(names: tuple[str, ...]) -> str:
    return (
        f"Check {', '.join(names)}: typed-in spectra on thin surfaces have no transmittance, so "
        "these surfaces are opaque. If they stand for leaves or an open canopy they are far too "
        "dark in the near infrared; give them a leaf class spectrum (see "
        f"{doc_url('guides/running.md')})."
    )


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


#: Names a brief note lists before "and N more", and characters of a quoted warning.
_NAMES = 3
_QUOTE = 90


def _some(names: Sequence[str]) -> str:
    more = len(names) - _NAMES
    return ", ".join(names[:_NAMES]) + (f" and {more} more" if more > 0 else "")


def _first(texts: Sequence[str]) -> str:
    text = texts[0]
    return text if len(text) <= _QUOTE else text[: _QUOTE - 3].rstrip() + "..."


def brief_notes(
    *,
    preview: bool,
    sun: tuple[float, float] | None,
    layout: Sequence[str],
    renderer: Sequence[str],
    opaque: Sequence[str],
    noise: str | None,
    materials: dict[str, str],
    no_gas_absorption: bool,
    synthetic_sun: bool,
    image_surroundings: bool,
    view_angle: str | None,
    surface_reflectance: bool,
    filled: str | None = None,
) -> tuple[str, ...]:
    """The notes a terminal shows: one short sentence or two each, the most important first.

    The full text of each is in ``summary.json``. ``sun`` is ``(zenith, azimuth)`` when the run's
    sun replaced the scene's; ``noise`` and ``view_angle`` are already short.
    """
    notes: list[str] = []
    if preview:
        notes.append("Preview: coarse pixels and few samples; not for measurements.")
    if sun is not None:
        notes.append(
            f"The sun comes from the run's time and place (zenith {sun[0]:.0f}, azimuth "
            f"{sun[1]:.0f} degrees), not from the scene."
        )
    if layout:
        notes.append(f"Layout: {len(layout)} warning(s), see `orss check`. {_first(layout)}")
    if any(text.startswith("leaf transmittance") for text in renderer):
        notes.append("Leaf transmittance was lowered to 1 - reflectance where the two exceeded 1.")
    if others := [text for text in renderer if not text.startswith("leaf transmittance")]:
        notes.append(f"Renderer: {len(others)} warning(s). {_first(others)}")
    if opaque:
        notes.append(f"Typed-in leaves are opaque, so too dark in near infrared: {_some(opaque)}.")
    if noise:
        notes.append(noise)
    illustrative = sorted(n for n, t in materials.items() if t.startswith(ILLUSTRATIVE))
    if illustrative:
        notes.append(f"Typed-in spectra, not measurements: {_some(illustrative)}.")
    if filled:
        notes.append(filled)
    if no_gas_absorption:
        notes.append("No gas absorption: no water vapour, oxygen or ozone features.")
    if synthetic_sun:
        notes.append("The solar spectrum is a synthetic black body, not a measurement.")
    if image_surroundings:
        notes.append("Surroundings are the image's own mean; set run:/surroundings if they differ.")
    if view_angle:
        notes.append(view_angle)
    if surface_reflectance:
        notes.append("surface_reflectance is material albedo: no shadow, shading or slope.")
    return tuple(notes)


def glint_notes(record: dict[str, Any]) -> tuple[str, str]:
    """``(full, brief)`` text about a scene's glass, metal and coated paint; ``record`` is the
    run's."""
    pixels, total = record["pixels"], record["of_pixels"]
    brief = f"{pixels} of {total} pixels glint."
    full = [f"{pixels} of {total} pixels glint: brighter than a white matt surface facing the sun."]
    if pixels and record["saturated_pixels"] is not None:
        text = f"Of these, {record['saturated_pixels']} saturated the detector."
        full.append(text)
        brief += f" {text}"
    if pixels:
        full.append("In a pixel that glints the noise estimate can be up to three times too low.")
    coated = record.get("coated")
    if record.get("caustic_alpha") is not None:
        what = "glass, metal or coated paint" if coated else "glass or metal"
        full.append(
            "A glint that every sample missed does not show in the noise estimate. Sunlight "
            f"that {what} throws onto other surfaces is blurred (roughness "
            f"{record['caustic_alpha']:g})."
        )
    if coated:
        full.append(
            "Coated paint can still throw rare bright single pixels on nearby surfaces. Where "
            "it glints into a large pixel the noise estimate is unreliable: at 0.5 m pixels and "
            "64 samples, renders differed by 33 %."
        )
    if record.get("glass_by_diffuse"):
        full.append(
            "Glass throws rare bright single pixels on nearby surfaces; the noise estimate "
            "shows them only where one landed."
        )
    adjacency = record["adjacency"]
    if adjacency is not None and adjacency["largest_removed_share"] > 0:
        full.append(
            "The light from the surroundings leaves out what glints above that: up to "
            f"{adjacency['largest_removed_share']:.1%} of the image's mean reflected sunlight."
        )
        if adjacency["beyond_sum_pixels"]:
            full.append(
                f"That share is a lower bound: {adjacency['beyond_sum_pixels']} pixels are "
                f"brighter than the mean can sum ({MAX_TRANSFER_VALUE:g} per steradian)."
            )
    return " ".join(full), brief


def assumed_heights_note(scene: SceneSpec) -> str | None:
    """How many of the buildings of a scene built from a map have a height the map does not
    give, or ``None`` if none or the scene has no provenance."""
    if scene.provenance is None:
        return None
    entries = scene.provenance.objects
    buildings = [k for k, o in scene.objects.items() if o.semantic_class == "building"]
    assumed = sum(
        bool({"height", "level height"} & set(entries[k].assumed))
        for k in buildings
        if k in entries
    )
    if not assumed:
        return None
    return f"{assumed} of {len(buildings)} building heights are assumed."
