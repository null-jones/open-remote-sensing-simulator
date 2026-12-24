"""What is in the water, for an interface that lets a person choose it (WP-8.5b).

The seven presets with a colour each, the four amounts that may be adjusted, and the one line on
how far down you can see. All of it follows from the scene document's ``water.preset``,
``salinity`` and ``content``; nothing is written here.

**The colour of a kind** is that of endlessly deep water seen straight down under a sun 30
degrees from the zenith: with ``Rrs`` the water-leaving radiance over the irradiance on the
surface (sr^-1, :func:`~orss.render.water_clarity.diffuse_attenuation`), the reflectance
``pi Rrs`` is turned to sRGB (:mod:`orss.services.scene3d.colour`). Water returns a few percent
of the light, too dark to tell apart in a small square, so all seven are brightened by one
factor, :data:`SWATCH_GAIN`, in linear light: their hues and their order in brightness stay. No
surface reflection is in it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from functools import cache
from typing import Any

import numpy as np
from pydantic import BaseModel, ValidationError

from orss.render.fresnel import fresnel_reflectance
from orss.render.water_clarity import SECCHI_LIMIT_M
from orss.render.water_column import WaterOptics
from orss.render.water_document import constituents, document_optics
from orss.render.water_solver import SolverSettings, underwater_fields
from orss.scene.spec.water import WaterBody, WaterContent, WaterPreset
from orss.services.run.water import document_clarity, secchi_text
from orss.services.scene3d.colour import linear_to_srgb, reflectance_to_linear_rgb
from orss.specs.issues import issues_from_validation_error

__all__ = [
    "PRESET_NAMES",
    "SWATCH_GAIN",
    "SWATCH_SUN_ZENITH_DEG",
    "WaterAmount",
    "WaterDescription",
    "WaterKind",
    "WaterKinds",
    "WaterProblem",
    "describe_water",
    "water_kinds",
    "water_reflectance",
]

PRESET_NAMES: dict[WaterPreset, str] = {
    "pure_water": "Pure water",
    "clear_sea": "Clear sea",
    "coastal": "Coastal",
    "river_mouth": "River mouth",
    "green_lake": "Green lake",
    "cyanobacteria_bloom": "Bloom",
    "bog_lake": "Bog lake",
}
SWATCH_SUN_ZENITH_DEG = 30.0
SWATCH_GAIN = 6.0
"""Linear brightening of every swatch, so that the darkest waters can still be told apart."""

_SWATCH_NM = np.arange(400.0, 701.0, 10.0)
#: deep: a bottom here is not seen in any water, m
_DEEP_M = 300.0
#: coarse: the radiance straight up does not need azimuth
_SETTINGS = SolverSettings(nodes=8, modes=1, thin_tau=1e-6)

#: ``(key, label, unit, step)`` of the amounts; the key is the path in ``water.content``
_AMOUNTS = (
    ("minerals_mg_l", "Sediment", "mg/L", 0.5),
    ("chlorophyll_mg_m3", "Algae", "mg/m³", 0.5),
    ("cyanobacteria.chlorophyll_mg_m3", "Cyanobacteria", "mg/m³", 5.0),
    ("dissolved_440_per_m", "Brown matter", "1/m", 0.05),
)


class WaterKind(BaseModel):
    """One preset, as a choice."""

    preset: WaterPreset
    name: str
    """A plain name."""
    colour: str
    """``#rrggbb`` of deep water of this kind (see the module)."""


class WaterKinds(BaseModel):
    kinds: tuple[WaterKind, ...]


class WaterAmount(BaseModel):
    """One of the amounts in the water that a person may adjust."""

    key: str
    """Where it is in ``water.content``, with a dot for a nested field."""
    label: str
    unit: str
    value: float
    preset_value: float
    """What the preset has."""
    minimum: float
    maximum: float
    step: float


class WaterProblem(BaseModel):
    key: str
    """The :attr:`WaterAmount.key` it is about, or the path in ``water`` otherwise."""
    message: str


class WaterDescription(BaseModel):
    """What a choice of water means. With ``problems``, the choice is not valid and the other
    fields are those of the preset alone."""

    preset: WaterPreset
    title: str
    """The preset's name, with ", adjusted" where the content or salinity differs from it."""
    adjusted: bool
    seeing: str
    """One short line on how far down you can see: the Secchi depth."""
    secchi_m: float
    """The Secchi depth, m; 50 stands for that or more."""
    sun_zenith_deg: float
    """The sun the Secchi depth is for."""
    amounts: tuple[WaterAmount, ...]
    problems: tuple[WaterProblem, ...] = ()


def water_reflectance(optics: WaterOptics, wavelength_nm: np.ndarray) -> np.ndarray:
    """``pi Rrs`` (fraction) of endlessly deep water seen straight down, sun
    :data:`SWATCH_SUN_ZENITH_DEG` from the zenith, at ``wavelength_nm`` (nm, 350 to 4000; the
    water must scatter). ``Rrs = (1 - F) / n^2 Lu / cos(sun)``."""
    wavelength = np.asarray(wavelength_nm, np.float64)
    _, _, lu = underwater_fields(
        optics, wavelength, SWATCH_SUN_ZENITH_DEG, 0.0, _DEEP_M, 0.0, _SETTINGS
    )
    _, n, k = optics.evaluate(wavelength)
    above = (1.0 - fresnel_reflectance(1.0, n, k)) / n**2
    out: np.ndarray = math.pi * above * lu / math.cos(math.radians(SWATCH_SUN_ZENITH_DEG))
    return out


def _body(preset: WaterPreset, **given: Any) -> WaterBody:
    return WaterBody.model_validate({"preset": preset, "bottom": {"depth": 1.0}, **given})


@cache
def _colour(preset: WaterPreset) -> str:
    reflectance = water_reflectance(document_optics(_body(preset)), _SWATCH_NM)
    rgb = reflectance_to_linear_rgb(_SWATCH_NM, reflectance)
    assert rgb is not None  # noqa: S101 - _SWATCH_NM covers the visible
    r, g, b = np.round(linear_to_srgb(np.clip(rgb * SWATCH_GAIN, 0, 1)) * 255).astype(int)
    return f"#{r:02x}{g:02x}{b:02x}"


def water_kinds() -> WaterKinds:
    """The presets, in the order they are offered, each with its plain name and colour. The
    colours take about a second the first time and are kept."""
    return WaterKinds(
        kinds=tuple(
            WaterKind(preset=p, name=name, colour=_colour(p)) for p, name in PRESET_NAMES.items()
        )
    )


def _value(water: WaterBody, key: str) -> float:
    found = constituents(water)
    if key == "cyanobacteria.chlorophyll_mg_m3":
        return found.cyanobacteria_chlorophyll_mg_m3
    return float(getattr(found, key))


def _maximum(key: str) -> float:
    """The upper limit of a field of :class:`WaterContent`, from its own schema."""
    schema = WaterContent.model_json_schema()
    *outer, name = key.split(".")
    for part in outer:
        schema = schema["$defs"][part.capitalize()]
    return float(schema["properties"][name]["maximum"])


def describe_water(
    preset: WaterPreset = "pure_water",
    salinity: str | None = None,
    content: Mapping[str, Any] | None = None,
    sun_zenith_deg: float | None = None,
) -> WaterDescription:
    """What the water of ``preset``, ``salinity`` and ``content`` is, as a scene document's
    ``water`` says it (what is left out comes from the preset).

    Args:
        sun_zenith_deg: the run's sun, degrees from the zenith, for the Secchi depth; 30 if None.

    A choice that the document would refuse comes back with :attr:`WaterDescription.problems`,
    the messages of the document's own validation.

    Raises:
        pydantic.ValidationError: ``preset`` itself is not one.
    """
    base = _body(preset)
    problems: tuple[WaterProblem, ...] = ()
    given = {"salinity": salinity, "content": None if content is None else dict(content)}
    try:
        water = _body(preset, **{k: v for k, v in given.items() if v is not None})
    except ValidationError as error:
        water = base
        problems = tuple(
            WaterProblem(
                key=issue.path.removeprefix("/content/").strip("/").replace("/", "."),
                message=issue.message,
            )
            for issue in issues_from_validation_error(error, WaterBody, "scene")
        )
    adjusted = (constituents(water), water.salinity) != (constituents(base), base.salinity)
    clarity = document_clarity(water, sun_zenith_deg)
    deep = clarity.secchi_m >= SECCHI_LIMIT_M
    depth = f"{SECCHI_LIMIT_M:.0f}+" if deep else secchi_text(clarity.secchi_m)
    name = PRESET_NAMES[water.preset]
    return WaterDescription(
        preset=water.preset,
        title=f"{name}, adjusted" if adjusted else name,
        adjusted=adjusted,
        seeing=f"Visibility {depth} m",
        secchi_m=min(clarity.secchi_m, SECCHI_LIMIT_M),
        sun_zenith_deg=clarity.sun_zenith_deg,
        amounts=tuple(
            WaterAmount(
                key=key,
                label=label,
                unit=unit,
                value=_value(water, key),
                preset_value=_value(base, key),
                minimum=0.0,
                maximum=_maximum(key),
                step=step,
            )
            for key, label, unit, step in _AMOUNTS
        ),
        problems=problems,
    )
