"""Atmosphere spec v0: the atmospheric state, independent of the radiative-transfer backend.

The ``model`` field selects how the atmosphere is described:

- ``none``: no atmosphere. Sunlight reaches the ground unattenuated and there is
  no sky light or path radiance. Used for analytic validation cases.
- ``standard_profile``: a 1D plane-parallel atmosphere built on one of the six
  standard profiles of Anderson et al. (1986), AFGL-TR-86-0110, with the aerosol
  load and gas columns optionally overridden.

Aerosol types (continental, maritime, urban, desert) name broad classes of
tropospheric aerosol. A backend gives each the optical properties of its
nearest model and says which in its warnings; no particular code's model (6S,
OPAC) is promised. Which backend turns this state into transmittance and
radiance tables is chosen elsewhere.
"""

import itertools
from collections.abc import Collection, Mapping
from types import MappingProxyType
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    SerializerFunctionWrapHandler,
    Tag,
    model_serializer,
    model_validator,
)

from orss.specs.base import FiniteFloat, Metadata, Problem, SchemaVersion, SpecModel, raise_problems
from orss.specs.codes import IssueCode
from orss.specs.hashing import NEW_FIELD, Added

__all__ = [
    "PRESET_OPTICS",
    "AerosolAlbedoAt",
    "AerosolAsymmetryAt",
    "AerosolOpticalDepthAt",
    "AerosolType",
    "AtmosphereModel",
    "AtmosphereSpec",
    "NoAtmosphere",
    "ProfileName",
    "StandardProfileAtmosphere",
]

ProfileName = Literal[
    "tropical",
    "midlatitude_summer",
    "midlatitude_winter",
    "subarctic_summer",
    "subarctic_winter",
    "us_standard_1976",
]
"""The six standard atmospheric profiles of Anderson et al. (1986)."""

AerosolType = Literal["continental", "maritime", "urban", "desert"]
"""Broad aerosol classes (see the module docstring)."""

#: Angstrom exponent, single-scattering albedo and asymmetry of each preset, at 550 nm, as
#: read by the WP-1.12 reviewer from Hess, Koepke and Schult 1998 (Bull. Amer. Meteor. Soc.
#: 79, 831) and Dubovik et al. 2002 (J. Atmos. Sci. 59, 590). Representative values, not the
#: 6S models; "urban" is strongly absorbing. Plausible ranges (exponent, albedo, asymmetry):
#: continental 1.1-1.8, 0.89-0.98, 0.63-0.71; maritime 0.05-0.8, 0.97-1.00, 0.72-0.78; urban
#: 1.2-1.9, 0.80-0.97, 0.60-0.70; desert 0-0.6, 0.92-0.98, 0.66-0.74.
PRESET_OPTICS: Mapping[str, tuple[float, float, float]] = MappingProxyType(
    {
        "continental": (1.4, 0.925, 0.70),
        "maritime": (0.3, 0.99, 0.76),
        "urban": (1.4, 0.82, 0.69),
        "desert": (0.2, 0.945, 0.70),
    }
)


class NoAtmosphere(SpecModel):
    """No atmosphere: unattenuated sun, no sky light, no path radiance."""

    type: Literal["none"] = Field(description="Selects no atmosphere (vacuum).")


_OPTICS = ("angstrom_exponent", "single_scattering_albedo", "asymmetry_parameter")


class AerosolOpticalDepthAt(SpecModel):
    """One measurement of the aerosol optical depth, as a sun photometer reports it."""

    wavelength_nm: FiniteFloat = Field(
        ge=250, le=2600, description="Wavelength of the measurement, nm."
    )
    aod: FiniteFloat = Field(
        ge=0,
        le=5,
        description="Aerosol optical depth of the vertical column above the surface at that "
        "wavelength, dimensionless.",
    )


class AerosolAlbedoAt(SpecModel):
    """The aerosol's single-scattering albedo at one wavelength, as an inversion reports it."""

    wavelength_nm: FiniteFloat = Field(ge=250, le=2600, description="Wavelength, nm.")
    value: FiniteFloat = Field(
        ge=0, le=1, description="Single-scattering albedo there, a fraction from 0 to 1."
    )


class AerosolAsymmetryAt(SpecModel):
    """The aerosol's asymmetry parameter at one wavelength, as an inversion reports it."""

    wavelength_nm: FiniteFloat = Field(ge=250, le=2600, description="Wavelength, nm.")
    value: FiniteFloat = Field(
        ge=-0.95, le=0.95, description="Asymmetry parameter g there, dimensionless."
    )


def _number_or_list(value: object) -> str:
    return "list" if isinstance(value, list | tuple) else "number"


#: One number for every wavelength, or values at several.
Albedo = Annotated[
    Annotated[FiniteFloat, Field(ge=0, le=1), Tag("number")]
    | Annotated[tuple[AerosolAlbedoAt, ...], Field(max_length=32), Tag("list")],
    Discriminator(_number_or_list),
]
Asymmetry = Annotated[
    Annotated[FiniteFloat, Field(ge=-0.95, le=0.95), Tag("number")]
    | Annotated[tuple[AerosolAsymmetryAt, ...], Field(max_length=32), Tag("list")],
    Discriminator(_number_or_list),
]

#: The optics that may be given per wavelength, with a value to write for one number.
_PER_WAVELENGTH = {"single_scattering_albedo": 0.93, "asymmetry_parameter": 0.68}


def _spectrum_problems(model: Mapping[str, Any]) -> list[Problem]:
    """The rules of an optic given per wavelength."""
    problems: list[Problem] = []
    for name, example in _PER_WAVELENGTH.items():
        points = model.get(name)
        if not isinstance(points, list | tuple):
            continue
        wavelengths = [p.get("wavelength_nm") for p in points if isinstance(p, Mapping)]
        numbers = [w for w in wavelengths if isinstance(w, int | float)]
        if len(points) < 2:
            message = (
                f"a list needs two or more {{wavelength_nm, value}}; for one value at every "
                f"wavelength write {name}: {example:g}"
            )
        elif any(a >= b for a, b in itertools.pairwise(numbers)):
            message = "wavelengths must increase from one entry to the next"
        else:
            continue
        problems.append(Problem((name,), IssueCode.OUT_OF_RANGE, message, None))
    return problems


def _aerosol_problems(model: Mapping[str, Any], written: Collection[str]) -> list[Problem]:
    """The rules of measured aerosol optics. ``written`` names the fields the document gives."""
    measured = model.get("aod_measured")
    given = [name for name in _OPTICS if model.get(name) is not None]
    if measured is None and not given:
        return []
    problems: list[Problem] = _spectrum_problems(model)

    def refuse(field: str, code: IssueCode, message: str) -> None:
        value = model.get(field)
        scalar = value if isinstance(value, str | int | float) else None
        problems.append(Problem((field,), code, message, scalar))

    points = measured if isinstance(measured, list | tuple) else []
    spectrum = len(points) >= 2
    if measured is not None:
        if "aod_550nm" in written:
            refuse(
                "aod_550nm",
                IssueCode.CONFLICTING_FIELDS,
                "give either aod_550nm or aod_measured, not both; remove one",
            )
        wavelengths = [p.get("wavelength_nm") for p in points if isinstance(p, Mapping)]
        numbers = [w for w in wavelengths if isinstance(w, int | float)]
        if any(a >= b for a, b in itertools.pairwise(numbers)):
            refuse(
                "aod_measured",
                IssueCode.OUT_OF_RANGE,
                "wavelengths must increase from one measurement to the next",
            )
        if spectrum and "angstrom_exponent" in given:
            refuse(
                "angstrom_exponent",
                IssueCode.CONFLICTING_FIELDS,
                "two or more measurements give the dependence on wavelength; remove "
                "angstrom_exponent",
            )
        if spectrum and any(isinstance(p, Mapping) and p.get("aod") == 0 for p in points):
            refuse(
                "aod_measured",
                IssueCode.OUT_OF_RANGE,
                "with two or more measurements every aod must be above 0 (their logarithms "
                "are interpolated); leave out the zero one",
            )
    needed = [name for name in _OPTICS if not (spectrum and name == "angstrom_exponent")]
    for name in needed:
        if model.get(name) is None:
            refuse(
                name,
                IssueCode.MISSING_DEPENDENCY,
                "is required with measured aerosol optics: give angstrom_exponent (or two or "
                "more aod_measured), single_scattering_albedo and asymmetry_parameter; no "
                "preset fills in the ones not measured",
            )
    if "aerosol_type" in written:
        preset = PRESET_OPTICS.get(str(model.get("aerosol_type")))
        differs = [
            f"{name} {value:g}"
            for name, value in zip(_OPTICS, preset or (), strict=False)
            if model.get(name) is not None and model.get(name) != value
        ]
        if preset and spectrum:
            differs.append("its own dependence on wavelength (aod_measured)")
        if differs:
            refuse(
                "aerosol_type",
                IssueCode.CONFLICTING_FIELDS,
                f"the {model.get('aerosol_type')} preset contradicts {', '.join(differs)} "
                "(its values: angstrom_exponent, single_scattering_albedo, "
                f"asymmetry_parameter = {', '.join(f'{v:g}' for v in preset or ())}); remove "
                "aerosol_type",
            )
    return problems


def _surface_problems(model: Mapping[str, Any]) -> list[Problem]:
    if (
        model.get("surface_pressure_hpa") is not None
        and model.get("surface_elevation_m") is not None
    ):
        return [
            Problem(
                ("surface_elevation_m",),
                IssueCode.CONFLICTING_FIELDS,
                "give either surface_pressure_hpa or surface_elevation_m, not both; remove one",
                model.get("surface_elevation_m"),
            )
        ]
    return []


class StandardProfileAtmosphere(SpecModel):
    """A plane-parallel atmosphere on a standard profile with optional overrides."""

    model_config = ConfigDict(
        json_schema_extra={"not": {"required": ["surface_pressure_hpa", "surface_elevation_m"]}}
    )

    type: Literal["standard_profile"] = Field(
        description="Selects a standard-profile plane-parallel atmosphere."
    )
    profile: ProfileName = Field(
        description="Standard atmosphere (Anderson et al. 1986). It sets the surface pressure "
        "where none is given. With a gas table it also sets the temperature and pressure of "
        "the gases against height, how water vapour and ozone are spread over height, and "
        "their columns when none are given. Carbon dioxide and other well-mixed gases have the "
        "same mole fraction in every profile, and the spread of molecular scattering over "
        "height follows the US Standard 1976 atmosphere."
    )
    aerosol_type: AerosolType = Field(
        default="continental",
        description="Aerosol class: continental, maritime, urban or desert. The backend "
        "chooses the optical properties and reports them.",
    )
    aod_550nm: FiniteFloat = Field(
        default=0.1,
        ge=0,
        le=5,
        description="Aerosol optical depth at 550 nm of the vertical column above the surface, "
        "dimensionless.",
    )
    aerosol_scale_height_m: FiniteFloat | None = Field(
        default=None,
        ge=100,
        le=20000,
        description="Height over which the aerosol falls to 1/e, in metres above the ground. "
        "It changes little for a sensor in space, but up to 14 % of the radiance at a sensor "
        "below about 3000 m when aod_550nm is above 0.3. Omitted, 2000 m is assumed.",
    )
    aod_measured: Annotated[
        tuple[AerosolOpticalDepthAt, ...] | None, Added(NEW_FIELD, neutral=None)
    ] = Field(
        default=None,
        min_length=1,
        max_length=32,
        description="Measured aerosol optical depth, instead of aod_550nm: at one wavelength "
        "(with angstrom_exponent) or at several, in increasing wavelength (AERONET reports 340 "
        "to 1640 nm). Between measurements the logarithm of the depth is linear in the "
        "logarithm of wavelength; outside them the depth continues from the nearest end with "
        "the Angstrom exponent fitted to all of them.",
    )
    angstrom_exponent: Annotated[FiniteFloat | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        ge=-0.5,
        le=3,
        description="Angstrom exponent alpha of the aerosol optical depth, tau proportional to "
        "wavelength^-alpha, dimensionless. Instead of the preset's; needs "
        "single_scattering_albedo and asymmetry_parameter too.",
    )
    single_scattering_albedo: Annotated[Albedo | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        description="Single-scattering albedo of the aerosol: one number for every wavelength, "
        "or a list of {wavelength_nm, value} as AERONET's inversions give it (440, 675, 870 "
        "and 1020 nm), linear in wavelength between them and held at the nearest one outside. "
        "Instead of the preset's; needs the other measured optics too.",
    )
    asymmetry_parameter: Annotated[Asymmetry | None, Added(NEW_FIELD, neutral=None)] = Field(
        default=None,
        description="Asymmetry parameter g of the aerosol (Henyey-Greenstein phase function): "
        "one number, or a list of {wavelength_nm, value}, taken as single_scattering_albedo "
        "is. Instead of the preset's; needs the other measured optics too. Above 0.85 a view "
        "over terrain or a wide field is refused.",
    )
    water_vapour_cm: FiniteFloat | None = Field(
        default=None,
        ge=0,
        le=10,
        description="Total column water vapour above the surface, as precipitable water in cm "
        "(equal to g cm^-2). Defaults to the profile's column above the surface, less over "
        "high ground (at sea level 4.11 tropical, 2.92 and 0.85 mid-latitude summer and "
        "winter, 2.08 and 0.42 subarctic summer and winter, 1.42 us_standard_1976).",
    )
    ozone_du: FiniteFloat | None = Field(
        default=None,
        ge=0,
        le=1000,
        description="Total column ozone above the surface in Dobson units. Defaults to the "
        "profile's column above the surface (at sea level 277 tropical, 332 and 377 "
        "mid-latitude summer and winter, 345 and 376 subarctic summer and winter, 344 "
        "us_standard_1976).",
    )
    surface_pressure_hpa: FiniteFloat | None = Field(
        default=None,
        ge=300,
        le=1100,
        description="Surface pressure in hPa. Give this or surface_elevation_m, not both.",
    )
    surface_elevation_m: FiniteFloat | None = Field(
        default=None,
        ge=-500,
        le=9000,
        description="Ground height above mean sea level in metres; the pressure there is the "
        "profile's. Give this or surface_pressure_hpa, not both. If neither is given it "
        "defaults to the scene origin's height when a scene is present, else to sea level.",
    )

    @model_validator(mode="after")
    def _check_together(self) -> Self:
        data = {
            name: value
            for name, value in BaseModel.model_dump(self, warnings=False).items()
            if value is not None
        }
        raise_problems([*_surface_problems(data), *_aerosol_problems(data, self.model_fields_set)])
        return self

    @property
    def measured_optics(self) -> bool:
        """Whether the aerosol optics are the document's own numbers, not a preset's."""
        return self.aod_measured is not None or any(
            getattr(self, name) is not None for name in _OPTICS
        )

    def effective_aod_550nm(self) -> float:
        """The aerosol optical depth at 550 nm that the document means: ``aod_550nm``, or what
        ``aod_measured`` gives there (:mod:`orss.atmosphere.aerosol`)."""
        if self.aod_measured is None:
            return self.aod_550nm
        if len(self.aod_measured) == 1:
            at = self.aod_measured[0]
            exponent = self.angstrom_exponent
            assert exponent is not None  # noqa: S101 - the validator requires it
            return float(at.aod * (550.0 / at.wavelength_nm) ** -exponent)
        from orss.atmosphere.aerosol import measured_optical_depth

        return float(
            measured_optical_depth(550.0, [(m.wavelength_nm, m.aod) for m in self.aod_measured])
        )

    @model_serializer(mode="wrap")
    def _leave_out_unused_presets(self, handler: SerializerFunctionWrapHandler):  # type: ignore[no-untyped-def]
        """With measured optics, the defaults they replace are not written, so that what is
        written reads again: there a written preset is a claim about the air."""
        data = handler(self)
        if self.measured_optics:
            unused = ["aerosol_type"] + (["aod_550nm"] if self.aod_measured is not None else [])
            for name in unused:
                if name not in self.model_fields_set:
                    data.pop(name, None)
        return data


AtmosphereModel = Annotated[NoAtmosphere | StandardProfileAtmosphere, Field(discriminator="type")]
"""The atmosphere description: ``none`` or ``standard_profile``."""


class AtmosphereSpec(SpecModel):
    """Atmosphere spec v0: the atmospheric state for a simulation."""

    kind: Literal["atmosphere"] = Field(description="Document kind; always 'atmosphere'.")
    schema_version: SchemaVersion = Field(description="Version of the atmosphere spec; 0.")
    metadata: Metadata = Field(default=Metadata(), description="Name, description and references.")
    model: AtmosphereModel = Field(description="The atmosphere model and its parameters.")

    @classmethod
    def raw_problems(cls, data: Mapping[str, Any], limit: int = 1000) -> list[Problem]:
        """Surface pressure and elevation given together, in raw data."""
        del limit
        model = data.get("model")
        if not isinstance(model, Mapping):
            return []
        return [
            Problem(("model", *p.path), p.code, p.message, p.value)
            for p in (*_surface_problems(model), *_aerosol_problems(model, set(model)))
        ]
