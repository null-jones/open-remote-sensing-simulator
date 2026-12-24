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

from collections.abc import Mapping
from typing import Annotated, Any, Literal, Self

from pydantic import ConfigDict, Field, model_validator

from orss.specs.base import FiniteFloat, Metadata, Problem, SchemaVersion, SpecModel, raise_problems
from orss.specs.codes import IssueCode

__all__ = [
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


class NoAtmosphere(SpecModel):
    """No atmosphere: unattenuated sun, no sky light, no path radiance."""

    type: Literal["none"] = Field(description="Selects no atmosphere (vacuum).")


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
        description="Standard atmosphere (Anderson et al. 1986). With a gas table it sets the "
        "temperature and pressure of the gases against height, how water vapour and ozone are "
        "spread over height, and their columns when none are given; without one it changes "
        "nothing. Carbon dioxide and other well-mixed gases are the same for every profile, "
        "and surface pressure and molecular scattering follow the US Standard 1976 atmosphere."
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
    water_vapour_cm: FiniteFloat | None = Field(
        default=None,
        ge=0,
        le=10,
        description="Total column water vapour above the surface, as precipitable water in cm "
        "(equal to g cm^-2). Defaults to the profile's column above the surface (at sea level "
        "4.11 tropical, 2.92 and 0.85 mid-latitude summer and winter, 2.08 and 0.42 subarctic "
        "summer and winter; 1.42 us_standard_1976 at any height).",
    )
    ozone_du: FiniteFloat | None = Field(
        default=None,
        ge=0,
        le=1000,
        description="Total column ozone above the surface in Dobson units. Defaults to the "
        "profile's column (at sea level 277 tropical, 332 and 377 mid-latitude summer and "
        "winter, 345 and 376 subarctic summer and winter; 344 us_standard_1976 at any height).",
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
        description="Ground height above mean sea level in metres; the pressure follows from the "
        "US Standard 1976 atmosphere, whatever the profile. Give this or surface_pressure_hpa, "
        "not both. If neither is given it defaults to the scene origin's height when a scene is "
        "present, else to sea level.",
    )

    @model_validator(mode="after")
    def _check_surface(self) -> Self:
        raise_problems(_surface_problems(self.model_dump()))
        return self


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
            for p in _surface_problems(model)
        ]
