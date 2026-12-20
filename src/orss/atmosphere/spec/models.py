"""Atmosphere spec v0: the atmospheric state, independent of the radiative-transfer backend.

The ``model`` field selects how the atmosphere is described:

- ``none``: no atmosphere. Sunlight reaches the ground unattenuated and there is
  no sky light or path radiance. Used for analytic validation cases.
- ``standard_profile``: a 1D plane-parallel atmosphere built on a standard
  AFGL-style profile (Anderson et al. 1986, AFGL-TR-86-0110), with the
  aerosol load and gas columns optionally overridden.

Which backend turns this state into transmittance and radiance tables is chosen
elsewhere; each backend maps the aerosol type to its own nearest model.
"""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from orss.services.specs.base import (
    FiniteFloat,
    Metadata,
    Problem,
    SchemaVersion0,
    SpecModel,
    raise_problems,
)
from orss.services.specs.codes import IssueCode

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
"""Broad aerosol types; each backend maps them to its nearest aerosol model."""


class NoAtmosphere(SpecModel):
    """No atmosphere: unattenuated sun, no sky light, no path radiance."""

    type: Literal["none"] = Field(description="Selects no atmosphere (vacuum).")


class StandardProfileAtmosphere(SpecModel):
    """A plane-parallel atmosphere on a standard profile with optional overrides."""

    type: Literal["standard_profile"] = Field(
        description="Selects a standard-profile plane-parallel atmosphere."
    )
    profile: ProfileName = Field(
        description="Standard profile for temperature, pressure and gas concentrations."
    )
    aerosol_type: AerosolType = Field(
        default="continental", description="Aerosol type (size distribution and composition)."
    )
    aod_550nm: FiniteFloat = Field(
        default=0.1,
        ge=0,
        le=5,
        description="Aerosol optical depth at 550 nm, vertical column, dimensionless.",
    )
    water_vapour_cm: FiniteFloat | None = Field(
        default=None,
        ge=0,
        le=10,
        description="Total column water vapour as precipitable water in cm (equal to g cm^-2). "
        "Defaults to the profile's value.",
    )
    ozone_du: FiniteFloat | None = Field(
        default=None,
        ge=0,
        le=1000,
        description="Total column ozone in Dobson units. Defaults to the profile's value.",
    )
    surface_pressure_hpa: FiniteFloat | None = Field(
        default=None,
        ge=300,
        le=1100,
        description="Surface pressure in hPa. Give this or surface_elevation_m, not both. If "
        "neither is given, the surface is at sea level on the profile.",
    )
    surface_elevation_m: FiniteFloat | None = Field(
        default=None,
        ge=-500,
        le=9000,
        description="Surface elevation above mean sea level in metres; the pressure follows from "
        "the profile. Give this or surface_pressure_hpa, not both.",
    )

    @model_validator(mode="after")
    def _check_surface(self) -> Self:
        if self.surface_pressure_hpa is not None and self.surface_elevation_m is not None:
            raise_problems(
                [
                    Problem(
                        ("surface_elevation_m",),
                        IssueCode.CONFLICTING_FIELDS,
                        "give either surface_pressure_hpa or surface_elevation_m, not both; "
                        "remove one of them",
                        self.surface_elevation_m,
                    )
                ]
            )
        return self


AtmosphereModel = Annotated[NoAtmosphere | StandardProfileAtmosphere, Field(discriminator="type")]
"""The atmosphere description: ``none`` or ``standard_profile``."""


class AtmosphereSpec(SpecModel):
    """Atmosphere spec v0: the atmospheric state for a simulation."""

    kind: Literal["atmosphere"] = Field(description="Document kind; always 'atmosphere'.")
    schema_version: SchemaVersion0 = Field(description="Version of the atmosphere spec; 0.")
    metadata: Metadata = Field(default=Metadata(), description="Name, description and references.")
    model: AtmosphereModel = Field(description="The atmosphere model and its parameters.")
