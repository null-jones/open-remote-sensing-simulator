"""Atmosphere spec v0: the atmospheric state, independent of the radiative-transfer backend.

The ``model`` field selects how the atmosphere is described:

- ``none``: no atmosphere. Sunlight reaches the ground unattenuated and there is
  no sky light or path radiance. Used for analytic validation cases.
- ``standard_profile``: a 1D plane-parallel atmosphere built on one of the six
  standard profiles of Anderson et al. (1986), AFGL-TR-86-0110, with the aerosol
  load and gas columns optionally overridden.

Aerosol types name the 6S tropospheric aerosol models: continental, maritime and
urban are mixtures of the dust-like, water-soluble, oceanic and soot components
of the WMO/IAMAP Radiation Commission (WCP-55, 1983; microphysics as in WCP-112,
1986), and desert is the background desert model of Shettle (1984); see the 6S
User Guide Version 2 (July 1997), Appendix III, subroutine AEROSO, pp. 88-91.
Each backend maps these names to its nearest model. Which backend turns this
state into transmittance and radiance tables is chosen elsewhere.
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
"""The 6S aerosol models of the same names (see the module docstring)."""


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
        description="Standard profile (Anderson et al. 1986) for temperature, pressure and gas "
        "concentrations. Carbon dioxide and other well-mixed gases take the profile's values in v0."
    )
    aerosol_type: AerosolType = Field(
        default="continental",
        description="Aerosol model: the 6S continental, maritime, urban or desert model.",
    )
    aod_550nm: FiniteFloat = Field(
        default=0.1,
        ge=0,
        le=5,
        description="Aerosol optical depth at 550 nm of the vertical column above the surface, "
        "dimensionless.",
    )
    aerosol_scale_height_m: FiniteFloat = Field(
        default=2000.0,
        ge=100,
        le=20000,
        description="Height over which the aerosol falls to 1/e, in metres above the ground. "
        "It changes little for a sensor in space, but up to 14 % of the radiance at a sensor "
        "below about 3000 m when aod_550nm is above 0.3.",
    )
    water_vapour_cm: FiniteFloat | None = Field(
        default=None,
        ge=0,
        le=10,
        description="Total column water vapour above the surface, as precipitable water in cm "
        "(equal to g cm^-2). Defaults to the profile's column above the surface.",
    )
    ozone_du: FiniteFloat | None = Field(
        default=None,
        ge=0,
        le=1000,
        description="Total column ozone above the surface in Dobson units. Defaults to the "
        "profile's column.",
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
        "profile. Give this or surface_pressure_hpa, not both. If neither is given it defaults to "
        "the scene origin's height when a scene is present, else to sea level.",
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
