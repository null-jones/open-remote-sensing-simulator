"""Run spec v0: which scene, sensor and atmosphere to simulate, and how.

A run references its other documents by relative path (resolved against the run
document's directory) or, for sensors and atmospheres, by preset id. The checks
that need the referenced documents live in :mod:`orss.services.specs.crosscheck`.

Spectral sampling follows ADR-0001 (docs/development/adr/0001-render-decomposition.md):
the renderer computes scene transfer (``K_dir``, ``K_sky``) on a coarse
*transfer grid* (``transfer_step_nm``), and the at-sensor signal is assembled
and integrated against the band responses on the finer *spectral grid*
(``spectral_grid``), onto which transfer is interpolated. The atmosphere backend
forms its two-way gas terms at its own resolution before they are sampled there.
"""

import difflib
from collections.abc import Mapping
from typing import Annotated, Any, Literal, Self, get_args

from pydantic import (
    AllowInfNan,
    BeforeValidator,
    ConfigDict,
    Field,
    Strict,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from orss.scene.spec.models import SpectrumSource
from orss.services.specs.acquisition import Acquisition
from orss.services.specs.preset_catalog import PresetKind, list_presets
from orss.specs.base import (
    MIN_GRID_STEP_NM,
    Metadata,
    Problem,
    RelativePath,
    SchemaVersion,
    SpecModel,
    StrictInt,
    check_id,
    custom_error,
    duplicate_problems,
    name_listing,
    raise_problems,
    range_problems,
    safe_count,
)
from orss.specs.codes import IssueCode
from orss.specs.hashing import NEW_FIELD, Added

__all__ = [
    "MAX_GRID_POINTS",
    "MAX_SEED",
    "OUTPUT_NAMES",
    "AtmosphereRef",
    "OutputName",
    "RegularGrid",
    "RunSpec",
    "SceneRef",
    "SensorRef",
    "Surroundings",
]

MAX_GRID_POINTS = 100_000
"""Most wavelengths a run's spectral grid may have."""
MAX_SEED = 2**63 - 1
"""Largest seed (fits a signed 64-bit integer)."""

GridNm = Annotated[float, Strict(), AllowInfNan(False), Field(ge=100, le=100_000)]
StepNm = Annotated[float, Strict(), AllowInfNan(False), Field(ge=MIN_GRID_STEP_NM, le=1000)]

OutputName = Literal[
    "radiance",
    "dn",
    "toa_reflectance",
    "surface_reflectance",
    "material_id",
    "class_mask",
    "instance_mask",
    "instance_id",
    "abundance",
    "shadow_fraction",
    "height",
    "water_depth",
    "water_depth_below",
    "view_zenith_deg",
    "view_azimuth_deg",
    "sun_zenith_deg",
    "sun_azimuth_deg",
    "slant_range_m",
    "gsd_across_m",
    "gsd_along_m",
]
"""Products a run can write. ``instance_id`` is the layer ``instance_mask`` also names."""

OUTPUT_NAMES: tuple[str, ...] = get_args(OutputName)


def _integer(value: object) -> object:
    """Refuse what only compares equal to an allowed integer (``true``, ``4.0``)."""
    if type(value) is not int:
        raise ValueError(f"must be a whole number, one of 1, 2, 4, 8 and 16: {value!r}")
    return value


class SceneRef(SpecModel):
    """Where to find the scene document."""

    path: RelativePath = Field(
        description="Relative POSIX path to the scene document, resolved against the run "
        "document's directory."
    )


def _check_preset(kind: PresetKind, value: str) -> str:
    available = list_presets(kind)
    listing = name_listing(available)
    try:
        check_id(value)
    except PydanticCustomError as exc:
        raise custom_error(
            IssueCode.INVALID_ID, f"{exc.message()}; {kind} presets are {listing}"
        ) from None
    if value not in available:
        match = difflib.get_close_matches(value[:64], available, n=1)
        hint = f"; did you mean {match[0]!r}?" if match else ""
        raise custom_error(
            IssueCode.REFERENCE_NOT_FOUND,
            f"there is no {kind} preset {value[:80]!r}; {kind} presets are {listing}{hint}",
        )
    return value


class _DocumentRef(SpecModel):
    """A file or a preset, exactly one."""

    model_config = ConfigDict(
        json_schema_extra={"oneOf": [{"required": ["path"]}, {"required": ["preset"]}]}
    )

    path: RelativePath | None = Field(
        default=None,
        description="Relative POSIX path to the document, resolved against the run document's "
        "directory. Give this or preset.",
    )
    preset: Annotated[str, Strict()] | None = Field(
        default=None, description="Id of a preset shipped with ORSS. Give this or path."
    )

    @model_validator(mode="after")
    def _exactly_one(self) -> Self:
        if self.path is None and self.preset is None:
            raise_problems(
                [
                    Problem(
                        (),
                        IssueCode.REQUIRED,
                        "must give either 'path' (a document file) or 'preset' (a preset id)",
                    )
                ]
            )
        if self.path is not None and self.preset is not None:
            raise_problems(
                [
                    Problem(
                        ("preset",),
                        IssueCode.CONFLICTING_FIELDS,
                        "give either 'path' or 'preset', not both; remove one of them",
                        self.preset,
                    )
                ]
            )
        return self


class SensorRef(_DocumentRef):
    """Where to find the sensor document: a file or a sensor preset, exactly one."""

    @field_validator("preset")
    @classmethod
    def _known(cls, value: str | None) -> str | None:
        return None if value is None else _check_preset("sensor", value)


class AtmosphereRef(_DocumentRef):
    """Where to find the atmosphere document: a file or an atmosphere preset, exactly one."""

    @field_validator("preset")
    @classmethod
    def _known(cls, value: str | None) -> str | None:
        return None if value is None else _check_preset("atmosphere", value)


def _number_means_constant(value: object) -> object:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return {"type": "constant", "value": value}
    return value


class Surroundings(SpecModel):
    """The ground around the imaged area, which lights the image and scatters light into it."""

    reflectance: Annotated[SpectrumSource, BeforeValidator(_number_means_constant)] = Field(
        description="Albedo spectrum of the surroundings, taken as flat, open and Lambertian; "
        "the forms of a scene material. A plain number means a constant."
    )
    name: Annotated[str, Strict(), Field(min_length=1, max_length=100)] | None = Field(
        default=None, description="What they are, for provenance (for example 'dry grass')."
    )


class RegularGrid(SpecModel):
    """Evenly spaced wavelengths from ``start_nm`` to ``stop_nm`` inclusive."""

    type: Literal["regular"] = Field(
        default="regular", description="Grid type. Only 'regular' exists in v0."
    )
    start_nm: GridNm = Field(description="First wavelength in nm.")
    stop_nm: GridNm = Field(
        description="Last wavelength in nm; start_nm plus a whole number of steps."
    )
    step_nm: StepNm = Field(description="Spacing in nm, at least 0.001.")

    def count(self) -> int:
        """Number of wavelengths in the grid."""
        return safe_count((self.stop_nm - self.start_nm) / self.step_nm + 0.5, MAX_GRID_POINTS) + 1

    def wavelengths_nm(self) -> tuple[float, ...]:
        """The grid's wavelengths, each ``start_nm + k * step_nm`` rounded to 1e-9 nm."""
        return tuple(round(self.start_nm + k * self.step_nm, 9) for k in range(self.count()))

    @model_validator(mode="after")
    def _check_grid(self) -> Self:
        raise_problems(
            range_problems(
                self.start_nm, self.stop_nm, self.step_nm, MAX_GRID_POINTS, "wavelengths"
            )
        )
        return self


def run_problems(data: Mapping[str, Any]) -> list[Problem]:
    """Duplicate outputs and a transfer step finer than the grid step, in raw run data."""
    problems: list[Problem] = []
    outputs = data.get("outputs")
    if isinstance(outputs, list | tuple):
        problems += duplicate_problems(
            ((("outputs", i), o) for i, o in enumerate(outputs) if isinstance(o, str)),
            what="output",
            code=IssueCode.DUPLICATE_VALUE,
        )
    grid = data.get("spectral_grid")
    transfer = data.get("transfer_step_nm", 5.0)
    step = grid.get("step_nm") if isinstance(grid, Mapping) else None
    if isinstance(step, int | float) and isinstance(transfer, int | float) and transfer < step:
        problems.append(
            Problem(
                ("transfer_step_nm",),
                IssueCode.INVALID_RANGE,
                f"must be at least the spectral grid's step_nm ({step!r} nm): transfer is "
                f"interpolated onto that grid, not the reverse; got {transfer!r} nm",
                transfer,
            )
        )
    return problems


class RunSpec(SpecModel):
    """Run spec v0: one simulation of a scene by a sensor through an atmosphere."""

    kind: Literal["run"] = Field(description="Document kind; always 'run'.")
    schema_version: SchemaVersion = Field(description="Version of the run spec; 0.")
    metadata: Metadata = Field(default=Metadata(), description="Name, description and references.")
    scene: SceneRef = Field(description="The scene document.")
    sensor: SensorRef = Field(description="The sensor document or preset.")
    atmosphere: AtmosphereRef = Field(description="The atmosphere document or preset.")
    acquisition: Acquisition | None = Field(
        default=None,
        description="Time or sun angles, place, view angles, sensor altitude and scene-centre "
        "offset for this run; overrides what the scene and sensor say.",
    )
    spectral_grid: RegularGrid | None = Field(
        default=None,
        description="Wavelengths on which the at-sensor signal is assembled and integrated "
        "against the band responses (ADR-0001). If omitted it is derived from the sensor: from "
        "the lowest to the highest band support (response 2^-9), step min(1 nm, narrowest "
        "FWHM / 3).",
    )
    transfer_step_nm: Annotated[float, Strict(), AllowInfNan(False)] = Field(
        default=5.0,
        ge=0.001,
        le=100,
        description="Step of the transfer grid on which the renderer computes scene transfer "
        "(K_dir, K_sky; ADR-0001), in nm; at least the spectral grid's step. Transfer is as smooth "
        "as the material spectra, so a coarse step suffices.",
    )
    samples_per_pixel: StrictInt = Field(
        default=64, ge=1, le=65_536, description="Monte Carlo samples per pixel."
    )
    shadow_splits: Annotated[
        Literal[1, 2, 4, 8, 16], BeforeValidator(_integer), Added(NEW_FIELD, neutral=1)
    ] = Field(
        default=4,
        description="How many times a camera hit that gets no direct sun is followed, each with "
        "its share of the weight: less noise in shadow for more rays there; sunlit pixels are "
        "unchanged. 1 turns it off.",
    )
    strict_spectra: Annotated[bool, Strict(), Added(NEW_FIELD, neutral=False)] = Field(
        default=False,
        description="Refuse a library spectrum that is not measured over every wavelength the "
        "run needs. By default a gap of up to 50 nm, or an end of up to 100 nm (green "
        "vegetation) or 75 nm (everything else), is estimated, listed in the provenance "
        "('gap_fills') and noted (a short-wave end: up to 25 nm; never across the guarded "
        "absorption features); surface_reflectance then holds estimated values in the "
        "affected bands.",
    )
    seed: StrictInt = Field(
        ge=0,
        le=MAX_SEED,
        description="Seed for every random choice in the run; the same seed reproduces the run.",
    )
    noise_estimate: Annotated[bool, Strict()] = Field(
        default=True,
        description="Write an estimate of each pixel's sampling noise as truth layers "
        "('radiance_noise_560nm' and '..._840nm', or the sensor's nearest wavelengths). Needs at "
        "least 4 samples per pixel. The image is the same with or without it.",
    )
    noise_independent: Annotated[bool, Strict(), Added(NEW_FIELD, neutral=False)] = Field(
        default=False,
        description="Draw each of the noise estimate's four groups of samples as its own set, so "
        "that the noise layers are measured and not the usual estimate. The image is a little "
        "noisier, because the samples of different groups are not stratified together.",
    )
    surroundings: Surroundings | None = Field(
        default=None,
        description="Surroundings for the adjacency and coupling terms; if omitted, the image's "
        "own mean is used (with a warning when the image is small).",
    )
    outputs: tuple[OutputName, ...] = Field(
        default=("radiance",),
        min_length=1,
        max_length=64,
        json_schema_extra={"uniqueItems": True},
        description="Products to write, each at most once. 'dn' needs the sensor's "
        "optics.aperture_diameter_mm. Truth layers: 'abundance' (per-material fraction of each "
        "pixel), 'shadow_fraction' (over water: of its surface, not the bottom), "
        "'height' (m), 'water_depth' and 'water_depth_below' (m, scenes with water), "
        "'instance_id', 'material_id', 'class_mask'. "
        "Per-pixel geometry on a spherical Earth: 'view_zenith_deg', 'view_azimuth_deg', "
        "'sun_zenith_deg', 'sun_azimuth_deg', 'slant_range_m', 'gsd_across_m', 'gsd_along_m'.",
    )

    @model_validator(mode="after")
    def _check(self) -> Self:
        raise_problems(run_problems(self.model_dump()))
        return self

    def spec_warnings(self) -> list[Problem]:
        """Acquisition angles beyond the plane-parallel range."""
        return [] if self.acquisition is None else self.acquisition.spec_warning_problems()

    @classmethod
    def raw_problems(cls, data: Mapping[str, Any], limit: int = 1000) -> list[Problem]:
        """Duplicate outputs and transfer-step problems in raw data."""
        return run_problems(data)[: limit + 1]
