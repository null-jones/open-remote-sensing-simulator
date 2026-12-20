"""Run spec v0: which scene, sensor and atmosphere to simulate, and how.

A run references its other documents by relative path (resolved against the run
document's directory) or, for sensors and atmospheres, by preset id. The checks
that need the referenced documents live in :mod:`orss.services.specs.crosscheck`.
"""

import math
from typing import Annotated, Literal, Self, get_args

from pydantic import AllowInfNan, Field, Strict, model_validator

from orss.services.specs.base import (
    Id,
    Metadata,
    Problem,
    RelativePath,
    SchemaVersion0,
    SpecModel,
    StrictInt,
    duplicate_problems,
    raise_problems,
)
from orss.services.specs.codes import IssueCode

__all__ = [
    "MAX_GRID_POINTS",
    "MAX_SEED",
    "OUTPUT_NAMES",
    "DocumentRef",
    "OutputName",
    "RegularGrid",
    "RunSpec",
    "SceneRef",
]

MAX_GRID_POINTS = 100_000
"""Most wavelengths a run's spectral grid may have."""
MAX_SEED = 2**63 - 1
"""Largest seed (fits a signed 64-bit integer)."""
GRID_DIVISIBILITY_TOLERANCE = 1e-6
"""How close (in steps) ``(stop - start) / step`` must be to a whole number."""

GridNm = Annotated[float, Strict(), AllowInfNan(False), Field(ge=100, le=100_000)]

OutputName = Literal[
    "radiance",
    "dn",
    "toa_reflectance",
    "surface_reflectance",
    "material_id",
    "class_mask",
    "instance_mask",
]
"""Products a run can write."""

OUTPUT_NAMES: tuple[str, ...] = get_args(OutputName)


class SceneRef(SpecModel):
    """Where to find the scene document."""

    path: RelativePath = Field(
        description="Relative POSIX path to the scene document, resolved against the run "
        "document's directory."
    )


class DocumentRef(SpecModel):
    """Where to find a sensor or atmosphere document: a file or a preset, exactly one."""

    path: RelativePath | None = Field(
        default=None,
        description="Relative POSIX path to the document, resolved against the run document's "
        "directory. Give this or preset.",
    )
    preset: Id | None = Field(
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


class RegularGrid(SpecModel):
    """Evenly spaced simulation wavelengths from ``start_nm`` to ``stop_nm`` inclusive."""

    type: Literal["regular"] = Field(description="Selects an evenly spaced grid.")
    start_nm: GridNm = Field(description="First wavelength in nm.")
    stop_nm: GridNm = Field(description="Last wavelength in nm; > start_nm.")
    step_nm: Annotated[float, Strict(), AllowInfNan(False)] = Field(
        gt=0,
        le=1000,
        description="Spacing in nm, > 0; (stop_nm - start_nm) must be a whole number of steps.",
    )

    def count(self) -> int:
        """Number of wavelengths in the grid."""
        return round((self.stop_nm - self.start_nm) / self.step_nm) + 1

    def wavelengths_nm(self) -> tuple[float, ...]:
        """The grid's wavelengths, each ``start_nm + k * step_nm`` rounded to 1e-9 nm."""
        return tuple(round(self.start_nm + k * self.step_nm, 9) for k in range(self.count()))

    @model_validator(mode="after")
    def _check_grid(self) -> Self:
        if not self.start_nm < self.stop_nm:
            raise_problems(
                [
                    Problem(
                        ("stop_nm",),
                        IssueCode.INVALID_RANGE,
                        f"must be greater than start_nm ({self.start_nm!r} nm); got "
                        f"{self.stop_nm!r} nm",
                        self.stop_nm,
                    )
                ]
            )
        steps = (self.stop_nm - self.start_nm) / self.step_nm
        if steps + 1 > MAX_GRID_POINTS:
            raise_problems(
                [
                    Problem(
                        ("step_nm",),
                        IssueCode.TOO_MANY,
                        f"gives {math.floor(steps) + 1} wavelengths; at most {MAX_GRID_POINTS} are "
                        f"allowed, so step_nm must be at least "
                        f"{(self.stop_nm - self.start_nm) / (MAX_GRID_POINTS - 1):.6g} nm",
                        self.step_nm,
                    )
                ]
            )
        if abs(steps - round(steps)) > GRID_DIVISIBILITY_TOLERANCE:
            nearest = self.start_nm + max(1, round(steps)) * self.step_nm
            raise_problems(
                [
                    Problem(
                        ("stop_nm",),
                        IssueCode.INVALID_RANGE,
                        f"must be start_nm plus a whole number of steps of {self.step_nm!r} nm so "
                        f"that the grid ends exactly at stop_nm; got {self.stop_nm!r} nm, "
                        f"{steps:.6g} steps from start_nm (nearest valid: {nearest:.10g} nm)",
                        self.stop_nm,
                    )
                ]
            )
        return self


class RunSpec(SpecModel):
    """Run spec v0: one simulation of a scene by a sensor through an atmosphere."""

    kind: Literal["run"] = Field(description="Document kind; always 'run'.")
    schema_version: SchemaVersion0 = Field(description="Version of the run spec; 0.")
    metadata: Metadata = Field(default=Metadata(), description="Name, description and references.")
    scene: SceneRef = Field(description="The scene document.")
    sensor: DocumentRef = Field(description="The sensor document or preset.")
    atmosphere: DocumentRef = Field(description="The atmosphere document or preset.")
    spectral_grid: RegularGrid = Field(
        description="Wavelengths at which radiance is simulated before band integration. Must "
        "cover every sensor band (see the cross-document checks)."
    )
    samples_per_pixel: StrictInt = Field(
        default=64, ge=1, le=65_536, description="Monte Carlo samples per pixel."
    )
    seed: StrictInt = Field(
        ge=0,
        le=MAX_SEED,
        description="Seed for every random choice in the run; the same seed reproduces the run.",
    )
    outputs: tuple[OutputName, ...] = Field(
        default=("radiance",),
        min_length=1,
        max_length=64,
        description="Products to write, each at most once.",
    )

    @model_validator(mode="after")
    def _check_outputs(self) -> Self:
        raise_problems(
            duplicate_problems(
                self.outputs,
                path=lambda i: ("outputs", i),
                what="output",
                code=IssueCode.DUPLICATE_VALUE,
            )
        )
        return self
