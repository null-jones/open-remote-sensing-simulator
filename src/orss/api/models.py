"""Request bodies, and the few responses that are the adapter's own."""

from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictBool,
    StrictInt,
    StrictStr,
    model_validator,
)

from orss.scene.spec.water import WaterPreset
from orss.services.data import DataFile
from orss.services.example_projects import ExampleProject
from orss.services.jobs import JobInput, JobStatus
from orss.services.model_jobs import ModelId

__all__ = [
    "DataItem",
    "DataListing",
    "DocumentPatch",
    "DocumentRestore",
    "DocumentWrite",
    "EstimateRequest",
    "FetchData",
    "HandEditDiscard",
    "HandEditTakeIn",
    "Info",
    "JobSubmit",
    "ProjectCreate",
    "SchemaList",
    "WaterChoice",
]


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProjectCreate(_Body):
    slug: str
    name: str
    description: str = ""
    distinct_name: bool = Field(
        default=False,
        description="Number the name where another project has it: 'Car park 2'.",
    )

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"slug": "survey-1", "name": "Survey 1"}]},
    )


class ProjectRename(_Body):
    name: str = Field(description="One line. A name another project has gets a number.")

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{"name": "Harbour"}]})


class ExampleProjects(_Body):
    examples: tuple[ExampleProject, ...] = Field(description="The one to start with first.")


class UnusedExample(_Body):
    slug: str | None = Field(
        description="An example project that nothing has been done with, to open again."
    )


_Revision = StrictInt | StrictStr | None


class DocumentWrite(_Body):
    content: str | dict[str, JsonValue] = Field(description="YAML or JSON text, or the object.")
    text_format: Literal["yaml", "json"] = "yaml"
    base_revision: _Revision = Field(
        default=None, description="Required to change an existing document."
    )
    author: str = "anonymous"
    message: str = ""
    dry_run: StrictBool = False

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [{"content": "kind: scene\n...", "base_revision": 1, "author": "studio"}]
        },
    )


class DocumentPatch(_Body):
    patch: JsonValue
    patch_format: Literal["json_patch", "merge_patch"] = "json_patch"
    base_revision: _Revision = Field(
        description="The revision the patch was made against; null: whatever is current."
    )
    author: str = "anonymous"
    message: str = ""
    dry_run: StrictBool = False

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {"patch": [{"op": "replace", "path": "/seed", "value": 99}], "base_revision": 1}
            ]
        },
    )


class DocumentRestore(_Body):
    revision: StrictInt | StrictStr
    base_revision: _Revision = Field(
        description="The revision you believe is current; null: whatever is current."
    )
    author: str = "anonymous"
    message: str = ""


class HandEditTakeIn(_Body):
    author: str = "anonymous"
    message: str = ""


class HandEditDiscard(_Body):
    digest: str = Field(description="The `digest` of the text being discarded.")
    author: str = "anonymous"


class EstimateRequest(_Body):
    operation: str
    parameters: dict[str, JsonValue] = Field(default_factory=dict)


class JobSubmit(EstimateRequest):
    run_name: str | None = Field(default=None, description="Pin this run and what it refers to.")
    inputs: tuple[JobInput, ...] = ()
    area: Literal["outputs", "cache"] | None = None
    idempotency_key: str | None = None
    label: str | None = None
    cancel_grace_s: float | None = None

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [{"operation": "test.sleep_count", "parameters": {"steps": 5}}]
        },
    )


class RendererInfo(BaseModel):
    """Whether a simulation can start on this server."""

    can_simulate: bool | None = Field(
        description="Null while the server is still trying the renderer: ask again."
    )
    code: str | None = Field(
        default=None, description="'renderer_missing' or 'renderer_broken', when it cannot."
    )
    message: str | None = Field(default=None, description="What is wrong and what to do.")
    command: str | None = Field(default=None, description="The command that puts it right.")


class Info(BaseModel):
    orss_version: str
    api_version: str
    materials_problem: str | None = Field(
        default=None, description="Why no material spectra can be used, or null."
    )
    renderer: RendererInfo
    can_quit: bool = Field(
        default=False, description="Started by `orss studio`: the Studio offers to quit."
    )


class WaterChoice(_Body):
    """Part of a scene document's ``water``, as it is written there."""

    preset: WaterPreset = "pure_water"
    salinity: str | None = None
    content: dict[str, Any] | None = None
    sun_zenith_deg: float | None = Field(
        default=None,
        ge=0,
        le=180,
        description="The run's sun, degrees from the zenith, for the Secchi depth; default 30.",
    )


class Proof(BaseModel):
    proof: str = Field(description="The nonce, keyed with this server's access token.")


class QuitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    jobs: Literal["stop", "keep"] | None = Field(
        default=None,
        description="What becomes of jobs that have not ended; needed only if there are any.",
    )


class QuitResult(BaseModel):
    quit: bool = Field(description="False: nothing was done, because jobs need a choice.")
    running_jobs: int | None = Field(
        description="Jobs that had not ended when asked; null if that could not be told."
    )


class SchemaList(BaseModel):
    kinds: tuple[str, ...]


class DataItem(BaseModel):
    """One data set and what of it is here. No local path is given."""

    name: str
    kind: Literal["fetch", "build", "manual"]
    title: str
    purpose: str
    state: Literal["installed", "included", "elsewhere", "partial", "missing"]
    needed: bool = Field(description="Whether fetching everything missing would get it.")
    optional: bool = Field(description="No normal run needs it; never counted as needed.")
    bytes: int | None = Field(description="Size; for a build, about what it downloads.")
    present_bytes: int
    licence: str = Field(description="Licence or terms, to show before fetching.")
    page: str = Field(description="The publisher's page.")
    files: tuple[DataFile, ...] = ()
    in_use_from: str = Field(default="", description="Why that data is used: a variable, ...")
    minutes: int | None = Field(default=None, description="About how long a build takes.")
    blocked: str | None = Field(default=None, description="Why it cannot be fetched here.")
    notice: str = Field(default="", description="The notice and citation the data carries.")
    provides: Literal["spectra", "sun", "gas"] | None = Field(
        default=None, description="What a simulation gets from it."
    )


class DataListing(BaseModel):
    items: tuple[DataItem, ...]
    total_bytes: int = Field(description="About what fetching everything missing downloads.")
    job: JobStatus | None = Field(description="The fetch that is queued or running.")


class ModelNeeded(BaseModel):
    """A published model a scene names and lacks."""

    id: str
    name: str
    category: str
    fine: bool = Field(description="The finer level (L1) is needed too.")
    download_bytes: int = Field(description="0 if it is on this computer already.")
    author: str
    licence: str
    source_url: str


class ModelsNeeded(BaseModel):
    models: tuple[ModelNeeded, ...]
    total_bytes: int = Field(description="What fetching them downloads.")
    unknown_paths: tuple[str, ...] = Field(
        default=(), description="Mesh files that are not there and that no fetch can bring."
    )
    job: JobStatus | None = Field(description="The fetch of models that is queued or running.")
    simple_shapes: bool = Field(
        default=False,
        description="The scene can be written again with simple shapes, without these models.",
    )


class UseSimpleShapes(_Body):
    project: str = Field(max_length=64)
    scene: str = Field(max_length=64)


class SimpleShapesResult(BaseModel):
    revision: int = Field(description="The revision written, with simple shapes.")
    previous: int = Field(description="The revision to restore to undo it.")


class CarParkExample(BaseModel):
    """What the car park example wrote into a project."""

    run: str = Field(description="The name of its run document.")
    vehicle_models: bool = Field(
        description="Real vehicle models from the server's asset library, not simple shapes."
    )
    missing_models: ModelsNeeded | None = Field(
        default=None,
        description="Published models the scene names and this computer lacks; POST "
        "/models/fetch with the project and scene gets them.",
    )


class FetchModels(_Body):
    """Either ``project`` and ``scene``, or ``models``."""

    project: str | None = Field(default=None, max_length=64)
    scene: str | None = Field(default=None, max_length=64)
    models: list[ModelId] = Field(default_factory=list, max_length=200)
    fine: bool = False

    @model_validator(mode="after")
    def _one(self) -> Self:
        if (self.scene is None) == (not self.models) or (self.scene is None) != (
            self.project is None
        ):
            raise ValueError("give either project and scene, or models")
        return self


class FetchData(_Body):
    names: list[str] = Field(
        default_factory=list, max_length=16, description="Empty: everything that is missing."
    )
