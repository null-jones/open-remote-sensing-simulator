"""What ``scene.from_map`` is asked, and what is answered at once when a job is submitted.

A submit never reads the map: reading is the job's work, and a small file can be made to take
long to read. It checks the names, the box and the size, and that the map is a plain file; the
time it states comes from the box's area and the file's size.
"""

import math
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from orss.errors import InvalidJobParametersError, OrssError, PlaceMapError, TargetExistsError
from orss.osm import limits as osm_limits
from orss.scene.spec.common import MAX_SEED
from orss.services.jobs.models import CostEstimate
from orss.services.osm_scene import BuilderOptions
from orss.services.place_map import MIN_SIDE_M, PlaceBox, map_path
from orss.services.projects import document_history, list_documents

__all__ = [
    "AUTHOR",
    "MESSAGE",
    "SENSOR",
    "PlaceParameters",
    "admit_place",
    "check_free",
    "estimate_place",
    "head",
    "left_over",
]

SENSOR = "uav_multispectral"
"""The example sensor the run uses: a drone's five-band camera."""
AUTHOR = "scene of a place"
MESSAGE = "Made from a map file"

_Name = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]
_MapName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")]


class PlaceParameters(BaseModel):
    """Parameters of ``scene.from_map``."""

    model_config = ConfigDict(extra="forbid")

    map: _MapName = Field(
        description="A map file of the project: its name under documents/scenes/maps."
    )
    box: PlaceBox = Field(
        description="The place: its corners, or its centre with a size (300 m by default)."
    )
    seed: int = Field(default=1, ge=0, le=MAX_SEED, description="Seed of what is assumed.")
    name: _Name = Field(default="place", description="Name of the scene and of its run.")
    options: BuilderOptions = Field(
        default_factory=BuilderOptions, description="The importer's options."
    )
    replace: bool = Field(
        default=False, description="Replace a scene and run of this name (they keep their history)."
    )
    sensor_altitude_m: float | None = Field(
        default=None,
        ge=30,
        le=5000,
        description="Height of the run's camera above the ground; left out, one is chosen so that "
        "the picture is at least 150 m across.",
    )


def head(root: str, kind: str, name: str) -> int | None:
    """The current revision number of a document, ``None`` if there is none."""
    if not any(d.name == name for d in list_documents(root, kind).documents):
        return None
    return document_history(root, kind, name, limit=1).revisions[0].number


def left_over(root: str, name: str) -> bool:
    """Whether the run of this name is one that a killed job wrote and no one has touched since:
    it has no scene."""
    if head(root, "scene", name) is not None or head(root, "run", name) is None:
        return False
    newest = document_history(root, "run", name, limit=1).revisions[0]
    return newest.author == AUTHOR and newest.message == MESSAGE


def check_free(root: str, name: str, replace: bool) -> None:
    """Refuse a scene or run name that is taken."""
    if replace:
        return
    for kind in ("scene", "run"):
        if kind == "run" and left_over(root, name):
            continue
        if head(root, kind, name) is not None:
            raise TargetExistsError(
                f"name: the project has a {kind} {name!r} already, which is not overwritten; "
                "give another name, or replace: true to make a new revision of it"
            )


# Seconds, from the measurements of one town on one computer: a 600 m box builds in 9 to 43 s,
# and the reader reads about 7 MB of XML or 1 MB of PBF in a second, and gives up after 10 s.
_FULL_S, _BASE_S = 90.0, 10.0
_READ_BYTES_PER_S = {"pbf": 1e6, "other": 7e6}
_READ_MOST_S = 10.0
WARN_ABOVE_S = 60.0
ADVISE_BELOW_S = 30.0


def estimate_place(
    parameters: PlaceParameters, root: str | None = None, inputs: object = ()
) -> CostEstimate:
    """The time of the job from the box's area and the map file's size, as a wide range, with a
    warning when it may pass a minute. The map is not read."""
    width, height = parameters.box.size_m()
    size = 0
    if root is not None:
        try:
            size = map_path(root, parameters.map).stat().st_size
        except (OrssError, OSError):
            size = 0
    kind = "pbf" if parameters.map.endswith(".pbf") else "other"
    read = min(size / _READ_BYTES_PER_S[kind], _READ_MOST_S)
    per_m2 = _FULL_S / 600.0**2
    high = round(_BASE_S + 2 * read + per_m2 * width * height)
    basis = "the box's area and the size of the map file; the map is read by the job"
    if high > WARN_ABOVE_S:
        area = max(ADVISE_BELOW_S - _BASE_S - 2 * read, 0.0) / per_m2
        side = max(int(math.sqrt(area) / 10) * 10, int(MIN_SIDE_M))
        basis = (
            f"Building this box may take up to {high} s. A box of about {side} x {side} m "
            f"would take under {ADVISE_BELOW_S:.0f} s. From {basis}."
        )
    return CostEstimate(
        time_s=max(1.0, float(round(read + 1.0))),
        time_max_s=float(high),
        confidence="low",
        basis=basis,
    )


def admit_place(
    parameters: PlaceParameters, estimate: CostEstimate | None, root: str | None
) -> None:
    """Refuse at submit what the job would refuse anyway, without reading the map."""
    if root is None:
        return
    field = "map"
    try:
        path = map_path(root, parameters.map)
        if path.stat().st_size > osm_limits.MAX_FILE_BYTES:
            raise PlaceMapError(
                f"map: {parameters.map!r} is larger than {osm_limits.MAX_FILE_BYTES // 2**20} "
                "MiB, the largest map file ORSS reads: cut out a smaller area first"
            )
        field = "name"
        check_free(root, parameters.name, parameters.replace)
    except (PlaceMapError, TargetExistsError) as exc:
        raise InvalidJobParametersError(str(exc), field_errors=[(field, str(exc))]) from None
