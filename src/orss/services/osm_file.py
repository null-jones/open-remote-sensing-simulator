"""Write the scene of an OpenStreetMap extract to a file, for the CLI.

The scene is built by :func:`orss.services.osm_scene.scene_from_extract`; this reads the
extract, writes the document and says what goes with it.
"""

import errno
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import get_args

from orss.errors import (
    InvalidArgumentError,
    SceneEmptyError,
    SceneTooLargeError,
    TargetExistsError,
)
from orss.osm import OsmExtract, read_osm
from orss.scene.recipes.assets import AssetLibrary, install_assets
from orss.services.models import SceneModels, unfetched
from orss.services.osm_scene import BuilderOptions, scene_from_extract
from orss.services.specs.serialization import MAX_DOCUMENT_BYTES, dump_yaml

__all__ = ["OsmSceneFile", "write_osm_scene"]

_SUFFIXES = (".yaml", ".yml", ".json")
#: a report of at most this many lines is short enough as it is
_SHORT_LINES = 5


@dataclass(frozen=True)
class OsmSceneFile:
    """A written scene.

    Attributes:
        path: the file written.
        objects: how many objects the scene has.
        ways: how many ways the extract has.
        report: what was assumed and left out, one line each.
        brief: the same in a few lines; ``report`` itself if that is already short.
        credit: the attribution duty, from the scene's provenance.
        unfetched: published models the scene names that are not beside it.
    """

    path: Path
    objects: int
    ways: int
    report: tuple[str, ...]
    brief: tuple[str, ...]
    credit: str
    unfetched: SceneModels


type _Box = tuple[float, float, float, float]


def _extent(extract: OsmExtract) -> _Box | None:
    """``(south, west, north, east)`` of the extract's nodes: nothing of it lies outside."""
    if not extract.nodes:
        return None
    lats = [n.lat_deg for n in extract.nodes.values()]
    lons = [n.lon_deg for n in extract.nodes.values()]
    return (min(lats), min(lons), max(lats), max(lons))


def _covered(extent: _Box | None) -> str:
    if extent is None:
        return "the extract holds no nodes"
    listed = ",".join(f"{v:.5f}" for v in extent)
    return f"the extract's data covers {listed} (south,west,north,east)"


def _outside(bbox: _Box, extent: _Box) -> bool:
    south, west, north, east = bbox
    if not (south < north and west < east):  # not a box: the service says so
        return False
    return north < extent[0] or south > extent[2] or east < extent[1] or west > extent[3]


def write_osm_scene(
    extract_path: str | os.PathLike[str],
    bbox: tuple[float, float, float, float],
    seed: int,
    out: str | os.PathLike[str],
    *,
    overwrite: bool = False,
    allow_empty: bool = False,
    library: AssetLibrary | None = None,
    buildings: str = "detailed",
    glass_windows: bool = False,
    month: int | None = None,
    climate: str = "forest",
    grass: str = "auto",
) -> OsmSceneFile:
    """Build the scene of ``bbox`` ``(south, west, north, east)``, degrees, and write it to
    ``out`` as YAML or JSON, by its suffix. An existing file is replaced only with
    ``overwrite``, and the extract never. With a ``library``, cars and plants are its models,
    copied beside ``out``. ``buildings`` is ``detailed`` or ``plain``; ``glass_windows`` makes
    the panes of detailed houses glass, ``month``, ``climate`` and ``grass`` say how green the
    plants are (see :class:`~orss.services.osm_scene.BuilderOptions`).

    Raises:
        InvalidArgumentError: ``out`` has another suffix or is the extract.
        TargetExistsError: ``out`` exists and ``overwrite`` is false.
        OsmError: the extract cannot be read.
        InvalidGeoValueError: a box or seed that is not one.
        SceneEmptyError: nothing is mapped in the box; the message says what the extract covers.
        SceneTooLargeError, SceneBuildError: the scene is beyond the limits or fails a check.
        AssetLibraryError: a model cannot be read or copied.
        OSError: the file cannot be written.
    """
    target = Path(out)
    if target.suffix.lower() not in _SUFFIXES:
        raise InvalidArgumentError(f"out: must end in {', '.join(_SUFFIXES)}")
    taken = f"out: {target} exists; give --overwrite to replace it, or another name"
    if target.exists():
        if Path(extract_path).exists() and target.samefile(extract_path):
            raise InvalidArgumentError("out: is the extract itself")
        if not overwrite:
            raise TargetExistsError(taken)
    extract = read_osm(extract_path)
    if buildings not in ("detailed", "plain"):
        raise InvalidArgumentError(f"buildings: must be detailed or plain; got {buildings[:40]!r}")
    if month is not None and not 1 <= month <= 12:
        raise InvalidArgumentError(f"month: must be from 1 to 12; got {month}")
    for name, value in (("climate", climate), ("grass", grass)):
        words = get_args(BuilderOptions.model_fields[name].annotation)
        if value not in words:
            raise InvalidArgumentError(
                f"{name}: must be one of {', '.join(words)}; got {value[:40]!r}"
            )
    options = BuilderOptions.model_validate(
        {
            "allow_empty": allow_empty,
            "buildings": buildings,
            "glass_windows": glass_windows,
            "month": month,
            "climate": climate,
            "grass": grass,
        }
    )
    extent = _extent(extract)
    remedy = "Check the box, or give --allow-empty for bare ground"
    if extent is not None and not allow_empty and _outside(bbox, extent):
        raise SceneEmptyError(f"bbox lies outside the extract; {_covered(extent)}. {remedy}")
    try:
        built = scene_from_extract(extract, bbox, seed, options, library)
    except SceneEmptyError:
        raise SceneEmptyError(
            f"bbox holds nothing of the extract; {_covered(extent)}. {remedy}"
        ) from None
    if target.suffix.lower() == ".json":
        text = json.dumps(built.document, ensure_ascii=False, allow_nan=False) + "\n"
    else:
        text = dump_yaml(built.document)
    data = text.encode("utf-8")
    if len(data) > MAX_DOCUMENT_BYTES:
        raise SceneTooLargeError(
            f"the scene is {len(data) / 2**20:.1f} MiB as {target.suffix[1:]}, above the limit "
            f"of {MAX_DOCUMENT_BYTES // 2**20} MiB a document: write a .json file (smaller) or "
            "use a smaller bbox"
        )
    nearest = next((p for p in target.parents if p.exists()), None)
    if nearest is not None and not nearest.is_dir():  # said by name: the system's words mislead
        raise NotADirectoryError(errno.ENOTDIR, f"{nearest} is a file, not a folder")
    target.parent.mkdir(parents=True, exist_ok=True)
    if library is not None:
        # published models that are not here yet are left out; the caller says how to get them
        install_assets(built.document, library, target.parent, skip_missing=True)
    try:
        with target.open("wb" if overwrite else "xb") as stream:
            stream.write(data)
    except FileExistsError:  # made since it was looked for
        raise TargetExistsError(taken) from None
    provenance = built.document["provenance"]
    credit = (
        f"Credit {provenance['attribution']} ({provenance['licence']}, "
        f"{provenance['licence_url']}) wherever you show or share what is made from it."
    )
    brief = built.report if len(built.report) <= _SHORT_LINES else built.summary
    return OsmSceneFile(
        target,
        len(built.document["objects"]),
        len(extract.ways),
        built.report,
        brief,
        credit,
        unfetched(built.document, library, target.parent),
    )
