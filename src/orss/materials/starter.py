"""The starter pack: a small, hand-checked material pack for a first scene.

The pack is defined by ``catalog/starter_pack.yaml`` (a build request and explicit spectrum
ids) and the class rules in ``catalog/class_rules.yaml``; the pack file is not committed.
:func:`starter_pack` builds it from a folder of OpenSpecLib collection files::

    pack = starter_pack("data/openspeclib/v0.3.0")
    pack.classes  # about 30 classes
    pack.members("roof.clay_tile")

Calibration grey panels are synthetic (flat, directional-hemispherical), flagged
``simulated``, licence CC0-1.0, collection ``orss_synthetic``.
"""

from __future__ import annotations

import json
import os
import tempfile
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Final, Literal

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from pydantic import BaseModel, ConfigDict, Field

from orss.core import SpectralGrid
from orss.errors import StarterPackDataError
from orss.materials._build_entry import build_pack
from orss.materials.pack import MaterialPack
from orss.materials.plausibility import PLAUSIBILITY_TESTS
from orss.materials.request import BuildRequest
from orss.materials.taxonomy import class_rule_requests

__all__ = [
    "OPENSPECLIB_DIR_VARIABLE",
    "StarterClass",
    "StarterDefinition",
    "load_starter_definition",
    "starter_pack",
    "write_grey_panels",
]

#: Environment variable naming the OpenSpecLib folder when no argument is given.
OPENSPECLIB_DIR_VARIABLE: Final = "ORSS_OPENSPECLIB_DIR"

_SYNTHETIC: Final = "orss_synthetic"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StarterClass(_Model):
    """A starter class: its plausibility test and its spectrum ids."""

    test: str
    ids: list[str] = Field(min_length=1)


class _Grid(_Model):
    start: float
    stop: float
    step: float


class StarterDefinition(_Model):
    """The contents of ``catalog/starter_pack.yaml``."""

    schema_version: Literal["1.0.0"]
    version: int
    request: BuildRequest
    collections: list[str]
    grid_nm: _Grid
    greys_percent: list[int]
    classes: dict[str, StarterClass]
    duplicates: list[list[str]]
    gaps: dict[str, str]

    def grid(self) -> SpectralGrid:
        """The pack grid, nm."""
        return SpectralGrid.regular(self.grid_nm.start, self.grid_nm.stop, self.grid_nm.step)

    def ids(self) -> list[str]:
        """Every spectrum id of the pack."""
        return [i for c in self.classes.values() for i in c.ids]


@cache
def load_starter_definition() -> StarterDefinition:
    """The starter pack's committed definition."""
    text = (files("orss.materials") / "catalog" / "starter_pack.yaml").read_text(encoding="utf-8")
    definition = StarterDefinition.model_validate(yaml.safe_load(text))
    unknown = sorted({c.test for c in definition.classes.values()} - set(PLAUSIBILITY_TESTS))
    if unknown:
        raise ValueError(f"starter_pack.yaml names unknown plausibility tests {unknown}")
    return definition


def write_grey_panels(path: Path, percents: list[int]) -> Path:
    """Write flat synthetic grey panels as an OpenSpecLib Format v1 collection.

    Args:
        path: the Parquet file to write.
        percents: nominal reflectance of each panel, percent (0 to 100); the spectrum is
            ``percent / 100`` (fraction) at every wavelength from 400 to 2500 nm.

    Returns:
        ``path``.
    """
    wavelengths = [float(w) for w in range(400, 2501, 5)]
    n = len(percents)

    def text(values: list[str]) -> pa.Array:
        return pa.array(values, pa.string())

    columns: dict[str, pa.Array] = {
        "id": text([f"{_SYNTHETIC}:grey{p:02d}" for p in percents]),
        "collection": text([_SYNTHETIC] * n),
        "original_id": text([f"grey{p:02d}" for p in percents]),
        "name": text([f"Synthetic flat {p} % grey panel" for p in percents]),
        "material_name": text([f"Synthetic flat {p} % grey panel" for p in percents]),
        "material_category": text(["man_made"] * n),
        "quantity": text(["reflectance"] * n),
        "geometry": text(["directional_hemispherical"] * n),
        "wavelength_unit": text(["nm"] * n),
        "wavelengths": pa.array([wavelengths] * n, pa.list_(pa.float64())),
        "values": pa.array(
            [[p / 100.0] * len(wavelengths) for p in percents], pa.list_(pa.float32())
        ),
        "wavelength_min_nm": pa.array([wavelengths[0]] * n, pa.float64()),
        "wavelength_max_nm": pa.array([wavelengths[-1]] * n, pa.float64()),
        "license": text(["CC0-1.0"] * n),
        "dataset_id": pa.array([None] * n, pa.string()),
        "measurement_processing": pa.array([["simulated"]] * n, pa.list_(pa.string())),
    }
    footer = {
        "format_version": "1.0.0",
        "collection": {
            "id": _SYNTHETIC,
            "title": "ORSS synthetic calibration panels",
            "license": "CC0-1.0",
            "citation": "ORSS project, synthetic flat calibration panels (not measurements).",
            "inclusion": "complete",
        },
        "extensions": ["measurement"],
        "created": "2026-12-21T00:00:00Z",
        "generator": "orss.materials.starter",
    }
    table = pa.table(columns).replace_schema_metadata({b"openspeclib": json.dumps(footer).encode()})
    pq.write_table(table, path)
    return path


def _collection_paths(folder: Path, collections: list[str]) -> list[Path]:
    paths = [folder / f"{name}.parquet" for name in collections]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise StarterPackDataError(
            f"the OpenSpecLib folder {str(folder)!r} lacks {missing}. The starter pack is built "
            "from the OpenSpecLib v0.3.0 collection files: download them from the releases of "
            "https://github.com/null-jones/openspeclib into one folder, then pass it to "
            f"starter_pack(folder) or set {OPENSPECLIB_DIR_VARIABLE}."
        )
    return paths


def starter_pack(
    openspeclib_dir: str | os.PathLike[str] | None = None, *, created: str | None = None
) -> MaterialPack:
    """Build the starter pack (takes about a minute; save it with ``pack.save``).

    Args:
        openspeclib_dir: folder holding the OpenSpecLib v0.3.0 ``*.parquet`` files; default
            the environment variable ``ORSS_OPENSPECLIB_DIR``.
        created: optional RFC 3339 timestamp recorded in the pack.

    Returns:
        A :class:`MaterialPack` holding exactly the spectra of
        ``catalog/starter_pack.yaml``, each in its listed class.

    Raises:
        StarterPackDataError: no folder was given, files are missing, or the files do not
            give the listed spectra in the listed classes (another release).
    """
    definition = load_starter_definition()
    given = openspeclib_dir or os.environ.get(OPENSPECLIB_DIR_VARIABLE)
    folder = Path(given) if given else Path()
    if not given:
        raise StarterPackDataError(
            f"no OpenSpecLib folder: pass one to starter_pack(folder) or set "
            f"{OPENSPECLIB_DIR_VARIABLE}. Download the v0.3.0 collection files from the releases "
            "of https://github.com/null-jones/openspeclib."
        )
    paths = _collection_paths(folder, definition.collections)
    request = definition.request.model_copy(
        update={"class_rules": list(class_rule_requests()), "created": created}
    )
    with tempfile.TemporaryDirectory() as scratch:
        greys = write_grey_panels(Path(scratch) / f"{_SYNTHETIC}.parquet", definition.greys_percent)
        full = build_pack([*paths, greys], definition.grid(), request=request)
    wanted = {i: name for name, c in definition.classes.items() for i in c.ids}
    present = set(full.ids)
    wrong = sorted(
        i for i, name in wanted.items() if i not in present or full.get(i).record.class_name != name
    )
    if wrong:
        raise StarterPackDataError(
            f"{len(wrong)} of the {len(wanted)} starter spectra are missing from {str(folder)!r} "
            f"or are not in their class (for example {wrong[:5]}); the starter pack is defined "
            "against OpenSpecLib v0.3.0"
        )
    return full.subset(wanted)
