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
from collections.abc import Collection
from dataclasses import replace
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from pydantic import BaseModel, ConfigDict, Field

from orss import _os
from orss.core import SpectralGrid
from orss.errors import StarterPackDataError
from orss.materials._build_entry import build_pack
from orss.materials._progress import ProgressCallback
from orss.materials._ranges import subtract_ranges
from orss.materials.pack import MaterialPack
from orss.materials.plausibility import PLAUSIBILITY_TESTS
from orss.materials.request import BuildRequest
from orss.materials.taxonomy import class_rule_requests

__all__ = [
    "OPENSPECLIB_DIR_VARIABLE",
    "Confusion",
    "CoverageRule",
    "StarterClass",
    "StarterDefinition",
    "load_starter_definition",
    "starter_pack",
    "starter_transmittance_pack",
    "write_grey_panels",
]

#: Environment variable naming the OpenSpecLib folder when no argument is given.
OPENSPECLIB_DIR_VARIABLE: Final = "ORSS_OPENSPECLIB_DIR"

_SYNTHETIC: Final = "orss_synthetic"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CoverageRule(_Model):
    """Where every spectrum of a class must be measured: every pack grid wavelength up to
    ``stop_nm`` except those inside a ``leave_out_nm`` range (both ends included)."""

    stop_nm: float
    leave_out_nm: list[tuple[float, float]]


class StarterClass(_Model):
    """A starter class: its plausibility test, spectrum ids, and what the source states.

    Attributes:
        test: a key of :data:`orss.materials.PLAUSIBILITY_TESTS`.
        coverage: a key of the definition's ``coverage_rules``.
        ids: reflectance spectrum ids.
        pairs: for leaf classes, ``[reflectance id, transmittance id]`` measured on the same
            leaf (CABO), in the order of ``ids``; empty for other classes.
        attributes: ``{id: {"state": ..., "colour": ..., "species": ...}}``, from the source's
            names and, where the starter pack's comments say so, from the spectrum.
        missing_above_nm: ``{id: nm}``: values above this wavelength are set missing, for a
            source range that is not reliable.
    """

    test: str
    coverage: str
    ids: list[str] = Field(min_length=1)
    pairs: list[tuple[str, str]] = Field(default_factory=list)
    attributes: dict[str, dict[str, str]] = Field(default_factory=dict)
    missing_above_nm: dict[str, float] = Field(default_factory=dict)


class _Grid(_Model):
    start: float
    stop: float
    step: float


class Confusion(_Model):
    """Which other classes' spectra a plausibility test also accepts, and why."""

    reason: str
    accepts: list[str]


class StarterDefinition(_Model):
    """The contents of ``catalog/starter_pack.yaml``."""

    schema_version: Literal["1.0.0"]
    version: int
    request: BuildRequest
    collections: list[str]
    grid_nm: _Grid
    greys_percent: list[int]
    coverage_rules: dict[str, CoverageRule]
    classes: dict[str, StarterClass]
    duplicates: list[list[str]]
    gaps: dict[str, str]
    confusions: dict[str, Confusion] = Field(default_factory=dict)

    def grid(self) -> SpectralGrid:
        """The pack grid, nm."""
        return SpectralGrid.regular(self.grid_nm.start, self.grid_nm.stop, self.grid_nm.step)

    def ids(self) -> list[str]:
        """Every spectrum id of the pack."""
        return [i for c in self.classes.values() for i in c.ids]

    def leaf_pairs(self) -> dict[str, str]:
        """``{reflectance id: transmittance id}`` of the same leaf, for every leaf spectrum."""
        return {r: t for c in self.classes.values() for r, t in c.pairs}


@cache
def load_starter_definition() -> StarterDefinition:
    """The starter pack's committed definition."""
    text = (files("orss.materials") / "catalog" / "starter_pack.yaml").read_text(encoding="utf-8")
    definition = StarterDefinition.model_validate(yaml.safe_load(text))
    unknown = sorted({c.test for c in definition.classes.values()} - set(PLAUSIBILITY_TESTS))
    if unknown:
        raise ValueError(f"starter_pack.yaml names unknown plausibility tests {unknown}")
    for name, entry in definition.classes.items():
        if entry.coverage not in definition.coverage_rules:
            raise ValueError(f"starter_pack.yaml: {name}: unknown coverage {entry.coverage!r}")
        if entry.pairs and [r for r, _ in entry.pairs] != entry.ids:
            raise ValueError(f"starter_pack.yaml: {name}: pairs do not match ids")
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
            f"the OpenSpecLib folder {_os.shown(folder)} lacks {missing}. The starter pack "
            "is built "
            "from the OpenSpecLib v0.3.0 collection files: download them from the releases of "
            "https://github.com/null-jones/openspeclib into one folder, then pass it to "
            f"starter_pack(folder) or set {OPENSPECLIB_DIR_VARIABLE}."
        )
    return paths


def _folder(openspeclib_dir: str | os.PathLike[str] | None) -> Path:
    given = openspeclib_dir or os.environ.get(OPENSPECLIB_DIR_VARIABLE)
    if not given:
        raise StarterPackDataError(
            f"no OpenSpecLib folder: pass one to starter_pack(folder) or set "
            f"{OPENSPECLIB_DIR_VARIABLE}. Download the v0.3.0 collection files from the releases "
            "of https://github.com/null-jones/openspeclib."
        )
    return Path(given)


def starter_sources(
    openspeclib_dir: str | os.PathLike[str] | None = None, *, transmittance: bool = False
) -> list[Path]:
    """The release files :func:`starter_pack` (or, with ``transmittance``,
    :func:`starter_transmittance_pack`) reads: what its result depends on besides the code and
    the pack's committed definition.

    Raises:
        StarterPackDataError: no folder was given or files are missing.
    """
    definition = load_starter_definition()
    names = definition.collections
    if transmittance:
        pairs = (t for c in definition.classes.values() for _, t in c.pairs)
        names = sorted({i.split(":")[0] for i in pairs})
    return _collection_paths(_folder(openspeclib_dir), names)


def _listed(full: MaterialPack, wanted: dict[str, str], folder: Path) -> MaterialPack:
    """``full`` cut to the ids of ``wanted`` (id to class), each checked to be in its class."""
    present = set(full.ids)
    wrong = sorted(
        i for i, name in wanted.items() if i not in present or full.get(i).record.class_name != name
    )
    if wrong:
        raise StarterPackDataError(
            f"{len(wrong)} of the {len(wanted)} starter spectra are missing from "
            f"{_os.shown(folder)} "
            f"or are not in their class (for example {wrong[:5]}); the starter pack is defined "
            "against OpenSpecLib v0.3.0"
        )
    return full.subset(wanted)


def _missing_above(pack: MaterialPack, cuts: dict[str, float]) -> MaterialPack:
    """``pack`` with each named spectrum's values above its wavelength (nm) set missing."""
    values = pack.values.copy()
    records = list(pack.records)
    wavelength, edges = pack.grid.wavelength_nm, pack.grid.bin_edges_nm
    for row, record in enumerate(records):
        nm = cuts.get(record.spectrum_id)
        if nm is None or not (wavelength > nm).any():
            continue
        removed = np.isfinite(values[row]) & (wavelength > nm)
        values[row, wavelength > nm] = np.nan
        points_gone = sum(
            int((removed & (wavelength > a) & (wavelength < b)).sum())
            for a, b in record.point_value_ranges_nm or ()
        )
        points = record.point_value_count - points_gone
        bins = record.bin_mean_count - (int(removed.sum()) - points_gone)
        edge = float(edges[int(np.argmax(wavelength > nm))])
        ranges = tuple(subtract_ranges(record.measured_ranges_nm, [(edge, float(edges[-1]))]))
        low, high = pack.grid.start_nm, pack.grid.stop_nm
        inside = sum(max(0.0, min(b, high) - max(a, low)) for a, b in ranges)
        gone = (edge, float(wavelength[-1]), "unreliable_in_source")
        point_ranges = record.point_value_ranges_nm
        if point_ranges is not None:
            point_ranges = tuple(subtract_ranges(point_ranges, [(edge, float(edges[-1]))]))
        records[row] = replace(
            record,
            has_missing=True,
            bin_mean_count=bins,
            point_value_count=points,
            step_ratio=bins / max(bins + points, 1),
            resampling="bin_mean" if not points else "point_value" if not bins else "mixed",
            point_value_ranges_nm=point_ranges,
            measured_ranges_nm=ranges,
            measured_fraction=inside / (high - low),
            missing_ranges_nm=tuple(sorted((*record.missing_ranges_nm, gone))),
        )
    return MaterialPack(pack.grid, values, records, pack.metadata)


def starter_pack(
    openspeclib_dir: str | os.PathLike[str] | None = None,
    *,
    created: str | None = None,
    progress: ProgressCallback | None = None,
    examine_all: bool = False,
    collections: Collection[str] | None = None,
) -> MaterialPack:
    """Build the starter reflectance pack (save it with ``pack.save``).

    Leaf spectra are measured to 2400 nm only: from 2405 nm their values are NaN (missing, not
    held or invented). A run that needs those wavelengths skips them in ``pack.for_run`` unless
    it asks for a ``fill``. The transmittance of the same leaves is
    :func:`starter_transmittance_pack`; ``load_starter_definition().leaf_pairs()`` pairs them.

    Args:
        openspeclib_dir: folder holding the OpenSpecLib v0.3.0 ``*.parquet`` files; default
            the environment variable ``ORSS_OPENSPECLIB_DIR``.
        created: optional RFC 3339 timestamp recorded in the pack.
        progress: called while the files are read (:data:`ProgressCallback`).
        examine_all: the audit of :func:`~orss.materials.build_pack`: give every other row of
            the release its reason in the exclusion report, instead of counting the rows.
        collections: build only the part of the pack from these collections (the grey panels
            are ``orss_synthetic``), reading only their files; default all. The parts of a
            partition of the collections, merged (:func:`~orss.materials.merge_packs`), are
            the whole pack.

    Returns:
        A :class:`MaterialPack` holding exactly the spectra of
        ``catalog/starter_pack.yaml``, each in its listed class.

    Raises:
        StarterPackDataError: no folder was given, files are missing, or the files do not
            give the listed spectra in the listed classes (another release).
    """
    definition = load_starter_definition()
    folder = _folder(openspeclib_dir)
    chosen = set([*definition.collections, _SYNTHETIC] if collections is None else collections)
    paths = _collection_paths(folder, [c for c in definition.collections if c in chosen])
    wanted = {
        i: name
        for name, c in definition.classes.items()
        for i in c.ids
        if i.split(":")[0] in chosen
    }
    request = definition.request.model_copy(
        update={"class_rules": list(class_rule_requests()), "created": created}
    )
    with tempfile.TemporaryDirectory() as scratch:
        if _SYNTHETIC in chosen:
            greys = Path(scratch) / f"{_SYNTHETIC}.parquet"
            paths = [*paths, write_grey_panels(greys, definition.greys_percent)]
        full = build_pack(
            paths,
            definition.grid(),
            request=request,
            progress=progress,
            spectrum_ids=wanted,
            examine_all=examine_all,
        )
    cuts = {i: nm for c in definition.classes.values() for i, nm in c.missing_above_nm.items()}
    return _missing_above(_listed(full, wanted, folder), cuts)


def starter_transmittance_pack(
    openspeclib_dir: str | os.PathLike[str] | None = None,
    *,
    created: str | None = None,
    examine_all: bool = False,
) -> MaterialPack:
    """Build the transmittance of the starter leaves, on the grid of :func:`starter_pack`.

    Each leaf spectrum of the reflectance pack has its pair here, in the same class:
    ``load_starter_definition().leaf_pairs()[reflectance_id]`` is the transmittance id. Values
    are NaN from 2405 nm.

    Args:
        openspeclib_dir: as :func:`starter_pack` (only ``ecosis.parquet`` is read).
        created: optional RFC 3339 timestamp recorded in the pack.
        examine_all: as :func:`starter_pack`.

    Raises:
        StarterPackDataError: as :func:`starter_pack`.
    """
    definition = load_starter_definition()
    folder = _folder(openspeclib_dir)
    wanted = {t: name for name, c in definition.classes.items() for _, t in c.pairs}
    paths = starter_sources(folder, transmittance=True)
    base = definition.request.selection
    request = definition.request.model_copy(
        update={
            "selection": base.model_copy(update={"quantity": "transmittance"}),
            "class_rules": list(class_rule_requests()),
            "created": created,
        }
    )
    full = build_pack(
        paths, definition.grid(), request=request, spectrum_ids=wanted, examine_all=examine_all
    )
    return _listed(full, wanted, folder)
