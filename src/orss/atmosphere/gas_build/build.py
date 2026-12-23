"""Running the chunks (resumable, at most three processes) and writing the table."""

from __future__ import annotations

import datetime
import hashlib
import io
import json
import multiprocessing
import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss._fsutil import atomic_write
from orss.atmosphere.gas import GasTable, save_gas_table
from orss.atmosphere.gas_build.engine import WING_CM1, Engine, SasktranEngine
from orss.atmosphere.gas_build.lines import REDISTRIBUTION_NOTICE, read_manifest
from orss.atmosphere.gas_build.ozone import (
    O3_SOURCE_TERMS,
    O3_ZERO_FROM_NM,
    ozone_path,
)
from orss.atmosphere.gas_build.reduce import GASES_BUILT, Grid, chunk_cells, reduce_chunk
from orss.atmosphere.gas_build.report import accuracy_report
from orss.atmosphere.gas_build.scenarios import held_out_atmospheres, training_atmospheres
from orss.errors import GasBuildError

__all__ = ["ABSENT", "MAX_JOBS", "TABLE_NAME", "build_table"]

MAX_JOBS = 3
TABLE_NAME = "gas_table.npz"
#: Changed whenever the method changes, so that old chunk files are not reused.
_METHOD = 3

ABSENT = (
    "H2O continuum (MT_CKD terms forbid bundling)",
    "O3 (Chappuis, Huggins and Wulf bands)",
    "NO2",
    "line mixing (CO2, O2, CH4)",
    "N2 collision-induced absorption",
    "O2-N2 collision-induced absorption above 13839 cm-1 (below 723 nm)",
)
SOURCE_TERMS = (
    "Derived from HITRAN line lists and collision-induced absorption files "
    "(Gordon et al., JQSRT 2026, doi:10.1016/j.jqsrt.2026.109807; Terragni et al., JQSRT 2025, "
    "doi:10.1016/j.jqsrt.2025.109631; Karman et al., Icarus 2019, "
    "doi:10.1016/j.icarus.2019.02.034). " + REDISTRIBUTION_NOTICE
)

_engine: Engine | None = None


def _start(make_engine: Callable[[Path], Engine], directory: Path) -> None:
    global _engine
    _engine = make_engine(directory)


def _run_chunk(grid: Grid, cells: range, target: Path, gases: tuple[str, ...]) -> None:
    if _engine is None:
        raise GasBuildError("the worker has no engine")
    result = reduce_chunk(
        _engine, grid, cells, training_atmospheres(), held_out_atmospheres(), gases
    )
    buffer = io.BytesIO()
    np.savez(buffer, allow_pickle=False, **result)
    atomic_write(target.parent, target.name, buffer.getvalue(), overwrite=True)


def _signature(
    grid: Grid, manifest: dict[str, Any], gases: tuple[str, ...], wings: str, ozone_sha256: str
) -> str:
    digest = hashlib.sha256(f"{_METHOD}|{grid.step_cm1}|{gases}|{wings}|{ozone_sha256}".encode())
    for array in (
        grid.cell_edges_nm,
        grid.pressure_hpa,
        grid.temperature_k,
        grid.water_mole_fraction,
    ):
        digest.update(array.tobytes())
    digest.update(repr((training_atmospheres(), held_out_atmospheres())).encode())
    checksums = {name: entry["sha256"] for name, entry in manifest["files"].items()}
    digest.update(json.dumps(checksums, sort_keys=True).encode())
    return digest.hexdigest()[:16]


def build_table(
    directory: Path,
    *,
    grid: Grid | None = None,
    jobs: int = MAX_JOBS,
    gases: tuple[str, ...] = GASES_BUILT,
    make_engine: Callable[[Path], Engine] = SasktranEngine,
    report: Callable[[str], None] = print,
    progress: Callable[[int, int, float], None] = lambda done, chunks, minutes_left: None,
    check: Callable[[], None] = lambda: None,
) -> Path:
    """Build ``directory/gas_table.npz`` from the files in ``directory``.

    Chunks already computed with the same inputs are reused, so an interrupted run resumes.
    Also writes ``accuracy.txt`` and ``held_out.npz`` beside the table.

    Args:
        jobs: worker processes, 1 to 3; 1 runs in this process.
        progress: called with (chunks done, chunks to do, minutes left) as chunks finish.
        check: called between chunks; it may raise to stop (finished chunks are kept).

    Raises:
        GasBuildError: a bad ``jobs``, or a failed chunk.
    """
    if not 1 <= jobs <= MAX_JOBS:
        raise GasBuildError(f"jobs must be 1 to {MAX_JOBS}, got {jobs}")
    grid = Grid.default() if grid is None else grid
    manifest = read_manifest(directory)
    wings = make_engine(directory).water_line_wings
    absent: tuple[str, ...] = ABSENT
    terms, ozone_sha256 = SOURCE_TERMS, ""
    ozone_file = ozone_path(directory)
    ozone = ""
    if ozone_file.is_file():
        gases = (*gases, "O3") if "O3" not in gases else gases
        with ozone_file.open("rb") as handle:
            ozone_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
        ozone = (
            "; O3 cross-sections of Serdyuchenko, Gorshelev, Weber and Burrows "
            f"(doi:10.5281/zenodo.5793207, CC BY 4.0, sha256 {ozone_sha256}), vacuum "
            f"wavelengths, 1 nm means, 193 to 293 K, zero from {O3_ZERO_FROM_NM:g} nm"
        )
    elif "O3" in gases:
        ozone = "; O3 from a given engine"
    if "O3" in gases:
        absent = tuple(item for item in ABSENT if not item.startswith("O3"))
        terms = f"{SOURCE_TERMS} {O3_SOURCE_TERMS}"
    work = directory / "build" / _signature(grid, manifest, gases, wings, ozone_sha256)
    work.mkdir(parents=True, exist_ok=True)
    chunks = chunk_cells(grid)
    targets = [work / f"chunk_{c.start:05d}.npz" for c in chunks]
    todo = [(c, t) for c, t in zip(chunks, targets, strict=True) if not t.exists()]
    report(f"{len(chunks)} chunks, {len(chunks) - len(todo)} already done, {jobs} process(es)")

    began = time.monotonic()

    def finished(done: int) -> None:
        elapsed = time.monotonic() - began
        left = elapsed / done * (len(todo) - done)
        report(f"chunk {done}/{len(todo)}, {elapsed / 60:.1f} min, about {left / 60:.1f} left")
        progress(done, len(todo), left / 60)

    if jobs == 1:
        _start(make_engine, directory)
        for done, (cells, target) in enumerate(todo, 1):
            check()
            _run_chunk(grid, cells, target, gases)
            finished(done)
    elif todo:
        # One thread per process: the processes are the parallelism.
        for name in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[name] = "1"
        with ProcessPoolExecutor(
            jobs,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_start,
            initargs=(make_engine, directory),
        ) as pool:
            futures = [pool.submit(_run_chunk, grid, c, t, gases) for c, t in todo]
            try:
                for done, future in enumerate(as_completed(futures), 1):
                    future.result()
                    finished(done)
                    check()
            except BaseException:
                for future in futures:
                    future.cancel()
                raise

    parts: list[dict[str, NDArray[Any]]] = []
    for target in targets:
        with np.load(target, allow_pickle=False) as data:
            parts.append({name: data[name] for name in data.files})

    def joined(name: str, axis: int = -1) -> NDArray[Any]:
        return np.concatenate([p[name] for p in parts], axis=axis)

    entries = manifest["files"].values()
    dates = sorted({e[k] for e in entries for k in ("date", "extended") if k in e})
    table = GasTable(
        cell_edges_nm=grid.cell_edges_nm,
        point_cell=joined("point_cell"),
        wavelength_nm=joined("wavelength_nm"),
        weight=joined("weight"),
        pressure_hpa=grid.pressure_hpa,
        temperature_k=grid.temperature_k,
        water_mole_fraction=grid.water_mole_fraction,
        cross_section_cm2={gas: joined(f"cross_{gas}") for gas in gases},
        wavelength_medium="vacuum",
        provenance=(
            f"HITRAN lines and CIA downloaded {', '.join(dates) or 'unknown'}; SASKTRAN2 Voigt "
            f"lines cut at {WING_CM1:g} cm-1 (H2O: {wings}), no continuum; O2 CIA as a "
            f"pressure-proportional O2 "
            f"cross-section; {grid.step_cm1:g} cm-1 sampling; points by orss fit_cell; "
            f"build {work.name}, {datetime.datetime.now(tz=datetime.UTC).date().isoformat()}{ozone}"
        ),
        source_terms=terms,
        absent=absent,
        water_line_wings=wings,
    )
    path = directory / TABLE_NAME
    save_gas_table(table, path)
    reference, approximate = joined("reference"), joined("approximate")
    fit_error = joined("fit_error")
    held = io.BytesIO()
    np.savez_compressed(
        held,
        allow_pickle=False,
        reference=reference,
        approximate=approximate,
        fit_error=fit_error,
    )
    atomic_write(directory, "held_out.npz", held.getvalue(), overwrite=True)
    text = accuracy_report(grid.cell_edges_nm, reference, approximate)
    per_cell = np.diff(np.flatnonzero(np.diff(table.point_cell, prepend=-1, append=-1)))
    text += (
        f"\n{table.n_cells} cells, {table.n_points} points (at most {per_cell.max()} in a cell), "
        f"{path.stat().st_size / 1e6:.1f} MB.\nTraining error per cell: median "
        f"{np.median(fit_error):.4f}, max {fit_error.max():.4f}, above 0.004 in "
        f"{int((fit_error > 0.004).sum())} cells.\n"
    )
    atomic_write(directory, "accuracy.txt", text.encode(), overwrite=True)
    report(text)
    report(f"{path} written. {REDISTRIBUTION_NOTICE}")
    return path
