"""Execute a resolved run: render tile by tile, assemble in two passes, write the product.

The radiance cube on the spectral grid is never held whole. Transfer tiles and the band cubes
go to memory-mapped scratch files inside a staging directory; the output appears only when the
run is complete (:data:`SUMMARY_NAME` is written last).

Order of work: atmosphere tables (their sky shapes are what the renderer must integrate),
render (first pass of the assembly), assembly and instrument in full-width strips, writing.
"""

from __future__ import annotations

import json
import math
import os
import secrets
import shutil
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from orss import __version__
from orss.atmosphere.model import AtmosphereTables
from orss.core import SpectralGrid
from orss.errors import RenderError, RunOutputError
from orss.instrument import NO_DATA_DN, band_radiance, simulate_dn_block
from orss.io import BandTable, Layer, LayerKind, Product, Provenance, write_zarr
from orss.render.assembly import (
    Environment,
    EnvironmentAccumulator,
    ReflectanceBackground,
    assemble_block,
    environment_from,
)
from orss.render.transfer import TransferBlock
from orss.services.run.notes import key_notes, material_sources
from orss.services.run.plan import RunPlan
from orss.services.run.renderer import Renderer, RenderRequest, Window
from orss.specs.issues import Issue

__all__ = [
    "PRODUCT_NAME",
    "QUICKLOOK_NAME",
    "SUMMARY_NAME",
    "RunReport",
    "disk_bytes",
    "execute_run",
]

PRODUCT_NAME = "product.zarr"
QUICKLOOK_NAME = "quicklook.png"
SUMMARY_NAME = "summary.json"
_MARKER = "orss.run_output"

_STRIP_BYTES = 128 * 1024 * 1024
_GAMMA = 2.2
#: Least apparent reflectance shown as white: a dark scene stays dark, and a few bright things
#: among dark ground keep their colour.
_LOWEST_WHITE = 0.4
_TRUE_COLOUR_NM = (640.0, 550.0, 460.0)

Progress = Callable[[float, str], None]
TileOrder = Callable[[Sequence[Window]], Iterable[Window]]


@dataclass(frozen=True)
class RunReport:
    """What a run made. Paths are relative to ``output_dir``."""

    output_dir: Path
    product: str
    quicklook: str
    layers: tuple[str, ...]
    rows: int
    columns: int
    bands: int
    preview: bool
    renderer: str
    atmosphere: str
    warnings: tuple[str, ...]
    seconds: dict[str, float]
    #: the few limits that matter most, also in ``summary.json``
    notes: tuple[str, ...] = ()

    def lines(self) -> list[str]:
        """A short summary for a terminal."""
        what = "preview" if self.preview else "run"
        lines = [
            f"Simulated {what}: {self.columns} x {self.rows} pixels, {self.bands} bands",
            f"Cube:     {self.output_dir / self.product}  ({', '.join(self.layers)})",
            f"Picture:  {self.output_dir / self.quicklook}",
            f"Summary:  {self.output_dir / SUMMARY_NAME}",
            "Time:     "
            + ", ".join(f"{name} {value:.1f} s" for name, value in self.seconds.items()),
        ]
        if self.warnings:
            lines.append(f"Warnings ({len(self.warnings)}):")
            lines += [f"  - {text}" for text in self.warnings]
        if self.notes:
            lines.append("Before you rely on this picture:")
            lines += [f"  * {text}" for text in self.notes]
        return lines


def disk_bytes(plan: RunPlan, sky_bases: int = 6) -> int:
    """Upper estimate of the space a run needs while it works (scratch and output)."""
    pixels = plan.camera.rows * plan.camera.columns
    bands = plan.band_set.n_bands
    scratch = (1 + sky_bases) * plan.transfer_nm.size * 4
    spectral_layers = 4 * bands * 4 + 2 * bands  # radiance, two reflectances, DN, flags
    labels = 4 * len(plan.scene.labels.materials) + 32
    return pixels * (scratch + 2 * (spectral_layers + labels))


class _Clock:
    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}
        self._start = self._mark = time.perf_counter()

    def lap(self, name: str) -> None:
        now = time.perf_counter()
        self.seconds[name] = round(now - self._mark, 3)
        self._mark = now

    def total(self) -> None:
        self.seconds["total"] = round(time.perf_counter() - self._start, 3)


def _replaceable(output: Path, overwrite: bool) -> None:
    """Refuse an output directory that holds anything but, with ``overwrite``, an earlier run."""
    if output.is_symlink() or (output.exists() and not output.is_dir()):
        raise RunOutputError(f"{output} exists and is not a directory; choose another --output")
    if not output.exists() or not any(output.iterdir()):
        return
    marker = output / SUMMARY_NAME
    ours = False
    if marker.is_file() and not marker.is_symlink() and marker.stat().st_size < 10_000_000:
        try:
            ours = json.loads(marker.read_text(encoding="utf-8")).get("kind") == _MARKER
        except (ValueError, AttributeError):
            ours = False
    if not ours:
        raise RunOutputError(
            f"{output} is not empty and does not hold an earlier run; choose another --output"
        )
    if not overwrite:
        raise RunOutputError(f"{output} already holds a run; pass --overwrite to replace it")


def execute_run(
    plan: RunPlan,
    output_dir: str | os.PathLike[str],
    *,
    overwrite: bool = False,
    into_existing: bool = False,
    progress: Progress | None = None,
    check_cancelled: Callable[[], None] | None = None,
    tile_order: TileOrder | None = None,
) -> RunReport:
    """Run a plan and write its products.

    Args:
        plan: from :func:`~orss.services.run.plan.plan_run`.
        output_dir: a new or empty directory, or with ``overwrite`` an earlier run's.
        into_existing: keep ``output_dir`` itself (a job's directory) and move the results into
            it, the summary last, instead of renaming a finished directory into place.
        progress: called with a fraction in [0, 1] and what is happening.
        check_cancelled: called between tiles and strips; raises to stop the run.
        tile_order: reorders the render tiles (the result does not depend on it).

    Raises:
        RunOutputError: the output directory is in use, or there is not enough disk space.
    """
    output = Path(output_dir).resolve()
    if not into_existing:
        _replaceable(output, overwrite)
    output.parent.mkdir(parents=True, exist_ok=True)
    needed = disk_bytes(plan)
    free = shutil.disk_usage(output.parent).free
    if needed > free:
        raise RunOutputError(
            f"the run needs about {needed / 1e9:.1f} GB while it works and {output.parent} has "
            f"{free / 1e9:.1f} GB free; try --preview, a smaller camera or a coarser "
            "transfer_step_nm"
        )
    token = secrets.token_hex(4)
    staging = (
        output / f".partial-{token}"
        if into_existing
        else output.parent / f".{output.name}.partial-{token}"
    )
    staging.mkdir()
    try:
        report = _execute(plan, staging, output, progress, check_cancelled, tile_order)
        if into_existing:
            for name in (PRODUCT_NAME, QUICKLOOK_NAME, SUMMARY_NAME):
                (staging / name).replace(output / name)
            staging.rmdir()
        else:
            _replaceable(output, overwrite)
            old = None
            if output.exists():
                old = output.parent / f".{output.name}.old-{token}"
                output.replace(old)
            staging.replace(output)
            if old is not None:
                shutil.rmtree(old, ignore_errors=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    if progress:
        progress(1.0, "done")
    return report


def _memmap(path: Path, dtype: Any, shape: tuple[int, ...]) -> NDArray[Any]:
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


_TRUTH_LAYERS = {
    # output name: (renderer key, dtype, kind, unit, nodata)
    "instance_mask": ("instance_id", np.int32, LayerKind.MASK, "1", -1),
    "class_mask": ("class_index", np.int16, LayerKind.MASK, "1", -1),
    "material_id": ("material_index", np.int16, LayerKind.MASK, "1", -1),
    "abundance": ("abundance", np.float32, LayerKind.TRUTH, "1", None),
    "shadow_fraction": ("shadow_fraction", np.float32, LayerKind.TRUTH, "1", None),
    "height": ("height_m", np.float32, LayerKind.TRUTH, "m", None),
}


def _execute(
    plan: RunPlan,
    staging: Path,
    output: Path,
    progress: Progress | None,
    check_cancelled: Callable[[], None] | None,
    tile_order: TileOrder | None,
) -> RunReport:
    clock = _Clock()

    def tell(fraction: float, stage: str) -> None:
        if check_cancelled:
            check_cancelled()
        if progress:
            progress(fraction, stage)

    run = plan.bundle.run
    scratch = staging / "scratch"
    scratch.mkdir()
    rows, columns = plan.camera.rows, plan.camera.columns
    outputs: set[str] = {"instance_mask" if o == "instance_id" else o for o in run.outputs}

    tell(0.0, "computing the atmosphere")
    tables = plan.atmosphere.compute_tables()
    clock.lap("atmosphere")

    tell(0.1, "building the scene")
    geometry = plan.atmosphere.geometry
    renderer = plan.backend.prepare(
        plan.scene,
        RenderRequest(
            camera=plan.camera,
            solar_zenith_deg=geometry.solar_zenith_deg,
            solar_azimuth_deg=geometry.solar_azimuth_deg,
            sky_bases=tables.sky_bases,
            wavelength_nm=plan.transfer_nm,
            samples_per_pixel=plan.samples_per_pixel,
            seed=run.seed,
            surface_reflectance="surface_reflectance" in outputs,
        ),
    )
    transfer, truth, accumulator = _render(
        plan, renderer, scratch, len(tables.sky_bases), outputs, tell, tile_order
    )
    clock.lap("render")

    environment = _environment(plan, tables, accumulator)
    spectral = _assemble(plan, tables, environment, transfer, truth, scratch, outputs, tell)
    clock.lap("assembly")

    tell(0.95, "writing")
    stretch, quicklook = _quicklook(plan, tables, spectral["radiance"])
    Image.fromarray(quicklook, "RGB").save(staging / QUICKLOOK_NAME)
    labels = _labels(plan)
    provenance = _provenance(plan, environment, labels, stretch, renderer)
    layers = _layers(plan, spectral, truth, outputs)
    write_zarr(Product(layers, provenance), staging, PRODUCT_NAME)
    warnings = _warning_texts(plan, environment)
    warnings += [f"renderer: {text}" for text in renderer.provenance().get("issues", [])]
    materials = material_sources(plan.bundle)
    provenance_record = environment.provenance
    notes = key_notes(
        materials,
        sun_override=plan.sun_override,
        no_gas_absorption=provenance_record.gas_absorption.startswith("none")
        and plan.bundle.atmosphere.model.type != "none",
        synthetic_sun=provenance_record.solar_is_synthetic,
        image_surroundings=plan.surroundings is None
        and plan.bundle.atmosphere.model.type != "none",
        preview=plan.preview,
    )
    summary = {
        "kind": _MARKER,
        "schema_version": 0,
        "product": PRODUCT_NAME,
        "quicklook": QUICKLOOK_NAME,
        "quicklook_stretch": stretch,
        "layers": [layer.name for layer in layers],
        "rows": rows,
        "columns": columns,
        "bands": plan.band_set.n_bands,
        "preview": plan.preview,
        "input_documents_hash": provenance.input_documents_hash,
        "seed": str(run.seed),
        "labels": labels,
        "warnings": warnings,
        "key_warnings": list(notes),
        "materials": materials,
    }
    (staging / SUMMARY_NAME).write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    del layers, spectral, truth, transfer
    shutil.rmtree(scratch)
    clock.lap("writing")
    clock.total()
    return RunReport(
        output,
        PRODUCT_NAME,
        QUICKLOOK_NAME,
        tuple(summary["layers"]),  # type: ignore[arg-type]
        rows,
        columns,
        plan.band_set.n_bands,
        plan.preview,
        f"{plan.backend.name} {plan.backend.version}",
        environment.provenance.approximation,
        tuple(warnings),
        clock.seconds,
        notes,
    )


def _render(
    plan: RunPlan,
    renderer: Renderer,
    scratch: Path,
    bases: int,
    outputs: set[str],
    tell: Progress,
    tile_order: TileOrder | None,
) -> tuple[NDArray[Any], dict[str, NDArray[Any]], EnvironmentAccumulator]:
    rows, columns = plan.camera.rows, plan.camera.columns
    nodes = plan.transfer_nm.size
    transfer = _memmap(scratch / "transfer.npy", np.float32, (rows, columns, 1 + bases, nodes))
    materials = len(plan.scene.labels.materials)
    truth: dict[str, NDArray[Any]] = {}
    for name in sorted(outputs & set(_TRUTH_LAYERS)):
        _, dtype, *_ = _TRUTH_LAYERS[name]
        shape = (rows, columns, materials) if name == "abundance" else (rows, columns)
        truth[name] = _memmap(scratch / f"{name}.npy", dtype, shape)
    if "surface_reflectance" in outputs:
        truth["surface_reflectance"] = _memmap(
            scratch / "surface.npy", np.float32, (rows, columns, nodes)
        )
    accumulator = EnvironmentAccumulator((rows, columns))
    tiles = renderer.windows()
    order = tiles if tile_order is None else list(tile_order(tiles))
    workers = renderer.workers
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(order), workers):
            tell(
                0.1 + 0.7 * start / len(order),
                f"rendering tile {start + 1} of {len(order)}",
            )
            group = order[start : start + workers]
            for window, tile in zip(group, pool.map(renderer.render, group), strict=True):
                block = tile.transfer
                accumulator.add(block)
                where = (
                    slice(window.row, window.row + window.rows),
                    slice(window.column, window.column + window.columns),
                )
                transfer[(*where, 0)] = block.k_dir
                for j, k_sky in enumerate(block.k_sky):
                    transfer[(*where, 1 + j)] = k_sky
                for name, array in truth.items():
                    key = name if name == "surface_reflectance" else _TRUTH_LAYERS[name][0]
                    array[where] = tile.truth[key]
    return transfer, truth, accumulator


def _environment(
    plan: RunPlan, tables: AtmosphereTables, accumulator: EnvironmentAccumulator
) -> Environment:
    warnings: tuple[Issue, ...] = plan.warnings
    if plan.surroundings is None:
        return accumulator.finalize(tables, image_extent_m=plan.image_extent_m, warnings=warnings)
    surroundings = plan.bundle.run.surroundings
    assert surroundings is not None  # noqa: S101
    return environment_from(
        tables,
        ReflectanceBackground(
            name=surroundings.name or f"{surroundings.reflectance.type} spectrum of the run",
            wavelength_nm=plan.transfer_nm,
            reflectance=plan.surroundings,
        ),
        image_shape=(plan.camera.rows, plan.camera.columns),
        warnings=warnings,
    )


def _band_mean(spectrum: NDArray[Any], plan: RunPlan) -> NDArray[np.float64]:
    return band_radiance(spectrum, plan.grid, plan.band_set).mean_radiance_w_m2_sr_nm


def _to_grid(values: NDArray[Any], plan: RunPlan) -> NDArray[np.float64]:
    """``(..., nodes)`` on the transfer grid interpolated onto the spectral grid."""
    from orss.core import interpolate_array

    return interpolate_array(
        np.asarray(values, dtype=np.float64), SpectralGrid(plan.transfer_nm), plan.grid
    )


def _irradiance_factor(plan: RunPlan, tables: AtmosphereTables) -> NDArray[np.float64]:
    """``pi / (E_toa cos(solar zenith))`` per band: radiance to apparent reflectance."""
    irradiance = _band_mean(tables.solar_irradiance_toa_w_m2_nm, plan)
    return math.pi / (irradiance * tables.geometry.cos_solar_zenith)


def _assemble(
    plan: RunPlan,
    tables: AtmosphereTables,
    environment: Environment,
    transfer: NDArray[Any],
    truth: dict[str, NDArray[Any]],
    scratch: Path,
    outputs: set[str],
    tell: Progress,
) -> dict[str, NDArray[Any]]:
    """Band cubes, strip by strip over the full width (the detector's noise streams need it)."""
    rows, columns = plan.camera.rows, plan.camera.columns
    bands = plan.band_set.n_bands
    cubes: dict[str, NDArray[Any]] = {
        "radiance": _memmap(scratch / "radiance.npy", np.float32, (rows, columns, bands))
    }
    if "toa_reflectance" in outputs:
        cubes["toa_reflectance"] = _memmap(scratch / "toa.npy", np.float32, (rows, columns, bands))
    if "surface_reflectance" in outputs:
        cubes["surface_reflectance"] = _memmap(
            scratch / "surface_bands.npy", np.float32, (rows, columns, bands)
        )
    dn_seed = np.random.SeedSequence([plan.bundle.run.seed, 0x444E])
    factor = _irradiance_factor(plan, tables)
    step = max(1, _STRIP_BYTES // (columns * plan.grid.size * 8 * 4))
    for start in range(0, rows, step):
        tell(0.8 + 0.15 * start / rows, f"assembling rows {start + 1} to {min(rows, start + step)}")
        part = np.asarray(transfer[start : start + step], dtype=np.float64)
        block = TransferBlock(
            wavelength_nm=plan.transfer_nm,
            k_dir=part[:, :, 0],
            k_sky=np.moveaxis(part[:, :, 1:], 2, 0),
            row_offset=start,
        )
        radiance = assemble_block(block, tables, environment).radiance_w_m2_sr_nm
        # Rounding can leave a value an ulp below zero where nothing is lit.
        radiance = np.where(radiance < 0.0, 0.0, radiance)
        where = slice(start, start + radiance.shape[0])
        means = _band_mean(radiance, plan)
        cubes["radiance"][where] = means
        if "toa_reflectance" in cubes:
            cubes["toa_reflectance"][where] = means * factor
        if "surface_reflectance" in cubes:
            seen = truth["surface_reflectance"][where]
            cubes["surface_reflectance"][where] = _band_mean(_to_grid(seen, plan), plan)
        for name, cube in cubes.items():
            # No layer of these declares a no-data value, so a NaN here is a fault (a spectrum
            # that does not cover the run's wavelengths, say) and must not be written.
            if cube.dtype.kind == "f" and not np.isfinite(cube[where]).all():
                raise RenderError(
                    f"{name} came out with values that are not numbers in rows {start + 1} to "
                    f"{where.stop}; nothing was written. This is a fault in the simulator."
                )
        if plan.detector is not None:
            result = simulate_dn_block(
                radiance,
                plan.grid,
                plan.band_set,
                plan.detector,
                dn_seed,
                row_start=start,
            )
            if "dn" not in cubes:
                cubes["dn"] = _memmap(scratch / "dn.npy", result.dn.dtype, (rows, columns, bands))
                cubes["saturated"] = _memmap(
                    scratch / "saturated.npy", np.bool_, (rows, columns, bands)
                )
            cubes["dn"][where] = result.dn
            cubes["saturated"][where] = result.saturated
    return cubes


def _band_table(plan: RunPlan) -> BandTable:
    table = plan.bundle.sensor.band_table()
    return BandTable(
        tuple(b.center_nm for b in table),
        tuple(b.fwhm_nm for b in table),
        tuple(b.id for b in table),
    )


def _layers(
    plan: RunPlan,
    cubes: dict[str, NDArray[Any]],
    truth: dict[str, NDArray[Any]],
    outputs: set[str],
) -> tuple[Layer, ...]:
    bands = _band_table(plan)
    layers: list[Layer] = []
    if "radiance" in outputs:
        layers.append(
            Layer(
                "radiance",
                cubes["radiance"],
                LayerKind.RADIANCE,
                "W m-2 sr-1 nm-1",
                bands,
                description="At-sensor spectral radiance, band mean",
                copy=False,
            )
        )
    if "dn" in outputs:
        layers.append(
            Layer(
                "dn",
                cubes["dn"],
                LayerKind.DIGITAL_NUMBER,
                "DN",
                bands,
                NO_DATA_DN,
                "Digital numbers of one exposure",
                copy=False,
            )
        )
        layers.append(
            Layer(
                "saturated",
                cubes["saturated"],
                LayerKind.MASK,
                "1",
                bands,
                description="True where the detector or the converter saturated",
                copy=False,
            )
        )
    for name, text in (
        ("toa_reflectance", "Apparent reflectance at the sensor, pi L / (E_toa cos sun zenith)"),
        ("surface_reflectance", "Truth: mean albedo of the surfaces seen in the pixel"),
    ):
        if name in outputs:
            layers.append(
                Layer(
                    name,
                    cubes[name],
                    LayerKind.REFLECTANCE,
                    "1",
                    bands,
                    description=text,
                    copy=False,
                )
            )
    for name, (_, _, kind, unit, nodata) in _TRUTH_LAYERS.items():
        if name in truth:
            layers.append(Layer(name, truth[name], kind, unit, None, nodata, copy=False))
    return tuple(layers)


def _labels(plan: RunPlan) -> dict[str, Any]:
    names = plan.scene.labels
    return {
        "instance_mask": {str(i): name for i, name in sorted(names.instances.items())},
        "class_mask": {str(i): name for i, name in enumerate(names.classes)},
        "material_id": {str(i): name for i, name in enumerate(names.materials)},
        "abundance": list(names.materials),
    }


def _quicklook(
    plan: RunPlan, tables: AtmosphereTables, radiance: NDArray[Any]
) -> tuple[dict[str, Any], NDArray[np.uint8]]:
    """True colour: apparent reflectance, one linear stretch for all three, gamma."""
    centres = np.array([b.center_nm for b in plan.bundle.sensor.band_table()])
    chosen = [int(np.argmin(np.abs(centres - w))) for w in _TRUE_COLOUR_NM]
    factor = _irradiance_factor(plan, tables)[chosen]
    image = np.asarray(radiance[:, :, chosen], dtype=np.float64) * factor
    finite = image[np.isfinite(image)]
    white = max(float(np.percentile(finite, 99.0)), _LOWEST_WHITE) if finite.size else 1.0
    scaled = np.clip(np.nan_to_num(image / white), 0.0, 1.0) ** (1.0 / _GAMMA)
    pixels = np.floor(255.0 * scaled + 0.5).astype(np.uint8)
    pixels[~np.isfinite(image).all(axis=-1)] = (255, 0, 255)
    shown = zip(chosen, _TRUE_COLOUR_NM, strict=True)
    true_colour = all(abs(centres[i] - w) <= 40.0 for i, w in shown)
    stretch = {
        "description": (
            f"{'true' if true_colour else 'false'} colour: apparent reflectance at "
            f"{', '.join(f'{centres[i]:g}' for i in chosen)} nm (red, green, blue), 0 to "
            f"{white:.3f} (the 99th percentile of the three together, at least "
            f"{_LOWEST_WHITE:g}) shown with gamma {_GAMMA}; "
            "no atmospheric correction; magenta marks values that are missing"
        ),
        "white": round(white, 6),
        "gamma": _GAMMA,
        "wavelength_nm": [float(centres[i]) for i in chosen],
    }
    return stretch, pixels


def _warning_texts(plan: RunPlan, environment: Environment) -> list[str]:
    texts = [str(issue) for issue in environment.provenance.warnings]
    texts += [f"geometry: {text}" for text in plan.geometry_problems]
    return list(dict.fromkeys(texts))


def _clean(value: Any) -> Any:
    """Line breaks and control characters are not allowed in provenance text."""
    if isinstance(value, str):
        return "".join(ch if ch.isprintable() else " " for ch in value)
    if isinstance(value, dict):
        return {_clean(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    return value


def _provenance(
    plan: RunPlan,
    environment: Environment,
    labels: dict[str, Any],
    stretch: dict[str, Any],
    renderer: Renderer,
) -> Provenance:
    extra = {
        "acquisition": plan.bundle.acquisition.to_dict(),
        "assembly": environment.provenance.to_dict(),
        "surroundings": environment.provenance.environment,
        "labels": labels,
        # where a viewer's legend looks them up (orss.services.products)
        "class_names": {k: v for k, v in labels.items() if isinstance(v, dict)},
        "renderer": renderer.provenance(),
        "material_pack_sha256": plan.pack_sha256,
        "attributions": list(plan.attributions),
        "geometry_problems": list(plan.geometry_problems),
        "quicklook_stretch": stretch,
        "preview": plan.preview,
        "samples_per_pixel": plan.samples_per_pixel,
        "transfer_step_nm": float(plan.transfer_nm[1] - plan.transfer_nm[0]),
        "camera": {
            "rows": plan.camera.rows,
            "columns": plan.camera.columns,
            "nadir_gsd_m": plan.camera.nadir_gsd_m,
        },
        "versions": {
            "orss": __version__,
            "numpy": np.__version__,
            "PythonicDISORT": package_version("PythonicDISORT"),
        },
    }
    return Provenance(
        renderer_name=plan.backend.name,
        renderer_version=plan.backend.version,
        input_documents_hash=plan.input_hash(),
        seed=plan.bundle.run.seed,
        spectra=plan.spectra,
        extra=_clean(extra),
    )
