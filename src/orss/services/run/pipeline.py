"""The parts of a run, and the run that holds the whole image: render tile by tile, assemble in
two passes, write the product (:mod:`~orss.services.run.execute` chooses the way).

The radiance cube on the spectral grid is never held whole. Transfer tiles and the band cubes
go to memory-mapped scratch files inside a staging directory; the output appears only when the
run is complete (:data:`SUMMARY_NAME` is written last).

Order of work: atmosphere tables (their sky shapes are what the renderer must integrate),
render (first pass of the assembly), assembly and instrument in full-width strips, writing.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import threading
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from orss import __version__, _os, rust_core
from orss.atmosphere.model import AtmosphereTables
from orss.atmosphere.views import ViewNode, interpolate_tables
from orss.core import SpectralGrid
from orss.errors import ProductWriteError, RenderError, RunResourceError
from orss.instrument import (
    NO_DATA_DN,
    SensorBlur,
    band_photon_radiance,
    band_radiance,
    detector_pattern,
    pattern_record,
    simulate_dn_block,
    simulate_ratio_dn,
)
from orss.io import (
    BandTable,
    Layer,
    LayerKind,
    Product,
    Provenance,
    write_geotiff,
    write_zarr,
)
from orss.io._json import MAX_JSON_INT
from orss.render.assembly import (
    DIFFUSE_LIMIT_SR,
    ClippedTransfer,
    Environment,
    EnvironmentAccumulator,
    ReflectanceBackground,
    assemble_block,
    environment_from,
)
from orss.render.transfer import TransferBlock
from orss.render.view_assembly import ViewAssembler
from orss.render.view_geometry import (
    EARTH_RADIUS_M,
    frame_span_deg,
    off_nadir_deg,
    one_view_suffices,
    pixel_geometry,
    slant_range_m,
    sun_zenith_span_deg,
)
from orss.render.water_document import optics_note
from orss.scene.layered import class_spectra
from orss.scene.spec.models import SceneSpec, TableLayout
from orss.scene.terrain import resolution_statement
from orss.services.data_files import DataFile, gas_record, sun_record
from orss.services.run.accuracy import (
    NOISE_MIN_SAMPLES,
    VIEW_ERROR_WARNING,
    ViewAngleError,
    assembly_factors,
    noise_brief,
    noise_layer_description,
    noise_layer_name,
    noise_summary,
    noise_text,
    noise_wavelengths,
    view_angle_brief,
    view_angle_error,
    view_angle_text,
)
from orss.services.run.by_rows import picture_by_rows
from orss.services.run.colour import (
    GAMMA,
    LOWEST_WHITE,
    TRUE_COLOUR_NM,
    irradiance_factor,
    quicklook_bands,
)
from orss.services.run.credits import ATTRIBUTION_NAME, attribution_text
from orss.services.run.estimate import (
    STRIP_BYTES,
    VIEW_LAYERS,
    RunEstimate,
    gas_views_seconds,
    given_memory_limit_bytes,
    memory_budget_bytes,
)
from orss.services.run.fills import fill_brief, fill_note
from orss.services.run.georeference import map_position
from orss.services.run.live import LivePreview
from orss.services.run.materials import used_constants
from orss.services.run.notes import (
    ILLUSTRATIVE,
    Caveat,
    assumed_heights_note,
    brief_notes,
    glint_notes,
    key_notes,
    material_sources,
    opaque_vegetation,
    opaque_vegetation_text,
    plain_blur,
    plain_fills,
    plain_names,
    plain_noise,
    plain_terrain,
)
from orss.services.run.output import (
    MARKER,
    PICTURE_GEOTIFF_NAME,
    PRODUCT_NAME,
    QUICKLOOK_NAME,
    SUMMARY_NAME,
    written_files,
)
from orss.services.run.plan import RunPlan
from orss.services.run.product import free_disk_bytes
from orss.services.run.renderer import (
    Renderer,
    RenderRequest,
    RenderTile,
    Window,
    render_camera,
)
from orss.services.run.spatial import (
    Frame,
    blur_bands,
    blur_noise,
    detect_blurred,
    detect_blurred_ratio,
)
from orss.services.run.terrain import credit_notice
from orss.services.run.tiles import (
    TRUTH_DESCRIPTIONS,
    TRUTH_LAYERS,
    put_noise,
    put_transfer,
    relative_noise,
    trace_tiles,
    transfer_block,
    truth_key,
    view_assembler,
)
from orss.services.run.views import FrameViews, frame_views
from orss.services.run.water import (
    black_bands_note,
    fluorescence_note,
    other_renderer_notes,
    water_brief,
    water_credit,
    water_record,
)
from orss.truth.names import compact_instance_labels

__all__ = [
    "PRODUCT_NAME",
    "QUICKLOOK_NAME",
    "SUMMARY_NAME",
    "RunReport",
    "check_resources",
]

#: What a layer is, where its name could be taken for something else.
LAYER_NOTES = {
    "surface_reflectance": (
        "surface_reflectance is the albedo of the materials each pixel sees, not the apparent "
        "reflectance of the image: shadow, shading and slopes are not in it. On glass and bare "
        "metal it is the reflectance at normal incidence (glass: pane and interior), not an "
        "albedo."
    ),
}
#: The same in everyday words, for a viewer.
PLAIN_LAYER_NOTES = {
    "surface_reflectance": (
        "Reflectance is what each surface itself reflects, without shadow, shading or slope. On "
        "glass and bare metal it is the value seen straight on."
    ),
}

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
    #: the notes as a terminal shows them: short, the most important first
    brief: tuple[str, ...] = ()
    #: warnings that are not in ``summary.json`` (they arose after it was written)
    late_warnings: tuple[str, ...] = ()
    #: the notes with the code and severity of each
    caveats: tuple[Caveat, ...] = ()
    #: where the image is on the map, one line; empty for a scene without a place
    place: str = ""

    def lines(self, *, verbose: bool = False) -> list[str]:
        """The summary for a terminal: the short notes, where the full text is, and last the
        picture and how to look closer. ``verbose`` adds every warning, every note in full and
        the time of each stage."""
        what = "preview" if self.preview else "run"
        total = self.seconds.get("total")
        lines = [
            f"Simulated {what}: {self.columns} x {self.rows} pixels, {self.bands} bands"
            + ("" if total is None else f", in {total:.0f} s")
        ]
        lines += [f"  ! {text}" for text in self.late_warnings]
        if verbose:
            lines.append(
                "Time:     "
                + ", ".join(f"{name} {value:.1f} s" for name, value in self.seconds.items())
            )
            if self.warnings:
                lines.append(f"Warnings ({len(self.warnings)}):")
                lines += [f"  - {text}" for text in self.warnings]
            if self.notes:
                lines.append("Before you rely on this picture:")
                lines += [f"  * {text}" for text in self.notes]
        elif self.brief:
            lines.append("Before you rely on this picture:")
            lines += [f"  * {text}" for text in self.brief]
        summary = self.output_dir / SUMMARY_NAME
        hint = "" if verbose else " (--verbose prints them)"
        cube = self.output_dir / self.product
        lines += [
            f"All {len(self.warnings)} warnings, with their sources, and the notes in full: "
            f"{summary}{hint}",
            f"Cube:    {cube}",
            f"         layers: {', '.join(self.layers)}",
            "Closer:  in Python, orss.io.read_zarr(<cube>)[<layer>][row, column] gives a pixel's "
            'spectrum or label; summary.json "labels" names the ids',
            f"Picture: {self.output_dir / self.quicklook}",
        ]
        if self.place:
            lines.insert(1, f"Place:   {self.place}")
            if "no map" not in self.place:
                lines.append(f"Map:     {self.output_dir / PICTURE_GEOTIFF_NAME}")
        return lines


def check_resources(estimate: RunEstimate, output: Path) -> None:
    """Refuse a run that would run out of memory or disk, before anything slow starts.

    Raises:
        RunResourceError: saying what is needed and what there is.
    """
    budget = memory_budget_bytes()
    if estimate.memory_bytes > budget:
        given = given_memory_limit_bytes() is not None
        # under a given limit the figure is that of the leanest plan: what would do
        enough = (
            f", even tracing one tile at a time: a limit of "
            f"{math.ceil(estimate.memory_bytes / 1e8) / 10:.1f} GB would do"
            if given
            else ""
        )
        source = (
            "ORSS_MEMORY_BUDGET_GB" if given else "80 % of this machine, or ORSS_MEMORY_BUDGET_GB"
        )
        raise RunResourceError(
            f"the run needs about {estimate.memory_bytes / 1e9:.1f} GB of memory and the limit "
            f"is {budget / 1e9:.1f} GB ({source}){enough}"
            f"{_lighter_scene(estimate, budget) or _FEWER_PATHS}"
        )
    free = free_disk_bytes(output)
    if estimate.disk_bytes > free:
        raise RunResourceError(
            f"the run needs about {estimate.disk_bytes / 1e9:.1f} GB of disk while it works and "
            f"{free / 1e9:.1f} GB is free where its output goes"
        )


#: what to lower where nothing in the scene document stands out
_FEWER_PATHS = "; fewer samples_per_pixel or a smaller image needs less"
#: a written-out copy of a triangle while traced, and a mesh's triangle as read, bytes
#: (orss.render.renderer)
_TRIANGLE_BYTES, _MESH_TRIANGLE_BYTES = 200, 350


def _lighter_scene(estimate: RunEstimate, budget: int) -> str:
    """What to lower in the scene document, and by about how much, where its terrain or its
    objects are what is big; empty otherwise. Starts with a semicolon, to follow the figures."""
    ground = ""
    if estimate.terrain_bytes > 0.2 * estimate.memory_bytes:
        ground = (
            f"the terrain takes up to {estimate.terrain_bytes / 1e9:.1f} GB: set "
            "ground.elevation.surface to facets or lower its max_triangles"
        )
    ground = f"; {ground}" if ground else ""
    if estimate.heaviest is None:
        return ground
    name, copies, triangles = estimate.heaviest
    held = triangles * _TRIANGLE_BYTES + triangles // copies * _MESH_TRIANGLE_BYTES
    if held < 0.2 * estimate.memory_bytes:
        return ground
    a_copy = triangles / copies * _TRIANGLE_BYTES
    fewer = math.ceil((estimate.memory_bytes - budget) / a_copy)
    what = ground + (
        f"; '{name}' is the largest part of the scene ({copies} copies, "
        f"{triangles / 1e6:.1f} million triangles, {held / 1e9:.1f} GB): "
    )
    if fewer < copies:
        return (
            what + f"lower its number (a recipe's trees or bays) by about {fewer} of {copies} "
            f"({100 * fewer / copies:.0f} %)"
        )
    return f"{what}removing it alone is not enough; use a model with fewer triangles too"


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


def _interruptible[T](work: Callable[[], T], check: Callable[[], None] | None) -> T:
    """``work()``, calling ``check`` while it runs. When ``check`` raises, the work is left to
    finish on a thread that does not keep the process alive."""
    if check is None:
        return work()
    done: list[T] = []
    failed: list[BaseException] = []

    def run() -> None:
        try:
            done.append(work())
        except BaseException as exc:  # carried to the caller
            failed.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    while thread.is_alive():
        thread.join(0.2)
        check()
    if failed:
        raise failed[0]
    return done[0]


def _memmap(path: Path, dtype: Any, shape: tuple[int, ...]) -> NDArray[Any]:
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


@dataclass(frozen=True)
class _Simulated:
    """What the slow part made, still on disk in the scratch directory."""

    tables: AtmosphereTables
    #: the control grid of a wide frame; None where one view serves the whole frame, then
    #: ``one_view_reason`` says why if the frame is too wide for that
    views: FrameViews | None
    one_view_reason: str | None
    environment: Environment
    spectral: dict[str, NDArray[Any]]
    truth: dict[str, NDArray[Any]]
    renderer: Renderer
    view_angle: ViewAngleError | None
    #: relative sampling noise ``(rows, cols, K)`` at ``noise_nm``; None without an estimate
    noise: NDArray[np.float32] | None
    noise_nm: tuple[float, ...]
    shadow_fraction: NDArray[np.float32] | None
    #: what the adjacency mean left out of glints; None for a scene without glass or metal
    clipped: ClippedTransfer | None = None


@dataclass(frozen=True)
class _Prepared:
    """What is ready before the first tile is traced."""

    outputs: set[str]
    tables: AtmosphereTables
    views: FrameViews | None
    nodes: dict[ViewNode, AtmosphereTables]
    one_view_reason: str | None
    view_angle: ViewAngleError | None
    noise_nm: tuple[float, ...]
    renderer: Renderer


def _prepare(
    plan: RunPlan,
    clock: _Clock,
    tell: Progress,
    check_cancelled: Callable[[], None] | None,
) -> _Prepared:
    """The atmosphere's tables and the scene, ready to be traced."""
    outputs = _outputs(plan)
    views, one_view_reason = frame_views(plan)
    tell(0.0, _atmosphere_stage(plan, views))
    nodes: dict[ViewNode, AtmosphereTables] = {}
    view_angle = None
    if views is None:
        tables = _interruptible(plan.atmosphere.compute_tables, check_cancelled)
        view_angle = _interruptible(
            lambda: view_angle_error(
                plan.atmosphere_bundle or plan.bundle,
                plan.solar_1au,
                render_camera(plan.camera),
                [b.center_nm for b in plan.bundle.sensor.band_table()],
            ),
            check_cancelled,
        )
    else:
        wanted = views.nodes
        nodes = _interruptible(lambda: plan.atmosphere.compute_view_tables(wanted), check_cancelled)
        # what has one view (the environment, the sky's bases, the noise) takes the centre's
        tables = interpolate_tables(nodes, *views.centre)
    clock.lap("atmosphere")
    tell(0.1, "building the scene")
    geometry = plan.atmosphere.geometry
    noise_nm = _noise_wavelengths(plan)
    renderer = plan.backend.prepare(
        plan.scene,
        RenderRequest(
            camera=plan.traced_camera,
            solar_zenith_deg=geometry.solar_zenith_deg,
            solar_azimuth_deg=geometry.solar_azimuth_deg,
            sky_bases=tables.sky_bases,
            wavelength_nm=plan.transfer_nm,
            samples_per_pixel=plan.samples_per_pixel,
            shadow_splits=plan.bundle.run.shadow_splits,
            seed=plan.bundle.run.seed,
            surface_reflectance="surface_reflectance" in outputs,
            noise_wavelength_nm=noise_nm,
            earth_sun_distance_au=geometry.earth_sun_distance_au,
            shadows_covered=plan.ground is not None and plan.ground.shadows_covered,
            check_cancelled=check_cancelled,
            noise_independent=plan.bundle.run.noise_independent,
            water_depth=bool(outputs & TRUTH_DESCRIPTIONS.keys()),
            workers=plan.estimate.tiles_in_flight,
            history_budget_bytes=plan.estimate.history_budget_bytes,
        ),
    )
    return _Prepared(outputs, tables, views, nodes, one_view_reason, view_angle, noise_nm, renderer)


def _simulate(
    plan: RunPlan,
    scratch: Path,
    clock: _Clock,
    tell: Progress,
    check_cancelled: Callable[[], None] | None,
    tile_order: TileOrder | None,
    live: LivePreview | None,
) -> _Simulated:
    """Atmosphere, render, assembly and instrument."""
    made = _prepare(plan, clock, tell, check_cancelled)
    outputs, noise_nm, renderer, tables = made.outputs, made.noise_nm, made.renderer, made.tables
    views, nodes = made.views, made.nodes
    one_view_reason, view_angle = made.one_view_reason, made.view_angle
    frame = Frame(plan.camera.rows, plan.camera.columns, plan.margin_px)
    transfer, truth, accumulator, samples = _render(
        plan,
        renderer,
        scratch,
        len(tables.sky_bases),
        outputs,
        tell,
        check_cancelled,
        tile_order,
        None if live is None else live.started(renderer, tables),
    )
    clock.lap("render")
    if live is not None:
        live.stage("finishing")

    environment = _environment(plan, tables, accumulator)
    assembler = view_assembler(nodes, tables, views, environment)
    if plan.blur is None:
        spectral = _assemble(
            plan, tables, environment, assembler, transfer, truth, scratch, outputs, tell
        )
    else:
        spectral = _assemble_blurred(
            plan,
            plan.blur,
            frame,
            tables,
            environment,
            assembler,
            transfer,
            truth,
            scratch,
            outputs,
            tell,
        )
        if samples is not None:
            samples = _blur_noise(plan, plan.blur, frame, samples, noise_nm, scratch, tell)
    noise = None
    if samples is not None:
        noise = _noise(plan, tables, environment, samples, noise_nm, scratch)
    clock.lap("assembly")
    return _Simulated(
        tables,
        views,
        one_view_reason,
        environment,
        spectral,
        truth,
        renderer,
        view_angle,
        noise,
        noise_nm,
        None if samples is None else samples.shadow_fraction,
        accumulator.clipped(),
    )


def _noise_wavelengths(plan: RunPlan) -> tuple[float, ...]:
    if not plan.bundle.run.noise_estimate:
        return ()
    return noise_wavelengths(plan.grid.wavelength_nm, plan.samples_per_pixel)


@dataclass(frozen=True)
class _NoiseScratch:
    """The renderer's independent estimates for the whole image, and where the shadows are."""

    transfer: NDArray[np.float32]  # (rows, cols, groups, 1 + bases, K)
    shadow_fraction: NDArray[np.float32]  # (rows, cols)


def _noise(
    plan: RunPlan,
    tables: AtmosphereTables,
    environment: Environment,
    samples: _NoiseScratch,
    wavelength_nm: tuple[float, ...],
    scratch: Path,
) -> NDArray[np.float32]:
    """Standard error of the radiance relative to it, strip by strip."""
    factors = assembly_factors(tables, environment, plan.transfer_nm, wavelength_nm)
    rows, columns = plan.camera.rows, plan.camera.columns
    out = _memmap(scratch / "noise.npy", np.float32, (rows, columns, len(wavelength_nm)))
    step = max(1, STRIP_BYTES // (samples.transfer[0].size * 8))
    for start in range(0, rows, step):
        out[start : start + step] = relative_noise(
            samples.transfer[start : start + step], factors, wavelength_nm
        )
    return out


def _atmosphere_stage(plan: RunPlan, views: FrameViews | None) -> str:
    """What the atmosphere step is about to do, said before the wait."""
    cached = (
        plan.atmosphere.tables_are_cached()
        if views is None
        else plan.atmosphere.view_tables_are_cached(views.nodes)
    )
    if cached:
        return "reading the atmosphere from the cache"
    if plan.atmosphere.gas_table_sha256 is None:
        return "computing the atmosphere"
    if views is not None:
        span_nm = plan.grid.wavelength_nm[-1] - plan.grid.wavelength_nm[0]
        seconds = 2.0 + gas_views_seconds(float(span_nm), len(views.nodes))
        return (
            f"computing the atmosphere with gas absorption for {len(views.nodes)} views (about "
            f"{seconds:.0f} s the first time; cached afterwards)"
        )
    return (
        "computing the atmosphere with gas absorption (up to half a minute the first time; "
        "cached afterwards)"
    )


def _outputs(plan: RunPlan) -> set[str]:
    outputs: set[str] = {
        "instance_mask" if o == "instance_id" else o for o in plan.bundle.run.outputs
    }
    # on terrain the height layer is above the ground, so the ground's own goes with it
    if plan.ground is not None and "height" in outputs:
        outputs.add("ground_elevation")
    return outputs


def _write(
    plan: RunPlan, made: _Simulated, staging: Path, output: Path, clock: _Clock
) -> RunReport:
    """The picture, the product and, last, the summary."""
    glinting = None if made.clipped is None else made.clipped.glinting
    stretch, quicklook = _quicklook(plan, made.tables, made.spectral["radiance"], glinting)
    layers = _layers(plan, made.spectral, made.truth, _outputs(plan))
    layers += _noise_layers(made.noise, made.noise_nm, plan.bundle.run.noise_independent)
    layers += _view_layers(plan, made, staging / "scratch")
    split = None
    if made.noise is not None:
        assert made.shadow_fraction is not None  # noqa: S101 - kept with the noise
        split = noise_summary(
            [made.noise[:, :, i] for i in range(len(made.noise_nm))], made.shadow_fraction
        )

    def write(provenance: Provenance, georeference: dict[str, Any] | None) -> None:
        write_zarr(Product(layers, provenance, georeference), staging, PRODUCT_NAME)

    names = tuple(layer.name for layer in layers)
    seen: set[int] = set()
    if plan.bundle.scene.scatter and "instance_mask" in made.truth:
        seen = set(np.unique(made.truth["instance_mask"]).tolist())
    return _describe(
        plan, made, staging, output, clock, stretch, quicklook, names, None, split, write,
        seen_instances=seen,
    )  # fmt: skip


@contextlib.contextmanager
def _writing(output: Path) -> Iterator[None]:
    """A full disk, or another refusal of the operating system, as the product's own error."""
    try:
        yield
    except OSError as exc:
        raise ProductWriteError(
            f"writing the run's results for {_os.shown(output)} failed: "
            f"{exc.strerror or exc}; nothing was written"
        ) from exc


def _describe(
    plan: RunPlan,
    made: _Simulated,
    staging: Path,
    output: Path,
    clock: _Clock,
    stretch: dict[str, Any],
    quicklook: NDArray[np.uint8],
    layer_names: tuple[str, ...],
    saturated_glinting: int | None,
    noise_split: dict[str, dict[str, Any]] | None,
    write_product: Callable[[Provenance, dict[str, Any] | None], None],
    first_pass: tuple[dict[str, Any], str | None] | None = None,
    streamed: bool = False,
    seen_instances: Collection[int] = (),
) -> RunReport:
    """The picture, the product (by ``write_product``) and, last, the summary."""
    environment = made.environment
    with _writing(output):
        Image.fromarray(quicklook, "RGB").save(staging / QUICKLOOK_NAME)
    labels = _labels(plan, seen_instances)
    materials = material_sources(plan.bundle)
    provenance = _provenance(plan, made, labels, stretch, materials)
    glint = _glint_record(plan, made, saturated_glinting)
    if glint is not None:
        provenance = replace(provenance, extra={**provenance.extra, "glint": _clean(glint)})
    # a streamed run lit by a first pass: what it was and how far off it can be
    surroundings_note = None
    if first_pass is not None:
        record_of_pass, surroundings_note = first_pass
        provenance = replace(
            provenance,
            extra={**provenance.extra, "surroundings_first_pass": record_of_pass},
        )
    position = map_position(plan)
    georeference = None if position is None else position.record
    write_product(provenance, georeference)
    if georeference is not None:
        with _writing(output):
            write_geotiff(
                staging / PICTURE_GEOTIFF_NAME,
                quicklook,
                georeference,
                description="ORSS true-colour picture (the quicklook.png values)",
                rgb=True,
            )
    elevation = None
    if plan.ground is not None and (notice := credit_notice(plan.ground.credit)) is not None:
        elevation = (notice, plan.ground.surface.source_sha256)
    credit = attribution_text(
        plan.credits,
        plan.spectra,
        plan.attributions,
        used_constants(plan.bundle.expanded_scene),
        data=plan.bundle.scene.provenance,
        elevation=elevation,
        data_files=_data_files(plan, made),
        water=None if plan.scene.water is None else water_credit(plan.bundle.scene.water),
    )
    if credit:
        with _writing(output):
            (staging / ATTRIBUTION_NAME).write_text(credit, encoding="utf-8", newline="\n")
    warnings = _warning_texts(plan, environment) + _flat_earth_warnings(plan)
    if made.one_view_reason is not None:
        warnings.append(
            f"atmosphere: one view is used for the whole of this wide frame: {made.one_view_reason}"
        )
    warnings += [f"renderer: {text}" for text in made.renderer.provenance().get("issues", [])]
    off_axis = made.view_angle
    if off_axis is not None and abs(off_axis.error) > VIEW_ERROR_WARNING:
        warnings.append(view_angle_text(off_axis))
    record = environment.provenance
    clear = plan.bundle.atmosphere.model.type == "none"
    caveats = key_notes(
        materials,
        sun_override=plan.sun_override,
        no_gas_absorption=record.gas_absorption.startswith("none") and not clear,
        gas_absent=plan.atmosphere.gas_table_absent,
        synthetic_sun=record.solar_is_synthetic,
        image_surroundings=plan.surroundings is None and not clear,
        preview=plan.preview,
    )
    if plan.bundle.scene.water is not None:
        water = plan.bundle.scene.water
        caveats = (*caveats, Caveat("water", optics_note(water), "caution"))
        centres = [b.center_nm for b in plan.bundle.sensor.band_table()]
        if dark_peak := fluorescence_note(water, centres):
            caveats = (*caveats, Caveat("water_fluorescence", dark_peak))
    if swallowed := black_bands_note(plan.bundle):
        caveats = (*caveats, Caveat("water_black", swallowed))
    if heights := assumed_heights_note(plan.bundle.scene):
        caveats = (*caveats, Caveat("assumed_heights", heights))
    if opaque := opaque_vegetation(plan.bundle.expanded_scene):
        text = opaque_vegetation_text(opaque)
        plain = (
            f"Leaves that have made-up colours let no light through, so they look too dark in "
            f"near infrared: {plain_names(opaque)}."
        )
        caveats = (*caveats, Caveat("opaque_leaves", text, "caution", plain))
        warnings.append(opaque_vegetation_text(opaque))
    if surroundings_note is not None:
        plain = surroundings_note.replace(
            "State `surroundings` in the run to avoid it.",
            "Naming the surroundings in the run avoids it.",
        )
        caveats = (
            *caveats,
            Caveat("surroundings_first_pass", surroundings_note, "caution", plain),
        )
        warnings.append(surroundings_note)
    if off_axis is not None and abs(off_axis.error) > VIEW_ERROR_WARNING:
        angle = view_angle_text(off_axis).capitalize() + "."
        caveats = (*caveats, Caveat("one_view_angle", angle))
    sampling_noise, noisy = _sampling_noise(plan, made.noise_nm, noise_split)
    if noisy:
        caveats = (*caveats, Caveat("noise", noisy, plain=plain_noise(noisy)))
    bands = plan.bundle.sensor.band_table()
    if filled := fill_note(plan.gap_fills, bands, plan.camera.altitude_m):
        caveats = (*caveats, Caveat("filled_spectra", filled, plain=plain_fills(filled)))
    brief = brief_notes(
        filled=fill_brief(plan.gap_fills, bands),
        preview=plan.preview,
        sun=None
        if plan.sun_override is None
        else (
            plan.atmosphere.geometry.solar_zenith_deg,
            plan.atmosphere.geometry.solar_azimuth_deg,
        ),
        layout=plan.geometry_problems,
        renderer=other_renderer_notes(made.renderer.provenance().get("issues", [])),
        opaque=opaque_vegetation(plan.bundle.expanded_scene),
        noise=_noise_brief(plan, sampling_noise),
        materials=materials,
        no_gas_absorption=record.gas_absorption.startswith("none") and not clear,
        synthetic_sun=record.solar_is_synthetic,
        image_surroundings=plan.surroundings is None and not clear,
        view_angle=view_angle_brief(off_axis)
        if off_axis is not None and abs(off_axis.error) > VIEW_ERROR_WARNING
        else None,
        surface_reflectance="surface_reflectance" in layer_names,
    )
    if plan.bundle.scene.water is not None:
        sun_deg = plan.atmosphere.geometry.solar_zenith_deg
        brief = (*brief, water_brief(plan.bundle.scene.water, sun_deg))
    if swallowed:
        brief = (*brief, swallowed)
    if plan.blur_warnings:
        sharper = "; ".join(issue.message for issue in plan.blur_warnings)
        caveats = (
            *caveats,
            Caveat("blur", f"Sharpness: {sharper}.", plain=plain_blur(f"Sharpness: {sharper}.")),
        )
        brief = (*brief, "Sharpness: not all of the sensor's blur is known or modelled.")
    if glint is not None:
        full, short = glint_notes(glint)
        caveats = (*caveats, Caveat("glint", full))
        brief = (*brief, short)
    layer_notes = {n: t for n, t in LAYER_NOTES.items() if n in layer_names}
    caveats = (
        *caveats,
        *(Caveat(f"layer_{n}", t, plain=PLAIN_LAYER_NOTES[n]) for n, t in layer_notes.items()),
    )
    # which elevation the ground is, then shadows that may be missing, where the user looks first
    elevation = getattr(plan.bundle.scene.ground, "elevation", None)
    if plan.ground is not None and elevation is not None:
        said = resolution_statement(plan.ground.surface, elevation.path, plan.camera.nadir_gsd_m)
        plain = resolution_statement(
            plan.ground.surface, elevation.path, plan.camera.nadir_gsd_m, name_file=False
        )
        caveats = (*caveats, Caveat("terrain_elevation", said, plain=plain))
        brief = (*brief, said)
    if plan.ground is not None:
        for code, note in (
            ("terrain_shadows", plan.ground.shadow_note),
            ("terrain_heights", plan.ground.height_note),
        ):
            if note is not None:
                caveats = (*caveats, Caveat(code, note, "caution", plain_terrain(note)))
                brief = (*brief, note)
    if surroundings_note is not None:
        brief = (*brief, surroundings_note)
    if position is not None and position.warning is not None:
        caveats = (*caveats, Caveat("map_position", position.warning, "caution"))
        brief = (*brief, position.warning)
        warnings.append(position.warning)
    notes = tuple(c.text for c in caveats)
    written = [f for f in written_files(staging) if not f.startswith("scratch/")]
    summary = {
        "kind": MARKER,
        "schema_version": 0,
        "product": PRODUCT_NAME,
        "quicklook": QUICKLOOK_NAME,
        "quicklook_stretch": stretch,
        "layers": list(layer_names),
        "rows": plan.camera.rows,
        "columns": plan.camera.columns,
        "bands": plan.band_set.n_bands,
        "preview": plan.preview,
        "input_documents_hash": provenance.input_documents_hash,
        "seed": str(plan.bundle.run.seed),
        "labels": labels,
        "warnings": warnings,
        "key_warnings": list(notes),
        "materials": materials,
        "layer_notes": layer_notes,
        "view_angle_error": None if off_axis is None else dataclasses.asdict(off_axis),
        "sampling_noise": sampling_noise,
        **({} if glint is None else {"glint": glint}),
        **({} if first_pass is None else {"surroundings_first_pass": first_pass[0]}),
        # only for a run written as its tiles came, and only for a blurred run, so that other
        # summaries are as before
        **({"streamed": True} if streamed else {}),
        # only for a detector with a fixed pattern, so that other summaries are as before
        **_fixed_pattern_record(plan),
        # only with noise by ratio, so that other summaries are as before
        **_ratio_record(plan, made.tables),
        **({"blur_mtf": list(plan.blur_mtf)} if plan.blur else {}),
        # exactly what --overwrite may remove
        "files": sorted([*written, SUMMARY_NAME]),
    }
    if plan.ground is not None:
        summary["terrain"] = plan.ground.record()
    # absent for a scene without a place, so that other summaries are as before
    if georeference is not None:
        summary["georeference"] = georeference
    # said only when it is not the flattened one, so that other summaries stay as they were
    intersector = made.renderer.provenance().get("intersector")
    if intersector == "embree-instanced":
        summary["intersector"] = intersector
    with _writing(output):
        (staging / SUMMARY_NAME).write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
    clock.lap("writing")
    clock.total()
    return RunReport(
        output,
        PRODUCT_NAME,
        QUICKLOOK_NAME,
        layer_names,
        plan.camera.rows,
        plan.camera.columns,
        plan.band_set.n_bands,
        plan.preview,
        f"{plan.backend.name} {plan.backend.version}",
        environment.provenance.approximation,
        tuple(warnings),
        clock.seconds,
        notes,
        brief,
        late_warnings=_python_loop_line(made.renderer.provenance()),
        caveats=caveats,
        place="" if position is None else position.text,
    )


def _python_loop_line(provenance: dict[str, Any]) -> tuple[str, ...]:
    """One line for a terminal where ``ORSS_CORE=rust`` asked for the Rust loop and the run
    was traced in Python. Under ``auto`` the Python tracer is expected, so nothing is said."""
    needed = provenance.get("tracer", {}).get("not_in_the_rust_loop", [])
    if not needed or rust_core.choice() != "rust":
        return ()
    return (f"Traced in Python: the Rust loop does not do {', '.join(needed)}.",)


def _render(
    plan: RunPlan,
    renderer: Renderer,
    scratch: Path,
    bases: int,
    outputs: set[str],
    tell: Progress,
    check_cancelled: Callable[[], None] | None,
    tile_order: TileOrder | None,
    live: LivePreview | None,
) -> tuple[NDArray[Any], dict[str, NDArray[Any]], EnvironmentAccumulator, _NoiseScratch | None]:
    rows, columns = plan.camera.rows, plan.camera.columns
    frame = Frame(rows, columns, plan.margin_px)
    traced = (plan.traced_camera.rows, plan.traced_camera.columns)
    nodes = plan.transfer_nm.size
    transfer = _memmap(scratch / "transfer.npy", np.float32, (*traced, 1 + bases, nodes))
    materials = len(plan.scene.labels.materials)
    truth: dict[str, NDArray[Any]] = {}
    # the view layers are measured to the surface each pixel sees
    needed = set(outputs)
    if outputs & set(VIEW_LAYERS):
        needed |= {"height"} if plan.ground is None else {"height", "ground_elevation"}
    for name in sorted(needed & set(TRUTH_LAYERS)):
        _, dtype, *_ = TRUTH_LAYERS[name]
        shape = (rows, columns, materials) if name == "abundance" else (rows, columns)
        truth[name] = _memmap(scratch / f"{name}.npy", dtype, shape)
    if "surface_reflectance" in outputs:
        truth["surface_reflectance"] = _memmap(
            scratch / "surface.npy", np.float32, (rows, columns, nodes)
        )
    accumulator = EnvironmentAccumulator((rows, columns), diffuse_limit=plan.diffuse_limit)
    noise: _NoiseScratch | None = None
    tiles = renderer.windows()
    order = tiles if tile_order is None else list(tile_order(tiles))
    workers = renderer.workers
    render = renderer.render if live is None else live.watch(renderer.render)

    def take(window: Window, tile: RenderTile) -> None:
        nonlocal noise
        where = _slices(window)
        put_transfer(transfer, tile.transfer, where)
        if tile.noise is not None:
            if noise is None:
                groups, k = len(tile.noise.k_dir), tile.noise.k_dir.shape[-1]
                noise = _NoiseScratch(
                    _memmap(
                        scratch / "noise_transfer.npy",
                        np.float32,
                        (*traced, groups, 1 + bases, k),
                    ),
                    _memmap(scratch / "shadow.npy", np.float32, (rows, columns)),
                )
            put_noise(noise.transfer, tile.noise, where)
        # the surroundings and the truth are the frame's own
        cropped = frame.crop(window, tile)
        if cropped is None:
            return
        inside, framed = _slices(cropped[0]), cropped[1]
        accumulator.add(framed.transfer)
        if noise is not None:
            noise.shadow_fraction[inside] = framed.truth["shadow_fraction"]
        for name, array in truth.items():
            array[inside] = framed.truth[truth_key(name)]

    def before(done: int) -> None:
        tell(0.1 + 0.7 * done / len(order), f"rendering tile {done + 1} of {len(order)}")

    trace_tiles(render, order, workers, check_cancelled, take, before)
    return transfer, truth, accumulator, noise


def _glint_record(
    plan: RunPlan, made: _Simulated, saturated: int | None = None
) -> dict[str, Any] | None:
    """What the run says about glint; None for a scene without glass, metal or coated paint
    (or water in which no pixel mirrors the sun). ``saturated`` is how many of the glinting
    pixels saturate the detector; counted here if not given."""
    clipped = made.clipped
    if clipped is None or (
        not clipped.pixels
        and not (plan.scene.materials.has_specular or plan.scene.materials.has_coat)
    ):
        return None
    # of the pixels that glint: others may saturate for any reason
    if saturated is None and (mask := made.spectral.get("saturated")) is not None:
        saturated = sum(
            int((mask[row].any(axis=-1) & clipped.glinting[row]).sum()) for row in range(len(mask))
        )
    adjacency = None
    if plan.surroundings is None:  # otherwise the image's mean is not used
        worst = int(np.argmax(clipped.removed_share))
        adjacency = {
            "limit_sr": DIFFUSE_LIMIT_SR,
            "largest_removed_share": float(clipped.removed_share[worst]),
            "removed_k_dir_sr": float(clipped.removed_k_dir[worst]),
            "wavelength_nm": float(clipped.wavelength_nm[worst]),
            # pixels brighter than the mean can sum: the two figures above are then low
            "beyond_sum_pixels": clipped.beyond,
        }
    return {
        "pixels": clipped.pixels,
        "of_pixels": plan.camera.rows * plan.camera.columns,
        "saturated_pixels": saturated,
        "adjacency": adjacency,
        **made.renderer.provenance().get("glint", {}),
    }


def _environment(
    plan: RunPlan, tables: AtmosphereTables, accumulator: EnvironmentAccumulator
) -> Environment:
    # what is not known about the blur is not part of the product: see _warning_texts
    warnings = tuple(w for w in plan.warnings if w not in plan.blur_warnings)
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


def _assemble(
    plan: RunPlan,
    tables: AtmosphereTables,
    environment: Environment,
    assembler: ViewAssembler | None,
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
    factor = irradiance_factor(plan, tables)
    step = max(1, STRIP_BYTES // (columns * plan.grid.size * 8 * 4))
    for start in range(0, rows, step):
        tell(0.8 + 0.15 * start / rows, f"assembling rows {start + 1} to {min(rows, start + step)}")
        block = transfer_block(transfer[start : start + step], plan.transfer_nm, start)
        where = slice(start, start + block.k_dir.shape[0])
        seen = truth["surface_reflectance"][where] if "surface_reflectance" in cubes else None
        made = _strip_cubes(
            plan, block, tables, environment, assembler, seen, factor, set(cubes), dn_seed
        )
        if "dn" in made and "dn" not in cubes:
            cubes["dn"] = _memmap(scratch / "dn.npy", made["dn"].dtype, (rows, columns, bands))
            cubes["saturated"] = _memmap(
                scratch / "saturated.npy", np.bool_, (rows, columns, bands)
            )
        for name, values in made.items():
            cubes[name][where] = values
    return cubes


def _fixed_pattern_record(plan: RunPlan) -> dict[str, Any]:
    """The summary's ``fixed_pattern``: nothing for a run without a detector or with a uniform
    one."""
    record = {} if plan.detector is None else pattern_record(plan.detector)
    if not record:
        return {}
    return {
        "fixed_pattern": {
            **record,
            "in_digital_numbers": True,
            "in_radiance_and_reflectance": False,
            "in_sampling_noise": False,
        }
    }


def reflectance_per_radiance(plan: RunPlan, tables: AtmosphereTables) -> NDArray[np.float64]:
    """Per band, the reflectance of the digital numbers per unit of radiance: ``pi / (E cos(sun
    zenith))``, or ``pi / E`` for a product that leaves the sun angle out."""
    assert plan.ratio is not None  # noqa: S101 - the caller looked
    factor = irradiance_factor(plan, tables)
    if plan.ratio.sun_zenith_in_reflectance:
        return factor
    return np.asarray(factor * tables.geometry.cos_solar_zenith, np.float64)


def _ratio_record(plan: RunPlan, tables: AtmosphereTables) -> dict[str, Any]:
    """The summary's ``digital_numbers``: how to turn a DN back into radiance."""
    if plan.ratio is None:
        return {}
    per_dn = 1.0 / (plan.ratio.dn_per_unit_reflectance * reflectance_per_radiance(plan, tables))
    return {
        "digital_numbers": {
            "noise": "signal_to_noise",
            # as drawn: the published ratio, scaled where the pixel is of another size
            "snr_at_reference": [round(float(v), 3) for v in plan.ratio.snr],
            "scale": "top-of-atmosphere reflectance"
            + ("" if plan.ratio.sun_zenith_in_reflectance else " times cos(sun zenith)"),
            "bit_depth": plan.ratio.bit_depth,
            "dn_per_unit_reflectance": plan.ratio.dn_per_unit_reflectance,
            "offset_dn": plan.ratio.offset_dn,
            "no_data_dn": 0,
            "saturated_dn": plan.ratio.max_dn,
            "radiance_w_m2_sr_nm_per_dn": [float(v) for v in per_dn],
            "radiance_at_dn_0_w_m2_sr_nm": [float(-plan.ratio.offset_dn * v) for v in per_dn],
        }
    }


def _strip_cubes(
    plan: RunPlan,
    block: TransferBlock,
    tables: AtmosphereTables,
    environment: Environment,
    assembler: ViewAssembler | None,
    surface_seen: NDArray[Any] | None,
    factor: NDArray[np.float64],
    wanted: set[str],
    dn_seed: np.random.SeedSequence,
) -> dict[str, NDArray[Any]]:
    """The band cubes of one block of transfer, placed by its offsets: radiance, the
    reflectances that are ``wanted`` and, with a detector, digital numbers. The block's first
    column is a multiple of the detector's column group."""
    radiance = _radiance(block, tables, environment, assembler)
    # Rounding can leave a value an ulp below zero where nothing is lit.
    radiance = np.where(radiance < 0.0, 0.0, radiance)
    means = _band_mean(radiance, plan)
    out: dict[str, NDArray[Any]] = {"radiance": np.asarray(means, dtype=np.float32)}
    if "toa_reflectance" in wanted:
        out["toa_reflectance"] = np.asarray(means * factor, dtype=np.float32)
    if "surface_reflectance" in wanted and surface_seen is not None:
        out["surface_reflectance"] = np.asarray(
            _band_mean(_to_grid(surface_seen, plan), plan), dtype=np.float32
        )
    for name, cube in out.items():
        # Off water no value may be missing: a NaN here is a fault (a spectrum that does not
        # cover the run's wavelengths, say) and must not be written.
        if not _finite(plan, name, cube):
            raise RenderError(
                f"{name} came out with values that are not numbers in rows "
                f"{block.row_offset + 1} to {block.row_offset + cube.shape[0]}; nothing was "
                "written. This is a fault in the simulator."
            )
    if plan.ratio is not None:
        out["dn"], out["saturated"] = simulate_ratio_dn(
            out["radiance"],
            plan.ratio,
            reflectance_per_radiance(plan, tables),
            dn_seed,
            row_start=block.row_offset,
            column_start=block.col_offset,
        )
    if plan.detector is not None:
        result = simulate_dn_block(
            radiance,
            plan.grid,
            plan.band_set,
            plan.detector,
            dn_seed,
            row_start=block.row_offset,
            column_start=block.col_offset,
            **detector_pattern(
                plan.detector,
                plan.camera.columns,
                plan.band_set.n_bands,
                column_start=block.col_offset,
                width=radiance.shape[1],
            ),
        )
        out["dn"], out["saturated"] = result.dn, result.saturated
    return out


def _radiance(
    block: TransferBlock,
    tables: AtmosphereTables,
    environment: Environment,
    assembler: ViewAssembler | None,
) -> NDArray[np.float64]:
    """At-sensor radiance of a block: with each pixel's view where the frame has one."""
    if assembler is None:
        return assemble_block(block, tables, environment).radiance_w_m2_sr_nm
    return assembler.assemble(block)


def _slices(window: Window) -> tuple[slice, slice]:
    return (
        slice(window.row, window.row + window.rows),
        slice(window.column, window.column + window.columns),
    )


def _assemble_blurred(
    plan: RunPlan,
    blur: SensorBlur,
    frame: Frame,
    tables: AtmosphereTables,
    environment: Environment,
    assembler: ViewAssembler | None,
    transfer: NDArray[Any],
    truth: dict[str, NDArray[Any]],
    scratch: Path,
    outputs: set[str],
    tell: Progress,
) -> dict[str, NDArray[Any]]:
    """:func:`_assemble` for a sensor with blur: band means of the whole traced image first,
    then each band blurred (and averaged over its own pixels) into the frame, and the noise and
    digital numbers from that."""
    bands = plan.band_set.n_bands
    traced_rows, traced_columns = transfer.shape[:2]
    traced = (traced_rows, traced_columns, bands)
    size = (frame.rows, frame.columns, bands)
    sharp = _memmap(scratch / "sharp_radiance.npy", np.float32, traced)
    photons = None
    if plan.detector is not None:
        photons = _memmap(scratch / "sharp_photons.npy", np.float32, traced)
    step = max(1, STRIP_BYTES // (traced_columns * plan.grid.size * 8 * 4))
    whole = dataclasses.replace(environment, image_shape=(traced_rows, traced_columns))
    for start in range(0, traced_rows, step):
        tell(0.8 + 0.1 * start / traced_rows, "assembling")
        block = transfer_block(transfer[start : start + step], plan.transfer_nm, start)
        radiance = _radiance(block, tables, whole, assembler)
        radiance = np.where(radiance < 0.0, 0.0, radiance)
        where = slice(start, start + radiance.shape[0])
        sharp[where] = _band_mean(radiance, plan)
        if photons is not None:
            photons[where] = band_photon_radiance(radiance, plan.grid, plan.band_set)
        _require_finite(plan, "radiance", sharp[where], start)

    tell(0.9, "applying the sensor's blur")
    cubes: dict[str, NDArray[Any]] = {
        "radiance": _memmap(scratch / "radiance.npy", np.float32, size)
    }

    def blurring(done: int, total: int) -> None:
        tell(0.9 + 0.02 * done / total, "applying the sensor's blur")

    blur_bands(blur, sharp, cubes["radiance"], frame, blurring)
    step = max(1, STRIP_BYTES // (frame.columns * plan.grid.size * 8 * 4))
    if "toa_reflectance" in outputs:
        cubes["toa_reflectance"] = _memmap(scratch / "toa.npy", np.float32, size)
        factor = irradiance_factor(plan, tables)
        for start in range(0, frame.rows, step):
            where = slice(start, start + step)
            cubes["toa_reflectance"][where] = cubes["radiance"][where] * factor
    if "surface_reflectance" in outputs:
        # truth: what is in the pixel, not what the sensor makes of it
        cubes["surface_reflectance"] = _memmap(scratch / "surface_bands.npy", np.float32, size)
        for start in range(0, frame.rows, step):
            where = slice(start, start + step)
            seen = truth["surface_reflectance"][where]
            cubes["surface_reflectance"][where] = _band_mean(_to_grid(seen, plan), plan)
            _require_finite(plan, "surface_reflectance", cubes["surface_reflectance"][where], start)
    if plan.ratio is not None:
        cubes["dn"] = _memmap(scratch / "dn.npy", _dn_type(plan), size)
        cubes["saturated"] = _memmap(scratch / "saturated.npy", np.bool_, size)
        detect_blurred_ratio(
            blur,
            cubes["radiance"],
            plan.ratio,
            reflectance_per_radiance(plan, tables),
            plan.bundle.run.seed,
            cubes["dn"],
            cubes["saturated"],
            step,
            blurring,
        )
    if plan.detector is not None and photons is not None:
        light = _memmap(scratch / "photons.npy", np.float32, size)
        blur_bands(blur, photons, light, frame, blurring)
        cubes["dn"] = _memmap(scratch / "dn.npy", _dn_type(plan), size)
        cubes["saturated"] = _memmap(scratch / "saturated.npy", np.bool_, size)
        detect_blurred(
            blur,
            light,
            plan.band_set,
            plan.detector,
            plan.bundle.run.seed,
            cubes["dn"],
            cubes["saturated"],
            step,
            blurring,
        )
    return cubes


def _dn_type(plan: RunPlan) -> type[np.unsignedinteger[Any]]:
    """The type the run's digital numbers have."""
    bits = plan.bundle.sensor.dn_bit_depth
    return np.uint8 if bits <= 8 else np.uint16 if bits <= 16 else np.uint32


def _finite(plan: RunPlan, name: str, values: NDArray[Any]) -> bool:
    """Whether every value is a number. Water has no surface reflectance, so there a pixel
    without one in any band is as it should be."""
    finite = np.isfinite(values)
    if name == "surface_reflectance" and plan.scene.water is not None:
        finite |= ~finite.any(axis=-1, keepdims=True)
    return bool(finite.all())


def _require_finite(plan: RunPlan, name: str, values: NDArray[Any], start: int) -> None:
    if not _finite(plan, name, values):
        raise RenderError(
            f"{name} came out with values that are not numbers in the strip from row "
            f"{start + 1}; nothing was written. This is a fault in the simulator."
        )


def _blur_noise(
    plan: RunPlan,
    blur: SensorBlur,
    frame: Frame,
    samples: _NoiseScratch,
    wavelength_nm: tuple[float, ...],
    scratch: Path,
    tell: Progress,
) -> _NoiseScratch:
    """The renderer's independent estimates as the sensor's pixels see them."""
    shape = (frame.rows, frame.columns, *samples.transfer.shape[2:])
    out = _memmap(scratch / "noise_blurred.npy", np.float32, shape)
    centres = np.array([b.center_nm for b in plan.bundle.sensor.band_table()])

    def blurring(done: int, total: int) -> None:
        tell(0.92 + 0.02 * done / total, "blurring the noise estimate")

    blur_noise(blur, samples.transfer, wavelength_nm, centres, frame, out, blurring)
    return _NoiseScratch(out, samples.shadow_fraction)


def _band_table(plan: RunPlan) -> BandTable:
    table = plan.bundle.sensor.band_table()
    return BandTable(
        tuple(b.center_nm for b in table),
        tuple(b.fwhm_nm for b in table),
        tuple(b.id for b in table),
        # only where a band's own pixel is coarser than the image's
        plan.blur.native_gsd_m if plan.blur and max(plan.blur.blocks) > 1 else None,
    )


def _view_layers(plan: RunPlan, made: _Simulated, scratch: Path) -> tuple[Layer, ...]:
    """The per-pixel geometry layers the run asks for, strip by strip (ADR-0005)."""
    wanted = [name for name in VIEW_LAYERS if name in _outputs(plan)]
    if not wanted:
        return ()
    camera = render_camera(plan.camera)
    shape = (camera.rows, camera.cols)
    out = {name: _memmap(scratch / f"{name}.npy", np.float32, shape) for name in wanted}
    step = max(1, STRIP_BYTES // (camera.cols * 512))
    for start in range(0, camera.rows, step):
        strip = slice(start, start + step)
        ground = None if plan.ground is None else made.truth["ground_elevation"][strip]
        values = _view_values(plan, wanted, strip, slice(None), made.truth["height"][strip], ground)
        for name, array in out.items():
            array[strip] = values[name]
    return _view_layer_list(out)


def _view_values(
    plan: RunPlan,
    wanted: Sequence[str],
    rows: slice,
    columns: slice,
    height_m: NDArray[Any],
    ground_elevation_m: NDArray[Any] | None,
) -> dict[str, NDArray[np.float32]]:
    """The geometry layers ``wanted`` of one block of pixels (ADR-0005)."""
    camera = render_camera(plan.camera)
    geometry = plan.atmosphere.geometry
    height = height_m
    if plan.ground is not None:  # there "height" is above the ground, not above z = 0
        assert ground_elevation_m is not None  # noqa: S101 - rendered with the height
        height = height + (ground_elevation_m - plan.ground.surface.reference_m)
    # a pixel that sees nothing is measured at the height of the target
    height = np.nan_to_num(height, nan=camera.target_m[2])
    seen = pixel_geometry(
        camera,
        rows,
        height,
        geometry.solar_zenith_deg,
        geometry.solar_azimuth_deg,
        columns=columns,
    )
    out = {}
    for name in wanted:
        values = getattr(seen, name).astype(np.float32)
        if name.endswith("azimuth_deg"):
            values[values >= 360.0] = 0.0  # 359.99999999 rounds up in float32
        out[name] = values
    return out


def _view_layer_list(arrays: dict[str, NDArray[Any]]) -> tuple[Layer, ...]:
    layers = []
    for name, array in arrays.items():
        unit, description = VIEW_LAYERS[name]
        layers.append(
            Layer(name, array, LayerKind.TRUTH, unit, None, np.nan, description, copy=False)
        )
    return tuple(layers)


def _noise_layers(
    noise: NDArray[np.float32] | None, noise_nm: tuple[float, ...], measured: bool
) -> tuple[Layer, ...]:
    if noise is None:
        return ()
    return tuple(
        Layer(
            noise_layer_name(wavelength),
            noise[:, :, i],
            LayerKind.TRUTH,
            "1",
            None,
            math.nan,
            noise_layer_description(wavelength, measured=measured),
            copy=False,
        )
        for i, wavelength in enumerate(noise_nm)
    )


def _sampling_noise(
    plan: RunPlan,
    noise_nm: tuple[float, ...],
    split: dict[str, dict[str, Any]] | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """The summary's record of the sampling noise, and the key note if it is worth one."""
    if split is None:
        if not plan.bundle.run.noise_estimate:
            return None, None
        return None, (
            f"The sampling noise was not estimated: it takes at least {NOISE_MIN_SAMPLES} "
            f"samples per pixel and the run has {plan.samples_per_pixel}."
        )
    record = {
        "layers": [noise_layer_name(w) for w in noise_nm],
        "wavelength_nm": list(noise_nm),
        "samples_per_pixel": plan.samples_per_pixel,
        "unit": "standard error as a fraction of the pixel's radiance",
        "measured": plan.bundle.run.noise_independent,
        **split,
    }
    return record, noise_text(
        split,
        noise_nm,
        plan.samples_per_pixel,
        measured=plan.bundle.run.noise_independent,
    )


def _noise_brief(plan: RunPlan, record: dict[str, Any] | None) -> str | None:
    if record is not None:
        return noise_brief(
            record,
            plan.samples_per_pixel,
            preview=plan.preview,
            measured=plan.bundle.run.noise_independent,
        )
    if plan.bundle.run.noise_estimate:
        return f"Noise not estimated: that takes {NOISE_MIN_SAMPLES} samples per pixel or more."
    return None


def _layers(
    plan: RunPlan,
    cubes: dict[str, NDArray[Any]],
    truth: dict[str, NDArray[Any]],
    outputs: set[str],
) -> tuple[Layer, ...]:
    bands = _band_table(plan)
    seen = "" if plan.blur is None else ", with the sensor's blur and pixel sizes"
    layers: list[Layer] = []
    if "radiance" in outputs:
        layers.append(
            Layer(
                "radiance",
                cubes["radiance"],
                LayerKind.RADIANCE,
                "W m-2 sr-1 nm-1",
                bands,
                description=f"At-sensor spectral radiance, band mean{seen}",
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
                "Digital numbers of one exposure"
                if plan.ratio is None
                else "Digital numbers of a data product: noisy top-of-atmosphere reflectance, "
                "scaled (summary: digital_numbers)",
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
    albedo = "Truth: mean albedo of the surfaces seen in the pixel"
    if plan.scene.water is not None:
        albedo += "; NaN for a pixel that sees water, which has no albedo"
    for name, text in (
        ("toa_reflectance", "Apparent reflectance at the sensor, pi L / (E_toa cos sun zenith)"),
        ("surface_reflectance", albedo),
    ):
        if name in outputs:
            layers.append(
                Layer(
                    name,
                    cubes[name],
                    LayerKind.REFLECTANCE,
                    "1",
                    bands,
                    np.nan if name == "surface_reflectance" and plan.scene.water else None,
                    text,
                    copy=False,
                )
            )
    for name, (_, _, kind, unit, nodata) in TRUTH_LAYERS.items():
        if name in truth and name in outputs:
            text = TRUTH_DESCRIPTIONS.get(name, "")
            if name == "shadow_fraction" and plan.bundle.scene.water is not None:
                text = (
                    "Truth: share of the pixel in shadow; on water, of the water's surface, "
                    "not of the bottom seen through it"
                )
            layers.append(Layer(name, truth[name], kind, unit, None, nodata, text, copy=False))
    return tuple(layers)


def _labels(plan: RunPlan, seen: Collection[int] = ()) -> dict[str, Any]:
    """The names behind the numbers of the truth layers. A scene with scatter entries names its
    copies by ranges of ids (:mod:`orss.truth.names`); ``seen`` is the instance ids the image
    shows."""
    names = plan.scene.labels
    scene = plan.bundle.scene
    if scene.scatter:
        instances = compact_instance_labels(
            names.instances,
            {0, *(o.instance_id for o in scene.objects.values())},
            {k for k, e in scene.scatter.items() if not isinstance(e.layout, TableLayout)},
            {k for k, e in scene.scatter.items() if isinstance(e.layout, TableLayout)},
            seen,
        )  # fmt: skip
    else:
        instances = {"instance_mask": {str(i): n for i, n in sorted(names.instances.items())}}
    return instances | {
        "class_mask": {str(i): name for i, name in enumerate(names.classes)},
        "material_id": {str(i): name for i, name in enumerate(names.materials)},
        "abundance": list(names.materials),
    }


def _scene_data(scene: SceneSpec) -> dict[str, Any]:
    """The source and licence of a scene's content, without the element lists."""
    if scene.provenance is None:
        return {}
    credit = scene.provenance.model_dump(mode="json", exclude={"objects", "layers"})
    return {"scene_data": credit}


def _quicklook(
    plan: RunPlan,
    tables: AtmosphereTables,
    radiance: NDArray[Any],
    glinting: NDArray[np.bool_] | None = None,
) -> tuple[dict[str, Any], NDArray[np.uint8]]:
    """True colour: apparent reflectance, one linear stretch for all three, gamma. Pixels
    that glint do not set the stretch: a few per cent of them would darken everything else."""
    chosen = quicklook_bands(plan)
    factor = irradiance_factor(plan, tables)[chosen]
    rows, columns = radiance.shape[:2]

    # by rows: a large picture's reflectance as doubles, and the copies its percentile and
    # its pixels take, would be more than the plan counts for putting the run together
    def reflectance(strip: slice) -> NDArray[np.float64]:
        return np.asarray(radiance[strip][:, :, chosen], dtype=np.float64) * factor

    # the pixels that set the stretch: all of them if every one glints
    left_out = None if glinting is None or glinting.all() or not glinting.any() else glinting
    rows_at_once = max(1, STRIP_BYTES // (columns * 3 * 8))
    white, pixels = picture_by_rows(reflectance, (rows, columns), left_out, rows_at_once)
    return _stretch(plan, chosen, factor, white, left_out is not None), pixels


def _stretch(
    plan: RunPlan,
    chosen: list[int],
    factor: NDArray[np.float64],
    white: float,
    without_glints: bool,
) -> dict[str, Any]:
    """What was shown: the bands, the white level and the gamma of ``quicklook.png``."""
    centres = np.array([b.center_nm for b in plan.bundle.sensor.band_table()])
    shown = zip(chosen, TRUE_COLOUR_NM, strict=True)
    true_colour = all(abs(centres[i] - w) <= 40.0 for i, w in shown)
    stretch = {
        "description": (
            f"{'true' if true_colour else 'false'} colour: apparent reflectance at "
            f"{', '.join(f'{centres[i]:g}' for i in chosen)} nm (red, green, blue), 0 to "
            f"{white:.3f} (the 99th percentile of the three together, at least "
            f"{LOWEST_WHITE:g}{', without the glinting pixels' if without_glints else ''}) "
            f"shown with gamma {GAMMA}; "
            "no atmospheric correction; magenta marks values that are missing"
        ),
        "white": round(white, 6),
        "gamma": GAMMA,
        # The same picture in the units of the radiance layer, for a viewer.
        "bands": chosen,
        "radiance_white_w_m2_sr_nm": [float(white / f) for f in factor],
        "wavelength_nm": [float(centres[i]) for i in chosen],
    }
    return stretch


def _warning_texts(plan: RunPlan, environment: Environment) -> list[str]:
    texts = [str(issue) for issue in environment.provenance.warnings]
    texts += [f"geometry: {text}" for text in plan.geometry_problems]
    texts += [str(issue) for issue in plan.blur_warnings]
    return list(dict.fromkeys(texts))


def _clean(value: Any) -> Any:
    """What provenance cannot hold, made to fit: line breaks and control characters in text
    become spaces, and a whole number beyond +-(2**53 - 1), such as a seed of 2**63 - 1, is
    written as its digits, since a JavaScript reader would change it. ``int()`` gives it back."""
    if isinstance(value, int) and abs(value) > MAX_JSON_INT:
        return str(value)
    if isinstance(value, str):
        return "".join(ch if ch.isprintable() else " " for ch in value)
    if isinstance(value, dict):
        return {_clean(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    return value


def _blur_record(plan: RunPlan, blur: SensorBlur) -> dict[str, Any]:
    """What was done to the image, per band in the band order of the cubes. Widths are in
    image pixels."""
    stated = plan.bundle.sensor.optics.blur
    return {
        "stated": None if stated is None else stated.model_dump(mode="json"),
        "models": [dataclasses.asdict(m) for m in blur.models],
        "block_px": list(blur.blocks),
        "native_gsd_m": list(blur.native_gsd_m),
        "optical_blur_unknown": list(blur.optics_unknown),
        "mtf_at_native_nyquist": [list(v) for v in blur.mtf_at_native_nyquist_stated()],
        "kernel_mtf_at_native_nyquist": [list(v) for v in blur.mtf_at_native_nyquist()],
        "kernel_mtf_error": list(blur.mtf_errors()),
        "mtf_tolerance": blur.tolerance,
        "kernel_half_width_px": blur.half_width,
        "margin_px": plan.margin_px,
    }


#: The sun's zenith angle may differ this much over an image before the run says so, degrees.
_SUN_SPAN_WARNING_DEG = 0.25
#: Farther than this from the image centre a flat ground is far from the Earth's, metres.
_FLAT_HALF_WIDTH_M = 50_000.0


def _flat_earth_warnings(plan: RunPlan) -> list[str]:
    """What one sun and a flat ground leave out of a large image (ADR-0005, decision 5)."""
    found = []
    geometry = plan.atmosphere.geometry
    span = sun_zenith_span_deg(
        render_camera(plan.camera), geometry.solar_zenith_deg, geometry.solar_azimuth_deg
    )
    if span > _SUN_SPAN_WARNING_DEG:
        found.append(
            f"sun: its zenith angle differs by {span:.2f} degrees over the image; the light is "
            "calculated with one angle for every pixel (the sun_zenith_deg layer has each)"
        )
    half = max(plan.image_extent_m) / 2.0
    if half > _FLAT_HALF_WIDTH_M:
        drop = half**2 / (2.0 * EARTH_RADIUS_M)
        found.append(
            f"scene: the ground is rendered as a flat plane; {half / 1000:.0f} km from the image "
            f"centre it is {drop:.0f} m above the curved Earth, which shadows, long lines of "
            "sight and the light leave out"
        )
    return found


def _view_record(plan: RunPlan, made: _Simulated) -> dict[str, Any]:
    """Which views the atmosphere used and how the frame is seen (ADR-0005): the zenith angle at
    the ground, the camera's own angle off its nadir, and the distance, at the image centre."""
    camera = render_camera(plan.camera)
    span, zenith = frame_span_deg(camera)
    known = math.isfinite(span) and math.isfinite(zenith)
    path = "one view for the whole frame"
    of_each_pixel: dict[str, Any] = {}
    if made.views is not None:
        v, u = made.views.zenith_deg.shape
        path = f"each pixel: {u} x {v} control points from {len(made.views.nodes)} lattice views"
        of_each_pixel["taken_at_the_centre_view"] = [
            "the sampling-noise layers",
            "the light of the surroundings",
        ]
    return of_each_pixel | {
        "atmosphere_path": path,
        "one_view_suffices": one_view_suffices(span, zenith) if known else False,
        "frame_span_deg": span if known else None,
        "view_zenith_deg": camera.view_zenith_deg,
        "off_nadir_deg": off_nadir_deg(camera.altitude_m, camera.view_zenith_deg),
        "slant_range_m": slant_range_m(camera.altitude_m, camera.view_zenith_deg),
    }


def _settings(plan: RunPlan, materials: dict[str, str]) -> dict[str, Any]:
    """What the run was made with, as a person calls it, and which spectra were typed in."""
    bundle = plan.bundle
    scene, sensor, air = (
        name or getattr(ref, "preset", None) or Path(str(getattr(ref, "path", ""))).stem
        for name, ref in (
            (bundle.scene.metadata.name, bundle.run.scene),
            (bundle.sensor.metadata.name, bundle.run.sensor),
            (bundle.atmosphere.metadata.name, bundle.run.atmosphere),
        )
    )
    typed = {n for n, t in materials.items() if t.startswith(ILLUSTRATIVE)}
    # For products with no material layer: which classes wear a typed-in spectrum.
    by_class = {c: sorted(n & typed) for c, n in class_spectra(bundle.expanded_scene).items()}
    return {
        "scene": scene,
        "sensor": sensor,
        "air": air,
        # as computed: the acquisition records it only where the run sets it by angles
        "sun_zenith_deg": float(plan.atmosphere.geometry.solar_zenith_deg),
        "typed_materials": sorted(typed),
        "typed_classes": {c: n for c, n in by_class.items() if n},
    }


def _data_files(plan: RunPlan, made: _Simulated) -> list[DataFile]:
    """The credits of the measured sun and the gas table, where the run used them."""
    record = made.environment.provenance
    sun = sun_record(record.solar_label, record.solar_is_synthetic)
    table = plan.atmosphere.gas_table
    gas = None if table is None else gas_record(table)
    return [file for file in (sun, gas) if file is not None]


def _gas_record(plan: RunPlan) -> dict[str, Any]:
    """The gas table a run used, with the notice and citation it carries."""
    table = getattr(plan.atmosphere.backend, "gas_table", None)
    if table is None:
        return {}
    return {"gas_table": {"sha256": table.content_sha256, "source_terms": table.source_terms}}


def _provenance(
    plan: RunPlan,
    made: _Simulated,
    labels: dict[str, Any],
    stretch: dict[str, Any],
    materials: dict[str, str],
) -> Provenance:
    environment, renderer = made.environment, made.renderer
    blurred = {} if plan.blur is None else {"blur": _blur_record(plan, plan.blur)}
    extra = blurred | {
        "acquisition": plan.bundle.acquisition.to_dict(),
        "view_geometry": _view_record(plan, made),
        "assembly": environment.provenance.to_dict(),
        "surroundings": environment.provenance.environment,
        "labels": labels,
        # where a viewer's legend looks them up (orss.services.products)
        "class_names": {k: v for k, v in labels.items() if isinstance(v, dict)},
        "layer_notes": {n: t for n, t in LAYER_NOTES.items() if n in _outputs(plan)},
        "renderer": renderer.provenance(),
        "core": rust_core.core_in_use(),
        "material_pack_sha256": plan.pack_sha256,
        "gap_fills": list(plan.gap_fills),
        "attributions": list(plan.attributions),
        "data_files": [file.to_dict() for file in _data_files(plan, made)],
        **(
            {}
            if plan.bundle.scene.water is None
            else {
                "water_body": water_record(
                    plan.bundle.scene.water, plan.atmosphere.geometry.solar_zenith_deg
                )
            }
        ),
        **_scene_data(plan.bundle.scene),
        "assets": [credit.to_dict() for credit in plan.credits],
        **_gas_record(plan),
        "geometry_problems": list(plan.geometry_problems),
        "quicklook_stretch": stretch,
        "preview": plan.preview,
        "settings": _settings(plan, materials),
        "samples_per_pixel": plan.samples_per_pixel,
        "transfer_step_nm": float(plan.transfer_nm[1] - plan.transfer_nm[0]),
        **({} if plan.ground is None else {"terrain": plan.ground.record()}),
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
        input_documents_hash=plan.input_hash,
        seed=plan.bundle.run.seed,
        spectra=plan.spectra,
        extra=_clean(extra),
    )
