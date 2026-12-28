"""What a run will need, from its documents alone: nothing is rendered, no material pack is
loaded and no mesh is read, so it is cheap enough to do before anything starts and safe to do
for a client's project.

Disk is what the pipeline writes. Time and memory are rough: rates measured on the example
runs on an eight-core Mac with Embree, 2026-12.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from orss import _os
from orss.errors import (
    InvalidInstrumentParameterError,
    OrssError,
    RunResourceError,
    SpecValidationError,
)
from orss.geo.terrain import MAX_TRIANGLES
from orss.instrument import SensorBlur, blur_from_sensor
from orss.instrument.spec.models import FramingCamera
from orss.instrument.streams import COLUMN_GROUP_WIDTH
from orss.io.zarr_io import default_chunk_shape
from orss.render import rust_loop
from orss.render.detail import MAX_SCENE_TEXELS
from orss.render.renderer import (
    PROCESS_BYTES,
    Rays,
    RenderSettings,
    TileFigures,
    geometry_bytes,
    tile_figures,
)
from orss.render.water_document import bottom_materials
from orss.render.water_trace import water_tile_bytes
from orss.scene.layered import compile_scene as compile_surfaces
from orss.scene.mesh_slots import count_mesh_triangles
from orss.scene.placement import SEATING_BYTES
from orss.scene.spec.models import (
    GlassMaterial,
    Material,
    Mesh,
    MetalMaterial,
    SceneSpec,
    TerrainGround,
)
from orss.scene.spec.surface_checks import estimate_seconds_per_million, surfaces_of
from orss.scene.surface.areas import InsideAreas
from orss.scene.terrain import follow_memory_bytes
from orss.services.geometry.camera import Camera
from orss.services.run.accuracy import noise_wavelengths
from orss.services.run.materials import used_materials
from orss.services.run.renderer import tile_px
from orss.services.specs.crosscheck import RunBundle
from orss.specs.codes import IssueCode
from orss.specs.issues import Issue

__all__ = [
    "MEMORY_BUDGET_VARIABLE",
    "STREAM_ABOVE_BYTES",
    "STRIP_BYTES",
    "VIEW_LAYERS",
    "PreviewSettings",
    "RunEstimate",
    "estimate_run",
    "first_pass_size",
    "memory_budget_bytes",
    "mesh_memory_bytes",
    "run_blur",
    "run_camera",
    "traced_camera",
]

_NORTH = (
    "clockwise from the scene's grid north (+y), which differs from true north by about "
    "x tan(latitude) / R"
)

#: The per-pixel geometry layers a run can write: unit and description.
VIEW_LAYERS = {
    "view_zenith_deg": (
        "deg",
        "Zenith angle of the camera where the pixel centre's ray meets the mean height of what "
        "the pixel sees; mixed pixels lie between surfaces and vary with sampling",
    ),
    "view_azimuth_deg": ("deg", f"Azimuth towards the camera there, {_NORTH}"),
    "sun_zenith_deg": ("deg", "Zenith angle of the sun there; the image is lit by one sun"),
    "sun_azimuth_deg": ("deg", f"Azimuth towards the sun there, {_NORTH}"),
    "slant_range_m": ("m", "Distance from the camera to that point, spherical Earth"),
    "gsd_across_m": ("m", "Ground length of the pixel between its left and right edges"),
    "gsd_along_m": ("m", "Ground length of the pixel between its top and bottom edges"),
}

#: Environment variable that limits the memory a run may plan to use, in GB (10^9 bytes).
MEMORY_BUDGET_VARIABLE = "ORSS_MEMORY_BUDGET_GB"
#: Bytes of an assembly strip's spectra (the pipeline sizes its strips by it).
STRIP_BYTES = 32 * 1024 * 1024
#: A run whose scratch files would be larger than this is assembled and written as its tiles
#: come, where it can be (:mod:`orss.services.run.streamed`). From the documents alone, so
#: that a run takes the same path on every machine.
STREAM_ABOVE_BYTES = 8_000_000_000
#: What a streamed run holds for each pixel to the end: the accumulator's masks, which pixels
#: are in shadow and the picture.
_STREAM_PIXEL_BYTES = 8
#: Most pixels a dark pixel's radiance is judged from; of a larger image, every n-th each way.
DARK_SAMPLE_PIXELS = 65_536
#: Layers with a spectrum, and every layer that is not one value per pixel.
_SPECTRAL = ("radiance", "toa_reflectance", "surface_reflectance")
_NOT_SCALAR = {*_SPECTRAL, "dn", "abundance"}
#: The first pass of a streamed run without stated surroundings (:mod:`.first_pass`): this
#: share of the run's camera samples, within these limits, at this many per pixel at most.
_FIRST_PASS_SHARE = 0.02
_FIRST_PASS_SAMPLES = (200_000, 4_000_000)
_FIRST_PASS_SPP = 16
#: Samples per pixel of the first pass of a scene with glass or metal, which is made at full
#: size: a glint is clipped pixel by pixel, so coarser pixels would clip too little.
_FIRST_PASS_GLINT_SPP = 4


def first_pass_size(rows: int, columns: int, spp: int, glint: bool) -> tuple[int, int, int]:
    """``(rows, columns, samples per pixel)`` of the first pass of a ``rows`` x ``columns``
    run at ``spp`` samples per pixel; ``glint``: the scene has glass or metal."""
    if glint:
        return rows, columns, min(spp, _FIRST_PASS_GLINT_SPP)
    fewest, most = _FIRST_PASS_SAMPLES
    budget = min(most, max(fewest, _FIRST_PASS_SHARE * rows * columns * spp))
    each = min(spp, _FIRST_PASS_SPP)
    shrink = min(1.0, math.sqrt(budget / (each * rows * columns)))
    return max(1, round(rows * shrink)), max(1, round(columns * shrink)), each


#: Sky bases of the multiple-scattering atmosphere without a gas table, at most: isotropic,
#: eight shapes and the four of the ground-lit sky.
SKY_BASES = 13


def sky_bases(gas_table_used: bool) -> int:
    """:data:`SKY_BASES`, and the two shapes a gas table adds to it."""
    return SKY_BASES + (2 if gas_table_used else 0)


_ATMOSPHERE_S = 4.0
_BUILD_S = 2.5
# Atmosphere with a gas table: about 6 s up to 600 nm of spectrum, 22 s for 400 to 2500 nm.
_GAS_ATMOSPHERE_S = 6.0
_GAS_ATMOSPHERE_PER_NM_S = 22.0 / 2100.0
# Each view of the lattice a wide frame takes, in the main process: 0.08 s at 400 to 1000 nm and
# 0.2 s at 400 to 2500 nm (60 views 14 s, 240 views 50 s); and about 2.5 MB of tables each at
# 400 to 2500 nm (240 views 0.94 GB against 0.35 GB for one).
_GAS_VIEW_S = 0.032
_GAS_VIEW_PER_NM_S = 8e-5
_GAS_VIEW_BYTES_PER_NM = 1200
# pixel x band x kernel tap of the sensor's blur (measured: 39 s for 1024^2, 211 bands, 11 x 11)
_BLUR_TAPS_PER_S = 6e8
_SAMPLES_PER_S = 5.0e5
_ASSEMBLY_POINTS_PER_S = 1.2e7
#: Layered surfaces: surface hits per camera sample, and how much faster than one core the
#: tracing threads evaluate them together.
_HITS_PER_SAMPLE = 1.5
_SURFACE_THREADS = 2.0
#: Memory a thread takes while it builds and looks up the shapes of a surface.
_SURFACE_WORK_BYTES = 100_000_000
#: The range quoted around the modelled time: a little faster on a quiet machine (the car park
#: demo, modelled at about 4 minutes, has run in 3.6), much slower on a busy or smaller one.
_FAST_FACTOR = 0.7
_SLOW_FACTOR = 3.0
#: Extra time of a camera ray that meets water, as a share of a dry one. Measured with the
#: Python tracer, 128 x 128 pixels of level water, 64 samples: CPU time of the trace 1.5 s dry,
#: 2.5 s for water that only absorbs and 6.6 s for pure water, which scatters (a busy machine).
_WATER_COST = 3.5
#: Water that scatters solves its column once for the run's transfer wavelengths (and once for
#: those of the noise estimate). Per transfer wavelength: the solver's time (measured, pure
#: water, 4 threads) and the column kept, bytes. What the solver holds while it works is apart.
_WATER_SOLVE_S_PER_NODE = 0.01
_WATER_COLUMN_BYTES_PER_NODE = 150_000
_WATER_SOLVER_BYTES = 300_000_000
#: The store's metadata (with provenance), the picture and the summary, whatever the size.
_METADATA_BYTES = 1_000_000
#: a terrain triangle while traced, bytes (orss.render.renderer)
_TERRAIN_BYTES = 200


@dataclass(frozen=True)
class PreviewSettings:
    """What ``preview`` reduces."""

    max_side_px: int = 320
    samples_per_pixel: int = 8
    transfer_step_nm: float = 10.0


@dataclass(frozen=True)
class RunEstimate:
    """What a run needs. ``scratch_bytes`` is removed when the run ends; ``disk_bytes`` is the
    peak while it runs (scratch and output)."""

    rows: int
    columns: int
    samples_per_pixel: int
    time_s: float
    time_max_s: float
    memory_bytes: int
    scratch_bytes: int
    output_bytes: int
    surfaces_s: float = 0.0
    """Seconds of the modelled time (before the range factors) that layered surfaces take."""
    heaviest: tuple[str, int, int] | None = None
    """``(name, copies, triangles)`` of the scene's largest set of like objects, once the
    scene is read: what to lower if the run does not fit."""
    terrain_bytes: int = 0
    """Part of ``memory_bytes`` the terrain takes: its limit before the file is read, its
    mesh after."""
    follow_bytes: int = 0
    """Part of ``memory_bytes`` the wetness grid of cover that follows terrain takes."""
    streamed: bool = False
    """The image is assembled and written as its tiles come, with no scratch files."""
    beside_bytes: int = 0
    """Part of ``memory_bytes`` the run holds while it traces: for a streamed run its blocks in
    work, its unfinished chunks and what it holds for each pixel."""
    after_bytes: int = 0
    """What a run that is not streamed holds to put its picture together once its tiles are
    done. ``memory_bytes`` counts the larger of it and the tiles, never both."""
    mapped_bytes: int = 0
    """The scratch files a run that is not streamed maps while it traces. Their pages stay
    resident while memory allows: :func:`in_memory_mode` adds them to ``memory_bytes``."""
    thrifty: bool = False
    """The run fits only in a program that keeps no freed blocks (macOS), which ``orss`` and
    its jobs become; ``memory_bytes`` is what it takes there."""
    tiles_in_flight: int = 0
    """Tiles to trace at once under a given memory limit that the machine's own plan does not
    fit; 0: as the machine allows."""
    history_budget_bytes: int = 0
    """Likewise, what the path histories of the tiles in flight may take together."""

    @property
    def typical_s(self) -> float:
        """The modelled time itself, between :attr:`time_s` and :attr:`time_max_s`."""
        return self.time_s / _FAST_FACTOR

    @property
    def disk_bytes(self) -> int:
        return self.scratch_bytes + self.output_bytes

    def describe(self) -> str:
        """One line for a person or a model."""
        return (
            (
                f"{self.columns} x {self.rows} pixels at {self.samples_per_pixel} samples: "
                f"{_duration(self.time_s)} to {_duration(self.time_max_s)}, at most about "
                f"{self.memory_bytes / 1e9:.1f} GB of memory (mapped scratch "
                f"files not counted) and {self.disk_bytes / 1e9:.2f} GB of "
                "disk while it runs"
            )
            + ("; less memory, up to a third slower" if self.thrifty else "")
            + (
                f"; {self.tiles_in_flight} tile{'s' if self.tiles_in_flight > 1 else ''} at a "
                "time to keep to the memory limit, so slower"
                if self.tiles_in_flight
                else ""
            )
            + (
                f"; {_duration(self.surfaces_s)} of it evaluating layered surfaces"
                if self.surfaces_s
                else ""
            )
        )


def _duration(seconds: float) -> str:
    if seconds < 90:
        return f"{max(1, round(seconds))} s"
    if seconds < 5400:
        return f"{round(seconds / 60)} min"
    return f"{seconds / 3600:.1f} h"


#: the 8-bit picture and the arrays made while the layers are written, per pixel
_AFTER_BYTES_PER_PIXEL = 16


def memory_beside_renderer(pixels: int) -> int:
    """Bytes the run takes after its tiles to put a picture together, besides its mapped
    scratch files: assembly strips, and the picture and what is read of the layers."""
    return 4 * STRIP_BYTES + pixels * _AFTER_BYTES_PER_PIXEL


def _unfinished_chunk_bytes(
    arrays: list[tuple[tuple[int, ...], int]], rows: int, columns: int, block_rows: int | None
) -> int:
    """Bytes of the chunks a streamed run holds because they are not yet whole: a row of them
    for each array ``(bands, bytes per value)`` whose chunk side does not divide the rows of a
    block (``block_rows``; None: the rows are written in runs of any length, so for every one).
    """
    total = 0
    for tail, itemsize in arrays:
        side = default_chunk_shape((rows, columns, *tail), itemsize)[0]
        if block_rows is not None and (block_rows >= rows or block_rows % side == 0):
            continue
        total += side * columns * math.prod(tail) * itemsize
    return total


def run_camera(bundle: RunBundle, preview: bool, settings: PreviewSettings | None = None) -> Camera:
    """The run's camera; a preview sees the same ground with fewer, larger pixels."""
    camera = Camera.of(bundle.sensor, bundle.acquisition)
    if not preview:
        return camera
    limit = (settings or PreviewSettings()).max_side_px
    factor = max(1.0, max(camera.rows, camera.columns) / limit)
    return replace(
        camera,
        rows=max(1, round(camera.rows / factor)),
        columns=max(1, round(camera.columns / factor)),
        nadir_gsd_m=camera.nadir_gsd_m * factor,
    )


def run_blur(bundle: RunBundle, camera: Camera) -> SensorBlur:
    """The sensor's blur on the image of ``camera`` (the run's, or its preview's).

    Raises:
        SpecValidationError: a blur too wide for a kernel, or a native pixel size that is not a
            multiple of the camera's at this altitude.
    """
    full = Camera.of(bundle.sensor, bundle.acquisition)
    image_gsd_m, full_gsd_m = camera.nadir_gsd_m, full.nadir_gsd_m
    if (grid := bundle.acquisition.map_grid) is not None:
        # the sensor's native sizes are multiples of the grid's pixel on the map, which differs
        # from the pixel in the scene's frame by the projections' scale (under 0.1 %)
        image_gsd_m, full_gsd_m = grid.pixel_size_m * image_gsd_m / full_gsd_m, grid.pixel_size_m
    try:
        return blur_from_sensor(
            bundle.sensor,
            image_gsd_m=image_gsd_m,
            full_gsd_m=full_gsd_m,
            altitude_m=camera.altitude_m,
        )
    except InvalidInstrumentParameterError as exc:
        raise SpecValidationError(
            [
                Issue(
                    "sensor",
                    getattr(exc, "pointer", "/optics/blur"),
                    IssueCode.INVALID_VALUE,
                    str(exc),
                )
            ]
        ) from exc


def traced_camera(camera: Camera, margin_px: int) -> Camera:
    """``camera`` with ``margin_px`` more pixels on every side: the same pixels in the middle."""
    return replace(camera, rows=camera.rows + 2 * margin_px, columns=camera.columns + 2 * margin_px)


def in_memory_mode(
    estimate: RunEstimate,
    figures: TileFigures,
    restarts: bool = False,
    per_tile_bytes: int = 0,
    workers: int = 0,
) -> RunEstimate:
    """``estimate``, without its mapped scratch files, with them in the mode that would be used
    (:func:`_in_mode`, whose arguments these are).

    Under a given limit all of them count, since the peak is to keep to it. Without one the
    system writes them out where memory runs short: they count only as far as the budget has
    room, and never make a run take fewer tiles or be refused.
    """
    mapped = estimate.mapped_bytes
    if given_memory_limit_bytes() is not None:
        estimate = replace(estimate, memory_bytes=estimate.memory_bytes + mapped)
        return _in_mode(estimate, figures, restarts, per_tile_bytes, workers)
    found = _in_mode(estimate, figures, restarts, per_tile_bytes, workers)
    room = max(memory_budget_bytes() - found.memory_bytes, 0)
    return replace(found, memory_bytes=found.memory_bytes + min(mapped, room))


def _in_mode(
    estimate: RunEstimate,
    figures: TileFigures,
    restarts: bool = False,
    per_tile_bytes: int = 0,
    workers: int = 0,
) -> RunEstimate:
    """``estimate``, whose ``memory_bytes`` leave kept blocks out and count the larger of the
    tiles and ``after_bytes``, in the mode that would be
    used: with them as long as the run fits so (full speed, nothing changed); else without,
    where ``restarts`` and this program or its jobs can be started to keep none. Where neither
    fits the limit (``ORSS_MEMORY_BUDGET_GB``, else 80 % of the machine), fewer tiles at once
    and a smaller budget for their histories are planned (:func:`_within`), which changes the
    time and never the result. A run that fits no way is refused with the smallest figure.

    ``figures`` are the tiles counted in ``memory_bytes``; ``per_tile_bytes`` is what each of
    ``workers`` threads adds besides them there.
    """
    budget = memory_budget_bytes()
    tiles = figures.total_bytes + per_tile_bytes * workers
    after = estimate.after_bytes
    rest = estimate.memory_bytes - max(tiles, after)
    if _os.is_thrifty():
        found = replace(estimate, thrifty=True)
    else:
        kept = figures.kept_bytes
        total = rest + max(tiles + kept, after)
        if restarts and total > budget and kept and _os.can_be_thrifty():
            found = replace(estimate, thrifty=True)
        else:
            found = replace(estimate, memory_bytes=total)
    if found.memory_bytes <= budget:
        return found
    return _within(estimate, figures, budget, restarts, rest, per_tile_bytes)


def _within(
    estimate: RunEstimate,
    figures: TileFigures,
    budget: int,
    restarts: bool,
    rest: int,
    per_tile_bytes: int,
) -> RunEstimate:
    """The plan of most tiles at once, up to the machine's own, that keeps to ``budget``; else
    the leanest one, one tile, for the refusal to state.

    The rule (docs/science/physics/rendering.md, "Memory"): the histories of ``n`` tiles get
    at least ``(n + 1) / 2`` of the most one may take (no more than ``n`` of it, nor than the
    machine's own plan), so that the further tiles do not only wait for the first. Neither the
    tiles nor their histories' budget change the image; its samples, tile size and table limit
    stay as they are.
    """
    each = figures.fixed_bytes + per_tile_bytes
    most = figures.most_bytes
    # A program that keeps no freed blocks, wherever one can be had: what a tight limit is short
    # of is memory, and the start of the run, which adds what the scene's meshes take, then
    # finds the same room in the restarted program.
    can_restart = restarts and figures.kept_bytes > 0 and _os.can_be_thrifty()
    thrifty = _os.is_thrifty() or can_restart
    with_kept = not thrifty

    def kept_beside(histories: int) -> int:
        return TileFigures(1, 0, histories, most).kept_bytes if with_kept else 0

    after = estimate.after_bytes  # made when the tiles are done, so never beside them
    for tiles in range(figures.in_flight, 0, -1):
        least = min(figures.history_bytes, tiles * most, (tiles + 1) * most // 2)
        room = budget - rest - tiles * each
        histories = min(figures.history_bytes, tiles * most, max(room, 0))
        if histories and histories + kept_beside(histories) > room:  # kept come out of the room
            histories = int(room * histories / (histories + kept_beside(histories)))
        if histories >= least:
            break
    else:
        tiles, histories = 1, most
    return replace(
        estimate,
        memory_bytes=rest + max(tiles * each + histories + kept_beside(histories), after),
        thrifty=thrifty,
        tiles_in_flight=tiles,
        history_budget_bytes=histories,
    )


def given_memory_limit_bytes() -> int | None:
    """``ORSS_MEMORY_BUDGET_GB`` in bytes; None where it is not set.

    Raises:
        RunResourceError: it is set to something that is not a number of gigabytes above 0.
    """
    given = os.environ.get(MEMORY_BUDGET_VARIABLE, "").strip()
    if not given:
        return None
    try:
        gigabytes = float(given)
    except ValueError:
        gigabytes = math.nan
    if not 0 < gigabytes < math.inf:
        raise RunResourceError(
            f"{MEMORY_BUDGET_VARIABLE} is {given[:40]!r}: give the memory limit as a number of "
            "gigabytes above 0, such as 12 or 4.5, or unset it"
        )
    return int(gigabytes * 1e9)


def memory_budget_bytes() -> int:
    """``ORSS_MEMORY_BUDGET_GB``, else 80 % of the machine's memory."""
    if (given := given_memory_limit_bytes()) is not None:
        return given
    try:
        return int(0.8 * _os.physical_memory_bytes())
    except (AttributeError, ValueError, OSError):  # pragma: no cover - it cannot be told
        return 8_000_000_000


def surface_thread_bytes(bundle: RunBundle) -> int:
    """What each thread takes while it builds and looks up the shapes of layered ground; 0
    without layered surfaces. The shapes kept (:data:`~orss.scene.surface.CACHE_BYTES`) are
    within :data:`~orss.render.renderer.PROCESS_BYTES`."""
    return 0 if _surface_seconds(bundle, 1.0) <= 0 else _SURFACE_WORK_BYTES


def estimate_workers() -> int:
    """The threads a run is planned for."""
    return min(os.cpu_count() or 1, 8)


def _class_count(scene: SceneSpec) -> int:
    """The classes of the truth layers: of the ground and the objects, and those that layers
    and dirt name."""
    found = {scene.ground.semantic_class} | {o.semantic_class for o in scene.objects.values()}
    try:
        for surface in compile_surfaces(scene).surfaces:
            found.update(c for c in surface.row_classes if c is not None)
    except OrssError:  # they cannot be composed before the terrain is read
        pass
    return len(found)


def surface_spectra(scene: SceneSpec, unknown: int) -> int:
    """The most spectra one camera hit can be split into (:func:`~orss.render.split.
    spectra_per_hit`), from the documents: the materials of the surface that has most, its
    layers and dirt composed as the renderer composes them; each takes one spectrum there.
    ``unknown`` where they cannot be composed before the terrain is read.
    """
    try:
        surfaces = compile_surfaces(scene).surfaces
    except OrssError:
        return unknown
    return max((len(one.indices) for one in surfaces), default=0)


def _surface_seconds(bundle: RunBundle, hits: float) -> float:
    """Time to evaluate layered surfaces at ``hits``, as if every one met the dearest surface."""
    scene = bundle.expanded_scene
    drawn = {scene.ground.material, *bottom_materials(scene)}
    for item in scene.objects.values():
        drawn.update((item.slots or {}).values())
        if item.material is not None:
            drawn.add(item.material)
    per_million = max(
        (estimate_seconds_per_million(s) for name, s in surfaces_of(scene) if name in drawn),
        default=0.0,
    )
    return hits * per_million / 1e6 / _SURFACE_THREADS


#: Memory for each byte of a mesh file whose triangles cannot be counted (a model is read and
#: held once, whatever its copies): a grove of 420 library trees (86 MB of files) peaked at
#: 2.8 GB with two threads.
_BYTES_PER_MESH_BYTE = 20
#: Below this the mesh files are within the figure for the process.
_MESH_BYTES_NOTED = 100_000_000


def mesh_memory_bytes(bundle: RunBundle, scene_dir: Path, core_traces: bool = False) -> int:
    """Memory the scene's mesh files will take, judged before any is read; 0 when it is small
    or the files cannot be found. The triangles of a glTF file are counted from its header and
    costed as the renderer costs them (:func:`~orss.render.renderer.geometry_bytes`); another
    file is judged from its size. Where the Rust loop traces (``core_traces``), its own copy of
    the counted triangles is added, as the renderer adds it."""
    paths = [
        o.geometry.path
        for o in bundle.expanded_scene.objects.values()
        if isinstance(o.geometry, Mesh)
    ]
    counts: dict[str, int] = {}
    total = 0
    for path in dict.fromkeys(paths):
        found = count_mesh_triangles(scene_dir / path)
        if found is not None:
            counts[path] = found
            continue
        try:
            total += (scene_dir / path).stat().st_size * _BYTES_PER_MESH_BYTE
        except OSError:
            continue
    index = {path: i for i, path in enumerate(counts)}
    mesh_of = [index[p] for p in paths if p in index]
    placed = np.tile(np.eye(3), (len(mesh_of), 1, 1))
    total += geometry_bytes(list(counts.values()), mesh_of, placed)
    if core_traces:
        total += rust_loop.scene_copy_bytes_of(
            sum(counts.values()), len(counts), len(mesh_of), len(mesh_of), ()
        )
    return total if total >= _MESH_BYTES_NOTED else 0


def gas_views_seconds(span_nm: float, views: int) -> float:
    """Time the tables of ``views`` lattice views with gases take beyond one view's."""
    return views * (_GAS_VIEW_S + _GAS_VIEW_PER_NM_S * span_nm)


def with_gas_atmosphere(estimate: RunEstimate, span_nm: float, views: int = 0) -> RunEstimate:
    """``estimate`` with the atmosphere's share raised for a gas table over ``span_nm``, and for
    the ``views`` lattice views of a frame too wide for one."""
    extra = max(_GAS_ATMOSPHERE_S, _GAS_ATMOSPHERE_PER_NM_S * span_nm) - _ATMOSPHERE_S
    seconds = estimate.time_s + extra + gas_views_seconds(span_nm, views)
    return replace(
        estimate,
        time_s=seconds,
        time_max_s=_SLOW_FACTOR * seconds + 10.0,
        memory_bytes=estimate.memory_bytes + int(views * _GAS_VIEW_BYTES_PER_NM * span_nm),
    )


def _water_share(bundle: RunBundle, camera: Camera) -> float:
    """The share of the picture that shows water, from a 32 x 32 grid over the ground the
    camera sees (straight rays to the ground plane); all of it where there is no outline or
    the horizon is in view."""
    water = bundle.scene.water
    corners = camera.footprint()
    if water is None or water.outline is None or corners is None:
        return 0.0 if water is None else 1.0
    top_left, top_right, bottom_right, bottom_left = (np.array(c[:2]) for c in corners)
    at = (np.arange(32) + 0.5) / 32
    across, down = (g.reshape(-1, 1) for g in np.meshgrid(at, at))
    top = top_left + across * (top_right - top_left)
    bottom = bottom_left + across * (bottom_right - bottom_left)
    outline = InsideAreas([(a.outer_m, a.holes_m) for a in water.outline.areas])
    return float(outline.evaluate(top + down * (bottom - top)).mean())


def estimate_run(
    bundle: RunBundle,
    *,
    preview: bool = False,
    settings: PreviewSettings | None = None,
    scene_dir: Path | None = None,
    restarts: bool = False,
) -> RunEstimate:
    """The needs of a loaded run. With ``scene_dir``, where the scene's mesh paths start, the
    memory of large meshes is counted too (:func:`mesh_memory_bytes`): every check made before
    a run gives it, so that such a scene is refused before the meshes are loaded. ``restarts``:
    the caller starts its process again where the run needs that (:func:`in_memory_mode`);
    every other caller is planned with kept blocks."""
    settings = settings or PreviewSettings()
    run = bundle.run
    camera = run_camera(bundle, preview, settings)
    frame_pixels = camera.rows * camera.columns
    blur = run_blur(bundle, camera)
    traced = traced_camera(camera, blur.margin(camera.rows, camera.columns))
    pixels = traced.rows * traced.columns
    samples, step = run.samples_per_pixel, run.transfer_step_nm
    if preview:
        samples = min(samples, settings.samples_per_pixel)
        step = max(step, settings.transfer_step_nm)
    grid = bundle.spectral_grid.wavelengths_nm()
    nodes = max(math.ceil((grid[-1] - grid[0]) / step - 1e-9), 1) + 1
    bands = len(bundle.sensor.band_table())
    clear = bundle.atmosphere.model.type == "none"
    bases = 1 if clear else sky_bases(bool(os.environ.get("ORSS_GAS_TABLE")))
    materials = len(used_materials(bundle.expanded_scene))
    outputs: set[str] = {"instance_mask" if o == "instance_id" else o for o in run.outputs}

    # Bytes per pixel of each array, as the pipeline writes them.
    layers = {
        "radiance": 4 * bands,
        "toa_reflectance": 4 * bands,
        "surface_reflectance": 4 * bands,
        "dn": 3 * bands,  # digital numbers and saturation flags
        "instance_mask": 4,
        "class_mask": 2,
        "material_id": 2,
        "abundance": 4 * materials,
        "shadow_fraction": 4,
        "height": 4,
        "water_depth": 4,
        "water_depth_below": 4,
        **dict.fromkeys(VIEW_LAYERS, 4),
    }
    if isinstance(bundle.expanded_scene.ground, TerrainGround) and "height" in outputs:
        layers["ground_elevation"] = 4
        outputs = {*outputs, "ground_elevation"}
    scratch = (1 + bases) * nodes * 4 + 4 * bands  # transfer, and radiance always
    if "surface_reflectance" in outputs:
        scratch += nodes * 4
    scratch += sum(size for name, size in layers.items() if name in outputs - {"radiance"})
    if outputs & set(VIEW_LAYERS) and "height" not in outputs:
        scratch += layers["height"]  # measured to, though not written
    hills = isinstance(bundle.expanded_scene.ground, TerrainGround)
    if outputs & set(VIEW_LAYERS) and hills and "ground_elevation" not in outputs:
        scratch += 4  # the ground's elevation, likewise
    output = sum(size for name, size in layers.items() if name in outputs) + 3  # and the picture
    noisy = len(noise_wavelengths(grid, samples)) if run.noise_estimate else 0
    if noisy:
        # four estimates of every channel, the shadow map and the layer itself
        scratch += noisy * 4 * (4 * (1 + bases) + 1) + 4
        output += noisy * 4
    if not blur.is_identity:
        # the sharp band images (and light, sharp and blurred) and the blurred noise estimates
        scratch += (12 if "dn" in outputs else 4) * bands + noisy * 4 * 4 * (1 + bases)

    render = pixels * samples / _SAMPLES_PER_S
    if bundle.scene.water is not None:
        render *= 1.0 + _WATER_COST * _water_share(bundle, traced)
    # a document's water is pure water, which scatters
    water_solves = 0 if bundle.scene.water is None else 1 + bool(run.noise_estimate)
    assembly = pixels * len(grid) / _ASSEMBLY_POINTS_PER_S
    hits = samples * _HITS_PER_SAMPLE
    surfaces = _surface_seconds(bundle, pixels * hits)
    seconds = (0.2 if clear else _ATMOSPHERE_S) + _BUILD_S + render + surfaces + assembly
    seconds += water_solves * _WATER_SOLVE_S_PER_NODE * nodes
    if not blur.is_identity:
        # one image per band (twice with DN) and per noise estimate, one term per kernel tap
        images = bands * (2 if "dn" in outputs else 1) + noisy * 4 * (1 + bases)
        seconds += pixels * images * (2 * blur.half_width + 1) ** 2 / _BLUR_TAPS_PER_S
    workers = estimate_workers()
    streamed = "radiance" in outputs and pixels * scratch > STREAM_ABOVE_BYTES
    beside = memory_beside_renderer(pixels)
    first_pass_bytes = 0
    if streamed and run.surroundings is None:
        drawn = used_materials(bundle.expanded_scene)
        glint = any(
            isinstance(entry, GlassMaterial | MetalMaterial)
            or (isinstance(entry, Material) and entry.coat is not None)
            for entry in (bundle.expanded_scene.materials[name] for name in drawn)
        )
        small = first_pass_size(camera.rows, camera.columns, samples, glint)
        traced_samples = math.prod(small)
        seconds += traced_samples / _SAMPLES_PER_S
        seconds += surfaces * traced_samples / (pixels * samples)
        # the radiance each band's dark pixel is judged from, and a copy of it
        first_pass_bytes = min(frame_pixels, DARK_SAMPLE_PIXELS) * bands * 4 * 2
    if streamed:
        dn_bytes = max(1, min(4, (bundle.sensor.dn_bit_depth + 7) // 8))
        arrays: list[tuple[tuple[int, ...], int]] = [
            ((bands,), 4) for name in _SPECTRAL if name in outputs
        ]
        if "dn" in outputs:
            arrays += [((bands,), dn_bytes), ((bands,), 1)]  # and the saturation flags
        if "abundance" in outputs:
            arrays.append(((materials,), 4))
        arrays += [((), size) for name, size in layers.items() if name in outputs - _NOT_SCALAR] + [
            ((), 4)
        ] * noisy
        height = None
        # a frame camera's fixed-pattern maps are made for the block being detected, in
        # float32; a pushbroom's is one row, which is nothing beside it
        detector, per_pixel = bundle.sensor.detector, 0
        if "dn" in outputs and isinstance(bundle.sensor.camera, FramingCamera):
            per_pixel = (
                4
                * bands
                * sum(
                    figure > 0
                    for figure in (
                        detector.prnu_relative_std,
                        detector.drnu_relative_std,
                        detector.offset_nonuniformity_electrons,
                    )
                )
            )
        if blur.is_identity:  # the blocks in work: a tile's rows and a column group
            height = min(camera.rows, tile_px(samples))
            width = min(camera.columns, COLUMN_GROUP_WIDTH)
            work = height * width * (2 * scratch + per_pixel)
        else:  # rows of tiles and the margin, at the full width, held and gathered
            held = 2 * 128 + 2 * blur.margin(camera.rows, camera.columns)
            sharp = 4 * bands * (2 if "dn" in outputs else 1) + noisy * 4 * 4 * (1 + bases)
            work = min(traced.rows, held) * traced.columns * (2 * sharp + per_pixel)
        unfinished = _unfinished_chunk_bytes(arrays, camera.rows, camera.columns, height)
        beside = 4 * STRIP_BYTES + work + unfinished + pixels * _STREAM_PIXEL_BYTES
        beside += first_pass_bytes
    # the tiles in flight, as when the run is planned: the budget of this machine. What the
    # scene is made of says which loop will trace it, and what its rays can leave
    made_of = [bundle.expanded_scene.materials[n] for n in used_materials(bundle.expanded_scene)]
    glass_or_metal = any(isinstance(m, GlassMaterial | MetalMaterial) for m in made_of)
    coated = any(isinstance(m, Material) and m.coat is not None for m in made_of)
    wet = bundle.scene.water
    core_traces = rust_loop.chosen() and not (
        # what the core leaves to the Python tracer, as the compiled scene shows it: a gloss
        # is a coat on a material that is drawn, layered or not
        glass_or_metal
        or coated
        or samples > 1 << 16
        or wet is not None
        or isinstance(bundle.expanded_scene.ground, TerrainGround)
    )
    bed = 0 if wet is None else len(set(bottom_materials(bundle.expanded_scene)))
    split = surface_spectra(bundle.expanded_scene, 2 * materials) if surfaces else 0
    rays = Rays.of(
        glass_or_metal=glass_or_metal,
        gloss=coated,
        water_spectra=bed,
        scatters=True,
        bed_spectra=bed,
        spectra_per_hit=split,
        waiting=not core_traces,
    )
    n_wavelengths = int((grid[-1] - grid[0]) // step) + 2  # of the transfer
    figures = tile_figures(
        RenderSettings(
            samples_per_pixel=samples,
            tile_size=tile_px(samples),
            shadow_splits=run.shadow_splits,
            noise_wavelength_nm=(noise_wavelengths(grid, samples) if run.noise_estimate else ()),
        ),
        traced.rows,
        traced.columns,
        bases,
        n_wavelengths,
        split,
        glass_or_metal,
        0 if wet is None else water_tile_bytes(bed, n_wavelengths, scatters=True, walled=True),
        rays=rays,
        truth_names=materials + _class_count(bundle.expanded_scene),
    )
    after = 0
    if not streamed:  # put together after its tiles
        after, beside = beside, 0
    if water_solves:  # the columns solved while the run is prepared, and kept
        beside += water_solves * _WATER_COLUMN_BYTES_PER_NODE * nodes + _WATER_SOLVER_BYTES
    per_thread = surface_thread_bytes(bundle)
    memory = PROCESS_BYTES + beside + max(figures.total_bytes + workers * per_thread, after)
    memory += min(bundle.map_pixels, MAX_SCENE_TEXELS)
    if core_traces:  # its own copy of the texture images; that of the triangles is with them
        memory += min(bundle.map_pixels, MAX_SCENE_TEXELS)
    ground, terrain_bytes = bundle.expanded_scene.ground, 0
    if isinstance(ground, TerrainGround):
        # nothing is read here, so the mesh is taken at its limit, which a smooth one reaches
        terrain_bytes = (ground.elevation.max_triangles or MAX_TRIANGLES) * _TERRAIN_BYTES
        if bundle.expanded_scene.objects:
            terrain_bytes += SEATING_BYTES  # finding the ground under them
        memory += terrain_bytes
    follow_bytes = follow_memory_bytes(bundle.expanded_scene, scene_dir)
    memory += follow_bytes
    if scene_dir is not None:
        memory += mesh_memory_bytes(bundle, scene_dir, core_traces)
    estimate = RunEstimate(
        camera.rows,
        camera.columns,
        samples,
        _FAST_FACTOR * seconds,
        _SLOW_FACTOR * seconds + 10.0,
        memory,
        0 if streamed else pixels * scratch,
        frame_pixels * output + _METADATA_BYTES,
        surfaces,
        terrain_bytes=terrain_bytes,
        follow_bytes=follow_bytes,
        streamed=streamed,
        beside_bytes=beside,
        after_bytes=after,
        mapped_bytes=0 if streamed else pixels * scratch,
    )
    return in_memory_mode(
        estimate,
        figures,
        restarts,
        per_tile_bytes=per_thread,
        workers=workers,
    )
