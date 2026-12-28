"""The renderer: tiles of a scene traced once, shaded at any wavelengths.

    scene = compile_scene(document, seed=run.seed, assets_dir=directory)
    renderer = Renderer(scene, camera, sun_zenith_deg, sun_azimuth_deg, sky_bases, settings)
    for tile in renderer.tiles():
        block = tile.transfer(wavelength_nm)      # a TransferBlock for radiance assembly
        truth = tile.truth                        # labels from the same camera samples

Every random number belongs to its pixel and sample, so results do not depend on the tiles, the
order or number of workers, to the last bit. A block whose path histories pass
:data:`TABLE_LIMIT_BYTES` is traced as quarters (:meth:`Renderer.trace_tile`), and the histories of
the tiles in flight share one budget (:mod:`orss.render.ledger`).
A tile traced without wavelengths keeps its histories, so new spectra need only shading.
"""

from __future__ import annotations

import functools
import logging
import math
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss import _os, rust_core
from orss.atmosphere.model import IsotropicSky, SkyBasis
from orss.atmosphere.sky import provenance_spec
from orss.core import SpectralGrid
from orss.errors import RenderError
from orss.geo import TerrainSurface
from orss.render import embree_c, glint, rust_loop
from orss.render.camera import Camera, direction_vector
from orss.render.geometry import Geometry
from orss.render.histories import Histories, HistoryLimitError
from orss.render.intersect import make_intersector, plan_storage
from orss.render.ledger import LEDGER, Share
from orss.render.materials import GLOSS, LEAF, SPECULAR, Specular
from orss.render.scene import RenderScene, SceneLabels
from orss.render.specular import CAUSTIC_ALPHA
from orss.render.split import spectra_per_hit
from orss.render.streams import MAX_BOUNCES
from orss.render.terrain import TerrainMesh
from orss.render.tracer import (
    NOISE_GROUPS,
    SurfaceShares,
    TraceResult,
    TraceScene,
    TraceSettings,
    trace_block,
)
from orss.render.transfer import TransferBlock
from orss.render.water import water_shape_sha256
from orss.render.water_column import DEEPEST_NODE_M
from orss.render.water_trace import (
    WaterTrace,
    bed_spectra,
    bottom_spectra,
    scene_water_bytes,
    water_records_per_pixel,
)

__all__ = ["RenderSettings", "Renderer", "Tile", "TruthBlock", "transfer_grid"]

FloatArray = NDArray[np.float64]
_LOG = logging.getLogger(__name__)


#: the numbers of ways a shadowed camera hit can be followed
SHADOW_SPLITS = (1, 2, 4, 8, 16)


@dataclass(frozen=True, kw_only=True)
class RenderSettings:
    """How to render.

    Attributes:
        samples_per_pixel: camera paths per pixel.
        seed: all randomness of the tracing follows from it.
        tile_size: pixels along the side of a tile.
        max_depth: most surface reflections in a path; the share of paths cut off is reported.
            Dense leaf canopies need about 60 for 0.1% in the near infrared.
        roulette_from, roulette_survival: from this bounce a path goes on with this probability
            (and is reweighted, which is unbiased); ``roulette_survival = 1`` turns it off.
        stratify_pixels: place each pixel's samples on a scrambled net (less noise at edges).
            Off: independent uniform positions, so that the error of a sliver of a pixel is
            binomial, which some statistical tests assume.
        shadow_splits: a camera hit that gets no direct sun (it faces away or something is in
            the way) is followed this many times, each with its share of the weight: less noise
            in shadow for more rays there, none elsewhere. 1, 2, 4, 8 or 16; 1: not at all.
        sky_sampling: next-event estimation towards the bright parts of the sky, weighted
            against surface sampling; one more ray per vertex. ``None``: on when the sky has
            more than the isotropic basis.
        samples_per_batch: samples traced at once (memory).
        buffer_limit: history records held before merging (memory).
        backend: ``"auto"``, ``"embree"`` or ``"mitsuba"``.
        workers: tiles traced at the same time (threads; only with the embree backend). 0 (the
            default): one per processor, at most 8. Results do not depend on it.
    """

    samples_per_pixel: int = 64
    seed: int = 0
    tile_size: int = 128
    max_depth: int = 24
    roulette_from: int = 5
    roulette_survival: float = 0.8
    stratify_pixels: bool = True
    sky_sampling: bool | None = None
    samples_per_batch: int = 16
    buffer_limit: int = 2_000_000
    backend: str = "auto"
    workers: int = 0
    #: wavelengths at which each tile also gets a noise estimate (:attr:`Tile.noise`), nm;
    #: the image is the same bytes with or without
    noise_wavelength_nm: tuple[float, ...] = ()
    #: for calibrating that estimate only: draw each of its groups as an independent net,
    #: which makes the estimate unbiased and the image noisier
    noise_sub_nets: bool = False
    #: keep what :meth:`Tile.surface_reflectance` needs; the image is the same bytes without
    surface_reflectance: bool = False
    #: a camera hit that gets no direct sun is followed this many times
    shadow_splits: int = 4
    #: trace glass and bare metal no smoother than ``alpha`` 0.1 after a diffuse bounce, which
    #: blurs their caustics and takes away their fireflies; biased
    #: (docs/science/physics/rendering.md)
    caustic_roughening: bool = True
    #: memory for tiles being worked on, without their path histories, bytes; 0: a third of
    #: the machine's, up to 2.5 GiB
    memory_budget_bytes: int = 0
    #: memory the path histories of the tiles in flight may take together, bytes; 0: a sixth of
    #: the machine's, 2 to 4 GiB (a quarter on a machine of less than 8 GiB). The image does not
    #: depend on it
    history_budget_bytes: int = 0

    def __post_init__(self) -> None:
        for name in (
            "samples_per_pixel",
            "tile_size",
            "max_depth",
            "samples_per_batch",
            "buffer_limit",
        ):
            if getattr(self, name) < 1:
                raise RenderError(f"{name} must be at least 1, got {getattr(self, name)}")
        if self.max_depth >= MAX_BOUNCES:
            raise RenderError(
                f"max_depth must be below {MAX_BOUNCES}, the bounces the random numbers of a "
                f"sample have room for: {self.max_depth}"
            )
        if self.shadow_splits not in SHADOW_SPLITS:
            raise RenderError(f"shadow_splits must be one of {SHADOW_SPLITS}: {self.shadow_splits}")
        if min(self.seed, self.roulette_from, self.workers) < 0:
            raise RenderError("seed, roulette_from and workers must not be negative")
        if not 0 < self.roulette_survival <= 1:
            raise RenderError(f"roulette_survival must be in (0, 1]: {self.roulette_survival}")


def transfer_grid(start_nm: float, stop_nm: float, step_nm: float = 5.0) -> NDArray[np.float64]:
    """A transfer grid from ``start_nm`` to exactly ``stop_nm`` at most ``step_nm`` apart.

    Pass the first and last wavelength of the atmosphere tables' grid: assembly never
    extrapolates.
    """
    if not (stop_nm > start_nm > 0 and step_nm > 0):
        raise RenderError("need 0 < start_nm < stop_nm and step_nm > 0")
    count = int(np.ceil((stop_nm - start_nm) / step_nm - 1e-9)) + 1
    return np.linspace(start_nm, stop_nm, count)


#: share of paths cut at ``max_depth`` above which :attr:`Renderer.issues` says so
TRUNCATED_SHARE_REPORTED = 0.01
#: share of sun or sky rays leaving the terrain low above which :attr:`Renderer.issues` says so
EDGE_SHARE_REPORTED = 0.01
#: farthest the camera's target may be from the terrain under it, metres
TARGET_TOLERANCE_M = 0.01
#: points along each side of the image whose rays must meet the terrain
_FRAME_POINTS = 257
#: stands in a traced block for histories that are kept elsewhere or gone
_NO_HISTORIES = Histories(0, 1)
#: what an allocator that keeps freed blocks adds to the histories, as a share of them
#: (measured on macOS without ``MallocLargeCache=0``: up to 0.59)
_KEPT_BLOCKS_SHARE = 0.6
#: interpreter, libraries and the assembly's working memory, bytes (measured, as the two below)
PROCESS_BYTES = 600_000_000
#: tracing state of one tile per pixel of it, bytes
_TRACE_BYTES_PER_PIXEL = 3_000
#: ... and per pixel, sample of a batch and way a camera hit is followed, if every hit is split
_TRACE_BYTES_PER_PATH = 640
#: the most that building a net takes while it is built, per pixel and point
_NET_BUILD_BYTES = 70
#: per value of a tile's transfer (pixel, channel, wavelength), bytes: 4 as shaded, 8 in the
#: block, and what the allocator keeps of the temporaries
_VALUE_BYTES = 20
#: what is kept per camera sample to find each pixel's most frequent instance, bytes
_SEEN_BYTES = 24
#: a record of a path while it waits to be merged, and the copies merging makes of it
_RECORD_BYTES = 270
#: per pixel and material or class of the truth layers: the sum as a double, the same again
#: while a batch is added or the layer is finished, the result kept and its float32 copies
_TRUTH_BYTES = 28
#: per spectrum a camera hit is split into, sample of a batch and pixel: its share of the
#: hit, a float32 (:class:`~orss.render.split.FirstHitSplit`)
_SPLIT_SHARE_BYTES = 4
#: each written-out copy of a triangle in the scene arrays and the intersector, bytes; and each
#: triangle of a written-out mesh once more, for the mesh as read. Together 550 for a mesh placed
#: once: 526 measured as the peak of building ``Geometry`` and Embree for 1 002 528 triangles
#: (macOS arm64, 2026-12-22)
_TRIANGLE_BYTES, _MESH_TRIANGLE_BYTES = 200, 350
#: a terrain triangle, held once however many workers: 145 while its intersector is built (of
#: which Embree's copies and tree 86 to 140) and 13 for the surface (measured, 0.5 to 4 million).
#: The terrain is one mesh of its own and is never instanced
_TERRAIN_TRIANGLE_BYTES = 200
#: one triangle of a mesh stored once (instanced route): the mesh as read, the scene arrays of it
#: and Embree's copy and tree; and one placement (its arrays here and Embree's instance)
#: Measured on 1.5 million triangles of library trees: 330 as read, 280 in the scene arrays,
#: 80 in Embree.
_SHARED_TRIANGLE_BYTES, _PLACEMENT_BYTES = 700, 2_000
#: parts of objects less than this below the water are not said to be under it: a sphere or a
#: cylinder resting at the water's level reaches a few millimetres below it as triangles, m
_SUBMERGED_M = 0.01
#: a tile whose merged table of path histories takes more than this, by the tracers' counts, is
#: traced as four quarters. A constant, never the machine's memory, so that the tiles and with
#: them the bytes of a run are the same everywhere
TABLE_LIMIT_BYTES = 288 * 2**20
#: what merging and shading a table takes, as a multiple of the table itself. From 256 samples a
#: pixel it takes more (measured: up to 6.8 in the Python tracer, 3.6 in the Rust loop), so such
#: tiles are split sooner
_HISTORY_COPIES, _PYTHON_COPIES, _RUST_COPIES = 3, 7, 4
_MANY_SAMPLES = 256
#: camera samples a second on eight cores of an Apple M-series machine, order of magnitude
_SAMPLES_PER_SECOND = 1.0e6


def _check_camera(camera: Camera, terrain: TerrainSurface) -> None:
    x, y, z = camera.target_m
    ground = float(terrain.height(x, y, outside_nan=True))
    if not abs(z - ground) <= TARGET_TOLERANCE_M:
        where = "is off the terrain" if math.isnan(ground) else f"is at z {ground:.3f} m there"
        raise RenderError(
            f"the camera's target ({x:g}, {y:g}, {z:g}) must be on the terrain, which {where}; "
            "use camera.on_terrain(terrain)"
        )
    # where the rays start: the camera, or for parallel rays the corners of its plane
    starts = camera.position_m[None]
    if camera.projection == "orthographic":
        u = np.array([0.0, camera.cols, camera.cols, 0.0])
        v = np.array([0.0, 0.0, camera.rows, camera.rows])
        starts = camera.rays(u, v)[0]
    beneath = terrain.height(starts[:, 0], starts[:, 1], outside_nan=True)
    under = starts[:, 2] <= beneath  # False beyond the mesh, where there is no ground
    if under.any():
        worst = int(np.flatnonzero(under)[0])
        raise RenderError(
            f"the camera, at z {starts[worst, 2]:.1f} m, is not above the ground beneath it "
            f"({beneath[worst]:.1f} m); raise altitude_m or move the view"
        )


def frame_overhang(camera: Camera, ground: TerrainMesh) -> tuple[float, str] | None:
    """How far past the edge of the terrain the rim of the frame sees, metres, and past which
    side (``'north'``...); ``None`` if it does not. A quick look: what slips between its rays is
    found while tracing and reported in :attr:`Renderer.issues`.

    Raises:
        RenderError: part of the frame looks at or above the horizon.
    """
    u = np.linspace(0.0, camera.cols, _FRAME_POINTS)
    v = np.linspace(0.0, camera.rows, _FRAME_POINTS)
    ends = np.full(_FRAME_POINTS, 0.0)
    across = np.concatenate([u, u, ends, ends + camera.cols])
    down = np.concatenate([ends, ends + camera.rows, v, v])
    origin, direction = camera.rays(across, down, ground.origin_m)
    # as the tracer: start just above the ground, so that a far camera loses no precision
    ceiling = ground.top_m + 1.0
    far = (direction[:, 2] < 0) & (origin[:, 2] > ceiling)
    origin = origin.copy()
    origin[far] += ((ceiling - origin[far, 2]) / direction[far, 2])[:, None] * direction[far]
    distance, face = ground.hits(origin.astype(np.float32), direction.astype(np.float32))
    # a ray that passes under the edge and then meets the ground from below has also seen past it
    missed = ~np.isfinite(distance) | ground.from_below(direction, face)
    if not missed.any():
        return None
    o, d = origin[missed], direction[missed]
    if (d[:, 2] >= 0).any():
        raise RenderError("part of the frame looks at or above the horizon; tilt the camera less")
    # where those rays still are between the highest ground and the lowest
    found = np.concatenate(
        [o + ((level - o[:, 2]) / d[:, 2])[:, None] * d for level in (ground.top_m, ground.low_m)]
    )
    beyond = float(ground.overhang_m(found).max())
    return max(float(math.ceil(beyond)), 1.0), ground.side_of(found)


def _check_frame(camera: Camera, ground: TerrainMesh) -> None:
    """Refuse a frame that sees past the edge of the terrain, saying how far past."""
    past = frame_overhang(camera, ground)
    if past is None:
        return
    beyond, side = past
    raise RenderError(
        f"the frame reaches up to {beyond:.0f} m beyond the terrain, on its {side} side; use "
        "terrain at least that much wider (build_terrain's extent_m), a smaller image "
        "or a steeper view"
    )


def memory_budget(settings: RenderSettings) -> int:
    """Bytes allowed for tiles in flight."""
    if settings.memory_budget_bytes:
        return settings.memory_budget_bytes
    try:
        physical = _os.physical_memory_bytes()
    except (AttributeError, OSError, ValueError):  # pragma: no cover - it cannot be told
        physical = 8 * 2**30
    # room for two tiles of 64 samples and about a hundred wavelengths from 8 GiB of memory
    return int(min(physical // 3, 5 * 2**29))


def history_budget(settings: RenderSettings) -> int:
    """Bytes the path histories of the tiles in flight may take together."""
    if settings.history_budget_bytes:
        return settings.history_budget_bytes
    try:
        physical = _os.physical_memory_bytes()
    except (AttributeError, OSError, ValueError):  # pragma: no cover - it cannot be told
        physical = 8 * 2**30
    return int(min(max(physical // 6, min(physical // 4, 2 * 2**30)), 4 * 2**30))


def tile_bytes(
    settings: RenderSettings,
    rows: int,
    cols: int,
    n_sky_bases: int,
    n_wavelengths: int,
    spectra_per_hit: int = 0,
    specular: bool = False,
    truth_names: int = 0,
) -> int:
    """Most memory one tile takes while traced and turned into its block, bytes, without its
    path histories (:func:`history_bytes`): what follows from the settings.

    A tile is first traced and shaded, then turned into its block; the two are never alive
    together, so the figure is the larger of them:

    - traced: the state of the paths, the nets, the sums of the noise estimate, the camera
      samples kept, the shares of a split camera hit and the shaded values, ``pixels * (1 +
      bases) * wavelengths`` floats;
    - as a block: those values again as doubles and the temporaries (``_VALUE_BYTES`` a
      value, measured on macOS with 9 channels and 405 wavelengths), with the sums and
      samples still held.

    ``spectra_per_hit`` is what a camera hit of a layered surface is split into
    (:func:`~orss.render.split.spectra_per_hit`): its share of each spectrum is held for the
    samples of a batch. The histories of the split spectra are histories like any other, and
    are counted by :func:`history_bytes`. ``truth_names`` is the materials and classes of the
    scene: the truth layers hold a share of each for every pixel (:data:`_TRUTH_BYTES`).
    """
    pixels = min(settings.tile_size, rows) * min(settings.tile_size, cols)
    points = 1 << max(settings.samples_per_pixel - 1, 0).bit_length()
    # two bytes a point for the order of each net: three, one more for glass or metal and one
    # for layered ground
    sampler = 2 * (3 + specular + bool(spectra_per_hit)) * points
    channels = 1 + n_sky_bases
    batch = min(settings.samples_per_pixel, settings.samples_per_batch)
    split = _SPLIT_SHARE_BYTES * spectra_per_hit * batch
    # as if every camera hit of a batch were in shadow and so followed ``shadow_splits`` ways
    trace = max(_TRACE_BYTES_PER_PIXEL, _TRACE_BYTES_PER_PATH * batch * settings.shadow_splits)
    trace += _NET_BUILD_BYTES * points  # one net is built at a time
    # the noise estimate's sums and the estimates made of them
    noise = 2 * 8 * NOISE_GROUPS * channels * len(settings.noise_wavelength_nm)
    seen = _SEEN_BYTES * settings.samples_per_pixel
    values = channels * n_wavelengths
    traced = trace + sampler + split + 4 * values
    truth = _TRUTH_BYTES * truth_names
    return pixels * (noise + seen + truth + max(traced, _VALUE_BYTES * values))


@dataclass(frozen=True)
class Rays:
    """What one way of a camera sample can leave in a tile's histories.

    ``terms``: the most histories one vertex can begin (its BSDF's terms); ``spectra_per_hit``
    what a camera hit of a layered surface is split into; ``per_pixel`` the records of level
    water, which are a pixel's and not a sample's; ``symbols_per_term`` the most spectra one
    term appends; ``waiting``: whether records wait to be merged, as they do in the Python
    tracer and not in the core.
    """

    terms: int = 2
    spectra_per_hit: int = 0
    per_pixel: int = 0
    symbols_per_term: int = 1
    waiting: bool = True

    @classmethod
    def of(
        cls,
        *,
        glass_or_metal: bool,
        gloss: bool,
        two_spectra: bool = True,
        water_spectra: int = 0,
        scatters: bool = False,
        bed_spectra: int = 0,
        spectra_per_hit: int = 0,
        waiting: bool = True,
    ) -> Rays:
        """For a scene with these kinds of surface; ``two_spectra``: a surface mixes two, or is
        a leaf; ``water_spectra``: the bottom spectra a pixel of its water can see, 0 without
        water; ``bed_spectra``: those of a bed with walls or a slope, 0 for a level one."""
        # a pane's seven terms and its mirror's two; a gloss two more than its substrate
        terms = 9 if glass_or_metal else 4 if gloss else 1 + two_spectra
        per_pixel = 0
        if water_spectra:
            # under water, sun and sky by two ways and the mirror; beside a wall or a slope
            # five more for each spectrum of the bed, and two of the light between
            terms = max(terms, 6 + (5 * bed_spectra + 2 if bed_spectra else 0))
            # twice: a pixel across a step of the bottom
            per_pixel = 2 * water_records_per_pixel(water_spectra, scatters, bed_spectra > 0)
        width = 3 if glass_or_metal or water_spectra else 1
        return cls(terms, spectra_per_hit, per_pixel, width, waiting)


def history_bytes(settings: RenderSettings, pixels: int, n_sky_bases: int, rays: Rays) -> int:
    """The most the path histories of a tile of ``pixels`` take, bytes.

    That is the tile's limit, or less where its rays cannot fill that: each way of a sample
    begins at most ``terms`` histories at each of its ``max_depth + 1`` vertices, one as it
    leaves the scene, and one for each spectrum of a split camera hit.
    """
    samples = pixels * settings.samples_per_pixel
    path = (settings.max_depth + 1) * rays.terms + 1 + rays.spectra_per_hit
    pairs = samples * settings.shadow_splits * path + pixels * rays.per_pixel
    # Histories.table_bytes, with a history of its own for every pair
    width = (settings.max_depth + 1) * rays.symbols_per_term
    table = pairs * (36 + 8 * (1 + n_sky_bases) + 2 * width)
    if rays.waiting:  # each vertex records the sun and the sky apart
        waiting = _RECORD_BYTES * min(settings.buffer_limit, 2 * pairs)
    else:  # what the answer to one batch of rays may add to the core's table
        batch = pixels * min(settings.samples_per_pixel, settings.samples_per_batch)
        waiting = (24 + 8 * (1 + n_sky_bases)) * min(pairs, batch * settings.shadow_splits)
    table = min(TABLE_LIMIT_BYTES, table)
    if settings.samples_per_pixel >= _MANY_SAMPLES:  # measured only as a sum there
        return _HISTORY_COPIES * table + waiting
    return _history_peak(_HISTORY_COPIES, table, waiting)


def _history_peak(copies: int, table: int, waiting: int) -> int:
    """The most of ``table`` bytes of histories and ``waiting`` bytes of records at once.

    Records wait only while paths are traced, when the table is merged with them (the table
    there before and the new one). It is shaded, ``copies`` times the table, after the last
    merge, when none waits."""
    return max(copies * table, (copies - 1) * table + waiting)


@dataclass(frozen=True)
class TileFigures:
    """The tiles in flight and what they take: ``in_flight`` of them, ``fixed_bytes`` each
    without histories, and ``history_bytes`` for the histories of all together, of which any
    one may take ``most_bytes``. :attr:`kept_bytes` comes on top where freed blocks are kept."""

    in_flight: int
    fixed_bytes: int
    history_bytes: int
    most_bytes: int

    @property
    def total_bytes(self) -> int:
        return self.in_flight * self.fixed_bytes + self.history_bytes

    @property
    def kept_bytes(self) -> int:
        return _with_kept_blocks(self.history_bytes) - self.history_bytes


def _with_kept_blocks(history_bytes: int) -> int:
    """The process memory that ``history_bytes`` of histories may come to."""
    if not _os.large_blocks_are_kept():
        return history_bytes
    return history_bytes + int(_KEPT_BLOCKS_SHARE * history_bytes)


def tile_figures(
    settings: RenderSettings,
    rows: int,
    cols: int,
    n_sky_bases: int,
    n_wavelengths: int,
    spectra_per_hit: int = 0,
    specular: bool = False,
    water_bytes: int = 0,
    rays: Rays | None = None,
    truth_names: int = 0,
) -> TileFigures:
    """The tiles of a ``rows`` by ``cols`` image traced at once and their memory.

    As many as the workers, the tiles of the image and the fixed parts in
    :func:`memory_budget` allow. The histories of all get the most each may take, up to
    :func:`history_budget`: where that is less, a tile that needs more waits.
    """
    fixed = water_bytes + tile_bytes(
        settings,
        rows,
        cols,
        n_sky_bases,
        n_wavelengths,
        spectra_per_hit,
        specular,
        truth_names,
    )
    size = settings.tile_size
    tiles = -(-rows // size) * -(-cols // size)
    workers = settings.workers or min(os.cpu_count() or 1, 8)
    in_flight = max(1, min(workers, tiles, memory_budget(settings) // fixed))
    rays = rays or Rays(spectra_per_hit=spectra_per_hit)
    pixels = min(size, rows) * min(size, cols)
    most = history_bytes(settings, pixels, n_sky_bases, rays)
    # every tile in flight may take the most, so none waits unless the budget is less than that
    held = max(most, min(history_budget(settings), in_flight * most))
    return TileFigures(in_flight, fixed, held, most)


@dataclass(frozen=True)
class RenderEstimate:
    """What a render will need. ``seconds`` is an order of magnitude only."""

    peak_bytes: int
    seconds: float
    tiles_in_flight: int
    kept_bytes: int = 0
    """Part of ``peak_bytes`` that freed blocks the allocator keeps may take; 0 in a process
    that keeps none."""
    figures: TileFigures | None = None
    """The tiles in flight that the peak counts."""


def _split_spectra(scene: RenderScene) -> int:
    layered = scene.layered
    return 0 if layered is None else spectra_per_hit(scene.materials, layered)


def scene_rays(scene: RenderScene, *, waiting: bool) -> Rays:
    """:class:`Rays` of a compiled scene; ``waiting``: whether the Python tracer traces it."""
    table, water = scene.materials, scene.water
    leaves = bool((table.kind == LEAF).any())
    return Rays.of(
        glass_or_metal=table.has_specular,
        gloss=bool((table.kind == GLOSS).any()),
        two_spectra=leaves or bool((table.mix > 0).any() or (table.mix_texture >= 0).any()),
        water_spectra=0 if water is None else bottom_spectra(scene),
        scatters=water is not None and water.optics.scatters,
        bed_spectra=bed_spectra(scene),
        spectra_per_hit=_split_spectra(scene),
        waiting=waiting,
    )


def geometry_bytes(
    face_counts: Sequence[int],
    mesh_of: Sequence[int],
    linear: NDArray[np.float64],
) -> int:
    """What a scene's meshes take, bytes, from their triangles and where each is placed
    (arguments as :func:`~orss.render.intersect.plan_storage`)."""
    plan = plan_storage(face_counts, mesh_of, linear)
    flat, shared, placements = plan.flat_triangles, plan.shared_triangles, plan.placements
    if placements and embree_c.problem() is not None:  # every copy will be written out
        flat, shared, placements = plan.placed_triangles, 0, 0
    written = set(mesh_of)
    if placements:  # an instanced mesh is in ``shared``, which includes it as read
        written = {i for i, one in zip(mesh_of, plan.instanced, strict=True) if not one}
    read = sum(face_counts[i] for i in written)
    found = flat * _TRIANGLE_BYTES + read * _MESH_TRIANGLE_BYTES
    return found + shared * _SHARED_TRIANGLE_BYTES + placements * _PLACEMENT_BYTES


def _truth_names(scene: RenderScene) -> int:
    return len(scene.labels.materials) + len(scene.labels.classes)


def estimate_render(
    scene: RenderScene,
    camera: Camera,
    settings: RenderSettings,
    n_sky_bases: int,
    n_wavelengths: int,
    terrain: TerrainSurface | None = None,
) -> RenderEstimate:
    """Peak memory and rough time, before anything is traced.

    ``peak_bytes`` covers the process, the scene, the tiles in flight and the truth layers. It
    does not cover what the caller keeps of the finished blocks.
    """
    terrain = terrain or scene.terrain
    core_traces = rust_loop.would_trace(
        scene.materials,
        terrain is not None,
        settings.samples_per_pixel,
        scene.water is not None,
    )
    figures = tile_figures(
        settings,
        camera.rows,
        camera.cols,
        n_sky_bases,
        n_wavelengths,
        _split_spectra(scene),
        scene.materials.has_specular,
        scene_water_bytes(scene, n_wavelengths),
        scene_rays(scene, waiting=not core_traces),
        _truth_names(scene),
    )
    in_flight = figures.in_flight
    geometry = geometry_bytes(
        [len(m.faces) for m in scene.meshes],
        [i.mesh for i in scene.instances],
        np.array([i.matrix[:, :3] for i in scene.instances]).reshape(-1, 3, 3),
    )
    ground = 0 if terrain is None else terrain.triangle_count * _TERRAIN_TRIANGLE_BYTES
    peak = PROCESS_BYTES + geometry + ground + figures.total_bytes
    peak += figures.kept_bytes
    if scene.dry is not None:  # the trees of the floating meshes, to find their insides
        peak += scene.dry.triangles * _SHARED_TRIANGLE_BYTES
    # the maps of mesh slots, held once whatever the copies
    peak += sum(texture.values.nbytes for texture in scene.materials.textures)
    if core_traces:
        peak += rust_loop.scene_copy_bytes_of(
            sum(len(m.faces) for m in scene.meshes),
            len(scene.meshes),
            len(scene.instances),
            sum(len(i.materials) for i in scene.instances),
            scene.materials.textures,
        )
    samples = camera.rows * camera.cols * settings.samples_per_pixel
    speedup = min(in_flight, 8) / 8
    seconds = samples / (_SAMPLES_PER_SECOND * max(speedup, 0.25))
    return RenderEstimate(int(peak), float(seconds), int(in_flight), figures.kept_bytes, figures)


_TIE_SHARE = 1e-6
"""Class shares this close are equal. A share is a count of camera samples over their number,
less or plus the ``float32`` fractions of layered surfaces: rounding reaches about 1e-7, and one
sample of 4096 is 2.4e-4."""


def _largest_class(abundance: np.ndarray, instance_class: np.ndarray) -> NDArray[np.int32]:
    """The most abundant class of each pixel of ``abundance`` ``(pixels, classes)``. Where
    several share the most (within :data:`_TIE_SHARE`), the class of the pixel's
    ``instance_id`` wins if it is one of them, else the lowest index; so ``class_mask`` and
    ``instance_mask`` do not contradict each other on a tie. -1 where nothing was seen."""
    seen = abundance.sum(axis=-1) > 0
    tied = abundance >= abundance.max(axis=-1, keepdims=True) - _TIE_SHARE
    own = np.maximum(instance_class, 0)
    takes_own = (instance_class >= 0) & np.take_along_axis(tied, own[:, None], axis=1)[:, 0]
    chosen = np.where(takes_own, own, tied.argmax(axis=-1))
    return np.where(seen, chosen, -1).astype(np.int32)


@dataclass(frozen=True, eq=False)
class TruthBlock:
    """Labels of a tile from its camera samples (first hit of each), all ``(rows, cols[, n])``.

    ``material_id`` and ``class_id`` are the most abundant (a tie of classes goes to the class
    of the pixel's ``instance_id``); ``instance_id`` the most frequent (0 ground); all -1 where
    nothing was seen. ``shadow_fraction`` is the share of the visible
    surface that the sun does not light (over water, of the water's surface, not the
    bottom), ``height_m`` the mean height above the ground plane,
    or above the terrain under each point, averaged over what has terrain under it (NaN where
    nothing was seen, or only objects past its edge). With terrain,
    ``ground_elevation_m`` is the mean elevation of that terrain in its vertical datum.
    """

    row_offset: int
    col_offset: int
    material_abundance: NDArray[np.float32]
    class_abundance: NDArray[np.float32]
    material_id: NDArray[np.int32]
    class_id: NDArray[np.int32]
    instance_id: NDArray[np.int32]
    shadow_fraction: NDArray[np.float32]
    height_m: NDArray[np.float32]
    ground_elevation_m: NDArray[np.float32] | None = None


@dataclass(frozen=True, eq=False)
class NoiseSamples:
    """A tile's transfer at a few wavelengths from each of four groups of its samples.

    ``k_dir`` is ``(groups, rows, cols, K)``, ``k_sky`` ``(groups, bases, rows, cols, K)``, in
    the units of a :class:`~orss.render.transfer.TransferBlock`; with equal groups their mean is
    the tile's transfer. NaN where the camera missed. The groups are parts of one stratified
    set of samples (unless ``settings.noise_sub_nets``).
    """

    wavelength_nm: NDArray[np.float64]
    k_dir: NDArray[np.float32]
    k_sky: NDArray[np.float32]


def relative_standard_error(
    noise: NoiseSamples, *, sun: ArrayLike, sky: ArrayLike, offset: ArrayLike = 0.0
) -> NDArray[np.float32]:
    """An estimate of the standard error of each pixel's radiance over the radiance.

    Radiance is ``L = sun k_dir + sum_j sky[j] k_sky[j] + offset`` with ``sun`` ``(K,)`` and
    ``sky`` ``(bases, K)`` the factors of the assembly at ``noise.wavelength_nm`` and ``offset``
    ``(K,)`` what the atmosphere adds regardless of the surface. With ``g`` group means
    ``L_g``: ``std(L_g) / sqrt(g) / mean(L_g)``, ``(rows, cols, K)``; NaN where ``L`` is 0 or
    missing.

    Its root mean square over a region read 1.2 to 1.9 times the true noise in calibration
    (``docs/science/physics/rendering.md``), but it is no upper bound pixel by pixel: where few
    paths carry the noise, most pixels' groups see none and the median reads as little as 0.3 of
    it. With ``settings.noise_sub_nets`` it is unbiased for that noisier render. From four
    groups one pixel's value is itself uncertain by some 40 per cent or more.
    """
    radiance = noise.k_dir * np.asarray(sun, np.float64) + np.einsum(
        "gbrck,bk->grck", noise.k_sky, np.asarray(sky, np.float64)
    )
    radiance = radiance + np.asarray(offset, np.float64)
    mean = radiance.mean(axis=0)
    error = radiance.std(axis=0, ddof=1) / math.sqrt(len(radiance))
    with np.errstate(invalid="ignore", divide="ignore"):
        out: NDArray[np.float32] = np.where(mean > 0, error / mean, np.nan).astype(np.float32)
    return out


@dataclass(frozen=True, eq=False)
class Tile:
    """One traced tile: histories and truth."""

    renderer: Renderer
    row_offset: int
    col_offset: int
    #: (block of the image, its histories): one unless the tile was split, none if it was
    #: shaded as traced
    parts: tuple[tuple[tuple[int, int, int, int], Histories], ...]
    missed: NDArray[np.bool_]  # (rows, cols)
    truth: TruthBlock
    truncated_fraction: float
    vertices_per_path: float
    #: with ``settings.noise_wavelength_nm`` and at least 4 samples per pixel, else None
    noise: NoiseSamples | None = None
    #: with ``settings.surface_reflectance``: (pixel, symbol, share), see the tracer
    surface_shares: SurfaceShares | None = None
    #: with water, which pixels see any of it, ``(rows, cols)``
    on_water: NDArray[np.bool_] | None = None
    #: (wavelengths, ``(channels, pixels, wavelengths)``) of a tile shaded as it was traced
    shaded: tuple[NDArray[np.float64], NDArray[np.float32]] | None = None

    @property
    def histories(self) -> Histories:
        """The histories of a tile traced whole."""
        if len(self.parts) != 1:
            raise RenderError("the tile was split, or shaded as traced: see Tile.parts")
        return self.parts[0][1]

    def surface_reflectance(
        self, wavelength_nm: ArrayLike, spectra: ArrayLike | None = None
    ) -> NDArray[np.float32]:
        """Mean reflectance of what each pixel's camera samples see first, ``(rows, cols, n)``.

        For pixel p, ``r_p(lambda) = sum_s w_ps R_s(lambda)`` where ``R_s`` is the spectrum of
        symbol s (fraction, 0 to 1) and ``w_ps`` the mean over the pixel's samples that hit
        something of the share of that spectrum at the hit: the area fraction of a layer, the
        weight of a mixture, times the factor of a scale map. The samples are those of the
        radiance and the labels. It is the albedo of the materials (of coated paint, its whole
        spectrum; for other gloss, the diffuse part; for a leaf, its reflectance; for glass and
        bare metal, which have no albedo of this kind, the reflectance at normal incidence),
        with no shadow, shading or slope in it.
        NaN where no sample hit anything, and where any sample met water, which has no such
        albedo. ``wavelength_nm`` in nm; ``spectra`` as in :meth:`transfer`.
        """
        if self.surface_shares is None:
            raise RenderError("render with settings.surface_reflectance to have it")
        wavelength = SpectralGrid(wavelength_nm).wavelength_nm
        if spectra is None:
            table = self.renderer.scene.materials.spectra(wavelength)
        else:
            table = np.asarray(spectra, np.float64)
            if table.ndim != 2 or table.shape[1] != wavelength.size:
                raise RenderError("spectra must be (symbols, wavelengths)")
            self.renderer.scene.materials.check_spectra(table)
        rows, cols = self.missed.shape
        pixel, symbol, share = self.surface_shares
        out = np.zeros((rows * cols, wavelength.size))
        for number in np.unique(symbol):
            at = symbol == number  # no pixel twice
            out[pixel[at]] += share[at, None] * table[number]
        # not by height, which is NaN too for a pixel that sees only objects past the terrain
        out[self.truth.instance_id.ravel() < 0] = np.nan
        if self.on_water is not None:
            out[self.on_water.ravel()] = np.nan
        return out.reshape(rows, cols, wavelength.size).astype(np.float32)

    def transfer(self, wavelength_nm: ArrayLike, spectra: ArrayLike | None = None) -> TransferBlock:
        """The tile's transfer at ``wavelength_nm``.

        ``spectra`` replaces the scene's, ``(symbols, n)`` in the order of
        ``renderer.labels.spectra``: new spectra need no new trace. Pixels with a camera sample
        that saw nothing are NaN, as are those whose paths met a spectrum where it is missing.
        """
        wavelength = SpectralGrid(wavelength_nm).wavelength_nm
        rows, cols = self.missed.shape
        # float32 as shaded: the block makes the one float64 copy
        cube: NDArray[Any]
        if self.shaded is not None:  # nothing left to shade
            if spectra is not None or not np.array_equal(wavelength, self.shaded[0]):
                raise RenderError(
                    "the tile was shaded as it was traced; for other spectra or wavelengths "
                    "trace it without wavelength_nm"
                )
            cube = self.shaded[1].copy()
        else:
            table = self.renderer._table(wavelength, spectra)
            block = (self.row_offset, self.col_offset, rows, cols)
            if len(self.parts) == 1:
                cube = self.renderer._shade(self.parts[0][1], table)
            else:
                channels = self.parts[0][1].n_channels
                cube = np.zeros((channels, rows * cols, wavelength.size), np.float32)
                for part, histories in self.parts:
                    cube[:, _places(part, block)] = self.renderer._shade(histories, table)
        seen: NDArray[Any] = cube.reshape(len(cube), rows, cols, wavelength.size)
        seen[:, self.missed] = np.nan
        return TransferBlock(
            wavelength_nm=wavelength,
            k_dir=seen[0],
            k_sky=seen[1:],
            row_offset=self.row_offset,
            col_offset=self.col_offset,
        )


def _places(part: tuple[int, int, int, int], block: tuple[int, int, int, int]) -> NDArray[np.int64]:
    """The numbers in ``block`` of the pixels of ``part``, row by row."""
    rows = np.arange(part[2]) + part[0] - block[0]
    cols = np.arange(part[3]) + part[1] - block[1]
    return (rows[:, None] * block[3] + cols).ravel()


def _joined(
    block: tuple[int, int, int, int],
    found: list[tuple[tuple[int, int, int, int], TraceResult]],
) -> TraceResult:
    """The result of ``block`` from those of its parts; the histories are not joined."""
    if len(found) == 1:
        return found[0][1]
    first = found[0][1]
    pixels = block[2] * block[3]
    places = [_places(part, block) for part, _ in found]

    def join(name: str, axis: int = 0) -> Any:
        values = [getattr(result, name) for _, result in found]
        if values[0] is None:
            return None
        shape = list(values[0].shape)
        shape[axis] = pixels
        out = np.empty(shape, values[0].dtype)
        for at, value in zip(places, values, strict=True):
            out[(slice(None),) * axis + (at,)] = value
        return out

    shares = None
    if first.surface_shares is not None:
        columns: list[list[np.ndarray]] = [[], [], []]
        for at, (_, result) in zip(places, found, strict=True):
            assert result.surface_shares is not None  # noqa: S101
            pixel, symbol, share = result.surface_shares
            for column, value in zip(columns, (at[pixel], symbol, share), strict=True):
                column.append(value)
        pixel, symbol, share = (np.concatenate(column) for column in columns)
        order = np.lexsort((symbol, pixel))
        shares = pixel[order], symbol[order], share[order]

    def mean(name: str) -> float:
        total = sum(getattr(r, name) * len(at) for at, (_, r) in zip(places, found, strict=True))
        return float(total / pixels)

    edge = None
    if first.edge_rays is not None:
        edge = np.sum([r.edge_rays for _, r in found if r.edge_rays is not None], axis=0)
    return TraceResult(
        first.histories,
        join("missed"),
        join("material_abundance"),
        join("class_abundance"),
        join("instance_class"),
        join("instance_id"),
        join("shadow_fraction"),
        join("height_m"),
        mean("truncated_fraction"),
        mean("vertices_per_path"),
        noise=join("noise", 2),
        ground_elevation_m=join("ground_elevation_m"),
        edge_rays=edge,
        surface_shares=shares,
        on_water=join("on_water"),
    )


def _noise(
    wavelength_nm: NDArray[np.float64],
    estimates: np.ndarray,
    missed: np.ndarray,
    shape: tuple[int, int],
) -> NoiseSamples:
    groups, channels, _, n_wl = estimates.shape
    cube = estimates.astype(np.float32)
    cube[:, :, missed] = np.nan
    cube = cube.reshape(groups, channels, *shape, n_wl)
    return NoiseSamples(wavelength_nm, cube[:, 0], cube[:, 1:])


class Renderer:
    """A scene, a camera, a sun and the sky bases, ready to be traced tile by tile.

    Args:
        scene: from :func:`~orss.render.scene.compile_scene`.
        camera: where it looks from and at what pixel size.
        sun_zenith_deg, sun_azimuth_deg: towards the sun; azimuth clockwise from north.
        sky_bases: the atmosphere tables' ``sky_bases``, isotropic first; default isotropic
            only. Their ``evaluate(zenith_deg, azimuth_deg)`` is all that is used.
        settings: see :class:`RenderSettings`.
        required_nm: the range over which every spectrum must be known. A transfer that
            needs a missing value inside it is an error; missing values outside it give NaN
            and an entry in :attr:`issues`. Default: every wavelength asked for.
        terrain: the ground, instead of the plane z = 0; a scene compiled with terrain brings
            its own. The camera's target must be on it
            (:meth:`~orss.render.camera.Camera.on_terrain`), the camera above the ground
            beneath it and the whole frame over it.
        shadows_covered: the caller has checked that no ground beyond the terrain can shade
            what is seen at this sun, so rays to the sun leaving its sides are not reported.
    """

    def __init__(
        self,
        scene: RenderScene,
        camera: Camera,
        sun_zenith_deg: float,
        sun_azimuth_deg: float,
        sky_bases: Sequence[SkyBasis] | None = None,
        settings: RenderSettings | None = None,
        *,
        required_nm: tuple[float, float] | None = None,
        terrain: TerrainSurface | None = None,
        sun_angular_radius_deg: float | None = None,
        shadows_covered: bool = False,
    ) -> None:
        if not 0 <= sun_zenith_deg < 90:
            raise RenderError(f"sun_zenith_deg must be in [0, 90), got {sun_zenith_deg}")
        if scene.terrain is not None:
            if terrain is not None and terrain is not scene.terrain:
                raise RenderError("the scene's objects are seated on other terrain than given")
            terrain = scene.terrain
        self.scene, self.camera = scene, camera
        #: called while a tile is traced; raising stops the tile and changes no result
        self.check: Callable[[], None] | None = None
        #: the budget and the most of one tile that the tiles share, where a preview's copy of
        #: this renderer must count as the run's tiles do; None: this renderer's own
        self.history_figures: TileFigures | None = None
        self.required_nm = required_nm
        self.shadows_covered = shadows_covered
        self.start_counts(scene.issues)
        self.terrain = terrain
        self.sun_zenith_deg, self.sun_azimuth_deg = sun_zenith_deg, sun_azimuth_deg
        self.sun = direction_vector(sun_zenith_deg, sun_azimuth_deg)
        radius = sun_angular_radius_deg
        self.sun_angular_radius_deg = glint.sun_angular_radius_deg() if radius is None else radius
        if not 0 <= self.sun_angular_radius_deg < 10:
            raise RenderError(f"sun_angular_radius_deg must be in [0, 10): {radius}")
        if self.sun_angular_radius_deg == 0 and (
            scene.materials.has_specular
            and (scene.materials.alpha[scene.materials.kind == SPECULAR] == 0).any()
        ):
            raise RenderError("a perfectly smooth surface shows no point sun: give the sun a size")
        self.sky_bases = tuple(sky_bases) if sky_bases is not None else (IsotropicSky(),)
        if not self.sky_bases or self.sky_bases[0].name != "isotropic":
            raise RenderError("sky_bases must start with the isotropic basis")
        self.settings = settings or RenderSettings()
        # work relative to the point the camera looks at, for single-precision rays
        # (with terrain, at its height there: the target may be far above z = 0)
        height = 0.0 if terrain is None else camera.target_m[2]
        origin = np.array([camera.target_m[0], camera.target_m[1], height])
        geometry = scene.geometry(origin)
        self.intersector = make_intersector(geometry, self.settings.backend)
        note = getattr(self.intersector, "note", None)
        if note:
            self._notes.append(note)
        top = float(geometry.bounds()[1][2])
        self._water, level = self._build_water(geometry, origin)
        ground = None
        if terrain is not None:
            _check_camera(camera, terrain)
            ground = TerrainMesh(terrain, origin, self.settings.backend)
            _check_frame(camera, ground)
            top = max(top, ground.top_m) if scene.instances else ground.top_m
        if self._water is not None:
            top = max(top, level) if scene.instances else level
        self._trace_scene = TraceScene(
            geometry,
            self.intersector,
            scene.materials,
            scene.ground_material,
            scene.ground_class,
            scene.material_name,
            scene.second_name,
            len(scene.labels.materials),
            len(scene.labels.classes),
            top,
            terrain=ground,
            layered=scene.layered,
            water=self._water,
            ground_z=level,
            dry=scene.dry,
        )
        self._choose_loop()

    def _build_water(
        self, geometry: Geometry, origin: FloatArray
    ) -> tuple[WaterTrace | None, float]:
        """What the tracer needs of the scene's water, and the height of the ground plane."""
        scene, water = self.scene, self.scene.water
        if water is None:
            return None, 0.0
        if self.terrain is not None:
            raise RenderError("water on terrain is not supported yet (ADR-0009, WP-8.9)")
        height = float(self.camera.position_m[2])
        if water.level_m >= height:
            raise RenderError(
                f"the camera, {height:g} m up, is not above the water, whose level is "
                f"{water.level_m:g} m: lower level_m or raise the sensor",
                pointer="/water/level_m",
            )
        trace = WaterTrace.build(
            water,
            self.sun,
            self.sun_zenith_deg,
            self.sky_bases,
            scene.materials,
            scene.layered,
            origin,
            scene.labels.materials,
            scene.labels.classes,
            self.settings.workers or min(os.cpu_count() or 1, 8),
        )
        if geometry.instance_id.size and geometry.bounds()[0][2] < water.level_m - _SUBMERGED_M:
            self._notes.append(
                "parts of objects below the water are not seen through it; they only cast "
                "shadows on the bottom"
            )
        if water.optics.scatters:
            self._notes.append(
                "water: flat, level layers without end: it scatters, but no waves yet"
            )
            self._notes.append(
                "water: scattered light does not spread sideways: a dark patch as wide as the "
                "water is deep comes out 1 to 62 % too dark, and edges and depth steps too sharp "
                "(an even bottom is not affected)"
            )
            self._notes.append(
                "water: the sky lights the water as an even sky would: at most about 5 % of the "
                "light from below off nadir and 1.5 % at nadir (if the sky gives 40 % of the light)"
            )
            self._notes.append(
                "water: shadows on the light scattered in the water are tested at the surface only"
            )
        else:
            self._notes.append(
                "water: flat and clear, absorption only (no scattering or waves yet)"
            )
        if water.optics.illustrative_below_nm > water.optics.wavelength_nm[0]:
            self._notes.append("water: its absorption below 700 nm is illustrative, not measured")
        self._notes.append(
            "water: the sky on the bottom is that of endless water; walls, hulls and other "
            "objects do not hide it"
        )
        self._notes.append(
            "water: sunlight mirrored by the surface onto walls and hulls is left out"
        )
        self._note_walls(trace)
        self._notes.append(
            "water: polarisation is ignored; the reflected sky can be wrong by tens of per cent"
        )
        if water.bed.deepest_m > DEEPEST_NODE_M:
            self._notes.append(
                f"water: a bottom deeper than {DEEPEST_NODE_M:.0f} m is not seen; no bottom there"
            )
        return trace, water.level_m

    def _note_walls(self, trace: WaterTrace) -> None:
        """Says that walls are approximate, and how many of the pixels with water show one:
        those whose middle sees it, of at most 256 rows and columns of the frame."""
        if not trace.water.bed.walled:
            return
        rows, cols = self.image_shape
        step = math.ceil(max(rows, cols) / 256)
        u, v = np.meshgrid(np.arange(0, cols, step) + 0.5, np.arange(0, rows, step) + 0.5)
        origin = np.array([*trace.origin_xy_m, 0.0])
        starts, directions = self.camera.rays(u.ravel(), v.ravel(), origin)
        t = (trace.water.level_m - starts[:, 2]) / directions[:, 2]
        point = starts + t[:, None] * directions
        wet = t > 0
        if trace.water.outline is not None:
            wet &= trace.water.outline.evaluate(point[:, :2] + trace.origin_xy_m) > 0
        found = self.intersector.intersect(
            np.ascontiguousarray(starts, np.float32),
            np.ascontiguousarray(directions, np.float32),
        )
        wet[found.index[found.t < t[found.index]]] = False
        if self.scene.dry is not None:
            inside = found.index[wet[found.index]]
            wet[inside[self.scene.dry.covers(point[inside, :2] + trace.origin_xy_m)]] = False
        if not wet.any():
            return
        walls = trace.bottom_point(point[wet], directions[wet])[1].wall
        if walls.any():
            self._notes.append(
                f"water: approximated: walls show in {100 * walls.mean():.2g} % of the pixels "
                "with water. Their light is that of level layers and of the floor in front; "
                "against Monte Carlo, walls to 20 m, half were within 10 % under a clear sky "
                "(8 % overcast), nine in ten within 36 % (25 %), from 97 % too dark to 69 % too "
                "bright (79 % to 34 %); a second wall close by adds errors, and walls do not "
                "hide the sky from the floor"
            )

    def _choose_loop(self) -> None:
        """Which loop traces the tiles, decided once: the core's (ADR-0006) if it is in use and
        does everything this render needs, else the Python one."""
        self._core = rust_core.module()
        #: what keeps the core's loop from this render, empty if nothing does
        self.unsupported = tuple(
            rust_loop.unsupported_features(
                self._trace_scene, self.sky_bases, self._trace_settings()
            )
        )
        self._compiled: Any = None
        if self._core is None or rust_core.choice() not in rust_loop.LOOP_CHOICES:
            return
        if self.unsupported:
            _LOG.info(
                "orss: tracing with the Python tracer, which the Rust loop cannot yet replace "
                "for: %s",
                ", ".join(self.unsupported),
            )
            return
        sampling = self._trace_settings().sky_sampling
        self._compiled = rust_loop.compile_scene(
            self._core, self._trace_scene, self.sky_bases, sampling
        )

    @property
    def tracer_name(self) -> str:
        """``"rust"`` or ``"python"``: the loop that traces this render."""
        return "python" if self._compiled is None else "rust"

    def _trace_settings(self) -> TraceSettings:
        s = self.settings
        return TraceSettings(
            samples_per_pixel=s.samples_per_pixel,
            max_depth=s.max_depth,
            roulette_from=s.roulette_from if s.roulette_survival < 1 else s.max_depth + 1,
            roulette_survival=s.roulette_survival,
            stratify_pixels=s.stratify_pixels,
            sky_sampling=len(self.sky_bases) > 1 if s.sky_sampling is None else s.sky_sampling,
            samples_per_batch=s.samples_per_batch,
            buffer_limit=s.buffer_limit,
            noise_sub_nets=s.noise_sub_nets,
            surface_shares=s.surface_reflectance,
            shadow_splits=s.shadow_splits,
            sun_radius_deg=self.sun_angular_radius_deg,
            caustic_roughening=s.caustic_roughening,
        )

    def start_counts(self, notes: Sequence[str] = ()) -> None:
        """Begin what traced tiles add up to afresh. Everything a tile writes on the renderer is
        made here, so that a copy that calls this shares none of it."""
        self._notes: list[str] = list(notes)
        #: per tile: the share of paths cut, and its pixels
        self._truncated: dict[tuple[int, int], tuple[float, int]] = {}
        #: per tile: rays that left the terrain at its sides, and pixels that see past it
        self._edge: dict[tuple[int, int], np.ndarray] = {}
        self._missed: dict[tuple[int, int], int] = {}
        #: single pixels whose histories passed the limit and were traced all the same
        self._over_limit: set[tuple[int, int]] = set()

    @property
    def issues(self) -> list[str]:
        """What the user should know about the result so far (also in :meth:`provenance`)."""
        traced = list(self._truncated.values())
        pixels = sum(n for _, n in traced)
        share = sum(f * n for f, n in traced) / pixels if pixels else 0.0
        notes = list(self._notes)
        if self._over_limit:
            notes.append(
                f"the light paths of {len(self._over_limit)} pixels alone took more than the "
                "memory set aside for a tile; they were traced all the same"
            )
        if share > TRUNCATED_SHARE_REPORTED:
            notes.append(
                f"{share:.1%} of light paths were cut at max_depth={self.settings.max_depth}, "
                "so the image is too dark where light bounces often; raise max_depth"
            )
        if self.terrain is not None and (missed := sum(self._missed.values())):
            notes.append(
                f"{missed} pixels see past the terrain or under its edge and are missing; use "
                "terrain that reaches farther"
            )
        sun, sky = self.edge_shares()
        if self.shadows_covered:  # no ground beyond the mesh can stand in the sun's way
            if sky > EDGE_SHARE_REPORTED:
                notes.append(
                    f"{sky:.1%} of rays to the sky left the terrain at its sides below its "
                    "highest point: ground beyond it, which is not there, might hide sky or "
                    "reflect; take in more ground (ground.elevation.extent_m in a scene document)"
                )
        elif max(sun, sky) > EDGE_SHARE_REPORTED:
            notes.append(
                f"{sun:.1%} of rays to the sun and {sky:.1%} of rays to the sky left the "
                "terrain at its sides below its highest point: ground beyond it, which is not "
                "there, might shade or reflect; take in more ground "
                "(ground.elevation.extent_m in a scene document)"
            )
        return notes

    def edge_shares(self) -> tuple[float, float]:
        """``(sun, sky)``: of the rays that hit nothing in the tiles traced so far, the share
        that left the terrain lower than its highest point; 0 without terrain."""
        if not self._edge:
            return 0.0, 0.0
        total = np.sum(list(self._edge.values()), axis=0)
        sun, sky = total[:, 1] / np.maximum(total[:, 0], 1)
        return float(sun), float(sky)

    @property
    def files(self) -> Mapping[str, str]:
        """``{path: SHA-256}`` of the files the scene was compiled from."""
        return self.scene.files

    @property
    def labels(self) -> SceneLabels:
        """Names behind the numbers of the truth layers and the spectra rows."""
        return self.scene.labels

    @property
    def image_shape(self) -> tuple[int, int]:
        """(rows, cols)."""
        return self.camera.rows, self.camera.cols

    def blocks(self) -> list[tuple[int, int, int, int]]:
        """(row, col, rows, cols) of the tiles, row by row."""
        size = self.settings.tile_size
        return [
            (r, c, min(size, self.camera.rows - r), min(size, self.camera.cols - c))
            for r in range(0, self.camera.rows, size)
            for c in range(0, self.camera.cols, size)
        ]

    def _key(self) -> int:
        """One key for the whole image: every number is drawn for its pixel and sample."""
        return int(np.random.SeedSequence(self.settings.seed).generate_state(1, np.uint64)[0])

    def _traced(
        self,
        block: tuple[int, int, int, int],
        noise_spectra: np.ndarray | None,
        limit: int | None,
        share: Share,
    ) -> TraceResult:
        """The block traced by the loop in use; :class:`HistoryLimitError` where its histories'
        table passes ``limit`` bytes."""
        settings, key = self._trace_settings(), self._key()

        copies = self._copies

        def hold(table_bytes: int, waiting_records: int, coming_bytes: int = 0) -> None:
            waiting = (
                _RECORD_BYTES * min(waiting_records, self.settings.buffer_limit) + coming_bytes
            )
            # no more than a tile may take: a table past its limit is given up at once
            if self.settings.samples_per_pixel < _MANY_SAMPLES:
                counted = _history_peak(copies, table_bytes, waiting)
            else:
                counted = copies * table_bytes + waiting
            if counted > share.limit_bytes:  # it should not: the plan is then too low
                _LOG.warning(
                    "orss: a tile holds %d bytes of path histories, more than the %d planned",
                    counted,
                    share.limit_bytes,
                )
            share.hold(min(counted, share.limit_bytes))

        if self._core is None or self._compiled is None:
            return trace_block(
                self._trace_scene,
                self.camera,
                self.sun,
                self.sky_bases,
                settings,
                key,
                block,
                noise_spectra,
                self.check,
                limit,
                hold,
            )
        return rust_loop.trace_block(
            self._core,
            self._compiled,
            self._trace_scene,
            self.camera,
            self.sun,
            len(self.sky_bases),
            settings,
            key,
            block,
            noise_spectra,
            self.check,
            history_limit_bytes=limit,
            hold=hold,
        )

    @property
    def _copies(self) -> int:
        if self.settings.samples_per_pixel < _MANY_SAMPLES:
            return _HISTORY_COPIES
        python = self._core is None or self._compiled is None
        return _PYTHON_COPIES if python else _RUST_COPIES

    @property
    def table_limit_bytes(self) -> int:
        """The table past which the loop in use splits a block: :data:`TABLE_LIMIT_BYTES`
        below 256 samples a pixel, and less from there, where its working copies are larger."""
        return TABLE_LIMIT_BYTES * _HISTORY_COPIES // self._copies

    def _leaves(
        self, block: tuple[int, int, int, int], noise_spectra: np.ndarray | None, share: Share
    ) -> Iterator[tuple[tuple[int, int, int, int], TraceResult]]:
        """The block traced, or, where its histories pass the limit, its quarters under the
        same rule. Which it is depends on the scene, the view, the seed and the settings."""
        row, col, rows, cols = block
        result = None
        try:
            result = self._traced(block, noise_spectra, self.table_limit_bytes, share)
        except HistoryLimitError:
            _LOG.debug("orss: splitting the block %s", block)
        # outside the handler: the stopped block's memory is free before the next is traced
        if result is None:
            share.hold(0)
        if result is None and rows == cols == 1:
            self._over_limit.add((row, col))
            result = self._traced(block, noise_spectra, None, share)
        if result is not None:
            yield block, result
            return
        down, right = (rows + 1) // 2, (cols + 1) // 2
        for r, height in ((row, down), (row + down, rows - down)):
            for c, width in ((col, right), (col + right, cols - right)):
                if height and width:
                    yield from self._leaves((r, c, height, width), noise_spectra, share)

    def _table(self, wavelength_nm: np.ndarray, spectra: ArrayLike | None) -> np.ndarray:
        """The spectra that histories' symbols name, ``(symbols, n)``, checked."""
        if spectra is None:
            table = self.scene.materials.spectra(wavelength_nm)
            self._check_missing(wavelength_nm, table)
        else:
            table = np.asarray(spectra, np.float64)
            if table.ndim != 2 or table.shape[1] != wavelength_nm.size:
                raise RenderError("spectra must be (symbols, wavelengths)")
            self.scene.materials.check_spectra(table)
        self._check_water(wavelength_nm)
        if self._water is not None:
            table = np.concatenate([table, self._water.rows(wavelength_nm, table)])
        return table

    def _shade(self, histories: Histories, table: np.ndarray) -> NDArray[np.float32]:
        cube = histories.expand(table)
        if self._water is not None:
            # Depth weights are signed, so a signal that is all but gone (strong absorption)
            # can come out a little below 0.
            np.maximum(cube, 0.0, out=cube)
        return cube

    def trace_tile(
        self, block: tuple[int, int, int, int], wavelength_nm: ArrayLike | None = None
    ) -> Tile:
        """Trace one block, as smaller ones joined if its histories pass the limit.

        With ``wavelength_nm`` each part is shaded as it is traced and its histories are
        dropped, and they count against the shared budget until then; the tile's transfer is
        then at those wavelengths only. Without, the tile keeps the histories of every part,
        which the caller holds from then on.
        """
        row, col, rows, cols = block
        wavelengths = np.array(self.settings.noise_wavelength_nm, np.float64)
        noise_spectra = None
        if wavelengths.size:
            noise_spectra = self.scene.materials.spectra(wavelengths)
            if self._water is not None:
                noise_spectra = np.concatenate(
                    [noise_spectra, self._water.rows(wavelengths, noise_spectra)]
                )
        grid, table, cube = None, None, None
        if wavelength_nm is not None:
            grid = SpectralGrid(wavelength_nm).wavelength_nm
            table = self._table(grid, None)
            cube = np.zeros((1 + len(self.sky_bases), rows * cols, grid.size), np.float32)
        found, parts = [], []
        figures = self.history_figures or self.tile_figures(0 if grid is None else grid.size)
        with LEDGER.share(figures.history_bytes, figures.most_bytes, self.check) as share:
            for part, traced in self._leaves(block, noise_spectra, share):
                if table is None:
                    parts.append((part, traced.histories))
                else:
                    assert cube is not None  # noqa: S101
                    cube[:, _places(part, block)] = self._shade(traced.histories, table)
                # the histories are kept only in ``parts``: shaded ones are gone here
                found.append((part, replace(traced, histories=_NO_HISTORIES)))
                del traced
                share.hold(0)
        result = _joined(block, found)
        self._truncated[(row, col)] = (result.truncated_fraction, rows * cols)
        if result.edge_rays is not None:
            self._edge[(row, col)] = result.edge_rays
            self._missed[(row, col)] = int(result.missed.sum())
        shape = (rows, cols)
        material = result.material_abundance.reshape(*shape, -1).astype(np.float32)
        classes = result.class_abundance.reshape(*shape, -1).astype(np.float32)

        def largest(abundance: np.ndarray) -> NDArray[np.int32]:
            seen = abundance.sum(axis=-1) > 0
            return np.where(seen, abundance.argmax(axis=-1), -1).astype(np.int32)

        class_id = _largest_class(result.class_abundance, result.instance_class)
        truth = TruthBlock(
            row,
            col,
            material,
            classes,
            largest(material),
            class_id.reshape(shape),
            result.instance_id.reshape(shape).astype(np.int32),
            result.shadow_fraction.reshape(shape).astype(np.float32),
            result.height_m.reshape(shape).astype(np.float32),
            None
            if result.ground_elevation_m is None
            else result.ground_elevation_m.reshape(shape).astype(np.float32),
        )
        return Tile(
            self,
            row,
            col,
            tuple(parts),
            result.missed.reshape(shape),
            truth,
            result.truncated_fraction,
            result.vertices_per_path,
            None
            if result.noise is None
            else _noise(wavelengths, result.noise, result.missed, shape),
            result.surface_shares,
            None if result.on_water is None else result.on_water.reshape(shape),
            None if cube is None or grid is None else (grid, cube),
        )

    def tile_figures(self, n_wavelengths: int = 0) -> TileFigures:
        """:func:`tile_figures` of this image, with blocks of ``n_wavelengths``."""
        return tile_figures(
            self.settings,
            self.camera.rows,
            self.camera.cols,
            len(self.sky_bases),
            n_wavelengths,
            _split_spectra(self.scene),
            self.scene.materials.has_specular,
            scene_water_bytes(self.scene, n_wavelengths),
            scene_rays(self.scene, waiting=self._compiled is None),
            _truth_names(self.scene),
        )

    def tiles_in_flight(self, n_wavelengths: int = 0) -> int:
        """How many tiles to trace and shade at once, at least 1.

        No more than ``settings.workers`` (default: the cores, up to 8), one for an
        intersector that is not thread safe, and no more than the fixed parts of tiles with
        blocks of ``n_wavelengths`` allow (:func:`tile_figures`). The image does not depend
        on it.
        """
        ground = self._trace_scene.terrain
        safe = ground is None or ground.intersector.thread_safe
        if not (self.intersector.thread_safe and safe):
            return 1
        return self.tile_figures(n_wavelengths).in_flight

    def tile_memory(self, block: tuple[int, int, int, int], n_wavelengths: int = 0) -> int:
        """Most bytes that tracing ``block`` alone and shading it at ``n_wavelengths`` takes."""
        _, _, rows, cols = block
        settings = replace(self.settings, tile_size=max(rows, cols))
        bases = len(self.sky_bases)
        each = tile_bytes(
            settings,
            rows,
            cols,
            bases,
            n_wavelengths,
            _split_spectra(self.scene),
            self.scene.materials.has_specular,
            _truth_names(self.scene),
        )
        water = scene_water_bytes(self.scene, n_wavelengths)
        rays = scene_rays(self.scene, waiting=self._compiled is None)
        most = history_bytes(settings, rows * cols, bases, rays)
        return each + water + _with_kept_blocks(most)

    def tiles(self, wavelength_nm: ArrayLike | None = None) -> Iterator[Tile]:
        """Trace the image tile by tile, in row order, holding few tiles at a time; see
        :meth:`trace_tile` for ``wavelength_nm``."""
        blocks = self.blocks()
        workers = self.tiles_in_flight()
        trace = functools.partial(self.trace_tile, wavelength_nm=wavelength_nm)
        if workers == 1:
            for block in blocks:
                yield trace(block)
            return
        with ThreadPoolExecutor(workers) as pool:
            for start in range(0, len(blocks), workers):
                yield from pool.map(trace, blocks[start : start + workers])

    def transfer_blocks(self, wavelength_nm: ArrayLike) -> Iterator[TransferBlock]:
        """Transfer of every tile at ``wavelength_nm``."""
        for tile in self.tiles(wavelength_nm):
            yield tile.transfer(wavelength_nm)

    def _check_missing(self, wavelength_nm: np.ndarray, table: np.ndarray) -> None:
        for name, values in zip(self.labels.spectra, table, strict=True):
            missing = wavelength_nm[np.isnan(values)]
            if not missing.size:
                continue
            low, high = self.required_nm or (wavelength_nm[0], wavelength_nm[-1])
            inside = missing[(missing >= low) & (missing <= high)]
            if inside.size:
                raise RenderError(
                    f"spectrum {name!r} has no value from {inside[0]:g} to {inside[-1]:g} nm, "
                    f"which the run needs; use a spectrum measured there, or a material pack "
                    "view with an explicit fill"
                )
            note = (
                f"spectrum {name!r} has no value from {missing[0]:g} to {missing[-1]:g} nm "
                "(outside what the sensor's bands need); the transfer is NaN there"
            )
            if note not in self._notes:
                self._notes.append(note)

    def _check_water(self, wavelength_nm: np.ndarray) -> None:
        """As :meth:`_check_missing`, for the water's optical constants."""
        water = self.scene.water
        if water is None:
            return
        missing = wavelength_nm[np.isnan(water.optics.evaluate(wavelength_nm)[0])]
        if not missing.size:
            return
        low, high = self.required_nm or (wavelength_nm[0], wavelength_nm[-1])
        grid = water.optics.wavelength_nm
        span = f"the water has optical constants from {grid[0]:g} to {grid[-1]:g} nm"
        inside = missing[(missing >= low) & (missing <= high)]
        if inside.size:
            raise RenderError(
                f"water: no optical constants from {inside[0]:g} to {inside[-1]:g} nm, which "
                f"the run needs; {span}"
            )
        note = f"{span}; the transfer is NaN outside (not needed by the sensor's bands)"
        if note not in self._notes:
            self._notes.append(note)

    def provenance(self) -> dict[str, Any]:
        """What the image depends on besides the documents: JSON serialisable."""
        terrain = {}
        if self.terrain is not None:
            t = self.terrain
            sun, sky = self.edge_shares()
            terrain["terrain"] = {
                "source_sha256": t.source_sha256,
                "vertical_datum": t.vertical_datum,
                "reference_m": t.reference_m,
                "triangles": t.triangle_count,
                "thinning_step": t.thinning.step,
                "thinning_max_error_m": t.thinning.max_error_m,
                "filled_posts": t.filled_posts,
                "edge_share_sun": sun,
                "edge_share_sky": sky,
            }
        return {
            **terrain,
            "renderer": "orss-path-histories",
            "settings": asdict(self.settings),
            "table_limit_bytes": self.table_limit_bytes,
            "intersector": self.intersector.name,
            "tracer": self._tracer_provenance(),
            "image_shape": list(self.image_shape),
            "sun_zenith_deg": self.sun_zenith_deg,
            "sun_azimuth_deg": self.sun_azimuth_deg,
            "camera": asdict(self.camera),
            "sky": [{"name": b.name, "spec": provenance_spec(b)} for b in self.sky_bases],
            "spectra": list(self.labels.spectra),
            "files": dict(self.files),
            "issues": self.issues,
            **self._glint_provenance(),
            **self._water_provenance(),
        }

    def _water_provenance(self) -> dict[str, Any]:
        water = self.scene.water
        if water is None:
            return {}
        optics = water.optics
        materials, names = self.scene.materials, self.labels.spectra
        return {
            "water": {
                "level_m": water.level_m,
                "outline": water.outline is not None,
                "depths_m": [zone.depth_m for zone in water.bottom],
                "shapes_sha256": water_shape_sha256(water),
                **({} if water.slope is None else {"slope": asdict(water.slope)}),
                "bottom": [
                    {"material": zone.material, "spectrum": names[materials.first[zone.material]]}
                    for zone in water.bottom
                ],
                "sun_angular_radius_deg": self.sun_angular_radius_deg,
                "optics_sha256": optics.digest(),
                **(
                    {"phase_functions": [repr(s.phase) for s in optics.scatterers]}
                    if optics.scatters
                    else {}
                ),
            }
        }

    def _tracer_provenance(self) -> dict[str, Any]:
        return {"loop": self.tracer_name, "not_in_the_rust_loop": list(self.unsupported)}

    def _glint_provenance(self) -> dict[str, Any]:
        table = self.scene.materials
        if not (table.has_specular or table.has_coat):
            return {}
        sharp = bool((table.caustic_twin != np.arange(len(table.caustic_twin))).any())
        specular = [isinstance(m, Specular) for m in table.materials]
        glass = any(isinstance(m, Specular) and m.interior is not None for m in table.materials)
        return {
            "glint": {
                # glass beside matt surfaces, which it can throw sunlight onto
                "glass_by_diffuse": glass and not all(specular),
                "sun_angular_radius_deg": self.sun_angular_radius_deg,
                "limb_darkening": "none",
                **({"coated": True} if table.has_coat else {}),
                "caustic_alpha": CAUSTIC_ALPHA
                if sharp and self.settings.caustic_roughening
                else None,
            }
        }
