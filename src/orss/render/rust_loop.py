"""The adapter of the tracing loop in Rust (ADR-0006, WP-1.16d): what Python works out and
copies in, the ray batches it answers with the intersector, and what it takes back.

The Python tracer (:mod:`orss.render.tracer`) is the reference; every piece of the Rust loop is
tested against it (tests/render/test_rust_loop.py).
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss import rust_core
from orss.atmosphere.model import IsotropicSky, SkyBasis
from orss.atmosphere.sky import SKY_AZIMUTH_BINS, SKY_ZENITH_EDGES_DEG, TabulatedSky
from orss.errors import RenderError
from orss.render.camera import Camera
from orss.render.geometry import Geometry
from orss.render.histories import SYMBOL, Histories, HistoryLimitError, symbol_keys
from orss.render.intersect import Hits
from orss.render.layered import LayeredSurfaces, Part
from orss.render.materials import GLOSS, LAMBERT, LEAF, SPECULAR, MaterialTable, Texture
from orss.render.sampling import SkyImportance
from orss.render.tracer import TraceResult, TraceScene, TraceSettings, group_estimates

__all__ = [
    "LOOP_CHOICES",
    "UNSUPPORTED_FEATURES",
    "LayerHits",
    "answer_layers",
    "camera_row",
    "compile_scene",
    "hit_tables",
    "importance_row",
    "scene_copy_bytes",
    "sky_rows",
    "supported_sky",
    "trace_block",
    "unsupported_features",
]

#: the most a tile of the core may hold, unless the renderer allows more
DEFAULT_BUDGET_BYTES = 4 * 2**30
#: how many picks :func:`answer_layers` answers at a time: each needs a copy of its hit's
#: fractions, and a split camera hit is picked once for every way it is followed
PICKS_AT_A_TIME = 1 << 16
#: what :meth:`orss_core.Tile.wanted` answers
_DONE, _HITS, _LAYERS = 0, 1, 3


#: the values of ``ORSS_CORE`` under which the core's loop traces what it can. ``auto`` joins
#: once the loop has been reviewed and proven on Linux: then this is ``("rust", "auto")``
LOOP_CHOICES: tuple[str, ...] = ("rust",)

#: what the loop does not do yet (WP-1.16d3): a scene with any of these is traced by the
#: Python tracer, whole
UNSUPPORTED_FEATURES = (
    "ramp covers",
    "terrain",
    "gloss",
    "glass or bare metal",
    "a sky basis other than the isotropic and tabulated ones",
    "more than 65,536 samples per pixel",
    "a kind of surface unknown to the loop",
    "water",
)


def unsupported_features(
    scene: TraceScene, sky: Sequence[SkyBasis], settings: TraceSettings
) -> list[str]:
    """Which of :data:`UNSUPPORTED_FEATURES` this trace needs; empty: the core can do it."""
    needed = _needed(
        scene.materials,
        _has_ramp(scene.layered),
        scene.terrain is not None,
        supported_sky(sky),
        settings.samples_per_pixel,
        scene.water is not None,
    )
    return [name for name, used in zip(UNSUPPORTED_FEATURES, needed, strict=True) if used]


def _has_ramp(layered: object) -> bool:
    return any(e.surface.has_ramp for e in getattr(layered, "entries", ()))


def _needed(
    table: MaterialTable,
    has_ramp: bool,
    has_terrain: bool,
    sky_supported: bool,
    samples_per_pixel: int,
    has_water: bool,
) -> tuple[bool, ...]:
    """Which of :data:`UNSUPPORTED_FEATURES`, in their order."""
    return (
        has_ramp,
        has_terrain,
        bool((table.kind == GLOSS).any()),
        table.has_specular,
        not sky_supported,
        samples_per_pixel > 1 << 16,
        # what is not named here or above is left to the Python tracer
        bool((~np.isin(table.kind, (LAMBERT, LEAF, GLOSS, SPECULAR))).any()),
        has_water,
    )


def supported_sky(bases: Sequence[SkyBasis]) -> bool:
    """Whether the core can evaluate every basis: the isotropic one and tabulated shapes."""
    return all(type(basis) in (IsotropicSky, TabulatedSky) for basis in bases)


def sky_rows(bases: Sequence[SkyBasis]) -> list[tuple[object, ...] | None]:
    """The bases as tables for the core (:func:`supported_sky`)."""
    rows: list[tuple[object, ...] | None] = []
    for basis in bases:
        if isinstance(basis, TabulatedSky):
            table = basis.table.ravel().tolist()
            rows.append(
                (basis.solar_azimuth_deg, list(SKY_ZENITH_EDGES_DEG), SKY_AZIMUTH_BINS, table)
            )
        else:
            rows.append(None)
    return rows


def importance_row(sky: SkyImportance) -> tuple[object, ...]:
    """The importance table, which Python builds, for the core."""
    return (
        sky.n_mu,
        sky.n_azimuth,
        sky.probability.tolist(),
        sky.row_probability.tolist(),
        sky.row_cumulative.tolist(),
        sky.column_cumulative.ravel().tolist(),
        float(sky.bin_solid_angle),
    )


def camera_row(camera: Camera, origin_m: np.ndarray, top_m: float) -> tuple[object, ...]:
    """The camera for the core: axes and position relative to ``origin_m`` (m), and the height
    ``max(top_m, 0) + 1`` above which downward rays are started."""
    right, up, forward = camera.axes
    position = camera.position_m - origin_m
    return (
        right.tolist(),
        up.tolist(),
        forward.tolist(),
        position.tolist(),
        float(camera.rows),
        float(camera.cols),
        float(camera.gsd_m),
        float(camera.altitude_m),
        camera.projection == "orthographic",
        max(float(top_m), 0.0) + 1.0,
    )


def _as(values: np.ndarray, dtype: type) -> np.ndarray:
    return np.ascontiguousarray(values, dtype).ravel()


def geometry_tables(geometry: Geometry) -> dict[str, np.ndarray]:
    """The arrays of ``geometry`` in the types the core reads."""
    return {
        "v0": _as(geometry.v0, np.float64),
        "e1": _as(geometry.e1, np.float64),
        "e2": _as(geometry.e2, np.float64),
        "normals": _as(geometry.normals, np.float64),
        "smooth": _as(geometry.smooth, np.uint8),
        "uvs": _as(geometry.uvs, np.float64),
        "slot": _as(geometry.slot, np.uint32),
        "face_offset": _as(geometry.face_offset, np.uint32),
        "mesh_of": _as(geometry.mesh_of, np.uint32),
        "linear": _as(geometry.linear, np.float64),
        "translation": _as(geometry.translation, np.float64),
        "normal_matrix": _as(geometry.normal_matrix, np.float64),
        "slot_offset": _as(geometry.slot_offset, np.uint32),
        "instance_id": _as(geometry.instance_id, np.int64),
        "class_index": _as(geometry.class_index, np.uint32),
        "material": _as(geometry.material_table, np.uint32),
    }


def hit_tables(found: Hits) -> dict[str, np.ndarray]:
    """What the intersector found, in the types the core reads."""
    return {
        "index": _as(found.index, np.int64),
        "t": _as(found.t, np.float32),
        "instance": _as(found.instance, np.int64),
        "face": _as(found.face, np.int64),
        "u": _as(found.u, np.float32),
        "v": _as(found.v, np.float32),
    }


def material_rows(table: MaterialTable) -> list[tuple[object, ...]]:
    """The rows of a table of Lambertian surfaces, leaves and mixtures."""
    return [
        (kind == LEAF, first, second, mix, scale, tint, weight)
        for kind, first, second, mix, scale, tint, weight in zip(
            table.kind.tolist(),
            table.first.tolist(),
            table.second.tolist(),
            table.mix.tolist(),
            table.scale_texture.tolist(),
            table.tint_texture.tolist(),
            table.mix_texture.tolist(),
            strict=True,
        )
    ]


def texture_rows(textures: Sequence[Texture]) -> tuple[list[np.ndarray], list[tuple[object, ...]]]:
    """The images of ``textures``, each once, and per texture (image, height, width, values of
    the 8-bit levels, empty for float texels)."""
    images: list[np.ndarray] = []
    number: dict[int, int] = {}
    rows: list[tuple[object, ...]] = []
    for texture in textures:
        values = texture.values
        if id(values) not in number:
            number[id(values)] = len(images)
            kind = np.float32 if texture.table is None else np.uint8
            images.append(np.ascontiguousarray(values, kind).ravel())
        table = [] if texture.table is None else texture.table.tolist()
        rows.append((number[id(values)], values.shape[0], values.shape[1], table))
    return images, rows


def would_trace(
    table: MaterialTable,
    layered: object,
    has_terrain: bool,
    samples_per_pixel: int,
    has_water: bool,
) -> bool:
    """Whether a render of such a scene, under a sky of isotropic and tabulated bases, is traced
    by the core's loop: for the memory estimate, before there is a renderer."""
    return chosen() and not any(
        _needed(table, _has_ramp(layered), has_terrain, True, samples_per_pixel, has_water)
    )


def chosen() -> bool:
    """Whether the core's loop traces what it can: ``ORSS_CORE`` asks for it and it is there."""
    return rust_core.module() is not None and rust_core.choice() in LOOP_CHOICES


def scene_copy_bytes(geometry: Geometry, textures: Sequence[Texture]) -> int:
    """Bytes of the core's own copy of the geometry and the texture images of a scene
    (:func:`compile_scene`), held for the whole run beside Python's; the other tables are
    small. For the memory estimate of a render."""
    return scene_copy_bytes_of(
        len(geometry.v0),
        len(geometry.face_offset),
        len(geometry.mesh_of),
        len(geometry.material_table),
        textures,
    )


def scene_copy_bytes_of(
    faces: int, meshes: int, instances: int, slots: int, textures: Sequence[Texture]
) -> int:
    """:func:`scene_copy_bytes` from the counts alone."""
    # per face: three points (72), three normals (72), smooth (1), uvs (48) and slot (4);
    # per mesh: its first face; per instance: two 3 x 3 matrices (144), translation (24), id
    # (8), mesh, slot offset and class (4 each); per instance and slot: the material
    total = 197 * faces + 4 * meshes + 188 * instances + 4 * slots
    images = {id(t.values): t.values.size * (4 if t.table is None else 1) for t in textures}
    # and each texture's values of the 256 levels
    return total + sum(images.values()) + sum(1024 for t in textures if t.table is not None)


def layer_rows(layered: LayeredSurfaces | None) -> tuple[object, ...] | None:
    """The layered surfaces for the core."""
    if layered is None:
        return None
    entries = [
        (e.materials.tolist(), e.classes.tolist(), e.mixed, e.under_map) for e in layered.entries
    ]
    return layered.entry_of.tolist(), entries


@dataclass(frozen=True, eq=False)
class LayerHits:
    """What the loop asks about hits on layered surfaces.

    ``points_m`` ``(n, 3)`` is relative to the scene's origin; ``material`` is the marker's
    material table row. ``source`` and ``pick`` ``(m,)``: each pick's hit and its random number
    in [0, 1); empty where nothing is picked.
    """

    points_m: NDArray[np.float64]
    material: NDArray[np.int64]
    source: NDArray[np.int64]
    pick: NDArray[np.float64]


def answer_layers(
    layered: LayeredSurfaces, origin_m: np.ndarray, hits: LayerHits
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """The area fractions at ``hits``, ``(n, widest surface)``, and the material table row of
    each pick: the one place where the loop needs the layered surfaces, which stay in Python
    until WP-1.16c."""
    count = len(hits.material)
    parts = layered.fractions(hits.material, hits.points_m[:, :2] + origin_m[:2])
    fractions = np.zeros((count, max(len(e.materials) for e in layered.entries)))
    for at, rows, weights, _, _ in parts:
        fractions[at, : len(rows)] = weights.T
    picked = hits.material[hits.source]
    # where each hit stands in the part of its surface
    place = np.full(count, -1, np.int64)
    for at, *_ in parts:
        place[at] = np.arange(len(at))
    for start in range(0, len(picked), PICKS_AT_A_TIME):
        piece = slice(start, start + PICKS_AT_A_TIME)
        source = hits.source[piece]
        # the fractions of each hit once for every pick made there
        of_picks: list[Part] = []
        for at, rows, weights, classes, under_map in parts:
            entry = layered.entry_of[hits.material[at[0]]]
            have = np.flatnonzero(layered.entry_of[hits.material[source]] == entry)
            if len(have):
                of_picks.append((have, rows, weights[:, place[source[have]]], classes, under_map))
        layered.pick(of_picks, picked[piece], hits.pick[piece])
    return fractions, picked


def _layers(tile: Any, scene: TraceScene, count: int) -> None:
    assert scene.layered is not None  # noqa: S101
    picks = tile.picks()
    hits = LayerHits(
        np.empty((count, 3)),
        np.empty(count, np.int64),
        np.empty(picks, np.int64),
        np.empty(picks),
    )
    tile.layer_request({name: array.ravel() for name, array in vars(hits).items()})
    fractions, picked = answer_layers(scene.layered, scene.geometry.origin_m, hits)
    tile.layers(fractions.ravel(), np.ascontiguousarray(picked, np.int64))


def compile_scene(
    core: ModuleType,
    scene: TraceScene,
    sky: Sequence[SkyBasis],
    sky_sampling: bool,
) -> Any:
    """The scene's tables in the core (``orss_core.Scene``), copied once a run."""
    tables = geometry_tables(scene.geometry)
    tables["material_name"] = _as(scene.material_name, np.uint32)
    tables["second_name"] = _as(scene.second_name, np.uint32)
    importance = importance_row(SkyImportance(sky)) if sky and sky_sampling else None
    with rust_core.translated_errors(core):
        return core.Scene(
            tables,
            ground_material=scene.ground_material,
            ground_class=scene.ground_class,
            ground_origin_m=scene.geometry.origin_m[:2].tolist(),
            materials=material_rows(scene.materials),
            n_names=scene.n_material_names,
            n_classes=scene.n_classes,
            keys=symbol_keys(max(scene.materials.n_symbols, 1))[
                : scene.materials.n_symbols
            ].tolist(),
            sky=sky_rows(sky),
            importance=importance,
            layers=layer_rows(scene.layered),
            textures=texture_rows(scene.materials.textures),
        )


def trace_block(
    core: ModuleType,
    compiled: Any,
    scene: TraceScene,
    camera: Camera,
    sun: np.ndarray,
    n_sky_bases: int,
    settings: TraceSettings,
    key: int,
    block: tuple[int, int, int, int],
    noise_spectra: np.ndarray | None = None,
    check: Callable[[], None] | None = None,
    budget_bytes: int = DEFAULT_BUDGET_BYTES,
    history_limit_bytes: int | None = None,
    hold: Callable[..., None] | None = None,
) -> TraceResult:
    """:func:`orss.render.tracer.trace_block` with the loop in the core, for a scene that
    :func:`unsupported_features` finds nothing in; ``compiled`` is :func:`compile_scene`'s.

    :class:`~orss.render.histories.HistoryLimitError` where the tile passes
    ``history_limit_bytes`` of histories or ``budget_bytes`` of all it holds.

    The rays are answered here by the scene's intersector; ``check`` is called before every
    bounce. The same result, within the last bits of the arithmetic.
    """
    _, _, rows, cols = block
    n_pix = rows * cols
    n_channels = 1 + n_sky_bases
    noise = None
    spectra, n_wavelengths = np.zeros(0), 0
    if noise_spectra is not None:
        noise = np.ascontiguousarray(noise_spectra, np.float64)
        spectra, n_wavelengths = noise.ravel(), noise.shape[1]
    values = (
        settings.samples_per_pixel,
        settings.max_depth,
        settings.roulette_from,
        float(settings.roulette_survival),
        settings.stratify_pixels,
        settings.samples_per_batch,
        settings.noise_sub_nets,
        settings.surface_shares,
        settings.shadow_splits,
        np.asarray(sun, np.float64).tolist(),
        budget_bytes,
        sys.maxsize if history_limit_bytes is None else history_limit_bytes,
    )
    intersector = scene.intersector
    with rust_core.translated_errors(core):
        try:
            tile = core.Tile(
                compiled,
                camera_row(camera, scene.geometry.origin_m, scene.top_m),
                values,
                key=key,
                block=block,
                image_cols=camera.cols,
                noise_spectra=spectra,
                n_wavelengths=n_wavelengths,
            )
            while True:
                wanted, count = tile.wanted()
                if wanted == _DONE:
                    break
                if wanted == _LAYERS:
                    try:
                        _layers(tile, scene, count)
                    except MemoryError as error:
                        raise RenderError(
                            f"no memory for the layered surfaces of a tile of {rows} by {cols} "
                            "pixels in the Rust loop: use smaller tiles or fewer samples per pixel"
                        ) from error
                    continue
                origin = np.empty((count, 3), np.float32)
                direction = np.empty((count, 3), np.float32)
                tile.rays(origin.ravel(), direction.ravel())
                if hold is not None:  # the core's table as it may be after this answer
                    pair = 24 + 8 * n_channels
                    hold(tile.table_bytes(), 0, count * pair)
                if wanted == _HITS:
                    if check is not None:
                        check()
                    tile.hits(hit_tables(intersector.intersect(origin, direction)))
                else:
                    blocked = intersector.occluded(origin, direction)
                    tile.occluded(np.ascontiguousarray(blocked, np.uint8))
            if hold is not None:
                hold(tile.table_bytes(), 0)
            return _result(tile, tile.finish(), n_pix, n_channels, scene, settings, n_wavelengths)
        except core.BudgetError as error:
            raise HistoryLimitError(
                f"a tile of {rows} by {cols} pixels passed its limit of memory in the Rust loop: "
                "use smaller tiles or fewer samples per pixel"
            ) from error


def _result(
    tile: Any,
    sizes: dict[str, Any],
    n_pix: int,
    n_channels: int,
    scene: TraceScene,
    settings: TraceSettings,
    n_wavelengths: int,
) -> TraceResult:
    (n_histories, width, n_pairs, n_records) = sizes["stores"][0]
    arrays: dict[str, NDArray[Any]] = {
        "key": np.empty(n_histories, np.uint64),
        "symbols": np.empty((n_histories, width), SYMBOL),
        "length": np.empty(n_histories, np.int32),
        "pixel": np.empty(n_pairs, np.int64),
        "pair_key": np.empty(n_pairs, np.uint64),
        "weight": np.empty((n_pairs, n_channels)),
    }
    tile.histories(0, {name: a.ravel() for name, a in arrays.items()})
    histories = Histories.from_merged(n_pix, n_channels, n_records=n_records, **arrays)

    spp, groups = settings.samples_per_pixel, sizes["groups"]
    shares = sizes["shares"]
    truth: dict[str, NDArray[Any]] = {
        "material": np.empty((n_pix, scene.n_material_names)),
        "classes": np.empty((n_pix, scene.n_classes)),
        "count": np.empty(n_pix),
        "shadow": np.empty(n_pix),
        "height": np.empty(n_pix),
        "missed": np.empty(n_pix, np.uint8),
        "instance_id": np.empty(n_pix, np.int64),
        "instance_class": np.empty(n_pix, np.int64),
        "share_pixel": np.empty(shares, np.int64),
        "share_symbol": np.empty(shares, np.int64),
        "share": np.empty(shares),
        "noise": np.empty(sizes["noise"]),
    }
    tile.results({name: a.ravel() for name, a in truth.items()})
    noise = None
    if truth["noise"].size:
        sums = truth["noise"].reshape(n_pix, groups, n_channels, n_wavelengths)
        noise = group_estimates(sums, spp)
    seen = np.maximum(truth["count"], 1)
    return TraceResult(
        histories,
        truth["missed"].astype(bool),
        truth["material"] / spp,
        # (moving fractions between classes can leave -1e-17 where none is left)
        np.maximum(truth["classes"], 0) / spp,
        truth["instance_class"],
        truth["instance_id"],
        truth["shadow"] / seen,
        np.where(truth["count"] > 0, truth["height"] / seen, np.nan),
        sizes["truncated"] / (n_pix * spp),
        sizes["vertices"] / (n_pix * spp),
        noise=noise,
        surface_shares=(truth["share_pixel"], truth["share_symbol"], truth["share"])
        if settings.surface_shares
        else None,
    )
