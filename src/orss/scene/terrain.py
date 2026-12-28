"""The terrain surface of a scene document: its elevation file, read and checked."""

import math
import stat
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from orss import _os
from orss.errors import (
    ElevationFileError,
    ElevationLimitError,
    OrssError,
    TerrainBankError,
    TerrainError,
    TerrainUnsupportedError,
)
from orss.geo import (
    HeightGrid,
    LocalFrame,
    TerrainSurface,
    build_terrain,
    geographic_box,
    mesh_spacing_m,
    read_elevation,
    refine_terrain,
    regular_heights,
)
from orss.geo.elevation import ElevationLimits, elevation_shape
from orss.geo.heights import MAX_FOLLOW_CELLS
from orss.geo.terrain import MAX_POSTS, MAX_SUBDIVISION, MAX_TRIANGLES
from orss.scene.copies import Expansion
from orss.scene.grading import SHOULDER_M, grade_terrain, graded_extent
from orss.scene.placement import objects_extent
from orss.scene.scatter import MeshBounds
from orss.scene.spec.models import SceneSpec, TerrainGround
from orss.scene.spec.surfaces import LayeredMaterial, terrain_uses

__all__ = [
    "COVER_MARGIN_M",
    "coarse_shoulder",
    "first_hit",
    "load_terrain",
    "post_spacing_m",
    "refuse_terrain",
    "resolution_statement",
    "smooth_subdivision",
]

COVER_MARGIN_M = 30.0
#: What the grid of cover that follows terrain holds round ``extent_m``, so that water comes to
#: it from uphill, as far as the file reaches (``orss scene new terrain`` keeps as much).
FOLLOW_MARGIN_M = 500.0
"""Ground read beyond what has to be covered, so that nothing stands on the last post."""
# how much farther is read when the bank of a graded area leaves what was read: at first, at most
_FIRST_GROW_M, _MOST_GROW_M = 100.0, 6400.0


def refuse_terrain(scene: SceneSpec, what: str) -> None:
    """Refuse a terrain scene where only flat ground is handled, rather than show it flat.

    Raises:
        TerrainUnsupportedError: the scene has terrain; the document itself is not at fault.
    """
    if isinstance(scene.ground, TerrainGround):
        raise TerrainUnsupportedError(
            "ground.type",
            f"'terrain' is not handled by {what} yet. The scene document is valid and can be "
            "checked and drawn as a plan; support here is still to come",
        )


def _elevation_path(name: str, directory: Path) -> Path:
    path = directory
    for part in name.split("/"):
        path = path / part
        if _os.is_link_path(path):
            raise TerrainError("ground.elevation.path", "goes through a symbolic link")
    if not path.exists() or not stat.S_ISREG(path.stat().st_mode):
        raise TerrainError(
            "ground.elevation.path", f"names no file: there is no {name!r} beside the scene"
        )
    return path


def load_terrain(
    scene: SceneSpec | Expansion,
    directory: Path,
    *,
    cover_m: tuple[float, float, float, float] | None = None,
    mesh_bounds: MeshBounds | None = None,
    pixel_m: float | None = None,
) -> TerrainSurface:
    """The ground of an expanded terrain scene, read from the file beside its document.

    What is read holds the origin, the footprints of the objects,
    ``ground.elevation.extent_m`` and ``cover_m`` (what a camera sees), each in scene metres,
    and 30 m more, as far as the file reaches; whoever uses a point the file does not reach
    is refused then. With ``pixel_m``, the pixel on the ground, the mesh is made smooth
    between the posts where that is finer than half their spacing, unless the document says
    ``surface: facets`` (:func:`~orss.geo.refine_terrain`). Where the scene has graded areas
    the smooth mesh is also split until its cells are no more than 3 m across the diagonal,
    with or without ``pixel_m`` (:func:`~orss.scene.grading.grade_terrain`).

    Raises:
        TerrainError: the scene has flat ground, the path leaves the folder through a link, or
            the file does not say what it measures from and the document does not either.
        ElevationError: as :func:`~orss.geo.read_elevation` (a missing or changed file among
            them).
        TerrainBankError: the bank of a graded area runs off the elevation file.
    """
    ground, origin = scene.ground, scene.origin
    if not isinstance(ground, TerrainGround) or origin is None:
        raise TerrainError("ground.type", "must be 'terrain' for there to be an elevation file")
    elevation = ground.elevation
    path = _elevation_path(elevation.path, directory)

    boxes = [(0.0, 0.0, 0.0, 0.0)]
    wanted = (cover_m, elevation.extent_m, objects_extent(scene, mesh_bounds))
    for box in (*wanted, graded_extent(ground.graded)):
        if box is not None:
            boxes.append(box)
    low_x, low_y = min(b[0] for b in boxes), min(b[1] for b in boxes)
    high_x, high_y = max(b[2] for b in boxes), max(b[3] for b in boxes)
    frame = LocalFrame(origin.latitude_deg, origin.longitude_deg)
    limit = elevation.max_triangles or MAX_TRIANGLES

    def read(grow_m: float) -> TerrainSurface:
        wide = COVER_MARGIN_M + grow_m
        try:
            grid = read_elevation(
                path,
                crop=geographic_box(
                    frame, low_x - wide, low_y - wide, high_x + wide, high_y + wide
                ),
                require_cover=False,
                expected_sha256=elevation.sha256,
                elevation_unit=elevation.unit,
                vertical_datum=elevation.vertical_datum,
                nodata=elevation.nodata,
            )
        except ElevationFileError as exc:
            if exc.field != "crop":
                raise
            raise ElevationFileError(
                "origin",
                f"({origin.latitude_deg:g}, {origin.longitude_deg:g}) and what the scene needs "
                "round it are not in the elevation file, which "
                f"{str(exc).split('file, which ')[-1]}",
            ) from exc
        if grid.vertical_datum is None:
            raise TerrainError(
                "ground.elevation.vertical_datum",
                "is required: the file does not say what its heights are measured from; give "
                "it ('NAVD88' for USGS 3DEP, 'EGM2008' for "
                "Copernicus GLO-30)",
            )
        surface = build_terrain(
            grid, frame, fill_holes_m=elevation.fill_holes_m, max_triangles=limit
        )
        if elevation.surface != "facets":
            parts = 1 if pixel_m is None else smooth_subdivision(surface, pixel_m, limit)
            if ground.graded:  # the same for a check and a run, whatever their pixels
                diagonal = math.hypot(*mesh_spacing_m(surface))
                parts = max(parts, _within(surface, diagonal / SHOULDER_M, limit))
            surface = refine_terrain(surface, parts)
        return surface

    heights = None
    material = scene.materials.get(ground.material)
    if isinstance(material, LayeredMaterial) and terrain_uses(material):
        extent = elevation.extent_m
        heights = _heights(
            str(path), elevation.sha256, elevation.unit, elevation.vertical_datum,
            elevation.nodata, (origin.latitude_deg, origin.longitude_deg), extent,
        )  # fmt: skip

    surface = read(0.0)
    grow = 0.0
    while True:
        try:
            return replace(grade_terrain(surface, ground.graded, scene.seed), heights=heights)
        except TerrainBankError as bank:
            # a bank may be longer than what was read for the rest: read farther, to the
            # file's edge at most
            grow = max(2 * grow, _FIRST_GROW_M)
            if grow > _MOST_GROW_M:
                raise
            try:
                wider = read(grow)
            except (ElevationLimitError, TerrainError):
                raise bank from None
            if wider.vertices_m.shape == surface.vertices_m.shape and np.array_equal(
                wider.vertices_m[[0, -1], [0, -1]], surface.vertices_m[[0, -1], [0, -1]]
            ):
                raise
            surface = wider


@lru_cache(maxsize=1)
def _heights(
    path: str,
    sha256: str,
    unit: Literal["m"] | None,
    vertical_datum: str | None,
    nodata: float | None,
    origin_deg: tuple[float, float],
    extent_m: tuple[float, float, float, float] | None,
) -> HeightGrid:
    """What ``follow`` and ``terrain`` masks are worked out from: the whole file, or
    ``extent_m`` of it with :data:`FOLLOW_MARGIN_M` round it for the water's sake (the values
    are ranked over ``extent_m`` alone). It does not depend on the camera or the pixel, so
    that the cover stays where it is from run to run."""
    frame = LocalFrame(*origin_deg)
    crop = None
    if extent_m is not None:
        x0, y0, x1, y1 = extent_m
        crop = geographic_box(
            frame, x0 - FOLLOW_MARGIN_M, y0 - FOLLOW_MARGIN_M, x1 + FOLLOW_MARGIN_M,
            y1 + FOLLOW_MARGIN_M,
        )  # fmt: skip
    try:
        grid = read_elevation(
            Path(path),
            crop=crop,
            require_cover=False,
            expected_sha256=sha256,
            elevation_unit=unit,
            vertical_datum=vertical_datum,
            nodata=nodata,
            limits=ElevationLimits(max_grid_bytes=4 * MAX_POSTS),
        )
    except ElevationLimitError as exc:
        raise ElevationLimitError(
            "ground.elevation.extent_m",
            "is needed (or a smaller one): cover that follows terrain is worked out from the "
            f"whole area, and {exc}",
        ) from exc
    return replace(regular_heights(grid, frame), rank_box_m=extent_m)


#: What working out the wetness grid takes at its peak: a part that does not depend on the
#: file, and bytes for each cell (the heights read, the flow between the cells and the sample
#: that ranks them). Measured as resident memory on files of 0.1 to 4 million posts.
_WETNESS_FIXED_BYTES, _WETNESS_BYTES_PER_CELL = 120_000_000, 230


def scatter_heights(scene: SceneSpec, directory: Path) -> HeightGrid | None:
    """The elevation grid that expanding ``scene``'s scatter needs: where an entry has ``on``
    or ``not_on`` and the ground's layers use the terrain; else ``None`` and nothing is read.

    Raises:
        As :func:`load_terrain` of the elevation file.
    """
    ground, origin = scene.ground, scene.origin
    if not isinstance(ground, TerrainGround) or origin is None:
        return None
    if all(e.on is None and e.not_on is None for e in scene.scatter.values()):
        return None
    material = scene.materials.get(ground.material)
    if not isinstance(material, LayeredMaterial) or not terrain_uses(material):
        return None
    elevation = ground.elevation
    path = _elevation_path(elevation.path, directory)
    return _heights(
        str(path), elevation.sha256, elevation.unit, elevation.vertical_datum,
        elevation.nodata, (origin.latitude_deg, origin.longitude_deg), elevation.extent_m,
    )  # fmt: skip


def _uses_wetness(scene: SceneSpec) -> bool:
    material = scene.materials.get(scene.ground.material)
    if not isinstance(material, LayeredMaterial):
        return False
    for path in terrain_uses(material):
        found: Any = material
        for part in path:
            found = found[part] if isinstance(part, int) else getattr(found, part)
        if found.quantity == "wetness":
            return True
    return False


def _follow_cells(ground: TerrainGround, latitude_deg: float, scene_dir: Path) -> int:
    """About how many cells the grid of :func:`_heights` has, from the file's header."""
    try:
        rows, cols, x_step, y_step, geographic = elevation_shape(scene_dir / ground.elevation.path)
    except OrssError:
        return MAX_FOLLOW_CELLS  # the run reports what is wrong with the file
    cells = rows * cols
    extent = ground.elevation.extent_m
    if extent is not None:
        if geographic:
            # metres of a degree of latitude, and of longitude at the scene's origin
            x_step *= 111_320.0 * math.cos(math.radians(latitude_deg))
            y_step *= 111_320.0
        x0, y0, x1, y1 = extent
        area = (x1 - x0 + 2 * FOLLOW_MARGIN_M) * (y1 - y0 + 2 * FOLLOW_MARGIN_M)
        cells = min(cells, math.ceil(area / abs(x_step * y_step)))
    return min(cells, MAX_FOLLOW_CELLS)


def follow_memory_bytes(scene: SceneSpec, scene_dir: Path | None) -> int:
    """Memory that working out the wetness grid takes at its peak, bytes; 0 for a scene whose
    ground does not ask for wetness. Without ``scene_dir``, or where the file's header cannot
    be read, the grid is taken at its limit of 4 million cells."""
    ground = scene.ground
    if not isinstance(ground, TerrainGround) or not _uses_wetness(scene):
        return 0
    cells = MAX_FOLLOW_CELLS
    if scene_dir is not None and scene.origin is not None:
        cells = _follow_cells(ground, scene.origin.latitude_deg, scene_dir)
    return _WETNESS_FIXED_BYTES + cells * _WETNESS_BYTES_PER_CELL


def post_spacing_m(surface: TerrainSurface) -> float:
    """The larger spacing of the elevation posts behind a surface, metres."""
    return max(mesh_spacing_m(surface)) * surface.subdivision


def resolution_statement(
    surface: TerrainSurface, path: str, pixel_m: float, *, name_file: bool = True
) -> str:
    """Which elevation was used and how far apart its posts are against ``pixel_m``, the
    pixel on the ground, in one sentence. ``name_file``: say which file and datum."""
    posts = post_spacing_m(surface)
    datum = surface.vertical_datum or "unknown datum"
    thinned = surface.thinning.step
    of = f"{path}, {datum}" + (f", thinned to every {thinned}th post" if thinned > 1 else "")
    head = f"{posts:.3g} m elevation under {pixel_m:.3g} m pixels"
    head += f" ({of}): " if name_file else ": "
    finer = f"; banks or ditches narrower than {2 * posts:.3g} m are not in the ground"
    if surface.subdivision > 1:
        return head + "slopes are smooth between the posts" + finer
    if posts > 4 * pixel_m:
        return head + "slopes and shadows are uniform over each facet" + finer
    if posts > pixel_m:
        return head + "a slope changes every few pixels at most"
    return head + "the ground is as fine as the picture"


def smooth_subdivision(surface: TerrainSurface, pixel_m: float, max_triangles: int) -> int:
    """How many times to split a post spacing so that the mesh is no coarser than two pixels,
    within ``max_triangles``; 1 where the posts are that close already or were thinned."""
    spacing = post_spacing_m(surface)
    if not spacing > 2 * pixel_m:
        return 1
    return _within(surface, spacing / (2 * pixel_m), max_triangles)


def _within(surface: TerrainSurface, parts: float, max_triangles: int) -> int:
    """``parts`` rounded up to a subdivision that the surface and ``max_triangles`` allow."""
    if surface.thinning.step != 1:
        return 1
    within = math.isqrt(max_triangles // surface.triangle_count)
    return max(1, min(math.ceil(parts - 1e-9), within, MAX_SUBDIVISION))


def coarse_shoulder(surface: TerrainSurface) -> str | None:
    """What to say where graded areas lie on a mesh too coarse for their 3 m shoulder."""
    diagonal = math.hypot(*mesh_spacing_m(surface))
    if not surface.earthworks_m or diagonal <= 1.001 * SHOULDER_M:
        return None
    return (
        f"the mesh under ground.graded is coarse, {diagonal:.1f} m across a cell's diagonal: "
        f"the level shoulder round each area is that wide, not {SHOULDER_M:g} m, and more "
        "earth is moved; a smooth surface, a larger max_triangles or a smaller extent_m "
        "makes it finer"
    )


def first_hit(
    surface: TerrainSurface, origin_m: NDArray[np.float64], direction: NDArray[np.float64]
) -> NDArray[np.float64] | None:
    """Where a ray first meets the terrain, ``[x, y, z]`` in scene metres, or ``None``.

    For the figures of a check (footprint, pixel size), not for rendering: the ray is followed
    in steps of a quarter cell and the crossing then halved to 1 mm, so a ridge thinner than a
    step along the ray can be passed. ``origin_m`` must be above the ground beneath it and
    ``direction`` a unit vector that points downwards.
    """
    top = float(surface.vertices_m[..., 2].max())
    bottom = float(surface.vertices_m[..., 2].min())
    if not direction[2] < 0:
        return None
    beneath = surface.height(origin_m[0], origin_m[1], outside_nan=True)
    if origin_m[2] <= beneath:
        return None
    near = max((top - origin_m[2]) / direction[2], 0.0)
    far = (bottom - 1.0 - origin_m[2]) / direction[2]
    cell = min(mesh_spacing_m(surface))
    along = (far - near) * math.hypot(direction[0], direction[1])
    steps = min(math.ceil(along / (cell / 4)) + 2, 2_000_000)
    t = np.linspace(near, far, steps)

    def above(t_m: NDArray[np.float64]) -> NDArray[np.float64]:
        x, y, z = (origin_m[i] + t_m * direction[i] for i in range(3))
        return np.asarray(z - surface.height(x, y, outside_nan=True))

    height = above(t)
    under = np.flatnonzero(height <= 0)
    if not under.size:
        return None
    first = int(under[0])
    if first == 0:
        if near == 0.0:
            return None
        low = high = float(t[0])
    else:
        if not np.isfinite(height[first - 1]):
            return None  # it came in under the edge
        low, high = float(t[first - 1]), float(t[first])
        while high - low > 1e-3:
            middle = 0.5 * (low + high)
            low, high = (low, middle) if above(np.array([middle]))[0] <= 0 else (middle, high)
    return np.asarray(origin_m + high * direction, np.float64)
