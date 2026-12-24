"""The ground of a scene: a triangle mesh whose vertices are the posts of an elevation grid.

ADR-0003 section 3. The posts are transformed to the scene's local frame without resampling.
Each cell is split into two triangles along the diagonal from its north-west to its
south-east post, anticlockwise seen from above. Heights, normals, slopes and the filled mask
are all taken from those triangles, so that what is placed on the ground meets the ground that
is rendered. ``z`` is the height in the grid's vertical datum minus the *reference level*, the
height of the ground at the origin in the unthinned mesh: after thinning, ``height(0, 0)``
is near zero but not zero.

Beyond the mesh there is no ground.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve

from orss.errors import InvalidGeoValueError, OutsideTerrainError, TerrainError
from orss.geo._values import FloatArray, broadcast, finite, scalar, wrap_longitude_deg
from orss.geo.elevation import ElevationGrid, GeographicBox, GridCrs
from orss.geo.frames import LocalFrame, from_utm, utm_projection
from orss.geo.heights import HeightGrid

MAX_TRIANGLES = 4_000_000
"""Default limit of the mesh: about 0.8 GB at the renderer's 200 bytes a triangle
(``orss.render.renderer``), or 1415 posts square."""

MAX_POSTS = 25_000_000
"""Most posts a surface is built from, before thinning: each takes about 100 bytes while the
mesh is built and checked. 5000 posts square, more than :data:`MAX_HALF_WIDTH_M` allows at
30 m spacing."""

MAX_HALF_WIDTH_M = 50_000.0
"""Farthest a post, or ``extent_m``, may be from the origin in x or y (ADR-0003, decision 1:
beyond it the flat frame's drop and tilt are too large)."""

MAX_FILLED_POSTS = 250_000
"""Most posts that are filled in: their equations are solved directly, which grows faster than
their number."""

MAX_THINNING_STEP = 64
MAX_SHADOW_MARGIN_M = 5000.0

#: how far outside a triangle, in barycentric units, a point may be and still be on it:
#: rounding only (0.3 micrometres on a 30 m cell)
_EDGE = 1e-8
#: how far beyond the grid's first and last posts, in cells, an area or a query may reach:
#: rounding only (30 micrometres on a 30 m cell)
_SLACK = 1e-6
_NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
_CHUNK = 2**18


@dataclass(frozen=True)
class Thinning:
    """How a mesh was thinned.

    Attributes:
        step: every ``step``-th post was kept, and always the last of each row and column;
            1 means not thinned.
        max_error_m: the largest vertical distance from any original post to the mesh,
            metres, measured, 0 for ``step`` 1.
        posts: ``(rows, cols)`` before thinning.
    """

    step: int
    max_error_m: float
    posts: tuple[int, int]


@dataclass(frozen=True)
class TerrainSurface:
    """A triangle mesh of the ground; made by :func:`build_terrain`.

    Attributes:
        frame: the local frame of ``x`` and ``y``.
        vertices_m: ``(rows, cols, 3)`` scene coordinates of the posts, row 0 north.
        filled: ``(rows, cols)``, true where the height was filled in (or, after thinning,
            where any post averaged into it was).
        reference_m: the elevation that is ``z = 0``, in the vertical datum.
        vertical_datum: of the grid, or ``None`` if unknown.
        crs: the grid's coordinates.
        column_x: the grid's x of each column (longitude or easting), increasing.
        row_y: the grid's y of each row (latitude or northing), decreasing.
        thinning: what was left out.
        filled_posts: how many original posts were filled.
        source_sha256: of the elevation file.
    """

    frame: LocalFrame
    vertices_m: FloatArray
    filled: NDArray[np.bool_]
    reference_m: float
    vertical_datum: str | None
    crs: GridCrs
    column_x: FloatArray
    row_y: FloatArray
    thinning: Thinning
    filled_posts: int
    source_sha256: str
    #: mesh cells a post spacing was split into (see :func:`refine_terrain`); 1: none
    subdivision: int = 1
    #: ``(largest cut, largest fill)`` of each graded area, metres
    #: (:func:`~orss.scene.grading.grade_terrain`)
    earthworks_m: tuple[tuple[float, float], ...] = ()
    #: the file's heights on square cells, for cover that follows terrain; ``None`` where
    #: the scene asks for none
    heights: HeightGrid | None = None

    @cached_property
    def _bounds_m(self) -> tuple[FloatArray, FloatArray]:
        """The posts' least and greatest ``(x, y)``; looked at on every height asked for."""
        xy = self.vertices_m[..., :2]
        return xy.min(axis=(0, 1)), xy.max(axis=(0, 1))

    @cached_property
    def column_span_m(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Least, greatest and mean ``x`` of each column of posts, kept: a footprint is looked
        up without a pass over the mesh."""
        x = self.vertices_m[..., 0]
        return x.min(axis=0), x.max(axis=0), x.mean(axis=0)

    @cached_property
    def row_span_m(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """As :attr:`column_span_m`, ``y`` of each row."""
        y = self.vertices_m[..., 1]
        return y.min(axis=1), y.max(axis=1), y.mean(axis=1)

    @cached_property
    def memo(self) -> dict[object, object]:
        """What was worked out from this surface and may be asked for again (object seats)."""
        return {}

    @property
    def triangle_count(self) -> int:
        """Triangles of the mesh."""
        rows, cols = self.filled.shape
        return int(2 * (rows - 1) * (cols - 1))

    @property
    def half_width_m(self) -> float:
        """Farthest post from the origin in x or y, metres; above 10 km a run should warn of
        the frame's drop and tilt (ADR-0003, decision 1)."""
        return float(np.abs(self.vertices_m[..., :2]).max())

    def vertices(self) -> FloatArray:
        """``(rows * cols, 3)`` vertex positions, metres, row by row."""
        return self.vertices_m.reshape(-1, 3)

    def triangles(self) -> NDArray[np.int64]:
        """``(triangle_count, 3)`` indices into :meth:`vertices`, anticlockwise from above.

        Cell by cell: first (north-west, south-west, south-east), then (north-west,
        south-east, north-east).
        """
        rows, cols = self.filled.shape
        index = np.arange(rows * cols, dtype=np.int64).reshape(rows, cols)
        nw, ne = index[:-1, :-1], index[:-1, 1:]
        sw, se = index[1:, :-1], index[1:, 1:]
        return np.stack([nw, sw, se, nw, se, ne], axis=-1).reshape(-1, 3)

    def height(self, x_m: ArrayLike, y_m: ArrayLike, *, outside_nan: bool = False) -> FloatArray:
        """z of the ground at ``(x_m, y_m)``, metres, linear on each triangle.

        Args:
            outside_nan: give NaN, not an error, at points that are not on the mesh.

        Raises:
            OutsideTerrainError: a point that is not on the mesh.
            InvalidGeoValueError: a non-finite argument.
        """
        x, y = _points(x_m, y_m)
        return self._locate(x, y, outside_nan)[0].reshape(x.shape)[()]

    def normal(self, x_m: ArrayLike, y_m: ArrayLike) -> FloatArray:
        """Unit upward normals, ``(..., 3)``, of the triangle at each point.

        On an edge or a post it is the normal of one of the triangles that meet there.

        Raises:
            As :meth:`height`.
        """
        x, y = _points(x_m, y_m)
        return self._locate(x, y)[1].reshape((*x.shape, 3))

    def slope_aspect(self, x_m: ArrayLike, y_m: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """``(slope_deg, aspect_deg)`` of the triangle at each point.

        Slope is the angle from horizontal. Aspect is the direction the ground falls towards,
        degrees clockwise from +y (grid north, see ``LocalFrame.grid_convergence_deg``), NaN
        where the ground is level.

        Raises:
            As :meth:`height`.
        """
        normal = self.normal(x_m, y_m)
        east, north, up = normal[..., 0], normal[..., 1], normal[..., 2]
        across = np.hypot(east, north)
        slope = np.degrees(np.arctan2(across, up))
        aspect = np.where(across > 1e-12, np.mod(np.degrees(np.arctan2(east, north)), 360), np.nan)
        return slope[()], aspect[()]

    def is_filled(self, x_m: ArrayLike, y_m: ArrayLike) -> NDArray[np.bool_]:
        """Whether the triangle at each point has a corner whose height was filled in.

        Raises:
            As :meth:`height`.
        """
        x, y = _points(x_m, y_m)
        return self._locate(x, y)[2].reshape(x.shape)[()]

    def _locate(
        self, x: FloatArray, y: FloatArray, outside_nan: bool = False
    ) -> tuple[FloatArray, FloatArray, NDArray[np.bool_]]:
        """Height, normal and filled flag of flat arrays of points."""
        x, y = x.ravel(), y.ravel()
        height = np.empty(x.size)
        normal = np.empty((x.size, 3))
        filled = np.empty(x.size, dtype=bool)
        rows, cols = self.filled.shape
        low, high = self._bounds_m
        for part in _chunks(x.size):
            px, py = x[part], y[part]
            # far points never reach the projections, which have limits of their own
            far = (px < low[0] - 1) | (px > high[0] + 1) | (py < low[1] - 1) | (py > high[1] + 1)
            px = np.where(far, self.vertices_m[0, 0, 0], px)
            py = np.where(far, self.vertices_m[0, 0, 1], py)
            # the grid's own coordinates give the cell, to within the bend of its edges
            column_x, row_y = self._grid_coordinates(px, py)
            row = np.floor(np.interp(-row_y, -self.row_y, np.arange(rows))).astype(np.int64)
            col = np.floor(np.interp(column_x, self.column_x, np.arange(cols))).astype(np.int64)
            row, col = np.clip(row, 0, rows - 2), np.clip(col, 0, cols - 2)
            score, corners = _in_cell(self.vertices_m, row, col, px, py)
            bad = np.flatnonzero(score < -_EDGE)
            for down, right in _NEIGHBOURS:
                if not bad.size:
                    break
                r = np.clip(row[bad] + down, 0, rows - 2)
                c = np.clip(col[bad] + right, 0, cols - 2)
                other, their = _in_cell(self.vertices_m, r, c, px[bad], py[bad])
                better = other > score[bad]
                score[bad[better]] = other[better]
                corners[bad[better]] = their[better]
                bad = bad[score[bad] < -_EDGE]
            # between an outer chord of the mesh and the grid's curved side: the nearest
            # triangle's plane
            bad = bad[~self._in_grid(column_x[bad], row_y[bad])]
            bad = np.union1d(bad, np.flatnonzero(far))
            if bad.size and not outside_nan:
                first = bad[0]
                px, py = x[part], y[part]
                raise OutsideTerrainError(
                    "x_m", f"({px[first]:.3f}, {py[first]:.3f}) is not on the terrain"
                )
            flat = self.vertices_m.reshape(-1, 3)
            p0, p1, p2 = flat[corners[:, 0]], flat[corners[:, 1]], flat[corners[:, 2]]
            height[part] = _plane_z(p0, p1, p2, px, py)
            height[part.start + bad] = np.nan
            cross = np.cross(p1 - p0, p2 - p0)
            normal[part] = cross / np.linalg.norm(cross, axis=1, keepdims=True)
            filled[part] = self.filled.ravel()[corners].any(axis=1)
        return height, normal, filled

    def _in_grid(self, column_x: FloatArray, row_y: FloatArray) -> NDArray[np.bool_]:
        x, y = self.column_x, self.row_y
        west, east = x[0] - _SLACK * (x[1] - x[0]), x[-1] + _SLACK * (x[-1] - x[-2])
        north, south = y[0] + _SLACK * (y[0] - y[1]), y[-1] - _SLACK * (y[-2] - y[-1])
        out: NDArray[np.bool_] = (
            (column_x >= west) & (column_x <= east) & (row_y <= north) & (row_y >= south)
        )
        return out

    def _grid_coordinates(self, x: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray]:
        latitude, longitude = self.frame.from_local(x, y)
        if self.crs.zone is None:
            middle = 0.5 * (self.column_x[0] + self.column_x[-1])
            return longitude + 360.0 * np.round((middle - longitude) / 360.0), latitude
        return utm_projection(self.crs.zone, south=self.crs.south).forward(latitude, longitude)


@dataclass(frozen=True)
class ShadowMargin:
    """How far beyond the image terrain should reach for its shadows.

    Attributes:
        margin_m: what to ask for: ``needed_m``, but at most 5000 m.
        needed_m: ``relief / tan(sun elevation)``, infinite with the sun at or below the
            horizon.
    """

    margin_m: float
    needed_m: float

    @property
    def capped(self) -> bool:
        """Whether ground farther than ``margin_m`` could still shade the image."""
        return self.needed_m > self.margin_m


def shadow_margin_m(relief_m: float, sun_elevation_deg: float) -> ShadowMargin:
    """The margin for shadows: ``min(relief / tan(sun elevation), 5000 m)``, and the uncapped
    distance.

    Args:
        relief_m: the highest ground within the margin minus the lowest ground in the image,
            metres, >= 0.
        sun_elevation_deg: in [-90, 90].
    """
    relief = scalar("relief_m", relief_m, 0.0, 1e5)
    elevation = scalar("sun_elevation_deg", sun_elevation_deg, -90.0, 90.0)
    if relief == 0.0:
        needed = 0.0
    elif elevation <= 0.0:
        needed = math.inf
    else:
        needed = relief / math.tan(math.radians(elevation))
    return ShadowMargin(min(needed, MAX_SHADOW_MARGIN_M), needed)


def geographic_box(
    frame: LocalFrame, x_min_m: float, y_min_m: float, x_max_m: float, y_max_m: float
) -> GeographicBox:
    """The latitude and longitude box that holds a rectangle of the local frame, for
    :func:`orss.geo.read_elevation`."""
    x_min, y_min, x_max, y_max = _rectangle((x_min_m, y_min_m, x_max_m, y_max_m))
    latitude, longitude = frame.from_local(*_edge_points(x_min, y_min, x_max, y_max))
    around = wrap_longitude_deg(longitude - frame.origin_longitude_deg)
    west = wrap_longitude_deg(np.asarray(frame.origin_longitude_deg + around.min()))
    east = wrap_longitude_deg(np.asarray(frame.origin_longitude_deg + around.max()))
    return GeographicBox(float(west), float(latitude.min()), float(east), float(latitude.max()))


def build_terrain(
    grid: ElevationGrid,
    frame: LocalFrame,
    *,
    extent_m: tuple[float, float, float, float] | None = None,
    fill_holes_m: float | None = None,
    max_triangles: int = MAX_TRIANGLES,
    max_error_m: float | None = None,
) -> TerrainSurface:
    """The terrain mesh of ``grid`` in ``frame``.

    Args:
        grid: from :func:`orss.geo.read_elevation`.
        frame: the scene's origin, which the mesh must cover.
        extent_m: ``(x_min, y_min, x_max, y_max)`` that the mesh must cover, metres, margin
            included (see :func:`shadow_margin_m`); ``None`` keeps the whole grid. Neither it
            nor any post kept may be more than :data:`MAX_HALF_WIDTH_M` from the origin.
        fill_holes_m: fill holes of missing posts up to this width, metres; ``None`` refuses
            any missing post in the area. The width of a hole is twice the greatest distance
            from one of its posts to the nearest known post, less one post spacing, which is
            its width to within about one spacing. At most :data:`MAX_FILLED_POSTS`. Filled
            heights solve Laplace's equation from the surrounding posts, which reproduces a
            plane exactly. A hole at the edge of the grid is never filled.
        max_triangles: the mesh is thinned until it has no more (see :class:`Thinning`).
        max_error_m: also thin as far as this vertical error allows: the largest vertical
            distance between the thinned and the unthinned mesh. Steps are tried one by one
            up to 64 and the search stops at the first that is too coarse, although a longer
            one might happen to fit. Thinned heights are means over a window centred on each kept
            post, shrunk symmetrically at the edges, so a plane stays itself.

    Raises:
        TerrainError: the grid does not cover the area or the origin, missing posts, too
            many posts, or ``max_triangles`` cannot be met within ``max_error_m``.
        InvalidGeoValueError: a bad argument.
    """
    whole = isinstance(max_triangles, int | np.integer) and not isinstance(max_triangles, bool)
    if not whole or max_triangles < 2:
        raise InvalidGeoValueError("max_triangles", "must be an integer of at least 2")
    if max_error_m is not None:
        max_error_m = scalar("max_error_m", max_error_m, 0.0, 1e4)
    if extent_m is not None:
        if len(extent_m) != 4:
            raise TerrainError("extent_m", "must be (x_min, y_min, x_max, y_max)")
        _within_limit("reaches", np.array(_rectangle(extent_m)))
    rows, cols = _window(grid, frame, extent_m)
    count = (rows.stop - rows.start) * (cols.stop - cols.start)
    if count > MAX_POSTS:
        raise TerrainError(
            "extent_m", f"covers {count} posts; the limit is {MAX_POSTS}: ask for less"
        )
    elevation, filled = _without_holes(grid, frame, rows, cols, fill_holes_m)
    column_x = grid.x[cols]
    row_y = grid.y[rows]
    vertices = _project(grid.crs, frame, column_x, row_y, elevation)

    _within_limit("has posts", vertices[..., :2])

    full = TerrainSurface(
        frame=frame,
        vertices_m=vertices,
        filled=filled,
        reference_m=0.0,
        vertical_datum=grid.vertical_datum,
        crs=grid.crs,
        column_x=column_x,
        row_y=row_y,
        thinning=Thinning(1, 0.0, elevation.shape),
        filled_posts=int(filled.sum()),
        source_sha256=grid.sha256,
    )
    try:
        reference = float(full.height(0.0, 0.0))
    except OutsideTerrainError as exc:
        raise TerrainError(
            "origin",
            f"({frame.origin_latitude_deg:g}, {frame.origin_longitude_deg:g}) is not on the "
            "terrain: move the scene's origin into the elevation file",
        ) from exc
    vertices[..., 2] -= reference
    step, error, kept_rows, kept_cols = _choose_step(vertices, max_triangles, max_error_m)
    if step > 1:
        vertices = _thinned(vertices, step, kept_rows, kept_cols)
        filled = _window_any(filled, step, kept_rows, kept_cols)
        column_x, row_y = column_x[kept_cols], row_y[kept_rows]
    for array in (vertices, filled, column_x, row_y):
        array.setflags(write=False)
    return TerrainSurface(
        frame=frame,
        vertices_m=vertices,
        filled=filled,
        reference_m=reference,
        vertical_datum=grid.vertical_datum,
        crs=grid.crs,
        column_x=column_x,
        row_y=row_y,
        thinning=Thinning(step, error, full.filled.shape),
        filled_posts=full.filled_posts,
        source_sha256=grid.sha256,
    )


MAX_SUBDIVISION = 32
"""Most mesh cells a post spacing is split into along each side."""


def refine_terrain(surface: TerrainSurface, subdivision: int) -> TerrainSurface:
    """``surface`` with every cell split ``subdivision`` times along each side, on a smooth
    surface through the posts.

    The new vertices lie on the tensor product of Keys' cubic convolution (``a = -1/2``,
    Catmull-Rom) of the posts over their row and column numbers: it passes through every post,
    has a continuous slope, and is exact for a quadratic. Beyond each edge a post is
    extrapolated as ``3 c0 - 3 c1 + c2``, which keeps that at the edges. For heights with
    third and fourth derivatives at most ``M3`` and ``M4``, posts ``d`` apart, the error along
    one axis is at most ``d^3 M3 / 24 + d^4 M4 / 384`` and that of the second derivative
    ``d M3 + d^2 M4 / 12`` (in the outermost cells, where a slope rests on the extrapolated
    post, up to twice the first term of each). It adds no detail that was measured. Reference:
    R. G. Keys, IEEE Trans. Acoust. Speech Signal Process. 29 (1981) 1153.

    Raises:
        InvalidGeoValueError: ``subdivision`` out of range.
        TerrainError: the surface was thinned or refined, so its posts are not evenly spaced.
    """
    if not 1 <= subdivision <= MAX_SUBDIVISION:
        raise InvalidGeoValueError("subdivision", f"must be 1 to {MAX_SUBDIVISION}")
    if subdivision == 1:
        return surface
    if surface.thinning.step != 1 or surface.subdivision != 1:
        raise TerrainError("subdivision", "needs the posts as they were read")
    n = subdivision
    vertices = _cubic(_cubic(surface.vertices_m, n, 0), n, 1)
    column_x = np.interp(
        np.arange((surface.column_x.size - 1) * n + 1) / n,
        np.arange(surface.column_x.size),
        surface.column_x,
    )
    row_y = np.interp(
        np.arange((surface.row_y.size - 1) * n + 1) / n,
        np.arange(surface.row_y.size),
        surface.row_y,
    )
    filled = _spread(_spread(surface.filled, n, 0), n, 1)
    # in row order: heights are looked up through flat views, which would copy otherwise
    vertices, filled = np.ascontiguousarray(vertices), np.ascontiguousarray(filled)
    for array in (vertices, filled, column_x, row_y):
        array.setflags(write=False)
    return replace(
        surface,
        vertices_m=vertices,
        filled=filled,
        column_x=column_x,
        row_y=row_y,
        subdivision=n,
    )


def _cubic(posts: FloatArray, n: int, axis: int) -> FloatArray:
    """:func:`refine_terrain`'s interpolation of ``posts`` along one axis."""
    c = np.moveaxis(posts, axis, 0)
    if len(c) > 2:
        before, after = 3 * c[0] - 3 * c[1] + c[2], 3 * c[-1] - 3 * c[-2] + c[-3]
    else:
        before, after = 2 * c[0] - c[1], 2 * c[-1] - c[-2]
    padded = np.concatenate([before[None], c, after[None]])
    out = np.empty(((len(c) - 1) * n + 1, *c.shape[1:]))
    out[::n] = c
    for k in range(1, n):
        t = k / n
        weights = (
            (-(t**3) + 2 * t**2 - t) / 2,
            (3 * t**3 - 5 * t**2 + 2) / 2,
            (-3 * t**3 + 4 * t**2 + t) / 2,
            (t**3 - t**2) / 2,
        )
        part = out[k::n]
        part[:] = 0.0
        for j, weight in enumerate(weights):
            part += weight * padded[j : j + len(c) - 1]
    return np.moveaxis(out, 0, axis)


def _spread(flags: NDArray[np.bool_], n: int, axis: int) -> NDArray[np.bool_]:
    """A new vertex is marked if either post beside it is."""
    f = np.moveaxis(flags, axis, 0)
    out = np.zeros(((len(f) - 1) * n + 1, *f.shape[1:]), bool)
    out[::n] = f
    for k in range(1, n):
        out[k::n] = f[:-1] | f[1:]
    return np.moveaxis(out, 0, axis)


def _within_limit(what: str, xy_m: FloatArray) -> None:
    far = float(np.abs(xy_m).max())
    if far > MAX_HALF_WIDTH_M:
        raise TerrainError(
            "extent_m",
            f"{what} {far / 1000:.3f} km from the origin in x or y; the limit is "
            f"{MAX_HALF_WIDTH_M / 1000:g} km: ask for a smaller extent_m",
        )


def _points(x_m: ArrayLike, y_m: ArrayLike) -> list[FloatArray]:
    return broadcast("x_m", finite("x_m", x_m), "y_m", finite("y_m", y_m))


def _chunks(size: int) -> Iterator[slice]:
    for start in range(0, size, _CHUNK):
        yield slice(start, start + _CHUNK)


def _in_cell(
    vertices: FloatArray,
    row: NDArray[np.int64],
    col: NDArray[np.int64],
    x: FloatArray,
    y: FloatArray,
) -> tuple[FloatArray, NDArray[np.int64]]:
    """For each point, the better of its cell's two triangles: its smallest barycentric
    coordinate (negative outside) and its corners as flat vertex indices."""
    cols = vertices.shape[1]
    nw = row * cols + col
    ne, sw = nw + 1, nw + cols
    se = sw + 1
    flat = vertices.reshape(-1, 3)
    first = np.stack([nw, sw, se], axis=1)
    second = np.stack([nw, se, ne], axis=1)
    scores = []
    for corners in (first, second):
        w1, w2 = _barycentric(flat[corners[:, 0]], flat[corners[:, 1]], flat[corners[:, 2]], x, y)
        scores.append(np.minimum(np.minimum(w1, w2), 1.0 - w1 - w2))
    pick = scores[1] > scores[0]
    return np.where(pick, scores[1], scores[0]), np.where(pick[:, None], second, first)


def _barycentric(
    p0: FloatArray, p1: FloatArray, p2: FloatArray, x: FloatArray, y: FloatArray
) -> tuple[FloatArray, FloatArray]:
    ax, ay = p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1]
    bx, by = p2[:, 0] - p0[:, 0], p2[:, 1] - p0[:, 1]
    qx, qy = x - p0[:, 0], y - p0[:, 1]
    det = ax * by - ay * bx
    return (qx * by - qy * bx) / det, (ax * qy - ay * qx) / det


def _plane_z(
    p0: FloatArray, p1: FloatArray, p2: FloatArray, x: FloatArray, y: FloatArray
) -> FloatArray:
    w1, w2 = _barycentric(p0, p1, p2, x, y)
    return p0[:, 2] + w1 * (p1[:, 2] - p0[:, 2]) + w2 * (p2[:, 2] - p0[:, 2])


def _rectangle(extent: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x_min, y_min, x_max, y_max = (
        scalar(name, value, -1e6, 1e6)
        for name, value in zip(("x_min_m", "y_min_m", "x_max_m", "y_max_m"), extent, strict=True)
    )
    if not (x_min < x_max and y_min < y_max):
        raise InvalidGeoValueError("extent_m", "must be (x_min, y_min, x_max, y_max), min < max")
    return x_min, y_min, x_max, y_max


def _edge_points(
    x_min: float, y_min: float, x_max: float, y_max: float
) -> tuple[FloatArray, FloatArray]:
    """Points along the four sides, whose images curve on the grid."""
    x, y = np.linspace(x_min, x_max, 65), np.linspace(y_min, y_max, 65)
    return (
        np.concatenate([x, x, np.full(65, x_min), np.full(65, x_max)]),
        np.concatenate([np.full(65, y_min), np.full(65, y_max), y, y]),
    )


def _window(
    grid: ElevationGrid, frame: LocalFrame, extent_m: tuple[float, float, float, float] | None
) -> tuple[slice, slice]:
    """The rows and columns of posts whose cells cover ``extent_m``."""
    height, width = grid.elevation_m.shape
    if height < 2 or width < 2:
        raise TerrainError("elevation_m", "needs at least two posts each way")
    if extent_m is None:
        return slice(0, height), slice(0, width)
    latitude, longitude = frame.from_local(*_edge_points(*_rectangle(extent_m)))
    if grid.crs.zone is None:
        middle = grid.x_first + 0.5 * (width - 1) * grid.x_step
        x = longitude + 360.0 * np.round((middle - longitude) / 360.0)
        y = latitude
    else:
        x, y = utm_projection(grid.crs.zone, south=grid.crs.south).forward(latitude, longitude)
    slices = []
    for values, size in (
        ((grid.y_first - y) / grid.y_step, height),
        ((x - grid.x_first) / grid.x_step, width),
    ):
        if values.min() < -_SLACK or values.max() > size - 1 + _SLACK:
            raise TerrainError(
                "extent_m",
                "is not covered by the elevation grid; read a larger crop or ask for less",
            )
        first = max(math.floor(values.min() - 1e-3), 0)
        last = min(math.ceil(values.max() + 1e-3), size - 1)
        slices.append(slice(first, last + 1))
    return slices[0], slices[1]


def _spacing_m(
    grid: ElevationGrid, frame: LocalFrame, rows: slice, cols: slice
) -> tuple[float, float]:
    """``(between rows, between columns)`` in metres, at the middle of the window."""
    row = (rows.start + rows.stop - 2) // 2
    col = (cols.start + cols.stop - 2) // 2
    around = _project(
        grid.crs, frame, grid.x[col : col + 2], grid.y[row : row + 2], np.zeros((2, 2))
    )
    return (
        float(np.linalg.norm(around[1, 0] - around[0, 0])),
        float(np.linalg.norm(around[0, 1] - around[0, 0])),
    )


def _without_holes(
    grid: ElevationGrid,
    frame: LocalFrame,
    rows: slice,
    cols: slice,
    fill_holes_m: float | None,
) -> tuple[FloatArray, NDArray[np.bool_]]:
    """The window's elevations with no NaN, and which of them were filled."""
    window = grid.elevation_m[rows, cols]
    _no_infinities(window)
    missing = np.isnan(window)
    if not missing.any():
        return window.astype(np.float64), np.zeros(window.shape, dtype=bool)
    told = f"{int(missing.sum())} of {missing.size} posts in the area ({missing.mean():.2%})"
    if fill_holes_m is None:
        raise TerrainError(
            "fill_holes_m",
            f"is not set and {told} are missing: set it to the widest hole to fill, or use a "
            "complete elevation file",
            reason="holes_unset",
        )
    limit = scalar("fill_holes_m", fill_holes_m, 0.0, 1e5)
    row_m, col_m = _spacing_m(grid, frame, rows, cols)
    # look around the window, farther until every hole that touches it is seen whole
    height, width = grid.elevation_m.shape
    pad = math.ceil(min(limit / min(row_m, col_m), float(max(height, width)))) + 2
    while True:
        top, left = max(rows.start - pad, 0), max(cols.start - pad, 0)
        bottom, right = min(rows.stop + pad, height), min(cols.stop + pad, width)
        around = np.array(grid.elevation_m[top:bottom, left:right], dtype=np.float64)
        holes = np.isnan(around)
        labels, _ = ndimage.label(holes, structure=np.ones((3, 3)))
        inside = (
            slice(rows.start - top, rows.stop - top),
            slice(cols.start - left, cols.stop - left),
        )
        touching = np.unique(labels[inside][holes[inside]])
        cuts = (
            (top > 0, labels[0]),
            (bottom < height, labels[-1]),
            (left > 0, labels[:, 0]),
            (right < width, labels[:, -1]),
        )
        if not any(cut and np.isin(touching, side).any() for cut, side in cuts):
            break
        pad *= 2
    _no_infinities(around)
    wanted = touching
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    distance = ndimage.distance_transform_edt(holes, sampling=(row_m, col_m))
    widths = 2.0 * np.asarray(ndimage.maximum(distance, labels, wanted)) - min(row_m, col_m)
    open_holes = np.isin(wanted, edge)
    # a slack of 0.1%: the spacing is that of the middle of the window
    too_wide = open_holes | (widths > limit * 1.001)
    if too_wide.any():
        raise TerrainError(
            "fill_holes_m",
            f"of {limit:g} m does not fill the {int(too_wide.sum())} holes that are wider or "
            f"reach the edge of the grid ({told})",
            reason="holes_unfilled",
        )
    unknown = np.isin(labels, wanted)
    if (count := int(unknown.sum())) > MAX_FILLED_POSTS:
        raise TerrainError(
            "fill_holes_m",
            f"would fill {count} posts; the limit is {MAX_FILLED_POSTS}: ask for a smaller area "
            "or use a more complete elevation file",
        )
    _fill(around, unknown, row_m, col_m)
    return around[inside], unknown[inside].copy()


def _fill(values: FloatArray, unknown: NDArray[np.bool_], row_m: float, col_m: float) -> None:
    """Set ``values[unknown]`` to the solution of Laplace's equation with the other posts as
    boundary values. No unknown post may be on the edge of the array."""
    row, col = np.nonzero(unknown)
    number = np.full(values.shape, -1, dtype=np.int64)
    number[row, col] = np.arange(row.size)
    right_hand = np.zeros(row.size)
    at, to, weight = [np.arange(row.size)], [np.arange(row.size)], []
    weights = (1.0 / row_m**2, 1.0 / col_m**2)
    weight.append(np.full(row.size, 2.0 * sum(weights)))
    for down, across, w in ((-1, 0, 0), (1, 0, 0), (0, -1, 1), (0, 1, 1)):
        other = number[row + down, col + across]
        inner = other >= 0
        at.append(np.flatnonzero(inner))
        to.append(other[inner])
        weight.append(np.full(int(inner.sum()), -weights[w]))
        outer = ~inner
        right_hand[outer] += weights[w] * values[row[outer] + down, col[outer] + across]
    matrix = sparse.csc_matrix(
        (np.concatenate(weight), (np.concatenate(at), np.concatenate(to))),
        shape=(row.size, row.size),
    )
    values[row, col] = np.atleast_1d(spsolve(matrix, right_hand, permc_spec="MMD_AT_PLUS_A"))


def _no_infinities(elevation_m: NDArray[np.floating]) -> None:
    if (count := int(np.isinf(elevation_m).sum())) > 0:
        raise TerrainError("elevation_m", f"has {count} infinite heights; a missing post is NaN")


def _project(
    crs: GridCrs, frame: LocalFrame, column_x: FloatArray, row_y: FloatArray, elevation: FloatArray
) -> FloatArray:
    """``(rows, cols, 3)``: the posts in the local frame, ``z`` still the elevation."""
    out = np.empty((len(row_y), len(column_x), 3))
    out[..., 2] = elevation
    step = max(1, _CHUNK // len(column_x))
    for start in range(0, len(row_y), step):
        x, y = np.meshgrid(column_x, row_y[start : start + step])
        if crs.zone is None:
            latitude, longitude = y, wrap_longitude_deg(x)
        else:
            latitude, longitude = from_utm(x, y, zone=crs.zone, south=crs.south)
        local_x, local_y = frame.to_local(latitude, longitude)
        out[start : start + step, :, 0] = local_x
        out[start : start + step, :, 1] = local_y
    return out


def _kept(size: int, step: int) -> NDArray[np.int64]:
    """Every ``step``-th index and always the last."""
    kept = np.arange(0, size, step, dtype=np.int64)
    return kept if kept[-1] == size - 1 else np.append(kept, size - 1)


def _window_mean(values: FloatArray, step: int, kept: NDArray[np.int64], axis: int) -> FloatArray:
    """Means over windows centred on the kept indices, shrunk symmetrically at the ends."""
    size = values.shape[axis]
    half = np.minimum(np.minimum(kept, size - 1 - kept), step // 2)
    pad = [(1, 0) if a == axis else (0, 0) for a in range(values.ndim)]
    total = np.pad(np.cumsum(values, axis=axis), pad)
    sums = np.take(total, kept + half + 1, axis=axis) - np.take(total, kept - half, axis=axis)
    shape = [-1 if a == axis else 1 for a in range(values.ndim)]
    return np.asarray(sums / (2 * half + 1).reshape(shape), dtype=np.float64)


def _thinned(
    vertices: FloatArray, step: int, rows: NDArray[np.int64], cols: NDArray[np.int64]
) -> FloatArray:
    out = vertices[np.ix_(rows, cols)]
    z = vertices[..., 2]
    base = float(z.mean())  # keeps the running sums small
    out[..., 2] = base + _window_mean(_window_mean(z - base, step, rows, 0), step, cols, 1)
    return out


def _window_any(
    mask: NDArray[np.bool_], step: int, rows: NDArray[np.int64], cols: NDArray[np.int64]
) -> NDArray[np.bool_]:
    if not mask.any():
        return np.zeros((len(rows), len(cols)), dtype=bool)
    grown = ndimage.maximum_filter(mask, size=2 * (step // 2) + 1, mode="constant")
    return grown[np.ix_(rows, cols)]


def _error(
    vertices: FloatArray,
    thinned: FloatArray,
    rows: NDArray[np.int64],
    cols: NDArray[np.int64],
    stop_above: float,
) -> float:
    """Largest vertical distance between the mesh of ``vertices`` and the thinned one.

    Both are linear between the places where their edges cross, so it is enough to look at the
    posts and where a thinned diagonal crosses an edge of the full mesh."""
    height, width = vertices.shape[:2]
    cell_row = np.clip(np.searchsorted(rows, np.arange(height), "right") - 1, 0, len(rows) - 2)
    cell_col = np.clip(np.searchsorted(cols, np.arange(width), "right") - 1, 0, len(cols) - 2)
    worst = 0.0
    step = max(1, _CHUNK // width)
    flat = thinned.reshape(-1, 3)
    for start in range(0, height, step):
        part = vertices[start : start + step]
        row = np.repeat(cell_row[start : start + step], width)
        col = np.tile(cell_col, len(part))
        x, y, z = part[..., 0].ravel(), part[..., 1].ravel(), part[..., 2].ravel()
        # a post on the outer edge may be beyond it by the bend of the edge (millimetres):
        # the plane of the nearest triangle is used there
        _, corners = _in_cell(thinned, row, col, x, y)
        at = _plane_z(flat[corners[:, 0]], flat[corners[:, 1]], flat[corners[:, 2]], x, y)
        worst = max(worst, float(np.abs(at - z).max()))
        if not worst <= stop_above:
            return worst
    return float(max(worst, _diagonal_error(vertices[..., 2], thinned[..., 2], rows, cols)))


def _diagonal_error(
    full_z: FloatArray, thin_z: FloatArray, rows: NDArray[np.int64], cols: NDArray[np.int64]
) -> float:
    """The largest difference along the thinned diagonals that do not run through posts: those
    of cells that are not square (in the last row or column)."""
    worst = 0.0
    tall, wide = np.diff(rows), np.diff(cols)
    for p in np.unique(tall).tolist():
        for q in np.unique(wide).tolist():
            if p == q:
                continue
            # where r = t p, c = t q or r - c are whole numbers
            t = np.unique(
                np.concatenate([np.arange(1, n) / n for n in (p, q, abs(p - q)) if n > 1] or [[]])
            )
            a, b = np.flatnonzero(tall == p), np.flatnonzero(wide == q)
            r, c = t * p, t * q
            i = np.minimum(r.astype(np.int64), p - 1)
            j = np.minimum(c.astype(np.int64), q - 1)
            fr, fc = r - i, c - j
            top, left = rows[a][:, None, None] + i, cols[b][None, :, None] + j
            nw, ne = full_z[top, left], full_z[top, left + 1]
            sw, se = full_z[top + 1, left], full_z[top + 1, left + 1]
            below = nw * (1 - fr) + sw * (fr - fc) + se * fc
            above = nw * (1 - fc) + se * fr + ne * (fc - fr)
            full = np.where(fr >= fc, below, above)
            start, end = thin_z[np.ix_(a, b)], thin_z[np.ix_(a + 1, b + 1)]
            thin = start[..., None] + t * (end - start)[..., None]
            worst = max(worst, float(np.abs(full - thin).max(initial=0.0)))
    return worst


def _choose_step(
    vertices: FloatArray, max_triangles: int, max_error_m: float | None
) -> tuple[int, float, NDArray[np.int64], NDArray[np.int64]]:
    """The thinning step, its error, and the rows and columns kept."""
    height, width = vertices.shape[:2]

    def kept(step: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        return _kept(height, step), _kept(width, step)

    def measure(step: int, stop_above: float) -> float:
        rows, cols = kept(step)
        return _error(vertices, _thinned(vertices, step, rows, cols), rows, cols, stop_above)

    def triangles(step: int) -> int:
        rows, cols = kept(step)
        return 2 * (len(rows) - 1) * (len(cols) - 1)

    step = 1
    while triangles(step) > max_triangles:  # ends: the longest step leaves two triangles
        step += 1
    error = 0.0
    if step > 1:
        error = measure(step, math.inf)
        if max_error_m is not None and not error <= max_error_m:
            raise TerrainError(
                "max_triangles",
                f"needs every {step}th post, which is {error:.3g} m off; max_error_m is "
                f"{max_error_m:g}: raise one of them or ask for a smaller area",
            )
    if max_error_m is not None:
        for longer in range(step + 1, min(MAX_THINNING_STEP, max(height, width) - 1) + 1):
            found = measure(longer, max_error_m)
            if not found <= max_error_m:
                break
            step, error = longer, found
    rows, cols = kept(step)
    return step, error, rows, cols


def mesh_spacing_m(surface: TerrainSurface) -> tuple[float, float]:
    """``(across, down)``: the distance between neighbouring posts of the mesh, metres, taken
    along its first row and column. Times ``subdivision``, that of the elevation posts."""
    v = surface.vertices_m
    rows, cols = int(v.shape[0]), int(v.shape[1])
    across = abs(float(v[0, -1, 0] - v[0, 0, 0])) / (cols - 1)
    down = abs(float(v[0, 0, 1] - v[-1, 0, 1])) / (rows - 1)
    return across, down
