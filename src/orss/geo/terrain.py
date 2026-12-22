"""The ground of a scene: a triangle mesh whose vertices are the posts of an elevation grid.

ADR-0003 section 3. The posts are transformed to the scene's local frame without resampling.
Each cell is split into two triangles along the diagonal from its north-west to its
south-east post, anticlockwise seen from above. Heights, normals, slopes and the filled mask
are all taken from those triangles, so that what is placed on the ground meets the ground that
is rendered. ``z`` is the height in the grid's vertical datum minus the *reference level*, the
height of the ground at the origin.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve

from orss.errors import InvalidGeoValueError, OutsideTerrainError, TerrainError
from orss.geo._values import FloatArray, broadcast, finite, scalar, wrap_longitude_deg
from orss.geo.elevation import ElevationGrid, GeographicBox, GridCrs
from orss.geo.frames import LocalFrame, from_utm, utm_projection

MAX_TRIANGLES = 4_000_000
"""Default limit of the mesh: about 0.8 GB at the renderer's 200 bytes a triangle
(``orss.render.renderer``), or 1415 posts square."""

MAX_POSTS = 25_000_000
"""Most posts a surface is built from, before thinning (5000 square, 150 km at 30 m): each
takes about 100 bytes while the mesh is built and checked."""

MAX_THINNING_STEP = 64
MAX_SHADOW_MARGIN_M = 5000.0
SKIRT_FACTOR = 10.0

#: how far outside a triangle, in barycentric units, a point may be and still be on it:
#: rounding only (0.3 micrometres on a 30 m cell)
_EDGE = 1e-8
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

    @property
    def triangle_count(self) -> int:
        """Triangles of the mesh, without the skirt."""
        rows, cols = self.filled.shape
        return int(2 * (rows - 1) * (cols - 1))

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

    def height(self, x_m: ArrayLike, y_m: ArrayLike) -> FloatArray:
        """z of the ground at ``(x_m, y_m)``, metres, linear on each triangle.

        Raises:
            OutsideTerrainError: a point that is not on the mesh.
            InvalidGeoValueError: a non-finite argument.
        """
        x, y = _points(x_m, y_m)
        return self._locate(x, y)[0].reshape(x.shape)[()]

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

    def skirt(self, factor: float = SKIRT_FACTOR) -> tuple[FloatArray, NDArray[np.int64]]:
        """A ring around the mesh that carries its edge heights outwards (ADR-0003, 3).

        Each boundary vertex is repeated ``factor`` times as far, horizontally, from the
        middle of the mesh, at the same height. It is not ground: :meth:`height` refuses it.

        Args:
            factor: > 1.

        Returns:
            ``(vertices_m, triangles)``: ``(2 n, 3)`` positions, the first ``n`` being the
            boundary vertices of the mesh exactly, and ``(2 n, 3)`` indices into them,
            anticlockwise from above.
        """
        factor = scalar("factor", factor, 1.001, 1000.0)
        v = self.vertices_m
        # anticlockwise from above: down the west side, east, up the east side, west
        ring = np.concatenate([v[:-1, 0], v[-1, :-1], v[:0:-1, -1], v[0, :0:-1]])
        middle = 0.25 * (v[0, 0, :2] + v[0, -1, :2] + v[-1, 0, :2] + v[-1, -1, :2])
        outer = ring.copy()
        outer[:, :2] = middle + factor * (ring[:, :2] - middle)
        n = len(ring)
        a = np.arange(n, dtype=np.int64)
        b = np.roll(a, -1)
        triangles = np.concatenate(
            [np.stack([a, a + n, b + n], axis=1), np.stack([a, b + n, b], axis=1)]
        )
        return np.concatenate([ring, outer]), triangles

    def _locate(
        self, x: FloatArray, y: FloatArray
    ) -> tuple[FloatArray, FloatArray, NDArray[np.bool_]]:
        """Height, normal and filled flag of flat arrays of points."""
        x, y = x.ravel(), y.ravel()
        height = np.empty(x.size)
        normal = np.empty((x.size, 3))
        filled = np.empty(x.size, dtype=bool)
        rows, cols = self.filled.shape
        for part in _chunks(x.size):
            px, py = x[part], y[part]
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
            if bad.size:
                first = bad[0]
                raise OutsideTerrainError(
                    "x_m", f"({px[first]:.3f}, {py[first]:.3f}) is not on the terrain"
                )
            flat = self.vertices_m.reshape(-1, 3)
            p0, p1, p2 = flat[corners[:, 0]], flat[corners[:, 1]], flat[corners[:, 2]]
            height[part] = _plane_z(p0, p1, p2, px, py)
            cross = np.cross(p1 - p0, p2 - p0)
            normal[part] = cross / np.linalg.norm(cross, axis=1, keepdims=True)
            filled[part] = self.filled.ravel()[corners].any(axis=1)
        return height, normal, filled

    def _grid_coordinates(self, x: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray]:
        latitude, longitude = self.frame.from_local(x, y)
        if self.crs.zone is None:
            middle = 0.5 * (self.column_x[0] + self.column_x[-1])
            return longitude + 360.0 * np.round((middle - longitude) / 360.0), latitude
        return utm_projection(self.crs.zone, south=self.crs.south).forward(latitude, longitude)


def shadow_margin_m(relief_m: float, sun_elevation_deg: float) -> float:
    """How far beyond the image terrain must reach for its shadows:
    ``min(relief / tan(sun elevation), 5000 m)``.

    Args:
        relief_m: highest minus lowest ground, metres, >= 0.
        sun_elevation_deg: in [-90, 90]; at or below the horizon the margin is the limit.
    """
    relief = scalar("relief_m", relief_m, 0.0, 1e5)
    elevation = scalar("sun_elevation_deg", sun_elevation_deg, -90.0, 90.0)
    if elevation <= 0.0:
        return MAX_SHADOW_MARGIN_M if relief > 0.0 else 0.0
    return min(relief / math.tan(math.radians(elevation)), MAX_SHADOW_MARGIN_M)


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
            included (see :func:`shadow_margin_m`); ``None`` keeps the whole grid.
        fill_holes_m: fill holes of missing posts up to this width, metres; ``None`` refuses
            any missing post in the area. The width of a hole is twice the greatest distance
            from one of its posts to the nearest known post, less one post spacing. Filled
            heights solve Laplace's equation from the surrounding posts, which reproduces a
            plane exactly. A hole at the edge of the grid is never filled.
        max_triangles: the mesh is thinned until it has no more (see :class:`Thinning`).
        max_error_m: also thin as far as this vertical error allows; the bound is checked at
            every original post. Thinned heights are means over a window centred on each kept
            post, shrunk symmetrically at the edges, so a plane stays itself.

    Raises:
        TerrainError: the grid does not cover the area or the origin, missing posts, too
            many posts, or ``max_triangles`` cannot be met within ``max_error_m``.
        InvalidGeoValueError: a bad argument.
    """
    if isinstance(max_triangles, bool) or max_triangles < 2:
        raise InvalidGeoValueError("max_triangles", "must be an integer of at least 2")
    if max_error_m is not None:
        max_error_m = scalar("max_error_m", max_error_m, 0.0, 1e4)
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
        raise TerrainError("extent_m", "the terrain does not cover the scene origin") from exc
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
        # a thousandth of a cell of slack: far above the bend of an edge
        if values.min() < -1e-3 or values.max() > size - 1 + 1e-3:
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
    missing = np.isnan(window)
    if not missing.any():
        return window.astype(np.float64), np.zeros(window.shape, dtype=bool)
    told = f"{int(missing.sum())} of {missing.size} posts in the area ({missing.mean():.2%})"
    if fill_holes_m is None:
        raise TerrainError(
            "fill_holes_m",
            f"is not set and {told} are missing: set it to the widest hole to fill, or use a "
            "complete elevation file",
        )
    limit = scalar("fill_holes_m", fill_holes_m, 0.0, 1e5)
    row_m, col_m = _spacing_m(grid, frame, rows, cols)
    # look far enough around the window to see the whole of any hole narrow enough to fill
    pad = math.ceil(min(limit / min(row_m, col_m), float(max(grid.elevation_m.shape)))) + 2
    top, left = max(rows.start - pad, 0), max(cols.start - pad, 0)
    around = np.array(
        grid.elevation_m[top : rows.stop + pad, left : cols.stop + pad], dtype=np.float64
    )
    holes = np.isnan(around)
    labels, _ = ndimage.label(holes, structure=np.ones((3, 3)))
    inside = (slice(rows.start - top, rows.stop - top), slice(cols.start - left, cols.stop - left))
    wanted = np.unique(labels[inside][holes[inside]])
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
        )
    unknown = np.isin(labels, wanted)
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
    values[row, col] = np.atleast_1d(spsolve(matrix, right_hand))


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
    """Largest vertical distance from a post of ``vertices`` to the thinned mesh."""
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
        if worst > stop_above:
            break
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
        if max_error_m is not None and error > max_error_m:
            raise TerrainError(
                "max_triangles",
                f"needs every {step}th post, which is {error:.3g} m off; max_error_m is "
                f"{max_error_m:g}: raise one of them or ask for a smaller area",
            )
    if max_error_m is not None:
        for longer in range(step + 1, min(MAX_THINNING_STEP, max(height, width) - 1) + 1):
            found = measure(longer, max_error_m)
            if found > max_error_m:
                break
            step, error = longer, found
    rows, cols = kept(step)
    return step, error, rows, cols
