"""orss.geo terrain surfaces (WP-2.9b-3). Each test names the acceptance criterion it serves.

Oracles are written here: a search of every triangle with barycentric interpolation, the
convergence and point scale of the transverse Mercator from their closed forms, the radii of
curvature of the WGS 84 ellipsoid, and the gradient of an analytic hill.
"""

import sys
import time
import tracemalloc

import numpy as np
import pytest

from orss.errors import InvalidGeoValueError, OutsideTerrainError, TerrainError
from orss.geo import (
    ElevationGrid,
    GridCrs,
    LocalFrame,
    TerrainSurface,
    build_terrain,
    from_utm,
    geographic_box,
    shadow_margin_m,
    to_utm,
)

A_M, F = 6378137.0, 1.0 / 298.257223563
E2 = F * (2.0 - F)
GEOGRAPHIC = GridCrs(4326, "WGS 84")


def grid_of(
    elevation: np.ndarray,
    x_first: float,
    y_first: float,
    x_step: float,
    y_step: float,
    crs: GridCrs = GEOGRAPHIC,
) -> ElevationGrid:
    return ElevationGrid(
        elevation_m=np.asarray(elevation, dtype=np.float64),
        x_first=x_first,
        y_first=y_first,
        x_step=x_step,
        y_step=y_step,
        crs=crs,
        registration="point",
        vertical_datum="EGM2008",
        vertical_datum_from_file=True,
        sha256="0" * 64,
        window=(0, 0),
    )


def centred_geographic(
    frame: LocalFrame,
    rows: int,
    cols: int,
    x_step: float,
    y_step: float,
    z: np.ndarray | None = None,
) -> ElevationGrid:
    """A geographic grid centred on the frame's origin."""
    x_first = frame.origin_longitude_deg - x_step * (cols - 1) / 2
    y_first = frame.origin_latitude_deg + y_step * (rows - 1) / 2
    elevation = np.zeros((rows, cols)) if z is None else z
    return grid_of(elevation, x_first, y_first, x_step, y_step)


def rough(rows: int, cols: int, seed: int, height_m: float = 20.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:rows, 0:cols]
    hills = height_m * np.sin(x / 5.0) * np.cos(y / 7.0)
    return 400.0 + hills + rng.uniform(-2.0, 2.0, (rows, cols))


def brute(vertices: np.ndarray, triangles: np.ndarray, x: float, y: float) -> tuple[float, float]:
    """Search every triangle: the z on the one that holds (x, y) best, and that triangle's
    smallest barycentric coordinate (negative if the point is outside it)."""
    p0, p1, p2 = (vertices[triangles[:, k]] for k in range(3))
    ux, uy = p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1]
    vx, vy = p2[:, 0] - p0[:, 0], p2[:, 1] - p0[:, 1]
    det = ux * vy - uy * vx
    w1 = ((x - p0[:, 0]) * vy - (y - p0[:, 1]) * vx) / det
    w2 = (ux * (y - p0[:, 1]) - uy * (x - p0[:, 0])) / det
    w0 = 1.0 - w1 - w2
    worst = np.minimum(np.minimum(w0, w1), w2)
    best = int(np.argmax(worst))
    z = w0[best] * p0[best, 2] + w1[best] * p1[best, 2] + w2[best] * p2[best, 2]
    return float(z), float(worst[best])


def rough_surface(**options: object) -> TerrainSurface:
    """25 by 31 posts of a geographic grid at 57 N."""
    frame = LocalFrame(57.3, -6.4)
    grid = centred_geographic(frame, 25, 31, 6e-4, 3e-4, rough(25, 31, 1))
    return build_terrain(grid, frame, **options)  # type: ignore[arg-type]


# -- criterion 1: queries agree with the triangles ----------------------------------------


@pytest.mark.parametrize("where", ["inside", "edges", "posts", "boundary"])
def test_criterion_1_height_and_normal_are_those_of_the_triangles(where: str) -> None:
    """Points made as barycentric combinations of the mesh's own vertices; 1e-9 m is
    rounding at these coordinates."""
    surface = rough_surface()
    vertices, triangles = surface.vertices(), surface.triangles()
    rng = np.random.default_rng(2)
    chosen = vertices[triangles[rng.integers(0, len(triangles), 400)]]
    weights = rng.dirichlet((1.0, 1.0, 1.0), 400)
    if where == "edges":
        weights[:, 2] = 0.0
        weights /= weights.sum(axis=1, keepdims=True)
    points = np.einsum("ij,ijk->ik", weights, chosen)
    if where == "posts":
        points = vertices
    if where == "boundary":
        v = surface.vertices_m
        sides = [(v[0, :-1], v[0, 1:]), (v[-1, :-1], v[-1, 1:])]
        sides += [(v[:-1, 0], v[1:, 0]), (v[:-1, -1], v[1:, -1])]
        parts = []
        for start, end in sides:
            i = rng.integers(0, len(start), 200)
            t = rng.uniform(0, 1, (200, 1))
            parts.append(start[i] + t * (end[i] - start[i]))
        points = np.concatenate(parts)
    heights = surface.height(points[:, 0], points[:, 1])
    np.testing.assert_allclose(heights, points[:, 2], rtol=0, atol=1e-9)
    normals = surface.normal(points[:, 0], points[:, 1])
    p0, p1, p2 = (vertices[triangles[:, k]] for k in range(3))
    faces = np.cross(p1 - p0, p2 - p0)
    faces /= np.linalg.norm(faces, axis=1, keepdims=True)
    assert (faces[:, 2] > 0.5).all()  # anticlockwise from above
    for point, height, normal in zip(points[::7], heights[::7], normals[::7], strict=True):
        z, _ = brute(vertices, triangles, point[0], point[1])
        assert height == pytest.approx(z, abs=1e-9)
        # the normal of a triangle that holds the point
        match = np.flatnonzero(np.linalg.norm(faces - normal, axis=1) < 1e-9)
        assert match.size
        _, inside = brute(vertices, triangles[match], point[0], point[1])
        assert inside > -1e-8


@pytest.mark.parametrize("side", ["west", "east", "north", "south"])
def test_criterion_1_outside_is_refused(side: str) -> None:
    surface = rough_surface()
    v = surface.vertices_m
    posts, dx, dy = {
        "west": (v[:, 0], -1, 0),
        "east": (v[:, -1], 1, 0),
        "north": (v[0], 0, 1),
        "south": (v[-1], 0, -1),
    }[side]
    for post in posts[[0, len(posts) // 2, -1]]:
        for distance in (0.05, 5.0, 3000.0):
            with pytest.raises(OutsideTerrainError):
                surface.height(post[0] + dx * distance, post[1] + dy * distance)
    with pytest.raises(OutsideTerrainError):
        surface.normal([0.0, 1e5], [0.0, 0.0])
    with pytest.raises(InvalidGeoValueError):
        surface.height(np.nan, 0.0)


def test_criterion_1_shapes_and_reference_level() -> None:
    surface = rough_surface()
    assert surface.height(0.0, 0.0) == pytest.approx(0.0, abs=1e-9)
    assert np.ndim(surface.height(0.0, 0.0)) == 0
    assert surface.height(np.zeros((2, 3)), 0.0).shape == (2, 3)
    assert surface.normal(np.zeros((2, 3)), 0.0).shape == (2, 3, 3)
    assert surface.vertical_datum == "EGM2008"
    # the origin is the middle post: its elevation is the reference level
    assert surface.reference_m == pytest.approx(rough(25, 31, 1)[12, 15], abs=1e-6)


# -- criterion 2: a tilted plane on geographic and projected grids ------------------------


def radii(latitude_deg: float) -> tuple[float, float]:
    """Meridian and prime-vertical radii of curvature of WGS 84, metres."""
    w = 1.0 - E2 * np.sin(np.radians(latitude_deg)) ** 2
    return A_M * (1 - E2) / w**1.5, A_M / np.sqrt(w)


def test_criterion_2_plane_on_a_geographic_grid() -> None:
    """z linear in longitude and latitude is, to first order, the plane
    ``z = gx x + gy y`` with x = N cos(phi) dlon and y = M dlat. The neglected terms are
    second order: horizontally at most d^2 tan(phi) / N = 250^2 * 1.73 / 6.39e6 = 17 mm here,
    times a slope of 0.3, so 6 mm of height. Posts are 15.5 m apart east and 31 m north."""
    latitude, longitude = 60.0, 11.9
    frame = LocalFrame(latitude, longitude)
    step = 1.0 / 3600.0
    m, n = radii(latitude)
    per_x = n * np.cos(np.radians(latitude)) * np.radians(1.0)  # metres per degree east
    per_y = m * np.radians(1.0)
    gx, gy = 0.2, -0.22
    rows, cols = 17, 33
    col, row = np.meshgrid(np.arange(cols), np.arange(rows))
    d_lon, d_lat = (col - (cols - 1) / 2) * step, ((rows - 1) / 2 - row) * step
    elevation = 120.0 + gx * per_x * d_lon + gy * per_y * d_lat
    surface = build_terrain(centred_geographic(frame, rows, cols, step, step, elevation), frame)
    assert per_x * step == pytest.approx(15.5, abs=0.1)
    assert np.abs(surface.vertices_m[..., 0]).max() == pytest.approx(248.0, abs=1.0)
    qx, qy = np.random.default_rng(3).uniform(-240, 240, (2, 500))
    np.testing.assert_allclose(surface.height(qx, qy), gx * qx + gy * qy, rtol=0, atol=6e-3)


def test_criterion_2_plane_on_a_utm_grid_with_convergence() -> None:
    """A site 2.9 degrees east of its zone's meridian at 60 N. Around it UTM is, to first
    order, the local frame scaled by the point scale k and turned by the convergence
    gamma = atan(tan(dlon) sin(phi)), k = 0.9996 (1 + (dlon cos(phi))^2 / 2) (closed forms of
    the sphere; on the ellipsoid gamma is good to 3e-5 rad and k to 2e-6). So a plane in
    easting and northing is the same plane turned and scaled. Over 400 m the neglected
    errors are at most 400 m * 3e-5 * 0.25 = 3 mm of height."""
    latitude, longitude = 60.0, 9.0 + 2.9  # zone 32, meridian 9 E
    easting0, northing0, zone, south = to_utm(latitude, longitude)
    assert (zone, south) == (32, False)
    d_lon = np.radians(2.9)
    gamma = np.arctan(np.tan(d_lon) * np.sin(np.radians(latitude)))
    k = 0.9996 * (1 + (d_lon * np.cos(np.radians(latitude))) ** 2 / 2)
    assert np.degrees(gamma) == pytest.approx(2.5, abs=0.05)
    x_step, y_step, rows, cols = 20.0, 35.0, 25, 45  # unequal spacing
    col, row = np.meshgrid(np.arange(cols), np.arange(rows))
    east = (col - (cols - 1) / 2) * x_step
    north = ((rows - 1) / 2 - row) * y_step
    ge, gn = 0.2, -0.15
    grid = grid_of(
        300.0 + ge * east + gn * north,
        float(easting0) + east[0, 0],
        float(northing0) + north[0, 0],
        x_step,
        y_step,
        GridCrs(32632, "WGS 84", 32, False),
    )
    surface = build_terrain(grid, LocalFrame(latitude, longitude))
    qx, qy = np.random.default_rng(4).uniform(-280, 280, (2, 500))
    # true north bears gamma anticlockwise of UTM grid north, so a local (true east, true
    # north) point has UTM offsets k R(gamma) (x, y)
    e = k * (qx * np.cos(gamma) - qy * np.sin(gamma))
    n = k * (qx * np.sin(gamma) + qy * np.cos(gamma))
    heights = surface.height(qx, qy)
    np.testing.assert_allclose(heights, ge * e + gn * n, rtol=0, atol=3e-3)
    # the test could tell: without the convergence the plane is metres off
    assert np.abs(heights - (ge * qx + gn * qy)).max() > 1.0


def test_criterion_2_the_antimeridian() -> None:
    frame = LocalFrame(10.0, 180.0)
    grid = grid_of(rough(21, 21, 5), 179.99, 10.01, 0.001, 0.001)
    surface = build_terrain(grid, frame, extent_m=(-500.0, -500.0, 500.0, 500.0))
    assert surface.height([-500.0, 500.0], [-500.0, 500.0]).shape == (2,)
    box = geographic_box(frame, -500.0, -500.0, 500.0, 500.0)
    assert box.west_deg > 179.0
    assert box.east_deg < -179.0


# -- criterion 3: slope and aspect --------------------------------------------------------

HILL_M, SIGMA_M = 80.0, 250.0


def hill_errors(spacing_m: float) -> tuple[float, float, float]:
    """Largest slope (rad), aspect (rad) and normal errors of a Gaussian hill sampled at
    ``spacing_m``, at points away from the posts, against the analytic gradient."""
    frame = LocalFrame(46.5, 8.1)
    easting0, northing0, zone, _ = to_utm(46.5, 8.1)
    half = 700.0
    count = round(2 * half / spacing_m) + 1
    offsets = -half + spacing_m * np.arange(count)
    ee, nn = np.meshgrid(float(easting0) + offsets, float(northing0) + offsets[::-1])
    latitude, longitude = from_utm(ee, nn, zone=zone, south=False)
    x, y = frame.to_local(latitude, longitude)
    z = HILL_M * np.exp(-((x - 60) ** 2 + (y + 40) ** 2) / (2 * SIGMA_M**2))
    crs = GridCrs(32600 + zone, "WGS 84", zone, False)
    surface = build_terrain(grid_of(z, ee[0, 0], nn[0, 0], spacing_m, spacing_m, crs), frame)
    qx, qy = np.random.default_rng(6).uniform(-500, 500, (2, 4000))
    value = HILL_M * np.exp(-((qx - 60) ** 2 + (qy + 40) ** 2) / (2 * SIGMA_M**2))
    gx, gy = -value * (qx - 60) / SIGMA_M**2, -value * (qy + 40) / SIGMA_M**2
    slope, aspect = surface.slope_aspect(qx, qy)
    steep = np.hypot(gx, gy) > 0.05
    truth = np.degrees(np.arctan2(-gx, -gy)) % 360  # downhill, clockwise from +y
    turn = (aspect - truth + 180) % 360 - 180
    normal = surface.normal(qx, qy)
    analytic = np.stack([-gx, -gy, np.ones_like(gx)], axis=1)
    analytic /= np.linalg.norm(analytic, axis=1, keepdims=True)
    return (
        float(np.abs(np.radians(slope) - np.arctan(np.hypot(gx, gy))).max()),
        float(np.abs(np.radians(turn[steep])).max()),
        float(np.linalg.norm(normal - analytic, axis=1).max()),
    )


def test_criterion_3_slope_and_aspect_converge_at_first_order() -> None:
    """A facet's gradient is within sqrt(2) x spacing x largest curvature (H / sigma^2) of
    the true one anywhere on it, and halving the spacing halves the error: a ratio of at
    least 1.8 leaves room for the second-order part."""
    errors = {h: hill_errors(h) for h in (40.0, 20.0, 10.0)}
    curvature = HILL_M / SIGMA_M**2
    for spacing, (slope, aspect, normal) in errors.items():
        bound = np.sqrt(2) * spacing * curvature
        assert normal < bound
        assert slope < bound
        assert aspect < bound / 0.05  # a gradient error turns a slope of 0.05 by that much
    for coarse, fine in ((40.0, 20.0), (20.0, 10.0)):
        for k in range(3):
            assert errors[coarse][k] / errors[fine][k] > 1.8


def test_criterion_3_level_ground_has_no_aspect() -> None:
    frame = LocalFrame(0.0, 0.0)
    surface = build_terrain(centred_geographic(frame, 3, 3, 1e-3, 1e-3), frame)
    slope, aspect = surface.slope_aspect(1.0, 1.0)
    assert slope == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(aspect)


# -- criterion 4: thinning ----------------------------------------------------------------


def largest_error(surface: TerrainSurface, full: TerrainSurface) -> float:
    """By searching every triangle of the thinned mesh for every original post."""
    vertices, triangles = surface.vertices(), surface.triangles()
    offset = full.reference_m - surface.reference_m
    return max(
        abs(brute(vertices, triangles, x, y)[0] - (z + offset)) for x, y, z in full.vertices()
    )


def check_mesh(surface: TerrainSurface) -> None:
    """No crack, flipped or degenerate triangle: every triangle turns the same way with a
    fair area, every inner edge is shared by two in opposite directions, the outline is one
    loop and every vertex is used."""
    v, t = surface.vertices(), surface.triangles()
    a, b, c = v[t[:, 0], :2], v[t[:, 1], :2], v[t[:, 2], :2]
    area = 0.5 * ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    assert area.min() > 0.01 * np.median(area)
    edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    seen = {(int(i), int(j)) for i, j in edges}
    assert len(seen) == len(edges)
    outline = [(i, j) for i, j in seen if (j, i) not in seen]
    rows, cols = surface.filled.shape
    assert len(outline) == 2 * (rows - 1) + 2 * (cols - 1)
    following = dict(outline)
    node, steps = following[outline[0][0]], 1
    while node != outline[0][0]:
        node, steps = following[node], steps + 1
    assert steps == len(outline)
    assert len(np.unique(t)) == len(v) == rows * cols


@pytest.mark.parametrize(("seed", "bound"), [(7, 0.0), (7, 3.5), (8, 6.0), (9, 25.0), (10, 100.0)])
def test_criterion_4_thinning_stays_within_the_bound(seed: int, bound: float) -> None:
    frame = LocalFrame(57.3, -6.4)
    grid = centred_geographic(frame, 34, 41, 6e-4, 3e-4, rough(34, 41, seed, 6.0))
    full = build_terrain(grid, frame)
    surface = build_terrain(grid, frame, max_error_m=bound)
    found = largest_error(surface, full)
    assert found <= bound + 1e-9
    # posts on the outline may lie millimetres beyond the thinned edge
    assert surface.thinning.max_error_m == pytest.approx(found, abs=2e-3)
    assert surface.thinning.posts == (34, 41)
    assert (surface.thinning.step == 1) == (bound == 0.0)
    if bound >= 25.0:
        assert surface.thinning.step >= 8
        assert surface.triangle_count < full.triangle_count / 30
    check_mesh(surface)


def test_criterion_4_the_same_input_gives_the_same_mesh() -> None:
    one, two = (rough_surface(max_error_m=8.0) for _ in range(2))
    assert one.thinning == two.thinning
    np.testing.assert_array_equal(one.vertices_m, two.vertices_m)


def test_criterion_4_triangle_limit_and_conflicting_limits() -> None:
    surface = rough_surface(max_triangles=200)
    assert surface.triangle_count <= 200
    assert surface.thinning.step > 1
    check_mesh(surface)
    assert surface.thinning.max_error_m > 1.0
    with pytest.raises(TerrainError, match=r"max_error_m is 0\.5"):
        rough_surface(max_triangles=200, max_error_m=0.5)
    assert rough_surface(max_triangles=2).triangle_count == 2


def test_criterion_4_thinning_keeps_planes_and_the_outline() -> None:
    frame = LocalFrame(10.0, 20.0)
    col, row = np.meshgrid(np.arange(38), np.arange(23))
    grid = centred_geographic(frame, 23, 38, 1e-4, 1e-4, 50 + 0.7 * col - 1.3 * row)
    full = build_terrain(grid, frame)
    surface = build_terrain(grid, frame, max_triangles=100)
    assert surface.thinning.max_error_m < 1e-3
    for corner in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        np.testing.assert_allclose(
            surface.vertices_m[corner], full.vertices_m[corner], rtol=0, atol=1e-3
        )


# -- criterion 5: missing posts -----------------------------------------------------------


def plane_with_holes(holes: list[tuple[slice, slice]]) -> tuple[ElevationGrid, LocalFrame]:
    """A plane in UTM, 10 m east and 30 m north between posts."""
    frame = LocalFrame(45.0, 9.0)  # on the meridian of zone 32
    easting, northing, _, _ = to_utm(45.0, 9.0)
    col, row = np.meshgrid(np.arange(21), np.arange(15))
    z = 100.0 + 0.5 * col - 2.0 * row
    for hole in holes:
        z[hole] = np.nan
    crs = GridCrs(32632, "WGS 84", 32, False)
    grid = grid_of(z, float(easting) - 100.0, float(northing) + 210.0, 10.0, 30.0, crs)
    return grid, frame


def test_criterion_5_missing_posts_are_refused_with_count_and_share() -> None:
    grid, frame = plane_with_holes([(slice(3, 5), slice(4, 7))])
    with pytest.raises(TerrainError, match=r"6 of 315 posts in the area \(1.90%\) are missing"):
        build_terrain(grid, frame)


def test_criterion_5_filling_reproduces_a_plane_and_records_what_was_filled() -> None:
    holes = [(slice(3, 5), slice(4, 7)), (slice(9, 10), slice(15, 16))]
    grid, frame = plane_with_holes(holes)
    truth, _ = plane_with_holes([])
    surface = build_terrain(grid, frame, fill_holes_m=60.0)
    expected = build_terrain(truth, frame)
    np.testing.assert_allclose(surface.vertices_m, expected.vertices_m, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(surface.filled, np.isnan(grid.elevation_m))
    assert surface.filled_posts == 7
    assert not expected.filled.any()
    x, y = surface.vertices_m[9, 15, :2]
    assert surface.is_filled(x + 1.0, y + 1.0)
    x, y = surface.vertices_m[12, 2, :2]
    assert not surface.is_filled(x + 1.0, y + 1.0)


@pytest.mark.parametrize(
    ("hole", "width_m"),
    [
        ((slice(7, 8), slice(5, 6)), 10.0),  # one post: 2 x 10 - 10
        ((slice(2, 12), slice(5, 6)), 10.0),  # a long thin line is narrow
        ((slice(5, 8), slice(4, 13)), 90.0),  # nine columns by three rows: 2 x 50 - 10
    ],
)
def test_criterion_5_the_width_limit(hole: tuple[slice, slice], width_m: float) -> None:
    grid, frame = plane_with_holes([hole])
    build_terrain(grid, frame, fill_holes_m=width_m)
    with pytest.raises(TerrainError, match="wider or"):
        build_terrain(grid, frame, fill_holes_m=width_m - 9.0)


def test_criterion_5_holes_at_the_edge_and_outside_the_area() -> None:
    grid, frame = plane_with_holes([(slice(0, 2), slice(0, 2))])
    with pytest.raises(TerrainError, match="reach the edge"):
        build_terrain(grid, frame, fill_holes_m=1e4)
    # a hole outside the area asked for does not matter
    surface = build_terrain(grid, frame, extent_m=(-20.0, -50.0, 60.0, 50.0))
    assert not surface.filled.any()
    # a hole that straddles the area is filled whole, from beyond it
    grid, frame = plane_with_holes([(slice(6, 9), slice(10, 16))])
    truth, _ = plane_with_holes([])
    extent = (-60.0, -40.0, 25.0, 40.0)
    surface = build_terrain(grid, frame, extent_m=extent, fill_holes_m=100.0)
    expected = build_terrain(truth, frame, extent_m=extent)
    assert surface.filled.any()
    np.testing.assert_allclose(surface.vertices_m, expected.vertices_m, rtol=0, atol=1e-9)


def test_criterion_5_thinning_keeps_the_mark() -> None:
    grid, frame = plane_with_holes([(slice(7, 8), slice(5, 6))])
    surface = build_terrain(grid, frame, fill_holes_m=30.0, max_triangles=150)
    assert surface.thinning.step > 1
    assert surface.filled.any()
    assert not surface.filled.all()
    assert surface.filled_posts == 1


# -- cropping, the skirt and refusals -----------------------------------------------------


def test_crop_covers_the_extent_with_the_margin() -> None:
    frame = LocalFrame(57.3, -6.4)
    grid = centred_geographic(frame, 101, 101, 6e-4, 3e-4, rough(101, 101, 11))
    extent = (-200.0, -100.0, 300.0, 150.0)
    surface = build_terrain(grid, frame, extent_m=extent)
    full = build_terrain(grid, frame)
    x, y = np.meshgrid(np.linspace(-200, 300, 80), np.linspace(-100, 150, 60))
    np.testing.assert_allclose(surface.height(x, y), full.height(x, y), rtol=0, atol=1e-6)
    v = surface.vertices_m
    assert v[..., 0].min() > -240.0
    assert v[..., 0].max() < 340.0
    assert v[..., 1].min() > -140.0
    assert v[..., 1].max() < 190.0
    with pytest.raises(TerrainError, match="not covered"):
        build_terrain(grid, frame, extent_m=(-5000.0, -100.0, 100.0, 100.0))
    with pytest.raises(TerrainError, match="origin"):
        build_terrain(grid, frame, extent_m=(100.0, 100.0, 200.0, 200.0))


def test_shadow_margin() -> None:
    """relief / tan(elevation): 100 m at 45 degrees is 100 m; capped at 5 km."""
    assert shadow_margin_m(100.0, 45.0) == pytest.approx(100.0, rel=1e-12, abs=0)
    assert shadow_margin_m(100.0, 1.0) == 5000.0
    assert shadow_margin_m(100.0, -3.0) == 5000.0
    assert shadow_margin_m(0.0, 0.0) == 0.0


def test_skirt_carries_the_edge_out_without_a_gap() -> None:
    surface = rough_surface()
    vertices, triangles = surface.skirt()
    n = len(vertices) // 2
    rows, cols = surface.filled.shape
    assert n == 2 * (rows - 1) + 2 * (cols - 1) == len(triangles) // 2
    mesh = surface.vertices()
    assert all((mesh == v).all(axis=1).any() for v in vertices[:n])
    np.testing.assert_array_equal(vertices[n:, 2], vertices[:n, 2])
    a, b, c = (vertices[triangles[:, k], :2] for k in range(3))
    area = 0.5 * ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    assert (area > 0).all()
    # the ring fills exactly what lies between the mesh and ten times its outline
    x, y = vertices[:n, 0], vertices[:n, 1]
    outline = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    assert outline > 0
    assert area.sum() == pytest.approx(99.0 * outline, rel=1e-9, abs=0)
    with pytest.raises(InvalidGeoValueError):
        surface.skirt(1.0)


@pytest.mark.parametrize(
    "options",
    [
        {"max_triangles": 1},
        {"max_triangles": True},
        {"max_error_m": -1.0},
        {"extent_m": (1.0, 0.0, 0.0, 1.0)},
    ],
)
def test_bad_arguments(options: dict[str, object]) -> None:
    with pytest.raises(InvalidGeoValueError):
        rough_surface(**options)


def test_too_small_and_too_large(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = LocalFrame(0.0, 0.0)
    with pytest.raises(TerrainError, match="two posts"):
        build_terrain(centred_geographic(frame, 1, 5, 1e-3, 1e-3), frame)
    monkeypatch.setattr("orss.geo.terrain.MAX_POSTS", 8)
    with pytest.raises(TerrainError, match="limit is 8"):
        build_terrain(centred_geographic(frame, 3, 3, 1e-3, 1e-3), frame)


# -- criterion 6: memory and time ---------------------------------------------------------


def cost(side: int) -> tuple[TerrainSurface, float, float]:
    """The surface, seconds to build it, and peak traced bytes (measured on a second build)."""
    frame = LocalFrame(57.3, -6.4)
    y, x = np.mgrid[0:side, 0:side]
    z = 300.0 + 40.0 * np.sin(x / 40.0) * np.cos(y / 60.0)
    del x, y
    grid = centred_geographic(frame, side, side, 6e-2 / side, 3e-2 / side, z)
    start = time.perf_counter()
    surface = build_terrain(grid, frame)
    seconds = time.perf_counter() - start
    tracemalloc.start()
    try:
        build_terrain(grid, frame)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return surface, seconds, peak


def test_criterion_6_memory_per_post() -> None:
    """A small case of the guard below: under 200 bytes a post above 100 MB of working
    chunks."""
    _, _, peak = cost(300)
    assert peak < 200 * 300**2 + 100 * 2**20


@pytest.mark.exhaustive
def test_criterion_6_two_thousand_square() -> None:
    """4 million posts: thinned to every second one by the default limit of triangles, within
    900 MB and a minute."""
    surface, seconds, peak = cost(2000)
    sys.stdout.write(f"{seconds:.1f} s, {peak / 2**20:.0f} MB, {surface.thinning}\n")
    assert surface.thinning.step == 2
    assert surface.triangle_count <= 4_000_000
    assert peak < 900 * 2**20
    assert seconds < 60.0
