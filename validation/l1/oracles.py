"""Expected transfer images for scenes simple enough to solve without a renderer.

Every solver works the same way: cut the image into convex pieces on each of which one flat
surface is visible under one lighting condition, then average the closed-form surface value
over each pixel. Areas are exact (polygon clipping); values that vary over a surface are
integrated by Gauss quadrature on the clipped pieces.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from orss.scene.spec import Box, ConstantSpectrum, Plane, SceneSpec, SunAngles, TabulatedSpectrum
from validation.l1.geometry import (
    Z_UP,
    Face,
    FloatArray,
    View,
    clip_halfspace,
    convex_hull,
    direction,
    intersect,
    object_faces,
    polygon_area,
    subtract_all,
)
from validation.l1.radiometry import (
    ISOTROPIC,
    SkyShape,
    cos_incidence,
    form_factor,
    open_sky,
    polygon_quadrature,
    sky_behind_polygon,
)


@dataclass(frozen=True)
class Oracle:
    """Expected per-pixel transfer.

    Attributes:
        wavelength_nm: ``(bands,)``.
        k_dir_per_sr: ``(rows, columns, bands)``, sr^-1: radiance per unit irradiance on a
            plane normal to the beam.
        k_sky: ``(bases, rows, columns, bands)``, dimensionless: radiance per unit radiance of
            each sky basis, basis 0 isotropic.
        k_dir_bound_per_sr, k_sky_bound: largest error of the expected values themselves.
        edge_bound: largest error of the area fractions in ``abundance`` and
            ``shadow_fraction``.
        mask: pixels the oracle makes a statement about.
        abundance: fraction of each pixel covered by each material, where the solver knows it.
        smallest_part: area of the smallest distinct surface or lighting condition in each
            pixel (1 if there is only one), used by :meth:`testable`.
        shadow_fraction: fraction of each pixel whose visible ground or panel surface does not
            see the sun because of an object, where the solver knows it.
    """

    wavelength_nm: FloatArray
    k_dir_per_sr: FloatArray
    k_sky: FloatArray
    k_dir_bound_per_sr: float
    k_sky_bound: float
    mask: np.ndarray
    abundance: dict[str, FloatArray] = field(default_factory=dict)
    smallest_part: FloatArray | None = None
    shadow_fraction: FloatArray | None = None
    edge_bound: float = 1e-9

    def testable(self, samples: int, least_hits: int = 200) -> np.ndarray:
        """Pixels whose standard error can be trusted with ``samples`` paths each in all.

        If a sliver of a pixel holds a different surface and few paths hit it, the scatter
        between renders says nothing about the error: with no hits at all it is zero while the
        answer is wrong. Such pixels (a part expecting under ``least_hits`` paths) are left
        out of the per-pixel test; the image mean still includes them.
        """
        if self.smallest_part is None:
            return self.mask
        return np.asarray(self.mask & (self.smallest_part * samples >= least_hits))


def _smallest(parts: Sequence[FloatArray]) -> FloatArray:
    """Smallest non-zero area in each pixel, counting whatever the parts leave uncovered."""
    stack = np.stack([*parts, 1 - np.sum(parts, axis=0)])
    return np.where(stack > 1e-9, stack, 1.0).min(axis=0)


def reflectance(scene: SceneSpec, material: str, wavelength_nm: FloatArray) -> FloatArray:
    """A scene material's reflectance at each wavelength (linear interpolation of tables)."""
    source = scene.materials[material].reflectance
    if isinstance(source, ConstantSpectrum):
        return np.full(len(wavelength_nm), source.value)
    if isinstance(source, TabulatedSpectrum):
        if wavelength_nm.min() < source.wavelength_nm[0] or (
            wavelength_nm.max() > source.wavelength_nm[-1]
        ):
            raise ValueError(f"{material}: wavelengths outside its table")
        return np.interp(wavelength_nm, source.wavelength_nm, source.values)
    raise TypeError(f"{material}: library spectra are not used in validation scenes")


def sun_direction(scene: SceneSpec) -> FloatArray:
    """Unit vector towards the sun."""
    if not isinstance(scene.sun, SunAngles):
        raise TypeError("validation scenes give the sun by its angles")
    return direction(scene.sun.solar_zenith_deg, scene.sun.solar_azimuth_deg)


def is_black(scene: SceneSpec, material: str) -> bool:
    """Whether a material reflects nothing at any wavelength."""
    source = scene.materials[material].reflectance
    if isinstance(source, ConstantSpectrum):
        return source.value == 0.0
    return isinstance(source, TabulatedSpectrum) and max(source.values) == 0.0


# --------------------------------------------------------------------------- pixel averages


def _pixels(view: View, polygon: FloatArray) -> Iterable[tuple[int, int, FloatArray]]:
    """The parts of an image polygon in each pixel it touches."""
    # Clip by the pixel, not by the polygon: a piece may have edges of rounding length.
    down, right = np.array([0.0, 1.0]), np.array([1.0, 0.0])
    low, high = _span(polygon[:, 1], view.rows)
    for r in range(low, high):
        strip = clip_halfspace(clip_halfspace(polygon, down, r), -down, -(r + 1))
        if len(strip) == 0:
            continue
        first, last = _span(strip[:, 0], view.columns)
        for c in range(first, last):
            part = clip_halfspace(clip_halfspace(strip, right, c), -right, -(c + 1))
            if len(part):
                yield r, c, part


def _span(values: FloatArray, count: int) -> tuple[int, int]:
    """Range of pixels that an interval touches, within ``0 .. count``."""
    return max(0, math.floor(values.min())), min(count, math.ceil(values.max()))


def coverage(view: View, pieces: Sequence[FloatArray]) -> FloatArray:
    """Exact fraction of each pixel covered by disjoint convex image polygons."""
    total = np.zeros((view.rows, view.columns))
    for piece in pieces:
        for r, c, part in _pixels(view, piece):
            total[r, c] += abs(polygon_area(part))
    return total


def average(
    view: View,
    pieces: Sequence[FloatArray],
    point_m: FloatArray,
    normal: FloatArray,
    value: Callable[[FloatArray], FloatArray],
    n: int,
) -> FloatArray:
    """Contribution to each pixel's mean of ``value(points on the plane)`` over the pieces.

    ``value`` maps ``(k, 3)`` points to ``(k,)`` or ``(k, m)``. Pixels are weighted uniformly
    in image coordinates (a box filter).
    """
    where, points, weights = [], [], []
    for piece in pieces:
        for r, c, part in _pixels(view, piece):
            uv, w = polygon_quadrature(part, n)
            where.append(np.full(len(w), r * view.columns + c))
            points.append(uv)
            weights.append(w)
    if not where:
        probe = value(np.asarray(point_m, dtype=np.float64)[None, :])
        return np.zeros((view.rows, view.columns, *probe.shape[1:]))
    values = value(view.to_plane(np.concatenate(points), point_m, normal))
    index, w = np.concatenate(where), np.concatenate(weights)
    flat = values.reshape(len(w), -1)
    out = np.stack(
        [
            np.bincount(index, w * flat[:, k], minlength=view.rows * view.columns)
            for k in range(flat.shape[1])
        ],
        axis=-1,
    )
    return out.reshape(view.rows, view.columns, *values.shape[1:])


def _facing(view: View, face: Face) -> bool:
    towards = (
        view.to_sensor
        if view.projection == "orthographic"
        else view.position_m - face.vertices_m[0]
    )
    return float(towards @ face.normal) > 0


def _frame(view: View) -> FloatArray:
    return np.array(
        [[0, 0], [view.columns, 0], [view.columns, view.rows], [0, view.rows]], dtype=np.float64
    )


# --------------------------------------------------------------------------- flat scenes


def shadow_on_ground(faces: Sequence[Face], sun: FloatArray) -> FloatArray:
    """The shadow of a convex solid on z = 0: hull of its vertices moved along the beam."""
    vertices = np.concatenate([f.vertices_m for f in faces])
    foot = vertices - (vertices[:, 2:3] / sun[2]) * sun
    hull = convex_hull(foot[:, :2])
    return np.column_stack([hull, np.zeros(len(hull))])


def flat_scene(
    scene: SceneSpec,
    view: View,
    wavelength_nm: FloatArray,
    shapes: Sequence[SkyShape] = (ISOTROPIC,),
    *,
    order: int = 8,
) -> Oracle:
    """Ground, thin horizontal panels, and at most one **black** box. Exact single scattering.

    Nothing that reflects can see anything else that reflects, so one reflection is the whole
    answer. Panels are treated as lying in the ground plane: a panel at height ``e`` displaces
    edges and shadows by at most ``e * tan(zenith)`` and darkens a strip of ground of the same
    order beside it. That displacement over the pixel size is the error bound.

    With a box, only the isotropic sky is solved: ``K_sky = rho (1 - sum of F)`` over the faces
    turned towards the point, averaged over the pixel by quadrature. That average is good to
    1e-5 (tested), the worst place being the foot of a corner of a standing box.
    """
    sun = sun_direction(scene)
    panels: list[Face] = []
    solid: list[Face] = []
    for name, item in scene.objects.items():
        faces = object_faces(scene, name)
        if isinstance(item.geometry, Plane):
            if not np.allclose(faces[0].normal, Z_UP):
                raise ValueError(f"{name}: panels must be horizontal")
            panels += faces
        elif isinstance(item.geometry, Box) and not solid and is_black(scene, item.material):
            solid = faces
        else:
            raise ValueError(f"{name}: only panels and one black box are solved")
    if solid and any(s is not ISOTROPIC for s in shapes):
        raise ValueError("with a box, only the isotropic sky is solved")

    hidden = [view.project(f.vertices_m) for f in solid if _facing(view, f)]
    shadow = view.project(shadow_on_ground(solid, sun)) if solid else None
    images = [view.project(f.vertices_m) for f in panels]
    surfaces = [(f.material, [image]) for f, image in zip(panels, images, strict=True)]
    surfaces.append((scene.ground.material, subtract_all([_frame(view)], images)))

    # The sky factor has a kink where a side of the box starts or stops facing the point.
    # Cutting there keeps the quadrature accurate.
    kinks = [_ground_trace(view, f) for f in solid if abs(f.normal[2]) < 1e-9]

    def sky_seen(points: FloatArray) -> FloatArray:
        seen = np.ones(len(points))
        for f in solid:
            front = (points - f.vertices_m[0]) @ f.normal > 0
            if front.any():
                seen[front] -= form_factor(points[front], Z_UP, f.vertices_m)
        return seen

    size = (view.rows, view.columns, len(wavelength_nm))
    k_dir, k_sky = np.zeros(size), np.zeros((len(shapes), *size))
    shaded_total = np.zeros(size[:2])
    open_factor = [open_sky(Z_UP, shape) for shape in shapes]
    abundance: dict[str, FloatArray] = {}
    parts = [coverage(view, [image]) for image in hidden]
    for material, pieces in surfaces:
        rho = reflectance(scene, material, wavelength_nm)
        visible = subtract_all(pieces, hidden)
        covered = coverage(view, visible)
        abundance[material] = abundance.get(material, np.zeros(size[:2])) + covered
        shaded = np.zeros(size[:2])
        if shadow is not None:
            shaded = coverage(view, [p for v in visible if len(p := intersect(v, shadow))])
        shaded_total += shaded
        parts += [covered - shaded, shaded]
        k_dir += ((covered - shaded) * sun[2] / math.pi)[..., None] * rho
        if solid and shapes:
            smooth = visible
            for n, d in kinks:
                halves = [clip_halfspace(p, m, e) for p in smooth for m, e in ((n, d), (-n, -d))]
                smooth = [p for p in halves if len(p)]
            seen = average(view, smooth, np.zeros(3), Z_UP, sky_seen, order)
            k_sky[0] += seen[..., None] * rho
        else:
            for j, factor in enumerate(open_factor):
                k_sky[j] += covered[..., None] * rho * factor
    if solid:
        name = next(o.material for o in scene.objects.values() if isinstance(o.geometry, Box))
        abundance[name] = abundance.get(name, np.zeros(size[:2])) + coverage(view, hidden)

    lift = max((float(f.vertices_m[:, 2].max()) for f in panels), default=0.0)
    tilts = math.hypot(sun[0], sun[1]) / sun[2] + math.tan(math.radians(view.view_zenith_deg))
    # Perspective: a pixel at the image corner is seen at this extra slope.
    tilts += math.hypot(view.rows, view.columns) / 2 * view.nadir_gsd_m / view.altitude_m
    edge = 0.0 if _tiled(view, images) else 4 * lift * (1 + tilts) / view.nadir_gsd_m
    if solid:
        edge = max(edge, 4 * lift * (1 + tilts) / view.nadir_gsd_m)
    return Oracle(
        wavelength_nm=wavelength_nm,
        k_dir_per_sr=k_dir,
        k_sky=k_sky,
        k_dir_bound_per_sr=edge * sun[2] / math.pi + 1e-12,
        k_sky_bound=edge + (2e-5 if solid else 1e-12),
        mask=np.ones(size[:2], dtype=bool),
        abundance=abundance,
        smallest_part=_smallest(parts),
        shadow_fraction=shaded_total,
        edge_bound=edge + 1e-9,
    )


def _ground_trace(view: View, face: Face) -> tuple[FloatArray, float]:
    """The image line where a vertical face's plane meets z = 0, as ``(normal, offset)``."""
    start = face.vertices_m[0] * np.array([1.0, 1.0, 0.0])
    a, b = view.project([start, start + np.cross(face.normal, Z_UP)])
    normal = np.array([a[1] - b[1], b[0] - a[0]])
    normal /= np.linalg.norm(normal)
    return normal, float(normal @ a)


def _tiled(view: View, images: Sequence[FloatArray]) -> bool:
    """Whether coplanar panels fill the image, so that no panel edge shows the ground."""
    covered = sum(abs(polygon_area(intersect(_frame(view), p))) for p in images)
    return covered > view.rows * view.columns * (1 - 1e-9)


# --------------------------------------------------------------------------- one convex object


def convex_object(
    scene: SceneSpec,
    view: View,
    wavelength_nm: FloatArray,
    shapes: Sequence[SkyShape] = (ISOTROPIC,),
) -> Oracle:
    """One reflecting box or plane above **black** ground, for any sky. Exact.

    A convex object cannot see itself and the ground returns nothing, so each face has one
    value: ``rho n.s / pi`` for the sun and ``rho * open_sky(n)`` for each sky shape.
    """
    if len(scene.objects) != 1 or not is_black(scene, scene.ground.material):
        raise ValueError("needs exactly one object and black ground")
    sun = sun_direction(scene)
    size = (view.rows, view.columns, len(wavelength_nm))
    k_dir, k_sky = np.zeros(size), np.zeros((len(shapes), *size))
    ((name, item),) = scene.objects.items()
    rho = reflectance(scene, item.material, wavelength_nm)
    parts: list[FloatArray] = []
    for f in object_faces(scene, name):
        if not _facing(view, f):
            continue
        covered = coverage(view, [view.project(f.vertices_m)])
        parts.append(covered)
        k_dir += (covered * cos_incidence(f.normal, sun) / math.pi)[..., None] * rho
        for j, shape in enumerate(shapes):
            k_sky[j] += covered[..., None] * rho * open_sky(f.normal, shape)
    zero = np.zeros(size[:2])
    return Oracle(
        wavelength_nm=wavelength_nm,
        k_dir_per_sr=k_dir,
        k_sky=k_sky,
        k_dir_bound_per_sr=1e-12,
        k_sky_bound=1e-10,
        mask=np.ones(size[:2], dtype=bool),
        abundance={item.material: sum(parts, zero), scene.ground.material: 1 - sum(parts, zero)},
        smallest_part=_smallest(parts or [zero]),
    )


# --------------------------------------------------------------------------- receiver and wall


def receiver_and_wall(
    scene: SceneSpec,
    view: View,
    wavelength_nm: FloatArray,
    shapes: Sequence[SkyShape],
    *,
    receiver: str = "receiver",
    wall: str = "wall",
    order: int = 3,
    wall_order: int = 24,
) -> Oracle:
    """A plane of any slope beside a **black** box, black ground, any sky.

    ``K_sky,j(x) = rho [open_sky(n, b_j) - sum over wall faces of sky_behind_polygon]``. The
    receiver must be entirely lit or entirely in the wall's shadow (checked at its corners and
    centre; the wall is convex, so all corners shaded implies the whole plane is).
    """
    if not is_black(scene, scene.ground.material):
        raise ValueError("needs black ground")
    (plate,) = object_faces(scene, receiver)
    faces = object_faces(scene, wall) if wall in scene.objects else []
    if faces and not is_black(scene, scene.objects[wall].material):
        raise ValueError("the wall must be black")
    sun = sun_direction(scene)
    probes = np.vstack([plate.vertices_m, plate.vertices_m.mean(axis=0)])
    shaded = [_segment_hits(p, sun, faces) for p in probes]
    if any(shaded) != all(shaded):
        raise ValueError("the receiver is partly in shadow")
    rho = reflectance(scene, scene.objects[receiver].material, wavelength_nm)
    hidden = [view.project(f.vertices_m) for f in faces if _facing(view, f)]
    pieces = subtract_all([view.project(plate.vertices_m)], hidden)
    covered = coverage(view, pieces)
    base = [open_sky(plate.normal, shape) for shape in shapes]

    def value(points: FloatArray) -> FloatArray:
        out = np.empty((len(points), len(shapes)))
        for i, p in enumerate(points):
            facing = [f for f in faces if (p - f.vertices_m[0]) @ f.normal > 0]
            for j, shape in enumerate(shapes):
                out[i, j] = base[j] - sum(
                    sky_behind_polygon(p, plate.normal, f.vertices_m, shape, wall_order)
                    for f in facing
                )
        return out

    seen = average(view, pieces, plate.vertices_m[0], plate.normal, value, order)
    lit = 0.0 if any(shaded) else cos_incidence(plate.normal, sun)
    return Oracle(
        wavelength_nm=wavelength_nm,
        k_dir_per_sr=(covered * lit / math.pi)[..., None] * rho,
        k_sky=np.moveaxis(seen, -1, 0)[..., None] * rho,
        k_dir_bound_per_sr=1e-12,
        k_sky_bound=1e-6,
        mask=np.ones(covered.shape, dtype=bool),
        abundance={scene.objects[receiver].material: covered},
        smallest_part=_smallest([covered]),
    )


def _segment_hits(point: FloatArray, towards: FloatArray, faces: Sequence[Face]) -> bool:
    """Whether a ray meets a convex solid (slab test against its face planes)."""
    near, far = 0.0, math.inf
    for f in faces:
        speed, gap = float(towards @ f.normal), float((f.vertices_m[0] - point) @ f.normal)
        if abs(speed) < 1e-15:
            if gap < 0:
                return False
        elif speed > 0:
            far = min(far, gap / speed)
        else:
            near = max(near, gap / speed)
    return bool(faces) and near < far


# --------------------------------------------------------------------------- two plates


def two_plates(
    scene: SceneSpec,
    view: View,
    wavelength_nm: FloatArray,
    *,
    vertices: int | None = None,
    nodes: int = 20,
    order: int = 4,
) -> Oracle:
    """Two reflecting planes that see each other, black ground, isotropic sky and sun.

    The radiosity equation ``L(x) = e(x) + rho integral of L(y) cos cos / (pi r^2) dA`` is
    solved by collocation at Gauss nodes (Nystrom); ``e`` is the directly lit radiance. The
    plates must not touch, so the kernel is smooth and the rule converges geometrically.
    ``vertices`` limits the path to that many surface reflections; ``None`` sums them all.

    One **black** box may also stand above both plates, where neither plate nor the camera sees
    the other through it. It takes ``F`` of the sky from each point and may shade a whole plate.
    """
    planes = [n for n, o in scene.objects.items() if isinstance(o.geometry, Plane)]
    boxes = [n for n in scene.objects if n not in planes]
    if len(planes) != 2 or len(boxes) > 1 or not is_black(scene, scene.ground.material):
        raise ValueError("needs exactly two planes, at most one box and black ground")
    sun = sun_direction(scene)
    faces = [object_faces(scene, name)[0] for name in planes]
    screen = object_faces(scene, boxes[0]) if boxes else []
    if screen:
        _check_screen(scene, view, faces, screen, boxes[0])
    if any(f.normal @ sun <= 0 for f in faces) or any(
        _shades(faces[1 - a], faces[a], sun) for a in (0, 1)
    ):
        raise ValueError("both plates must face the sun and not shade each other")
    lit = [_sunlit(f, sun, screen) for f in faces]
    rho = [reflectance(scene, f.material, wavelength_nm) for f in faces]

    t, w = np.polynomial.legendre.leggauss(nodes)
    s, q = np.meshgrid(t / 2, t / 2, indexing="ij")
    grid, grid_w = [], []
    for f in faces:
        v = f.vertices_m
        points = v.mean(axis=0) + s[..., None] * (v[1] - v[0]) + q[..., None] * (v[3] - v[0])
        grid.append(points.reshape(-1, 3))
        jacobian = np.linalg.norm(np.cross(v[1] - v[0], v[3] - v[0]))
        grid_w.append((np.outer(w, w) / 4 * jacobian).ravel())

    def kernel(x: FloatArray, a: int) -> FloatArray:
        """Quadrature matrix taking radiance on the other plate to ``integral / rho``."""
        r = grid[1 - a][None] - x[:, None]
        d2 = np.sum(r * r, axis=-1)
        cos_x = np.maximum(0.0, r @ faces[a].normal)
        cos_y = np.maximum(0.0, -(r @ faces[1 - a].normal))
        return np.asarray(cos_x * cos_y / (math.pi * d2 * d2) * grid_w[1 - a], dtype=np.float64)

    def direct(x: FloatArray, a: int) -> FloatArray:
        """Directly lit ``(sun, sky)`` radiance over ``rho``."""
        n, other = faces[a].normal, faces[1 - a].vertices_m
        sky = np.full(len(x), open_sky(n, ISOTROPIC, 24))
        if other[:, 2].min() >= x[:, 2].max() and np.min((other - x[0]) @ n) >= 0:
            sky -= form_factor(x, n, other)
        elif other[:, 2].max() > x[:, 2].min():  # partly above the horizon: clip per point
            sky -= [sky_behind_polygon(p, n, other, ISOTROPIC) for p in x]
        for g in screen:
            front = (x - g.vertices_m[0]) @ g.normal > 0
            if front.any():
                sky[front] -= form_factor(x[front], n, g.vertices_m)
        return np.column_stack([np.full(len(x), lit[a] * (n @ sun) / math.pi), sky])

    e = [direct(grid[a], a) for a in (0, 1)]
    k = [kernel(grid[a], a) for a in (0, 1)]
    count = len(grid[0])
    size = (view.rows, view.columns, len(wavelength_nm))
    out = np.zeros((2, *size))
    parts = []
    solved: list[list[FloatArray]] = []
    for b in range(len(wavelength_nm)):
        ra, rb = rho[0][b], rho[1][b]
        source = np.vstack([ra * e[0], rb * e[1]])
        matrix = np.zeros((2 * count, 2 * count))
        matrix[:count, count:] = ra * k[0]
        matrix[count:, :count] = rb * k[1]
        if vertices is None:
            radiance = np.linalg.solve(np.eye(2 * count) - matrix, source)
        else:
            radiance = np.zeros_like(source)
            for _ in range(vertices - 1):
                radiance = source + matrix @ radiance
        solved.append([radiance[:count], radiance[count:]])
    for a, f in enumerate(faces):
        if not _facing(view, f):
            continue
        other = [view.project(g.vertices_m) for g in (faces[1 - a],) if _in_front(view, g, f)]
        pieces = subtract_all([view.project(f.vertices_m)], other)
        parts.append(coverage(view, pieces))

        def value(x: FloatArray, a: int = a) -> FloatArray:
            matrix, first = kernel(x, a), direct(x, a)
            bands = [
                rho[a][b] * (first + matrix @ solved[b][1 - a]) for b in range(len(wavelength_nm))
            ]
            return np.stack(bands, axis=-1)

        out += np.moveaxis(average(view, pieces, f.vertices_m[0], f.normal, value, order), 2, 0)
    return Oracle(
        wavelength_nm=wavelength_nm,
        k_dir_per_sr=out[0],
        k_sky=out[1:2],
        k_dir_bound_per_sr=1e-6,
        k_sky_bound=1e-6,
        mask=np.ones(size[:2], dtype=bool),
        smallest_part=_smallest(parts),
    )


def _sunlit(face: Face, sun: FloatArray, screen: Sequence[Face]) -> float:
    """1 if a plane is wholly in the sun, 0 if wholly in the screen's shadow."""
    v = face.vertices_m
    t = np.linspace(0, 1, 21)
    points = [v[0] + a * (v[1] - v[0]) + b * (v[3] - v[0]) for a in t for b in t]
    hits = [_segment_hits(p, sun, screen) for p in points]
    if any(hits) != all(hits):
        raise ValueError("a plate is partly in shadow")
    return 0.0 if any(hits) else 1.0


def _check_screen(
    scene: SceneSpec, view: View, plates: Sequence[Face], screen: Sequence[Face], name: str
) -> None:
    """The conditions under which a screen only removes sky and sun."""
    if not is_black(scene, scene.objects[name].material):
        raise ValueError("the box must be black")
    corners = np.concatenate([f.vertices_m for f in screen])
    for f in plates:
        if corners[:, 2].min() <= f.vertices_m[:, 2].max() or np.any(
            (corners - f.vertices_m[0]) @ f.normal <= 0
        ):
            raise ValueError("the box must be above both plates and in front of them")
        for g in screen:
            overlap = intersect(view.project(f.vertices_m), view.project(g.vertices_m))
            if abs(polygon_area(overlap)) > 1e-9:
                raise ValueError("the box must not hide a plate from the camera")
    ends = [f.vertices_m for f in plates]
    if any(_segment_hits(p, q - p, screen) for p in ends[0] for q in ends[1]):
        raise ValueError("the box must not stand between the plates")


def _shades(blocker: Face, target: Face, sun: FloatArray) -> bool:
    """Whether a plane casts a shadow on the corners or centre of another."""
    for p in np.vstack([target.vertices_m, target.vertices_m.mean(axis=0)]):
        speed = float(blocker.normal @ sun)
        distance = float((blocker.vertices_m[0] - p) @ blocker.normal) / speed
        if distance <= 1e-9:
            continue
        hit = p + distance * sun
        v = blocker.vertices_m
        a, b = v[1] - v[0], v[3] - v[0]
        s, t = (hit - v[0]) @ a / (a @ a), (hit - v[0]) @ b / (b @ b)
        if -1e-9 <= s <= 1 + 1e-9 and -1e-9 <= t <= 1 + 1e-9:
            return True
    return False


def _in_front(view: View, front: Face, back: Face) -> bool:
    """Whether one plane lies wholly on the camera's side of another's plane, and may hide it."""
    side = (front.vertices_m - back.vertices_m[0]) @ back.normal
    overlap = intersect(view.project(back.vertices_m), view.project(front.vertices_m))
    return bool(np.all(side > 0)) and abs(polygon_area(overlap)) > 1e-9
