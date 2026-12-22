"""The ground of a terrain run (ADR-0003; WP-2.9b-6).

One :class:`~orss.geo.TerrainSurface` is read for the whole run: it holds what the camera sees
and, towards the sun, the ground that can shade it. From it follow the ground elevation the
atmosphere is computed for, the sensor's height above that ground and what the run says about
the elevation data.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.errors import ElevationLimitError, OutsideTerrainError, TerrainError
from orss.geo import TerrainSurface
from orss.render.camera import Camera as RenderCamera
from orss.render.terrain import TerrainMesh
from orss.scene.scatter import MeshBounds
from orss.scene.spec.models import SceneSpec, TerrainGround
from orss.scene.spec.terrain import CREDIT_NOTICES
from orss.scene.terrain import load_terrain, post_spacing_m
from orss.services.geometry.camera import Camera
from orss.specs.codes import IssueCode, Severity
from orss.specs.issues import Issue

__all__ = [
    "SHADOW_LIMIT_M",
    "RunGround",
    "Shading",
    "credit_notice",
    "ground_of",
    "load_run_ground",
    "shading_reach",
]

FloatArray = NDArray[np.float64]

#: farthest towards the sun that ground is read for its shadows, metres
SHADOW_LIMIT_M = 5_000.0
#: the run says so above this share of difference between the ends of the height or pixel range
_RANGE_SHARE = 0.02
#: Share of a band's radiance that 100 m between the ground and the atmosphere's height costs,
#: ``(from_nm, to_nm, with gas absorption, without)``, the last row for every other wavelength.
#: Measured on the Colorado site (ground 123 m below to 221 m above the mean, sun zenith 55,
#: nadir, 2 km above ground, midlatitude summer; docs/physics/rendering.md), reflectance 0.05
#: to 0.2. 1800 to 1960 nm was not measured and is taken as the water band at 1400.
_HEIGHT_COST = (
    (0.0, 600.0, 0.0075, 0.0075),
    (750.0, 775.0, 0.0035, 0.002),
    (890.0, 990.0, 0.0075, 0.002),
    (1340.0, 1460.0, 0.04, 0.002),
    (1800.0, 1960.0, 0.04, 0.002),
    (0.0, 1e9, 0.002, 0.002),
)
#: the run names the bands that one atmosphere height puts off by more than this
_HEIGHT_ERROR_SHARE = 0.01
#: elevation cells per pixel above which the run says what the ground cannot show
_CELLS_PER_PIXEL = 4.0
#: half-widths above which the flat frame's drop and tilt are stated, metres
_WIDE_M = 10_000.0
_EARTH_RADIUS_M = 6_371_000.0
#: points along each side of the image whose ground is looked at
_SAMPLES = 129


@dataclass(frozen=True)
class Shading:
    """What can shade the image from outside it.

    Attributes:
        margin_m: how far towards the sun ground has to be read, metres.
        searched_m: how far towards the sun ground was looked at.
        relief_m: highest ground looked at above the lowest ground in view.
    """

    margin_m: float
    searched_m: float
    relief_m: float

    @property
    def missing_below_deg(self) -> float:
        """Sun elevation below which ground farther than ``searched_m``, standing as high as
        the highest seen, would shade what is in view; 0 where there is no relief."""
        if self.relief_m <= 0.0:
            return 0.0
        return math.degrees(math.atan2(self.relief_m, self.searched_m))


@dataclass(frozen=True)
class RunGround:
    """The terrain of a run and what was measured on it under the image.

    Elevations are in the vertical datum of the file; heights above ground are of the camera
    above the ground it sees.
    """

    surface: TerrainSurface
    credit: str | None
    mean_elevation_m: float
    #: 1st to 99th percentile of the elevation under the image
    relief_m: float
    #: farthest of those two from the mean
    off_mean_m: float
    sensor_height_m: float
    height_above_ground_m: tuple[float, float]
    gsd_m: tuple[float, float]
    #: spacing of the elevation posts, and of the mesh made from them
    cell_m: float
    mesh_m: float
    shading: Shading
    sun_elevation_deg: float
    warnings: tuple[Issue, ...]
    #: what one atmosphere height costs the bands of this run, if more than 1 %
    height_note: str | None = None

    def with_height_note(self, bands_nm: Sequence[float], gas: bool) -> RunGround:
        """With the warning, if any, that one atmosphere height puts some band off by more
        than 1 % of its radiance."""
        costs = []
        for centre in bands_nm:
            row = next(r for r in _HEIGHT_COST if r[0] <= centre <= r[1])
            share = (row[2] if gas else row[3]) * self.off_mean_m / 100.0
            if share > _HEIGHT_ERROR_SHARE:
                costs.append((share, centre))
        if not costs:
            return self
        worst = max(costs)[0]
        named = ", ".join(f"{c:g}" for c in sorted(c for _, c in costs)[:8])
        more = f" and {len(costs) - 8} more" if len(costs) > 8 else ""
        note = (
            f"One atmosphere height, the mean ground: at the lowest and highest ground in view "
            f"({self.off_mean_m:.0f} m from it) radiance is off by about {100 * worst:.1f} % at "
            f"worst, and by more than 1 % at {named}{more} nm."
        )
        warning = Issue(
            "scene",
            "/ground/elevation",
            IssueCode.APPROXIMATED,
            note.rstrip("."),
            severity=Severity.WARNING,
        )
        return replace(self, height_note=note, warnings=(*self.warnings, warning))

    @property
    def shadow_note(self) -> str | None:
        """What to say where the sun is too low for the ground that was read."""
        shading = self.shading
        if shading.searched_m <= 0:
            return (
                "Shadows from outside the image may be missing: the ground towards the sun "
                "could not be read (too large, or with missing posts)."
            )
        if not self.sun_elevation_deg < shading.missing_below_deg:
            return None
        return (
            f"Shadows from outside the image may be missing: elevation was read "
            f"{shading.searched_m:.0f} m towards the sun, and ground farther off standing "
            f"{shading.relief_m:.0f} m above the lowest ground in view would shade it at sun "
            f"elevations below {shading.missing_below_deg:.1f} degrees (the sun is at "
            f"{self.sun_elevation_deg:.1f})."
        )

    def record(self) -> dict[str, Any]:
        """JSON-serialisable, for the summary and the product."""
        return {
            "source_sha256": self.surface.source_sha256,
            "credit": self.credit,
            "vertical_datum": self.surface.vertical_datum,
            "horizontal_datum": self.surface.crs.datum,
            "reference_level_m": self.surface.reference_m,
            "mean_ground_elevation_m": round(self.mean_elevation_m, 3),
            "footprint_relief_m": round(self.relief_m, 3),
            "height_above_ground_m": [round(v, 1) for v in self.height_above_ground_m],
            "pixel_size_m": [float(f"{v:.4g}") for v in self.gsd_m],
            "surface": "smooth" if self.surface.subdivision > 1 else "facets",
            "post_spacing_m": float(f"{self.cell_m:.4g}"),
            "mesh_spacing_m": float(f"{self.mesh_m:.4g}"),
            "triangles": self.surface.triangle_count,
            "thinning_step": self.surface.thinning.step,
            "thinning_max_error_m": self.surface.thinning.max_error_m,
            "filled_posts": self.surface.filled_posts,
            "shadow_margin_m": round(self.shading.margin_m, 1),
            "shadow_searched_m": round(self.shading.searched_m, 1),
        }

    def georeference(self, camera: Camera) -> dict[str, Any]:
        """Where the image is on Earth: the frame, the frame camera in it and the ground seen
        at the corners. The image is not orthorectified."""
        frame = self.surface.frame
        corners = camera.footprint()
        local = None if corners is None else [[round(x, 3), round(y, 3)] for x, y in corners]
        geographic = None
        if local is not None:
            latitude, longitude = frame.from_local(*np.array(local).T)
            geographic = [
                [round(float(a), 8), round(float(b), 8)]
                for a, b in zip(latitude, longitude, strict=True)
            ]
        right, up, forward = camera.axes
        return {
            "type": "frame_camera_over_terrain",
            "orthorectified": False,
            "crs": "+proj=tmerc "
            f"+lat_0={frame.origin_latitude_deg!r} +lon_0={frame.origin_longitude_deg!r} "
            "+k_0=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m",
            "z": "height in the vertical datum minus reference_level_m",
            "vertical_datum": self.surface.vertical_datum,
            "reference_level_m": self.surface.reference_m,
            "camera": {
                "position_m": [float(v) for v in camera.position_m],
                "right": [float(v) for v in right],
                "up": [float(v) for v in up],
                "forward": [float(v) for v in forward],
                "focal_distance_m": camera.altitude_m,
                "pixel_on_focal_plane_m": camera.nadir_gsd_m,
                "rows": camera.rows,
                "columns": camera.columns,
            },
            "corner_order": "top-left, top-right, bottom-right, bottom-left",
            "footprint_local_m": local,
            "footprint_latitude_longitude_deg": geographic,
        }


def shading_reach(
    surface: TerrainSurface,
    box: tuple[float, float, float, float],
    low_z_m: float,
    sun_zenith_deg: float,
    sun_azimuth_deg: float,
    searched_m: float,
) -> Shading:
    """How far towards the sun the ground of ``surface`` has to reach for the shadows on
    ``box`` (``x0, y0, x1, y1``, scene metres).

    A post ``p`` can shade a point ``q`` of the box if ``p = q + s u`` (``u`` the horizontal
    unit vector towards the sun, ``s > 0``) and ``z_p - z_q >= s tan(sun elevation)``. With
    ``z_q >= low_z_m`` and ``s`` the distance at which the line from ``p`` away from the sun
    first meets the box, the margin is the largest ``s`` of the posts that pass. It can only
    ask for too much. Posts farther than ``searched_m`` are not looked at.
    """
    azimuth = math.radians(sun_azimuth_deg)
    unit = (math.sin(azimuth), math.cos(azimuth))
    slope = float(math.tan(math.radians(90.0 - sun_zenith_deg)))
    spacing = _cell_m(surface)
    needed, relief = 0.0, 0.0
    for start in range(0, surface.vertices_m.shape[0], 256):
        posts = surface.vertices_m[start : start + 256].reshape(-1, 3)
        near = np.full(len(posts), 0.0)
        far = np.full(len(posts), np.inf)
        for axis in (0, 1):
            # p - s u inside the box, widened by a cell
            low, high = box[axis] - spacing, box[axis + 2] + spacing
            p, u = posts[:, axis], unit[axis]
            if abs(u) < 1e-12:
                far = np.where((p >= low) & (p <= high), far, -np.inf)
                continue
            a, b = (p - high) / u, (p - low) / u
            near = np.maximum(near, np.minimum(a, b))
            far = np.minimum(far, np.maximum(a, b))
        swept = (near <= far) & (near <= searched_m)
        rise = posts[:, 2] - low_z_m
        relief = max(relief, float(rise[swept].max(initial=0.0)))
        shades = swept & (rise >= near * slope)
        needed = max(needed, float(near[shades].max(initial=0.0)))
    # thinned posts are means, and the next post may stand a little higher
    margin = min(1.1 * needed + 2.0 * spacing, searched_m) if needed > 0 else 0.0
    return Shading(margin, searched_m, relief)


def _cell_m(surface: TerrainSurface) -> float:
    """The larger spacing of the posts, metres."""
    v = surface.vertices_m
    rows, cols = int(v.shape[0]), int(v.shape[1])
    across = abs(float(v[0, -1, 0] - v[0, 0, 0])) / (cols - 1)
    down = abs(float(v[0, 0, 1] - v[-1, 0, 1])) / (rows - 1)
    return max(across, down)


def ground_of(camera: RenderCamera, surface: TerrainSurface) -> FloatArray:
    """Scene points ``(n, 3)`` of the ground seen by an even grid of the image's points."""
    target = np.asarray(camera.target_m, np.float64)
    mesh = TerrainMesh(surface, target)
    across = np.linspace(0.0, camera.cols, _SAMPLES)
    u, v = np.meshgrid(across, np.linspace(0.0, camera.rows, _SAMPLES))
    origin, direction = camera.rays(u.ravel(), v.ravel(), target)
    ceiling = mesh.top_m + 1.0
    far = (direction[:, 2] < 0) & (origin[:, 2] > ceiling)
    origin = origin.copy()
    origin[far] += ((ceiling - origin[far, 2]) / direction[far, 2])[:, None] * direction[far]
    distance, face = mesh.hits(origin.astype(np.float32), direction.astype(np.float32))
    hit = face >= 0
    points, _ = mesh.surface_points(
        origin[hit].astype(np.float32),
        direction[hit].astype(np.float32),
        distance[hit],
        face[hit],
    )
    return np.asarray(points + target, np.float64)


def _toward_sun(
    box: tuple[float, float, float, float], azimuth_deg: float, distance_m: float
) -> tuple[float, float, float, float]:
    """The box round ``box`` and ``box`` moved ``distance_m`` towards the sun."""
    azimuth = math.radians(azimuth_deg)
    east, north = distance_m * math.sin(azimuth), distance_m * math.cos(azimuth)
    return (
        box[0] + min(east, 0.0),
        box[1] + min(north, 0.0),
        box[2] + max(east, 0.0),
        box[3] + max(north, 0.0),
    )


def _reached(
    surface: TerrainSurface, box: tuple[float, float, float, float], azimuth: float
) -> float:
    """How far beyond ``box`` towards the sun the mesh that was read goes, up to the limit."""
    unit = np.array([math.sin(math.radians(azimuth)), math.cos(math.radians(azimuth))])
    v = surface.vertices_m
    corners = np.array([v[0, 0], v[0, -1], v[-1, 0], v[-1, -1]])[:, :2]
    edge = max(box[0] * unit[0], box[2] * unit[0]) + max(box[1] * unit[1], box[3] * unit[1])
    return float(min(max((corners @ unit).max() - edge, 0.0), SHADOW_LIMIT_M))


def _camera_box(camera: Camera) -> tuple[float, float, float, float]:
    """What the camera would see of level ground, and the point below it, grown by half as
    much again and 200 m: hills move what a slanted ray sees."""
    level = Camera(
        camera.rows,
        camera.columns,
        camera.nadir_gsd_m,
        camera.altitude_m,
        camera.view_zenith_deg,
        camera.view_azimuth_deg,
        camera.target_m,
        camera.image_top_azimuth_deg,
    )
    below = level.position_m[:2]
    points = np.array([*(level.footprint() or ()), camera.target_m, (below[0], below[1])])
    low, high = points.min(axis=0), points.max(axis=0)
    grow = 0.5 * float((high - low).max()) + 200.0
    (x0, y0), (x1, y1) = (low - grow).tolist(), (high + grow).tolist()
    return x0, y0, x1, y1


def load_run_ground(
    scene: SceneSpec,
    directory: Path,
    camera: Camera,
    sun: tuple[float, float],
    mesh_bounds: MeshBounds | None = None,
) -> RunGround:
    """The terrain of a run: ground for the frame, the objects and, towards the sun, the
    shadows, and what the image sees of it.

    Args:
        scene: the expanded terrain scene.
        directory: the scene document's directory.
        camera: the run's camera (without terrain).
        sun: ``(zenith_deg, azimuth_deg)``.
        mesh_bounds: extents of the meshes.

    Raises:
        TerrainError, ElevationFileError: as :func:`~orss.scene.terrain.load_terrain`.
        OutsideTerrainError: the camera looks at a point the file does not cover, or sees no
            ground.
    """
    ground = scene.ground
    assert isinstance(ground, TerrainGround)  # noqa: S101 - the caller looked
    zenith, azimuth = sun
    elevation = 90.0 - zenith
    frame_box = _camera_box(camera)

    def read(
        box: tuple[float, float, float, float], pixel_m: float | None = None
    ) -> TerrainSurface:
        return load_terrain(scene, directory, cover_m=box, mesh_bounds=mesh_bounds, pixel_m=pixel_m)

    surface = read(frame_box)
    x, y = camera.target_m
    if np.isnan(surface.height(x, y, outside_nan=True)):
        raise OutsideTerrainError(
            "acquisition.scene_centre_offset_m",
            f"the camera looks at ({x:g}, {y:g}), which the elevation file does not cover",
        )
    target_z = float(surface.height(x, y))
    render = RenderCamera(
        camera.rows,
        camera.columns,
        camera.nadir_gsd_m,
        camera.altitude_m,
        camera.view_zenith_deg,
        camera.view_azimuth_deg,
        heading_deg=camera.image_top_azimuth_deg,
        target_m=(x, y, target_z),
        projection="perspective",
    )
    seen = ground_of(render, surface)
    if not len(seen):
        raise OutsideTerrainError("ground.elevation", "the camera sees none of the terrain")
    low_x, low_y = seen[:, 0].min(), seen[:, 1].min()
    high_x, high_y = seen[:, 0].max(), seen[:, 1].max()
    in_view = (float(low_x), float(low_y), float(high_x), float(high_y))
    low_z = float(seen[:, 2].min())

    # Look for ground that shades the view, as far as the file and the limits allow.
    shading = Shading(0.0, 0.0, 0.0)
    for limit in (SHADOW_LIMIT_M, SHADOW_LIMIT_M / 2, SHADOW_LIMIT_M / 4, SHADOW_LIMIT_M / 8):
        try:
            wide = read(_union(frame_box, _toward_sun(in_view, azimuth, limit)))
        except (ElevationLimitError, TerrainError):
            continue  # too much to read at once, or holes out there: look less far
        searched = min(limit, _reached(wide, in_view, azimuth))
        shading = shading_reach(wide, in_view, low_z, zenith, azimuth, searched)
        break
    # the mesh the run uses: with the shadow margin, and as fine as the pixel asks
    final = frame_box
    if shading.margin_m > 0:
        final = _union(frame_box, _toward_sun(in_view, azimuth, shading.margin_m))
    if shading.margin_m > 0 or ground.elevation.surface != "facets":
        surface = read(final, camera.nadir_gsd_m)
        target_z = float(surface.height(x, y))
        render = RenderCamera(
            render.rows,
            render.cols,
            render.gsd_m,
            render.altitude_m,
            render.view_zenith_deg,
            render.view_azimuth_deg,
            heading_deg=render.heading_deg,
            target_m=(x, y, target_z),
            projection="perspective",
        )
        seen = ground_of(render, surface)

    position = render.position_m
    heights = position[2] - seen[:, 2]
    elevations = seen[:, 2] + surface.reference_m
    mean = float(elevations.mean())
    low, high = np.percentile(elevations, [1.0, 99.0])
    # the pixel across the line of sight at each point, over the one at the target
    depth = (seen - position) @ render.axes[2]
    pixel = camera.nadir_gsd_m * depth / camera.altitude_m
    agl = (float(heights.min()), float(heights.max()))
    gsd = (float(pixel.min()), float(pixel.max()))
    run = RunGround(
        surface,
        ground.elevation.credit,
        mean,
        float(high - low),
        float(max(high - mean, mean - low)),
        float(position[2] + surface.reference_m - mean),
        agl,
        gsd,
        post_spacing_m(surface),
        _cell_m(surface),
        shading,
        elevation,
        (),
    )
    return _with_warnings(run, camera)


def _union(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _with_warnings(ground: RunGround, camera: Camera) -> RunGround:
    surface = ground.surface
    found: list[str] = []
    low, high = ground.height_above_ground_m
    if high - low > _RANGE_SHARE * high:
        small, large = ground.gsd_m
        found.append(
            f"over the image the camera is {low:.0f} to {high:.0f} m above the ground and a "
            f"pixel is {small:.3g} to {large:.3g} m across ({camera.nadir_gsd_m:.3g} m where "
            "it looks)"
        )
    cell = ground.cell_m
    if surface.subdivision > 1:
        found.append(
            f"elevation posts are {cell:.3g} m apart, pixels {camera.nadir_gsd_m:.3g} m: the "
            f"ground between posts is a smooth cubic through them, meshed at "
            f"{ground.mesh_m:.3g} m; it adds no detail, and kerbs, ditches and banks narrower "
            f"than {2 * cell:.0f} m are not in the ground"
        )
    elif cell > _CELLS_PER_PIXEL * camera.nadir_gsd_m:
        found.append(
            f"elevation cells are {cell:.3g} m, pixels {camera.nadir_gsd_m:.3g} m "
            f"({cell / camera.nadir_gsd_m:.0f} per cell): slopes and shadows are uniform over "
            f"each facet; kerbs, ditches and banks narrower than {2 * cell:.0f} m are not in "
            "the ground"
        )
    if surface.thinning.step > 1:
        found.append(
            f"the elevation was thinned to every {surface.thinning.step}th post to stay within "
            f"max_triangles; it differs from the file by up to "
            f"{surface.thinning.max_error_m:.2f} m"
        )
    if surface.filled_posts:
        found.append(f"{surface.filled_posts} missing posts of the elevation file were filled in")
    if surface.crs.datum != "WGS 84":
        found.append(
            f"the elevation file is on {surface.crs.datum}, taken as WGS 84 (they differ by "
            "about 1 to 2 m)"
        )
    if ground.shadow_note is not None:
        found.append(ground.shadow_note.rstrip("."))
    wide = surface.half_width_m
    if wide > _WIDE_M:
        drop = wide**2 / (2 * _EARTH_RADIUS_M)
        found.append(
            f"the ground reaches {wide / 1000:.0f} km from the origin, where the flat frame "
            f"leaves out {drop:.0f} m of the Earth's curve and "
            f"{math.degrees(wide / _EARTH_RADIUS_M):.2f} degrees of tilt"
        )
    found.append("beyond the image the surroundings are taken as flat, open and Lambertian")
    warnings = tuple(
        Issue("scene", "/ground/elevation", IssueCode.APPROXIMATED, text, severity=Severity.WARNING)
        for text in found
    )
    return replace(ground, warnings=warnings)


def credit_notice(credit: str | None) -> str | None:
    """The text to write for an elevation file's ``credit``."""
    return None if credit is None else CREDIT_NOTICES.get(credit, credit)
