"""The ground of a terrain run (ADR-0003; WP-2.9b-6).

One :class:`~orss.geo.TerrainSurface` is read for the whole run: it holds what the camera sees
and, towards the sun, the ground that can shade it. From it follow the ground elevation the
atmosphere is computed for, the sensor's height above that ground and what the run says about
the elevation data.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.errors import (
    ElevationLimitError,
    FrameOutsideTerrainError,
    OutsideTerrainError,
    TerrainError,
)
from orss.geo import TerrainSurface, mesh_spacing_m
from orss.render.camera import Camera as RenderCamera
from orss.render.renderer import frame_overhang
from orss.render.terrain import TerrainMesh
from orss.scene.scatter import MeshBounds
from orss.scene.spec.models import SceneSpec, TerrainGround
from orss.scene.spec.terrain import CREDIT_NOTICES
from orss.scene.terrain import coarse_shoulder, load_terrain, post_spacing_m
from orss.services.geometry.camera import Camera
from orss.services.geometry.checks import PAST_TERRAIN_REMEDY, past_terrain_message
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
#: Percent of a band's radiance that 100 m between the ground and the atmosphere's height
#: costs, at measured 10 nm bands ``(nm, percent)``. With gas absorption: the largest of camera
#: heights 800 m, 2 km and 800 km and reflectance 0.05 and 0.2, on ground 123 m below and 221 m
#: above the mean (midlatitude summer, sun zenith 55, nadir; docs/science/physics/rendering.md).
_HEIGHT_COST_GAS = (
    (400, 3.1), (420, 2.64), (450, 2.1), (500, 1.47), (550, 1.07), (600, 0.79), (650, 0.59),
    (690, 0.36), (720, 0.24), (760, 0.38), (790, 0.32), (820, 0.3), (865, 0.29), (900, 0.37),
    (940, 1.6), (970, 0.49), (1000, 0.18), (1040, 0.18), (1130, 2.2), (1200, 0.3), (1270, 0.38),
    (1340, 1.5), (1400, 9.0), (1460, 2.1), (1500, 0.68), (1600, 0.1), (1700, 0.11), (1780, 1.1),
    (1850, 16.5), (1880, 12.5), (1940, 5.5), (2010, 3.2), (2060, 0.99), (2130, 0.06),
    (2200, 0.24), (2250, 0.15), (2300, 0.31), (2350, 0.72), (2400, 0.75), (2450, 1.81),
)  # fmt: skip
#: the same without gas absorption: scattering only, read from the bands above that gases
#: hardly touch
_HEIGHT_COST_CLEAR = (
    (400, 3.1), (420, 2.64), (450, 2.1), (500, 1.47), (550, 1.07), (600, 0.79), (650, 0.59),
    (690, 0.36), (865, 0.29), (1040, 0.18), (1600, 0.1), (2130, 0.06),
)  # fmt: skip


def _height_cost(centre_nm: float, gas: bool) -> float:
    """Share of the radiance at ``centre_nm`` that 100 m of height costs: the measured value,
    between two measured bands the larger of them, and beyond the ends the end's."""
    table = _HEIGHT_COST_GAS if gas else _HEIGHT_COST_CLEAR
    at = bisect_left(table, centre_nm, key=lambda row: row[0])
    if at < len(table) and table[at][0] == centre_nm:
        return table[at][1] / 100.0
    return max(percent for _, percent in table[max(at - 1, 0) : at + 1]) / 100.0


#: the run names the bands that one atmosphere height puts off by more than this
_HEIGHT_ERROR_SHARE = 0.01
#: elevation cells per pixel above which the run says what the ground cannot show
_CELLS_PER_PIXEL = 4.0
#: half-widths above which the flat frame's drop and tilt are stated, metres
_WIDE_M = 10_000.0
_EARTH_RADIUS_M = 6_371_000.0
#: points along each side of the image whose ground is looked at
_SAMPLES = 129
#: the run says so where ground outside the mesh hides more than this share of the sky
_HIDDEN_SKY_SHARE = 0.02
#: points of the view, posts and directions that the hidden sky is judged with
_SKY_POINTS, _SKY_POSTS, _SKY_DIRECTIONS = 25, 200_000, 32


_WIDER = (
    "Adding the terrain again with a larger margin (--margin-m, or margin_m) reads farther, "
    "where the elevation file goes that far."
)


@dataclass(frozen=True)
class Shading:
    """What can shade the image from outside it.

    Attributes:
        margin_m: how far towards the sun ground has to be read, metres.
        searched_m: how far towards the sun there is ground that was read, on every line from
            what is in view, up to 5 km; less where the file or its posts end.
        relief_m: highest ground looked at above the lowest ground in view.
    """

    margin_m: float
    searched_m: float
    relief_m: float

    @property
    def searched_all(self) -> bool:
        """Whether ground was read as far as a run looks, 5 km."""
        return self.searched_m >= SHADOW_LIMIT_M - 0.5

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
    #: largest share of the sky that ground outside the mesh hides over the view
    hidden_sky: float = 0.0

    def with_height_note(self, bands_nm: Sequence[float], gas: bool) -> RunGround:
        """With the warning, if any, that one atmosphere height puts some band off by more
        than 1 % of its radiance."""
        costs = []
        for centre in bands_nm:
            share = _height_cost(centre, gas) * self.off_mean_m / 100.0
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
            f"worst, and by more than 1 % at {named}{more} nm. Measured with a midlatitude "
            f"summer atmosphere, the sun 55 degrees from the zenith, looking straight down."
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
    def shadows_covered(self) -> bool:
        """Whether no ground beyond what was read can stand in the sun's way, as far as a run
        looks."""
        return self.shading.searched_all and self.shadow_note is None

    @property
    def shadow_note(self) -> str | None:
        """What to say where ground that was not read could shade the image: always where less
        than 5 km could be read towards the sun, else where the sun is low."""
        shading = self.shading
        if not shading.searched_all:
            rise = shading.searched_m * math.tan(math.radians(self.sun_elevation_deg))
            return (
                f"Shadows from outside the image may be missing: elevation was read only "
                f"{shading.searched_m:.0f} m towards the sun (the file or its posts end there, "
                f"or no more can be read at once). Ground farther off standing more than "
                f"{max(rise, 0.0):.0f} m above the lowest ground in view would shade it. {_WIDER}"
            )
        if not self.sun_elevation_deg < shading.missing_below_deg:
            return None
        return (
            f"Shadows from outside the image may be missing: elevation was read "
            f"{shading.searched_m:.0f} m towards the sun, and ground farther off standing "
            f"{shading.relief_m:.0f} m above the lowest ground in view would shade it at sun "
            f"elevations below {shading.missing_below_deg:.1f} degrees (the sun is at "
            f"{self.sun_elevation_deg:.1f}). {_WIDER}"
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
    ask for too much. Every post of ``surface`` within 5 km is looked at; ``searched_m``, how
    far ground was read on every line, is only recorded.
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
        swept = (near <= far) & (near <= SHADOW_LIMIT_M)
        rise = posts[:, 2] - low_z_m
        relief = max(relief, float(rise[swept].max(initial=0.0)))
        shades = swept & (rise >= near * slope)
        needed = max(needed, float(near[shades].max(initial=0.0)))
    # thinned posts are means, and the next post may stand a little higher
    margin = min(1.1 * needed + 2.0 * spacing, SHADOW_LIMIT_M) if needed > 0 else 0.0
    return Shading(margin, searched_m, relief)


def _cell_m(surface: TerrainSurface) -> float:
    """The larger spacing of the mesh's posts, metres."""
    return max(mesh_spacing_m(surface))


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
    """The box round ``box`` and ``box`` moved ``distance_m`` towards the azimuth (the sun's,
    or the camera's)."""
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
    """How far every line from ``box`` towards the sun stays on the mesh that was read, metres,
    up to the limit: the distance to the side it crosses first, from the corner nearest it."""
    unit = (math.sin(math.radians(azimuth)), math.cos(math.radians(azimuth)))
    x, y = surface.vertices_m[..., 0], surface.vertices_m[..., 1]
    # the sides of the mesh bend a little: take the innermost post of each
    low = (float(x[:, 0].max()), float(y[-1, :].max()))
    high = (float(x[:, -1].min()), float(y[0, :].min()))
    reach = SHADOW_LIMIT_M
    for axis in (0, 1):
        if abs(unit[axis]) < 1e-9:
            continue  # the lines never cross these sides
        ahead = unit[axis] > 0
        room = (high[axis] - box[axis + 2]) if ahead else (low[axis] - box[axis])
        reach = min(reach, room / unit[axis])
    return max(reach, 0.0)


def _hidden_sky(wide: TerrainSurface, mesh: TerrainSurface, points: FloatArray) -> float:
    """The largest share of the sky (of its light on a level surface) over some of ``points``
    that ground of ``wide`` outside ``mesh`` hides beyond what the mesh's own ground does.

    In each of a number of directions the horizon is the steepest post: ``sin^2`` of its
    elevation is the share of that sector's light below it. Ground that ``wide`` does not hold
    is not counted.
    """
    stride = max(1, math.ceil(math.sqrt(wide.filled.size / _SKY_POSTS)))
    posts = wide.vertices_m[::stride, ::stride].reshape(-1, 3)
    own = mesh.vertices_m[..., :2].reshape(-1, 2)
    inside = np.all((posts[:, :2] >= own.min(axis=0)) & (posts[:, :2] <= own.max(axis=0)), axis=1)
    near = 1.5 * _cell_m(wide) * stride  # closer posts say little of a horizon
    worst = 0.0
    for point in points[:: max(1, len(points) // _SKY_POINTS)]:
        east, north, up = (posts - point).T
        away = np.hypot(east, north)
        slope = np.clip(up, 0.0, None) / np.maximum(away, near)
        below = np.where(away >= near, slope**2 / (1 + slope**2), 0.0)
        turn = np.arctan2(east, north) / (2 * math.pi) % 1.0
        sector = np.minimum((turn * _SKY_DIRECTIONS).astype(np.int64), _SKY_DIRECTIONS - 1)
        everything = np.zeros(_SKY_DIRECTIONS)
        np.maximum.at(everything, sector, below)
        mine = np.zeros(_SKY_DIRECTIONS)
        np.maximum.at(mine, sector[inside], below[inside])
        worst = max(worst, float((everything - mine).mean()))
    return worst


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


def _seen_box(
    seen: tuple[float, float, float, float], camera: RenderCamera, surface: TerrainSurface
) -> tuple[float, float, float, float]:
    """The ground the image needs: what it sees, ``seen``, grown by half its size and 200 m,
    and towards the camera as far as ground of the relief read can stand in the line of sight."""
    x0, y0, x1, y1 = seen
    grow = 0.5 * max(x1 - x0, y1 - y0) + 200.0
    box = (x0 - grow, y0 - grow, x1 + grow, y1 + grow)
    east, north = (camera.position_m - np.asarray(camera.target_m))[:2]
    away = math.hypot(east, north)
    if away == 0.0:
        return box
    relief = float(np.ptp(surface.vertices_m[..., 2]))
    distance = min(away, relief * math.tan(math.radians(camera.view_zenith_deg)))
    return _union(box, _toward_sun(seen, math.degrees(math.atan2(east, north)), distance))


def load_run_ground(
    scene: SceneSpec,
    directory: Path,
    camera: Camera,
    sun: tuple[float, float],
    mesh_bounds: MeshBounds | None = None,
    margin_px: int = 0,
) -> RunGround:
    """The terrain of a run: ground for the frame, the objects and, towards the sun, the
    shadows, and what the image sees of it.

    Args:
        scene: the expanded terrain scene.
        directory: the scene document's directory.
        camera: the run's camera (without terrain).
        sun: ``(zenith_deg, azimuth_deg)``.
        mesh_bounds: extents of the meshes.
        margin_px: pixels traced beyond every side of the frame (a blurred run). The file has
            to reach what they see too; what the run says about the image is of the frame.

    Raises:
        TerrainError, ElevationFileError: as :func:`~orss.scene.terrain.load_terrain`.
        OutsideTerrainError: the camera looks at a point the file does not cover, or sees no
            ground.
    """
    ground = scene.ground
    assert isinstance(ground, TerrainGround)  # noqa: S101 - the caller looked
    zenith, azimuth = sun
    elevation = 90.0 - zenith
    traced = replace(
        camera, rows=camera.rows + 2 * margin_px, columns=camera.columns + 2 * margin_px
    )
    frame_box = _camera_box(traced)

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

    def margined() -> RenderCamera:
        # ``render`` with the traced margin: what has to be on the file
        rows, cols = camera.rows + 2 * margin_px, camera.columns + 2 * margin_px
        return replace(render, rows=rows, cols=cols)

    def past_edge() -> tuple[float, str] | None:
        x_at, y_at, z_at = render.position_m
        if z_at <= surface.height(x_at, y_at, outside_nan=True):
            return None  # under the ground: the renderer says so
        return frame_overhang(margined(), TerrainMesh(surface, np.asarray(render.target_m)))

    past = past_edge()
    if past is not None:  # hills may take a slanted ray past what was read for level ground
        x0, y0, x1, y1 = frame_box
        grow = 2.0 * past[0] + 200.0
        frame_box = (x0 - grow, y0 - grow, x1 + grow, y1 + grow)
        surface = read(frame_box)
        past = past_edge()
    if past is not None:
        raise FrameOutsideTerrainError(
            "ground.elevation",
            f"does not reach what the camera sees: {past_terrain_message(*past)}. "
            f"{PAST_TERRAIN_REMEDY}",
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
    far_ground: TerrainSurface | None = None
    for limit in (SHADOW_LIMIT_M, SHADOW_LIMIT_M / 2, SHADOW_LIMIT_M / 4, SHADOW_LIMIT_M / 8):
        try:
            wide = read(_union(frame_box, _toward_sun(in_view, azimuth, limit)))
        except (ElevationLimitError, TerrainError):
            continue  # too much to read at once, or holes out there: look less far
        searched = min(limit, _reached(wide, in_view, azimuth))  # less than 5 km: said
        shading = shading_reach(wide, in_view, low_z, zenith, azimuth, searched)
        far_ground = wide
        break
    # the mesh the run uses: round what is seen, with the shadow margin, and as fine as the
    # pixel asks. The smaller it is, the finer: the point below an oblique camera is left out.
    final = _seen_box(in_view, render, surface)
    if shading.margin_m > 0:
        final = _union(final, _toward_sun(in_view, azimuth, shading.margin_m))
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
        hidden_sky=0.0 if far_ground is None else _hidden_sky(far_ground, surface, seen),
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
    if (shoulder := coarse_shoulder(surface)) is not None:
        found.append(shoulder)
    if surface.filled_posts:
        found.append(f"{surface.filled_posts} missing posts of the elevation file were filled in")
    if surface.crs.datum != "WGS 84":
        found.append(
            f"the elevation file is on {surface.crs.datum}, taken as WGS 84 (they differ by "
            "about 1 to 2 m)"
        )
    if ground.shadow_note is not None:
        found.append(ground.shadow_note.rstrip("."))
    if ground.hidden_sky > _HIDDEN_SKY_SHARE:
        found.append(
            f"ground outside what the mesh holds hides up to {ground.hidden_sky:.0%} of the sky "
            "from parts of the image: the light that ground reflects, and the sky it blocks, "
            "are not in the image; set ground.elevation.extent_m to take it in"
        )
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
