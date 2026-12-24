"""Flat water in the path tracer (ADR-0009, WP-8.2; docs/science/physics/water.md).

A ray that meets the water surface is taken out of the batch and handled here:

* **Reflection.** Fresnel by the 24 angle nodes of ADR-0004, ``n`` and ``k`` of water. For a
  camera ray the mirrored ray is tested at once: if it leaves the scene, both nodes are recorded
  with the sky (and the sun's disc), so open water has no noise; if it meets an object, the path
  goes on with one node.
* **From below.** The ray is refracted by the one index 1.34 and followed to the first of bed
  or wall (:mod:`orss.render.water_bed`); the column gives what comes up: the sun where the bed
  sees it (through the surface, past the objects above and below), and the sky. For a camera
  ray every depth node, direction node and bottom spectrum is written, summed by pixel; after a
  bounce one of each, and one of the two parts, at random.

The symbols of water come after those of the materials (:meth:`WaterTrace.rows`): the
reflectance at the angle nodes; for each of :data:`TERMS` a spectrum for each depth and direction
node; and for each depth node and bottom spectrum the bounces between bottom and surface,
``rho / (1 - s rho)``, exact. A history of light from the bottom holds one term symbol and the
bounce symbol of the same depth node.

**Walls and slopes** (WP-8.9a). The column is that of level layers, so a surface of normal
``m`` takes ``m_z B_z + m_x B_x`` of the sun's light at its depth, ``m_x`` the part of ``m``
towards the sun. The uniform sky has no
``B_x``. On a wall the sky is that of the level bed of the wall's depth for the share ``w`` it
sees of the sky itself, and for the rest that of the bed beside it, with the path light of the
water between the two; the sun's likewise comes by way of the bed beside. On a slope the sky is
``m_z B_z``, but for a white bed in water that takes nothing, where it is all of ``B_z``
(:meth:`WaterTrace._camera_tilted`). All approximate (a level bed: exact).

Water that scatters also sends up light that never met the bottom (``P``): its history holds one
term symbol alone. Under the sky it has nodes of ``|u|`` like the other terms; under the sun it
has the full grid of directions, ``len(ALONG_NODES) x len(RADIAL_NODES)`` for each depth node,
whose symbols come after the bounces. ``P`` of the sun is gated by the sun on the surface where
the ray enters, not along the ray through the water (WP-8.11).

A mirror after a bounce shows the sun's disc without noise: it is written for every such path,
with the path's own weight, whatever the path goes on to do.

Light lit by water from the sun's mirror image is left out after a diffuse bounce, as for glass
without roughening (waves are WP-8.7).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.model import SkyBasis
from orss.errors import RenderError
from orss.render import glint
from orss.render.fresnel import ANGLE_NODES, fresnel_reflectance, node_reflectance, node_weights
from orss.render.histories import SYMBOL
from orss.render.materials import MAX_SYMBOLS, MaterialTable
from orss.render.streams import GLOSS as GLOSS_NUMBERS
from orss.render.streams import MIXTURE, ROULETTE, SPECULAR, uniform
from orss.render.tracer import MIRROR_DENSITY, _append, _Paths, _Surface
from orss.render.water import WATER_LABEL, Water
from orss.render.water_bed import Hit
from orss.render.water_column import (
    DEEPEST_NODE_M,
    DEPTH_NODES_M,
    RADIAL_NODES,
    REFRACTION_INDEX,
    SKY,
    SUN,
    depth_weights,
    direction_weights,
    facet_factor,
    refracted_cos,
    wall_sky_share,
)
from orss.render.water_solver import ALONG_NODES, water_column

if TYPE_CHECKING:
    from orss.render.layered import LayeredSurfaces
    from orss.render.scene import RenderScene
    from orss.render.tracer import _Recorder, _Tracer, _TruthSums

__all__ = [
    "TERMS",
    "WaterTrace",
    "scene_water_bytes",
    "water_records_per_pixel",
    "water_tile_bytes",
]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: the spectra of a node: light that never met the bottom (P) and light down to the bottom and
#: back up (B), under the sun and under a uniform sky
TERMS = ("sun_path", "sun_bottom", "sky_path", "sky_bottom")
_PATH, _BOTTOM = 0, 1
_N_DEPTHS, _N_DIRECTIONS = len(DEPTH_NODES_M), len(RADIAL_NODES)
#: the directions of the path light under the sun
_N_GRID = len(ALONG_NODES) * len(RADIAL_NODES)
#: of ``(q rho)`` in the sky's light on a slope that is not ``m_z B_z``: large, so that only a
#: white bed in water that takes nothing gives it
_SLOPE_POWER = 8
#: how far to either side of a wall the depths of the bed are read, m
_BESIDE_M = 1e-6
#: camera hits handled at a time, so that memory does not grow with the batch
_CHUNK = 1 << 12


class _Gathered(NamedTuple):
    """The histories of hits on tilted surfaces over some depths: for each, its pixel's group,
    depth and direction node, its own spectrum, that of the bed beside (by number), and a sum
    over the hits of their share times a number of each."""

    grouped: _Paths
    depth: IntArray
    direction: IntArray
    own: IntArray
    other: IntArray
    summed: Callable[[np.ndarray], FloatArray]


def water_records_per_pixel(
    spectra_per_pixel: int, scatters: bool = False, sloping: bool = False
) -> int:
    """The most (history, pixel) pairs that the camera hits of one pixel of level water write,
    dimensionless: for each of the four depth nodes, four direction nodes and each bottom
    spectrum the pixel sees (1 for a plain material, the number of its materials for a layered
    one), one of the sun and one of the sky; and the two angle nodes of the reflection. A pixel
    across a step or an edge of the bottom's zones can write twice as many; reflected objects
    and paths after a bounce add records as any surface does.

    Water that scatters adds its path light: for each of the four depth nodes, 16 direction
    nodes of the sun and 4 of the sky. A sloping bed writes four more histories of the bottom
    for each node and each of the spectra, six in water that scatters; a pixel that sees a wall
    does too, which is not counted here."""
    bed = 2 + (6 if scatters else 4) * spectra_per_pixel if sloping else 2
    return bed * 4 * 4 * spectra_per_pixel + 2 + (4 * (16 + 4) if scatters else 0)


#: bytes a pair takes apart from its channels, and for each of them; fitted, see
#: :func:`water_tile_bytes`
_PAIR_BYTES = 100
_PAIR_CHANNEL_BYTES = 110


def water_tile_bytes(
    pixels: int,
    n_sky_bases: int,
    spectra_per_pixel: int,
    n_wavelengths: int,
    scatters: bool = False,
    walled: bool = False,
    sloping: bool = False,
) -> int:
    """What water adds to the peak memory of a tile, bytes: ``pixels`` (those that see water)
    times :func:`water_records_per_pixel` times
    ``_PAIR_BYTES + _PAIR_CHANNEL_BYTES * (1 + n_sky_bases)``, and the table of water spectra
    over ``n_wavelengths``. To be added to :func:`~orss.render.renderer.tile_bytes`.

    Fitted to the peak resident memory, water less none, of 128 x 128 pixels of level water,
    64 samples, 421 wavelengths, on macOS: 175 MB with 1 sky basis and 595 MB with 8.
    """
    records = pixels * water_records_per_pixel(spectra_per_pixel, scatters, sloping)
    pairs = records * (_PAIR_BYTES + _PAIR_CHANNEL_BYTES * (1 + n_sky_bases))
    rows = ANGLE_NODES + (len(TERMS) * _N_DIRECTIONS + spectra_per_pixel) * _N_DEPTHS
    if scatters:
        rows += _N_GRID * _N_DEPTHS
    if walled:
        rows += (_N_DIRECTIONS + 3 * spectra_per_pixel) * _N_DEPTHS
    return pairs + rows * n_wavelengths * 8


def scene_water_bytes(scene: RenderScene, pixels: int, n_sky_bases: int, n_wavelengths: int) -> int:
    """:func:`water_tile_bytes` of a tile of ``pixels`` of ``scene``, taken to see water in
    every pixel; 0 without water. The bottom's materials say how many spectra a pixel sees."""
    water = scene.water
    if water is None:
        return 0
    return water_tile_bytes(
        pixels,
        n_sky_bases,
        bottom_spectra(scene),
        n_wavelengths,
        water.optics.scatters,
        water.bed.walled,
        water.bed.slope is not None,
    )


def bed_spectra(scene: RenderScene) -> int:
    """The bottom spectra of a water with walls or a sloping bed, over which a bounce under it
    writes; 0 for a level bed without walls, and without water."""
    water = scene.water
    if water is None or not (water.bed.walled or water.bed.slope is not None):
        return 0
    found: set[int] = set()
    for material in _bed_materials(water):
        rows = [material]
        layered = scene.layered
        if layered is not None and layered.entry_of[material] >= 0:
            entry = layered.entries[layered.entry_of[material]]
            rows = [material] if entry.mixed else [int(r) for r in entry.materials]
        found |= {int(scene.materials.first[r]) for r in rows}
        found |= {int(scene.materials.second[r]) for r in rows if scene.materials.mix[r] > 0}
    return len(found)


def bottom_spectra(scene: RenderScene) -> int:
    """The most spectra a pixel of the scene's water can see on its bottom."""
    water = scene.water
    assert water is not None  # noqa: S101
    spectra = 1
    for material in _bed_materials(water):
        rows = [material]
        layered = scene.layered
        if layered is not None and layered.entry_of[material] >= 0:
            entry = layered.entries[layered.entry_of[material]]
            rows = [material] if entry.mixed else [int(r) for r in entry.materials]
        symbols = {int(scene.materials.first[r]) for r in rows}
        symbols |= {int(scene.materials.second[r]) for r in rows if scene.materials.mix[r] > 0}
        spectra = max(spectra, len(symbols))
    return spectra


@dataclass(frozen=True, eq=False)
class WaterTrace:
    """What the tracer needs of a :class:`~orss.render.water.Water` in one render."""

    water: Water
    sun: FloatArray
    sun_zenith_deg: float
    #: ``(bases,)``: what each sky basis sends into the water, as a share of a uniform sky's
    sky_weight: FloatArray
    #: symbol of each spectrum that the bottom can show
    bottom_symbols: IntArray
    #: symbol of the first water spectrum: the first after the materials'
    first_symbol: int
    #: material and class of the surface in the truth
    material_label: int
    class_label: int
    materials: MaterialTable
    layered: LayeredSurfaces | None
    origin_xy_m: FloatArray
    #: threads that may solve the water's column: the run's workers
    threads: int = 1

    @classmethod
    def build(
        cls,
        water: Water,
        sun: FloatArray,
        sun_zenith_deg: float,
        sky: Sequence[SkyBasis],
        materials: MaterialTable,
        layered: LayeredSurfaces | None,
        origin_m: np.ndarray,
        material_names: Sequence[str],
        classes: Sequence[str],
        threads: int = 1,
    ) -> WaterTrace:
        """For one render."""
        rows = set(_bed_materials(water))
        for material in list(rows):
            if layered is not None and layered.entry_of[material] >= 0:
                entry = layered.entries[layered.entry_of[material]]
                if not entry.mixed:
                    rows.update(int(r) for r in entry.materials)
        symbols = {int(materials.first[r]) for r in rows}
        symbols |= {int(materials.second[r]) for r in rows if materials.mix[r] > 0}
        bottom = np.array(sorted(symbols), np.int64)
        out = cls(
            water,
            sun,
            sun_zenith_deg,
            _sky_weights(sky),
            bottom,
            materials.n_symbols,
            list(material_names).index(WATER_LABEL),
            list(classes).index(WATER_LABEL),
            materials,
            layered,
            np.asarray(origin_m[:2], np.float64),
            threads,
        )
        if out.first_symbol + out.n_rows > MAX_SYMBOLS:
            raise RenderError("too many spectra for a scene with water")
        return out

    @property
    def n_rows(self) -> int:
        """Water spectra, after the materials'."""
        grid = _N_GRID if self.scatters else 0
        per_depth = len(TERMS) * _N_DIRECTIONS + len(self.bottom_symbols) + grid
        if self.water.bed.walled:  # the sun's B_x, and the bed beside tilted surfaces
            per_depth += _N_DIRECTIONS + 3 * len(self.bottom_symbols)
        return ANGLE_NODES + per_depth * _N_DEPTHS

    @property
    def scatters(self) -> bool:
        return self.water.optics.scatters

    def _sun_path_symbol(self, depth: np.ndarray, direction: np.ndarray) -> np.ndarray:
        """Of the path light under the sun, at a node of the full grid."""
        first = self._bounce_symbol(np.asarray(_N_DEPTHS), np.asarray(0))
        return np.asarray(first + depth * _N_GRID + direction)

    def _tilt_rows(self) -> int:
        """The first row of the two spectra of tilted surfaces."""
        grid = _N_GRID if self.scatters else 0
        per_depth = len(TERMS) * _N_DIRECTIONS + len(self.bottom_symbols) + grid
        return ANGLE_NODES + per_depth * _N_DEPTHS

    def _across_symbol(self, depth: np.ndarray, direction: np.ndarray) -> np.ndarray:
        """Of the sun's ``B_x``."""
        first = self.first_symbol + self._tilt_rows()
        return np.asarray(first + depth * _N_DIRECTIONS + direction)

    def _beside_symbol(self, kind: int, depth: np.ndarray, spectrum: np.ndarray) -> np.ndarray:
        """Of the bounces above a bed of ``spectrum`` beside a tilted surface: ``kind`` 0 is
        ``1 / (1 - s rho)``, 1 is ``q rho / (1 - s rho)`` and 2, that of the sky on a slope, is
        ``(q rho)^8 / (1 - s rho)``."""
        first = self.first_symbol + self._tilt_rows() + _N_DEPTHS * _N_DIRECTIONS
        number = (kind * _N_DEPTHS + depth) * len(self.bottom_symbols) + spectrum
        return np.asarray(first + number)

    def _symbol(self, term: int, depth: np.ndarray, direction: np.ndarray) -> np.ndarray:
        number = (term * _N_DEPTHS + depth) * _N_DIRECTIONS + direction
        return np.asarray(self.first_symbol + ANGLE_NODES + number)

    def _bounce_symbol(self, depth: np.ndarray, spectrum: np.ndarray) -> np.ndarray:
        """``spectrum`` numbers the entries of ``bottom_symbols``."""
        first = self.first_symbol + ANGLE_NODES + len(TERMS) * _N_DEPTHS * _N_DIRECTIONS
        return np.asarray(first + depth * len(self.bottom_symbols) + spectrum)

    def rows(self, wavelength_nm: np.ndarray, table: np.ndarray) -> FloatArray:
        """``(n_rows, W)``: the water's spectra, given the materials' ``table`` ``(symbols, W)``
        (for the bounces). NaN where the water, or a row's bottom spectrum, is unknown."""
        column = water_column(
            self.water.optics, wavelength_nm, self.sun_zenith_deg, threads=self.threads
        )
        _, n, k = self.water.optics.evaluate(wavelength_nm)
        nodes = np.full((ANGLE_NODES, len(wavelength_nm)), np.nan)
        known = np.isfinite(n) & np.isfinite(k)
        nodes[:, known] = node_reflectance(n[known], k[known])
        transmission = column.transmission_nadir
        out = np.empty((self.n_rows, len(wavelength_nm)))
        out[:ANGLE_NODES] = nodes
        end = ANGLE_NODES + len(TERMS) * _N_DEPTHS * _N_DIRECTIONS
        terms = out[ANGLE_NODES:end].reshape(len(TERMS), _N_DEPTHS, _N_DIRECTIONS, -1)
        for channel, first in ((SUN, 0), (SKY, 2)):
            terms[first + _BOTTOM] = transmission * column.b_z[channel]
        terms[_PATH] = 0.0  # the sun's path light is on the grid, below
        terms[2 + _PATH] = transmission * column.p_sky
        rho = table[self.bottom_symbols]
        grid = end + _N_DEPTHS * len(self.bottom_symbols)
        bounces = rho[None] / (1.0 - column.s[:, None, :] * rho[None])
        out[end:grid] = bounces.reshape(-1, len(wavelength_nm))
        if self.scatters:
            assert column.p_sun is not None  # noqa: S101 - water_column solved it
            path = out[grid : self._tilt_rows()].reshape(_N_DEPTHS, _N_GRID, -1)
            for depth in range(_N_DEPTHS):  # one depth at a time: the table is float32
                path[depth] = transmission * column.p_sun[depth]
        if self.water.bed.walled:
            first = self._tilt_rows()
            side = first + _N_DEPTHS * _N_DIRECTIONS
            across = (transmission * column.b_x[SUN]).reshape(-1, len(wavelength_nm))
            out[first:side] = across
            beside = 1.0 / (1.0 - column.s[:, None, :] * rho[None])
            # what the water takes of light on its way from the bed to a wall: s at the depth
            # over s at no depth, at most 1 (scattering alone must not add light)
            kept = np.minimum(column.s / column.s[0], 1.0)
            reflected = kept[:, None, :] * rho[None] * beside
            slope = (kept[:, None, :] * rho[None]) ** _SLOPE_POWER * beside
            out[side:] = np.concatenate([beside, reflected, slope]).reshape(-1, len(wavelength_nm))
        return out

    # -- geometry ---------------------------------------------------------------------------

    def covers(self, surface: _Surface) -> NDArray[np.bool_]:
        """Which hits are on the water surface."""
        wet: NDArray[np.bool_] = surface.instance < 0
        if self.water.outline is not None and wet.any():
            at = np.flatnonzero(wet)
            inside = self.water.outline.evaluate(surface.point[at, :2] + self.origin_xy_m)
            wet = wet.copy()
            wet[at] = inside > 0
        return wet

    def bottom_point(self, point: FloatArray, direction: np.ndarray) -> tuple[FloatArray, Hit]:
        """``(bottom, hit)`` of rays ``direction`` (downwards, in air) refracted at ``point``
        on the surface (both relative to the render's origin): where they stop, on the bed or
        on a wall."""
        d = direction.astype(np.float64)
        cos_air = np.clip(-d[:, 2] / np.linalg.norm(d, axis=1), 0.0, 1.0)
        cos_water = refracted_cos(cos_air)
        # horizontal travel for each metre of depth (Snell's law)
        step = d[:, :2] / (np.linalg.norm(d, axis=1) * REFRACTION_INDEX * cos_water)[:, None]
        hit = self.water.bed.cast(point[:, :2] + self.origin_xy_m, step)
        bottom = point.copy()
        bottom[:, :2] += step * hit.depth_m[:, None]
        bottom[:, 2] -= hit.depth_m
        return bottom, hit

    def shares(self, material: IntArray, xy_world_m: FloatArray) -> FloatArray:
        """``(n, bottom spectra)``: the share of each spectrum at the bottom points."""
        table = self.materials
        out = np.zeros((len(material), len(self.bottom_symbols)))
        plain = np.ones(len(material), bool)
        parts = []
        if self.layered is not None:
            parts = self.layered.fractions(material, xy_world_m)
            for at, _, _, _, _ in parts:
                if not self.layered.entries[self.layered.entry_of[material[at[0]]]].mixed:
                    plain[at] = False

        def add(at: np.ndarray, row: int, fraction: np.ndarray) -> None:
            mix = float(table.mix[row])
            for symbol, part in ((table.first[row], 1.0 - mix), (table.second[row], mix)):
                if part > 0:
                    column = np.searchsorted(self.bottom_symbols, symbol)
                    out[at, column] += fraction * part

        for row in np.unique(material[plain]):
            at = np.flatnonzero(plain & (material == row))
            add(at, int(row), np.ones(len(at)))
        for at, rows, fractions, _, _ in parts:
            if not plain[at[0]]:
                for row, fraction in zip(rows, fractions, strict=True):
                    add(at, int(row), fraction)
        return out

    def sunlit_bottom(self, tracer: _Tracer, bottom: FloatArray, hit: Hit) -> NDArray[np.bool_]:
        """Whether the sun reaches the bottom points: up the refracted ray to the surface, past
        the bed and the walls, then on to the sun. Objects block both stretches."""
        n = len(bottom)
        lit = np.full(n, self.sun[2] > 0)
        if not lit.any():
            return lit
        horizontal = self.sun[:2] / REFRACTION_INDEX
        up = float(refracted_cos(self.sun[2]))
        towards = np.array([horizontal[0], horizontal[1], up])
        depth = hit.depth_m
        length = depth / up
        exit_point = bottom + towards * length[:, None]
        exit_point[:, 2] = self.water.level_m
        # a surface turned from the sun, or one that a wall or the bed hides from it
        lit &= hit.normal @ towards > 0
        if self.water.bed.walled:
            lit &= ~self.water.bed.blocked(
                bottom[:, :2] + self.origin_xy_m, depth, hit.normal, horizontal / up
            )
        geometry = tracer.scene.geometry
        if not len(geometry.instance_id):
            return lit
        normal = np.broadcast_to(np.array([0.0, 0.0, 1.0], np.float32), (n, 3))
        off = np.ascontiguousarray(hit.normal, np.float32)
        at = np.flatnonzero(lit)
        if geometry.bounds()[0][2] < self.water.level_m:  # something is under the water
            direction = np.ascontiguousarray(np.broadcast_to(towards, (len(at), 3)), np.float32)
            origin = tracer.spawn(bottom[at], off[at], direction)
            found = tracer.scene.intersector.intersect(origin, direction)
            lit[at[found.index[found.t < length[at][found.index]]]] = False
            at = np.flatnonzero(lit)
        if len(at):
            direction = np.ascontiguousarray(np.broadcast_to(self.sun, (len(at), 3)), np.float32)
            origin = tracer.spawn(exit_point[at], normal[at], direction)
            lit[at[tracer.scene.intersector.occluded(origin, direction)]] = False
        return lit

    def _beside(
        self, tracer: _Tracer, on_wall: FloatArray, hit: Hit
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """``(shares, sunlit, depth)`` of the bed in front of points ``on_wall``: the spectra it
        shows ``(n, bottom spectra)``, the share ``(n,)`` of what the wall sees of it that the
        sun reaches, and its depth ``(n,)``, m.

        A point ``h`` above the floor of a long straight wall sees the share ``h / hypot(h, L)``
        of its light on the floor from beyond ``L`` in front (the view factor of a strip). ``L``
        is the length of the wall's own shadow, ``height * max(0, -m . step)``, ``step`` the
        horizontal travel towards the sun for each metre risen in the water and ``height`` the
        floor less the top of the wall. The floor's material, and whether objects or other walls
        shade it, are read at one place, ``hypot(h, L)`` in front: of a floor of two materials
        the one there counts. ``depth`` is that of the bed there: the sun that the floor sends
        to the wall has gone all the way down to it, so its ``B_z`` is that of this depth.
        """
        bed = self.water.bed
        xy = on_wall[:, :2] + self.origin_xy_m
        out = hit.normal[:, :2]
        floor = bed.vertical(xy + _BESIDE_M * out).depth_m
        top = bed.vertical(xy - _BESIDE_M * out).depth_m
        height = np.maximum(floor - hit.depth_m, 0.0)
        step = self.sun[:2] / (REFRACTION_INDEX * float(refracted_cos(self.sun[2])))
        shadow = np.maximum(floor - top, 0.0) * np.maximum(-(out @ step), 0.0)
        reach = np.hypot(height, shadow)
        seen = np.divide(height, reach, out=np.zeros_like(height), where=reach > 0)
        away = np.maximum(reach, _BESIDE_M)
        narrow = np.arange(len(xy))
        for _ in range(8):  # nearer, where the water is too narrow for that
            there = xy[narrow] + away[narrow, None] * out[narrow]
            narrow = narrow[bed.vertical(there).depth_m < hit.depth_m[narrow]]
            if not len(narrow):
                break
            away[narrow] /= 2.0
        place = bed.vertical(xy + away[:, None] * out)
        # in a crack narrower than 1/256 of that, the place is up on the far side: the floor
        # that a wall sees is never above the point of the wall itself
        depth = np.maximum(place.depth_m, hit.depth_m)
        point = on_wall.copy()
        point[:, :2] += away[:, None] * out
        point[:, 2] += hit.depth_m - depth
        lit = self.sunlit_bottom(tracer, point, place)
        return self.shares(place.material, xy + away[:, None] * out), seen * lit, depth

    def direction_nodes(self, direction: np.ndarray) -> tuple[IntArray, FloatArray]:
        """Nodes and weights of the light seen along the rays ``direction`` (in air, down):
        ``u = n sin(theta)`` in the water is the horizontal part of the direction to the viewer."""
        o = -direction.astype(np.float64)
        o = o / np.linalg.norm(o, axis=1, keepdims=True)
        along, across = self._plane(o)
        return direction_weights(RADIAL_NODES, None, along, across)

    def sun_direction_nodes(self, direction: np.ndarray) -> tuple[IntArray, FloatArray]:
        """:meth:`direction_nodes` on the grid of the sun's path light, 16 for each ray."""
        o = -direction.astype(np.float64)
        o = o / np.linalg.norm(o, axis=1, keepdims=True)
        along, across = self._plane(o)
        return direction_weights(ALONG_NODES, RADIAL_NODES, along, across)

    def _plane(self, o: FloatArray) -> tuple[FloatArray, FloatArray]:
        """``(along, across)`` the sun's plane of the horizontal part of ``o``."""
        toward = self.sun[:2]
        length = np.linalg.norm(toward)
        e = toward / length if length > 1e-9 else np.array([1.0, 0.0])
        return o[:, 0] * e[0] + o[:, 1] * e[1], o[:, 0] * e[1] - o[:, 1] * e[0]

    # -- the step ---------------------------------------------------------------------------

    def step(
        self,
        tracer: _Tracer,
        paths: _Paths,
        surface: _Surface,
        recorder: _Recorder,
        truth: _TruthSums,
        bounce: int,
    ) -> _Paths:
        """Record what the water at these hits sends back; returns the mirrored paths that go on."""
        d = paths.direction.astype(np.float64)
        cos_view = np.clip(-d[:, 2] / np.linalg.norm(d, axis=1), 0.0, 1.0)
        point = surface.point
        mirrored = paths.direction * np.array([1.0, 1.0, -1.0], np.float32)
        up = np.broadcast_to(np.array([0.0, 0.0, 1.0], np.float32), d.shape)
        origin = tracer.spawn(point, up, mirrored)
        low, t = node_weights(cos_view)
        if bounce == 0:
            sun = np.broadcast_to(tracer.sun32, d.shape)
            lit = np.full(len(d), tracer.sun32[2] > 0)
            if len(tracer.scene.geometry.instance_id):
                lit &= ~tracer.scene.intersector.occluded(
                    tracer.spawn(point, up, sun), np.ascontiguousarray(sun, np.float32)
                )
            truth.water_hit(
                paths.pixel // truth.groups, point, lit, self.material_label, self.class_label
            )
            for start in range(0, len(d), _CHUNK):
                part = np.arange(start, min(start + _CHUNK, len(d)))
                self._camera_below(
                    tracer, recorder, paths.take(part), point[part], cos_view[part], lit[part]
                )
            hidden = np.zeros(len(d), bool)
            if len(tracer.scene.geometry.instance_id):
                hidden = tracer.scene.intersector.occluded(origin, mirrored)
            self._camera_reflection(
                tracer, recorder, paths, np.flatnonzero(~hidden), mirrored, low, t
            )
            go = np.flatnonzero(hidden)
            upper = uniform(paths.stream[go], bounce, SPECULAR)[:, 0] < t[go]
            return self._reflected(
                tracer, paths, go, origin, mirrored, low[go] + upper, paths.weight[go]
            )
        # after a bounce: one part, one node, at random
        numbers = uniform(paths.stream, bounce, SPECULAR, 3).astype(np.float64)
        chance = np.clip(fresnel_reflectance(cos_view, REFRACTION_INDEX), 0.1, 0.9)
        mirror = numbers[:, 0] < chance
        below = np.flatnonzero(~mirror)
        if below.size:
            self._bounced_below(
                tracer,
                recorder,
                paths.take(below),
                point[below],
                cos_view[below],
                (1.0 / (1.0 - chance[below])),
                numbers[below, 1:],
                bounce,
            )
        if not paths.diffused.all():  # the sun's disc, seen through mirrors only
            self._disc(
                tracer, recorder, paths, np.flatnonzero(~paths.diffused), mirrored, origin, low, t
            )
        go = np.flatnonzero(mirror)
        weight = paths.weight[go] / chance[go].astype(np.float32)
        if bounce >= tracer.settings.roulette_from:
            survive = (
                uniform(paths.stream[go], bounce, ROULETTE)[:, 0]
                < tracer.settings.roulette_survival
            )
            go, weight = go[survive], weight[survive]
            weight = weight / np.float32(tracer.settings.roulette_survival)
        upper = numbers[go, 1] < t[go]
        return self._reflected(tracer, paths, go, origin, mirrored, low[go] + upper, weight)

    def _reflected(
        self,
        tracer: _Tracer,
        paths: _Paths,
        go: IntArray,
        origin: np.ndarray,
        mirrored: np.ndarray,
        node: np.ndarray,
        weight: np.ndarray,
    ) -> _Paths:
        """The paths ``go`` mirrored by the surface, with the reflectance at one angle node."""
        symbols, length, key = _append(
            paths.symbols[go],
            paths.length[go],
            paths.key[go],
            self.first_symbol + node.astype(np.int64),
            tracer.keys,
        )
        return _Paths(
            paths.pixel[go],
            origin[go],
            mirrored[go],
            weight.astype(np.float32),
            key,
            symbols,
            length,
            np.full(len(go), MIRROR_DENSITY, np.float32),
            paths.stream[go],
            paths.diffused[go],
            np.ones(len(go), bool),
            None if paths.split is None else paths.split[go],
            None if paths.extra is None else paths.extra[go],
        )

    def _write(
        self,
        tracer: _Tracer,
        recorder: _Recorder,
        paths: _Paths,
        index: np.ndarray,
        symbols: Sequence[np.ndarray],
        channel: int,
        weight: np.ndarray,
    ) -> None:
        """Records of the paths ``index`` with ``symbols`` appended; ``weight`` ``(n, k)``."""
        if not len(index):
            return
        names, length, key = paths.symbols[index], paths.length[index], paths.key[index]
        for symbol in symbols:
            names, length, key = _append(names, length, key, symbol, tracer.keys)
        recorder.add(
            paths.pixel[index],
            key,
            names,
            length,
            channel,
            weight.astype(np.float32),
            None if paths.split is None else paths.split[index],
        )

    def _camera_reflection(
        self,
        tracer: _Tracer,
        recorder: _Recorder,
        paths: _Paths,
        open_sky: IntArray,
        mirrored: np.ndarray,
        low: IntArray,
        t: FloatArray,
    ) -> None:
        """Both angle nodes of the mirrored sky, and of the sun's disc."""
        if tracer.sky:
            tracer.count_edge(1, mirrored[open_sky], mirrored[open_sky])
            seen = tracer.sky_values(mirrored[open_sky], np.ones(len(open_sky), bool))
            sky = seen * (paths.weight[open_sky][:, None] / tracer.settings.samples_per_pixel)
            for step, share in ((0, 1.0 - t), (1, t)):
                symbol = self.first_symbol + low[open_sky] + step
                self._write(
                    tracer, recorder, paths, open_sky, [symbol], 1, sky * share[open_sky, None]
                )
        self._disc(tracer, recorder, paths, open_sky, mirrored, None, low, t)

    def _disc(
        self,
        tracer: _Tracer,
        recorder: _Recorder,
        paths: _Paths,
        rows: IntArray,
        mirrored: np.ndarray,
        origin: np.ndarray | None,
        low: IntArray,
        t: FloatArray,
    ) -> None:
        """The sun's disc where the mirror of the rows ``rows`` shows it; ``origin``: test there
        that nothing hides it (None: known to be clear)."""
        radius = tracer.settings.sun_radius_deg
        if radius <= 0 or self.sun[2] <= 0 or not len(rows):
            return
        d = mirrored[rows].astype(np.float64)
        chord = np.linalg.norm(d / np.linalg.norm(d, axis=1, keepdims=True) - self.sun, axis=1)
        inside = rows[chord <= 2.0 * np.sin(np.radians(radius) / 2)]
        if origin is not None and len(inside) and len(tracer.scene.geometry.instance_id):
            inside = inside[~tracer.scene.intersector.occluded(origin[inside], mirrored[inside])]
        if not len(inside):
            return
        value = paths.weight[inside].astype(np.float64) * (
            glint.disc_radiance_factor(radius) / tracer.settings.samples_per_pixel
        )
        for step, share in ((0, 1.0 - t), (1, t)):
            symbol = self.first_symbol + low[inside] + step
            self._write(
                tracer, recorder, paths, inside, [symbol], 0, (value * share[inside])[:, None]
            )

    def _below(
        self, tracer: _Tracer, paths: _Paths, point: FloatArray, cos_view: FloatArray
    ) -> tuple[
        IntArray,
        FloatArray,
        IntArray,
        FloatArray,
        FloatArray,
        NDArray[np.bool_],
        tuple[FloatArray, FloatArray],
        tuple[FloatArray, FloatArray, FloatArray],
    ]:
        """``(depth nodes, weights, direction nodes, weights, bottom shares, sunlit,
        (m_z, m_x), (beside shares, beside sunlit, beside depth))``, ``m_x`` the part of the
        surface's normal towards the sun; the last three of :meth:`_beside`, for surfaces that
        are not level."""
        bottom, hit = self.bottom_point(point, paths.direction)
        shares = self.shares(hit.material, bottom[:, :2] + self.origin_xy_m)
        shares[hit.depth_m > DEEPEST_NODE_M] = 0.0  # no bottom there
        lit = self.sunlit_bottom(tracer, bottom, hit)
        depth_node, depth_weight = depth_weights(hit.depth_m)
        direction_node, direction_weight = self.direction_nodes(paths.direction)
        length = np.linalg.norm(self.sun[:2])
        towards = self.sun[:2] / length if length > 1e-9 else np.zeros(2)
        tilt = hit.normal[:, 2], hit.normal[:, :2] @ towards
        # a tilted bed is its own neighbour; a wall has the bed in front of it
        beside_shares, beside_lit = shares, lit.astype(np.float64)
        beside_m = hit.depth_m
        walls = np.flatnonzero(hit.wall)
        if len(walls):
            beside_shares, beside_m = shares.copy(), hit.depth_m.copy()
            beside_shares[walls], beside_lit[walls], beside_m[walls] = self._beside(
                tracer,
                bottom[walls],
                Hit(hit.depth_m[walls], hit.material[walls], hit.normal[walls], hit.wall[walls]),
            )
        nodes = depth_node, depth_weight, direction_node, direction_weight
        return *nodes, shares, lit, tilt, (beside_shares, beside_lit, beside_m)

    def _camera_below(
        self,
        tracer: _Tracer,
        recorder: _Recorder,
        paths: _Paths,
        point: FloatArray,
        cos_view: FloatArray,
        lit_surface: NDArray[np.bool_],
    ) -> None:
        """Every node and bottom spectrum of camera hits, summed by pixel before the records."""
        depth_node, depth_weight, node, weight, shares, lit, (m_z, m_x), beside = self._below(
            tracer, paths, point, cos_view
        )
        n_s = len(self.bottom_symbols)
        hit, spectrum = np.nonzero(shares)
        facet = paths.weight * facet_factor(cos_view) / tracer.settings.samples_per_pixel
        # (hit and spectrum, depth node, direction node)
        both = depth_weight[hit][:, :, None] * weight[hit][:, None, :]
        both *= (facet[hit] * shares[hit, spectrum])[:, None, None]
        number = (
            (paths.pixel[hit][:, None, None] * _N_DEPTHS + depth_node[hit][:, :, None])
            * _N_DIRECTIONS
            + node[hit][:, None, :]
        ) * n_s + spectrum[:, None, None]
        found, place = np.unique(number.ravel(), return_inverse=True)

        def summed(scale: np.ndarray) -> FloatArray:
            return np.bincount(
                place, weights=(both * scale[:, None, None]).ravel(), minlength=len(found)
            )

        # a level surface: m_z is 1 and m_x 0, exactly
        total = summed(m_z[hit])
        sun = summed(lit[hit] * m_z[hit])
        rest, symbol = np.divmod(found, n_s)
        rest, direction = np.divmod(rest, _N_DIRECTIONS)
        pixel, depth = np.divmod(rest, _N_DEPTHS)
        grouped = _fresh(pixel)
        everyone = np.arange(len(found))
        sky = total[:, None] * self.sky_weight[None, :]
        bounce = self._bounce_symbol(depth, symbol)
        sun_b, sky_b = (self._symbol(t + _BOTTOM, depth, direction) for t in (0, 2))
        records = [(sun_b, bounce, 0, sun[:, None], everyone), (sky_b, bounce, 1, sky, everyone)]
        for term, factor, channel, value, rows in records:
            if value.shape[1]:
                factors = [term[rows], factor[rows]]
                self._write(tracer, recorder, grouped, rows, factors, channel, value[rows])
        tilted = np.flatnonzero(m_z[hit] != 1.0)  # walls or a slope: the rest of their light
        if len(tilted):
            self._camera_tilted(
                tracer,
                recorder,
                paths,
                (facet[hit] * shares[hit, spectrum])[tilted],
                hit[tilted],
                spectrum[tilted],
                (depth_node, depth_weight),
                (node, weight),
                lit,
                (m_z, m_x),
                beside,
            )
        if not self.scatters:
            return
        # light that never met the bottom: it needs no bottom spectrum, nor a bottom
        facet = paths.weight * facet_factor(cos_view) / tracer.settings.samples_per_pixel
        sun_node, sun_weight = self.sun_direction_nodes(paths.direction)
        sun_value = facet * lit_surface
        if self.sun[2] > 0:
            self._camera_path(
                tracer,
                recorder,
                paths,
                depth_node,
                depth_weight,
                sun_node,
                sun_weight,
                sun_value[:, None],
                0,
            )
        if len(self.sky_weight):
            self._camera_path(
                tracer,
                recorder,
                paths,
                depth_node,
                depth_weight,
                node,
                weight,
                facet[:, None] * self.sky_weight[None, :],
                1,
            )

    def _camera_tilted(
        self,
        tracer: _Tracer,
        recorder: _Recorder,
        paths: _Paths,
        value: FloatArray,
        hit: IntArray,
        spectrum: IntArray,
        depths: tuple[IntArray, FloatArray],
        directions: tuple[IntArray, FloatArray],
        lit: NDArray[np.bool_],
        tilt: tuple[FloatArray, FloatArray],
        beside: tuple[FloatArray, FloatArray, FloatArray],
    ) -> None:
        """What camera hits on a surface that is not level get besides ``m_z B_z``: the sun's
        ``m_x B_x``, on a wall

            sky  w B_z(d) / (1 - s(d) rho)
                 + (1 - w) [q(D) rho B_z(D) / (1 - s(D) rho) + P(D) - P(d)]
            sun  (1 - w) q(D) rho g B_z(D) / (1 - s(D) rho),

        and on a slope the sky's ``(1 - m_z) (q(d) rho)^8 B_z(d) / (1 - s(d) rho)``.
        ``w`` of :func:`~orss.render.water_column.wall_sky_share`, ``rho`` the reflectance of
        the bed beside, ``g`` the share of it that the sun reaches, ``d`` the surface's depth,
        ``D`` that of the bed beside, ``P`` the path light of the sky; times the surface's own
        reflectance. ``value``, ``hit`` and ``spectrum`` are of the pairs (hit, own
        spectrum)."""
        (m_z, m_x), (shares, beside_lit, beside_m) = tilt, beside
        n_s = len(self.bottom_symbols)
        w = wall_sky_share()
        node, weight = directions
        pairs = np.nonzero(shares[hit])

        def gathered(
            depth_node: IntArray,
            depth_weight: FloatArray,
            pair: IntArray,
            other: IntArray,
        ) -> _Gathered:
            """The histories' pixels, nodes and spectra of these pairs over these depths, and a
            sum."""
            of = hit[pair]
            share = value[pair] * shares[of, other]
            values = depth_weight[of][:, :, None] * weight[of][:, None, :]
            values *= share[:, None, None]
            number = (
                (paths.pixel[of][:, None, None] * _N_DEPTHS + depth_node[of][:, :, None])
                * _N_DIRECTIONS
                + node[of][:, None, :]
            ) * n_s + spectrum[pair][:, None, None]
            joint = number * n_s + other[:, None, None]
            found, place = np.unique(joint.ravel(), return_inverse=True)

            def summed(scale: np.ndarray) -> FloatArray:
                return np.bincount(
                    place, weights=(values * scale[of][:, None, None]).ravel(), minlength=len(found)
                )

            rest, beside_spectrum = np.divmod(found, n_s)
            rest, own = np.divmod(rest, n_s)
            rest, direction = np.divmod(rest, _N_DIRECTIONS)
            pixel, depth = np.divmod(rest, _N_DEPTHS)
            return _Gathered(
                _fresh(pixel),
                depth,
                direction,
                self.bottom_symbols[own],
                beside_spectrum,
                summed,
            )

        wall = m_z == 0.0  # a slope is at most 45 degrees, so no slope is taken for a wall
        sky_weight = self.sky_weight[None, :]
        grouped, depth, direction, own, other_spectrum, summed = gathered(*depths, *pairs)
        direct, slope = (self._beside_symbol(k, depth, other_spectrum) for k in (0, 2))
        sky_b = self._symbol(2 + _BOTTOM, depth, direction)
        records = [
            (grouped, [self._across_symbol(depth, direction), own, direct], 0,
             summed(lit * m_x)[:, None]),
            (grouped, [sky_b, own, direct], 1, w * summed(1.0 * wall)[:, None] * sky_weight),
            (grouped, [sky_b, own, slope], 1,
             summed(np.where(wall, 0.0, 1.0 - m_z))[:, None] * sky_weight),
        ]  # fmt: skip
        if self.scatters:  # less the path light of the water above the wall's point
            path = self._symbol(2 + _PATH, depth, direction)
            above = -(1.0 - w) * summed(1.0 * wall)[:, None] * sky_weight
            records.append((grouped, [path, own], 1, above))
        on_walls = tuple(x[wall[hit[pairs[0]]]] for x in pairs)
        if len(on_walls[0]):  # a slope has nothing by way of a bed beside
            # by way of the bed beside: B_z of its depth
            grouped, depth, direction, own, other_spectrum, summed = gathered(
                *depth_weights(beside_m), *on_walls
            )
            reflected = self._beside_symbol(1, depth, other_spectrum)
            bed = (1.0 - w) * summed(beside_lit * wall)[:, None]
            records.append(
                (grouped, [self._symbol(_BOTTOM, depth, direction), own, reflected], 0, bed)
            )
            below = (1.0 - w) * summed(1.0 * wall)[:, None] * sky_weight
            sky_b = self._symbol(2 + _BOTTOM, depth, direction)
            records.append((grouped, [sky_b, own, reflected], 1, below))
            if self.scatters:
                path = self._symbol(2 + _PATH, depth, direction)
                records.append((grouped, [path, own], 1, below))
        for group, factors, channel, scale in records:
            if not scale.shape[1]:
                continue
            rows = np.flatnonzero(np.any(scale != 0, axis=1))
            symbols = [factor[rows] for factor in factors]
            self._write(tracer, recorder, group, rows, symbols, channel, scale[rows])

    def _camera_path(
        self,
        tracer: _Tracer,
        recorder: _Recorder,
        paths: _Paths,
        depth_node: IntArray,
        depth_weight: FloatArray,
        node: IntArray,
        weight: FloatArray,
        value: FloatArray,
        channel: int,
    ) -> None:
        """Records of the path light of camera hits, ``value`` ``(n, k)``, summed by pixel."""
        stride = _N_GRID if channel == 0 else _N_DIRECTIONS
        number = (
            (paths.pixel[:, None, None] * _N_DEPTHS + depth_node[:, :, None]) * stride
            + node[:, None, :]
        ).ravel()
        both = depth_weight[:, :, None] * weight[:, None, :]
        found, place = np.unique(number, return_inverse=True)
        total = np.empty((len(found), value.shape[1]))
        for k in range(value.shape[1]):
            total[:, k] = np.bincount(
                place, weights=(both * value[:, k][:, None, None]).ravel(), minlength=len(found)
            )
        rest, direction = np.divmod(found, stride)
        pixel, depth = np.divmod(rest, _N_DEPTHS)
        keep = np.flatnonzero(np.any(total != 0, axis=1))
        symbol = (
            self._sun_path_symbol(depth, direction)
            if channel == 0
            else self._symbol(2 + _PATH, depth, direction)
        )
        self._write(tracer, recorder, _fresh(pixel), keep, [symbol[keep]], channel, total[keep])

    def _bounced_below(
        self,
        tracer: _Tracer,
        recorder: _Recorder,
        paths: _Paths,
        point: FloatArray,
        cos_view: FloatArray,
        boost: FloatArray,
        numbers: FloatArray,
        bounce: int,
    ) -> None:
        """One depth node, direction node and bottom spectrum of hits after a bounce."""
        depth_node, depth_weight, node, weight, shares, lit, (m_z, m_x), beside = self._below(
            tracer, paths, point, cos_view
        )
        rows = np.arange(len(point))
        entry = paths.weight * facet_factor(cos_view) * boost / tracer.settings.samples_per_pixel
        i, depth_gain = _pick(depth_weight, numbers[:, 0])
        k, direction_gain = _pick(weight, numbers[:, 1])
        u = uniform(paths.stream, bounce, MIXTURE)[:, 0].astype(np.float64)
        s, spectrum_gain = _pick(shares, u)
        survival = uniform(paths.stream, bounce, GLOSS_NUMBERS)[:, 0]
        depth, direction = depth_node[rows, i], node[rows, k]
        value = entry * depth_gain * direction_gain * spectrum_gain
        if bounce >= tracer.settings.roulette_from:
            survive = survival < tracer.settings.roulette_survival
            value = np.where(survive, value / tracer.settings.roulette_survival, 0.0)
            entry = np.where(survive, entry / tracer.settings.roulette_survival, 0.0)
        bounce_symbol = self._bounce_symbol(depth, s)
        sun_b, sky_b = (self._symbol(t + _BOTTOM, depth, direction) for t in (0, 2))
        records = [
            ([sun_b, bounce_symbol], 0, (value * lit * m_z)[:, None]),
            ([sky_b, bounce_symbol], 1, (value * m_z)[:, None] * self.sky_weight[None, :]),
        ]
        if np.any(m_z != 1.0):  # as _camera_tilted, over every spectrum of the bed beside
            beside_shares, beside_lit, beside_m = beside
            w = wall_sky_share()
            # by way of the bed beside: B_z of that bed's depth
            floor_node, floor_weight = depth_weights(beside_m)
            f, floor_gain = _pick(floor_weight, numbers[:, 0])
            floor = floor_node[rows, f]
            floor_sun, floor_sky = (self._symbol(t + _BOTTOM, floor, direction) for t in (0, 2))
            own = self.bottom_symbols[s]
            across_b = self._across_symbol(depth, direction)
            wall = m_z == 0.0
            sky_weight = self.sky_weight[None, :]
            for other in range(len(self.bottom_symbols)):
                which = np.full(len(point), other)
                direct, slope = (self._beside_symbol(k, depth, which) for k in (0, 2))
                reflected = self._beside_symbol(1, floor, which)
                scale = value * beside_shares[:, other] * (m_z != 1.0)
                upright = (w * scale * wall)[:, None] * sky_weight
                sloped = (scale * np.where(wall, 0.0, 1.0 - m_z))[:, None] * sky_weight
                below = (1.0 - w) * scale * wall * floor_gain / depth_gain
                records += [
                    ([across_b, own, direct], 0, (scale * lit * m_x)[:, None]),
                    ([floor_sun, own, reflected], 0, (below * beside_lit)[:, None]),
                    ([sky_b, own, direct], 1, upright),
                    ([sky_b, own, slope], 1, sloped),
                    ([floor_sky, own, reflected], 1, below[:, None] * sky_weight),
                ]
            if self.scatters:  # the path light between the wall's point and the bed beside
                above = -(1.0 - w) * value * (m_z != 1.0) * wall
                under = (1.0 - w) * value * wall * floor_gain / depth_gain
                records += [
                    ([self._symbol(2 + _PATH, d_, direction), own], 1, x[:, None] * sky_weight)
                    for d_, x in ((floor, under), (depth, above))
                ]
        for factors, channel, scale in records:
            if not scale.shape[1]:
                continue
            index = np.flatnonzero(np.any(scale != 0, axis=1))
            symbols = [factor[index] for factor in factors]
            self._write(tracer, recorder, paths, index, symbols, channel, scale[index])
        if not self.scatters:
            return
        # the path light: one node of the same depth node, and of the sun's grid for the sun
        sun_node, sun_weight = self.sun_direction_nodes(paths.direction)
        numbers_sun = uniform(paths.stream, bounce, MIXTURE, 2)[:, 1].astype(np.float64)
        g, sun_gain = _pick(sun_weight, numbers_sun)
        d = paths.direction.astype(np.float64)
        sunlit = np.full(len(point), self.sun[2] > 0)
        if sunlit.any() and len(tracer.scene.geometry.instance_id):
            sun = np.broadcast_to(tracer.sun32, d.shape)
            up = np.broadcast_to(np.array([0.0, 0.0, 1.0], np.float32), d.shape)
            sunlit &= ~tracer.scene.intersector.occluded(
                tracer.spawn(point, up, sun), np.ascontiguousarray(sun, np.float32)
            )
        base = entry * depth_gain
        for channel, scale, symbol in (
            (
                0,
                (base * sun_gain * sunlit)[:, None],
                self._sun_path_symbol(depth, sun_node[rows, g]),
            ),
            (
                1,
                (base * direction_gain)[:, None] * self.sky_weight[None, :],
                self._symbol(2 + _PATH, depth, direction),
            ),
        ):
            if not scale.shape[1]:
                continue
            index = np.flatnonzero(np.any(scale != 0, axis=1))
            self._write(tracer, recorder, paths, index, [symbol[index]], channel, scale[index])


def _bed_materials(water: Water) -> set[int]:
    """The materials that the bed and its walls can show."""
    walls = set() if water.wall_material is None else {water.wall_material}
    return walls | {zone.material for zone in water.bottom}


def _fresh(pixel: IntArray) -> _Paths:
    """Camera paths with no history yet, at the pixels ``pixel``, of weight 1."""
    count = len(pixel)
    return _Paths(
        pixel,
        np.zeros((count, 3), np.float32),
        np.zeros((count, 3), np.float32),
        np.ones(count, np.float32),
        np.zeros(count, np.uint64),
        np.zeros((count, 0), SYMBOL),
        np.zeros(count, np.int32),
        np.zeros(count, np.float32),
        np.zeros(count, np.uint64),
        np.zeros(count, bool),
        np.zeros(count, bool),
    )


def _pick(weights: FloatArray, u: FloatArray) -> tuple[IntArray, FloatArray]:
    """One column of each row by ``|weights|`` (signs allowed), and what it stands for:
    ``weight / probability``."""
    size = np.abs(weights)
    cumulative = np.cumsum(size, axis=1)
    total = cumulative[:, -1]
    chosen = np.minimum(
        np.sum(u[:, None] * total[:, None] >= cumulative, axis=1), weights.shape[1] - 1
    )
    rows = np.arange(len(u))
    gain = np.sign(weights[rows, chosen]) * total
    return chosen.astype(np.int64), gain


def _sky_weights(sky: Sequence[SkyBasis]) -> FloatArray:
    """What each basis sends through the surface, as a share of what a uniform sky does:
    ``int (1 - F) g_j cos / int (1 - F) cos`` over the hemisphere, ``F`` at n = 1.34."""
    x, w = np.polynomial.legendre.leggauss(64)
    cos = (x + 1) / 2
    azimuth = np.arange(360) + 0.5
    zenith = np.degrees(np.arccos(cos))
    weight = (w / 2 * cos * (1.0 - fresnel_reflectance(cos, REFRACTION_INDEX)))[:, None]
    weight = np.broadcast_to(weight, (len(cos), len(azimuth)))
    z, a = np.broadcast_arrays(zenith[:, None], azimuth[None, :])
    uniform_sky = float(weight.sum())
    return np.array(
        [
            float(np.sum(weight * basis.evaluate(z.ravel(), a.ravel()).reshape(z.shape)))
            / uniform_sky
            for basis in sky
        ]
    )
