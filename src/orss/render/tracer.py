"""The wavelength-independent path tracer: records histories and truth for a block of pixels.

For each pixel sample: intersect, record the sun's contribution at the vertex (next-event
estimation), sample a new direction and repeat; a ray that leaves the scene contributes to every
sky basis, evaluated at its direction. No decision looks at a spectrum, so the recorded paths
serve every wavelength. The pixel position and the first scattering
direction are stratified (:mod:`orss.render.sampling`). Estimator, per path with vertices 1..D:

    K_dir    = E[ sum_k prod_{i<k} w_i * f_k(sun) |cos_sun| V_k(sun) ]   [sr^-1]
    K_sky,j  = E[ prod_i w_i * g_j(d_escape) ]                           [dimensionless]

where ``w_i = f cos / pdf`` at vertex i is one spectrum times a wavelength-independent number.
``K_dir`` is per unit irradiance on a plane normal to the beam, ``K_sky,j`` radiance per unit
radiance of the basis ``g_j``. Every random number is keyed by the run's seed, the pixel, the
sample, the bounce and its use (:mod:`orss.render.streams`); no generator is drawn from in order.

The ground is the endless plane z = 0, intersected here exactly, and blocks light from both
sides; or the terrain mesh of :mod:`orss.render.terrain`, if the scene has one.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orss.atmosphere.model import SkyBasis
from orss.atmosphere.sky import MirrorLookup, TabulatedSky, sky_bin_indices
from orss.render import glint, specular
from orss.render.camera import Camera
from orss.render.geometry import Geometry
from orss.render.gloss import TABLE_SIZE
from orss.render.histories import SYMBOL, Histories, symbol_keys
from orss.render.intersect import Intersector
from orss.render.layered import LayeredSurfaces, Part
from orss.render.materials import (
    GLOSS,
    LEAF,
    NO_SYMBOL,
    SPECULAR,
    MaterialTable,
    sample_texture,
)
from orss.render.sampling import ScrambledNet, SkyImportance, link_blocks, nested_points
from orss.render.specular import CAUSTIC_ALPHA
from orss.render.split import FirstHitSplit, split_first_hits
from orss.render.streams import (
    BSDF,
    JITTER,
    MIXTURE,
    PICK,
    ROULETTE,
    SKY,
    SUN,
    replicate_streams,
    sample_streams,
    uniform,
)
from orss.render.streams import GLOSS as GLOSS_NUMBERS
from orss.render.streams import SPECULAR as SPECULAR_NUMBERS
from orss.render.terrain import TerrainMesh

if TYPE_CHECKING:
    from orss.render.water_hulls import DryHulls
    from orss.render.water_trace import WaterTrace

__all__ = ["TraceResult", "TraceScene", "TraceSettings", "trace_block"]

Float32 = NDArray[np.float32]
FloatArray = NDArray[np.float64]
SurfaceShares = tuple[NDArray[np.int64], NDArray[np.int64], FloatArray]

#: offset of a spawned ray from its surface, relative to 1 m + the largest coordinate
RAY_OFFSET = 2.0**-20
#: stands for the infinite density of a mirror's direction in the sky's MIS weight
MIRROR_DENSITY = 1e30


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise dot product of ``(n, 3)`` arrays (much faster than ``np.sum(a * b, axis=1)``)."""
    out: np.ndarray = np.einsum("ij,ij->i", a, b)
    return out


@dataclass(frozen=True, eq=False)
class TraceScene:
    """What the tracer needs. Positions are relative to ``geometry.origin_m``."""

    geometry: Geometry
    intersector: Intersector
    materials: MaterialTable
    ground_material: int
    ground_class: int
    #: index into the scene's material names of each material in the table
    material_name: NDArray[np.int64]
    second_name: NDArray[np.int64]  # of a mixture's second component
    n_material_names: int
    n_classes: int
    top_m: float  # highest point of any object or of the terrain
    terrain: TerrainMesh | None = None  # instead of the plane
    layered: LayeredSurfaces | None = None
    water: WaterTrace | None = None  # part of the plane is a water surface (ADR-0009)
    dry: DryHulls | None = None  # but not inside these floating hulls
    ground_z: float = 0.0  # height of the plane: 0, or the water's level where water is all


@dataclass(frozen=True)
class TraceSettings:
    """Numbers that change the noise (and, for ``max_depth``, a small bias); see the renderer."""

    samples_per_pixel: int = 64
    max_depth: int = 24
    roulette_from: int = 5
    roulette_survival: float = 0.8
    stratify_pixels: bool = True
    sky_sampling: bool = False  # next-event estimation of the sky, with MIS
    samples_per_batch: int = 16
    buffer_limit: int = 2_000_000
    noise_sub_nets: bool = False  # draw each group as its own net, for calibrating the estimate
    surface_shares: bool = False  # keep which spectra each pixel sees, for surface reflectance
    #: a camera hit that gets no direct sun is followed this many times (a power of two)
    shadow_splits: int = 4
    #: angular radius of the sun's disc for glass and bare metal, degrees; 0: a point
    sun_radius_deg: float = glint.sun_angular_radius_deg()
    #: after a diffuse bounce, trace Fresnel surfaces no smoother than CAUSTIC_ALPHA (biased)
    caustic_roughening: bool = True


#: groups that each pixel's samples are split into for the noise estimate
NOISE_GROUPS = 4


@dataclass(frozen=True, eq=False)
class TraceResult:
    """Histories and truth of a block; truth arrays are flat over its pixels."""

    histories: Histories
    missed: NDArray[np.bool_]  # a camera sample met neither an object nor the ground
    material_abundance: FloatArray  # (pixels, material names)
    class_abundance: FloatArray  # (pixels, classes)
    #: class of the object in ``instance_id`` (the ground's for 0), -1 for none
    instance_class: np.ndarray
    instance_id: NDArray[np.int64]  # most frequent first-hit instance id, -1 for none
    shadow_fraction: FloatArray
    height_m: FloatArray
    truncated_fraction: float  # of camera paths cut off by max_depth
    vertices_per_path: float
    #: (groups, channels, pixels, noise wavelengths), or None
    noise: FloatArray | None = None
    #: with terrain, the mean ground elevation under what was seen, m, else None
    ground_elevation_m: FloatArray | None = None
    #: with terrain, rays to the sun and to the sky that hit nothing, and those of them that
    #: left the mesh lower than its highest point: ((sun, sun low), (sky, sky low))
    edge_rays: NDArray[np.int64] | None = None
    #: with ``settings.surface_shares``: (pixel, symbol, share of the pixel's visible surface
    #: whose reflectance is that spectrum), sorted by pixel and symbol
    surface_shares: SurfaceShares | None = None
    #: with water, which pixels have a camera sample that met it, else None
    on_water: NDArray[np.bool_] | None = None


@dataclass
class _Paths:
    pixel: NDArray[np.int64]  # virtual: pixel * groups + group
    origin: Float32
    direction: Float32
    weight: Float32
    key: NDArray[np.uint64]
    symbols: np.ndarray  # (n, L) uint16
    length: NDArray[np.int32]
    pdf: Float32  # density of the direction, if it was sampled at a surface
    stream: NDArray[np.uint64]  # what the path's random numbers are drawn from (streams)
    diffused: NDArray[np.bool_]  # has bounced off something that is not a sharp mirror
    #: the direction was drawn from a narrow lobe or a mirror: it sees the sky unbinned
    narrow: NDArray[np.bool_]
    split: NDArray[np.int32] | None = None  # number of the split camera hit, -1 for none
    extra: NDArray[np.bool_] | None = None  # a further replicate of a shadow split

    def take(self, index: np.ndarray) -> _Paths:
        return _Paths(
            self.pixel[index],
            self.origin[index],
            self.direction[index],
            self.weight[index],
            self.key[index],
            self.symbols[index],
            self.length[index],
            self.pdf[index],
            self.stream[index],
            self.diffused[index],
            self.narrow[index],
            None if self.split is None else self.split[index],
            None if self.extra is None else self.extra[index],
        )


@dataclass
class _Surface:
    point: FloatArray
    geometric: Float32  # towards the side the ray came from
    shading: Float32
    uv: Float32
    material: NDArray[np.int64]
    instance: NDArray[np.int64]  # -1 for the ground

    def take(self, which: np.ndarray) -> _Surface:
        return _Surface(*(getattr(self, f.name)[which] for f in fields(self)))


def _append(
    symbols: np.ndarray, length: np.ndarray, key: np.ndarray, symbol: np.ndarray, keys: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One more symbol per path (``NO_SYMBOL`` appends nothing) and the updated key."""
    used = symbol >= 0
    width = symbols.shape[1]
    if used.any() and length[used].max() >= width:
        grown = np.zeros((len(symbols), width + 1), SYMBOL)
        grown[:, :width] = symbols
        symbols = grown
    else:
        symbols = symbols.copy()
    rows = np.flatnonzero(used)
    symbols[rows, length[rows]] = symbol[rows]
    return symbols, length + used, key + np.where(used, keys[np.maximum(symbol, 0)], 0)


def noise_groups(
    net: ScrambledNet, pixel: np.ndarray, sample: np.ndarray, groups: int, samples_per_pixel: int
) -> NDArray[np.int64]:
    """The group, 0 to ``groups - 1``, of sample number ``sample`` of ``pixel``.

    ``net`` places the samples in the pixel. When the sample count is a power of two (``groups``
    is one too, and no larger) a group is the samples whose index in the net shares its leading
    bits: an aligned block of a Sobol (0, 2)-sequence, so itself a net over the pixel, under the
    scramble too. That shows in the scatter of the groups much of what stratification gains.
    For other counts the blocks would be neither equal nor nets: the group is ``sample % groups``.
    """
    if groups == 1 or samples_per_pixel & (samples_per_pixel - 1):
        return np.asarray(sample % groups, np.int64)
    index = net.order[pixel, sample].astype(np.int64)
    return np.asarray(index // (net.size // groups), np.int64)


class _Recorder:
    """Takes the records of virtual pixels ``pixel * groups + group``.

    The histories are per pixel whatever the groups, so the image does not depend on the noise
    estimate; the estimate sums each group's records at a few wavelengths.
    """

    def __init__(
        self,
        histories: Histories,
        groups: int,
        noise_spectra: np.ndarray | None,
        n_pixels: int,
    ) -> None:
        self.histories, self.groups = histories, groups
        #: the camera hits of the batch being traced whose picked spectrum is averaged out
        self.split: FirstHitSplit | None = None
        self.spectra = None
        if noise_spectra is not None and groups > 1:
            self.spectra = np.ascontiguousarray(noise_spectra, np.float64)
            shape = (n_pixels * groups, histories.n_channels, self.spectra.shape[1])
            self.sums = np.zeros(shape)

    def add(
        self,
        pixel: np.ndarray,
        key: np.ndarray,
        symbols: np.ndarray,
        length: np.ndarray,
        channel: int,
        weight: np.ndarray,
        split: np.ndarray | None = None,
    ) -> None:
        """As :meth:`Histories.add`, with virtual pixels. A record of one spectrum with
        ``split`` >= 0 is written for each material of that camera hit (:mod:`orss.render.split`).
        """
        if split is not None and self.split is not None:
            pixel, key, symbols, length, weight = self.split.spread(
                pixel, key, symbols, length, weight, split
            )
        self.histories.add(pixel // self.groups, key, symbols, length, channel, weight)
        if self.spectra is None or not len(pixel):
            return
        product = np.ones((len(pixel), self.spectra.shape[1]))
        for i in range(symbols.shape[1]):
            rows = np.flatnonzero(length > i)
            product[rows] *= self.spectra[symbols[rows, i]]
        columns = weight[:, None] if weight.ndim == 1 else weight
        n_virtual = len(self.sums)
        for c in range(columns.shape[1]):
            for w in range(product.shape[1]):
                self.sums[:, channel + c, w] += np.bincount(
                    pixel, weights=columns[:, c] * product[:, w], minlength=n_virtual
                )

    def group_estimates(self, samples_per_pixel: int) -> FloatArray | None:
        """``(groups, channels, pixels, wavelengths)``, each a whole estimate from one group."""
        if self.spectra is None:
            return None
        n_virtual, channels, n_wl = self.sums.shape
        sums = self.sums.reshape(n_virtual // self.groups, self.groups, channels, n_wl)
        return group_estimates(sums, samples_per_pixel)


def group_estimates(sums: FloatArray, samples_per_pixel: int) -> FloatArray:
    """The sums of the records of each group, ``(pixels, groups, channels, wavelengths)``, as
    ``(groups, channels, pixels, wavelengths)`` whole estimates from one group each."""
    groups = sums.shape[1]
    # equal for a power of two; otherwise the group is the sample number modulo the groups
    of_group = np.arange(samples_per_pixel) % groups
    scale = samples_per_pixel / np.bincount(of_group, minlength=groups)
    out: FloatArray = np.moveaxis(sums * scale[None, :, None, None], (1, 2, 0), (0, 1, 2))
    return out


class _Tracer:
    def __init__(
        self,
        scene: TraceScene,
        sun: FloatArray,
        sky: Sequence[SkyBasis],
        settings: TraceSettings,
    ) -> None:
        self.scene = scene
        self.sun = np.asarray(sun, np.float64)
        self.sun32 = self.sun.astype(np.float32)
        self.sky = list(sky)
        self.settings = settings
        n_water = 0 if scene.water is None else scene.water.n_rows
        self.keys = symbol_keys(max(scene.materials.n_symbols + n_water, 1))
        self.sky_importance = SkyImportance(sky) if sky and settings.sky_sampling else None
        self.edge_rays = np.zeros((2, 2), np.int64)
        self.mirrored = MirrorLookup(sky)
        every = np.arange(len(scene.materials.kind))
        #: whether any surface can ask the sky for its unbinned radiance
        self.mirrors = scene.water is not None or bool(_narrow_lobes(scene.materials, every).any())

    def count_edge(self, kind: int, origin: Float32, direction: Float32) -> None:
        """Count rays that hit nothing: kind 0 towards the sun, 1 towards the sky."""
        terrain = self.scene.terrain
        if terrain is not None and len(origin):
            low = terrain.leaves_low(origin, direction)
            self.edge_rays[kind] += (len(origin), int(np.count_nonzero(low)))

    # -- geometry ---------------------------------------------------------------------------

    def hits(self, origin: Float32, direction: Float32) -> tuple[np.ndarray, _Surface]:
        """Which rays hit something, and the surface they hit."""
        found = self.scene.intersector.intersect(origin, direction)
        distance = np.full(len(origin), np.inf)
        distance[found.index] = found.t
        terrain = self.scene.terrain
        if terrain is None:
            with np.errstate(divide="ignore", invalid="ignore"):
                to_ground = (self.scene.ground_z - origin[:, 2].astype(np.float64)) / direction[
                    :, 2
                ]
            to_ground[~(to_ground > 0)] = np.inf
            if self.scene.dry is not None:
                self._pass_dry(origin, direction, distance, to_ground)
        else:
            to_ground, facet = terrain.hits(origin, direction)
        # an object lying on the ground wins over the ground
        slack: np.ndarray | float = 1e-6
        if terrain is not None:
            # as far as single precision can separate the two: see :meth:`spawn`
            met = np.flatnonzero(np.isfinite(to_ground))
            point = origin[met] + to_ground[met, None] * direction[met]
            slack = np.zeros(len(origin))
            slack[met] = RAY_OFFSET * (1.0 + terrain.cell_m + np.abs(point).max(axis=1))
        on_object = np.isfinite(distance) & (distance <= to_ground * (1 + 1e-6) + slack)
        ground = ~on_object & np.isfinite(to_ground)
        index = np.flatnonzero(on_object | ground)

        n = len(index)
        point = np.zeros((n, 3))
        geometric = np.zeros((n, 3), np.float32)
        geometric[:, 2] = 1.0
        shading = geometric.copy()
        uv = np.zeros((n, 2), np.float32)
        material = np.full(n, self.scene.ground_material)
        instance = np.full(n, -1)

        from_ground = ground[index]
        g = index[from_ground]
        if terrain is None:
            p = origin[g].astype(np.float64) + to_ground[g, None] * direction[g]
            p[:, 2] = self.scene.ground_z
        else:
            p, normal = terrain.surface_points(origin[g], direction[g], to_ground[g], facet[g])
            geometric[from_ground] = normal
            shading[from_ground] = normal
        point[from_ground] = p
        uv[from_ground] = p[:, :2] + self.scene.geometry.origin_m[:2]

        row = np.full(len(origin), -1)
        row[found.index] = np.arange(len(found.index))
        from_object = ~from_ground
        k = row[index[from_object]]
        if len(k):
            surface = self.scene.geometry.surface(
                found.instance[k], found.face[k], found.u[k], found.v[k]
            )
            point[from_object] = surface.point
            geometric[from_object] = surface.geometric
            shading[from_object] = surface.shading
            uv[from_object] = surface.uv
            material[from_object] = surface.material
            instance[from_object] = found.instance[k]
        return index, _Surface(point, geometric, shading, uv, material, instance)

    def _pass_dry(
        self,
        origin: Float32,
        direction: Float32,
        distance: np.ndarray,
        to_ground: np.ndarray,
    ) -> None:
        """Takes away the water where it is kept out: rays pass it there. A ray from below is
        in a hull and passes too; one from above passes only to an object, so that a leak
        shows water."""
        assert self.scene.dry is not None  # noqa: S101
        up = direction[:, 2] > 0
        to_ground[up] = np.inf
        at = np.flatnonzero(np.isfinite(to_ground) & np.isfinite(distance) & ~up)
        at = at[distance[at] > to_ground[at]]
        if len(at):
            to_ground[at[self.dry_crossing(origin[at], direction[at], to_ground[at])]] = np.inf

    def dry_crossing(self, origin: Float32, direction: Float32, t: np.ndarray) -> np.ndarray:
        """Whether each ray, at distance ``t``, crosses the level where the water is kept out."""
        assert self.scene.dry is not None  # noqa: S101
        xy = origin[:, :2].astype(np.float64) + t[:, None] * direction[:, :2]
        return self.scene.dry.covers(xy + self.scene.geometry.origin_m[:2])

    def shut_out(self, origin: Float32, direction: Float32) -> np.ndarray:
        """Which rays from under the level meet no sky or sun: all but those that leave it
        upwards where the water is kept out, as from the inside of a hull."""
        under = origin[:, 2] < self.scene.ground_z
        if self.scene.dry is not None and under.any():
            at = np.flatnonzero(under & (direction[:, 2] > 0))
            t = (self.scene.ground_z - origin[at, 2]) / direction[at, 2]
            under[at] = ~self.dry_crossing(origin[at], direction[at], t)
        return under

    def spawn(self, point: FloatArray, normal: Float32, direction: np.ndarray) -> Float32:
        """Ray origins moved off the surface, to the side that ``direction`` leaves from."""
        terrain = self.scene.terrain
        # Embree's error grows with the size of the triangle as well as with the coordinates.
        # The terrain's largest also serves what lies on it, so it is added at every hit
        reach = 0.0 if terrain is None else terrain.cell_m
        offset = RAY_OFFSET * (1.0 + reach + np.abs(point).max(axis=1, keepdims=True))
        side = np.sign(_dot(normal, direction)[:, None])
        out: Float32 = (point + offset * side * normal).astype(np.float32)
        return out

    def sky_values(self, direction: Float32, mirror: np.ndarray | None = None) -> Float32:
        """``(n, bases)`` radiance of each sky basis towards ``direction``; 0 below the horizon.

        Where ``mirror`` ``(n,)`` is true the direction is one a narrow lobe or a mirror shows,
        and a basis that has ``evaluate_mirror`` answers with it (:mod:`orss.atmosphere.sky`).
        """
        if mirror is not None and not mirror.any():
            mirror = None
        d = direction.astype(np.float64)
        up = d[:, 2] > 0
        out = np.zeros((len(d), len(self.sky)), np.float32)
        if up.any():
            z = d[up]
            zenith = np.degrees(np.arctan2(np.hypot(z[:, 0], z[:, 1]), z[:, 2]))
            zenith = np.minimum(zenith, 90.0)
            azimuth = np.degrees(np.arctan2(z[:, 0], z[:, 1])) % 360.0
            sharp = None if mirror is None or not self.mirrored.columns else mirror[up]
            # tabulated skies of one sun share their bins, so each direction's is found once
            bins: dict[float, tuple[np.ndarray, np.ndarray]] = {}
            # and their values are made an array once; kept on first use
            tables: dict[int, FloatArray] = self.__dict__.setdefault("_sky_tables", {})
            for j, basis in enumerate(self.sky):
                if type(basis) is TabulatedSky and (
                    sharp is None or j not in self.mirrored.columns
                ):
                    turn = basis.solar_azimuth_deg
                    if turn not in bins:
                        bins[turn] = sky_bin_indices(zenith, azimuth, turn)
                    if j not in tables:
                        tables[j] = basis.table
                    out[up, j] = tables[j][bins[turn]]
                elif sharp is None or j not in self.mirrored.columns:
                    out[up, j] = basis.evaluate(zenith, azimuth)
                elif not sharp.all():
                    rest = np.flatnonzero(up)[~sharp]
                    out[rest, j] = basis.evaluate(zenith[~sharp], azimuth[~sharp])
            if sharp is not None:
                rows = np.flatnonzero(up)[sharp]
                self.mirrored.fill(out, rows, zenith[sharp], azimuth[sharp])
        return out


def trace_block(
    scene: TraceScene,
    camera: Camera,
    sun: FloatArray,
    sky: Sequence[SkyBasis],
    settings: TraceSettings,
    key: int,
    block: tuple[int, int, int, int],
    noise_spectra: np.ndarray | None = None,
    check: Callable[[], None] | None = None,
    history_limit_bytes: int | None = None,
    hold: Callable[[int, int], None] | None = None,
) -> TraceResult:
    """Trace the pixels of ``block`` = (row, col, rows, cols).

    ``sun`` is the unit vector towards the sun; ``sky`` the bases, isotropic first. ``check``
    is called before every bounce and stops the block by raising; it changes no result.

    ``noise_spectra`` ``(symbols, wavelengths)`` asks for a noise estimate: with at least
    :data:`NOISE_GROUPS` samples per pixel the records are also summed in that many groups of
    each pixel's samples (:func:`noise_groups`), without any change to what is traced. With
    ``settings.noise_sub_nets`` each group is instead drawn as its own net, which makes the
    groups independent estimates and the image noisier.

    ``history_limit_bytes`` stops the block with :class:`~orss.render.histories.HistoryLimitError`
    once :attr:`~orss.render.histories.Histories.table_bytes` passes it.
    """
    r0, c0, rows, cols = block
    n_pix = rows * cols
    tracer = _Tracer(scene, sun, sky, settings)
    spp = settings.samples_per_pixel
    histories = Histories(n_pix, 1 + len(sky), settings.buffer_limit, history_limit_bytes, hold)
    groups = NOISE_GROUPS if noise_spectra is not None and spp >= NOISE_GROUPS else 1
    truth = _TruthSums(scene, n_pix, spp, groups, settings.surface_shares)
    recorder = _Recorder(histories, groups, noise_spectra, n_pix)
    nets = groups if settings.noise_sub_nets else 1
    vertices, truncated = 0, 0
    of_image = ((r0 + np.arange(rows))[:, None] * camera.cols + c0 + np.arange(cols)).ravel()
    #: what each net's pixels are numbered: with sub-nets, one for each group of a pixel
    numbered = (of_image[:, None] * nets + np.arange(nets)).ravel()
    pixel_net, direction_net, sky_net = (
        ScrambledNet(key, numbered, -(-spp // nets), net) for net in range(3)
    )
    pick_net = (
        ScrambledNet(key, numbered, -(-spp // nets), 3)
        if scene.layered is not None and scene.layered.picks
        else None
    )
    sun_net = None
    if scene.materials.has_specular:
        sun_net = ScrambledNet(key, numbered, -(-spp // nets), 4)
    # One group of the noise estimate is then a block of every net, not of the positions alone.
    # Linked whether or not the estimate is asked for: it must not change the image.
    if nets == 1 and spp >= NOISE_GROUPS and not spp & (spp - 1):
        others = [(1, direction_net), (2, sky_net)]
        if pick_net is not None:
            others.append((3, pick_net))
        if sun_net is not None:
            others.append((4, sun_net))
        link_blocks(key, numbered, pixel_net, others, NOISE_GROUPS)

    replicates = settings.shadow_splits
    # A batch keeps its size in camera samples when paths are split (tile_bytes allows for the
    # extra paths): smaller ones merge fewer records before the histories, which cost half
    # again as much time.
    for start in range(0, spp, settings.samples_per_batch):
        n_s = min(settings.samples_per_batch, spp - start)
        pixel = np.repeat(np.arange(n_pix), n_s)
        sample = start + np.tile(np.arange(n_s), n_pix)
        stream = sample_streams(key, of_image[pixel], sample)
        # sub-nets are dealt by sample number: the group decides which net is drawn from
        group = sample % groups if nets > 1 else noise_groups(pixel_net, pixel, sample, groups, spp)
        virtual = pixel * groups + group
        # which net, and which of its points
        net_pixel = virtual if nets > 1 else pixel
        point = sample // nets
        if settings.stratify_pixels:
            jitter = pixel_net.points(net_pixel, point)
        else:
            jitter = uniform(stream, 0, JITTER, 2)
        paths = _camera_paths(scene, camera, jitter, (r0, c0, cols), pixel, stream)
        paths.pixel = virtual
        # the first scattering direction of each path still alive, in the same order
        first_direction: Float32 | None = direction_net.points(net_pixel, point)
        first_sky: Float32 | None = sky_net.points(net_pixel, point)
        first_pick = None if pick_net is None else pick_net.points(net_pixel, point)[:, 0]
        first_sun: Float32 | None = None if sun_net is None else sun_net.points(net_pixel, point)
        for bounce in range(settings.max_depth + 1):
            if not len(paths.pixel):
                break
            if check is not None:
                check()
            index, surface = tracer.hits(paths.origin, paths.direction)
            if bounce == 0 and scene.terrain is not None:
                # a camera ray that meets the ground from below has come past its edge
                under = surface.instance < 0
                under &= _dot(surface.geometric, paths.direction[index]) > 0
                if under.any():
                    index, surface = index[~under], surface.take(~under)
            escaped = np.ones(len(paths.pixel), bool)
            escaped[index] = False
            if escaped.any():
                gone = paths.take(np.flatnonzero(escaped))
                if bounce == 0:
                    truth.miss(gone.pixel // groups)
                elif sky:
                    if scene.dry is not None:  # no sky through a leak in a hull
                        gone = gone.take(
                            np.flatnonzero(~tracer.shut_out(gone.origin, gone.direction))
                        )
                    tracer.count_edge(1, gone.origin, gone.direction)
                    mirrored_sky = gone.narrow if tracer.mirrors else None
                    weight = tracer.sky_values(gone.direction, mirrored_sky) * (
                        gone.weight[:, None] / spp
                    )
                    if tracer.sky_importance is not None:
                        # the share of this direction that next-event estimation did not take
                        other = tracer.sky_importance.density(gone.direction)
                        weight *= (gone.pdf / np.maximum(gone.pdf + other, 1e-30))[:, None]
                    recorder.add(
                        gone.pixel, gone.key, gone.symbols, gone.length, 1, weight, gone.split
                    )
            if bounce == settings.max_depth:
                truncated += _originals(paths, index)
                break
            vertices += _originals(paths, index)
            paths = paths.take(index)
            mirrored = None
            if scene.water is not None:
                wet = scene.water.covers(surface)
                if wet.any():
                    on = np.flatnonzero(wet)
                    mirrored = scene.water.step(
                        tracer, paths.take(on), surface.take(on), recorder, truth, bounce
                    )
                    dry = np.flatnonzero(~wet)
                    paths, surface, index = paths.take(dry), surface.take(dry), index[dry]
            stratified = None
            stratified_sky = None
            stratified_pick = None
            if bounce == 0 and first_direction is not None and first_sky is not None:
                stratified, first_direction = first_direction[index], None
                stratified_sky, first_sky = first_sky[index], None
                if first_pick is not None:
                    stratified_pick, first_pick = first_pick[index], None
            stratified_sun = None
            if bounce == 0 and first_sun is not None:
                stratified_sun, first_sun = first_sun[index], None
            parts: list[Part] = []
            if scene.layered is not None:
                xy = surface.point[:, :2] + scene.geometry.origin_m[:2]
                parts = scene.layered.fractions(surface.material, xy)
            shadow = None
            if bounce == 0 and replicates > 1:
                paths, surface, parts, shadow, numbers = _split_shadowed(
                    tracer,
                    paths,
                    surface,
                    parts,
                    replicates,
                    (net_pixel[index], point[index]),
                    (direction_net, sky_net, sun_net, pick_net),
                    (stratified, stratified_sky, stratified_sun, stratified_pick),
                )
                stratified, stratified_sky, stratified_sun, stratified_pick = numbers
            if scene.layered is not None and scene.layered.picks:
                pick = uniform(paths.stream, bounce, PICK)[:, 0]
                if stratified_pick is not None:
                    pick = stratified_pick
                scene.layered.pick(parts, surface.material, pick.astype(np.float64))
                if bounce == 0:
                    recorder.split = split_first_hits(
                        scene.materials, scene.layered, parts, surface.material, tracer.keys
                    )
                    if recorder.split is not None:
                        paths.split = recorder.split.of_hit
            paths = _scatter(
                tracer,
                paths,
                surface,
                recorder,
                truth,
                bounce,
                stratified,
                stratified_sky,
                parts,
                shadow,
                stratified_sun,
            )
            if mirrored is not None and len(mirrored.pixel):
                paths = _joined(paths, mirrored)
        histories.compact()

    histories.compact()
    result = truth.result(histories, truncated / (n_pix * spp), vertices / (n_pix * spp))
    edge = None if scene.terrain is None else tracer.edge_rays
    return replace(result, noise=recorder.group_estimates(spp), edge_rays=edge)


def _split_shadowed(
    tracer: _Tracer,
    paths: _Paths,
    surface: _Surface,
    parts: list[Part],
    ways: int,
    drawn: tuple[NDArray[np.int64], NDArray[np.int64]],
    nets: tuple[ScrambledNet | None, ...],
    numbers: tuple[Float32 | None, ...],
) -> tuple[_Paths, _Surface, list[Part], _Shadow, list[Float32 | None]]:
    """Camera hits that get no direct sun, each followed ``ways`` times.

    ``drawn`` is each hit's (net pixel, point of its nets); ``nets`` and ``numbers`` are the
    direction, sky, sun and pick nets and the numbers the hits took from them, ``None`` where
    there is none. The further replicates come after the hits, in every array returned.
    """
    # Decided by geometry and the sun alone, before anything random: a choice that looked at
    # a random number of the sample would bias it.
    shadow = _probe_sun(tracer, surface, paths.direction)
    source = np.repeat(np.flatnonzero(shadow.dark), ways - 1)
    which = np.tile(np.arange(1, ways), len(source) // (ways - 1)).astype(np.int64)
    shadow.times = np.where(shadow.dark, ways, 1).astype(np.float32)
    whose, number = drawn[0][source], drawn[1][source]
    parts = _extended(parts, source, len(paths.pixel))
    paths, surface = _split(paths, surface, shadow, source, which)
    extended = list(numbers)
    for k, (net, taken) in enumerate(zip(nets, numbers, strict=True)):
        if net is None:
            continue
        assert taken is not None  # noqa: S101
        more = nested_points(net, whose, number, which, ways)
        extended[k] = np.concatenate([taken, more if taken.ndim == 2 else more[:, 0]])
    return paths, surface, parts, shadow, extended


def _camera_paths(
    scene: TraceScene,
    camera: Camera,
    jitter: Float32,
    block: tuple[int, int, int],
    pixel: NDArray[np.int64],
    stream: NDArray[np.uint64],
) -> _Paths:
    r0, c0, cols = block
    count = len(pixel)
    origin, direction = camera.rays(
        c0 + pixel % cols + jitter[:, 0].astype(np.float64),
        r0 + pixel // cols + jitter[:, 1].astype(np.float64),
        scene.geometry.origin_m,
    )
    # start just above the scene, in float64, so that a distant camera loses no precision
    ceiling = max(scene.top_m, 0.0) + 1.0
    far = (direction[:, 2] < 0) & (origin[:, 2] > ceiling)
    distance = (ceiling - origin[far, 2]) / direction[far, 2]
    origin = origin.copy()
    origin[far] += distance[:, None] * direction[far]
    return _Paths(
        pixel,
        origin.astype(np.float32),
        direction.astype(np.float32),
        np.ones(count, np.float32),
        np.zeros(count, np.uint64),
        np.zeros((count, 0), SYMBOL),
        np.zeros(count, np.int32),
        np.zeros(count, np.float32),
        stream,
        np.zeros(count, bool),
        np.zeros(count, bool),
    )


def _scatter(
    tracer: _Tracer,
    paths: _Paths,
    surface: _Surface,
    histories: _Recorder,
    truth: _TruthSums,
    bounce: int,
    stratified: Float32 | None,
    stratified_sky: Float32 | None,
    parts: list[Part],
    shadow: _Shadow | None = None,
    stratified_sun: Float32 | None = None,
) -> _Paths:
    """Record the lights at this vertex and sample the next ray; returns the surviving paths."""
    table = tracer.scene.materials
    settings = tracer.settings
    material = surface.material
    if (table.has_specular or table.has_coat) and settings.caustic_roughening:
        material = np.where(paths.diffused, table.caustic_twin[material], material)
    kind = table.kind[material]
    # both normals towards the side the ray came from
    back = _dot(surface.geometric, paths.direction) > 0
    geometric = np.where(back[:, None], -surface.geometric, surface.geometric)
    shading = np.where(back[:, None], -surface.shading, surface.shading)
    wo = -paths.direction
    cos_o = np.maximum(_dot(shading, wo), 1e-4)

    # textures: the fraction of the second spectrum and a factor on the weight
    weight = paths.weight
    mix = table.mix[material].copy()
    tint = np.ones(len(material), np.float32)  # the factor on a mixture's first spectrum
    which = table.tint_texture[material]
    for t in np.unique(which[which >= 0]):
        at = which == t
        tint[at] = sample_texture(table.textures[t], surface.uv[at])
    textured = (table.mix_texture[material] >= 0) | (table.scale_texture[material] >= 0)
    if textured.any():
        weight = weight.copy()
        for ids, apply_mix in ((table.mix_texture, True), (table.scale_texture, False)):
            which = ids[material]
            for t in np.unique(which[which >= 0]):
                at = which == t
                value = sample_texture(table.textures[t], surface.uv[at])
                if apply_mix:
                    mix[at] = value
                else:
                    weight[at] *= value
    symbol_1 = table.first[material]
    symbol_2 = np.where(mix > 0, table.second[material], symbol_1)
    vertex = _Vertex(
        paths, material, kind, geometric, shading, wo, cos_o, weight, mix, symbol_1, symbol_2, tint
    )

    # the sun
    sun = np.broadcast_to(tracer.sun32, shading.shape)
    index, lit = _visible(
        tracer,
        vertex,
        surface.point,
        sun,
        ground_above=tracer.sun32[2] > 0,
        edge_kind=0,
        known=None if shadow is None else (shadow.cast, shadow.blocked),
    )
    if bounce == 0:
        reflected = np.zeros(len(material), bool)
        reflected[index] = True
        # a camera path's weight is 1, so here ``weight`` is the factor of the scale map
        seen = reflected & lit
        if shadow is None:
            truth.first_hit(paths.pixel // truth.groups, surface, seen, mix, parts, weight, tint)
        else:  # once for each camera sample, whose own entries come first
            own = np.arange(len(shadow.dark))
            truth.first_hit(
                paths.pixel[own] // truth.groups,
                surface.take(own),
                seen[own],
                mix[own],
                [_first(part, len(own)) for part in parts],
                weight[own] * shadow.times,
                tint[own],
            )
    fresnel = np.flatnonzero(kind == SPECULAR)
    if len(fresnel):
        index = index[kind[index] != SPECULAR]  # they see the disc instead
    share = np.full((len(index), 1), 1.0 / settings.samples_per_pixel, np.float32)
    _light_records(tracer, histories, vertex, index, sun[index], 0, share)
    if len(fresnel):
        numbers = stratified_sun
        if numbers is None:
            numbers = uniform(paths.stream, bounce, SUN, 2)
        _glint(tracer, histories, vertex, surface.point, fresnel, numbers)

    # the sky, sampled towards its bright parts and weighted against surface sampling (MIS)
    if tracer.sky_importance is not None:
        numbers = uniform(paths.stream, bounce, SKY, 2)
        if stratified_sky is not None:
            numbers = stratified_sky
        towards, density = tracer.sky_importance.sample(numbers)
        index, _ = _visible(tracer, vertex, surface.point, towards, ground_above=True, edge_kind=1)
        if len(index):
            wi = towards[index]
            other = _bsdf_density(
                table, material[index], shading[index], wo[index], wi, cos_o[index]
            )
            below = (density[index] + other)[:, None] * settings.samples_per_pixel
            share = tracer.sky_values(wi) / below
            lobe_share = None
            if tracer.mirrors:  # their lobes see the sky as a mirror does
                narrow = _narrow_lobes(table, material[index])
                if narrow.any():
                    lobe_share = (tracer.sky_values(wi, narrow) / below).astype(np.float32)
            _light_records(
                tracer,
                histories,
                vertex,
                index,
                wi,
                1,
                share.astype(np.float32),
                lobe_share,
            )

    # the next direction, and the spectrum of the sampled term
    mixed = np.flatnonzero(mix > 0)
    symbol = symbol_1.copy()
    chosen = mixed[uniform(paths.stream[mixed], bounce, MIXTURE)[:, 0] < mix[mixed]]
    symbol[chosen] = symbol_2[chosen]
    if (tint != 1).any():  # a path that goes on from the first spectrum carries its factor
        first_taken = np.ones(len(material), np.float32)
        first_taken[chosen] = 0
        first_taken[kind == GLOSS] = 0  # only its substrate has the map: see _sample_gloss
        weight = weight * np.where(first_taken > 0, tint, 1.0).astype(np.float32)
    u = uniform(paths.stream, bounce, BSDF, 3)
    if stratified is not None:
        u[:, :2] = stratified
    gloss_pick = (
        uniform(paths.stream, bounce, GLOSS_NUMBERS)[:, 0] if (kind == GLOSS).any() else None
    )
    narrow = np.zeros(len(material), bool)  # the sampled term is a narrow lobe or a mirror
    new_direction, symbol, factor = _sample(
        table, material, symbol, shading, wo, cos_o, u, gloss_pick, tint, narrow
    )
    extra = None
    # a narrow reflection in a coat is a mirror's: what it shows is not blurred
    sharp = narrow & (table.caustic_twin[material] != material)
    if len(fresnel):
        sampled, chosen_symbols, gain, sharp[fresnel] = specular.sample(
            table,
            material[fresnel],
            shading[fresnel],
            wo[fresnel],
            cos_o[fresnel],
            u[fresnel],
            new_direction[fresnel],
            uniform(paths.stream[fresnel], bounce, SPECULAR_NUMBERS, 3).astype(np.float64),
        )
        new_direction[fresnel] = sampled
        factor[fresnel] = gain.astype(np.float32)
        symbol[fresnel] = chosen_symbols[:, 0]
        narrow[fresnel] = sharp[fresnel]
        extra = np.full((len(material), specular.TERM_SYMBOLS - 1), NO_SYMBOL)
        extra[fresnel] = chosen_symbols[:, 1:]
    weight = weight * factor
    # a sample below the true surface (smooth normals) carries nothing
    above = _dot(geometric, new_direction)
    leaf_through = (kind == LEAF) & (_dot(shading, new_direction) < 0)
    keep = (factor > 0) & np.where(leaf_through, above < 0, above > 0)
    if bounce >= settings.roulette_from:
        keep &= uniform(paths.stream, bounce, ROULETTE)[:, 0] < settings.roulette_survival
        weight = weight / np.float32(settings.roulette_survival)

    index = np.flatnonzero(keep)
    symbols, length, key = _append(
        paths.symbols[index], paths.length[index], paths.key[index], symbol[index], tracer.keys
    )
    if extra is not None:  # the second and third spectrum of a pane's interior
        for column in range(extra.shape[1]):
            symbols, length, key = _append(symbols, length, key, extra[index, column], tracer.keys)
    origin = tracer.spawn(surface.point[index], geometric[index], new_direction[index])
    pdf = np.zeros(len(index), np.float32)
    if tracer.sky_importance is not None:
        pdf = _bsdf_density(
            table,
            material[index],
            shading[index],
            wo[index],
            new_direction[index],
            cos_o[index],
        )
        # a mirror's direction has no density: next-event estimation can never draw it
        pdf[sharp[index] & (table.alpha[material[index]] == 0)] = MIRROR_DENSITY
    return _Paths(
        paths.pixel[index],
        origin,
        new_direction[index],
        weight[index],
        key,
        symbols,
        length,
        pdf,
        paths.stream[index],
        paths.diffused[index] | ~sharp[index],
        narrow[index],
        None if paths.split is None else paths.split[index],
        None if paths.extra is None else paths.extra[index],
    )


def _glint(
    tracer: _Tracer,
    histories: _Recorder,
    vertex: _Vertex,
    point: FloatArray,
    fresnel: np.ndarray,
    numbers: Float32,
) -> None:
    """The sun at Fresnel vertices, as a disc.

    A rough surface takes one direction of the disc per sample, weighted as the point sun
    would be with the BSDF there. A smooth one mirrors the view: it sees the disc's radiance
    or nothing, and its interior (a pane's) takes the disc direction like a rough one.
    """
    settings, table = tracer.settings, tracer.scene.materials
    n = len(vertex.material)
    towards = np.broadcast_to(tracer.sun32, vertex.shading.shape).copy()
    if settings.sun_radius_deg > 0:
        towards[fresnel] = glint.disc_directions(
            tracer.sun, settings.sun_radius_deg, numbers[fresnel]
        )
    selected = np.zeros(n, bool)
    selected[fresnel] = True
    index, _ = _visible(
        tracer,
        vertex,
        point,
        towards,
        ground_above=tracer.sun32[2] > 0,
        edge_kind=0,
        only=selected,
        count=False,  # the point sun's ray from here was counted
    )
    index = index[towards[index, 2] > 0]  # the part of the disc above the horizon
    share = np.full((len(index), 1), 1.0 / settings.samples_per_pixel, np.float32)
    _light_records(tracer, histories, vertex, index, towards[index], 0, share)

    smooth = fresnel[table.alpha[vertex.material[fresnel]] == 0]
    if not len(smooth) or settings.sun_radius_deg <= 0:
        return
    towards[smooth] = specular.reflected_about(vertex.shading[smooth], vertex.wo[smooth])
    # the angle to the sun, from the chord: a cosine would lose it at this size
    chord = np.linalg.norm(towards[smooth].astype(np.float64) - tracer.sun, axis=1)
    disc = chord <= 2.0 * math.sin(math.radians(settings.sun_radius_deg) / 2)
    inside = smooth[disc & (towards[smooth, 2] > 0)]  # above the horizon
    selected[:] = False
    selected[inside] = True
    index, _ = _visible(
        tracer,
        vertex,
        point,
        towards,
        ground_above=tracer.sun32[2] > 0,
        edge_kind=0,
        only=selected,
        count=False,
    )
    if not len(index):
        return
    paths = vertex.paths.take(index)
    seen = vertex.weight[index] * np.float32(
        glint.disc_radiance_factor(settings.sun_radius_deg) / settings.samples_per_pixel
    )
    for symbols, factor in specular.mirror(table, vertex.material[index], vertex.cos_o[index]):
        _record(
            tracer, histories, paths, symbols[:, 0], 0, (seen * factor.astype(np.float32))[:, None]
        )


@dataclass
class _Vertex:
    """The surface vertex of each path, with what its BSDF needs."""

    paths: _Paths
    material: NDArray[np.int64]
    kind: np.ndarray
    geometric: Float32
    shading: Float32
    wo: Float32
    cos_o: Float32
    weight: Float32
    mix: Float32
    symbol_1: NDArray[np.int64]
    symbol_2: NDArray[np.int64]
    tint: Float32


@dataclass
class _Shadow:
    """The camera hits of a batch against the sun, probed before any random number."""

    material: NDArray[np.int64]
    kind: np.ndarray
    geometric: Float32
    shading: Float32
    cast: NDArray[np.bool_]  # per entry: its sun ray is known
    blocked: NDArray[np.bool_]  # ... and met something
    dark: NDArray[np.bool_]  # per camera hit: no direct sun
    times: Float32  # per camera hit: how many ways it is followed


def _probe_sun(tracer: _Tracer, surface: _Surface, direction: Float32) -> _Shadow:
    back = _dot(surface.geometric, direction) > 0
    probe = _Shadow(
        surface.material,
        tracer.scene.materials.kind[surface.material],
        np.where(back[:, None], -surface.geometric, surface.geometric),
        np.where(back[:, None], -surface.shading, surface.shading),
        np.zeros(len(back), bool),
        np.zeros(len(back), bool),
        np.zeros(len(back), bool),
        np.ones(len(back), np.float32),
    )
    sun = np.broadcast_to(tracer.sun32, probe.shading.shape)
    _, lit = _visible(
        tracer, probe, surface.point, sun, ground_above=tracer.sun32[2] > 0, edge_kind=0
    )
    probe.cast = _faces(probe, sun)
    probe.blocked = probe.cast & ~lit
    probe.dark = ~lit
    return probe


def _split(
    paths: _Paths, surface: _Surface, shadow: _Shadow, source: np.ndarray, which: np.ndarray
) -> tuple[_Paths, _Surface]:
    """The batch with the further replicates ``which`` of the hits ``source`` after its own
    entries, and each hit that is split weighted by one over the number of ways."""
    count = len(shadow.dark)
    every = np.concatenate([np.arange(count), source])
    out = paths.take(every)
    out.weight = out.weight / shadow.times[every]
    out.stream = replicate_streams(out.stream, np.concatenate([np.zeros(count, np.int64), which]))
    out.extra = np.arange(len(every)) >= count
    shadow.cast, shadow.blocked = shadow.cast[every], shadow.blocked[every]
    return out, surface.take(every)


def _extended(parts: list[Part], source: np.ndarray, count: int) -> list[Part]:
    """The fractions with those of the replicates, which lie where their hits do."""
    out: list[Part] = []
    for at, rows, fractions, classes, under_map in parts:
        place = np.full(count, -1, np.int64)
        place[at] = np.arange(len(at))
        of = place[source]
        have = np.flatnonzero(of >= 0)
        out.append(
            (
                np.concatenate([at, count + have]),
                rows,
                np.concatenate([fractions, fractions[:, of[have]]], axis=1),
                classes,
                under_map,
            )
        )
    return out


def _first(part: Part, count: int) -> Part:
    """The entries of ``part`` among the first ``count``."""
    at, rows, fractions, classes, under_map = part
    own = at < count
    return at[own], rows, fractions[:, own], classes, under_map


def _joined(first: _Paths, second: _Paths) -> _Paths:
    """The paths of both, in that order; a camera hit's split number is -1 where there is none."""
    width = max(first.symbols.shape[1], second.symbols.shape[1])

    def padded(symbols: np.ndarray) -> np.ndarray:
        out = np.zeros((len(symbols), width), SYMBOL)
        out[:, : symbols.shape[1]] = symbols
        return out

    def optional(name: str, missing: int) -> np.ndarray | None:
        values = [getattr(p, name) for p in (first, second)]
        if all(v is None for v in values):
            return None
        kind = next(v for v in values if v is not None).dtype
        return np.concatenate(
            [
                np.full(len(p.pixel), missing, kind) if v is None else v
                for p, v in zip((first, second), values, strict=True)
            ]
        )

    merged = [
        np.concatenate([getattr(first, f.name), getattr(second, f.name)])
        for f in fields(_Paths)
        if f.name not in ("symbols", "split", "extra")
    ]
    pixel, origin, direction, weight, key, length, pdf, stream, diffused, narrow = merged
    return _Paths(
        pixel,
        origin,
        direction,
        weight,
        key,
        np.concatenate([padded(first.symbols), padded(second.symbols)]),
        length,
        pdf,
        stream,
        diffused,
        narrow,
        optional("split", -1),
        optional("extra", 0),
    )


def _originals(paths: _Paths, index: np.ndarray) -> int:
    """How many of the paths ``index`` are not further replicates of a split."""
    return len(index) if paths.extra is None else int(np.count_nonzero(~paths.extra[index]))


def _faces(vertex: _Vertex | _Shadow, towards: np.ndarray) -> NDArray[np.bool_]:
    """Whether light from ``towards`` reaches the surface's viewed side, or a leaf's back."""
    cosine = _dot(vertex.shading, towards)
    side = _dot(vertex.geometric, towards)
    reflects = (side > 0) & (cosine > 0)
    passes = (vertex.kind == LEAF) & (side < 0) & (cosine < 0)
    return np.asarray(reflects | passes, bool)


def _visible(
    tracer: _Tracer,
    vertex: _Vertex | _Shadow,
    point: FloatArray,
    towards: np.ndarray,
    ground_above: bool,
    edge_kind: int,
    known: tuple[np.ndarray, np.ndarray] | None = None,
    only: np.ndarray | None = None,
    count: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """``(index, lit)``: the vertices a light from ``towards`` reaches, and the same as a mask.

    A light reaches a surface from its viewed side, and a leaf also from behind. ``count``:
    include these rays in the terrain's edge shares; off for further sun rays of a vertex.
    """
    wanted = _faces(vertex, towards)
    need = np.flatnonzero(wanted if only is None else wanted & only)
    lit = np.zeros(len(vertex.material), bool)
    if known is not None:  # rays already traced, which a replicate shares with its hit
        cast, blocked_before = known
        lit[need] = cast[need] & ~blocked_before[need]
        need = need[~cast[need]]
    if len(need):
        direction = np.ascontiguousarray(towards[need], np.float32)
        origin = tracer.spawn(point[need], vertex.geometric[need], direction)
        blocked = tracer.scene.intersector.occluded(origin, direction)
        terrain = tracer.scene.terrain
        if terrain is not None:
            blocked |= terrain.occluded(origin, direction)
            if count:
                tracer.count_edge(edge_kind, origin[~blocked], direction[~blocked])
        elif ground_above:
            blocked |= tracer.shut_out(origin, direction)
        lit[need] = ~blocked
    return np.flatnonzero(lit), lit


def _light_records(
    tracer: _Tracer,
    histories: _Recorder,
    vertex: _Vertex,
    index: np.ndarray,
    wi: np.ndarray,
    channel: int,
    share: np.ndarray,
    lobe_share: np.ndarray | None = None,
) -> None:
    """One record per spectral term of the BSDF for light arriving from ``wi``.

    ``index`` selects the lit vertices; ``wi`` and ``share`` (the light's weight per channel,
    ``(n, k)``) have one row for each of them. ``lobe_share``, if given, replaces ``share`` for
    the lobes of glass, bare metal and gloss (its rows equal ``share``'s where the lobe is not
    narrow).
    """
    if not len(index):
        return
    table = tracer.scene.materials
    material = vertex.material[index]
    kind = vertex.kind[index]
    normal = vertex.shading[index]
    cosine = _dot(normal, wi)
    through = (kind == LEAF) & (cosine < 0)
    first = np.where(through, table.second[material], vertex.symbol_1[index])
    base = vertex.weight[index] * np.abs(cosine) * np.float32(1.0 / math.pi)
    fresnel = np.flatnonzero(kind == SPECULAR)
    base[fresnel] = 0.0  # recorded term by term below
    glossy = np.flatnonzero(kind == GLOSS)
    if len(glossy):  # the substrate under the gloss gets what the lobe leaves it
        base[glossy] *= _substrate(
            table, material[glossy], vertex.cos_o[index][glossy], cosine[glossy]
        )
    mix = vertex.mix[index]
    paths = vertex.paths.take(index)
    _record(
        tracer,
        histories,
        paths,
        first,
        channel,
        share * (base * (1 - mix) * vertex.tint[index])[:, None],
    )
    _record(
        tracer, histories, paths, vertex.symbol_2[index], channel, share * (base * mix)[:, None]
    )
    lobe = share if lobe_share is None else lobe_share
    if len(fresnel):
        _specular_records(
            tracer, histories, vertex, index, paths, wi, channel, share, lobe, fresnel
        )
    if len(glossy):
        value, schlick = _ggx_term(
            normal[glossy],
            vertex.wo[index][glossy],
            wi[glossy],
            table.alpha[material[glossy]],
            vertex.cos_o[index][glossy],
        )
        value = value * vertex.weight[index][glossy] * table.lobe[material[glossy]]
        part = paths.take(glossy)
        f0 = table.second[material[glossy]]
        white = np.full(len(glossy), NO_SYMBOL)
        _record(
            tracer, histories, part, f0, channel, lobe[glossy] * (value * (1 - schlick))[:, None]
        )
        _record(tracer, histories, part, white, channel, lobe[glossy] * (value * schlick)[:, None])


def _specular_records(
    tracer: _Tracer,
    histories: _Recorder,
    vertex: _Vertex,
    index: np.ndarray,
    paths: _Paths,
    wi: np.ndarray,
    channel: int,
    share: np.ndarray,
    lobe_share: np.ndarray,
    rows: np.ndarray,
) -> None:
    """The records of the Fresnel surfaces among the lit vertices (``rows`` of ``index``)."""
    at = index[rows]
    found = specular.terms(
        tracer.scene.materials,
        vertex.material[at],
        vertex.shading[at],
        vertex.wo[at],
        wi[rows],
        vertex.cos_o[at],
    )
    part = paths.take(rows)
    for number, (symbols, value) in enumerate(found):
        light = lobe_share if number < specular.LOBE_TERMS else share
        weight = light[rows] * (vertex.weight[at] * value.astype(np.float32))[:, None]
        keep = np.flatnonzero(np.any(weight != 0, axis=1))
        if not len(keep):
            continue
        names, length, key = part.symbols[keep], part.length[keep], part.key[keep]
        for column in range(symbols.shape[1]):
            names, length, key = _append(names, length, key, symbols[keep, column], tracer.keys)
        histories.add(part.pixel[keep], key, names, length, channel, weight[keep])


def _record(
    tracer: _Tracer,
    histories: _Recorder,
    paths: _Paths,
    symbol: np.ndarray,
    channel: int,
    weight: np.ndarray,
) -> None:
    index = np.flatnonzero(np.any(weight != 0, axis=1))
    if not len(index):
        return
    symbols, length, key = _append(
        paths.symbols[index], paths.length[index], paths.key[index], symbol[index], tracer.keys
    )
    histories.add(
        paths.pixel[index],
        key,
        symbols,
        length,
        channel,
        weight[index],
        None if paths.split is None else paths.split[index],
    )


def _narrow_lobes(table: MaterialTable, material: np.ndarray) -> NDArray[np.bool_]:
    """Which materials have a lobe so narrow that it looks the sky up as a mirror does: glass,
    bare metal and gloss of roughness below :data:`~orss.render.specular.CAUSTIC_ALPHA`."""
    kind = table.kind[material]
    out: NDArray[np.bool_] = ((kind == SPECULAR) | (kind == GLOSS)) & (
        table.alpha[material].astype(np.float64) < CAUSTIC_ALPHA
    )
    return out


def _bsdf_density(
    table: MaterialTable,
    material: np.ndarray,
    n: np.ndarray,
    wo: np.ndarray,
    wi: np.ndarray,
    cos_o: np.ndarray,
) -> Float32:
    """Density per steradian with which :func:`_sample` draws ``wi``."""
    kind = table.kind[material]
    cosine = _dot(n, wi)
    out = np.maximum(cosine, 0) * np.float32(1.0 / math.pi)
    leaf = kind == LEAF
    out[leaf] = np.abs(cosine[leaf]) * np.float32(0.5 / math.pi)
    gloss = np.flatnonzero(kind == GLOSS)
    if len(gloss):
        normal, view, light = n[gloss], wo[gloss], wi[gloss]
        half = view + light
        half /= np.maximum(np.linalg.norm(half, axis=1, keepdims=True), 1e-12)
        c_h = np.clip(_dot(normal, half), 0, 1).astype(np.float64)
        o_h = np.clip(_dot(view, half), 1e-6, 1)
        a2 = table.alpha[material[gloss]].astype(np.float64) ** 2
        d = a2 / (math.pi * (c_h**2 * (a2 - 1) + 1) ** 2)
        out[gloss] = 0.5 * out[gloss] + 0.5 * d * c_h / (4 * o_h)
    fresnel = np.flatnonzero(kind == SPECULAR)
    if len(fresnel):
        out[fresnel] = specular.density(
            table, material[fresnel], n[fresnel], wo[fresnel], wi[fresnel], cos_o[fresnel]
        )
    result: Float32 = out.astype(np.float32)
    return result


def _substrate(
    table: MaterialTable, material: np.ndarray, cos_o: np.ndarray, cos_i: np.ndarray
) -> Float32:
    """``g(cos_o) g(cos_i) / n`` of :mod:`orss.render.gloss`."""
    rows = table.gloss_row[material]

    def g(mu: np.ndarray) -> np.ndarray:
        x = np.sqrt(np.clip(mu, 0.0, 1.0).astype(np.float64)) * (TABLE_SIZE - 1)
        low = np.minimum(x.astype(np.int64), TABLE_SIZE - 2)
        part = x - low
        out = table.gloss_g[rows, low] * (1 - part) + table.gloss_g[rows, low + 1] * part
        return np.asarray(out)

    norm = table.gloss_norm[rows]
    out = np.where(norm > 1e-6, g(cos_o) * g(cos_i) / np.maximum(norm, 1e-6), 0.0)
    result: Float32 = out.astype(np.float32)
    return result


def _ggx_term(
    n: np.ndarray, wo: np.ndarray, wi: np.ndarray, alpha: np.ndarray, cos_o: np.ndarray
) -> tuple[Float32, Float32]:
    """``(D G / (4 cos_o), s)``: the gloss lobe times cos_i without its Fresnel factor.

    D is the GGX normal distribution and G the separable Smith term (Walter et al. 2007, eqs.
    33, 34); ``s = (1 - wo.h)^5``.
    """
    h = wo + wi
    h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
    cos_i = _dot(n, wi)
    cos_h = _dot(n, h)
    a2 = alpha.astype(np.float64) ** 2
    d = a2 / (math.pi * (cos_h.astype(np.float64) ** 2 * (a2 - 1) + 1) ** 2)

    def g1(c: np.ndarray) -> np.ndarray:
        c = np.maximum(c.astype(np.float64), 1e-6)
        return np.asarray(2.0 / (1.0 + np.sqrt(1.0 + a2 * (1.0 / c**2 - 1.0))))

    value = np.where(cos_i > 0, d * g1(cos_i) * g1(cos_o) / (4.0 * cos_o), 0.0)
    s = np.clip(1.0 - _dot(wo, h), 0.0, 1.0) ** 5
    return value.astype(np.float32), s.astype(np.float32)


def _local_to_world(n: np.ndarray, cos_theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Directions at polar angle ``cos_theta`` and azimuth ``phi`` about unit normals."""
    # an orthonormal frame (Duff et al., JCGT 6(1), 2017)
    sign = np.where(n[:, 2] >= 0, 1.0, -1.0).astype(np.float32)
    a = -1.0 / (sign + n[:, 2])
    b = n[:, 0] * n[:, 1] * a
    t = np.stack([1 + sign * n[:, 0] ** 2 * a, sign * b, -sign * n[:, 0]], axis=1)
    bt = np.stack([b, sign + n[:, 1] ** 2 * a, -n[:, 1]], axis=1)
    sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta**2))
    return np.asarray(
        t * (sin_theta * np.cos(phi))[:, None]
        + bt * (sin_theta * np.sin(phi))[:, None]
        + n * cos_theta[:, None]
    )


def _sample(
    table: MaterialTable,
    material: np.ndarray,
    symbol: np.ndarray,
    n: np.ndarray,
    wo: np.ndarray,
    cos_o: np.ndarray,
    u: Float32,
    gloss_pick: Float32 | None,
    tint: np.ndarray,
    narrow: np.ndarray | None = None,
) -> tuple[Float32, np.ndarray, Float32]:
    """Next direction, the symbol of the sampled term and its wavelength-independent weight.

    ``narrow`` is set where the sampled term is a narrow lobe of gloss."""
    count = len(material)
    kind = table.kind[material]
    two_pi = np.float32(2 * math.pi)
    direction = _local_to_world(n, np.sqrt(1.0 - u[:, 0]), two_pi * u[:, 1])
    factor = np.ones(count, np.float32)
    leaf = kind == LEAF
    if leaf.any():
        through = np.flatnonzero(leaf & (u[:, 2] < 0.5))
        along = _dot(direction[through], n[through])[:, None]
        direction[through] -= 2 * along * n[through]
        symbol[through] = table.second[material[through]]
        factor[leaf] = 2.0
    gloss = np.flatnonzero(kind == GLOSS)
    if len(gloss):
        assert gloss_pick is not None  # noqa: S101 - drawn where there is gloss
        _sample_gloss(
            gloss,
            table,
            material,
            n,
            wo,
            cos_o,
            u,
            gloss_pick,
            direction,
            symbol,
            factor,
            tint,
            np.zeros(count, bool) if narrow is None else narrow,
        )
    return direction.astype(np.float32), symbol, factor


def _sample_gloss(
    index: np.ndarray,
    table: MaterialTable,
    material: np.ndarray,
    n: np.ndarray,
    wo: np.ndarray,
    cos_o: np.ndarray,
    u: np.ndarray,
    gloss_pick: np.ndarray,
    direction: np.ndarray,
    symbol: np.ndarray,
    factor: np.ndarray,
    tint: np.ndarray,
    narrow: np.ndarray,
) -> None:
    """One-sample mixture of cosine and GGX-normal sampling, then one spectral term.

    The three terms of ``f cos / pdf`` are non-negative and wavelength independent apart from
    their spectrum, so one is chosen in proportion to its weight and carries their sum.
    """
    a = table.alpha[material[index]]
    normal, out = n[index], wo[index]
    u0, u1 = u[index, 0].astype(np.float64), u[index, 1]
    cos_h = np.sqrt((1 - u0) / (1 + (a.astype(np.float64) ** 2 - 1) * u0)).astype(np.float32)
    h = _local_to_world(normal, cos_h, np.float32(2 * math.pi) * u1)
    reflected = 2 * _dot(out, h)[:, None] * h - out
    specular = u[index, 2] < 0.5
    wi = np.where(specular[:, None], reflected, direction[index]).astype(np.float32)

    cos_i = _dot(normal, wi)
    pdf = _bsdf_density(table, material[index], normal, out, wi, cos_o[index])
    value, s = _ggx_term(normal, out, wi, a, cos_o[index])
    value = value * table.lobe[material[index]]
    ok = cos_i > 0
    substrate = _substrate(table, material[index], cos_o[index], cos_i)
    diffuse = np.where(ok, cos_i / math.pi * substrate, 0.0)
    value = np.where(ok, value, 0.0)
    total = diffuse + value
    pick = gloss_pick[index] * total
    is_diffuse = pick < diffuse
    is_f0 = ~is_diffuse & (pick < diffuse + value * (1 - s))
    symbol[index] = np.where(
        is_diffuse, symbol[index], np.where(is_f0, table.second[material[index]], NO_SYMBOL)
    )
    narrow[index] = ~is_diffuse & (a.astype(np.float64) < CAUSTIC_ALPHA)
    mapped = np.where(is_diffuse, tint[index], 1.0)  # the substrate's map
    factor[index] = np.where(ok, mapped * total / np.maximum(pdf, 1e-12), 0.0)
    direction[index] = wi


class _TruthSums:
    def __init__(
        self, scene: TraceScene, n_pix: int, spp: int, groups: int, surface_shares: bool
    ) -> None:
        self.scene, self.n_pix, self.spp = scene, n_pix, spp
        self.n_symbols = max(scene.materials.n_symbols, 1)
        #: (pixel * n_symbols + symbol, sum of shares) of each batch, if asked for
        self.shares: list[tuple[np.ndarray, np.ndarray]] | None = [] if surface_shares else None
        self.groups = groups
        self.material = np.zeros(n_pix * scene.n_material_names)
        self.classes = np.zeros(n_pix * scene.n_classes)
        self.count = np.zeros(n_pix)
        self.shadow = np.zeros(n_pix)
        self.height = np.zeros(n_pix)
        self.missed = np.zeros(n_pix, bool)
        self.ground = np.zeros(n_pix)
        self.over_ground = np.zeros(n_pix)  # samples with terrain under them
        ids = scene.geometry.instance_id
        #: instance ids, the ground (id 0) last
        self.ids = np.concatenate([ids, [0]])
        self.classes_of = np.concatenate([scene.geometry.class_index, [scene.ground_class]])
        self.seen: list[np.ndarray] = []
        self.on_water = None if scene.water is None else np.zeros(n_pix, bool)

    def water_hit(
        self,
        pixel: np.ndarray,
        point: FloatArray,
        lit: np.ndarray,
        material: int,
        label: int,
    ) -> None:
        """Camera samples that meet water: the material and class ``material``, ``label``.
        ``lit`` is the sun on the water's surface, not on the bottom: it gives the shadow
        fraction."""
        n = self.n_pix
        assert self.on_water is not None  # noqa: S101 - with water
        self.on_water[pixel] = True
        self.material += np.bincount(
            pixel * self.scene.n_material_names + material, minlength=self.material.size
        )
        self.classes += np.bincount(
            pixel * self.scene.n_classes + label, minlength=self.classes.size
        )
        self.count += np.bincount(pixel, minlength=n)
        self.shadow += np.bincount(pixel, weights=~lit, minlength=n)
        self.height += np.bincount(pixel, weights=point[:, 2], minlength=n)
        self.seen.append(pixel * len(self.ids) + len(self.ids) - 1)

    def miss(self, pixel: np.ndarray) -> None:
        self.missed[pixel] = True

    def first_hit(
        self,
        pixel: np.ndarray,
        surface: _Surface,
        lit: np.ndarray,
        mix: np.ndarray,
        parts: list[Part],
        scale: np.ndarray,
        tint: np.ndarray,
    ) -> None:
        scene, n = self.scene, self.n_pix
        slot = np.where(surface.instance < 0, len(self.ids) - 1, surface.instance)
        first, second = 1 - mix, mix
        # whether the hit's own spectra make up its reflectance (not on a layered surface)
        own = np.ones(len(pixel), np.float32)
        if parts:  # a layered surface adds its fractions, not the material that was picked
            plain = np.ones(len(pixel), np.float32)
            for at, rows, fractions, labels, under_map in parts:
                for label, fraction in zip(labels, fractions, strict=True):
                    if label >= 0:  # this much of the hit is the layer's class, not its own
                        for name, sign in ((label, 1), (self.classes_of[slot[at]], -1)):
                            self.classes += sign * np.bincount(
                                pixel[at] * scene.n_classes + name,
                                weights=fraction,
                                minlength=self.classes.size,
                            )
                # under a map the hit's own entry stands for the first of the materials,
                # with the others (dirt) already in its spectra
                taken = 1 if under_map else 0
                plain[at] = fractions[0] if under_map else 0.0
                if not under_map:
                    own[at] = 0.0
                for row, fraction in zip(rows[taken:], fractions[taken:], strict=True):
                    self.material += np.bincount(
                        pixel[at] * scene.n_material_names + scene.material_name[row],
                        weights=fraction,
                        minlength=self.material.size,
                    )
            first, second = first * plain, second * plain
        for names, share in ((scene.material_name, first), (scene.second_name, second)):
            self.material += np.bincount(
                pixel * scene.n_material_names + names[surface.material],
                weights=share,
                minlength=self.material.size,
            )
        if self.shares is not None:
            layered = [part for part in parts if not part[4]]
            share = own * scale
            self._add_shares(
                pixel, surface.material, (1 - mix) * share * tint, mix * share, own, layered
            )
        self.classes += np.bincount(
            pixel * scene.n_classes + self.classes_of[slot], minlength=self.classes.size
        )
        self.count += np.bincount(pixel, minlength=n)
        self.shadow += np.bincount(pixel, weights=~lit, minlength=n)
        height = surface.point[:, 2]
        if scene.terrain is None:
            self.height += np.bincount(pixel, weights=height, minlength=n)
        else:
            ground = self._ground(scene.terrain, surface)
            over = np.isfinite(ground)
            height = (height - ground)[over]
            z0 = scene.terrain.surface.reference_m + scene.terrain.origin_m[2]
            self.height += np.bincount(pixel[over], weights=height, minlength=n)
            self.ground += np.bincount(pixel[over], weights=ground[over] + z0, minlength=n)
            self.over_ground += np.bincount(pixel[over], minlength=n)
        self.seen.append(pixel * len(self.ids) + slot)

    def _ground(self, terrain: TerrainMesh, surface: _Surface) -> FloatArray:
        """z of the terrain under each hit: the hit itself on the terrain, else looked up (NaN
        for an object beyond the mesh)."""
        ground = surface.point[:, 2].copy()
        above = np.flatnonzero(surface.instance >= 0)
        if above.size:
            x, y = (surface.point[above, :2] + terrain.origin_m[:2]).T
            z = terrain.surface.height(x, y, outside_nan=True)
            ground[above] = z - terrain.origin_m[2]
        return ground

    def _add_shares(
        self,
        pixel: np.ndarray,
        material: np.ndarray,
        first: np.ndarray,
        second: np.ndarray,
        own: np.ndarray,
        parts: list[Part],
    ) -> None:
        """Which spectra make up the reflectance of these first hits.

        ``first`` and ``second`` are the shares of each hit's own two spectra (0 on a layered
        surface, whose ``parts`` carry it instead, and 0 for the second unless it is a mixture:
        that of a leaf or a gloss is not a reflectance). ``own`` is the hit's share before any
        map: the lobe of a coat is added by it.
        """
        table = self.scene.materials
        keys: list[np.ndarray] = []
        values: list[np.ndarray] = []

        def add(where: np.ndarray, symbol: ArrayLike, share: np.ndarray) -> None:
            # Most layers are absent from most hits (92 rows in the worn car park): only what
            # is there is kept, or this would take hundreds of MB in each thread.
            symbol = np.broadcast_to(symbol, share.shape)
            there = np.flatnonzero((share > 0) & (symbol != NO_SYMBOL))
            if there.size:
                symbols = symbol[there]
                keys.append(where[there] * self.n_symbols + symbols)
                values.append(share[there].astype(np.float64))

        add(pixel, table.truth_first[material], first)
        add(pixel, table.coat_symbol[material], own)
        add(pixel, table.second[material], second)
        for at, rows, fractions, _, _ in parts:
            where = pixel[at]
            for row, fraction in zip(rows, fractions, strict=True):
                mix = table.mix[row]
                add(where, table.truth_first[row], fraction * (1 - mix))
                add(where, table.coat_symbol[row], fraction)
                if mix > 0:
                    add(where, table.second[row], fraction * mix)
        assert self.shares is not None  # noqa: S101
        if keys:
            self.shares.append(_summed(np.concatenate(keys), np.concatenate(values)))

    def _surface_shares(self) -> SurfaceShares | None:
        if self.shares is None:
            return None
        keys, values = _summed(
            np.concatenate([np.zeros(0, np.int64), *(k for k, _ in self.shares)]),
            np.concatenate([np.zeros(0), *(v for _, v in self.shares)]),
        )
        pixel, symbol = np.divmod(keys, self.n_symbols)
        return pixel, symbol, values / self.count[pixel]

    def result(self, histories: Histories, truncated: float, vertices: float) -> TraceResult:
        instance = np.full(self.n_pix, -1, np.int64)
        instance_class = np.full(self.n_pix, -1, np.int64)
        if self.seen:
            combined, count = np.unique(np.concatenate(self.seen), return_counts=True)
            pixel, slot = np.divmod(combined, len(self.ids))
            order = np.lexsort((-count, pixel))
            first = order[np.unique(pixel[order], return_index=True)[1]]
            instance[pixel[first]] = self.ids[slot[first]]
            instance_class[pixel[first]] = self.classes_of[slot[first]]
        seen = np.maximum(self.count, 1)
        heights = self.count if self.scene.terrain is None else self.over_ground
        with_height = np.maximum(heights, 1)
        return TraceResult(
            histories,
            self.missed,
            self.material.reshape(self.n_pix, -1) / self.spp,
            # (moving fractions between classes can leave -1e-17 where none is left)
            np.maximum(self.classes, 0).reshape(self.n_pix, -1) / self.spp,
            instance_class,
            instance,
            self.shadow / seen,
            np.where(heights > 0, self.height / with_height, np.nan),
            truncated,
            vertices,
            ground_elevation_m=None
            if self.scene.terrain is None
            else np.where(heights > 0, self.ground / with_height, np.nan),
            surface_shares=self._surface_shares(),
            on_water=self.on_water,
        )


def _summed(keys: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``values`` summed by key, in the order of the keys."""
    unique, inverse = np.unique(keys, return_inverse=True)
    return unique, np.bincount(inverse, weights=values, minlength=len(unique))
