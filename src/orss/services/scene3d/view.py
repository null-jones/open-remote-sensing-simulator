"""Turn a scene into one GLB for looking at, with a description of what is in it.

The view draws the *same* scene the simulator renders: documents are loaded, scatter expanded
and surfaces compiled by the same functions, object transforms are those of
:func:`orss.services.geometry.instances.instances_of`, the camera that of the geometry checks,
and layered surfaces are baked from the very weights the renderer samples. What differs is only
the lighting and the colour: see :mod:`orss.services.scene3d.colour`.

On terrain the ground is the simulation's own elevation mesh, cut and reduced for drawing
(:mod:`orss.services.scene3d.terrain`), and objects stand where
:func:`~orss.scene.placement.seat_scene` puts them on the simulation's mesh, the same call as the
renderer makes.

Positions in the GLB are relative to a local origin (whole metres, at the middle of the
objects), because it holds 32-bit floats: 1 mm at 10 km from the scene origin would be lost.
"""

import hashlib
import io
import json
import math
import pickle
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pydantic import ValidationError

from orss.errors import OrssError, ViewTooLargeError
from orss.geo import TerrainSurface
from orss.render.scene import _plinth_material, sphere_level
from orss.render.water import WATER_LABEL
from orss.render.water_document import bottom_materials, compile_water, document_optics
from orss.scene.drape import draped_mesh
from orss.scene.layered import CompiledMaterial, CompiledScene, CompiledSurface, compile_scene
from orss.scene.placement import Placement, objects_extent, seat_scene
from orss.scene.plinth import plinth_mesh
from orss.scene.scatter import Bounds
from orss.scene.spec.models import (
    Box,
    ClassSpectrum,
    ConstantSpectrum,
    Cylinder,
    ExtrudedPolygon,
    LibrarySpectrum,
    Mesh,
    Plane,
    PolygonRegion,
    RectangleRegion,
    SceneObject,
    SceneSpec,
    Sphere,
    TabulatedSpectrum,
    TerrainGround,
)
from orss.scene.spec.surface_checks import estimate_seconds_per_million, rectangle_corners
from orss.scene.spec.surfaces import AreaShape, LayeredMaterial
from orss.scene.spec.water import WaterBody
from orss.scene.surface.areas import InsideAreas
from orss.scene.terrain import refuse_terrain
from orss.services._common import escape_text
from orss.services.geometry.camera import Camera
from orss.services.geometry.checks import check_geometry
from orss.services.geometry.instances import Instances, instances_of, seated
from orss.services.geometry.models import GeometryReport
from orss.services.geometry.plan import water_sentence
from orss.services.run.water import clarity_sentence, document_clarity
from orss.services.scene3d.colour import (
    linear_to_srgb,
    reflectance_to_linear_rgb,
    srgb_to_linear,
)
from orss.services.scene3d.gltf import GlbBuilder, Primitive
from orss.services.scene3d.meshes import (
    CutOut,
    MeshLoader,
    SimpleMesh,
    ViewMesh,
    _from_render,
    extruded,
    primitive,
)
from orss.services.scene3d.models import (
    SceneViewInfo,
    ViewCamera,
    ViewCheck,
    ViewGround,
    ViewObject,
    ViewSun,
    ViewTerrain,
    ViewTexture,
    ViewWater,
    ViewWaterZone,
)
from orss.services.scene3d.terrain import MAX_GROUND_TRIANGLES, DrawnGround, draw_ground
from orss.services.scene3d.water import WATER_NM, seen_through_water
from orss.services.view_cache import cached_arrays, digest_of

__all__ = [
    "DEFAULT_TEXTURE_PX",
    "MAX_GLB_BYTES",
    "MAX_GROUND_TRIANGLES",
    "MAX_STORED_TRIANGLES",
    "MAX_TEXTURE_PX",
    "MAX_TRIANGLES",
    "SceneView",
    "SpectrumLookup",
    "terrain_cover",
    "view_of",
]

FloatArray = NDArray[np.float64]

MAX_TRIANGLES = 15_000_000
"""Most triangles drawn, every copy counted: what the time of a frame follows."""
MAX_STORED_TRIANGLES = 6_000_000
"""Most triangles held, a model drawn many times counted once: what memory and loading follow.
Both limits follow measurements in Chrome on an Apple M2, 1440 x 900, on a busy machine
(median time of a frame, JavaScript heap):

=====  ====  =====  =====  ======
Drawn  Held  GLB    Frame  Heap
=====  ====  =====  =====  ======
2 M    2 M   13 MB  9 ms   63 MB
4 M    4 M   26 MB  11 ms  111 MB
8 M    8 M   50 MB  17 ms  210 MB
10 M   1 M   7 MB   19 ms  41 MB
20 M   1 M   7 MB   34 ms  43 MB
40 M   1 M   7 MB   65 ms  46 MB
=====  ====  =====  =====  ======

On a car park of 3.5 million triangles the first picture took about 11 s with nothing cached and
4 s with a filled cache, on a busy machine (one run each)."""
MAX_GLB_BYTES = 96 * 1024 * 1024
MAX_TEXTURE_PX = 2048
"""Longest side of the ground texture."""
DEFAULT_TEXTURE_PX = 1024
MAX_TEXTURED_OBJECTS = 64
"""Objects with their own baked texture; more are drawn in their mean colour."""
MAX_BAKE_POINTS = 4_000_000
"""Most surface points evaluated for all textures of a view."""
BAKE_SECONDS = 15.0
"""Time a view's textures may be expected to take (from the surfaces' cost estimates)."""
_OBJECT_TEXTURE_PX = 256
_FINEST_TEXEL_M = 0.005
_MEAN_SAMPLES = 16
_MIN_GROUND_M = 20.0
_SMALL = "smaller_than_a_pixel"
"""The geometry check that a coarse sensor alone fires: said once and quietly."""
_MIN_TERRAIN_M = 200.0
"""Least width and height of ground drawn on terrain: relief shows over more than a few posts."""
_FRAMED_M = 150.0
"""Least width and height of the ground round the objects that the camera frames on terrain."""
_CHUNK = 250_000
_COARSE_STEP = 4
"""A first, coarse bake has this many times fewer texels per side."""
_KEPT_POINTS = 4_000
"""Textures with fewer points are quicker made than read."""
_KEPT_FACES = 5_000
"""So are joined meshes with fewer faces."""
_NODE_JSON, _INSTANCED_JSON, _MESH_JSON, _PART_JSON, _MATERIAL_JSON = 400, 600, 150, 900, 300
"""Generous bytes of the GLB's JSON for a node, what a second copy adds to it (the arrays of
instances), a mesh, the arrays of a part and a material: what an estimate adds to the arrays
and images, which it counts exactly."""
#: linear colours of the "no colour" pattern: magenta and near black
_NO_COLOUR = (np.array([0.8, 0.0, 0.8]), np.array([0.02, 0.02, 0.02]))

SpectrumLookup = Callable[[CompiledMaterial, int], "tuple[object, object] | str"]
"""``(material, instance_id)`` to ``(wavelength_nm, values)`` or why there is none. Where the
renderer's spectrum draws plug in, for ``library`` and ``class`` materials."""


@dataclass(frozen=True)
class SceneView:
    """The description and the GLB of one view."""

    info: SceneViewInfo
    glb: bytes


@dataclass(frozen=True)
class _Colour:
    rgb: tuple[float, float, float] | None
    reason: str | None = None
    #: the grey stands for a measured spectrum that cannot be read; not the material's colour
    stand_in: bool = False


def _hex(rgb: tuple[float, float, float] | None) -> str | None:
    if rgb is None:
        return None
    r, g, b = np.round(linear_to_srgb(np.array(rgb)) * 255).astype(int)
    return f"#{r:02x}{g:02x}{b:02x}"


def _measured_name(material: CompiledMaterial) -> str:
    """The class of a measured material, or for spectral-library ids its material id."""
    source = material.spectrum
    return source.class_id if isinstance(source, ClassSpectrum) else material.material_id


def _placeholder(material: CompiledMaterial) -> _Colour:
    """A mid grey (linear 0.15 to 0.35, by the material's name, so that the parts of a layered
    surface can be told apart) for a measured spectrum with no pack to read it from."""
    source = material.spectrum
    name = _measured_name(material)
    value = 0.15 + 0.2 * hashlib.sha256(name.encode()).digest()[0] / 255
    what = f"class {name!r}" if isinstance(source, ClassSpectrum) else "spectral-library ids"
    reason = f"placeholder grey, not its colour: {what} needs a material pack"
    return _Colour((value, value, value), reason, stand_in=True)


class _Colours:
    def __init__(self, scene: SceneSpec, lookup: SpectrumLookup | None) -> None:
        self.scene, self.lookup = scene, lookup
        #: names of the measured materials met, and of those shown in a placeholder grey
        self.measured: set[str] = set()
        self.stand_ins: set[str] = set()
        self._found: dict[tuple[str, float, int], _Colour] = {}

    def of(self, material: CompiledMaterial, instance_id: int) -> _Colour:
        source = material.spectrum
        per_copy = not isinstance(source, ConstantSpectrum | TabulatedSpectrum)
        key = (material.material_id, material.factor, instance_id if per_copy else -1)
        if key not in self._found:
            self._found[key] = self._make(material, instance_id)
        return self._found[key]

    def spectrum(
        self, material: CompiledMaterial, instance_id: int
    ) -> tuple[FloatArray, FloatArray] | _Colour:
        """The material's reflectance ``(wavelength_nm, values)``, or the colour that says why
        there is none."""
        source, factor = material.spectrum, material.factor
        if isinstance(source, ConstantSpectrum):
            value = min(source.value * factor, 1.0)
            return np.array([350.0, 800.0]), np.array([value, value])
        if isinstance(source, ClassSpectrum | LibrarySpectrum):
            self.measured.add(_measured_name(material))
        table: tuple[object, object] | str
        if isinstance(source, TabulatedSpectrum):
            table = (source.wavelength_nm, source.values)
        elif self.lookup is not None:
            table = self.lookup(material, instance_id)
        else:
            self.stand_ins.add(_measured_name(material))
            return _placeholder(material)
        if isinstance(table, str):
            return _Colour(None, table)
        wavelength, values = np.asarray(table[0], float), np.asarray(table[1], float) * factor
        return wavelength, np.minimum(values, 1.0)

    def _make(self, material: CompiledMaterial, instance_id: int) -> _Colour:
        source = material.spectrum
        if isinstance(source, ConstantSpectrum):
            value = min(source.value * material.factor, 1.0)
            return _Colour((value, value, value))
        found = self.spectrum(material, instance_id)
        if isinstance(found, _Colour):
            return found
        rgb = reflectance_to_linear_rgb(*found)
        if rgb is None:
            return _Colour(None, "its spectrum does not cover the visible (400 to 700 nm)")
        return _Colour((float(rgb[0]), float(rgb[1]), float(rgb[2])))


def _checker(columns: int, rows: int, squares: int) -> FloatArray:
    """The "no colour" pattern, ``(rows, columns, 3)`` linear."""
    y, x = np.mgrid[0:rows, 0:columns]
    dark = ((x // squares + y // squares) % 2).astype(bool)
    return np.where(dark[..., None], _NO_COLOUR[1], _NO_COLOUR[0])


def _png(image: NDArray[np.uint8]) -> bytes:
    out = io.BytesIO()
    Image.fromarray(image).save(out, "PNG", compress_level=4)
    return out.getvalue()


def _srgb8(linear: FloatArray) -> NDArray[np.uint8]:
    return np.asarray(np.round(linear_to_srgb(linear) * 255), dtype=np.uint8)


def _bake(
    surface: CompiledSurface,
    colours: list[_Colour],
    rect: tuple[float, float, float, float],
    width: int,
    height: int,
    samples: int,
    state: bytes | None = None,
) -> FloatArray:
    """Mean linear colour ``(height, width, 3)`` of each texel, row 0 at the north edge: the
    abundance-weighted mean at ``samples x samples`` points a texel. Materials without a colour
    show the pattern in proportion to their share. With the surface's ``state``
    (:func:`_state`), all but the smallest are kept between runs."""
    if state is None or width * height * samples * samples < _KEPT_POINTS:
        return _baked(surface, colours, rect, width, height, samples)
    key = digest_of(
        "bake",
        state,
        repr([c.rgb for c in colours]),
        repr((rect, width, height, samples)),
    )
    made = cached_arrays(
        key,
        # in single precision: half the room, and far finer than the texture's 8 bits
        lambda: {"rgb": _baked(surface, colours, rect, width, height, samples).astype(np.float32)},
    )
    return made["rgb"]


def _state(surface: CompiledSurface) -> bytes:
    """What the weights of a surface are made from. Take it before the surface is first
    evaluated: evaluation builds indexes that would be part of it."""
    return pickle.dumps((surface._fields, surface._paints, surface._dirt, surface._dirt_row))


def _baked(
    surface: CompiledSurface,
    colours: list[_Colour],
    rect: tuple[float, float, float, float],
    width: int,
    height: int,
    samples: int,
) -> FloatArray:
    west, south, east, north = rect
    xs = west + (np.arange(width * samples) + 0.5) * (east - west) / (width * samples)
    ys = north - (np.arange(height * samples) + 0.5) * (north - south) / (height * samples)
    squares = max(width // 24, 1)
    pattern = _checker(width, height, squares).reshape(-1, 3)
    known = np.array([c.rgb or (0.0, 0.0, 0.0) for c in colours])
    unknown = np.array([0.0 if c.rgb else 1.0 for c in colours])
    total = np.zeros((height * width, 3))
    share = np.zeros(height * width)
    rows_per = max(1, _CHUNK // (width * samples * samples))
    for start in range(0, height, rows_per):
        stop = min(start + rows_per, height)
        y, x = np.meshgrid(ys[start * samples : stop * samples], xs, indexing="ij")
        weights = surface.weights(np.column_stack([x.ravel(), y.ravel()]))
        shape = (stop - start, samples, width, samples)
        rgb = (known.T @ weights).reshape(3, *shape).mean(axis=(2, 4))
        miss = (unknown @ weights).reshape(shape).mean(axis=(1, 3))
        total[start * width : stop * width] = rgb.reshape(3, -1).T
        share[start * width : stop * width] = miss.ravel()
    total += pattern * share[:, None]
    return total.reshape(height, width, 3)


@dataclass(frozen=True)
class _Baked:
    """The texture of one part of one object."""

    png: bytes
    columns: int
    rows: int
    rect: tuple[float, float, float, float]
    colour: _Colour


def _cut_out_png(mask: CutOut, rgb: tuple[float, float, float] | None) -> bytes:
    """The image of a cut-out: white, or the no-colour pattern, with the mask as alpha."""
    rows, columns = mask.alpha.shape
    image = np.empty((*mask.alpha.shape, 4), dtype=np.uint8)
    image[..., :3] = 255 if rgb is not None else _srgb8(_checker(columns, rows, 4))
    image[..., 3] = mask.alpha
    return _png(image)


def _mixed(rgb: tuple[float, float, float], colours: list[_Colour]) -> _Colour:
    """A colour mixed from several; a placeholder if any part of it is."""
    held = next((c.reason for c in colours if c.stand_in), None)
    return _Colour(rgb, held, stand_in=held is not None)


def _mean_colour(
    surface: CompiledSurface,
    colours: list[_Colour],
    rect: tuple[float, float, float, float],
    state: bytes,
) -> _Colour:
    reason = next((c.reason for c in colours if c.rgb is None), None)
    if reason:
        return _Colour(None, reason)
    pixels = _bake(surface, colours, rect, 1, 1, _MEAN_SAMPLES * 4, state)
    r, g, b = (float(v) for v in pixels[0, 0])
    return _mixed((r, g, b), colours)


class _Budget:
    """Texture points left: a cap on count, and on the time the surfaces are expected to take."""

    def __init__(self, coarse: bool = False) -> None:
        self.coarse = coarse
        self.points = float(MAX_BAKE_POINTS)
        self.seconds = BAKE_SECONDS

    def size(
        self, cost_s_per_million: float, width_m: float, height_m: float, side: int, share: float
    ) -> tuple[int, int, int]:
        """``(columns, rows, samples per side)`` of a texture of a ``width_m x height_m``
        rectangle, its longest side at most ``side``, using at most ``share`` of what is left."""
        cost = max(cost_s_per_million, 0.2)
        allowed = min(self.points, self.seconds / cost * 1e6) * share
        long_m = max(width_m, height_m)
        texel = max(long_m / side, _FINEST_TEXEL_M)
        columns, rows = math.ceil(width_m / texel), math.ceil(height_m / texel)
        if columns * rows > allowed:
            shrink = math.sqrt(allowed / (columns * rows))
            columns, rows = int(columns * shrink), int(rows * shrink)
        columns, rows = max(columns, 4), max(rows, 4)
        samples = 2 if columns * rows * 4 <= allowed else 1
        used = columns * rows * samples * samples
        self.points = max(self.points - used, 0.0)
        self.seconds = max(self.seconds - used * cost / 1e6, 0.0)
        if self.coarse:  # charged as in full, so that the full view shares out the same
            columns = max(math.ceil(columns / _COARSE_STEP), 4)
            rows = max(math.ceil(rows / _COARSE_STEP), 4)
            samples = 2
        return columns, rows, samples


def _planar(positions: FloatArray, rect: tuple[float, float, float, float]) -> FloatArray:
    west, south, east, north = rect
    u = (positions[:, 0] - west) / (east - west)
    v = (positions[:, 1] - south) / (north - south)
    return np.column_stack([u, v])


def _area_bounds(surface: LayeredMaterial) -> tuple[float, float, float, float] | None:
    area = surface.area
    if isinstance(area, RectangleRegion):
        points = rectangle_corners(area.center_m, area.size_m, area.rotation_deg)
    elif isinstance(area, PolygonRegion):
        points = list(area.vertices_m)
    else:
        return None
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _union(
    a: tuple[float, float, float, float] | None, b: tuple[float, float, float, float] | None
) -> tuple[float, float, float, float] | None:
    if a is None or b is None:
        return a or b
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _padded(
    rect: tuple[float, float, float, float], fraction: float, at_least_m: float
) -> tuple[float, float, float, float]:
    west, south, east, north = rect
    pad_x = max((east - west) * fraction, (at_least_m - (east - west)) / 2, 0.0)
    pad_y = max((north - south) * fraction, (at_least_m - (north - south)) / 2, 0.0)
    return west - pad_x, south - pad_y, east + pad_x, north + pad_y


def _shape(obj: SceneObject) -> tuple[str, tuple[float, float, float]]:
    """The primitive drawn for an object and its size before the object's scale: ``polygon`` and
    ``mesh`` have meshes of their own, in metres; ``unknown`` is a shape the view cannot draw."""
    g = obj.geometry
    if isinstance(g, Box):
        return "box", g.size_m
    if isinstance(g, Plane):
        return "plane", (g.size_m[0], g.size_m[1], 1.0)
    if isinstance(g, Sphere):
        return "sphere", (g.radius_m, g.radius_m, g.radius_m)
    if isinstance(g, Cylinder):
        return "cylinder", (g.radius_m, g.radius_m, g.height_m)
    if isinstance(g, ExtrudedPolygon):
        return "polygon", (1.0, 1.0, 1.0)
    return ("mesh" if isinstance(g, Mesh) else "unknown"), (1.0, 1.0, 1.0)


def _own_size(half: FloatArray) -> tuple[float, float, float]:
    return (float(2 * half[0]), float(2 * half[1]), float(2 * half[2]))


@dataclass
class _Placed:
    """An object ready to be drawn."""

    name: str
    index: int
    obj: SceneObject
    translation: FloatArray
    rotation: FloatArray
    scale: FloatArray
    extras: dict[str, object] = field(default_factory=dict)


def _scatter_of(
    name: str, scatter_ids: tuple[str, ...], table_ids: tuple[str, ...] = ()
) -> str | None:
    """The scatter entry the object called ``name`` is a copy of: ``<entry>-<number>``, or for
    an entry of ``table_ids`` ``<entry>-<row id>``."""
    prefix, _, number = name.rpartition("-")
    if prefix in table_ids or (number.isdigit() and prefix in scatter_ids):
        return prefix
    return None


def _material_name(obj: SceneObject) -> str:
    parts = [f"{slot}: {m}" for slot, m in sorted((obj.slots or {}).items())]
    if obj.material is not None:
        parts.append(obj.material)
    return ", ".join(parts)


class _Writer:
    """Puts the objects into a GLB, sharing one mesh between copies that look the same."""

    def __init__(
        self,
        scene: SceneSpec,
        compiled: CompiledScene,
        colours: _Colours,
        origin: FloatArray,
        budget: _Budget,
    ) -> None:
        self.scene, self.compiled, self.colours = scene, compiled, colours
        self.origin, self.budget = origin, budget
        self.glb = GlbBuilder()
        self.textures: list[ViewTexture] = []
        self.textured = 0
        self.triangles = 0
        self._materials: dict[object, int] = {}
        self.patterned: set[int] = set()
        """Materials with a texture, which need texture coordinates."""
        self._pattern: int | None = None
        self.groups: dict[tuple[object, ...], list[_Placed]] = {}
        self.mesh_of: dict[tuple[object, ...], int] = {}
        self._parts: dict[tuple[str, int, bool], Primitive] = {}
        self.stored = 0
        self.ready: dict[tuple[str, int], _Baked] = {}
        self._written: set[tuple[str, int, bool]] = set()
        self.states = {id(surface): _state(surface) for surface in compiled.surfaces}
        self.seats: Mapping[str, Placement] = {}
        """Where each object stands on terrain; empty on flat ground."""

    def shared_part(
        self, key: str, number: int, mesh: ViewMesh, faces: NDArray[np.int64], material: int
    ) -> Primitive:
        """A part of a shape that is drawn as it is, in ``material``; its arrays are made once."""
        textured = material in self.patterned
        found = self.geometry(key, number, mesh, faces, textured)
        if (key, number, textured) not in self._written:
            self._written.add((key, number, textured))
            self.stored += len(found.indices)
        return replace(found, material=material)

    def geometry(
        self, key: str, number: int, mesh: ViewMesh, faces: NDArray[np.int64], textured: bool
    ) -> Primitive:
        """The arrays of a part of a shape, made once, whether or not it is then written."""
        found = self._parts.get((key, number, textured))
        if found is None:
            found = _primitive_of(mesh, faces, 0, None, textured=textured)
            self._parts[key, number, textured] = found
        return found

    def material(
        self,
        colour: _Colour,
        *,
        double_sided: bool = False,
        mask: CutOut | None = None,
        alpha: float = 1.0,
    ) -> int:
        key = (colour.rgb, colour.reason, double_sided, id(mask) if mask else None, alpha)
        if key not in self._materials:
            rgb = colour.rgb
            texture = None
            mode, cutoff = "OPAQUE", None
            if mask is not None:
                texture = self.glb.texture(_cut_out_png(mask, rgb), repeat=True)
                mode, cutoff = "MASK", mask.cutoff
            elif rgb is None:
                if self._pattern is None:
                    png = _png(_srgb8(_checker(32, 32, 4)))
                    self._pattern = self.glb.texture(png, repeat=True)
                texture = self._pattern
            if alpha < 1:
                mode = "BLEND"
            extras = {"no_colour": colour.reason} if colour.reason else None
            self._materials[key] = self.glb.material(
                _hex(rgb) or "no colour",
                (*(rgb or (1.0, 1.0, 1.0)), alpha),
                texture=texture,
                double_sided=double_sided,
                alpha_mode=mode,
                cutoff=cutoff,
                extras=extras,
            )
            if texture is not None:
                self.patterned.add(self._materials[key])
        return self._materials[key]

    def surface_colours(self, surface: CompiledSurface, instance_id: int) -> list[_Colour]:
        return [self.colours.of(self.compiled.materials[i], instance_id) for i in surface.indices]

    def is_layered(self, material: str | None) -> bool:
        return material is not None and isinstance(
            self.scene.materials.get(material), LayeredMaterial
        )

    def solid_colour(self, surface: CompiledSurface, instance_id: int) -> _Colour:
        """The colour of a surface that is the same everywhere (one material, perhaps dirty)."""
        colours = self.surface_colours(surface, instance_id)
        weights = surface.weights(np.zeros((1, 2)))[:, 0]
        missing = next(
            (c.reason for c, w in zip(colours, weights, strict=True) if w > 0 and not c.rgb), None
        )
        if missing:
            return _Colour(None, missing)
        rgb = sum((w * np.array(c.rgb) for c, w in zip(colours, weights, strict=True) if c.rgb),
                  np.zeros(3))  # fmt: skip
        return _mixed((float(rgb[0]), float(rgb[1]), float(rgb[2])), colours)

    def bake_ahead(
        self, placed: _Placed, number: int, surface: CompiledSurface, material: str,
        positions: FloatArray,
    ) -> None:  # fmt: skip
        """Make the texture of part ``number`` of an object, so that its size is known before
        it is decided what is drawn. At most :data:`MAX_TEXTURED_OBJECTS` are made."""
        if len(self.ready) >= MAX_TEXTURED_OBJECTS:
            return
        rect = _surface_rect(positions)
        colours = self.surface_colours(surface, placed.obj.instance_id)
        layered = self.scene.materials[material]
        assert isinstance(layered, LayeredMaterial)  # noqa: S101 - checked by is_layered
        columns, rows, samples = self.budget.size(
            estimate_seconds_per_million(layered),
            rect[2] - rect[0],
            rect[3] - rect[1],
            _OBJECT_TEXTURE_PX,
            0.25,
        )
        pixels = _bake(surface, colours, rect, columns, rows, samples, self.states[id(surface)])
        unknown = next((c.reason for c in colours if c.rgb is None), None)
        self.ready[placed.name, number] = _Baked(
            _png(_srgb8(pixels)), columns, rows, rect, _Colour(None, unknown)
        )

    def textured_material(
        self, placed: _Placed, number: int, surface: CompiledSurface, positions: FloatArray
    ) -> tuple[int | None, tuple[float, float, float, float], _Colour]:
        """The texture of a layered surface on one object, or ``None`` and its mean colour."""
        found = self.ready.get((placed.name, number))
        if found is None:
            rect = _surface_rect(positions)
            colours = self.surface_colours(surface, placed.obj.instance_id)
            return None, rect, _mean_colour(surface, colours, rect, self.states[id(surface)])
        self.textured += 1
        texture = self.glb.texture(found.png)
        rect = found.rect
        self.textures.append(
            ViewTexture(
                target=placed.name,
                width=found.columns,
                height=found.rows,
                texel_cm=100
                * max((rect[2] - rect[0]) / found.columns, (rect[3] - rect[1]) / found.rows),
            )
        )
        index = self.glb.material(f"surface:{placed.name}", texture=texture, double_sided=True)
        self.patterned.add(index)
        return index, rect, found.colour


def _surface_rect(positions: FloatArray) -> tuple[float, float, float, float]:
    """The rectangle a texture over these points covers."""
    west, south = positions[:, 0].min(), positions[:, 1].min()
    east, north = positions[:, 0].max(), positions[:, 1].max()
    return (float(west), float(south), float(max(east, west + _FINEST_TEXEL_M)),
            float(max(north, south + _FINEST_TEXEL_M)))  # fmt: skip


def _world(mesh: ViewMesh, placed: _Placed) -> FloatArray:
    return np.asarray(
        (mesh.vertices * placed.scale) @ placed.rotation.T + placed.translation, dtype=np.float64
    )


def _parts(mesh: ViewMesh) -> list[tuple[str | None, int, NDArray[np.int64]]]:
    """The faces of a mesh by ``(slot, mask)``."""
    count = len(mesh.faces)
    slot = mesh.face_slot if mesh.face_slot is not None else np.zeros(count, np.int64)
    mask = mesh.face_mask if mesh.face_mask is not None else np.full(count, -1)
    out = []
    for s, m in sorted(set(zip(slot.tolist(), mask.tolist(), strict=True))):
        out.append((mesh.slots[s], int(m), np.flatnonzero((slot == s) & (mask == m))))
    return out


def _order(rows: NDArray[np.float32]) -> NDArray[np.intp]:
    """``np.lexsort(rows.T[::-1])``: the order of rows without NaN by their first column, then
    the next. Two columns are compared at once, as one integer that sorts as they do."""
    bits = rows.view(np.uint32)
    # flip the sign bit of positive numbers and every bit of negative ones: order of values
    keys = (bits ^ np.where(bits >> 31, np.uint32(0xFFFFFFFF), np.uint32(0x80000000))).astype(
        np.uint64
    )
    if keys.shape[1] % 2:
        keys = np.column_stack([keys, np.zeros(len(keys), np.uint64)])
    pairs = (keys[:, 0::2] << np.uint64(32)) | keys[:, 1::2]
    return np.lexsort(pairs.T[::-1])


def _join(rows: NDArray[np.float32]) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """``np.unique(rows, axis=0, return_inverse=True)``, several times quicker: the distinct rows
    in lexicographic order and the place of each row among them. (A negative zero comes out
    as zero, which equals it.)

    Rows are grouped by a 64-bit hash of their bits, and only the distinct ones are sorted by
    value. Should two different rows ever share a hash, the slow way is taken.
    """
    rows = rows + np.float32(0.0)  # -0.0 and 0.0 are one value with two patterns of bits
    digest = np.zeros(len(rows), np.uint64)
    for column in rows.view(np.uint32).T:
        digest ^= column
        digest *= np.uint64(0x9E3779B97F4A7C15)
        digest ^= digest >> np.uint64(29)
    _, first, group = np.unique(digest, return_index=True, return_inverse=True)
    found = rows[first]
    if not np.array_equal(found[group], rows):
        slow, inverse = np.unique(rows, axis=0, return_inverse=True)
        return slow, inverse.reshape(-1)
    order = _order(found)
    place = np.empty(len(order), np.int64)
    place[order] = np.arange(len(order))
    return found[order], place[group]


def _primitive_of(
    mesh: ViewMesh,
    faces: NDArray[np.int64],
    material: int,
    uvs: FloatArray | None,
    *,
    textured: bool,
) -> Primitive:
    """The chosen faces with their own vertices; ``uvs`` are per vertex of the whole mesh and
    ``textured`` says whether the material needs any."""
    chosen = mesh.faces[faces]
    smooth = getattr(mesh, "normals", None)
    corner_uvs = mesh.uvs if textured and uvs is None else None

    def joined_arrays() -> dict[str, NDArray[Any]]:
        made = _joined(mesh, faces, chosen, smooth, corner_uvs, uvs)
        # at the GLB's own precision and index size: half the room in the cache
        return {
            name: value.astype(np.uint32 if name == "indices" else np.float32)
            for name, value in made.items()
            if value is not None
        }

    if len(faces) < _KEPT_FACES:
        arrays = joined_arrays()
    else:
        key = digest_of(
            "mesh",
            mesh.vertices,
            chosen,
            None if smooth is None else smooth[faces],
            None if corner_uvs is None else corner_uvs[faces],
            uvs,
        )
        arrays = cached_arrays(key, joined_arrays)
    return Primitive(
        arrays["positions"],
        arrays["indices"],
        material,
        arrays.get("uvs"),
        arrays.get("normals"),
    )


def _joined(
    mesh: ViewMesh,
    faces: NDArray[np.int64],
    chosen: NDArray[np.int64],
    smooth: FloatArray | None,
    corner_uvs: FloatArray | None,
    uvs: FloatArray | None,
) -> dict[str, NDArray[Any] | None]:
    """The arrays of :func:`_primitive_of`."""
    if corner_uvs is not None or smooth is not None:  # per corner: join the equal ones
        columns = [mesh.vertices[chosen].reshape(-1, 3)]
        if smooth is not None:
            columns.append(smooth[faces].reshape(-1, 3))
        if corner_uvs is not None:
            columns.append(corner_uvs[faces].reshape(-1, 2))
        elif uvs is not None:
            columns.append(uvs[chosen].reshape(-1, 2))
        # joined at the GLB's precision
        singles = np.concatenate(columns, axis=1).astype(np.float32)
        found, joined = _join(singles)
        corners = found.astype(np.float64)
        rest = corners[:, 3:]
        return {
            "positions": corners[:, :3],
            "indices": joined.reshape(-1, 3),
            "uvs": rest[:, -2:] if corner_uvs is not None or uvs is not None else None,
            "normals": None if smooth is None else rest[:, :3],
        }
    used, indices = np.unique(chosen, return_inverse=True)
    return {
        "positions": mesh.vertices[used],
        "indices": indices.reshape(-1, 3),
        "uvs": None if uvs is None else uvs[used],
        "normals": None,
    }


@dataclass(frozen=True)
class _Kind:
    mesh: ViewMesh
    placeholder: bool = False
    thin: bool = False
    simplified: bool = False
    """A box in place of a shape, to keep the view within its limits."""
    draped: bool = False
    """The mesh is in the scene's frame already."""
    slot: str | None = None
    """For a box: the slot of the replaced mesh whose material it shows."""


def _sphere_key(obj: SceneObject, copies: int, gsd_m: float | None) -> tuple[str, int]:
    """The renderer's division of a sphere, coarser when there are very many."""
    assert isinstance(obj.geometry, Sphere)  # noqa: S101
    level = sphere_level(obj.geometry.radius_m * max(obj.transform.scale), gsd_m)
    level = min(level, 4 if copies <= 200 else 2)
    return f"sphere{level}", level


def view_of(
    scene: SceneSpec,
    *,
    name: str,
    run: str | None,
    revision: str,
    mesh_bounds: Mapping[str, Bounds],
    scatter_ids: tuple[str, ...] = (),
    table_ids: tuple[str, ...] = (),
    camera: Camera | None = None,
    sun: ViewSun | None = None,
    geometry: GeometryReport | None = None,
    loader: MeshLoader | None = None,
    spectra: SpectrumLookup | None = None,
    pack_problem: str | None = None,
    texture_px: int = DEFAULT_TEXTURE_PX,
    coarse: bool = False,
    notes: tuple[str, ...] = (),
    terrain: TerrainSurface | None = None,
) -> SceneView:
    """The view of an expanded scene (no ``scatter``).

    ``loader`` reads mesh files; without one a mesh is drawn as its bounding box, marked as a
    placeholder. ``spectra`` supplies ``library`` and ``class`` spectra; without it they are
    shown in a placeholder grey (``pack_problem`` says why a configured pack was not read) and no
    colour. ``texture_px`` is the longest side of the ground texture, at most
    :data:`MAX_TEXTURE_PX`. ``coarse`` bakes layered surfaces with a sixteenth of the texels,
    for a first picture: ``info.coarse`` then says that the full view will differ. ``terrain`` is
    the simulation's mesh of a scene on an elevation model (see
    :func:`orss.scene.terrain.load_terrain`); without it such a scene is refused.

    Raises:
        ViewTooLargeError: more triangles or bytes than the view draws.
    """
    if scene.scatter:
        raise ValueError("expand the scene's scatter first")
    if terrain is None:
        refuse_terrain(scene, "the 3D view")
    texture_px = min(max(texture_px, 64), MAX_TEXTURE_PX)
    items = instances_of(scene, mesh_bounds)
    seats: dict[str, Placement] = {}
    if terrain is not None:
        seats = seat_scene(scene, terrain, mesh_bounds)
        items = seated(items, seats)
        camera = _camera_on(camera, terrain)
    index_of = {n: i for i, n in enumerate(items.names)}
    said = list(notes)
    report = geometry or check_geometry(
        scene,
        mesh_bounds=mesh_bounds,
        scatter_ids=scatter_ids,
        table_ids=table_ids,
        terrain=terrain,
    )

    # Mesh files and primitives, and the triangle count before anything large is made.
    counts = Counter(_shape(o)[0] for o in scene.objects.values())
    shared: dict[str, SimpleMesh] = {k: primitive(k) for k in ("box", "plane", "cylinder")}
    gsd_m = None if camera is None else camera.nadir_gsd_m
    loaded: dict[str, ViewMesh | str] = {}
    unique = 0
    unread: set[str] = set()
    kinds: dict[str, tuple[str, _Kind]] = {}
    failed: dict[str, str] = {}
    prisms: dict[tuple[object, ...], str] = {}  # one mesh for polygons of one shape
    unknown: list[str] = []
    for object_id, obj in scene.objects.items():
        shape = _shape(obj)[0]
        if object_id in seats and seats[object_id].seat == "drape":
            assert terrain is not None  # noqa: S101 - there are seats
            draped = _from_render(draped_mesh(object_id, obj, terrain))
            kinds[object_id] = (f"mesh:drape-{object_id}", _Kind(draped, draped=True))
            continue
        if shape == "sphere":
            key, level = _sphere_key(obj, counts["sphere"], gsd_m)
            if key not in shared:
                shared[key] = primitive("sphere", level)
            kinds[object_id] = (key, _Kind(shared[key]))
            continue
        if shape == "polygon":
            g = obj.geometry
            assert isinstance(g, ExtrudedPolygon)  # noqa: S101
            outline = (g.outer_m, g.holes_m, g.base_m, g.top_m, g.roof, g.facade)
            # "mesh:" keys are drawn part by part, by slot
            key = prisms.setdefault(outline, f"mesh:polygon{len(prisms)}")
            if key not in shared:
                shared[key] = extruded(g)
            kinds[object_id] = (key, _Kind(shared[key]))
            continue
        if shape == "unknown":
            unknown.append(object_id)
            failed[object_id] = (
                f"The 3D view cannot draw the shape {obj.geometry.type!r} yet: it shows the "
                "object's box, or only its place. The simulation is not affected."
            )
            if object_id in index_of:
                kinds[object_id] = ("placeholder", _Kind(shared["box"], placeholder=True))
            continue
        if shape != "mesh":
            kinds[object_id] = (shape, _Kind(shared[shape], thin=shape == "plane"))
            continue
        assert isinstance(obj.geometry, Mesh)  # noqa: S101
        path = obj.geometry.path
        if path not in loaded and 2 * unique > 3 * MAX_STORED_TRIANGLES:
            unread.add(object_id)  # read no more: it is a box, of the size known from the file
            kinds[object_id] = ("simplified", _Kind(shared["box"], simplified=True))
            continue
        if path not in loaded:
            if loader is None:
                loaded[path] = "mesh files are not read here"
            else:
                try:
                    mesh = loader(path)
                except OrssError as error:
                    loaded[path] = escape_text(f"the mesh cannot be drawn: {error}", 300)
                else:
                    loaded[path] = mesh
                    unique += len(mesh.faces)
        found = loaded[path]
        if not isinstance(found, str):
            kinds[object_id] = (f"mesh:{path}", _Kind(found, thin=True))
        else:
            remedy = (
                f"Put a readable file at {path} beside the scene (in the project's "
                "documents/scenes folder), or correct the path"
            )
            failed[object_id] = f"{found}. {remedy}."
            if object_id in index_of:
                kinds[object_id] = ("placeholder", _Kind(shared["box"], placeholder=True))
    ground_mesh = None
    if terrain is not None:
        ground_mesh = draw_ground(terrain, _ground_rects(scene, items, camera, terrain)[0])
    ground_faces = 10 if ground_mesh is None else len(ground_mesh.faces)
    kinds |= _simplify(scene, items, kinds, shared["box"], ground_faces)
    triangles = sum(len(k.mesh.faces) for _, k in kinds.values()) + ground_faces
    if triangles > MAX_TRIANGLES:
        raise ViewTooLargeError(
            f"the scene has {triangles} triangles to draw; the 3D view shows at most "
            f"{MAX_TRIANGLES}. Use meshes with fewer triangles, or fewer copies (lower a "
            "scatter's count or density)"
        )

    # Local origin: the middle of the objects, whole metres.
    if len(items):
        low, high = items.low.min(axis=0), items.high.max(axis=0)
    else:
        low, high = np.zeros(3), np.zeros(3)
    origin = np.round((low + high) / 2)
    origin[2] = 0.0

    compiled = compile_scene(_with_plinth_slots(scene, seats), mesh_bounds)
    colours = _Colours(scene, spectra)
    budget = _Budget(coarse)
    writer = _Writer(scene, compiled, colours, origin, budget)
    writer.seats = seats

    # The ground first: it gets the largest share of the texture budget.
    if ground_mesh is None:
        ground_info = _ground(writer, scene, items, camera, texture_px)
    else:
        assert terrain is not None  # noqa: S101 - there is a drawn ground
        ground_info = _terrain_ground(
            writer, scene, items, camera, terrain, ground_mesh, texture_px
        )
    sun_zenith = None if sun is None else sun.zenith_deg
    water_info = _water(writer, scene, ground_info.extent_m, sun_zenith)

    _bake_objects(writer, scene, index_of, items, kinds)
    kinds |= _fit_bytes(writer, scene, index_of, items, kinds, shared["box"])[0]

    infos: list[ViewObject] = []
    problem_of: dict[str, list[str]] = {}
    for p in report.problems:
        for n in p.objects:
            if p.code != _SMALL:
                problem_of.setdefault(n, []).append(p.message)
    # found by the too-small check alone: no fault of the scene, so not flagged
    small = {n for n, codes in report.flagged_codes.items() if set(codes) == {_SMALL}}
    for object_id, obj in scene.objects.items():
        i = index_of.get(object_id)
        kind_entry = kinds.get(object_id)
        t = obj.transform
        flagged = tuple(problem_of.get(object_id, ()))
        if not flagged and object_id in report.flagged and object_id not in small:
            flagged = ("a geometry check names this object; see the run's checks",)
        scatter = _scatter_of(object_id, scatter_ids, table_ids)
        common: dict[str, object] = {
            "id": object_id,
            "scatter": scatter,
            "group": obj.group,
            "floating": obj.floating,
            "instance_id": obj.instance_id,
            "semantic_class": obj.semantic_class,
            "material": _material_name(obj),
            "shape": obj.geometry.type,
            "heading_deg": t.rotation_deg[2],
            "problems": flagged,
        }
        if i is None or kind_entry is None:
            # on terrain heights are above the ground under the object
            under = 0.0 if object_id not in seats else float(seats[object_id].pivot[2])
            place = (t.translation_m[0], t.translation_m[1], under + t.translation_m[2])
            infos.append(
                ViewObject.model_validate(
                    {
                        **common,
                        "size_m": None,
                        "height_m": None,
                        "base_m": place[2],
                        "center_m": place,
                        "colour": None,
                        "no_colour": None,
                        "textured": False,
                        "note": failed.get(object_id),
                        "drawn": False,
                        "placeholder": False,
                        "simplified": False,
                    }
                )
            )
            continue
        key, kind = kind_entry
        placed = _placed(object_id, i, obj, kind, items, writer)
        colour, textured, triangle_count = _place(writer, key, kind, placed)
        writer.triangles += triangle_count
        infos.append(
            ViewObject.model_validate(
                {
                    **common,
                    "size_m": _own_size(items.half[i]),
                    "height_m": float(2 * items.extent[i, 2]),
                    "base_m": float(items.center[i, 2] - items.extent[i, 2]),
                    "center_m": tuple(float(v) for v in items.center[i]),
                    "colour": _hex(colour.rgb),
                    "no_colour": colour.reason,
                    "textured": textured,
                    "note": failed.get(object_id),
                    "drawn": True,
                    "placeholder": kind.placeholder,
                    "simplified": kind.simplified,
                }
            )
        )
    _write_groups(writer)
    _write_plinths(writer, scene, mesh_bounds)

    if writer.textured >= MAX_TEXTURED_OBJECTS:
        said.append(
            f"only the first {MAX_TEXTURED_OBJECTS} layered objects have their surface drawn; "
            "the rest show its mean colour"
        )
    shown: list[ViewObject | ViewGround] = [*infos, ground_info]
    if any(o.colour is None and o.no_colour for o in shown):
        said.append("surfaces in a magenta and black pattern have no colour to show")
    if estimated := getattr(spectra, "estimated_materials", None):
        said.append(
            "the colour of these materials uses a spectrum estimated in part of the visible: "
            f"{', '.join(escape_text(n, 80) for n in sorted(estimated))}"
        )
    if run is None and spectra is not None and colours.measured:
        said.append("measured spectra are drawn with seed 0; open a run to see its own draws")
    boxed = [o.id for o in infos if o.placeholder and o.id not in unknown]
    missing = [o.id for o in infos if not o.drawn]
    if boxed:
        said.append(f"shown as an outlined box in place of the mesh: {_counted(boxed)}")
    if unknown:
        said.append(f"a shape the 3D view cannot draw yet: {_counted(unknown)}")
    if missing:
        said.append(f"not drawn, size unknown (a pin marks the place): {_counted(missing)}")

    simple = [o.id for o in infos if o.simplified]
    if simple:
        said.append(
            "shown as boxes, to keep the view quick (the largest and nearest are drawn in "
            f"full): {_counted(simple)}"
        )

    if scene.water is not None:
        clear = clarity_sentence(scene.water, None if sun is None else sun.zenith_deg)
        said.append(
            f"{water_sentence(scene.water)}; its colour is an estimate of the bottom seen "
            f"through it. {clear}"
        )

    content_low = low if len(items) else np.array([-5.0, -5.0, 0.0])
    content_high = high if len(items) else np.array([5.0, 5.0, 0.0])
    terrain_info = None
    if ground_mesh is not None:
        terrain_info, content_low, content_high = _terrain_info(
            scene, items, camera, ground_mesh, low, high
        )
        said += _terrain_notes(ground_mesh)
    camera_info = None
    if camera is not None:
        right, up, forward = camera.axes
        camera_info = ViewCamera(
            position_m=_vec3(camera.position_m),
            right=_vec3(right),
            up=_vec3(up),
            forward=_vec3(forward),
            rows=camera.rows,
            columns=camera.columns,
            nadir_gsd_m=camera.nadir_gsd_m,
            altitude_m=camera.altitude_m,
            view_zenith_deg=camera.view_zenith_deg,
            view_azimuth_deg=camera.view_azimuth_deg,
            footprint_m=camera.footprint(),
        )
    glb = writer.glb.to_bytes({"orss": {"origin_m": [float(v) for v in origin], "scene": name}})
    if len(glb) > MAX_GLB_BYTES:
        raise ViewTooLargeError(
            f"the view of the scene is {len(glb)} bytes; at most {MAX_GLB_BYTES} are sent. Use "
            "meshes with fewer triangles, fewer copies or a smaller texture"
        )
    info = SceneViewInfo(
        scene=name,
        run=run,
        revision=revision,
        origin_m=_vec3(origin),
        bounds_min_m=_vec3(content_low),
        bounds_max_m=_vec3(content_high),
        objects=tuple(infos),
        ground=ground_info,
        terrain=terrain_info,
        water=water_info,
        camera=camera_info,
        sun=sun,
        textures=tuple(writer.textures),
        coarse=coarse and bool(writer.textures),
        triangles=writer.triangles,
        stored_triangles=writer.stored,
        glb_bytes=len(glb),
        checks=_check_lines(report),
        too_small=sum(p.count for p in report.problems if p.code == _SMALL),
        notes=tuple(said),
        material_notice=_material_notice(colours.stand_ins, pack_problem),
    )
    return SceneView(info, glb)


def _camera_on(camera: Camera | None, terrain: TerrainSurface) -> Camera | None:
    """The camera flying over ``terrain``; ``None`` if it looks at ground the file does not
    hold or is not above the ground beneath it (the checks say so)."""
    if camera is None:
        return None
    over = replace(camera, terrain=terrain)
    if np.isnan(terrain.height(*over.target_m, outside_nan=True)):
        return None
    position = over.position_m
    beneath = terrain.height(position[0], position[1], outside_nan=True)
    return None if position[2] <= beneath else over


def _with_plinth_slots(scene: SceneSpec, seats: Mapping[str, Placement]) -> SceneSpec:
    """``scene`` with the material of each plinth as a slot, so that its surface is compiled;
    for colouring only (the copy is not a valid document)."""
    names = [n for n, s in seats.items() if s.seat == "plinth"]
    if not names:
        return scene
    objects = dict(scene.objects)
    for name in names:
        obj = objects[name]
        slots = {**(obj.slots or {}), "plinth": _plinth_material(scene, name)}
        objects[name] = obj.model_copy(update={"slots": slots})
    return scene.model_copy(update={"objects": objects})


def _write_plinths(writer: "_Writer", scene: SceneSpec, mesh_bounds: Mapping[str, Bounds]) -> None:
    """The walls under a ``plinth`` object, drawn as the renderer builds them, under its id."""
    for name, seat in writer.seats.items():
        if seat.seat != "plinth":
            continue
        obj = scene.objects[name]
        mesh = plinth_mesh(name, obj, seat, mesh_bounds)
        if mesh is None:
            continue
        surface = writer.compiled.surface(obj.instance_id, "plinth", object_id=name)
        if writer.is_layered(_plinth_material(scene, name)):
            rect = _surface_rect(mesh.vertices)
            colour = _mean_colour(
                surface,
                writer.surface_colours(surface, obj.instance_id),
                rect,
                writer.states[id(surface)],
            )
        else:
            colour = writer.solid_colour(surface, obj.instance_id)
        material = writer.material(colour, double_sided=True)
        drawn = writer.glb.mesh(
            [Primitive(mesh.vertices - writer.origin, mesh.faces, material, None)]
        )
        writer.triangles += len(mesh.faces)
        extras = {
            "id": name,
            "group": obj.group,
            "instance_id": obj.instance_id,
            "class": obj.semantic_class,
            "material": _plinth_material(scene, name),
        }
        writer.glb.node(f"{name} plinth", drawn, np.zeros(3), np.eye(3), np.ones(3), extras)


def _check_lines(report: GeometryReport) -> tuple[ViewCheck, ...]:
    """A short line for each finding; the last of a kind that names objects counts those left
    out."""
    found: list[ViewCheck] = []
    for problem in report.problems:
        if problem.code == _SMALL:
            continue  # said once, as `too_small`
        # a report made without lines: its headline
        lines = problem.lines or ((problem.message.split(": ")[0], problem.objects),)
        for number, (text, objects) in enumerate(lines):
            left = problem.count - len(lines) if number == len(lines) - 1 else 0
            found.append(
                ViewCheck(
                    text=text,
                    objects=objects,
                    advice=problem.message,
                    # a line about the whole scene stands for all of it
                    more=max(left, 0) if problem.lines and objects else 0,
                )
            )
    return tuple(found)


def _material_notice(stand_ins: set[str], problem: str | None) -> str | None:
    """Why measured materials had to be shown in placeholder greys."""
    if not stand_ins:
        return None
    names = sorted(stand_ins)
    listed = ", ".join(escape_text(n, 80) for n in names[:6]) + (", ..." if len(names) > 6 else "")
    why = (
        "the material spectra they come from are not here"
        if problem is None
        else f"the configured material pack cannot be read ({escape_text(problem, 300)})"
    )
    return (
        f"Measured materials ({listed}) are shown in placeholder greys, not their real "
        f"colours: {why}."
    )


def _counted(names: list[str]) -> str:
    listed = f"{', '.join(names[:5])}{' ...' if len(names) > 5 else ''}"
    return f"{len(names)} object{'s' if len(names) > 1 else ''} ({listed})"


def _vec3(v: FloatArray) -> tuple[float, float, float]:
    return float(v[0]), float(v[1]), float(v[2])


def _dominant_slot(mesh: ViewMesh) -> str | None:
    """The slot with most faces."""
    if mesh.face_slot is None:
        return None
    return mesh.slots[int(np.bincount(mesh.face_slot).argmax())]


def _by_size(items: Instances, names: list[str]) -> list[str]:
    """Largest first, and among equals those nearest the middle: the order of keeping."""
    index_of = {n: i for i, n in enumerate(items.names)}
    middle = (items.low.min(axis=0) + items.high.max(axis=0)) / 2 if len(items) else np.zeros(3)

    def rank(name: str) -> tuple[float, float]:
        i = index_of.get(name)
        if i is None:
            return 0.0, 0.0
        a, b = np.sort(items.half[i])[1:]
        return -round(float(a * b), 2), float(np.linalg.norm(items.center[i] - middle))

    return sorted(names, key=rank)


def _bake_objects(
    writer: _Writer,
    scene: SceneSpec,
    index_of: Mapping[str, int],
    items: Instances,
    kinds: Mapping[str, tuple[str, _Kind]],
) -> None:
    """The textures of the layered surfaces of objects, in the scene's order."""
    for name, obj in scene.objects.items():
        i = index_of.get(name)
        if i is None or name not in kinds:
            continue
        key, kind = kinds[name]
        if kind.placeholder or kind.simplified:
            continue
        for number, (slot, mask, _) in enumerate(_parts_drawn(key, kind)):
            material = (obj.slots or {}).get(slot) if slot is not None else None
            material = material or obj.material
            if material is None or mask >= 0 or not writer.is_layered(material):
                continue
            placed = _placed(name, i, obj, kind, items, writer)
            positions = _world(kind.mesh, placed) + writer.origin
            surface = writer.compiled.surface(obj.instance_id, slot, object_id=name)
            writer.bake_ahead(placed, number, surface, material, positions)


def _fit_bytes(
    writer: _Writer,
    scene: SceneSpec,
    index_of: Mapping[str, int],
    items: Instances,
    kinds: Mapping[str, tuple[str, _Kind]],
    box: SimpleMesh,
) -> tuple[dict[str, tuple[str, _Kind]], int]:
    """The objects to draw as boxes so that the GLB stays within :data:`MAX_GLB_BYTES`, and the
    estimated size of the GLB with them.

    What is written so far (the ground), the arrays of every part and every image are counted
    as they will be written; only the JSON about them is estimated, generously. A coarse view
    allows for the textures of the full one (16 times the texels), so both choose alike.
    """
    scale = 16 if writer.budget.coarse else 1
    total = len(writer.glb.to_bytes({}))
    total += (scale - 1) * sum(3 * t.width * t.height for t in writer.textures)
    held: set[tuple[object, ...]] = set()

    def object_bytes(name: str, kind: _Kind) -> int:
        extras = json.dumps(_extras(name, scene.objects[name], kind), separators=(",", ":"))
        return len(extras) + 45  # and its place among instances

    def cost(name: str, key: str, kind: _Kind) -> tuple[int, dict[tuple[object, ...], int]]:
        """The bytes an object adds to what is held, and what it would add to that, each with
        its own bytes."""
        obj = scene.objects[name]
        added: dict[tuple[object, ...], int] = {}
        size = object_bytes(name, kind)
        looks: list[object] = []
        own = False

        def once(item: tuple[object, ...], bytes_: int) -> None:
            nonlocal size
            if item not in held and item not in added:
                added[item] = bytes_
                size += bytes_

        def arrays(p: Primitive, uvs: bool) -> int:
            per_vertex = 12 + (12 if p.normals is not None else 0) + (8 if uvs else 0)
            return per_vertex * len(p.positions) + 4 * p.indices.size + _PART_JSON

        for number, (slot, mask, faces) in enumerate(_parts_drawn(key, kind)):
            material = (obj.slots or {}).get(slot) if slot is not None else None
            material = material or obj.material
            cut = None if mask < 0 else kind.mesh.masks[mask]
            baked = writer.ready.get((name, number))
            if baked is not None:
                own = True
                image = len(baked.png) * scale
                texels = 3 * (4 if scale > 1 else 1) ** 2 * baked.columns * baked.rows
                found = writer.geometry(key, number, kind.mesh, faces, False)
                once((name, number), arrays(found, True) + min(image, texels + 1024))
                size += _MATERIAL_JSON
                continue
            surface = writer.compiled.surface(obj.instance_id, slot, object_id=name)
            colours = [] if material is None else writer.surface_colours(surface, obj.instance_id)
            missing = not colours or any(c.rgb is None for c in colours)
            textured = cut is not None or missing
            found = writer.geometry(key, number, kind.mesh, faces, textured)
            once((key, number, textured), arrays(found, found.uvs is not None))
            look = (tuple(c.rgb for c in colours), id(cut) if cut else None, kind.thin)
            once(("material", *look, kind.placeholder), _MATERIAL_JSON)
            if cut is not None:
                once(
                    ("image", id(cut), look[0]),
                    len(_cut_out_png(cut, None if missing else (1, 1, 1))),
                )
            looks.append(look)
        if own:
            size += _NODE_JSON + _MESH_JSON
        elif ("group", key, *looks) in held:
            once(("instanced", key, *looks), _INSTANCED_JSON)
        else:
            once(("group", key, *looks), _NODE_JSON + _MESH_JSON)
        return size, added

    drawn = [n for n in scene.objects if n in kinds and n in index_of]
    costly = _by_size(items, [n for n in drawn if len(kinds[n][1].mesh.faces) > 12])

    def as_box(name: str) -> _Kind:
        key, kind = kinds[name]
        slot = _dominant_slot(kind.mesh) if key.startswith("mesh:") else None
        return _Kind(box, simplified=True, slot=slot)

    # What any of them would need as a box, so that there is room for it whenever one is
    # chosen: the box, its materials and groups once, and for each object its own entry.
    for name in costly:
        _, added = cost(name, "simplified", as_box(name))
        total += sum(added.values())
        held |= added.keys()
    reserve = {n: object_bytes(n, kinds[n][1]) for n in costly}
    total += sum(reserve.values())
    boxed: dict[str, tuple[str, _Kind]] = {}
    for name in [n for n in drawn if n not in reserve] + costly:
        key, kind = kinds[name]
        size, added = cost(name, key, kind)
        room = reserve.get(name, 0)
        if name in reserve and total - room + size > MAX_GLB_BYTES:
            kind = as_box(name)
            boxed[name] = ("simplified", kind)
            size, added = cost(name, "simplified", kind)
        total += size - room
        held |= added.keys()
    return boxed, total


def _simplify(
    scene: SceneSpec,
    items: Instances,
    kinds: Mapping[str, tuple[str, _Kind]],
    box: SimpleMesh,
    ground_faces: int = 10,
) -> dict[str, tuple[str, _Kind]]:
    """The objects to draw as boxes so that the view stays within :data:`MAX_TRIANGLES` and
    :data:`MAX_STORED_TRIANGLES`: none if everything fits, else the last by :func:`_by_size`.
    :func:`_fit_bytes` then sees to :data:`MAX_GLB_BYTES`."""
    layered = {n for n, m in scene.materials.items() if isinstance(m, LayeredMaterial)}
    costly = _by_size(items, [n for n, (_, k) in kinds.items() if len(k.mesh.faces) > 12])
    drawn = sum(len(k.mesh.faces) for _, k in kinds.values()) - sum(
        len(kinds[n][1].mesh.faces) for n in costly
    )
    drawn += 12 * len(costly) + ground_faces  # as if every one were a box
    stored = own = 0
    held: set[str] = set()
    boxed: dict[str, tuple[str, _Kind]] = {}
    for name in costly:
        key, kind = kinds[name]
        obj, mesh = scene.objects[name], kind.mesh
        faces = len(mesh.faces)
        # a layered surface bakes its own coordinates, so its geometry is its own
        textured = own < MAX_TEXTURED_OBJECTS and bool(
            layered & {obj.material, *(obj.slots or {}).values()}
        )
        new = faces if textured or key not in held else 0
        if drawn + faces - 12 <= MAX_TRIANGLES and stored + new <= MAX_STORED_TRIANGLES:
            drawn, stored = drawn + faces - 12, stored + new
            own += textured
            held.add(key)
        else:
            slot = _dominant_slot(mesh) if key.startswith("mesh:") else None
            boxed[name] = ("simplified", _Kind(box, simplified=True, slot=slot))
    return boxed


def _parts_drawn(key: str, kind: _Kind) -> list[tuple[str | None, int, NDArray[np.int64]]]:
    if key.startswith("mesh:"):
        return _parts(kind.mesh)
    return [(kind.slot, -1, np.arange(len(kind.mesh.faces)))]


def _extras(name: str, obj: SceneObject, kind: _Kind) -> dict[str, object]:
    extras: dict[str, object] = {
        "id": name,
        "group": obj.group,
        "instance_id": obj.instance_id,
        "class": obj.semantic_class,
        "material": _material_name(obj),
    }
    if kind.placeholder:
        extras["placeholder"] = True
    return extras


def _placed(
    name: str, i: int, obj: SceneObject, kind: _Kind, items: Instances, writer: "_Writer"
) -> _Placed:
    """Where an object's mesh goes: its own transform, or the box of its extent."""
    origin, seat = writer.origin, writer.seats.get(name)
    if kind.placeholder or kind.simplified:
        translation = items.center[i] - origin
        scale = 2 * items.half[i]
    elif kind.draped:
        return _Placed(name, i, obj, -origin, np.eye(3), np.ones(3))
    elif seat is not None:  # as the renderer places it (Placement.apply)
        offset = np.array(obj.transform.translation_m) - (seat.pivot[0], seat.pivot[1], 0.0)
        translation = seat.pivot + seat.rotation @ offset - origin
        scale = np.array(obj.transform.scale) * np.array(_shape(obj)[1])
    else:
        translation = np.array(obj.transform.translation_m) - origin
        scale = np.array(obj.transform.scale) * np.array(_shape(obj)[1])
    return _Placed(name, i, obj, translation, items.rotation[i], scale)


def _place(writer: _Writer, key: str, kind: _Kind, placed: _Placed) -> tuple[_Colour, bool, int]:
    """Queue (or write) one object; returns its main colour, whether it is textured and its
    triangles."""
    obj, mesh = placed.obj, kind.mesh
    materials: list[tuple[NDArray[np.int64], int]] = []
    colour_of_first: _Colour | None = None
    textured = False
    baked: set[int] = set()
    planar: FloatArray | None = None
    looks: list[object] = []
    parts = _parts_drawn(key, kind)
    for number, (slot, mask, faces) in enumerate(parts):
        name = (obj.slots or {}).get(slot) if slot is not None else None
        name = name or obj.material
        surface = writer.compiled.surface(obj.instance_id, slot, object_id=placed.name)
        cut = None if mask < 0 else mesh.masks[mask]
        if name is None:
            colour = _Colour(None, f"no material for slot {slot!r}")
            materials.append((faces, writer.material(colour, double_sided=True)))
        elif writer.is_layered(name) and cut is None and not (kind.placeholder or kind.simplified):
            positions = _world(mesh, placed) + writer.origin
            index, rect, colour = writer.textured_material(placed, number, surface, positions)
            if index is not None:
                textured = True
                planar = _planar(positions, rect)
                baked.add(index)
                materials.append((faces, index))
            else:
                materials.append((faces, writer.material(colour, double_sided=kind.thin)))
        else:
            if writer.is_layered(name):
                west, south = placed.translation[:2] + writer.origin[:2]
                colours = writer.surface_colours(surface, obj.instance_id)
                colour = _mean_colour(
                    surface, colours, (west, south, west + 1, south + 1), writer.states[id(surface)]
                )
            else:
                colour = writer.solid_colour(surface, obj.instance_id)
            alpha = 0.55 if kind.placeholder else 1.0
            materials.append(
                (faces, writer.material(colour, double_sided=kind.thin, mask=cut, alpha=alpha))
            )
        looks.append(materials[-1][1])
        colour_of_first = colour_of_first or colour
    assert colour_of_first is not None  # noqa: S101 - a mesh has faces
    extras = _extras(placed.name, obj, kind)
    placed.extras = extras
    if textured:  # its texture coordinates are its own place
        primitives = []
        for number, (faces, m) in enumerate(materials):
            if m in baked:
                primitives.append(_primitive_of(mesh, faces, m, planar, textured=True))
                writer.stored += len(faces)
            else:  # a part that is the same on every copy
                primitives.append(writer.shared_part(key, number, mesh, faces, m))
        writer.glb.node(
            placed.name,
            writer.glb.mesh(primitives),
            placed.translation,
            placed.rotation,
            placed.scale,
            extras,
        )
    else:
        group = (key, *looks)
        if group not in writer.mesh_of:
            writer.mesh_of[group] = writer.glb.mesh(
                [
                    writer.shared_part(key, number, mesh, faces, m)
                    for number, (faces, m) in enumerate(materials)
                ]
            )
        writer.groups.setdefault(group, []).append(placed)
    return colour_of_first, textured, len(mesh.faces)


def _write_groups(writer: _Writer) -> None:
    for number, (group, members) in enumerate(writer.groups.items()):
        mesh = writer.mesh_of[group]
        if len(members) == 1:
            p = members[0]
            writer.glb.node(p.name, mesh, p.translation, p.rotation, p.scale, p.extras)
            continue
        writer.glb.instances(
            f"instances-{number}",
            mesh,
            np.array([p.translation for p in members]),
            np.array([p.rotation for p in members]),
            np.array([p.scale for p in members]),
            {"instances": [p.extras for p in members]},
        )


def _ground_rects(
    scene: SceneSpec,
    items: Instances,
    camera: Camera | None,
    terrain: TerrainSurface | None,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """The ground to draw, ``(west, south, east, north)``, and its finely textured part."""
    content: tuple[float, float, float, float] | None = None
    if len(items):
        low, high = items.low.min(axis=0), items.high.max(axis=0)
        content = (float(low[0]), float(low[1]), float(high[0]), float(high[1]))
    material = scene.materials[scene.ground.material]
    area = _area_bounds(material) if isinstance(material, LayeredMaterial) else None
    water = scene.water
    wet: list[tuple[float, float]] = []
    if water is not None:
        areas_of = list(water.outline.areas) if water.outline is not None else []
        areas_of += [a for z in water.bottom.zones for a in z.areas]
        wet = [p for a in areas_of for p in a.outer_m]
    if wet:
        xs, ys = [p[0] for p in wet], [p[1] for p in wet]
        content = _union(content, (min(xs), min(ys), max(xs), max(ys)))
    seen = None
    footprint = None if camera is None else camera.footprint()
    if footprint is not None:
        xs, ys = [p[0] for p in footprint], [p[1] for p in footprint]
        seen = (min(xs), min(ys), max(xs), max(ys))
    everything = _union(_union(content, area), seen)
    least = _MIN_GROUND_M
    if terrain is not None:
        ground = scene.ground
        if isinstance(ground, TerrainGround):
            everything = _union(everything, ground.elevation.extent_m)
        least = _MIN_TERRAIN_M
        everything = everything or (0.0, 0.0, 0.0, 0.0)
    everything = everything or (-25.0, -25.0, 25.0, 25.0)
    view = _padded(everything, 0.1, least)
    detail = _padded(area or content or everything, 0.05, 10.0)
    detail = (
        max(detail[0], view[0]),
        max(detail[1], view[1]),
        min(detail[2], view[2]),
        min(detail[3], view[3]),
    )
    return view, detail


def terrain_cover(
    scene: SceneSpec, mesh_bounds: Mapping[str, Bounds]
) -> tuple[float, float, float, float]:
    """The ground a view of a terrain scene without a camera wants: round its objects and
    painted areas, at least :data:`_MIN_TERRAIN_M` wide."""
    material = scene.materials[scene.ground.material]
    area = _area_bounds(material) if isinstance(material, LayeredMaterial) else None
    wanted = _union(objects_extent(scene, mesh_bounds), area) or (0.0, 0.0, 0.0, 0.0)
    return _padded(wanted, 0.1, _MIN_TERRAIN_M)


def _terrain_ground(
    writer: _Writer,
    scene: SceneSpec,
    items: Instances,
    camera: Camera | None,
    terrain: TerrainSurface,
    drawn: DrawnGround,
    texture_px: int,
) -> ViewGround:
    """The drawn elevation mesh, coloured as the ground's surface."""
    material = scene.materials[scene.ground.material]
    layered = material if isinstance(material, LayeredMaterial) else None
    _, detail = _ground_rects(scene, items, camera, terrain)
    vertices = drawn.vertices_m.reshape(-1, 3)
    faces = drawn.faces
    middle = vertices[faces].mean(axis=1)
    near = (
        (middle[:, 0] >= detail[0])
        & (middle[:, 0] <= detail[2])
        & (middle[:, 1] >= detail[1])
        & (middle[:, 1] <= detail[3])
    )
    if not near.any():
        near[:] = True
    view = _surface_rect(vertices)
    detail = _surface_rect(vertices[np.unique(faces[near])])
    surface = writer.compiled.surface(0)

    def plate(
        chosen: NDArray[np.bool_],
        material_index: int,
        texture_rect: tuple[float, float, float, float] | None,
        name: str,
    ) -> None:
        used, indices = np.unique(faces[chosen], return_inverse=True)
        points = vertices[used]
        uvs = None
        if texture_rect is not None:
            uvs = _planar(points, texture_rect)
        elif material_index in writer.patterned:  # the pattern repeats every 2 m
            uvs = points[:, :2] / 2.0
        primitive_ = Primitive(
            points - writer.origin,
            indices.reshape(-1, 3),
            material_index,
            uvs,
            drawn.normals[used],
        )
        writer.triangles += int(chosen.sum())
        writer.glb.node(
            name,
            writer.glb.mesh([primitive_]),
            np.zeros(3),
            np.eye(3),
            np.ones(3),
            {
                "ground": True,
                "id": "ground",
                "instance_id": 0,
                "class": scene.ground.semantic_class,
                "material": scene.ground.material,
            },
        )

    everywhere = np.ones(len(faces), bool)
    if layered is None:
        colour = writer.solid_colour(surface, 0)
        plate(everywhere, writer.material(colour), None, "ground")
    else:
        colours = writer.surface_colours(surface, 0)
        cost = estimate_seconds_per_million(layered)
        split = (view[2] - view[0]) * (view[3] - view[1]) > 1.3 * (
            (detail[2] - detail[0]) * (detail[3] - detail[1])
        )
        if not split:
            detail, near = view, everywhere
        parts = [(detail, "ground", texture_px, 0.75, near)]
        if split:
            parts.append((view, "ground (surroundings)", texture_px // 2, 0.5, ~near))
        for rect, label, side, share, chosen in parts:
            columns, rows, samples = writer.budget.size(
                cost, rect[2] - rect[0], rect[3] - rect[1], side, share
            )
            pixels = _bake(
                surface, colours, rect, columns, rows, samples, writer.states[id(surface)]
            )
            index = writer.glb.material(
                f"surface:{label}", texture=writer.glb.texture(_png(_srgb8(pixels)))
            )
            writer.textures.append(
                ViewTexture(
                    target=label,
                    width=columns,
                    height=rows,
                    texel_cm=100 * max((rect[2] - rect[0]) / columns, (rect[3] - rect[1]) / rows),
                )
            )
            plate(chosen, index, rect, label)
        colour = _mean_colour(surface, colours, detail, writer.states[id(surface)])
    return ViewGround(
        material=scene.ground.material,
        semantic_class=scene.ground.semantic_class,
        colour=_hex(colour.rgb),
        no_colour=colour.reason,
        extent_m=view,
    )


def _terrain_info(
    scene: SceneSpec,
    items: Instances,
    camera: Camera | None,
    drawn: DrawnGround,
    low: FloatArray,
    high: FloatArray,
) -> tuple[ViewTerrain, FloatArray, FloatArray]:
    """What is said of the drawn ground, and the box that the view is framed on: the objects
    and the ground round them (enough to show its relief), or without objects the finely drawn
    ground."""
    points = drawn.vertices_m.reshape(-1, 3)
    if len(items):
        rect = _padded((low[0], low[1], high[0], high[1]), 0.25, _FRAMED_M)
    else:
        rect = _ground_rects(scene, items, camera, None)[1] if camera else _surface_rect(points)
    inside = points[
        (points[:, 0] >= rect[0])
        & (points[:, 0] <= rect[2])
        & (points[:, 1] >= rect[1])
        & (points[:, 1] <= rect[3])
    ]
    if not len(inside):
        inside = points
    under_low, under_high = inside.min(axis=0), inside.max(axis=0)
    if len(items):
        under_low = np.minimum(low, under_low)
        under_high = np.maximum(high, under_high)
    info = ViewTerrain(
        edge_m=tuple(_vec3(p) for p in drawn.edge_m()),
        lowest_m=float(points[:, 2].min()),
        highest_m=float(points[:, 2].max()),
        step=drawn.step,
        height_error_m=drawn.height_error_m,
        triangles=len(drawn.faces),
    )
    return info, under_low, under_high


def _terrain_notes(drawn: DrawnGround) -> list[str]:
    if drawn.step == 1:
        return ["the ground is the elevation mesh that the simulation traces"]
    return [
        f"the ground is drawn from every {drawn.step}th vertex of the elevation mesh, "
        f"{len(drawn.faces)} triangles: its height differs from the simulation's by at most "
        f"{drawn.height_error_m:.2g} m, and what stands on it, placed as simulated, may float "
        "or sink by that much"
    ]


def _ground(
    writer: _Writer,
    scene: SceneSpec,
    items: Instances,
    camera: Camera | None,
    texture_px: int,
) -> ViewGround:
    """The ground: a rectangle round everything, its detail part finely textured."""
    material = scene.materials[scene.ground.material]
    layered = material if isinstance(material, LayeredMaterial) else None
    water = scene.water
    view, detail = _ground_rects(scene, items, camera, None)
    surface = writer.compiled.surface(0)
    origin = writer.origin

    def quad(rect: tuple[float, float, float, float]) -> FloatArray:
        west, south, east, north = rect
        return np.array(
            [[west, south, 0], [east, south, 0], [east, north, 0], [west, north, 0]], float
        )

    def plate(
        rects: list[tuple[float, float, float, float]],
        material_index: int,
        texture_rect: tuple[float, float, float, float] | None,
        name: str,
    ) -> None:
        corners = np.concatenate([quad(r) for r in rects])
        faces = np.array(
            [[4 * i, 4 * i + 1, 4 * i + 2] for i in range(len(rects))]
            + [[4 * i, 4 * i + 2, 4 * i + 3] for i in range(len(rects))]
        )
        if water is not None and water.outline is not None:
            corners, faces = _cut(rects, water.outline.areas, corners, faces)
        uvs = None if texture_rect is None else _planar(corners, texture_rect)
        if uvs is None:  # the pattern repeats every 2 m
            uvs = corners[:, :2] / 2.0
        mesh = writer.glb.mesh([Primitive(corners - origin, faces, material_index, uvs)])
        writer.triangles += len(faces)
        writer.glb.node(
            name,
            mesh,
            np.zeros(3),
            np.eye(3),
            np.ones(3),
            {
                "ground": True,
                "id": "ground",
                "instance_id": 0,
                "class": scene.ground.semantic_class,
                "material": scene.ground.material,
            },
        )

    if water is not None and water.outline is None:
        # the water covers everything: no ground is seen, only its colour is told
        colour = (
            writer.solid_colour(surface, 0)
            if layered is None
            else _mean_colour(
                surface, writer.surface_colours(surface, 0), detail, writer.states[id(surface)]
            )
        )
    elif layered is None:
        colour = writer.solid_colour(surface, 0)
        plate([view], writer.material(colour), None, "ground")
    else:
        colours = writer.surface_colours(surface, 0)
        cost = estimate_seconds_per_million(layered)
        split = (view[2] - view[0]) * (view[3] - view[1]) > 1.3 * (
            (detail[2] - detail[0]) * (detail[3] - detail[1])
        )
        if not split:
            detail = view
        rects = [(detail, "ground", texture_px, 0.75)]
        if split:
            rects.append((view, "ground (surroundings)", texture_px // 2, 0.5))
        for rect, label, side, share in rects:
            columns, rows, samples = writer.budget.size(
                cost, rect[2] - rect[0], rect[3] - rect[1], side, share
            )
            pixels = _bake(
                surface, colours, rect, columns, rows, samples, writer.states[id(surface)]
            )
            index = writer.glb.material(
                f"surface:{label}", texture=writer.glb.texture(_png(_srgb8(pixels)))
            )
            writer.textures.append(
                ViewTexture(
                    target=label,
                    width=columns,
                    height=rows,
                    texel_cm=100 * max((rect[2] - rect[0]) / columns, (rect[3] - rect[1]) / rows),
                )
            )
            if label == "ground":
                plate([rect], index, rect, "ground")
            else:
                west, south, east, north = view
                d_west, d_south, d_east, d_north = detail
                around = [
                    (west, south, east, d_south),
                    (west, d_north, east, north),
                    (west, d_south, d_west, d_north),
                    (d_east, d_south, east, d_north),
                ]
                around = [r for r in around if r[2] - r[0] > 1e-9 and r[3] - r[1] > 1e-9]
                plate(around, index, view, "ground (surroundings)")
        colour = _mean_colour(surface, colours, detail, writer.states[id(surface)])
    return ViewGround(
        material=scene.ground.material,
        semantic_class=scene.ground.semantic_class,
        colour=_hex(colour.rgb),
        no_colour=colour.reason,
        extent_m=view,
    )


Ring = tuple[tuple[float, float], ...]

_PLATE_CELLS = 384
"""Cells across and up in which the zones' bottoms are laid out."""

_SURFACE_ALPHA = 0.15
"""How much of the water's surface is drawn over its bottom, which it lets through faintly."""


def _prism(outer_m: Ring, holes_m: tuple[Ring, ...], base_m: float, top_m: float) -> SimpleMesh:
    return extruded(
        ExtrudedPolygon(
            type="extruded_polygon",
            outer_m=outer_m,
            holes_m=holes_m,
            base_m=base_m,
            top_m=top_m,
        )
    )


def _faces_at(mesh: SimpleMesh, z_m: float) -> NDArray[np.bool_]:
    """Which faces lie flat at ``z_m``."""
    found: NDArray[np.bool_] = np.all(
        np.abs(mesh.vertices[mesh.faces][:, :, 2] - z_m) < 1e-6, axis=1
    )
    return found


def _bottom_plates(
    water: WaterBody,
    extent: tuple[float, float, float, float],
    everywhere: tuple[float, float, float, float],
) -> list[list[tuple[float, float, float, float]]]:
    """Where each zone's bottom is drawn, as rectangles ``(west, south, east, north)``, the
    deepest first. A level rest lies under all of ``everywhere``, under the ground wherever
    there is no water, so that no look through the surface goes past it; a sloping one lies
    where it is in the water. A zone lies, within ``extent``, where its areas are in the
    water. The sides are drawn by :func:`_water_walls`."""
    west, south, east, north = extent
    sloping = water.bottom.depth.type == "slope" and water.bottom.depth.slope_deg > 0
    plates: list[list[tuple[float, float, float, float]]] = [[everywhere]]
    if not water.bottom.zones and not sloping:
        return plates
    x_edges = np.linspace(west, east, _PLATE_CELLS + 1)
    y_edges = np.linspace(south, north, _PLATE_CELLS + 1)
    x, y = np.meshgrid((x_edges[:-1] + x_edges[1:]) / 2, (y_edges[:-1] + y_edges[1:]) / 2)
    points = np.stack([x.ravel(), y.ravel()], axis=1)
    wet = np.ones(len(points), bool)
    if water.outline is not None:
        outline = InsideAreas([(a.outer_m, a.holes_m) for a in water.outline.areas])
        wet = outline.evaluate(points) > 0
    zoned = np.zeros(len(points), bool)
    for zone in water.bottom.zones:
        areas = InsideAreas([(a.outer_m, a.holes_m) for a in zone.areas])
        held = (areas.evaluate(points) > 0) & wet
        zoned |= held
        plates.append(_rectangles(held.reshape(_PLATE_CELLS, _PLATE_CELLS), x_edges, y_edges))
    if sloping:
        rest = (wet & ~zoned).reshape(_PLATE_CELLS, _PLATE_CELLS)
        plates[0] = _rectangles(rest, x_edges, y_edges)
    return plates


def _water_walls(writer: _Writer, water: WaterBody, materials: Sequence[int]) -> None:
    """The upright walls of the bed, each in the colour of the shallower part beside it (at the
    outline, of the part it borders)."""
    compiled = compile_water(
        water, [0] * (len(water.bottom.zones) + 1 + (water.bottom.wall_material is not None))
    )
    zones = [zone.depth_m for zone in water.bottom.zones]
    # one mesh for each pair of parts with a wall between them
    between: dict[tuple[int, int], list[FloatArray]] = {}
    for ends, top, bottom, shallower, deeper in compiled.bed.walls():
        corners = np.array(
            [
                (*ends[0], water.level_m - top[0]),
                (*ends[1], water.level_m - top[1]),
                (*ends[1], water.level_m - bottom[1]),
                (*ends[0], water.level_m - bottom[0]),
            ]
        )
        between.setdefault((shallower, deeper), []).append(corners)
    for number, ((shallower, deeper), quads) in enumerate(sorted(between.items())):
        part = shallower if shallower >= 0 else deeper
        last = part == len(zones)  # the bed numbers the rest last, the view first
        index = 0 if last else part + 1
        first = 4 * np.arange(len(quads))[:, None, None]
        faces = (first + np.array([[0, 1, 2], [0, 2, 3]])).reshape(-1, 3)
        front = water.bottom.depth.depth_m if deeper == len(zones) else zones[deeper]
        _water_node(writer, f"water-wall-{number}", np.concatenate(quads), faces,
                    materials[index], front, wall=True)  # fmt: skip


def _rectangles(
    held: NDArray[np.bool_], x_edges: FloatArray, y_edges: FloatArray
) -> list[tuple[float, float, float, float]]:
    """The held cells of a grid as rectangles: runs along each row, joined to the same run in
    the rows above."""
    done: list[tuple[float, float, float, float]] = []
    open_runs: dict[tuple[int, int], int] = {}
    for row in range(len(held) + 1):
        runs: set[tuple[int, int]] = set()
        if row < len(held):
            turns = np.flatnonzero(np.diff(np.concatenate([[False], held[row], [False]])))
            runs = {(int(a), int(b)) for a, b in zip(turns[::2], turns[1::2], strict=True)}
        for run in [r for r in open_runs if r not in runs]:
            first = open_runs.pop(run)
            done.append(
                (
                    float(x_edges[run[0]]),
                    float(y_edges[first]),
                    float(x_edges[run[1]]),
                    float(y_edges[row]),
                )
            )
        for run in runs:
            open_runs.setdefault(run, row)
    return done


def _flat(
    rects: Sequence[tuple[float, float, float, float]], z_m: float
) -> tuple[FloatArray, NDArray[np.int64]]:
    """Level rectangles at ``z_m``, facing up."""
    vertices = np.array(
        [p for w, s, e, n in rects for p in ((w, s, z_m), (e, s, z_m), (e, n, z_m), (w, n, z_m))]
    )
    corner = 4 * np.arange(len(rects))[:, None, None]
    faces = (corner + np.array([[0, 1, 2], [0, 2, 3]])).reshape(-1, 3)
    return vertices, faces


def _cut(
    rects: list[tuple[float, float, float, float]],
    areas: Sequence[AreaShape],
    corners: FloatArray,
    faces: NDArray[np.int64],
) -> tuple[FloatArray, NDArray[np.int64]]:
    """The ground's plate with the water's outline left open: a rectangle that holds water
    becomes a polygon with a hole per area, and each island inside one a polygon of its own.
    Rectangles are left as they are where the water's outline cannot be cut out of them."""
    holds = [
        (w, s, e, n)
        for w, s, e, n in rects
        if all(w < x < e and s < y < n for a in areas for x, y in a.outer_m)
    ]
    if len(rects) != 1 or not holds:
        return corners, faces
    west, south, east, north = holds[0]
    ring: Ring = ((west, south), (east, south), (east, north), (west, north))
    try:
        parts = [_prism(ring, tuple(a.outer_m for a in areas), -1.0, 0.0)]
        parts += [_prism(hole, (), -1.0, 0.0) for a in areas for hole in a.holes_m]
    except ValidationError:  # areas that touch each other or themselves
        return corners, faces
    vertices, out, count = [], [], 0
    for part in parts:
        vertices.append(part.vertices)
        out.append(part.faces[_faces_at(part, 0.0)] + count)
        count += len(part.vertices)
    return np.concatenate(vertices), np.concatenate(out)


def _bottom_colour(
    writer: _Writer, scene: SceneSpec, name: str, rect: tuple[float, float, float, float]
) -> tuple[FloatArray | None, str | None]:
    """The mean reflectance on :data:`~orss.services.scene3d.water.WATER_NM` of the bottom
    material ``name`` over ``rect``, and why it is missing or stands in."""
    compiled = writer.compiled
    ground = name == scene.ground.material
    surface = compiled.surface(0) if ground else compiled.surfaces[compiled.bottom[name]]
    west, south, east, north = rect
    along = (np.arange(16) + 0.5) / 16
    x, y = np.meshgrid(west + along * (east - west), south + along * (north - south))
    weights = surface.weights(np.stack([x.ravel(), y.ravel()], axis=1)).mean(axis=1)
    total = np.zeros_like(WATER_NM)
    why = None
    for index, weight in zip(surface.indices, weights, strict=True):
        if weight <= 0:
            continue
        found = writer.colours.spectrum(compiled.materials[index], 0)
        if isinstance(found, _Colour):
            if found.rgb is None:
                return None, found.reason
            # a placeholder grey is a flat spectrum
            why = found.reason
            total = total + weight * float(np.mean(found.rgb))
            continue
        wavelength, values = found
        keep = np.isfinite(values)
        if not keep.any() or wavelength[keep][0] > 400 or wavelength[keep][-1] < 700:
            return None, "its spectrum does not cover the visible (400 to 700 nm)"
        total = total + weight * np.interp(WATER_NM, wavelength[keep], values[keep])
    return total, why


def _water_colours(
    writer: _Writer, scene: SceneSpec, names: Sequence[str], depths: Sequence[float],
    rects: Sequence[tuple[float, float, float, float]],
) -> list[_Colour]:  # fmt: skip
    """The colour of the water over each zone's bottom."""
    assert scene.water is not None  # noqa: S101 - callers check
    optics = document_optics(scene.water)
    colours = []
    for name, depth, rect in zip(names, depths, rects, strict=True):
        bottom, why = _bottom_colour(writer, scene, name, rect)
        if bottom is None:
            colours.append(_Colour(None, why))
            continue
        seen = seen_through_water(bottom, depth, optics=optics)
        rgb = reflectance_to_linear_rgb(WATER_NM, seen)
        assert rgb is not None  # noqa: S101 - WATER_NM covers the visible
        colours.append(_Colour((float(rgb[0]), float(rgb[1]), float(rgb[2])), why, bool(why)))
    return colours


def _water_node(
    writer: _Writer, name: str, vertices: FloatArray, faces: NDArray[np.int64], material: int,
    depth_m: float | None, wall: bool = False,
) -> None:  # fmt: skip
    """One part of the water: its surface (``depth_m`` None), a bottom that deep, or a wall of
    the water that deep."""
    drawn = writer.glb.mesh(
        [Primitive(vertices - writer.origin, faces, material, vertices[:, :2] / 2.0)]
    )
    writer.triangles += len(faces)
    extras: dict[str, object] = {
        "water": True,
        "id": "water",
        "instance_id": 0,
        "class": WATER_LABEL,
        "material": WATER_LABEL,
    }
    if depth_m is not None:
        extras["depth_m"] = depth_m
    if wall:
        extras["wall"] = True
    writer.glb.node(name, drawn, np.zeros(3), np.eye(3), np.ones(3), extras)


def _water(
    writer: _Writer,
    scene: SceneSpec,
    view: tuple[float, float, float, float],
    sun_zenith_deg: float | None,
) -> ViewWater | None:
    """The water: its surface at its level inside the outline, faint, over a bottom per zone,
    with its walls, whose colour is what is seen of it through the water
    (:mod:`orss.services.scene3d.water`). The faint surface and the bottom under it blend to
    exactly that colour, looking straight down."""
    water = scene.water
    if water is None:
        return None
    names = bottom_materials(scene)
    names = names[: 1 + len(water.bottom.zones)]  # without the walls' own material
    depths = [water.bottom.depth.depth_m, *(z.depth_m for z in water.bottom.zones)]
    west, south, east, north = view
    everywhere: Ring = ((west, south), (east, south), (east, north), (west, north))
    whole = (
        [(a.outer_m, a.holes_m) for a in water.outline.areas]
        if water.outline is not None
        else [(everywhere, ())]
    )
    zones = [whole, *([(a.outer_m, a.holes_m) for a in z.areas] for z in water.bottom.zones)]
    rects = []
    for areas in zones:
        points = [p for outer, _ in areas for p in outer]
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        rects.append((min(xs), min(ys), max(xs), max(ys)))
    colours = _water_colours(writer, scene, names, depths, rects)
    # The blend is made of sRGB values: under a surface of colour S at alpha a, a bottom
    # (C - a S) / (1 - a) is seen as C. S is the darkest of each channel, so none goes below 0.
    seen = [linear_to_srgb(np.array(c.rgb)) for c in colours if c.rgb]
    darkest = np.min(seen, axis=0) if seen else np.zeros(3)
    under = []
    for colour in colours:
        if colour.rgb is None:
            under.append(colour)
            continue
        mixed = (linear_to_srgb(np.array(colour.rgb)) - _SURFACE_ALPHA * darkest) / (
            1.0 - _SURFACE_ALPHA
        )
        r, g, b = (float(v) for v in srgb_to_linear(mixed))
        under.append(_Colour((r, g, b), colour.reason, colour.stand_in))

    level, deepest = water.level_m, max(depths)
    r, g, b = (float(v) for v in srgb_to_linear(darkest))
    surface = writer.material(_Colour((r, g, b)), alpha=_SURFACE_ALPHA)
    for part, (outer, holes) in enumerate(whole):
        try:
            mesh = _prism(outer, holes, level - 1.0, level)
        except ValidationError:  # holes that reach outside or touch, as the scene allows
            mesh = _prism(outer, (), level - 1.0, level)
        _water_node(writer, f"water-surface-{part}", mesh.vertices,
                    mesh.faces[_faces_at(mesh, level)], surface, None)  # fmt: skip
    extent = view if water.outline is None else rects[0]
    # the deepest bottom is one rectangle, under the ground wherever there is no water: wide
    # enough for a look 79 degrees from straight down
    far = 5.0 * deepest
    everywhere_m = (
        min(view[0], rects[0][0] - far),
        min(view[1], rects[0][1] - far),
        max(view[2], rects[0][2] + far),
        max(view[3], rects[0][3] + far),
    )
    materials = [writer.material(u, double_sided=True) for u in under]
    sloped = water.bottom.depth
    for number, (plates, depth) in enumerate(
        zip(_bottom_plates(water, extent, everywhere_m), depths, strict=True)
    ):
        if plates:
            vertices, faces = _flat(plates, level - depth)
            if number == 0 and sloped.type == "slope" and sloped.slope_deg > 0:
                azimuth = math.radians(sloped.down_toward_deg)
                along = (vertices[:, 0] - sloped.at_m[0]) * math.sin(azimuth) + (
                    vertices[:, 1] - sloped.at_m[1]
                ) * math.cos(azimuth)
                deeper = depth + math.tan(math.radians(sloped.slope_deg)) * along
                vertices[:, 2] = level - np.maximum(deeper, 0.0)
            _water_node(writer, f"water-bottom-{number}", vertices, faces, materials[number], depth)
    _water_walls(writer, water, materials)
    clarity = document_clarity(water, sun_zenith_deg)
    return ViewWater(
        preset=water.preset,
        kd_490_per_m=clarity.kd_490_per_m,
        secchi_m=clarity.secchi_m,
        level_m=level,
        outline=water.outline is not None,
        zones=tuple(
            ViewWaterZone(
                depth_m=depth, material=name, colour=_hex(colour.rgb), no_colour=colour.reason
            )
            for name, depth, colour in zip(names, depths, colours, strict=True)
        ),
    )
