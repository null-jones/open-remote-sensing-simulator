"""A quick top-down picture of a scene's surfaces, for looking at layouts without a renderer.

The ground and the top of every object are coloured from the reflectance at 650, 550 and
450 nm of the materials found by :func:`~orss.scene.layered.compile_scene`, mixed by their area
fractions, with simple cast shadows. It is not radiometry: no atmosphere, no sky, no
reflections. Material classes and library ids have no spectrum here and use a fixed colour.
"""

import math
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image

from orss.errors import InvalidRecipeParameterError
from orss.scene.layered import CompiledMaterial, CompiledSurface, compile_scene
from orss.scene.recipes._common import MEASURED, illustrative_colour
from orss.scene.scatter import expand_scatter
from orss.scene.spec.models import (
    ConstantSpectrum,
    SceneObject,
    SceneSpec,
    SunAngles,
    TabulatedSpectrum,
)

FloatArray = npt.NDArray[np.float64]

MAX_PIXELS = 40_000_000
_SHADE = 0.45
_EXPOSURE = 1.15


def _colour(material: CompiledMaterial) -> FloatArray:
    """Linear RGB reflectance."""
    spectrum = material.spectrum
    if isinstance(spectrum, TabulatedSpectrum):
        rgb = np.interp([650.0, 550.0, 450.0], spectrum.wavelength_nm, spectrum.values)
    elif isinstance(spectrum, ConstantSpectrum):
        rgb = np.full(3, spectrum.value)
    else:
        name = material.material_id.removeprefix("class:")
        source = [getattr(spectrum, "class_id", None), *getattr(spectrum, "spectrum_ids", ())]
        role = next((r for r, s in MEASURED.items() if s in source or r == name), None)
        rgb = np.asarray(illustrative_colour(role) if role else (0.2, 0.2, 0.2))
    return np.asarray(rgb, dtype=np.float64) * material.factor


def _shape(obj: SceneObject) -> tuple[float, float, float, float]:
    """``(half length, half width, height of the top, rotation in radians)``; a disc has a
    negative half length equal to minus its radius."""
    geometry, place = obj.geometry, obj.transform
    z = place.translation_m[2]
    turn = math.radians(place.rotation_deg[2])
    if geometry.type in ("box", "plane"):
        half_height = geometry.size_m[2] / 2 if geometry.type == "box" else 0.0
        return (
            geometry.size_m[0] * place.scale[0] / 2,
            geometry.size_m[1] * place.scale[1] / 2,
            z + half_height * place.scale[2],
            turn,
        )
    if geometry.type == "sphere":
        radius = geometry.radius_m * place.scale[0]
        return -radius, radius, z + radius, turn
    if geometry.type == "cylinder":
        radius = geometry.radius_m * place.scale[0]
        return -radius, radius, z + geometry.height_m * place.scale[2] / 2, turn
    return 0.5, 0.5, z, turn  # a mesh: only marked


def _inside(
    points: FloatArray, centre: tuple[float, float], shape: tuple[float, float, float, float]
) -> npt.NDArray[np.bool_]:
    half_x, half_y, _, turn = shape
    dx, dy = points[..., 0] - centre[0], points[..., 1] - centre[1]
    if half_x < 0:
        return np.asarray(dx**2 + dy**2 <= half_y**2)
    along = dx * math.cos(turn) + dy * math.sin(turn)
    across = dy * math.cos(turn) - dx * math.sin(turn)
    return np.asarray((np.abs(along) <= half_x) & (np.abs(across) <= half_y))


def _paint(surface: CompiledSurface, colours: FloatArray, points: FloatArray) -> FloatArray:
    weights = surface.weights(points)
    return np.asarray(weights.T @ colours[list(surface.indices)], dtype=np.float64)


def render(
    scene: SceneSpec,
    extent_m: tuple[float, float, float, float],
    pixel_m: float = 0.05,
    supersample: int = 1,
    seed: int = 0,
) -> npt.NDArray[np.uint8]:
    """A north-up ``(rows, columns, 3)`` picture of ``(west, south, east, north)``.

    Each pixel is the mean of ``supersample**2`` jittered samples, mixed in linear light.
    """
    west, south, east, north = extent_m
    if not (pixel_m > 0 and east > west and north > south and supersample >= 1):
        raise InvalidRecipeParameterError("pixel_m", "needs a positive pixel and a real extent")
    fine = pixel_m / supersample
    columns = round((east - west) / pixel_m)
    rows = round((north - south) / pixel_m)
    if rows * columns * supersample**2 > MAX_PIXELS:
        raise InvalidRecipeParameterError(
            "pixel_m", f"gives more than {MAX_PIXELS} samples; use larger pixels"
        )
    rng = np.random.default_rng(seed)
    scene = expand_scatter(scene)
    compiled = compile_scene(scene)
    colours = np.stack([_colour(m) for m in compiled.materials])
    n_x, n_y = columns * supersample, rows * supersample
    image = np.empty((n_y, n_x, 3))
    xs = west + (np.arange(n_x) + 0.5) * fine
    ys = north - (np.arange(n_y) + 0.5) * fine

    def points_of(y: FloatArray, x: FloatArray) -> FloatArray:
        grid = np.stack(np.meshgrid(x, y), axis=-1)
        return np.asarray(grid + (rng.random(grid.shape) - 0.5) * fine, dtype=np.float64)

    ground = compiled.surface(0)
    for first in range(0, n_y, 128):
        points = points_of(ys[first : first + 128], xs)
        image[first : first + 128] = _paint(ground, colours, points.reshape(-1, 2)).reshape(
            points.shape[0], n_x, 3
        )

    named = sorted(scene.objects.items(), key=lambda item: _shape(item[1])[2])
    objects = [obj for _, obj in named]

    def window(x0: float, x1: float, y0: float, y1: float) -> tuple[slice, slice] | None:
        a = max(int((x0 - west) / fine), 0)
        b = min(int((x1 - west) / fine) + 2, n_x)
        c = max(int((north - y1) / fine), 0)
        d = min(int((north - y0) / fine) + 2, n_y)
        return (slice(c, d), slice(a, b)) if a < b and c < d else None

    # Shadows: what each object casts onto what lies lower, sun from its azimuth.
    heights = np.zeros((n_y, n_x))
    shadow = np.zeros((n_y, n_x))
    sun = scene.sun
    reach = None
    if isinstance(sun, SunAngles):
        length = math.tan(math.radians(sun.solar_zenith_deg))
        azimuth = math.radians(sun.solar_azimuth_deg)
        reach = (-math.sin(azimuth) * length, -math.cos(azimuth) * length)
    if reach is not None:
        for obj in objects:
            shape = _shape(obj)
            top = shape[2]
            radius = math.hypot(shape[0], shape[1])
            cx, cy = obj.transform.translation_m[:2]
            # A sphere floats; boxes and poles stand, so their shadow starts at the foot.
            start = 0.0 if obj.geometry.type != "sphere" else max(top - 2 * shape[1], 0.0)
            steps = max(int((top - start) * math.hypot(*reach) / max(min(radius, 0.3), 0.1)), 2)
            for height in np.linspace(start, top, steps + 1):
                at = (cx + reach[0] * height, cy + reach[1] * height)
                found = window(at[0] - radius, at[0] + radius, at[1] - radius, at[1] + radius)
                if found is None:
                    continue
                grid = np.stack(np.meshgrid(xs[found[1]], ys[found[0]]), axis=-1)
                mask = _inside(grid, at, shape)
                shadow[found] = np.where(mask, np.maximum(shadow[found], top), shadow[found])

    for name, obj in named:
        shape = _shape(obj)
        radius = math.hypot(shape[0], shape[1])
        cx, cy = obj.transform.translation_m[:2]
        found = window(cx - radius, cx + radius, cy - radius, cy + radius)
        if found is None:
            continue
        points = points_of(ys[found[0]], xs[found[1]])
        mask = _inside(points, (cx, cy), shape)
        if not mask.any():
            continue
        surface = compiled.surface(obj.instance_id, object_id=name)
        part = image[found]
        part[mask] = _paint(surface, colours, points[mask])
        image[found] = part
        heights[found] = np.where(mask, shape[2], heights[found])

    image *= np.where(shadow > heights + 0.05, _SHADE, 1.0)[..., None]
    image = image.reshape(rows, supersample, columns, supersample, 3).mean(axis=(1, 3))
    display = np.clip(image * _EXPOSURE, 0.0, 1.0) ** (1.0 / 2.2)
    return np.asarray(np.round(255.0 * display), dtype=np.uint8)


def save_png(image: npt.NDArray[np.uint8], path: Path) -> None:
    """Write a picture from :func:`render`."""
    Image.fromarray(image).save(path, format="PNG")
