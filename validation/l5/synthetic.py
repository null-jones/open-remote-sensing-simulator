"""Step B: the synthetic Utrecht, made blind (WP-2.16c).

    python -m validation.l5.synthetic --out <folder> first   # surroundings, a quick pass
    python -m validation.l5.synthetic --out <folder> main    # the tiles (resumable)
    python -m validation.l5.synthetic --out <folder> join    # picture and numbers

The picture is cut into tiles of 420 m. Each tile is a scene of its own, built from the
OpenStreetMap extract in **one** local frame for all of them (so that what is scattered on a
lattice, such as the trees of a wood, lies the same in two neighbours) and rendered on its part
of the product's grid with ``acquisition.map_grid``. The tiles are joined without blur, and the
sensor's blur is applied once to the whole. No pixel of the Sentinel-2 image is read: only its
metadata files, for the sun, the view and the band responses. The choices made before rendering
are in ``stored/utrecht_choices.md``.

The extract is not committed; everything made from it goes to ``--out``, outside git, except the
numbers of :func:`summary` (aggregates, not a map), with "© OpenStreetMap contributors".
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import orss_core
import yaml
from numpy.typing import NDArray

import orss
from orss.geo.frames import LocalFrame, from_utm, to_utm
from orss.instrument import blur_from_sensor
from orss.instrument.spec.models import SensorSpec
from orss.io import read_zarr
from orss.osm import OsmExtract, read_osm
from orss.osm.features import Features, features_from_extract
from orss.scene.recipes.assets import AssetLibrary, install_assets
from orss.services.osm_scene import BuilderOptions, build_scene
from orss.services.osm_scene.builder import _MARGIN_M, _reaching
from orss.services.osm_scene.buildings import rows_of, terraces_of
from orss.services.recipes import asset_library
from orss.services.run.execute import execute_run
from orss.services.run.plan import load_run, open_leaves, open_materials, plan_run
from orss.services.run.renderer import render_camera
from validation.l5 import desert, metadata

STORED = Path(__file__).with_name("stored")
#: the numbers this script writes. The first picture's are ``utrecht_synthetic.json``
RESULT = "utrecht_synthetic_2.json"
CREDIT = "© OpenStreetMap contributors"
#: the study area of the design, UTM 31N: west, north corner of the picture, m
WEST_M, NORTH_M = 644760.0, 5777520.0
EPSG = 32631
TILES, TILE_PX, PIXEL_M = 6, 42, 10.0
#: how far each scene reaches beyond its render grid on every side, m (480 m for 420 m)
PAD_M = 30.0
#: of all scenes' assumptions and of every render seed
SEED = 20250612
#: each product pixel is rendered as FINE x FINE pixels, with 1/FINE**2 of the samples
FINE = 3
#: product pixels rendered beyond every side of a tile's window, so that the camera's footprint,
#: stretched by up to 3 m on a tilted view, covers the window
RIM = 1
#: per product pixel
SPP_FIRST, SPP_MAIN = 18, 1026
ALTITUDE_M = 786_000.0
DETECTOR = 1
BANDS = metadata.BANDS
#: the ten bands of the comparison: all but B01, B09 and B10
JUDGED = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
#: the continental preset's aerosol absorption and asymmetry (Cabauw measures neither)
SSA, ASYMMETRY = 0.925, 0.70
NOISE_NM = (560, 840)

FloatArray = NDArray[np.float64]
Arrays = dict[str, NDArray[Any]]


@dataclass(frozen=True)
class Layout:
    """The product grid cut into ``tiles`` x ``tiles`` tiles of ``tile_px`` pixels.

    ``margin_px`` pixels beyond the picture's outer sides are rendered too, for the blur that
    follows the joining; ``pad_m`` is how much further than its render grid each scene reaches.
    """

    west_m: float
    north_m: float
    epsg: int
    tiles: int
    tile_px: int
    pixel_m: float
    margin_px: int
    pad_m: float = PAD_M

    @property
    def size_px(self) -> int:
        return self.tiles * self.tile_px

    def names(self) -> list[tuple[int, int]]:
        """``(row, column)`` of every tile, row 0 the northern one."""
        return [(i, j) for i in range(self.tiles) for j in range(self.tiles)]

    def window(self, row: int, column: int) -> tuple[int, int, int, int]:
        """``(r0, r1, c0, c1)``: the tile's render grid in pixels of the picture."""

        def span(k: int) -> tuple[int, int]:
            low = -self.margin_px if k == 0 else k * self.tile_px
            high = (k + 1) * self.tile_px + (self.margin_px if k == self.tiles - 1 else 0)
            return low, high

        return (*span(row), *span(column))

    def grid(self, row: int, column: int) -> dict[str, Any]:
        """The tile's ``acquisition.map_grid``: its window and :data:`RIM` pixels round it, in
        pixels :data:`FINE` times smaller."""
        r0, r1, c0, c1 = self.window(row, column)
        return {
            "crs": f"EPSG:{self.epsg}",
            "upper_left_easting_m": self.west_m + (c0 - RIM) * self.pixel_m,
            "upper_left_northing_m": self.north_m - (r0 - RIM) * self.pixel_m,
            "pixel_size_m": self.pixel_m / FINE,
            "columns": (c1 - c0 + 2 * RIM) * FINE,
            "rows": (r1 - r0 + 2 * RIM) * FINE,
        }

    def utm(self, easting: float, northing: float) -> tuple[float, float]:
        """``(latitude, longitude)`` of a map point."""
        south = self.epsg > 32700
        lat, lon = from_utm(easting, northing, zone=self.epsg % 100, south=south)
        return float(lat), float(lon)

    def frame(self) -> LocalFrame:
        """The one frame of every scene: centred on the middle of the picture."""
        half = self.size_px * self.pixel_m / 2
        return LocalFrame(*self.utm(self.west_m + half, self.north_m - half))

    def scene_rect(self, row: int, column: int) -> tuple[float, float, float, float]:
        """``(x0, y0, x1, y1)`` of the tile's scene in :meth:`frame`, whole metres, so that
        the importer's 1 m cells fall alike in neighbouring scenes."""
        r0, r1, c0, c1 = self.window(row, column)
        east = [self.west_m + c * self.pixel_m for c in (c0, c1, c1, c0)]
        north = [self.north_m - r * self.pixel_m for r in (r0, r0, r1, r1)]
        frame = self.frame()
        points = [self.utm(e, n) for e, n in zip(east, north, strict=True)]
        x, y = frame.to_local([p[0] for p in points], [p[1] for p in points])
        return (
            float(math.floor(x.min() - self.pad_m)),
            float(math.floor(y.min() - self.pad_m)),
            float(math.ceil(x.max() + self.pad_m)),
            float(math.ceil(y.max() + self.pad_m)),
        )


def seed_for(*words: int) -> int:
    """A render seed from ``SeedSequence``; the words say which pass and tile. It keeps 53
    bits: a run's provenance refuses larger integers, though the run document takes them."""
    state = np.random.SeedSequence([SEED, *words]).generate_state(1, np.uint64)
    return int(state[0] >> np.uint64(11))


def select(extract: OsmExtract, layout: Layout, row: int, column: int) -> Features:
    """What :func:`~orss.services.osm_scene.builder.select_features` takes, in the common frame."""
    options = BuilderOptions()
    rect, frame = layout.scene_rect(row, column), layout.frame()
    features = features_from_extract(extract, frame, select_m=rect)
    wide = (rect[0] - _MARGIN_M, rect[1] - _MARGIN_M, rect[2] + _MARGIN_M, rect[3] + _MARGIN_M)
    roads, water = _reaching(features_from_extract(extract, frame, select_m=wide), rect, options)
    return dataclasses.replace(features, roads=roads, water_lines=water)


def build_tile(
    extract: OsmExtract,
    layout: Layout,
    row: int,
    column: int,
    *,
    library: AssetLibrary | None,
    terraces: Mapping[Any, Any],
    rows: Mapping[Any, Any],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """The scene document of one tile and what the importer gave up to fit its limits.

    Known fault (WP-2.10s): the trees of a wood across a border differ between its tiles, as
    they are drawn over the ground each scene shows. Houses, roads and ground agree.
    """
    options = BuilderOptions(pixel_m=layout.pixel_m, allow_empty=True)
    built = build_scene(
        select(extract, layout, row, column),
        layout.scene_rect(row, column),
        SEED,
        options,
        library,
        terraces,
        rows,
    )
    return built.document, built.given_up


def sensor_document(
    bands: Sequence[Mapping[str, Any]], view_zenith_deg: float, view_azimuth_deg: float
) -> dict[str, Any]:
    """A sensor of these bands without blur and without coarser native pixels."""
    return {
        "kind": "sensor",
        "schema_version": 0,
        "bands": {"type": "list", "items": list(bands)},
        "camera": {"type": "gsd", "gsd_m": PIXEL_M, "swath_m": PIXEL_M * TILE_PX},
        "platform": {
            "altitude_m": ALTITUDE_M,
            "view_zenith_deg": view_zenith_deg,
            "view_azimuth_deg": view_azimuth_deg,
        },
        "detector": {"bit_depth": 12},
    }


def measured_bands(scene: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The product's responses as ORSS's bands (``stored/utrecht_scene.json``)."""
    out = []
    for band in BANDS:
        entry = scene["bands"][band]
        values = np.clip(np.array(entry["response"], np.float64), 0.0, None)
        wavelength = entry["start_nm"] + np.arange(values.size)
        above = wavelength[values >= values.max() / 2]
        out.append(
            {
                "id": band.lower(),
                "center_nm": float((above[0] + above[-1]) / 2),
                "fwhm_nm": float(above[-1] - above[0]),
                "response": {
                    "wavelength_nm": wavelength.tolist(),
                    "relative_response": values.tolist(),
                },
            }
        )
    return out


def view_and_sun(folder: Path, point_m: tuple[float, float]) -> dict[str, float]:
    """The sun and the view at a point, from the metadata only. The view is the mean over the
    ten judged bands of detector :data:`DETECTOR`."""
    tile = metadata.read_tile(folder / "MTD_TL.xml")
    product = metadata.read_product(folder / "MTD_MSIL1C.xml")
    grid = tile.grids[10]
    at = (point_m[0] - grid.ulx_m, grid.uly_m - point_m[1])
    zenith, azimuth = tile.sun.at(*at)
    views = [tile.view[b][DETECTOR].at(*at) for b in JUDGED]
    azimuths = np.radians([a for _, a in views])
    return {
        "solar_zenith_deg": round(zenith, 3),
        "solar_azimuth_deg": round(azimuth, 3),
        "earth_sun_distance_au": round(product.earth_sun_distance_au, 6),
        "view_zenith_deg": round(float(np.mean([z for z, _ in views])), 3),
        "view_azimuth_deg": round(
            math.degrees(math.atan2(np.sin(azimuths).mean(), np.cos(azimuths).mean())) % 360, 3
        ),
    }


def atmosphere_document(records: Mapping[str, Any]) -> dict[str, Any]:
    """The air of Cabauw, AERONET, 2025-06-12, with ORSS's continental aerosol kind."""
    air = desert.cabauw_air(records)
    return {
        "kind": "atmosphere",
        "schema_version": 0,
        "model": {
            "type": "standard_profile",
            "profile": "midlatitude_summer",
            "aod_measured": [{"wavelength_nm": w, "aod": round(t, 6)} for w, t in air.aod],
            "single_scattering_albedo": SSA,
            "asymmetry_parameter": ASYMMETRY,
            "water_vapour_cm": round(air.water_vapour_cm, 4),
            "ozone_du": round(air.ozone_du, 2),
            "surface_pressure_hpa": round(air.pressure_hpa, 2),
        },
    }


# ------------------------------------------------------------------------- onto the grid


def overlap_weights(
    low: FloatArray, size: float, count: int
) -> list[tuple[NDArray[np.int64], FloatArray]]:
    """For intervals ``[low, low + size]`` (in product pixels, ``size < 1``): the at most two
    pixels of ``0 .. count - 1`` each meets and the length it has in them (0 outside)."""
    first = np.floor(low).astype(np.int64)
    head = np.minimum(first + 1 - low, size)
    out = []
    for index, length in ((first, head), (first + 1, size - head)):
        inside = (index >= 0) & (index < count)
        out.append((np.clip(index, 0, count - 1), np.where(inside, length, 0.0)))
    return out


class Binning:
    """Area weights from the fine pixels of a tilted camera to pixels of the product.

    A fine pixel that lies across a border of two product pixels is shared between them by
    area.

    Args:
        east, north: where the centre of each fine pixel meets the ground, map metres.
        side_m: the side of a fine pixel on the ground, m. Its footprint is taken as a
            square of this side turned as the grid; the true one is sheared by 2 % at most.
        west_m, north_m, pixel_m, rows, columns: the window of product pixels.
    """

    def __init__(
        self,
        east: FloatArray,
        north: FloatArray,
        side_m: float,
        *,
        west_m: float,
        north_m: float,
        pixel_m: float,
        rows: int,
        columns: int,
    ) -> None:
        size = side_m / pixel_m
        across = overlap_weights((east.ravel() - west_m) / pixel_m - size / 2, size, columns)
        down = overlap_weights((north_m - north.ravel()) / pixel_m - size / 2, size, rows)
        self.shape = (rows, columns)
        self.parts = [(r * columns + c, wr * wc) for r, wr in down for c, wc in across]
        self.total = self._sum(np.ones(east.size))
        if not self.total.min() > 0.9:  # 1 up to the shear of the footprints
            raise ValueError("the render does not cover every pixel of the window")

    def _sum(self, values: NDArray[Any], squared: bool = False) -> FloatArray:
        out = np.zeros(self.shape[0] * self.shape[1])
        for index, weight in self.parts:
            w = weight**2 if squared else weight
            out += np.bincount(index, w * values, minlength=out.size)
        return out

    def mean(self, layer: NDArray[Any], *, noise: bool = False) -> FloatArray:
        """The area mean of a layer ``(fine rows, fine columns, ...)``; with ``noise`` it is a
        standard error of independent pixels, which adds in quadrature."""
        flat = layer.reshape(layer.shape[0] * layer.shape[1], -1).astype(np.float64)
        out = np.empty((self.total.size, flat.shape[1]))
        for k in range(flat.shape[1]):
            if noise:
                out[:, k] = np.sqrt(self._sum(flat[:, k] ** 2, squared=True)) / self.total
            else:
                out[:, k] = self._sum(flat[:, k]) / self.total
        return out.reshape(*self.shape, *layer.shape[2:])


def binning(camera: Any, layout: Layout, row: int, column: int) -> Binning:
    """The weights of one tile's render (``camera`` is the run's)."""
    u, v = np.meshgrid(np.arange(camera.columns) + 0.5, np.arange(camera.rows) + 0.5)
    origin, direction = render_camera(camera).rays(u, v)
    ground = origin - direction * (origin[..., 2] / direction[..., 2])[..., None]
    lat, lon = layout.frame().from_local(ground[..., 0], ground[..., 1])
    south = layout.epsg > 32700
    east, north, _, _ = to_utm(lat, lon, zone=layout.epsg % 100, south=south)
    r0, r1, c0, c1 = layout.window(row, column)
    return Binning(
        east,
        north,
        layout.pixel_m / FINE,
        west_m=layout.west_m + c0 * layout.pixel_m,
        north_m=layout.north_m - r0 * layout.pixel_m,
        pixel_m=layout.pixel_m,
        rows=r1 - r0,
        columns=c1 - c0,
    )


# ------------------------------------------------------------------------------- render


def run_document(
    scene: str,
    grid: Mapping[str, Any],
    *,
    spp: int,
    seed: int,
    outputs: Sequence[str],
    noise: bool,
    surroundings: Mapping[str, Any] | None,
) -> dict[str, Any]:
    document: dict[str, Any] = {
        "kind": "run",
        "schema_version": 0,
        "scene": {"path": scene},
        "sensor": {"path": "sensor.yaml"},
        "atmosphere": {"path": "atmosphere.yaml"},
        "acquisition": {"map_grid": dict(grid)},
        "seed": seed,
        "samples_per_pixel": spp,
        "noise_estimate": noise,
        "outputs": list(outputs),
    }
    if surroundings is not None:
        document["surroundings"] = dict(surroundings)
    return document


def render(
    folder: Path,
    name: str,
    document: Mapping[str, Any],
    pack: Any,
    leaves: Any,
    onto: tuple[Layout, int, int] | None,
) -> Arrays:
    """Run one tile (documents already in ``folder``) and return its layers, on the pixels of
    its window of the product if ``onto`` says which (else as rendered); the run's own product
    is removed after it is read."""
    run = folder / f"{name}.run.yaml"
    run.write_text(yaml.safe_dump(dict(document)), "utf-8")
    bundle, used = load_run(run, pack)
    out = folder / f"{name}.out"
    plan = plan_run(bundle, folder, pack=used, leaves=leaves)
    execute_run(plan, out, overwrite=True)
    weights = None if onto is None else binning(plan.camera, *onto)
    found: Arrays = {}
    with read_zarr(out / "product.zarr") as product:
        for key in product:
            values = np.asarray(product[key][...])
            if weights is not None:
                noise = key.startswith("radiance_noise_")
                values = weights.mean(values, noise=noise).astype(np.float32)
            found[key] = values
    found["_materials"] = np.array(json.dumps(list(plan.scene.labels.materials)))
    _remove(out)
    run.unlink()
    return found


def _remove(folder: Path) -> None:
    for path in sorted(folder.rglob("*"), reverse=True):
        path.rmdir() if path.is_dir() else path.unlink()
    folder.rmdir()


def save(path: Path, arrays: Arrays, key: str) -> None:
    """Write a tile atomically; ``key`` names its settings."""
    temporary = path.with_suffix(".part")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, _key=np.array(key), **arrays)
    temporary.replace(path)


def stored(path: Path, key: str) -> Arrays | None:
    """A tile written by :func:`save` with these settings, else ``None``."""
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        if str(data["_key"]) != key:
            return None
        return {name: data[name] for name in data.files if name != "_key"}


def cached(path: Path, key: str, make: Callable[[], Arrays]) -> tuple[Arrays, bool]:
    """The tile at ``path`` if it was stored with ``key``, else made now and stored;
    ``(layers, made now)``. A run killed while making leaves no tile, so it goes on there."""
    if (found := stored(path, key)) is not None:
        return found, False
    arrays = make()
    save(path, arrays, key)
    return arrays, True


def orss_digest() -> str:
    """ORSS's version and a digest of its installed code, Python and compiled core: the version
    alone does not change from commit to commit."""
    digest = hashlib.sha256(orss.__version__.encode())
    for package in (orss, orss_core):
        folder = Path(str(package.__file__)).parent
        for path in sorted(folder.rglob("*")):
            if path.suffix in (".py", ".so", ".pyd", ".yaml", ".json"):
                digest.update(path.relative_to(folder).as_posix().encode() + path.read_bytes())
    return f"{orss.__version__}+{digest.hexdigest()[:16]}"


def settings_key(
    document: Mapping[str, Any], scene_bytes: bytes, others: Sequence[bytes], version: str
) -> str:
    """What a stored tile depends on: the run document, the scene, the files the run names
    (sensor and atmosphere) and ORSS itself."""
    digest = hashlib.sha256(json.dumps([document, FINE, RIM, version], sort_keys=True).encode())
    for part in (scene_bytes, *others):
        digest.update(hashlib.sha256(part).digest())
    return digest.hexdigest()


def the_library() -> AssetLibrary | None:
    """The user's model library without any published model; stops if there is none."""
    library = asset_library(published=False)
    if library is None:
        raise SystemExit("set ORSS_ASSET_LIBRARY: the study's scenes need the model library")
    return library


# --------------------------------------------------------------------------------- join


def join(tiles: Mapping[tuple[int, int], NDArray[Any]], layout: Layout) -> NDArray[Any]:
    """``(rows + 2 m, columns + 2 m, ...)`` of the picture and its margin, from the tiles'
    render grids."""
    margin, side = layout.margin_px, layout.size_px + 2 * layout.margin_px
    first = next(iter(tiles.values()))
    out = np.full((side, side, *first.shape[2:]), np.nan, np.float64)
    for row, column in layout.names():
        r0, r1, c0, c1 = layout.window(row, column)
        out[r0 + margin : r1 + margin, c0 + margin : c1 + margin] = tiles[row, column]
    return out


def sensor_spec(bands: Sequence[Mapping[str, Any]]) -> SensorSpec:
    """The product's bands with the preset's measured blur and native pixel sizes."""
    preset = yaml.safe_load(
        (
            Path(__file__).resolve().parents[2]
            / "src/orss/instrument/spec/presets/sentinel2a_msi.yaml"
        ).read_text("utf-8")
    )
    native = {item["id"]: item.get("native_gsd_m") for item in preset["bands"]["items"]}
    items = []
    for band in bands:
        entry = dict(band)
        if native.get(band["id"]):
            entry["native_gsd_m"] = native[band["id"]]
        items.append(entry)
    document = sensor_document(items, 0.0, 0.0)
    document["optics"] = {"blur": preset["optics"]["blur"]}
    return SensorSpec.model_validate(document)


class Blur:
    """The sensor's blur and coarse pixels, applied once to a joined picture."""

    def __init__(self, sensor: SensorSpec, pixel_m: float = PIXEL_M) -> None:
        self.blur = blur_from_sensor(
            sensor, image_gsd_m=pixel_m, full_gsd_m=pixel_m, altitude_m=ALTITUDE_M
        )
        self.ids = [band.id for band in sensor.band_table()]

    def margin(self, size: int) -> int:
        return self.blur.margin(size, size)

    def apply(self, mosaic: NDArray[Any], size: int, ids: Sequence[str]) -> FloatArray:
        """``mosaic`` is ``(size + 2 margin, size + 2 margin, len(ids))``."""
        return self.blur.apply(mosaic, size, size, [self.ids.index(i) for i in ids])


# ----------------------------------------------------------------------------- numbers


def band_numbers(picture: NDArray[Any]) -> dict[str, dict[str, float]]:
    """Mean, standard deviation and 5th and 95th percentile of each band."""
    out = {}
    for index, band in enumerate(BANDS):
        values = picture[..., index]
        low, high = np.percentile(values, [5, 95])
        out[band] = {
            "mean": float(f"{values.mean():.6g}"),
            "std": float(f"{values.std():.6g}"),
            "p05": float(f"{low:.6g}"),
            "p95": float(f"{high:.6g}"),
        }
    return out


#: land cover of a material name: the first group one of whose words the name holds. Walls count
#: as buildings; the dead leaves under a wood as soil, its green ones as trees
COVERS = (
    ("water", ("water",)),
    ("vehicles", ("car_", "glass", "aluminium", "plastic", "rubber", "fabric")),
    ("trees", ("leaves", "bark")),
    ("grass", ("grass", "turf", "lawn", "meadow", "pasture")),
    ("soil", ("soil", "sand", "earth", "mud", "litter")),
    ("buildings", ("roof", "wall", "metal", "tile", "bitumen", "membrane", "slate")),
    ("paved", ("asphalt", "concrete", "paver", "cobble", "gravel", "aggregate", "paint", "oil")),
)


def cover_of(material: str) -> str:
    low = material.lower()
    for cover, words in COVERS:
        if any(word in low for word in words):
            return cover
    return "other"


def cover_shares(abundance: Mapping[str, float]) -> dict[str, float]:
    """The share of the picture each land cover has, from its materials' mean abundance."""
    out = {name: 0.0 for name, _ in COVERS} | {"other": 0.0}
    for material, share in abundance.items():
        out[cover_of(material)] += share
    return {k: float(f"{v:.5g}") for k, v in out.items()}


# --------------------------------------------------------------------------------- main


def study_layout(margin_px: int) -> Layout:
    return Layout(WEST_M, NORTH_M, EPSG, TILES, TILE_PX, PIXEL_M, margin_px)


class Study:
    """The documents, the extract and the loaded spectra of the real run."""

    def __init__(self, data: Path, out: Path) -> None:
        self.out = out
        (out / "scenes").mkdir(parents=True, exist_ok=True)
        for name in ("first", "main"):
            (out / name).mkdir(exist_ok=True)
        records = desert.read("air.json")
        scene = desert.read("utrecht_scene.json")
        self.bands = measured_bands(scene)
        self.blur = Blur(sensor_spec(self.bands))
        self.layout = study_layout(self.blur.margin(study_layout(0).size_px))
        half = TILES * TILE_PX * PIXEL_M / 2
        self.angles = view_and_sun(data / "utrecht", (WEST_M + half, NORTH_M - half))
        folder = out / "scenes"
        sensor = sensor_document(
            self.bands, self.angles["view_zenith_deg"], self.angles["view_azimuth_deg"]
        )
        (folder / "sensor.yaml").write_text(yaml.safe_dump(sensor), "utf-8")
        (folder / "atmosphere.yaml").write_text(
            yaml.safe_dump(atmosphere_document(records)), "utf-8"
        )
        self.data = data
        self.version = orss_digest()
        self._extract: tuple[OsmExtract, Any, Any] | None = None
        self._spectra: tuple[Any, Any] | None = None

    def extract(self) -> tuple[OsmExtract, Any, Any]:
        if self._extract is None:
            extract = read_osm(self.data / "osm" / "utrecht_20250612.osm")
            self._extract = extract, terraces_of(extract), rows_of(extract)
        return self._extract

    def spectra(self) -> tuple[Any, Any]:
        if self._spectra is None:
            self._spectra = open_materials(None), open_leaves(None)
        return self._spectra

    def scene(self, row: int, column: int) -> Path:
        """The tile's scene file, built if it is not there."""
        path = self.out / "scenes" / f"scene_{row}_{column}.json"
        if path.is_file():
            return path
        extract, terraces, rows = self.extract()
        library = the_library()
        started = time.perf_counter()
        document, given_up = build_tile(
            extract, self.layout, row, column, library=library, terraces=terraces, rows=rows
        )
        document["sun"] = {
            "type": "angles",
            **{
                k: self.angles[k]
                for k in ("solar_zenith_deg", "solar_azimuth_deg", "earth_sun_distance_au")
            },
        }
        if library is not None:
            install_assets(document, library, path.parent, skip_missing=True)
        temporary = path.with_suffix(".part")
        temporary.write_text(json.dumps(document), "utf-8")
        temporary.replace(path)
        say(
            f"built tile {row},{column}: {len(document['objects'])} objects in "
            f"{time.perf_counter() - started:.1f} s; given up: {list(given_up) or 'nothing'}"
        )
        return path

    def tile(self, name: str, row: int, column: int, **options: Any) -> tuple[Arrays, bool]:
        """A tile of the pass ``name``, rendered if not stored; ``(layers, rendered now)``."""
        scene = self.scene(row, column)
        document = run_document(scene.name, self.layout.grid(row, column), **options)
        others = [(scene.parent / f).read_bytes() for f in ("sensor.yaml", "atmosphere.yaml")]
        key = settings_key(document, scene.read_bytes(), others, self.version)
        path = self.out / name / f"tile_{row}_{column}.npz"

        def make() -> Arrays:
            pack, leaves = self.spectra()
            started = time.perf_counter()
            tile = f"{name}_{row}_{column}"
            onto = (self.layout, row, column)
            arrays = render(scene.parent, tile, document, pack, leaves, onto)
            say(f"{name} tile {row},{column}: rendered in {time.perf_counter() - started:.1f} s")
            return arrays

        return cached(path, key, make)

    def picture_part(self, row: int, column: int, values: NDArray[Any]) -> NDArray[Any]:
        """The part of a tile's layer that lies inside the picture (not in the margin)."""
        r0, _, c0, _ = self.layout.window(row, column)
        size = self.layout.tile_px
        top, left = row * size - r0, column * size - c0
        return values[top : top + size, left : left + size]

    # -------- the passes

    def first(self, tiles: Sequence[tuple[int, int]]) -> None:
        """A quick pass; with all tiles done, the surroundings' spectrum is written."""
        for row, column in tiles:
            self.tile(
                "first",
                row,
                column,
                spp=SPP_FIRST // FINE**2,
                seed=seed_for(2),  # the main pass's: it then draws the same spectra
                outputs=("surface_reflectance",),
                noise=False,
                surroundings=None,
            )
        found = sorted((self.out / "first").glob("tile_*.npz"))
        if len(found) < len(self.layout.names()):
            say(f"first pass: {len(found)} of {len(self.layout.names())} tiles")
            return
        total = np.zeros(len(BANDS))
        for path in found:
            row, column = (int(x) for x in path.stem.split("_")[1:])
            with np.load(path) as data:
                part = self.picture_part(row, column, data["surface_reflectance"])
            total += part.astype(np.float64).mean(axis=(0, 1))
        mean = total / len(found)
        order = np.argsort([b["center_nm"] for b in self.bands])
        wavelength = [380.0, *(self.bands[i]["center_nm"] for i in order), 2500.0]
        values = [mean[order[0]], *mean[order], mean[order[-1]]]
        spectrum = {
            "name": "mean surface reflectance of the 36 simulated tiles, first pass",
            "reflectance": {
                "type": "tabulated",
                "wavelength_nm": [round(float(w), 2) for w in wavelength],
                "values": [round(float(v), 5) for v in values],
            },
        }
        (self.out / "surroundings.json").write_text(json.dumps(spectrum), "utf-8")
        say("surroundings: " + json.dumps(dict(zip(BANDS, mean.round(4).tolist(), strict=True))))

    def surroundings(self) -> dict[str, Any]:
        path = self.out / "surroundings.json"
        if not path.is_file():
            raise SystemExit("run the first pass on all tiles before the main one")
        data: dict[str, Any] = json.loads(path.read_text("utf-8"))
        return data

    def main_pass(self, tiles: Sequence[tuple[int, int]]) -> None:
        for row, column in tiles:
            self.tile(
                "main",
                row,
                column,
                spp=SPP_MAIN // FINE**2,
                seed=seed_for(2),
                outputs=("radiance", "toa_reflectance", "surface_reflectance", "abundance"),
                noise=True,
                surroundings=self.surroundings(),
            )

    def probe(self, row: int, column: int) -> None:
        """One tile with the main pass's settings, to measure time and noise: its
        surroundings are its own mean, so it is not one of the picture's tiles."""
        for name, spp in (("first", SPP_FIRST // FINE**2), ("probe", SPP_MAIN // FINE**2)):
            (self.out / name).mkdir(exist_ok=True)
            arrays, _ = self.tile(
                name,
                row,
                column,
                spp=spp,
                seed=seed_for(1 if name == "first" else 3, row, column),
                outputs=("surface_reflectance",)
                if name == "first"
                else ("radiance", "toa_reflectance", "surface_reflectance", "abundance"),
                noise=name == "probe",
                surroundings=None,
            )
        for key in sorted(k for k in arrays if k.startswith("radiance_noise_")):
            nm = int(key.removeprefix("radiance_noise_").removesuffix("nm"))
            relative = arrays[key]  # already a fraction of the radiance
            say(
                f"noise at {nm} nm: median {np.median(relative):.4f}, "
                f"95th percentile {np.percentile(relative, 95):.4f}"
            )
        say("materials: " + str(arrays["_materials"]))

    def join_all(self) -> dict[str, Any]:
        stored_numbers = STORED / RESULT
        if stored_numbers.exists():
            raise SystemExit(f"{RESULT} is stored already; committed numbers are not overwritten")
        loaded = {}
        for row, column in self.layout.names():
            path = self.out / "main" / f"tile_{row}_{column}.npz"
            with np.load(path) as data:
                loaded[row, column] = {k: data[k] for k in data.files}
        ids = [b.lower() for b in BANDS]
        toa = join({k: v["toa_reflectance"] for k, v in loaded.items()}, self.layout)
        picture = self.blur.apply(toa, self.layout.size_px, ids)
        abundance: dict[str, float] = {}
        noise: dict[int, list[float]] = {nm: [] for nm in NOISE_NM}
        for (row, column), layers in loaded.items():
            names = json.loads(str(layers["_materials"]))
            part = self.picture_part(row, column, layers["abundance"])
            for index, material in enumerate(names):
                share = float(part[..., index].astype(np.float64).sum()) / self.layout.size_px**2
                abundance[material] = abundance.get(material, 0.0) + share
            for nm in NOISE_NM:
                (key,) = [k for k in layers if k.startswith(f"radiance_noise_{nm}")] or [None]
                if key is None:
                    continue
                # a fraction of the radiance already (the fine pixels' combined in quadrature)
                noise[nm].append(float(np.median(self.picture_part(row, column, layers[key]))))
        np.savez_compressed(
            self.out / "synthetic_utrecht.npz",
            toa_reflectance=picture.astype(np.float32),
            bands=np.array(BANDS),
            credit=np.array(CREDIT),
        )
        write_pictures(picture, self.out)
        result = {
            "credit": CREDIT + " (ODbL 1.0); contains modified Copernicus Sentinel metadata 2025",
            "grid": {
                "epsg": EPSG,
                "west_m": WEST_M,
                "north_m": NORTH_M,
                "pixel_m": PIXEL_M,
                "size_px": self.layout.size_px,
            },
            "angles": self.angles,
            "surroundings": self.surroundings()["reflectance"],
            "scene_seed": SEED,
            "samples_per_pixel": SPP_MAIN,
            "fine_pixels_per_pixel": FINE**2,
            # one for all tiles: ORSS draws each material's spectrum from the run's seed
            "render_seed": seed_for(2),
            "orss": self.version,
            "published_models": False,
            "noise_median_relative_before_blur": {
                str(k): float(f"{np.median(v):.3g}") for k, v in noise.items() if v
            },
            "toa_reflectance": band_numbers(picture),
            "land_cover_share": cover_shares(abundance),
            "material_share": {k: float(f"{v:.4g}") for k, v in sorted(abundance.items())},
        }
        text = json.dumps(result, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
        stored_numbers.write_text(text, "utf-8")
        return result


def write_pictures(picture: NDArray[Any], out: Path) -> None:
    """True colour (B04, B03, B02) and near-infrared (B08, B04, B03) PNGs, 3 x enlarged, with the
    map's credit beneath. The stretch is each picture's own 98th percentile and is linear."""
    from PIL import Image, ImageDraw, ImageFont

    for name, bands in (
        ("true_colour", ("B04", "B03", "B02")),
        ("near_infrared", ("B08", "B04", "B03")),
    ):
        rgb = picture[..., [BANDS.index(b) for b in bands]]
        scaled = np.clip(rgb / np.percentile(rgb, 98), 0, 1) ** (1 / 2.2)
        image = Image.fromarray((scaled * 255).astype(np.uint8))
        image = image.resize((image.width * 3, image.height * 3), Image.Resampling.NEAREST)
        canvas = Image.new("RGB", (image.width, image.height + 24), "black")
        canvas.paste(image, (0, 0))
        ImageDraw.Draw(canvas).text(
            (6, image.height + 4), f"Simulated, not a satellite image. {CREDIT}",
            fill="white", font=ImageFont.load_default(size=14),
        )  # fmt: skip
        canvas.save(out / f"synthetic_utrecht_{name}.png")


def say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def main(arguments: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=desert.derived_dir().parent)
    parser.add_argument("--tiles", help="row,column;row,column (default: all)")
    parser.add_argument("step", choices=("build", "probe", "first", "main", "join"))
    options = parser.parse_args(arguments)
    from orss.services.find_data import find_data

    found = find_data()
    if found is not None:
        for _, _, finding in found.named():
            if finding.path is not None:
                os.environ.setdefault(finding.variable, str(finding.path))
    study = Study(options.data, options.out)
    tiles = study.layout.names()
    if options.tiles:
        tiles = [(int(r), int(c)) for r, c in (t.split(",") for t in options.tiles.split(";"))]
    say(f"{CREDIT}. margin {study.layout.margin_px} px, angles {study.angles}")
    started = time.perf_counter()
    if options.step == "build":
        for row, column in tiles:
            study.scene(row, column)
    elif options.step == "probe":
        for row, column in tiles:
            study.probe(row, column)
    elif options.step == "first":
        study.first(tiles)
    elif options.step == "main":
        study.main_pass(tiles)
    else:
        say(json.dumps(study.join_all()["toa_reflectance"]))
    say(f"done in {time.perf_counter() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
