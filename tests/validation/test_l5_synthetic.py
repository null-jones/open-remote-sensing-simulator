"""WP-2.16c: the tiles of the synthetic Utrecht, on made-up scenes.

Only constant reflectances and a made-up map are used; no data of the study. The oracle for
where a thing lies is pyproj (PROJ), which shares no code with ``orss.geo``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
import pytest
import yaml
from numpy.typing import NDArray
from validation.l5 import synthetic as s

from orss.instrument.spec.models import SensorSpec
from orss.osm import parse_osm
from orss.services.osm_scene.buildings import rows_of, terraces_of

LONLAT = "EPSG:4326"
#: 1.2 degrees of grid rotation here, as at Utrecht (1.7)
WEST, NORTH = 620000.0, 5800000.0
BANDS = [
    {"id": "b02", "center_nm": 490.0, "fwhm_nm": 60.0},
    {"id": "b04", "center_nm": 665.0, "fwhm_nm": 30.0},
    {"id": "b05", "center_nm": 705.0, "fwhm_nm": 15.0},
]
IDS = [b["id"] for b in BANDS]
NATIVE = {"b05": 20}
#: the view of the real run
ZENITH, AZIMUTH = 10.0, 111.0
#: relative standard error below which a difference is taken as rounding or a rare event,
#: so that a pixel whose renders happen to agree cannot give a large z
SE_FLOOR = 2e-4
FloatArray = NDArray[np.float64]


@pytest.fixture(autouse=True)
def _no_gas_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """The renders are the same with or without a gas table on the machine."""
    monkeypatch.setenv("ORSS_GAS_TABLE", "")


def layout(tiles: int, tile_px: int, margin: int) -> s.Layout:
    return s.Layout(WEST, NORTH, s.EPSG, tiles, tile_px, 10.0, margin, pad_m=30.0)


def blur() -> s.Blur:
    items = [dict(b, native_gsd_m=NATIVE[b["id"]]) if b["id"] in NATIVE else b for b in BANDS]
    document = s.sensor_document(items, 0.0, 0.0)
    document["optics"] = {
        "blur": {"type": "mtf_at_nyquist", "across_track": 0.3, "along_track": 0.3}
    }
    return s.Blur(SensorSpec.model_validate(document))


def scene_document(objects: Mapping[str, Any], origin: tuple[float, float]) -> dict[str, Any]:
    document: dict[str, Any] = {
        "kind": "scene",
        "schema_version": 0,
        "origin": {"latitude_deg": origin[0], "longitude_deg": origin[1]},
        "sun": {"type": "angles", "solar_zenith_deg": 45.0, "solar_azimuth_deg": 150.0},
        "ground": {"material": "grey"},
        "materials": {"grey": {"reflectance": 0.15}, "white": {"reflectance": 0.8}},
    }
    if objects:
        document["objects"] = dict(objects)
    return document


def box(x: float, y: float, side: float, height: float, number: int) -> dict[str, Any]:
    return {
        "geometry": {"type": "box", "size_m": [side, side, height]},
        "transform": {"translation_m": [x, y, height / 2]},
        "material": "white",
        "semantic_class": "building",
        "instance_id": number,
    }


def folder_for(
    path: Path,
    scene: Mapping[str, Any],
    atmosphere: Mapping[str, Any],
    zenith_deg: float = ZENITH,
) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "scene.json").write_text(json.dumps(scene))
    sensor = s.sensor_document(BANDS, zenith_deg, AZIMUTH)
    (path / "sensor.yaml").write_text(yaml.safe_dump(sensor))
    (path / "atmosphere.yaml").write_text(yaml.safe_dump(dict(atmosphere)))
    return path


NONE = {"kind": "atmosphere", "schema_version": 0, "model": {"type": "none"}}
SKY = {
    "kind": "atmosphere",
    "schema_version": 0,
    "model": {"type": "standard_profile", "profile": "midlatitude_summer"},
}


def render_tiles(
    folder: Path,
    grid: s.Layout,
    *,
    spp: int,
    seed: int,
    surroundings: Mapping[str, Any] | None = None,
    around: Mapping[tuple[int, int], Mapping[str, Any]] | None = None,
) -> FloatArray:
    """The joined picture and margin of a made-up scene, each tile with its own seed. ``spp``
    is per pixel of the finer render grid."""
    tiles = {}
    for row, column in grid.names():
        document = s.run_document(
            "scene.json",
            grid.grid(row, column),
            spp=spp,
            seed=s.seed_for(seed, grid.tiles, row, column),
            outputs=("toa_reflectance",),
            noise=False,
            surroundings=(around or {}).get((row, column), surroundings),
        )
        found = s.render(folder, f"t{row}{column}", document, None, None, (grid, row, column))
        tiles[row, column] = found["toa_reflectance"].astype(np.float64)
    return s.join(tiles, grid)


def pixel_of(easting: float, northing: float) -> tuple[float, float]:
    """``(row, column)`` in picture pixels, a pixel's centre at .5."""
    return (NORTH - northing) / 10.0, (easting - WEST) / 10.0


def local_of(origin: tuple[float, float], easting: float, northing: float) -> tuple[float, float]:
    lat_lon = pyproj.Transformer.from_crs("EPSG:32631", LONLAT, always_xy=True)
    lon, lat = lat_lon.transform(easting, northing)
    crs = pyproj.CRS(
        f"+proj=tmerc +lat_0={origin[0]} +lon_0={origin[1]} +k=1 +x_0=0 +y_0=0 "
        "+datum=WGS84 +units=m"
    )
    x, y = pyproj.Transformer.from_crs(LONLAT, crs, always_xy=True).transform(lon, lat)
    return float(x), float(y)


# ------------------------------------------------------------------- placing on the grid


def test_wp216c_corner_markers_land_within_a_tenth_of_a_pixel(tmp_path: Path) -> None:
    """Markers near the corners of a picture of 2 x 2 tiles of the real size, and one where
    the four meet, rendered at the real tilted view, joined and blurred: each is where pyproj
    says, within 0.1 pixel. (``map_grid`` alone is out by 0.23 pixel at a tile's corner.)"""
    optics = blur()
    grid = layout(2, 42, optics.margin(84))
    frame = grid.frame()
    origin = (frame.origin_latitude_deg, frame.origin_longitude_deg)
    places = {
        "nw": (WEST + 45.0, NORTH - 35.0),
        "ne": (WEST + 795.0, NORTH - 47.0),
        "sw": (WEST + 53.0, NORTH - 793.0),
        "se": (WEST + 787.0, NORTH - 781.0),
        "middle": (WEST + 423.0, NORTH - 418.0),
    }
    objects = {
        name: box(*local_of(origin, e, n), 24.0, 0.02, i + 1)
        for i, (name, (e, n)) in enumerate(places.items())
    }
    folder = folder_for(tmp_path, scene_document(objects, origin), NONE)
    mosaic = render_tiles(folder, grid, spp=28, seed=1)
    picture = optics.apply(mosaic, grid.size_px, IDS)[..., 0]
    background = float(np.median(picture))
    for name, (east, north) in places.items():
        row, column = pixel_of(east, north)
        r0, c0 = int(row) - 5, int(column) - 5
        window = picture[max(r0, 0) : r0 + 11, max(c0, 0) : c0 + 11] - background
        window = np.where(window > 0.01 * window.max(), window, 0.0)
        assert window.max() > 0.2, name
        weights = np.indices(window.shape) + 0.5
        found = (weights * window).sum(axis=(1, 2)) / window.sum()
        found += np.array([max(r0, 0), max(c0, 0)])
        assert found == pytest.approx([row, column], abs=0.1), name


def test_wp216c_layout_covers_picture_and_margin_once() -> None:
    grid = s.study_layout(7)
    assert grid.size_px == 252
    seen = np.zeros((266, 266), np.int8)
    for row, column in grid.names():
        r0, r1, c0, c1 = grid.window(row, column)
        seen[r0 + 7 : r1 + 7, c0 + 7 : c1 + 7] += 1
    assert (seen == 1).all()
    x0, y0, x1, y1 = grid.scene_rect(2, 3)
    # 420 m turned by 1.7 degrees is 432 m; 30 m beyond on each side gives 493 m
    assert 480.0 <= x1 - x0 <= 500.0
    assert 480.0 <= y1 - y0 <= 500.0
    assert all(v == int(v) for v in (x0, y0, x1, y1))


# ------------------------------------------------------------------------------ one scene


def made_up_extract(origin: tuple[float, float]) -> bytes:
    """A wood and a house across the middle of the picture, where the four tiles meet."""
    lat_lon = pyproj.Transformer.from_crs("EPSG:32631", LONLAT, always_xy=True)
    nodes: list[str] = []
    ways: list[str] = []

    def way(number: int, ring: list[tuple[float, float]], tags: str) -> None:
        refs = []
        for k, (east, north) in enumerate(ring):
            lon, lat = lat_lon.transform(east, north)
            ref = number * 100 + k
            nodes.append(f'<node id="{ref}" lat="{lat:.8f}" lon="{lon:.8f}"/>')
            refs.append(ref)
        listed = "".join(f'<nd ref="{r}"/>' for r in [*refs, refs[0]])
        ways.append(f'<way id="{number}">{listed}{tags}</way>')

    def rect(e0: float, n0: float, e1: float, n1: float) -> list[tuple[float, float]]:
        return [(e0, n0), (e1, n0), (e1, n1), (e0, n1)]

    # middle of a picture of 2 x 2 tiles of 16 pixels
    mid_e, mid_n = WEST + 160.0, NORTH - 160.0
    way(1, rect(mid_e - 60, mid_n - 20, mid_e + 60, mid_n + 70),
        '<tag k="natural" v="wood"/>')  # fmt: skip
    way(2, rect(mid_e - 12, mid_n - 60, mid_e + 12, mid_n - 40),
        '<tag k="building" v="yes"/>')  # fmt: skip
    text = f'<?xml version="1.0"?><osm version="0.6">{"".join(nodes)}{"".join(ways)}</osm>'
    return text.encode()


@pytest.mark.parametrize(
    "what",
    [
        "houses",
        pytest.param(
            "trees",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="since WP-2.10p the trees of a wood are drawn over the ground a scene "
                "shows, so two tiles draw different ones; to be mended by WP-2.10s",
            ),
        ),
    ],
)
def test_wp216c_neighbouring_tiles_build_the_same_things(what: str) -> None:
    """What two tiles both hold (a wood and a house across their border) is the same in both
    and in one large scene: one frame for all."""
    four = layout(2, 16, 0)
    one = layout(1, 32, 0)
    frame = four.frame()
    assert frame.origin_latitude_deg == pytest.approx(one.frame().origin_latitude_deg, abs=1e-12)
    extract = parse_osm(made_up_extract((0.0, 0.0)))
    terraces, rows = terraces_of(extract), rows_of(extract)

    def objects(grid: s.Layout, row: int, column: int) -> dict[str, Any]:
        document, given_up = s.build_tile(
            extract, grid, row, column, library=None, terraces=terraces, rows=rows
        )
        assert not given_up
        return {
            name: (entry["geometry"], entry.get("transform"))
            for name, entry in document["objects"].items()
            if name.startswith("building") == (what == "houses")
        }

    whole = objects(one, 0, 0)
    if not any(name.startswith(("building_w2", "wood_")) for name in whole):
        pytest.fail("neither the house nor the wood was built")  # not the known fault
    tiles = [objects(four, i, j) for i, j in four.names()]
    seen: set[str] = set()
    for tile in tiles:
        for name, made in tile.items():
            assert made == whole[name], name
            seen.add(name)
    assert seen == set(whole)


# ------------------------------------------------------------------------------- the seams


def border_z(tiled: FloatArray, large: FloatArray, border: int) -> FloatArray:
    """z of how the step across a border differs between the tiled and the large picture,
    per band and pixel along the border, from independent renders (axis 0)."""
    out = []
    for axis in (0, 1):

        def step(x: FloatArray, axis: int = axis) -> FloatArray:
            moved = np.moveaxis(x, axis + 1, 1)
            return np.asarray(moved[:, border] - moved[:, border - 1])

        a, b = step(tiled), step(large)
        se = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
        floor = SE_FLOOR * large.mean(axis=(0, 1, 2))
        out.append((a.mean(0) - b.mean(0)) / np.maximum(se, floor))
    return np.stack(out)


def renders(
    tmp_path: Path, objects: Mapping[str, Any], tiles: int, tile_px: int, count: int
) -> FloatArray:
    grid = layout(tiles, tile_px, 0)
    frame = grid.frame()
    origin = (frame.origin_latitude_deg, frame.origin_longitude_deg)
    folder = folder_for(tmp_path / f"{tiles}", scene_document(objects, origin), SKY)
    given = {"reflectance": {"type": "constant", "value": 0.2}}
    return np.stack(
        [render_tiles(folder, grid, spp=4, seed=10 + k, surroundings=given) for k in range(count)]
    )


CROSSING = {"tall": box(3.0, -2.0, 45.0, 40.0, 1)}


@pytest.mark.slow
@pytest.mark.parametrize("name", ["uniform", "crossing"])
def test_wp216c_no_seam_above_the_noise(tmp_path: Path, name: str) -> None:
    """A uniform scene, and one with a tall box across both borders: the step from one side of
    a tile border to the other is that of one large render, |z| < 5."""
    objects = CROSSING if name == "crossing" else {}
    tiled = renders(tmp_path, objects, 2, 16, 6)
    large = renders(tmp_path, objects, 1, 32, 6)
    z = border_z(tiled, large, 16)
    assert np.abs(z).max() < 5.0
    if name == "crossing":
        # the box is at the border: the test has something to see there
        assert np.ptp(large.mean(0)[12:20, 16, 1]) > 0.05


@pytest.mark.slow
def test_wp216c_the_seam_test_sees_a_seam(tmp_path: Path) -> None:
    """One tile with other surroundings than its neighbours is found."""
    grid = layout(2, 16, 0)
    frame = grid.frame()
    origin = (frame.origin_latitude_deg, frame.origin_longitude_deg)
    folder = folder_for(tmp_path, scene_document({}, origin), SKY)
    given = {"reflectance": {"type": "constant", "value": 0.2}}
    other = {(0, 1): {"reflectance": {"type": "constant", "value": 0.6}}}
    tiled = np.stack(
        [
            render_tiles(folder, grid, spp=4, seed=20 + k, surroundings=given, around=other)
            for k in range(3)
        ]
    )
    large = renders(tmp_path / "large", {}, 1, 32, 3)
    assert np.abs(border_z(tiled, large, 16)).max() > 5.0


@pytest.mark.slow
def test_wp216c_joined_and_blurred_is_one_large_image(tmp_path: Path) -> None:
    """2 x 2 tiles joined, then blurred, against one render of the whole, blurred: every
    pixel within |z| < 5 of independent renders, and the mean within 0.2 %.

    At nadir, where the finer grids of both fall on the same ground. On the tilted view they
    lie up to 1 m apart, and a pixel on a sharp edge differs by a few per cent of the edge's
    step whichever tile it is in (the seams are tested on the tilted view above). Sixteen
    renders each: with fewer, the largest of 3000 values of z, each against its own estimate
    of the error, passes 5 by chance."""
    optics = blur()
    margin = optics.margin(32)
    frame = layout(2, 16, margin).frame()
    origin = (frame.origin_latitude_deg, frame.origin_longitude_deg)
    given = {"reflectance": {"type": "constant", "value": 0.2}}
    results = []
    for tiles, tile_px in ((2, 16), (1, 32)):
        grid = layout(tiles, tile_px, margin)
        scene = scene_document(CROSSING, origin)
        folder = folder_for(tmp_path / f"{tiles}", scene, SKY, zenith_deg=0.0)
        results.append(
            np.stack(
                [
                    optics.apply(
                        render_tiles(folder, grid, spp=4, seed=30 + k, surroundings=given),
                        32,
                        IDS,
                    )
                    for k in range(16)
                ]
            )
        )
    tiled, large = results
    se = np.sqrt(tiled.var(0, ddof=1) / 16 + large.var(0, ddof=1) / 16)
    floor = SE_FLOOR * large.mean(axis=(0, 1, 2))
    z = (tiled.mean(0) - large.mean(0)) / np.maximum(se, floor)
    assert np.abs(z).max() < 5.0
    assert tiled.mean() == pytest.approx(large.mean(), rel=2e-3, abs=0)


# ----------------------------------------------------------------- the finer grid, binned


def test_wp216c_binning_shares_a_fine_pixel_by_area_and_keeps_a_uniform_mean() -> None:
    """Fine pixels of a third of a pixel, shifted so that some lie across borders: a uniform
    layer stays exactly uniform, and a bright fine pixel across a border is shared by area."""
    shift_m = 1.0
    x = -10.0 / 3 + 10.0 / 3 * (np.arange(12) + 0.5) + shift_m
    east, north = np.meshgrid(x, -x + 2 * shift_m)
    weights = s.Binning(
        east, north, 10.0 / 3, west_m=0.0, north_m=0.0, pixel_m=10.0, rows=3, columns=3
    )
    assert weights.mean(np.full((12, 12, 2), 0.3)) == pytest.approx(
        np.full((3, 3, 2), 0.3), rel=1e-12, abs=0
    )
    bright = np.zeros((12, 12))
    bright[2, 3] = 1.0
    found = weights.mean(bright) * weights.total.reshape(3, 3)
    # column 3 reaches from 7.67 to 11.0 m: 7/10 of it in the first pixel, 3/10 in the next
    assert x[3] - 10 / 6 == pytest.approx(23 / 3)
    across = np.array([7 / 3, 1.0]) / 10.0
    down = found.sum(axis=1) / found.sum()
    assert found.sum(axis=0)[:2] / found.sum() == pytest.approx(across / across.sum())
    assert down.sum() == pytest.approx(1.0)
    assert found.sum() == pytest.approx((1 / 3) ** 2)


@pytest.mark.slow
def test_wp216c_binned_fine_render_is_the_direct_render_at_nadir(tmp_path: Path) -> None:
    """At nadir ``map_grid`` is exact, so rendering 3 x finer and binning must give what a
    direct render on the product's pixels gives: |z| < 5, and the mean within 0.2 %."""
    grid = layout(1, 24, 0)
    frame = grid.frame()
    origin = (frame.origin_latitude_deg, frame.origin_longitude_deg)
    folder = folder_for(tmp_path, scene_document(CROSSING, origin), SKY, zenith_deg=0.0)
    given = {"reflectance": {"type": "constant", "value": 0.2}}
    r0, r1, c0, c1 = grid.window(0, 0)
    direct_grid = {
        "crs": "EPSG:32631",
        "upper_left_easting_m": WEST,
        "upper_left_northing_m": NORTH,
        "pixel_size_m": 10.0,
        "columns": c1 - c0,
        "rows": r1 - r0,
    }
    direct, binned = [], []
    for k in range(12):
        document = s.run_document(
            "scene.json",
            direct_grid,
            spp=72,
            seed=s.seed_for(40, k),
            outputs=("toa_reflectance",),
            noise=False,
            surroundings=given,
        )
        direct.append(s.render(folder, "direct", document, None, None, None)["toa_reflectance"])
        binned.append(render_tiles(folder, grid, spp=8, seed=50 + k, surroundings=given))
    a, b = np.stack(binned), np.stack(direct).astype(np.float64)
    se = np.sqrt(a.var(0, ddof=1) / 12 + b.var(0, ddof=1) / 12)
    z = (a.mean(0) - b.mean(0)) / np.maximum(se, SE_FLOOR * b.mean(axis=(0, 1, 2)))
    assert np.abs(z).max() < 5.0
    assert a.mean() == pytest.approx(b.mean(), rel=2e-3, abs=0)


# ------------------------------------------------------------------ resuming and numbers


def test_wp216c_a_killed_run_goes_on_tile_by_tile(tmp_path: Path) -> None:
    calls: list[str] = []

    def make() -> s.Arrays:
        calls.append("made")
        return {"a": np.arange(3.0)}

    path = tmp_path / "tile.npz"
    (tmp_path / "tile.part").write_bytes(b"half a tile of a killed run")
    first, made = s.cached(path, "k", make)
    again, remade = s.cached(path, "k", make)
    assert (made, remade, len(calls)) == (True, False, 1)
    assert again["a"] == pytest.approx(first["a"])
    assert s.cached(path, "other settings", make)[1]


def test_wp216c_a_tile_is_made_again_for_another_sensor_air_or_orss() -> None:
    def key(sensor: bytes = b"s", air: bytes = b"a", version: str = "1") -> str:
        return s.settings_key({"seed": 1}, b"scene", [sensor, air], version)

    assert key() == key()
    assert len({key(), key(sensor=b"t"), key(air=b"b"), key(version="2")}) == 4
    assert s.orss_digest() == s.orss_digest()


def test_wp216c_the_program_stops_without_the_model_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ORSS_ASSET_LIBRARY", raising=False)
    monkeypatch.setenv("ORSS_PUBLISHED_MODELS", "on")  # published models are never taken
    with pytest.raises(SystemExit, match="ORSS_ASSET_LIBRARY"):
        s.the_library()


@pytest.mark.slow
@pytest.mark.external
def test_wp216c_the_whole_run_on_a_made_up_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every step of the program on a made-up map, 2 x 2 tiles of 8 pixels: the surroundings
    come from the first pass, the pictures and numbers are written, and a second run renders
    nothing again. External: the map's materials are spectra of the OpenSpecLib release."""
    data, out = tmp_path / "data", tmp_path / "out"
    (data / "osm").mkdir(parents=True)
    (data / "osm" / "utrecht_20250612.osm").write_bytes(made_up_extract((0.0, 0.0)))
    angles = {
        "solar_zenith_deg": 31.0,
        "solar_azimuth_deg": 156.0,
        "earth_sun_distance_au": 1.015,
        "view_zenith_deg": ZENITH,
        "view_azimuth_deg": AZIMUTH,
    }
    monkeypatch.setattr(s, "the_library", lambda: None)  # a made-up map needs no models
    # the tests' conftest says "no release"; this one is to find it, and ``main`` sets variables
    monkeypatch.setattr(os, "environ", dict(os.environ))
    del os.environ["ORSS_OPENSPECLIB_DIR"], os.environ["ORSS_MATERIAL_PACK"]
    monkeypatch.setattr(s, "view_and_sun", lambda folder, point_m: angles)
    monkeypatch.setattr(s, "study_layout", lambda margin: layout(2, 8, margin))
    monkeypatch.setattr(s, "STORED", tmp_path)
    monkeypatch.setattr(s, "SPP_FIRST", 9)
    monkeypatch.setattr(s, "SPP_MAIN", 144)  # 16 per fine pixel: enough for a noise estimate
    common = ["--out", str(out), "--data", str(data)]
    with pytest.raises(SystemExit, match="first pass"):
        s.main([*common, "main"])
    for step in ("build", "first", "main", "join"):
        assert s.main([*common, step]) == 0
    assert s.main([*common, "--tiles", "0,0", "probe"]) == 0
    found = json.loads((tmp_path / s.RESULT).read_text("utf-8"))
    assert found["credit"].startswith(s.CREDIT)
    assert set(found["toa_reflectance"]) == set(s.BANDS)
    assert sum(found["land_cover_share"].values()) == pytest.approx(1.0, abs=0.02)
    assert found["land_cover_share"]["trees"] > 0.0
    assert set(found["noise_median_relative_before_blur"]) == {"560", "840"}
    assert np.load(out / "synthetic_utrecht.npz")["toa_reflectance"].shape == (16, 16, len(s.BANDS))
    assert (out / "synthetic_utrecht_true_colour.png").is_file()
    # the noise is stored as ORSS gives it, a fraction of the radiance, not divided again
    layers = []
    for row, column in layout(2, 8, 0).names():
        with np.load(out / "main" / f"tile_{row}_{column}.npz") as tile:
            layers.append(float(np.median(tile["radiance_noise_560nm"])))
    noise = found["noise_median_relative_before_blur"]["560"]
    assert noise == pytest.approx(np.median(layers), rel=0.5, abs=0)
    with pytest.raises(SystemExit, match="not overwritten"):
        s.main([*common, "join"])
    capsys.readouterr()
    assert s.main([*common, "main"]) == 0
    assert "rendered" not in capsys.readouterr().out


@pytest.mark.slow
@pytest.mark.external
def test_wp216c_grass_is_the_same_grass_in_every_tile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A map of one meadow, two tiles rendered by the program itself: their mean reflectance
    agrees to 1 %. ORSS draws a material's spectrum from the run's seed, so tiles with seeds of
    their own each had their own grass, in square blocks. External: needs the release."""
    data, out = tmp_path / "data", tmp_path / "out"
    (data / "osm").mkdir(parents=True)
    west, north = WEST - 100.0, NORTH + 100.0
    east, south = WEST + 260.0, NORTH - 180.0
    corners = [(west, south), (east, south), (east, north), (west, north)]
    nodes = "".join(
        f'<node id="{i + 1}" lat="{lat:.8f}" lon="{lon:.8f}"/>'
        for i, (lon, lat) in enumerate(
            pyproj.Transformer.from_crs("EPSG:32631", LONLAT, always_xy=True).transform(*c)
            for c in corners
        )
    )
    refs = "".join(f'<nd ref="{i}"/>' for i in (1, 2, 3, 4, 1))
    (data / "osm" / "utrecht_20250612.osm").write_text(
        f'<?xml version="1.0"?><osm version="0.6">{nodes}'
        f'<way id="1">{refs}<tag k="landuse" v="grass"/></way></osm>',
        "utf-8",
    )
    angles = {
        "solar_zenith_deg": 31.0,
        "solar_azimuth_deg": 156.0,
        "earth_sun_distance_au": 1.015,
        "view_zenith_deg": ZENITH,
        "view_azimuth_deg": AZIMUTH,
    }
    monkeypatch.setattr(s, "the_library", lambda: None)  # a made-up map needs no models
    monkeypatch.setattr(os, "environ", dict(os.environ))
    del os.environ["ORSS_OPENSPECLIB_DIR"], os.environ["ORSS_MATERIAL_PACK"]
    monkeypatch.setattr(s, "view_and_sun", lambda folder, point_m: angles)
    monkeypatch.setattr(s, "study_layout", lambda margin: layout(2, 8, margin))
    monkeypatch.setattr(s, "SPP_FIRST", 72)
    common = ["--out", str(out), "--data", str(data), "--tiles", "0,0;0,1"]
    assert s.main([*common, "first"]) == 0
    means = []
    for column in (0, 1):
        with np.load(out / "first" / f"tile_0_{column}.npz") as found:
            means.append(found["surface_reflectance"].mean(axis=(0, 1)))
    assert means[1] == pytest.approx(means[0], rel=0.01, abs=0)


def test_wp216c_numbers_of_a_made_up_picture() -> None:
    picture = np.zeros((10, 10, len(s.BANDS)))
    picture[5:] = 1.0
    found = s.band_numbers(picture)["B04"]
    assert found == {"mean": 0.5, "std": 0.5, "p05": 0.0, "p95": 1.0}
    shares = s.cover_shares(
        {"asphalt": 0.2, "plant_leaves": 0.3, "illustrative_water": 0.1, "odd": 0.4}
    )
    assert (shares["paved"], shares["trees"], shares["water"], shares["other"]) == (
        0.2, 0.3, 0.1, 0.4,
    )  # fmt: skip


@pytest.mark.parametrize("name", ["utrecht_synthetic.json", s.RESULT])
def test_wp216c_the_committed_numbers_of_utrecht(name: str) -> None:
    """The synthetic images' numbers and the statement of choices are committed with them."""
    result = json.loads((s.STORED / name).read_text("utf-8"))
    assert s.CREDIT in result["credit"]
    assert set(result["toa_reflectance"]) == set(s.BANDS)
    for values in result["toa_reflectance"].values():
        assert set(values) == {"mean", "std", "p05", "p95"}
        assert 0.0 <= values["p05"] <= values["mean"] <= values["p95"] < 1.0
    assert sum(result["land_cover_share"].values()) == pytest.approx(1.0, abs=0.02)
    assert result["render_seed"] == s.seed_for(2)
    assert "© OpenStreetMap" in (s.STORED / "utrecht_choices.md").read_text("utf-8")
