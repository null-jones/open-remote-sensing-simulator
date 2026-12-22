"""The reader and the terrain surface on the two most used free DEMs, read in place.

The files are not in the repository (``data/dem/SOURCES.md`` gives where they come from, their
terms and checksums). Set ``ORSS_DEM_DIR`` if they are not in ``data/dem``. Summit heights
are the published ones: Grays Peak 4352 m (14,278 ft), Sgurr Dearg 986 m.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from orss.errors import ElevationFileError
from orss.geo import (
    ElevationGrid,
    LocalFrame,
    TerrainSurface,
    build_terrain,
    geographic_box,
    read_elevation,
)

pytestmark = pytest.mark.external

DEM_DIR = Path(os.environ.get("ORSS_DEM_DIR", Path(__file__).parents[2] / "data" / "dem"))
SKYE = (
    DEM_DIR / "copernicus_glo30_n57_w007" / "Copernicus_DSM_COG_10_N57_00_W007_00_DEM.tif",
    "4466605da43668147d88624d0362c10fc08e0951f6c9ce1752fdd911ec8f0257",
    (57.2, -6.2),
    "EGM2008",
)
GRAYS = (
    DEM_DIR / "usgs_3dep_n40w106" / "USGS_1_n40w106.tif",
    "cdc09ccee50f0f4f2c7d69e044f4dc91c667d6563a53bb39462cc3c276e2755f",
    (39.64, -105.82),
    "NAVD88",
)
SITES = {"cuillin": SKYE, "grays-peak": GRAYS}


def load(site: str) -> tuple[ElevationGrid, LocalFrame, TerrainSurface]:
    """A 5 km square about the site."""
    path, digest, (latitude, longitude), datum = SITES[site]
    if not path.exists():
        pytest.skip(f"{path.name} is not in {DEM_DIR}")
    frame = LocalFrame(latitude, longitude)
    grid = read_elevation(
        path,
        crop=geographic_box(frame, -2600, -2600, 2600, 2600),
        expected_sha256=digest,
        elevation_unit="m",
        vertical_datum=datum,
    )
    return grid, frame, build_terrain(grid, frame, extent_m=(-2500, -2500, 2500, 2500))


@pytest.mark.parametrize("site", SITES)
def test_the_mesh_passes_through_the_posts_of_the_file(site: str) -> None:
    grid, frame, surface = load(site)
    latitude, longitude = grid.latitude_longitude()
    x, y = frame.to_local(latitude, longitude)
    rows, cols = np.nonzero((np.abs(x) < 2450) & (np.abs(y) < 2450))
    pick = np.random.default_rng(1).choice(rows.size, 2000, replace=False)
    r, c = rows[pick], cols[pick]
    heights = surface.height(x[r, c], y[r, c]) + surface.reference_m
    np.testing.assert_allclose(heights, grid.elevation_m[r, c], rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    ("site", "summit", "height_m", "tolerance_m"),
    [
        # a 30 m surface model rounds off a sharp rock summit
        ("cuillin", (57.2134, -6.2361), 986.0, 45.0),
        ("grays-peak", (39.6339, -105.8176), 4352.0, 12.0),
    ],
)
def test_summits_are_where_they_should_be(
    site: str, summit: tuple[float, float], height_m: float, tolerance_m: float
) -> None:
    """The highest ground within 150 m of a published summit."""
    _, frame, surface = load(site)
    x, y = frame.to_local(*summit)
    dx, dy = np.meshgrid(np.arange(-150, 151, 5.0), np.arange(-150, 151, 5.0))
    top = surface.height(x + dx, y + dy).max() + surface.reference_m
    assert top == pytest.approx(height_m, abs=tolerance_m)


def test_sea_is_data_not_missing() -> None:
    grid, _, surface = load("cuillin")
    assert (grid.elevation_m == 0).mean() > 0.02
    assert np.isfinite(grid.elevation_m).all()
    assert surface.filled_posts == 0
    assert surface.vertices_m[..., 2].min() + surface.reference_m == pytest.approx(0.0, abs=10.0)


@pytest.mark.parametrize("site", SITES)
def test_neither_file_names_its_unit_and_the_refusal_says_what_to_write(site: str) -> None:
    path = SITES[site][0]
    if not path.exists():
        pytest.skip(f"{path.name} is not in {DEM_DIR}")
    with pytest.raises(ElevationFileError, match=r'elevation_unit="m"'):
        read_elevation(path)


@pytest.mark.parametrize("site", SITES)
def test_thinning_real_mountains_within_a_bound(site: str) -> None:
    """The bound is measured here at every post of the unthinned mesh, through the thinned
    mesh's own height query; posts on its outline, which may lie beyond it, are left out."""
    grid, frame, full = load(site)
    surface = build_terrain(
        grid, frame, extent_m=(-2500, -2500, 2500, 2500), max_triangles=20_000, max_error_m=200.0
    )
    assert surface.thinning.step > 1
    assert surface.triangle_count <= 20_000
    inner = full.vertices_m[2:-2, 2:-2]
    x, y, z = inner[..., 0], inner[..., 1], inner[..., 2] + full.reference_m
    error = np.abs(surface.height(x, y) + surface.reference_m - z).max()
    assert 1.0 < error <= surface.thinning.max_error_m + 1e-6
    assert surface.thinning.max_error_m <= 200.0
