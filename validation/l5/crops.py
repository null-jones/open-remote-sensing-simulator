"""The windows of the study, cut from the bands, and the seal on the Utrecht picture.

A window is a rectangle of whole 60 m pixels of the product's own grid, so that it holds whole
pixels of 10 and 20 m too. A crop keeps the raw digital numbers and the detector numbers of each
band, as JSON.

**The Utrecht crops are sealed** (the design, "The rule against fooling ourselves"): they are
cut and written without a value of them being printed, logged or returned, they are not
committed, and :func:`read_crop` refuses them until the synthetic image is committed (WP-2.16c,
which removes the refusal in the history). The one exception is the dark water, step A's side
check: :func:`read_lake_crop` opens the lake's window, and only after ORSS's prediction for it
is committed. The study area stays refused.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.geo.frames import to_utm
from validation.l5 import jp2
from validation.l5.metadata import BANDS, Tile

#: the HYPERNETS mast at Gobabeb (latitude, longitude), from the attributes of its files
MAST_LATITUDE_DEG, MAST_LONGITUDE_DEG = -23.60153, 15.12589
#: UTM 31N, the study area of step B: (west, east, south, north), m
UTRECHT_STUDY_M = (644760.0, 647280.0, 5775000.0, 5777520.0)
#: the box of the Maarsseveense Plassen, the dark water (the box of the map extract):
#: (south, west, north, east), degrees
MAARSSEVEEN_BOX_DEG = (52.1300, 5.0600, 52.1580, 5.1080)
#: 60 m pixels on each side of the mast's pixel in the committed Gobabeb window
GOBABEB_HALF = 4
_PIXEL_M = 60
#: sites whose crops nobody may read yet
SEALED_SITES = ("utrecht_study", "utrecht_water")


class CropError(ValueError):
    """A window that does not fit the tile, or a crop file that is not one."""


@dataclass(frozen=True)
class Window:
    """``rows`` by ``cols`` pixels of 60 m, the upper left at ``(west_m, north_m)``."""

    west_m: float
    north_m: float
    rows: int
    cols: int

    def offsets(self, tile: Tile, resolution_m: int) -> tuple[slice, slice]:
        """The window as row and column slices of a band of ``resolution_m``."""
        grid = tile.grids[resolution_m]
        col = (self.west_m - grid.ulx_m) / _PIXEL_M
        row = (grid.uly_m - self.north_m) / _PIXEL_M
        if col != int(col) or row != int(row):
            raise CropError("the window does not fall on the 60 m pixels of this tile")
        step = _PIXEL_M // resolution_m
        r0, c0 = int(row) * step, int(col) * step
        r1, c1 = r0 + self.rows * step, c0 + self.cols * step
        if r0 < 0 or c0 < 0 or r1 > grid.rows or c1 > grid.cols:
            raise CropError("the window leaves the tile")
        return slice(r0, r1), slice(c0, c1)


def mast_position_m(tile: Tile) -> tuple[float, float]:
    """``(easting, northing)`` of the Gobabeb mast in the tile's UTM zone, m."""
    if not 32701 <= tile.epsg <= 32760:
        raise CropError(f"the mast is in the south; EPSG {tile.epsg} is not a southern zone")
    east, north, _, _ = to_utm(
        MAST_LATITUDE_DEG, MAST_LONGITUDE_DEG, zone=tile.epsg - 32700, south=True
    )
    return float(east), float(north)


def gobabeb_window(tile: Tile) -> Window:
    """The window of :data:`GOBABEB_HALF` 60 m pixels around the one that holds the mast."""
    grid = tile.grids[60]
    east, north = mast_position_m(tile)
    col = math.floor((east - grid.ulx_m) / _PIXEL_M) - GOBABEB_HALF
    row = math.floor((grid.uly_m - north) / _PIXEL_M) - GOBABEB_HALF
    side = 2 * GOBABEB_HALF + 1
    return Window(grid.ulx_m + col * _PIXEL_M, grid.uly_m - row * _PIXEL_M, side, side)


def utrecht_windows(tile: Tile) -> dict[str, Window]:
    """The study area of step B and the box of the dark water."""
    if not 32601 <= tile.epsg <= 32660:
        raise CropError(f"Utrecht is in the north; EPSG {tile.epsg} is not a northern zone")
    south, west, north, east = MAARSSEVEEN_BOX_DEG
    lat = np.array([south, south, north, north])
    lon = np.array([west, east, west, east])
    easting, northing, _, _ = to_utm(lat, lon, zone=tile.epsg - 32600, south=False)
    grid = tile.grids[60]

    def snapped(x0: float, x1: float, y0: float, y1: float) -> Window:
        col0 = math.floor((x0 - grid.ulx_m) / _PIXEL_M)
        col1 = math.ceil((x1 - grid.ulx_m) / _PIXEL_M)
        row0 = math.floor((grid.uly_m - y1) / _PIXEL_M)
        row1 = math.ceil((grid.uly_m - y0) / _PIXEL_M)
        return Window(
            grid.ulx_m + col0 * _PIXEL_M, grid.uly_m - row0 * _PIXEL_M, row1 - row0, col1 - col0
        )

    w, e, s, n = UTRECHT_STUDY_M
    return {
        "utrecht_study": snapped(w, e, s, n),
        "utrecht_water": snapped(
            float(easting.min()), float(easting.max()), float(northing.min()), float(northing.max())
        ),
    }


def site_windows(site: str, tile: Tile) -> dict[str, Window]:
    """The windows cut from the tile of ``site`` (``"gobabeb"`` or ``"utrecht"``)."""
    if site == "gobabeb":
        return {"gobabeb": gobabeb_window(tile)}
    if site == "utrecht":
        return utrecht_windows(tile)
    raise CropError(f"unknown site {site!r}")


class Cutter:
    """Collects the windows of the bands and masks of one tile, one file at a time.

    Nothing of the values is printed or returned: :meth:`add` keeps them, :meth:`write` writes
    them and returns only the checksums.
    """

    def __init__(self, tile: Tile, windows: Mapping[str, Window]) -> None:
        self._tile = tile
        self._windows = dict(windows)
        self._bands: dict[str, dict[str, Any]] = {name: {} for name in windows}
        self._detectors: dict[str, dict[str, Any]] = {name: {} for name in windows}

    def add(self, path: Path, *, band: str, resolution_m: int, mask: bool) -> None:
        """Cut every window from a band or detector mask file."""
        if band not in BANDS:
            raise CropError(f"unknown band {band!r}")
        values = jp2._decode(path)
        grid = self._tile.grids[resolution_m]
        if values.shape != (grid.rows, grid.cols):
            raise CropError(f"{path.name} does not have the size of the tile's {resolution_m} m")
        for name, window in self._windows.items():
            rows, cols = window.offsets(self._tile, resolution_m)
            part = values[rows, cols].tolist()
            (self._detectors if mask else self._bands)[name][band] = {
                "resolution_m": resolution_m,
                "values": part,
            }

    def write(self, directory: Path) -> dict[str, str]:
        """Write ``<name>.json`` for every window; returns the SHA-256 of each file."""
        directory.mkdir(parents=True, exist_ok=True)
        sums = {}
        for name, window in self._windows.items():
            data = {
                "site": name,
                "credit": "contains modified Copernicus Sentinel data",
                "epsg": self._tile.epsg,
                "sensing_time": self._tile.sensing_time,
                "window": {
                    "west_m": window.west_m,
                    "north_m": window.north_m,
                    "rows_60m": window.rows,
                    "cols_60m": window.cols,
                },
                "bands": dict(sorted(self._bands[name].items())),
                "detectors": dict(sorted(self._detectors[name].items())),
            }
            data["credit"] += f" {self._tile.sensing_time[:4]}"
            text = json.dumps(data, separators=(",", ":"), sort_keys=True) + "\n"
            (directory / f"{name}.json").write_bytes(text.encode("utf-8"))
            sums[name] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return sums


def read_crop(path: Path) -> dict[str, Any]:
    """A crop as written by :class:`Cutter`, its values as ``uint16`` arrays.

    Raises:
        SealedImageError: a crop of the Utrecht picture (decided by its contents, not its name).
    """
    data: dict[str, Any] = json.loads(path.read_text("utf-8"))
    if data.get("site") in SEALED_SITES or "site" not in data:
        raise jp2.SealedImageError(
            f"{path.name} is sealed until the synthetic Utrecht image is committed (WP-2.16c)"
        )
    return _arrays(data)


def committed_at(path: Path) -> str:
    """The commit that last changed ``path``, which must be tracked and unchanged since.

    Raises:
        SealedImageError: not committed, or changed after the commit.
    """

    def git(*arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603 - fixed commands
            ["git", "-C", str(path.parent), *arguments],  # noqa: S607
            capture_output=True,
            text=True,
            check=False,
        )

    log = git("log", "-1", "--format=%H", "--", path.name)
    unchanged = git("diff", "--quiet", "HEAD", "--", path.name)
    if log.returncode or not log.stdout.strip() or unchanged.returncode:
        raise jp2.SealedImageError(
            f"{path.name} is not committed as it stands: commit the prediction before the lake "
            "is opened"
        )
    return log.stdout.strip()


def read_lake_crop(path: Path, prediction: Path) -> tuple[dict[str, Any], str]:
    """The crop of the lake's window, and the commit that holds the prediction made before it.

    Raises:
        SealedImageError: any crop but the lake's, or a prediction that is not committed.
    """
    data: dict[str, Any] = json.loads(path.read_text("utf-8"))
    if data.get("site") != "utrecht_water":
        raise jp2.SealedImageError(f"{path.name} is not the lake's window")
    commit = committed_at(prediction)
    return _arrays(data), commit


def _arrays(data: dict[str, Any]) -> dict[str, Any]:
    for group in ("bands", "detectors"):
        for entry in data[group].values():
            entry["values"] = np.array(entry["values"], dtype=np.uint16)
    return data


def block_mean_60m(
    values: NDArray[np.float64], resolution_m: int, row: int, col: int
) -> tuple[float, float]:
    """``(mean, standard deviation)`` of the 3 by 3 pixels of 60 m centred on 60 m pixel
    ``(row, col)`` of a window, from the pixels of ``resolution_m``. The standard deviation is
    over the nine 60 m means."""
    step = _PIXEL_M // resolution_m
    part = values[(row - 1) * step : (row + 2) * step, (col - 1) * step : (col + 2) * step]
    if part.shape != (3 * step, 3 * step):
        raise CropError("the 3 by 3 block leaves the window")
    nine = part.reshape(3, step, 3, step).mean(axis=(1, 3))
    return float(part.mean()), float(nine.std(ddof=1))
