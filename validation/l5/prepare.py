"""One-time conversion of the fetched files into the small committed arrays of ``stored/``.

    mise exec -- uv run python -m validation.l5.prepare --data data/sentinel2

It reads the crops and metadata that ``fetch`` kept, the HYPERNETS NetCDF files (which are
HDF5, read with h5py, of the development group and the ``solar`` extra; the tests and the
comparison need neither) and the AERONET files. It reads no pixel of the Utrecht picture: only
its metadata, for the angles and responses of the dark-water check.

Writes into ``stored/``: ``gobabeb_crop.json`` and ``crops.json`` (step A's window, and the
checksum of every file that fetch and this make), ``gobabeb_scene.json`` (angles and
responses), ``air.json`` (AERONET) and ``utrecht_scene.json``.

The mast's band reflectances and uncertainties, ``gobabeb_ground.json``, are **not** committed:
the Zenodo record says CC BY 4.0 and the NetCDF files' own attribute says CC BY-NC-ND, and until
the owner decides, the stricter one counts. They go to the folder ``--derived`` (by default
``<data>/derived``), with their checksum in ``crops.json``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.geo.frames import to_utm
from validation.l5 import crops, jp2, metadata
from validation.l5.metadata import BANDS

DATA = Path(__file__).with_name("stored")
JUDGED = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11")
#: AERONET wavelengths taken where the file has a value, nm (its nominal column names)
AOD_NOMINAL = (340, 380, 440, 500, 675, 870, 1020, 1640)
#: the dark water of step A's side check: the middle of the Maarsseveense Plassen
LAKE_DEG = (52.1440, 5.0840)
FloatArray = NDArray[np.float64]


def _write(name: str, data: Any, directory: Path = DATA) -> None:
    text = json.dumps(data, separators=(",", ":"), allow_nan=False, sort_keys=True) + "\n"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_bytes(text.encode("utf-8"))
    sys.stdout.write(f"{name}: {len(text)} bytes\n")


def _round(values: Any, digits: int = 7) -> Any:
    if isinstance(values, dict):
        return {k: _round(v, digits) for k, v in values.items()}
    if isinstance(values, np.ndarray):
        values = values.tolist()
    if isinstance(values, list | tuple):
        return [_round(v, digits) for v in values]
    if isinstance(values, float):
        return float(f"{values:.{digits}g}") if math.isfinite(values) else None
    return values


def scene(folder: Path, point_m: tuple[float, float], detectors: dict[str, FloatArray]) -> Any:
    """Angles at a point of the tile and the responses of the bands.

    ``detectors`` gives each band's detector mask over the area: the view angles of the
    detectors are averaged by their share of its pixels.
    """
    tile = metadata.read_tile(folder / "MTD_TL.xml")
    product = metadata.read_product(folder / "MTD_MSIL1C.xml")
    east, north = point_m
    grid = tile.grids[10]
    where = (east - grid.ulx_m, grid.uly_m - north)
    sun = tile.sun.at(*where)
    bands = {}
    for band in BANDS:
        ids, counts = np.unique(detectors[band], return_counts=True)
        shares = {int(i): int(n) / int(counts.sum()) for i, n in zip(ids, counts, strict=True)}
        angles = [(share, tile.view[band][i].at(*where)) for i, share in shares.items()]
        zenith = sum(s * a[0] for s, a in angles)
        azimuth = (
            math.degrees(
                math.atan2(
                    sum(s * math.sin(math.radians(a[1])) for s, a in angles),
                    sum(s * math.cos(math.radians(a[1])) for s, a in angles),
                )
            )
            % 360.0
        )
        response = product.responses[band]
        bands[band] = {
            "resolution_m": response.resolution_m,
            "start_nm": float(response.wavelength_nm[0]),
            "response": response.response.tolist(),
            "view_zenith_deg": zenith,
            "view_azimuth_deg": azimuth,
            "detectors": {str(i): s for i, s in shares.items()},
        }
    return {
        "spacecraft": product.spacecraft,
        "sensing_time": tile.sensing_time,
        "epsg": tile.epsg,
        "point_m": [east, north],
        "solar_zenith_deg": sun[0],
        "solar_azimuth_deg": sun[1],
        "earth_sun_distance_au": product.earth_sun_distance_au,
        "quantification": product.quantification,
        "offsets": dict(product.offsets),
        "bands": bands,
    }


# ---------------------------------------------------------------- HYPERNETS


def _vector(zenith_deg: float, azimuth_deg: float) -> FloatArray:
    z, a = math.radians(zenith_deg), math.radians(azimuth_deg)
    return np.array([math.sin(z) * math.sin(a), math.sin(z) * math.cos(a), math.cos(z)])


def _angle_deg(a: FloatArray, b: FloatArray) -> float:
    return math.degrees(math.acos(float(np.clip(a @ b, -1.0, 1.0))))


def read_sequence(path: Path) -> dict[str, Any]:
    """One HYPERNETS sequence: spectra, angles, uncertainties, correlation and flags."""
    import h5py

    with h5py.File(path) as f:

        def scaled(name: str) -> FloatArray:
            raw = np.asarray(f[name][()], dtype=np.float64)
            fill = f[name].attrs.get("_FillValue")
            if fill is not None and name.startswith("u_"):
                raw[raw == np.asarray(fill).ravel()[0]] = np.nan
            scale = np.asarray(f[name].attrs.get("scale_factor", [1.0])).ravel()[0]
            return np.asarray(raw * scale, dtype=np.float64)

        return {
            "name": path.name,
            "wavelength_nm": np.asarray(f["wavelength"][()], dtype=np.float64),
            "reflectance": np.asarray(f["reflectance"][()], dtype=np.float64),
            "u_random": scaled("u_rel_random_reflectance") / 100.0,
            "u_systematic": scaled("u_rel_systematic_reflectance") / 100.0,
            "correlation": scaled("err_corr_systematic_reflectance"),
            "view_zenith_deg": scaled("viewing_zenith_angle"),
            "view_azimuth_deg": scaled("viewing_azimuth_angle"),
            "solar_zenith_deg": scaled("solar_zenith_angle"),
            "time_s": np.asarray(f["acquisition_time"][()], dtype=np.float64),
        }


def nearest_series(sequence: dict[str, Any], view: FloatArray, *, pointing: bool) -> int:
    """The series with a value whose view is nearest ``view`` (a unit vector to the satellite).

    ``pointing`` reads the file's viewing azimuth as the direction the instrument looks instead
    of the direction from the ground to the sensor (which the file's attribute states).
    """
    add = 180.0 if pointing else 0.0
    valid = np.isfinite(sequence["reflectance"]).sum(axis=0) > 0.5 * len(sequence["wavelength_nm"])
    angles = [
        _angle_deg(view, _vector(float(z), float(a) + add)) if ok else math.inf
        for z, a, ok in zip(
            sequence["view_zenith_deg"], sequence["view_azimuth_deg"], valid, strict=True
        )
    ]
    return int(np.argmin(angles))


def band_of_spectrum(
    sequence: dict[str, Any], series: int, start_nm: float, response: FloatArray
) -> dict[str, float] | None:
    """The response-weighted mean of one series' reflectance and its relative uncertainties.

    The response (1 nm steps) is read at the spectrometer's wavelengths. The random uncertainty
    is taken as independent between wavelengths, the systematic one with the file's correlation
    matrix, as the file declares. ``None`` if more than 1 % of the response lies where the
    spectrometer has no value (beyond 1680 nm); ``response_covered`` is the share used.
    """
    wavelength = sequence["wavelength_nm"]
    table = start_nm + np.arange(response.size)
    weights = np.interp(wavelength, table, response, left=0.0, right=0.0)
    spacing = np.gradient(wavelength)
    weights = weights * spacing
    values = sequence["reflectance"][:, series]
    good = np.isfinite(values) & np.isfinite(sequence["u_systematic"][:, series])
    good &= np.isfinite(sequence["u_random"][:, series])
    covered = float(weights[good].sum() / np.trapezoid(response))
    if covered < 0.99:
        return None
    w = weights[good] / weights[good].sum()
    rho = values[good]
    mean = float(w @ rho)
    random = w * rho * sequence["u_random"][good, series]
    systematic = w * rho * sequence["u_systematic"][good, series]
    matrix = sequence["correlation"][np.ix_(good, good)]
    return {
        "reflectance": mean,
        "u_random": float(np.sqrt((random**2).sum()) / mean),
        "u_systematic": float(np.sqrt(max(systematic @ matrix @ systematic, 0.0)) / mean),
        "response_covered": covered,
    }


def ground(paths: Sequence[Path], scene_a: dict[str, Any]) -> Any:
    """The mast's reflectance in each band, from the two sequences nearest the satellite's view.

    Two readings of the viewing azimuth are kept (see :func:`nearest_series`). The comparison
    uses ``pointing``: the files were made with hypernets_processor v1.0, whose viewing azimuth
    is the direction the instrument looks, 180 degrees from the satellite convention
    (<https://hypernets-processor.readthedocs.io/en/latest/content/developers/version_note.html>),
    and the data agree (at 60 degrees the gravel is brightest where that reading puts the view on
    the sun's side). ``stated``, the files' own attribute, is kept beside it. It was the main
    result at first: the reading was corrected **after** the result had been seen.
    """
    sequences = [read_sequence(p) for p in paths]
    views = np.array(
        [
            _vector(b["view_zenith_deg"], b["view_azimuth_deg"])
            for name, b in scene_a["bands"].items()
            if name in JUDGED
        ]
    )
    view = views.mean(axis=0) / np.linalg.norm(views.mean(axis=0))
    out: dict[str, Any] = {
        "citation": (
            "De Vis, P., Bialek, A., Sinclair, M. (2023). Initial sample of HYPERNETS "
            "hyperspectral surface reflectance measurements for satellite validation from the "
            "Gobabeb site in Namibia (1.0.0). Zenodo. https://doi.org/10.5281/zenodo.8039303. "
            "CC BY 4.0 as the record states; the files' own attribute says CC BY-NC-ND."
        ),
        "files": [p.name for p in paths],
    }
    for reading, pointing in (("stated", False), ("pointing", True)):
        chosen = [nearest_series(s, view, pointing=pointing) for s in sequences]
        bands: dict[str, Any] = {}
        for name, band in scene_a["bands"].items():
            response = np.array(band["response"])
            values = [
                band_of_spectrum(s, i, band["start_nm"], response)
                for s, i in zip(sequences, chosen, strict=True)
            ]
            if any(v is None for v in values):
                bands[name] = None
                continue
            got = [v for v in values if v is not None]
            bands[name] = {
                "reflectance": float(np.mean([v["reflectance"] for v in got])),
                "u_random": float(np.sqrt(sum(v["u_random"] ** 2 for v in got)) / len(got)),
                "u_systematic": float(np.mean([v["u_systematic"] for v in got])),
                "sequences": [v["reflectance"] for v in got],
                "response_covered": float(min(v["response_covered"] for v in got)),
            }
        out[reading] = {
            "series": [
                {
                    "series": i,
                    "time_utc": datetime.fromtimestamp(float(s["time_s"][i]), UTC).isoformat(),
                    "view_zenith_deg": float(s["view_zenith_deg"][i]),
                    "view_azimuth_deg": float(s["view_azimuth_deg"][i]),
                    "solar_zenith_deg": float(s["solar_zenith_deg"][i]),
                }
                for s, i in zip(sequences, chosen, strict=True)
            ],
            "bands": bands,
        }
    return out


# ---------------------------------------------------------------- AERONET


def read_aeronet(path: Path, times: Sequence[str]) -> list[dict[str, Any]]:
    """Rows of an AERONET version 3 direct-sun file at ``times`` (``hh:mm:ss``): the optical
    depths at the file's exact wavelengths, water vapour and ozone."""
    lines = path.read_text("utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("AERONET_Site"))
    header = next(csv.reader([lines[start]]))
    rows = [dict(zip(header, row, strict=False)) for row in csv.reader(lines[start + 1 :])]
    out = []
    for time in times:
        row = next(r for r in rows if r.get("Time(hh:mm:ss)") == time)
        aod = []
        for nominal in AOD_NOMINAL:
            depth = float(row[f"AOD_{nominal}nm"])
            if depth <= 0:
                continue
            wavelength = float(row[f"Exact_Wavelengths_of_AOD(um)_{nominal}nm"]) * 1000.0
            aod.append([wavelength, depth])
        out.append(
            {
                "time": time,
                "aod": aod,
                "angstrom_440_870": float(row["440-870_Angstrom_Exponent"]),
                "water_vapour_cm": float(row["Precipitable_Water(cm)"]),
                "ozone_du": float(row["Ozone(Dobson)"]),
                "site_elevation_m": float(row["Site_Elevation(m)"]),
                "level": lines[2].removeprefix("Version 3: ").strip(),
            }
        )
    return out


def prepare(source: Path, derived: Path | None = None) -> None:
    """Write the stored files from ``source`` (the folder that ``fetch`` wrote), and the mast's
    band values into ``derived`` (default ``source/derived``)."""
    derived = derived or source / "derived"
    DATA.mkdir(exist_ok=True)
    shutil.copyfile(source / "crops" / "gobabeb.json", DATA / "gobabeb_crop.json")
    crop = crops.read_crop(source / "crops" / "gobabeb.json")
    tile = metadata.read_tile(source / "gobabeb" / "MTD_TL.xml")
    detectors = {b: crop["detectors"][b]["values"] for b in BANDS}
    a = scene(source / "gobabeb", crops.mast_position_m(tile), detectors)
    _write("gobabeb_scene.json", _round(a))
    nc = sorted((source / "hypernets").glob("*.nc"))
    _write("gobabeb_ground.json", _round(ground(nc, a)), derived)
    made = {
        name: source / "crops" / f"{name}.json"
        for name in ("gobabeb", "utrecht_study", "utrecht_water")
    } | {"gobabeb_ground": derived / "gobabeb_ground.json"}
    _write("crops.json", {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in made.items()})

    # The dark water of Utrecht: metadata and detector masks only, never the picture.
    utile = metadata.read_tile(source / "utrecht" / "MTD_TL.xml")
    east, north, _, _ = to_utm(*LAKE_DEG, zone=utile.epsg - 32600, south=False)
    window = crops.utrecht_windows(utile)["utrecht_water"]
    udetectors = {}
    for b in BANDS:
        mask = _mask(source / "utrecht" / f"MSK_DETFOO_{b}.jp2")
        res = _resolution(mask, utile)
        rows, cols = window.offsets(utile, res)
        udetectors[b] = mask[rows, cols]
    lake = (float(east), float(north))
    _write("utrecht_scene.json", _round(scene(source / "utrecht", lake, udetectors)))
    air = {
        "gobabeb": read_aeronet(source / "aeronet" / "gobabeb_20220608_aod20.csv", ["09:19:57"]),
        "cabauw": read_aeronet(
            source / "aeronet" / "cabauw_20250612_aod15.csv", _cabauw_times(source)
        ),
    }
    _write("air.json", _round(air))


def _cabauw_times(source: Path) -> list[str]:
    """The two points of the day nearest 10:43 and 10:53 UTC."""
    lines = (source / "aeronet" / "cabauw_20250612_aod15.csv").read_text("utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("AERONET_Site"))
    times = [line.split(",")[2] for line in lines[start + 1 :] if line.count(",") > 3]

    def seconds(t: str) -> int:
        h, m, s = (int(x) for x in t.split(":"))
        return 3600 * h + 60 * m + s

    wanted = ("10:43:00", "10:53:00")
    return [min(times, key=lambda t: abs(seconds(t) - seconds(w))) for w in wanted]


def _mask(path: Path) -> NDArray[np.uint16]:
    """A detector mask (not a picture)."""
    if not path.name.startswith("MSK_DETFOO_"):
        raise ValueError(f"{path.name} is not a detector mask")
    return jp2._decode(path)


def _resolution(mask: NDArray[np.uint16], tile: metadata.Tile) -> int:
    return next(r for r, g in tile.grids.items() if (g.rows, g.cols) == mask.shape)


def main(arguments: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description="Convert the fetched files to stored arrays.")
    parser.add_argument("--data", type=Path, required=True, help="the folder that fetch wrote")
    parser.add_argument("--derived", type=Path, help="where the mast's band values go (not git)")
    given = parser.parse_args(arguments)
    prepare(given.data, given.derived)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
