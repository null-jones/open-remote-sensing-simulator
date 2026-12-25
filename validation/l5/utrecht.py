"""Step B: the synthetic Utrecht against the Sentinel-2 image (WP-2.16d).

First, once, the class masks, from the abundance of the second picture's run (its ``--out``
folder, with ``main/tile_*.npz``); their checksum goes to ``stored/utrecht_masks.json``, which
is committed:

    python -m validation.l5.utrecht --write-masks --abundance <folder> --out <folder>

Then the comparison:

    python -m validation.l5.utrecht --synthetic <npz> [--second <npz>] --abundance <folder> \\
        --real <folder> --out <folder> [--unseal]

``<npz>`` is ``synthetic_utrecht.npz`` of :mod:`validation.l5.synthetic`; ``<folder>`` of
``--real`` is the product's own: its band files and two metadata files.

**The seal.** The sealed product, known by its resolved path (the data's ``sentinel2/utrecht``)
and by its tile's file names, is not opened, not even listed, without ``--unseal`` and with the
synthetic numbers, the masks' checksum and the choices of the measures committed and unchanged.
No other parameter changes that. ``--window`` and ``--epsg`` try the reader on a product that is
not sealed.

Every number goes to ``results.json`` in ``--out``; the figures of the design's page go beside
it (:mod:`validation.l5.utrecht_figures`). The choices are in ``stored/utrecht_measures.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.osm import read_osm
from validation.l5 import crops, desert, jp2, metadata, synthetic, utrecht_figures
from validation.l5 import utrecht_measures as m
from validation.l5 import utrecht_register as r
from validation.l5.utrecht_edges import field_edges

STORED = Path(__file__).with_name("stored")
MASKS = "utrecht_masks.json"
#: what must be committed before the real folder is opened
BEFORE = ("utrecht_synthetic.json", "utrecht_measures.md", MASKS)
CREDIT_REAL = "contains modified Copernicus Sentinel data 2025"
CREDIT_SYNTHETIC = "© OpenStreetMap contributors"
SIZE_PX = synthetic.TILES * synthetic.TILE_PX
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Area:
    """The window of 252 x 252 pixels of 10 m: its upper left corner and UTM projection. The
    default is the study area; another is for trying the reader on a product that is not sealed.
    """

    west_m: float = synthetic.WEST_M
    north_m: float = synthetic.NORTH_M
    epsg: int = synthetic.EPSG


STUDY = Area()


def _under_seal(path: Path) -> bool:
    """Whether a resolved path lies in the Utrecht folder of the data (in any checkout)."""
    real = path.resolve()
    parts = [p.casefold() for p in real.parts]  # the disk may not tell the cases apart
    if ("sentinel2", "utrecht") in itertools.pairwise(parts):
        return True
    sealed = desert.derived_dir().parent / "utrecht"
    return sealed.is_dir() and any(p.is_dir() and p.samefile(sealed) for p in (real, *real.parents))


def is_sealed(folder: Path) -> bool:
    """Whether reading ``folder`` would read the sealed product: the folder itself (which is
    then not even listed), a file of it that leads there, or a band file of its tile."""
    if _under_seal(folder):
        return True
    return folder.is_dir() and any(
        f.name.casefold().startswith(jp2.SEALED_NAME.casefold()) or _under_seal(f)
        for f in folder.iterdir()
    )


def check_unsealed(unseal: bool, stored: Path = STORED) -> dict[str, str]:
    """The commits that hold what had to be committed first.

    Raises:
        SealedImageError: no ``--unseal``, or a file not committed as it stands.
    """
    if not unseal:
        raise jp2.SealedImageError(
            "the Utrecht image is sealed: it is opened only with --unseal, after the synthetic "
            "numbers, the masks' checksum and the measures are committed and the coordinator "
            "says so"
        )
    commits = {}
    for name in BEFORE:
        try:
            commits[name] = crops.committed_at(stored / name)
        except jp2.SealedImageError as error:
            raise jp2.SealedImageError(
                f"{name} is not committed as it stands (git status must show it unchanged): "
                "the Utrecht image stays sealed"
            ) from error
    return commits


def read_real(folder: Path, area: Area = STUDY, *, unsealed: bool = False) -> FloatArray:
    """``(252, 252, 10)`` top-of-atmosphere reflectance of ``area`` from a product's folder;
    20 m bands repeated over their four 10 m pixels; DN 0 is NaN.

    ``unsealed`` says that :func:`check_unsealed` has passed; only :func:`run` sets it.

    Raises:
        SealedImageError: the sealed product (:func:`is_sealed`) without ``unsealed``.
    """
    if not unsealed and is_sealed(folder):
        raise jp2.SealedImageError(f"{folder} is sealed")
    tile = metadata.read_tile(folder / "MTD_TL.xml")
    product = metadata.read_product(folder / "MTD_MSIL1C.xml")
    if tile.epsg != area.epsg:
        raise crops.CropError(f"EPSG {tile.epsg}, not {area.epsg}")
    side = int(SIZE_PX * synthetic.PIXEL_M / 60)
    window = crops.Window(area.west_m, area.north_m, side, side)
    out = np.empty((SIZE_PX, SIZE_PX, len(r.BANDS)))
    for k, name in enumerate(r.BANDS):
        resolution = product.responses[name].resolution_m
        found = sorted(folder.glob(f"T*_{name}.jp2"))
        if len(found) != 1:
            raise crops.CropError(f"{len(found)} files for {name}; one is needed")
        values = jp2._decode(found[0])
        grid = tile.grids[resolution]
        if values.shape != (grid.rows, grid.cols):
            raise crops.CropError(f"{name} does not have the size of its {resolution} m grid")
        rows, cols = window.offsets(tile, resolution)
        rho = jp2.to_reflectance(
            values[rows, cols], offset=product.offsets[name], quantification=product.quantification
        )
        step = resolution // 10
        out[..., k] = np.repeat(np.repeat(rho, step, axis=0), step, axis=1)
    return out


def read_synthetic(path: Path) -> FloatArray:
    """``(252, 252, 10)`` of the ten compared bands of ``synthetic_utrecht.npz``."""
    with np.load(path, allow_pickle=False) as data:
        bands = [str(b) for b in data["bands"]]
        picture = data["toa_reflectance"].astype(np.float64)
    if picture.shape != (SIZE_PX, SIZE_PX, len(bands)):
        raise ValueError(f"{path.name}: {picture.shape}, not {SIZE_PX} pixels a side")
    out: FloatArray = picture[..., [bands.index(b) for b in r.BANDS]]
    return out


# ------------------------------------------------------------------------------ the masks


def class_of(material: str, name: str) -> bool:
    """Whether a material counts to the class ``name`` of B2 and B3."""
    if name == "asphalt":
        return "asphalt" in material.lower()
    return synthetic.cover_of(material) == {"roofs": "buildings"}.get(name, name)


def read_shares(run: Path) -> dict[str, FloatArray]:
    """Each class's share of every pixel, from the abundance of the run's 36 tiles."""
    shares = {name: np.zeros((SIZE_PX, SIZE_PX)) for name in r.CLASSES}
    side = synthetic.TILE_PX
    margin = None
    for row in range(synthetic.TILES):
        for column in range(synthetic.TILES):
            path = run / "main" / f"tile_{row}_{column}.npz"
            if not path.is_file():
                raise FileNotFoundError(
                    f"{path} is missing: the classes need the abundance of every tile of the run "
                    "(--abundance <folder that holds main/>)"
                )
            with np.load(path, allow_pickle=False) as data:
                layer = data["abundance"].astype(np.float64)
                materials = json.loads(str(data["_materials"]))
            if margin is None:
                margin = layer.shape[0] - side
            top = margin if row == 0 else 0
            left = margin if column == 0 else 0
            part = layer[top : top + side, left : left + side]
            where = (slice(row * side, (row + 1) * side), slice(column * side, (column + 1) * side))
            for name, share in shares.items():
                wanted = [i for i, mat in enumerate(materials) if class_of(mat, name)]
                share[where] = part[..., wanted].sum(axis=-1)
    return shares


def masks_checksum(shares: Mapping[str, FloatArray]) -> str:
    """SHA-256 of the classes' shares, to 6 decimals, in the order of the classes."""
    digest = hashlib.sha256()
    for name in r.CLASSES:
        digest.update(name.encode())
        digest.update(np.round(shares[name], 6).astype("<f4").tobytes())
    return digest.hexdigest()


def write_masks(run: Path, out: Path, stored: Path = STORED) -> dict[str, Any]:
    """The masks of a run: the shares to ``out`` (a raster from the map: not committed), their
    checksum and pure pixels (before any shift) to ``stored``, to be committed."""
    shares = read_shares(run)
    out.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {k: v.astype(np.float32) for k, v in shares.items()}
    np.savez_compressed(out / "utrecht_masks.npz", **arrays)
    record = {
        "credit": CREDIT_SYNTHETIC + " (ODbL 1.0)",
        "from": "abundance of the second synthetic picture",
        "sha256": masks_checksum(shares),
        "pure_pixels_before_shift": {
            k: int(r.pure_pixels(r.inner(v)).sum()) for k, v in shares.items()
        },
    }
    text = json.dumps(record, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    (stored / MASKS).write_bytes(text.encode("utf-8"))
    return record


def checked_shares(run: Path, stored: Path) -> dict[str, FloatArray]:
    """:func:`read_shares`, the same as committed.

    Raises:
        ValueError: another run than the one whose checksum is committed.
    """
    shares = read_shares(run)
    wanted = json.loads((stored / MASKS).read_text("utf-8"))["sha256"]
    if masks_checksum(shares) != wanted:
        raise ValueError(f"the masks of {run.name} are not those whose checksum is in {MASKS}")
    return shares


# -------------------------------------------------------------------------------- the run


def _clean(value: Any) -> Any:
    """Numbers to 6 significant digits and NaN to null, so that the bytes are the same."""
    if isinstance(value, Mapping):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return float(f"{float(value):.6g}") if math.isfinite(value) else None
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(
    first: Path,
    second: Path | None,
    abundance: Path,
    real: Path,
    out: Path,
    *,
    osm: Path,
    unseal: bool,
    stored: Path = STORED,
    replicates: int = 500,
    area: Area = STUDY,
) -> dict[str, Any]:
    """The whole comparison: results file and figures in ``out``.

    Raises:
        SealedImageError: before anything of ``real`` is touched (:func:`check_unsealed`).
    """
    sealed = is_sealed(real)
    commits = check_unsealed(unseal, stored) if sealed else {}
    if sealed and area != STUDY:
        raise ValueError("the sealed product is read at the study area only")
    # everything synthetic is read before the real folder is, so that a fault in it shows first
    edges = field_edges(read_osm(osm), area.west_m, area.north_m, area.epsg)
    # a trial on another product has made-up masks, with no checksum to hold them to
    shares = checked_shares(abundance, stored) if sealed else read_shares(abundance)
    inputs = {"first": first} | ({} if second is None else {"second": second})
    loaded = {k: read_synthetic(p) for k, p in inputs.items()}
    headline = "second" if second is not None else "first"
    truth = read_real(real, area, unsealed=sealed)
    results: dict[str, Any] = {
        "credit": [CREDIT_REAL, CREDIT_SYNTHETIC + " (ODbL 1.0)"],
        "note": "the synthetic pictures are simulated, not satellite images",
        "committed_before": commits,
        "masks_sha256": masks_checksum(shares),
        "sealed_product": sealed,
        "area": {"west_m": area.west_m, "north_m": area.north_m, "epsg": area.epsg},
        "bands": list(r.BANDS),
        "field_edges": {
            "count": len(edges),
            "lengths_m": [synthetic.PIXEL_M * math.dist(*edge) for edge in edges],
        },
        "headline": headline,
        "pictures": {},
    }
    registered = {}
    mask_shift = None
    for name in sorted(loaded, key=lambda k: k != headline):  # the headline first
        measured, moved = m.compare(
            loaded[name],
            truth,
            shares,
            edges,
            replicates=replicates,
            mask_shift=mask_shift,
            note=partial(_note, name),
        )
        if mask_shift is None:
            mask_shift = (measured["masks"]["moved_east_px"], measured["masks"]["moved_south_px"])
        measured["sha256"] = _sha256(inputs[name])
        measured["limits"] = {f"B{i}": measured[f"B{i}"]["status"] for i in range(1, 8)}
        results["pictures"][name] = measured
        registered[name] = moved
    results = dict(_clean(results))
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, indent=1, sort_keys=True, allow_nan=False, ensure_ascii=False)
    (out / "results.json").write_bytes((text + "\n").encode("utf-8"))
    utrecht_figures.write(out, results, registered, r.inner(truth))
    return results


def _note(name: str, step: str) -> None:
    say(f"{name}: {step}")


def say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def main(arguments: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-masks", action="store_true")
    parser.add_argument("--abundance", type=Path, required=True, help="the second picture's run")
    parser.add_argument("--synthetic", type=Path)
    parser.add_argument("--second", type=Path)
    parser.add_argument("--real", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--osm", type=Path, help="default: ../osm/utrecht_20250612.osm of --real")
    parser.add_argument("--unseal", action="store_true")
    parser.add_argument(
        "--window", type=float, nargs=2, metavar=("WEST_M", "NORTH_M"),
        help="another window, for a trial on a product that is not sealed",
    )  # fmt: skip
    parser.add_argument("--epsg", type=int, default=STUDY.epsg)
    options = parser.parse_args(arguments)
    if options.write_masks:
        record = write_masks(options.abundance, options.out, STORED)
        say(f"commit {STORED / MASKS}: {record['pure_pixels_before_shift']}")
        return 0
    if options.synthetic is None or options.real is None:
        parser.error("--synthetic and --real are required")
    osm = options.osm or options.real.parent / "osm" / "utrecht_20250612.osm"
    area = STUDY
    if options.window is not None:
        area = Area(options.window[0], options.window[1], options.epsg)
    try:
        results = run(
            options.synthetic,
            options.second,
            options.abundance,
            options.real,
            options.out,
            osm=osm,
            unseal=options.unseal,
            stored=STORED,
            area=area,
        )
    except jp2.SealedImageError as error:
        say(f"refused: {error}")
        return 2
    for name, measured in results["pictures"].items():
        say(f"{name}: {measured['limits']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
