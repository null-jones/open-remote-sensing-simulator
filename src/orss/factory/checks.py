"""Whether chips, and a set of chips, are usable.

A chip fails to be usable when a file cannot be read, a value is not finite, the image is
constant or the masks and annotations disagree. A set fails when a site is in two splits, a
held-out vehicle model is seen in training, or two chips look alike. The noise rule (the
renderer's noise at most half the sensor's, in sunlit pixels) does not fail a build: it says
whether the set may be released.
"""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from numpy.typing import NDArray
from PIL import Image

from orss.factory.chip import value_digest
from orss.factory.labels import CLASSES, NO_LABEL, SURFACES
from orss.factory.spec import DatasetSpec, bay_sites

__all__ = [
    "NOISE_RATIO",
    "changed_files",
    "chip_problems",
    "chips_of",
    "noise_problems",
    "read_json",
    "read_png",
    "set_report",
    "thumbnail",
]

NOISE_RATIO = 0.5
"""The most the renderer's noise may be of the sensor's (median sunlit pixel) to release."""
_THUMBNAIL = 16
_ALIKE_LEVELS = 2.0  # mean difference of 8-bit levels between two thumbnails; chosen
_TIFFS = ("image", "radiance", "surface_reflectance", "shadow")
_PNGS = ("mask_class", "mask_surface", "mask_instance", "rgb")
_GREEN = ("grass_lush", "grass_thin")
_DRY = ("grass_dry", "thatch")


def read_png(path: Path) -> NDArray[Any]:
    with Image.open(path) as picture:
        return np.array(picture)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _rle(segmentation: Mapping[str, Any]) -> NDArray[np.bool_]:
    values = np.concatenate([np.full(n, i % 2 == 1) for i, n in enumerate(segmentation["counts"])])
    rows, columns = segmentation["size"]
    return values.reshape(rows, columns, order="F")


def changed_files(folder: Path) -> list[str]:
    """The files of a chip whose values are not those hashed in its ``chip.json``: edited,
    missing or unreadable."""
    try:
        hashes = read_json(folder / "chip.json")["sha256_of_values"]
    except (OSError, ValueError, KeyError):
        return ["chip.json"]
    out = []
    for name in (*_TIFFS, "abundance", *_PNGS):
        try:
            if name in _TIFFS:
                path = folder / f"{name}.tif"
                data = tifffile.imread(path)
            elif name == "abundance":
                path = folder / "abundance.npy"
                data = np.load(path)
            else:
                path = folder / f"{name}.png"
                data = read_png(path)
            if value_digest(data) != hashes[name]:
                out.append(path.name)
        except (OSError, ValueError, KeyError, tifffile.TiffFileError):
            out.append(name)
    return out


def chip_problems(folder: Path) -> list[str]:
    """What is wrong with the files of one chip; empty if nothing is."""
    try:
        chip = read_json(folder / "chip.json")
        coco = read_json(folder / "annotations.json")
        shape = (chip["rows"], chip["columns"])
        cubes = {
            name: tifffile.imread(folder / f"{name}.tif")
            for name in ("image", "radiance", "surface_reflectance", "shadow")
        }
        abundance = np.load(folder / "abundance.npy")
        masks = {
            name: read_png(folder / f"{name}.png")
            for name in ("mask_class", "mask_surface", "mask_instance", "rgb")
        }
    except (OSError, ValueError, KeyError, tifffile.TiffFileError) as exc:
        return [f"a file cannot be read: {type(exc).__name__}: {exc}"]
    problems = []
    for name, data in [*cubes.items(), ("abundance", abundance), *masks.items()]:
        if data.shape[:2] != shape:
            problems.append(f"{name} has size {data.shape[:2]}, not {shape}")
    if problems:
        return problems
    for name, data in [*cubes.items(), ("abundance", abundance)]:
        if not np.isfinite(data).all():
            problems.append(f"{name} has values that are not finite")
    image = cubes["image"]
    if np.any(np.ptp(image.reshape(-1, image.shape[-1]), axis=0) <= 0):
        problems.append("image is constant in a band")
    for name, names in (("mask_class", CLASSES), ("mask_surface", SURFACES)):
        ids = set(np.unique(masks[name]).tolist())
        if ids - set(range(len(names))) - {NO_LABEL}:
            problems.append(f"{name} has ids that name nothing")
    problems += [f"{name} is not what was written (hash)" for name in changed_files(folder)]
    for annotation in coco["annotations"]:
        seen = masks["mask_instance"] == annotation["instance_id"]
        if not np.array_equal(_rle(annotation["segmentation"]), seen):
            problems.append(f"annotation {annotation['name']} does not match mask_instance")
    return problems


def noise_problems(chip: Mapping[str, Any]) -> list[str]:
    """The bands whose renderer noise is above :data:`NOISE_RATIO` of the sensor's in the
    median sunlit pixel. The run estimates its noise in some bands only; the others are not
    judged, and a chip with no estimate at all is a problem."""
    sunlit = chip["noise"]["sunlit"]
    if not sunlit["pixels"]:
        return []
    known = {
        band: values
        for band, values in sunlit["bands"].items()
        if values["render"] is not None and values["sensor"] is not None
    }
    if not known:
        return ["the noise is not known in any band"]
    return [
        f"{band} nm: render {values['render']:.4f}, sensor {values['sensor']:.4f}"
        for band, values in known.items()
        if values["render"] > NOISE_RATIO * values["sensor"]
    ]


def thumbnail(folder: Path) -> NDArray[np.float64]:
    """``rgb.png`` averaged down to 16 x 16."""
    with Image.open(folder / "rgb.png") as picture:
        small = picture.resize((_THUMBNAIL, _THUMBNAIL), Image.Resampling.BOX)
    return np.asarray(small, np.float64)


def _alike(thumbnails: Mapping[str, NDArray[np.float64]]) -> list[tuple[str, str]]:
    """Pairs of chips whose thumbnails nearly agree, also after a quarter turn."""
    names = list(thumbnails)
    out = []
    for i, a in enumerate(names):
        turns = [np.rot90(thumbnails[a], k) for k in range(4)]
        for b in names[i + 1 :]:
            if min(np.abs(t - thumbnails[b]).mean() for t in turns) < _ALIKE_LEVELS:
                out.append((a, b))
    return out


def chips_of(lines: Sequence[str]) -> int:
    """How many chips the lines of ``release`` or ``fails`` (``id: what``) speak of."""
    return len({line.partition(":")[0] for line in lines})


def set_report(spec: DatasetSpec, chips: Mapping[str, Path]) -> dict[str, Any]:
    """The checks and the statistics of the chips ``{id: folder}`` of one dataset.

    ``fails`` lists what makes the set unusable, ``release`` what keeps it from release
    (the noise rule). The rest are numbers to judge the set by.
    """
    facts = {key: read_json(folder / "chip.json") for key, folder in chips.items()}
    fails = [f"{key}: {p}" for key, folder in chips.items() for p in chip_problems(folder)]
    release = [f"{key}: {p}" for key, chip in facts.items() for p in noise_problems(chip)]

    site_of = {
        n: i
        for i, site in enumerate(bay_sites(spec.car_park.bays.min, spec.car_park.bays.max))
        for n in site
    }
    sites: dict[int, set[str]] = {}
    held = set(spec.held_out_assets)
    for key, chip in facts.items():
        split = chip["split"]
        if chip["recipe"] == "car_park":
            sites.setdefault(site_of[chip["parameters"]["bays"]], set()).add(split)
        models = {
            a["asset_id"]
            for a in read_json(chips[key] / "annotations.json")["annotations"]
            if a["asset_id"] is not None
        }
        if split != "test_assets" and models & held:
            fails.append(f"{key}: held-out model {sorted(models & held)[0]} in {split}")
        if split == "test_assets" and models - held:
            fails.append(f"{key}: model {sorted(models - held)[0]} of training in test_assets")
    fails += [
        f"site {site} is in the splits {', '.join(sorted(found))}"
        for site, found in sorted(sites.items())
        if len(found) > 1
    ]
    thumbnails = {}
    for key, folder in chips.items():
        try:
            thumbnails[key] = thumbnail(folder)
        except (OSError, ValueError):
            continue  # chip_problems has said so
    fails += [f"{a} and {b} look alike" for a, b in _alike(thumbnails)]

    return {
        "chips": len(chips),
        "fails": fails,
        "release": release,
        "splits": _statistics(chips, facts),
        "drawn": _drawn(facts),
    }


def _statistics(chips: Mapping[str, Path], facts: Mapping[str, Any]) -> dict[str, Any]:
    """Per split: chips, vehicles, the shares of classes and surfaces, image percentiles per
    band, and the share of green among the grass."""
    out = {}
    for split in sorted({c["split"] for c in facts.values()}):
        keys = [k for k, c in facts.items() if c["split"] == split]
        classes: Counter[int] = Counter()
        surfaces: Counter[int] = Counter()
        values: list[NDArray[np.float32]] = []
        vehicles = []
        grass = dict.fromkeys((*_GREEN, *_DRY), 0.0)
        for key in keys:
            try:
                for name, counts in (("mask_class", classes), ("mask_surface", surfaces)):
                    found, n = np.unique(read_png(chips[key] / f"{name}.png"), return_counts=True)
                    counts.update(dict(zip(found.tolist(), n.tolist(), strict=True)))
                image = tifffile.imread(chips[key] / "image.tif")
            except (OSError, ValueError, tifffile.TiffFileError):
                continue  # chip_problems has said so
            values.append(image[::4, ::4].reshape(-1, image.shape[-1]))
            vehicles.append(facts[key]["vehicles"])
            for name, share in facts[key]["material_share"].items():
                if name in grass:
                    grass[name] += share
        total = sum(classes.values()) or 1
        all_grass = sum(grass.values())
        percentiles = (
            np.percentile(np.concatenate(values), [1, 50, 99], axis=0).round(4).tolist()
            if values
            else []
        )
        out[split] = {
            "chips": len(keys),
            "vehicles": int(sum(vehicles)),
            "chips_without_vehicles": sum(v == 0 for v in vehicles),
            "class_share": {
                CLASSES[i]: round(n / total, 5)
                for i, n in sorted(classes.items())
                if i < len(CLASSES)
            },
            "surface_share": {
                SURFACES[i]: round(n / total, 5)
                for i, n in sorted(surfaces.items())
                if i < len(SURFACES)
            },
            "image_percentiles_1_50_99": percentiles,
            "green_grass_share": (
                round(sum(grass[n] for n in _GREEN) / all_grass, 4) if all_grass else None
            ),
        }
    return out


def _drawn(facts: Mapping[str, Any]) -> dict[str, Sequence[float]]:
    """The least, median and greatest of each drawn number."""
    values = {
        "gsd_m": [c["view"]["gsd_m"] for c in facts.values()],
        "off_nadir_deg": [c["view"]["off_nadir_deg"] for c in facts.values()],
        "solar_zenith_deg": [c["sun"]["solar_zenith_deg"] for c in facts.values()],
        "aod_550nm": [c["air"]["aod_550nm"] for c in facts.values()],
    }
    return {
        name: [float(np.min(v)), float(np.median(v)), float(np.max(v))]
        for name, v in values.items()
        if v
    }
