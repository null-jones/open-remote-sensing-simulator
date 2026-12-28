"""Whether chips, and a set of chips, are usable.

A chip fails to be usable when a file cannot be read, a value is not finite, the image is
constant, or the masks and annotations disagree. A set fails when a site or a seed is in two
splits, a held-out vehicle model is seen in training, or two chips are the same scene or the
same picture. The noise rule (:mod:`orss.factory.noise`) does not fail a build: it says whether
the set may be released.

The hashes find damage and mistakes. They do not stop a forger, who rewrites the manifest too.
"""

import csv
import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from numpy.typing import NDArray
from PIL import Image

from orss.factory.chip import INSTANCES_NAME, value_digest
from orss.factory.draws import fill_warning
from orss.factory.labels import CLASSES, INSTANCE_CLASSES, NO_LABEL, SURFACES
from orss.factory.noise import HELD, MIN_PIXELS, NOISE_LIMIT, REGIONS, region_name
from orss.factory.site import overlaps
from orss.factory.spec import DatasetSpec, bay_sites
from orss.truth.instances import Instances, instance_statistics

__all__ = [
    "CHECKED_FILES",
    "ChipNoise",
    "changed_files",
    "chip_noise",
    "chip_problems",
    "chips_of",
    "damaged_files",
    "file_digests",
    "hash_record",
    "is_for_release",
    "noise_problems",
    "read_json",
    "read_png",
    "set_report",
    "thumbnail",
]

CHECKED_FILES = ("chip.json", "annotations.json", "attributions.json", "ATTRIBUTION.md")
"""The files of a chip that are hashed byte for byte; the images are hashed by their values,
in ``chip.json``."""
# the chips of a named sensor also have image.npz and dn.tif (digital numbers where it has them)
_ADDED_FILES = (
    INSTANCES_NAME,
    "image.npz",
    "dn.tif",
)  # hashed like CHECKED_FILES where a chip has them
_THUMBNAIL = 16
_COARSE = 4
_ALIKE_LEVELS = 2.0  # mean difference of 8-bit levels between two thumbnails; chosen
_TIFFS = ("image", "radiance", "surface_reflectance", "shadow")
_PNGS = ("mask_class", "mask_surface", "mask_instance", "rgb")
_GREEN = ("grass_lush", "grass_thin", "grass_leaf", "grass_herb")
_DRY = ("grass_dry", "thatch")
_IDS_PER_IMAGE = 65536
#: what a damaged or edited file can raise while it is read and used
_DAMAGE = (
    OSError,
    ValueError,
    KeyError,
    TypeError,
    IndexError,
    AttributeError,
    tifffile.TiffFileError,
    csv.Error,  # a field over the reader's limit; not a ValueError
)


def read_png(path: Path) -> NDArray[Any]:
    with Image.open(path) as picture:
        return np.array(picture)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _rle(segmentation: Mapping[str, Any]) -> NDArray[np.bool_]:
    values = np.concatenate([np.full(n, i % 2 == 1) for i, n in enumerate(segmentation["counts"])])
    rows, columns = segmentation["size"]
    return values.reshape(rows, columns, order="F")


def file_digests(folder: Path) -> dict[str, str]:
    """SHA-256 of the bytes of each of :data:`CHECKED_FILES`, and of ``instances.csv`` in the
    chips that have one."""
    names = [*CHECKED_FILES, *(n for n in _ADDED_FILES if (folder / n).is_file())]
    return {n: hashlib.sha256((folder / n).read_bytes()).hexdigest() for n in names}


def hash_record(folder: Path) -> Path:
    """Where the hashes of a cached chip's files are kept: beside its folder."""
    return folder.with_name(f"{folder.name}.files.json")


def damaged_files(folder: Path) -> list[str]:
    """What is wrong with a cached chip: files that differ from :func:`hash_record` or whose
    values differ from ``chip.json``'s; empty if the chip can be used again."""
    try:
        wanted = read_json(hash_record(folder))
        found = file_digests(folder)
        wrong = [n for n in sorted({*found, *wanted}) if found.get(n) != wanted.get(n)]
    except _DAMAGE:
        return ["the record of its files"]
    return wrong + changed_files(folder)


def stray_files(folder: Path) -> list[str]:
    """What lies in a chip's folder that no chip has. Names that start with a dot (a file
    browser's own) are left alone, and are not copied into a dataset."""
    wanted = {*CHECKED_FILES, *_ADDED_FILES, *(f"{n}.tif" for n in _TIFFS), "abundance.npy"}
    wanted |= {f"{n}.png" for n in _PNGS}
    return sorted(
        p.name for p in folder.iterdir() if p.name not in wanted and not p.name.startswith(".")
    )


def changed_files(folder: Path) -> list[str]:
    """The files of a chip whose values are not those hashed in its ``chip.json``: edited,
    missing or unreadable."""
    try:
        chip = read_json(folder / "chip.json")
        hashes = dict(chip["sha256_of_values"])
    except _DAMAGE:
        return ["chip.json"]
    out = stray_files(folder)
    for name in (*_TIFFS, "abundance", *_PNGS):
        try:
            if name in _TIFFS:
                path = folder / f"{name}.tif"
                data = tifffile.imread(path)
            elif name == "abundance":
                path = folder / "abundance.npy"
                data = np.load(path)  # refuses pickles
            else:
                path = folder / f"{name}.png"
                data = read_png(path)
            if value_digest(data) != hashes[name]:
                out.append(path.name)
        except _DAMAGE:
            out.append(name)
    return out + _changed_named_files(folder, chip, hashes)


def _changed_named_files(
    folder: Path, chip: Mapping[str, Any], hashes: Mapping[str, str]
) -> list[str]:
    """``dn.tif`` and ``image.npz``, which only the chips of a named sensor have."""
    out: list[str] = []
    if "dn" in hashes:
        try:
            if value_digest(tifffile.imread(folder / "dn.tif")) != hashes["dn"]:
                out.append("dn.tif")
        except _DAMAGE:
            out.append("dn.tif")
    if "fwhm_nm" in chip:
        try:
            with np.load(folder / "image.npz") as held:  # refuses pickles
                same = value_digest(held["image"]) == hashes["image"] and all(
                    held[name].tolist() == chip[key]
                    for name, key in (
                        ("wavelength_nm", "bands_nm"),
                        ("fwhm_nm", "fwhm_nm"),
                        ("band_names", "band_names"),
                        ("gsd_m", "band_gsd_m"),
                    )
                )
            if not same:
                out.append("image.npz")
        except _DAMAGE:
            out.append("image.npz")
    return out


def chip_problems(folder: Path) -> list[str]:
    """What is wrong with the files of one chip; empty if nothing is."""
    try:
        return _chip_problems(folder)
    except _DAMAGE as exc:
        return [f"a file cannot be read: {type(exc).__name__}: {exc}"]


def _chip_problems(folder: Path) -> list[str]:
    chip = read_json(folder / "chip.json")
    coco = read_json(folder / "annotations.json")
    shape = (chip["rows"], chip["columns"])
    cubes = {name: tifffile.imread(folder / f"{name}.tif") for name in _TIFFS}
    abundance = np.load(folder / "abundance.npy")
    masks = {name: read_png(folder / f"{name}.png") for name in _PNGS}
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
    flat = np.ptp(image.reshape(-1, image.shape[-1]), axis=0) <= 0
    # a band the air closes may be one value without sensor noise
    flat[np.asarray(chip.get("bands_without_ground", ()), int)] = False
    if np.any(flat):
        problems.append("image is constant in a band")
    for name, names in (("mask_class", CLASSES), ("mask_surface", SURFACES)):
        ids = set(np.unique(masks[name]).tolist())
        if ids - set(range(len(names))) - {NO_LABEL}:
            problems.append(f"{name} has ids that name nothing")
    problems += [f"{name} is not what was written (hash)" for name in changed_files(folder)]
    if chip.get("format_version", 1) >= 2:
        seen = instance_statistics(masks["mask_instance"])
        problems += _table_problems(folder, chip, coco, seen)
    return problems + _label_problems(chip, coco, masks["mask_instance"], masks["mask_class"])


def _table_problems(
    folder: Path, chip: Mapping[str, Any], coco: Mapping[str, Any], seen: Instances
) -> list[str]:
    """What in ``instances.csv`` does not follow from the mask."""
    with (folder / INSTANCES_NAME).open(encoding="utf-8", newline="") as table:
        rows = list(csv.DictReader(table))
    numbers = list(range(1, len(seen.ids) + 1))
    if seen.ids.tolist() != numbers:
        return ["mask_instance does not number the instances from 1"]
    problems = []
    if [int(r["number"]) for r in rows] != numbers or [
        int(r["pixels"]) for r in rows
    ] != seen.counts.tolist():
        return ["instances.csv does not list the instances of mask_instance and their pixels"]
    if chip["seen_instances"] != len(rows):
        problems.append("chip.json counts other instances than instances.csv")
    for annotation in coco["annotations"]:
        number = annotation["instance_id"]
        row = rows[number - 1] if 1 <= number <= len(rows) else None
        if row is None or (row["name"], int(row["instance_id"])) != (
            annotation["name"],
            annotation["scene_instance_id"],
        ):
            problems.append(f"annotation {annotation['name']}: instances.csv says otherwise")
    return problems


def _label_problems(
    chip: Mapping[str, Any],
    coco: Mapping[str, Any],
    instance: NDArray[Any],
    classes: NDArray[Any],
) -> list[str]:
    """What in ``annotations.json`` does not follow from the masks."""
    seen = instance_statistics(instance)
    problems = []
    image = {
        "id": chip["image_id"],
        "file_name": "rgb.png",
        "width": chip["columns"],
        "height": chip["rows"],
    }
    if coco["images"] != [image]:
        problems.append("annotations.json does not describe this image")
    annotated = []
    for annotation in coco["annotations"]:
        name, number = annotation["name"], annotation["instance_id"]
        annotated.append(number)
        place = seen.place(number)
        # run lengths written another way than ours are compared pixel by pixel
        if place is None or (
            annotation["segmentation"] != seen.rle(place)
            and not np.array_equal(_rle(annotation["segmentation"]), instance == number)
        ):
            problems.append(f"annotation {name} does not match mask_instance")
            continue
        if annotation["bbox"] != seen.boxes[place].tolist():
            problems.append(f"annotation {name}: its box is not the mask's")
        if not annotation["area"] == annotation["visible_px"] == int(seen.counts[place]):
            problems.append(f"annotation {name}: its area is not the mask's")
        if (
            annotation["image_id"] != chip["image_id"]
            or annotation["id"] != chip["image_id"] * _IDS_PER_IMAGE + number
        ):
            problems.append(f"annotation {name}: its ids are wrong")
    annotated_set = set(annotated)
    if len(annotated_set) != len(annotated):
        problems.append("an object is annotated twice")
    listed = chip.get("instances", chip["vehicles"])  # chips of before had vehicles only
    if listed != len(annotated):
        problems.append(f"{len(annotated)} annotations for {listed} objects")
    of_instance = np.maximum(instance, 0).astype(np.int64)
    for name in INSTANCE_CLASSES:
        own = classes == CLASSES.index(name)
        of_class = np.bincount(of_instance[own], minlength=int(of_instance.max(initial=0)) + 1)
        for number, pixels in zip(seen.ids.tolist(), seen.counts.tolist(), strict=True):
            # a pixel may be one object's in class and another's in instance; an object that
            # is mostly of the class is of it
            if number not in annotated_set and of_class[number] / pixels > 0.5:
                problems.append(f"the {name} of instance {number} has no annotation")
    return problems


@dataclass(frozen=True)
class ChipNoise:
    """The noise rule on one chip."""

    lines: list[str]
    """Why the chip keeps the set from release."""
    state: str
    """``"met"``, ``"above"``, ``"unknown"`` or ``"none"`` (the sensor has no noise)."""
    judged: set[str]
    unjudged: set[str]
    recipe: str
    ratios: dict[str, tuple[float, str]]
    """By region that has pixels enough: the worst band's noise over the sensor's, and it."""


def chip_noise(chip: Mapping[str, Any]) -> ChipNoise:
    """The noise rule (:mod:`orss.factory.noise`) on a chip's record."""
    recipe = str(chip["recipe"])
    if chip.get("sensor_noise") == "none":  # nothing to compare the renderer's noise with
        return ChipNoise([], "none", set(), set(), recipe, {})
    ratios: dict[str, tuple[float, str]] = {}
    lines: list[str] = []
    judged: set[str] = set()
    for region in REGIONS:
        if (record := chip["noise"].get(region)) is None:
            continue  # a chip of an earlier version, without this region
        least = 1 if region == "sunlit_ground" else MIN_PIXELS
        if record["pixels"] < least:
            continue
        for band, values in record["bands"].items():
            # a region that keeps a set back is judged by the root mean square: the median
            # reads far too low where few paths carry the noise
            figure = "render_rms" if region in HELD[recipe] else "render"
            if values[figure] is None or not values["sensor"]:
                continue
            judged.add(band)
            ratio = values[figure] / values["sensor"]
            if ratio > ratios.get(region, (0.0, ""))[0]:
                ratios[region] = (ratio, band)
            if ratio > NOISE_LIMIT and region in HELD[recipe]:
                lines.append(
                    f"{region_name(region)}, {band} nm: render {values[figure]:.4f}, "
                    f"sensor {values['sensor']:.4f}"
                )
    bands = set(chip["noise"]["sunlit_ground"]["bands"])
    if "sunlit_ground" not in ratios:
        why = (
            "the noise is not known in any band"
            if chip["noise"]["sunlit_ground"]["pixels"]
            else "the noise is not known: no sunlit ground"
        )
        return ChipNoise([why, *lines], "unknown", judged, bands - judged, recipe, ratios)
    return ChipNoise(lines, "above" if lines else "met", judged, bands - judged, recipe, ratios)


def noise_problems(chip: Mapping[str, Any]) -> list[str]:
    """Why a chip keeps the set from release: the regions and bands whose renderer noise is
    above the limit (:data:`~orss.factory.noise.NOISE_LIMIT` of the sensor's), or that nothing
    can be judged. The run measures its noise in some bands only; the others are not judged."""
    return chip_noise(chip).lines


def _noise_regions(noise: Mapping[str, ChipNoise]) -> dict[str, dict[str, dict[str, Any]]]:
    """By recipe and region: the chips that have it, those above the sensor's noise, the
    lowest and highest ratio, the band of the highest, and whether it holds the set back."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for recipe in sorted({n.recipe for n in noise.values()}):
        for region in REGIONS:
            found = [n.ratios[region] for n in noise.values() if n.recipe == recipe
                     and region in n.ratios]  # fmt: skip
            if not found:
                continue
            worst, band = max(found)
            out.setdefault(recipe, {})[region] = {
                "chips": len(found),
                "above": sum(ratio > NOISE_LIMIT for ratio, _ in found),
                "lowest": round(min(ratio for ratio, _ in found), 2),
                "highest": round(worst, 2),
                "highest_band_nm": band,
                "holds_back": region in HELD[recipe],
            }
    return out


def thumbnail(folder: Path) -> NDArray[np.float64]:
    """``rgb.png`` averaged down to 16 x 16."""
    with Image.open(folder / "rgb.png") as picture:
        small = picture.resize((_THUMBNAIL, _THUMBNAIL), Image.Resampling.BOX)
    return np.asarray(small.convert("RGB"), np.float64)


def _same_pictures(thumbnails: Mapping[str, NDArray[np.float64]]) -> list[tuple[str, str]]:
    """Pairs of chips whose thumbnails nearly agree, also after a quarter turn.

    Only near-identical pictures: a copy 5 % brighter, shifted by about a metre, mirrored or
    turned by 10 degrees passes. Two thumbnails within the limit have means and block means
    within it too (the mean of absolute differences is at least the difference of means), so
    most pairs are never compared in full.
    """
    names = sorted(thumbnails)
    if len(names) < 2:
        return []
    full = np.stack([thumbnails[n] for n in names]).astype(np.float32)
    block = _THUMBNAIL // _COARSE
    coarse = full.reshape(len(names), _COARSE, block, _COARSE, block, 3).mean(axis=(2, 4))
    means = full.mean(axis=(1, 2, 3))
    order = np.argsort(means, kind="stable")
    ordered = means[order]
    found = set()
    for place, i in enumerate(order):
        end = np.searchsorted(ordered, ordered[place] + _ALIKE_LEVELS, side="right")
        others = order[place + 1 : end]
        for turn in range(4):
            if not others.size:
                break
            near = others[
                np.abs(coarse[others] - np.rot90(coarse[i], turn)).mean(axis=(1, 2, 3))
                < _ALIKE_LEVELS
            ]
            same = near[
                np.abs(full[near] - np.rot90(full[i], turn)).mean(axis=(1, 2, 3)) < _ALIKE_LEVELS
            ]
            found |= {(min(i, j), max(i, j)) for j in same.tolist()}
    return [(names[i], names[j]) for i, j in sorted(found)]


def chips_of(lines: Sequence[str]) -> int:
    """How many chips the lines of ``release`` or ``fails`` (``id: what``) speak of."""
    return len({line.partition(":")[0] for line in lines})


def _read_chip(folder: Path) -> dict[str, Any]:
    """What the set's checks and statistics need of one chip."""
    chip = read_json(folder / "chip.json")
    annotations = read_json(folder / "annotations.json")["annotations"]
    annotated = {a["asset_id"] for a in annotations if a["asset_id"] is not None}
    instances = Counter(
        INSTANCE_CLASSES[a["category_id"] - 1]
        for a in annotations
        if 0 < a["category_id"] <= len(INSTANCE_CLASSES)
    )
    # every model of the scene, also one that no pixel shows
    placed = {
        str(a.get("path", "")).split("/")[-1].rsplit(".", 1)[0] for a in chip["run"]["assets"] or ()
    }
    counts = {}
    for name in ("mask_class", "mask_surface"):
        found, n = np.unique(read_png(folder / f"{name}.png"), return_counts=True)
        counts[name] = dict(zip(found.tolist(), n.tolist(), strict=True))
    image = tifffile.imread(folder / "image.tif")
    return {
        "id": chip["id"],
        "seen_m": chip["parameters"].get("seen_m"),
        "placed_seen": chip["parameters"].get("placed_seen", []),
        "image_id": chip["image_id"],
        "split": str(chip["split"]),
        "recipe": str(chip["recipe"]),
        "parameters": dict(chip["parameters"]),
        "seed": chip["parameters"]["seed"],
        "bays": chip["parameters"].get("bays"),
        "annotated": annotated,
        "instances": instances,
        "placed": placed,
        "noise": chip_noise(chip),
        "vehicles": int(chip["vehicles"]),
        "other_class": int(chip["vehicle_pixels_of_another_class"]),
        "material_share": {str(k): float(v) for k, v in chip["material_share"].items()},
        "classes": counts["mask_class"],
        "surfaces": counts["mask_surface"],
        "values": image[::4, ::4].reshape(-1, image.shape[-1]),
        "drawn": {
            "gsd_m": float(chip["view"]["gsd_m"]),
            "off_nadir_deg": float(chip["view"]["off_nadir_deg"]),
            "solar_zenith_deg": float(chip["sun"]["solar_zenith_deg"]),
            "aod_550nm": float(chip["air"]["aod_550nm"]),
        },
        "thumbnail": thumbnail(folder),
    }


def _shared_ground(chips: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Site chips of different splits that see the same ground."""
    seen = sorted(
        (min(p[0] for p in c["seen_m"]), max(p[0] for p in c["seen_m"]), key, c)
        for key, c in chips.items()
        if c.get("seen_m")
    )
    fails = []
    for i, (_, east, key, chip) in enumerate(seen):
        for west, _, other, found in seen[i + 1 :]:
            if west >= east:
                break
            if chip["split"] != found["split"] and overlaps(chip["seen_m"], found["seen_m"]):
                fails.append(
                    f"{key} ({chip['split']}) and {other} ({found['split']}) see the same ground"
                )
    return fails


def _placed_in_two_splits(chips: Mapping[str, Mapping[str, Any]]) -> dict[str, list[str]]:
    """The hand-placed objects of a site that chips of more than one split see."""
    seen: dict[str, set[str]] = {}
    for chip in chips.values():
        for name in chip["placed_seen"]:
            seen.setdefault(str(name), set()).add(chip["split"])
    return {name: sorted(splits) for name, splits in sorted(seen.items()) if len(splits) > 1}


def _split_problems(spec: DatasetSpec, chips: Mapping[str, Mapping[str, Any]]) -> list[str]:
    fails = []
    held = set(spec.held_out_assets)
    site_of = {
        n: i
        for i, site in enumerate(bay_sites(spec.car_park.bays.min, spec.car_park.bays.max))
        for n in site
    }
    sites: dict[int, set[str]] = {}
    yards: dict[int, set[str]] = {}
    seeds: dict[tuple[str, int], set[str]] = {}
    scenes: dict[str, list[str]] = {}
    for key, chip in chips.items():
        split, recipe = chip["split"], chip["recipe"]
        if chip["id"] != key:
            fails.append(f"{key}: chip.json says it is {chip['id']}")
        if chip["image_id"] != (int(key) if key.isdigit() else None):
            fails.append(f"{key}: its image id is not its number")
        if recipe == "car_park" and chip["bays"] in site_of:
            sites.setdefault(site_of[chip["bays"]], set()).add(split)
        # a terminal's block grid; chips of before have none
        if recipe == "terminal" and "site" in chip["parameters"]:
            yards.setdefault(chip["parameters"]["site"], set()).add(split)
        seeds.setdefault((recipe, chip["seed"]), set()).add(split)
        scene = json.dumps([recipe, chip["parameters"]], sort_keys=True)
        scenes.setdefault(scene, []).append(key)
        seen = chip["annotated"] | (chip["placed"] & held)
        if split != "test_assets" and seen & held:
            fails.append(f"{key}: held-out model {sorted(seen & held)[0]} in {split}")
        if split == "test_assets" and chip["annotated"] - held:
            fails.append(f"{key}: model {sorted(chip['annotated'] - held)[0]} of training in "
                         "test_assets")  # fmt: skip
    fails += [
        f"site {site} is in the splits {', '.join(sorted(found))}"
        for site, found in sorted(sites.items())
        if len(found) > 1
    ]
    fails += [
        f"terminal site {site} is in the splits {', '.join(sorted(found))}"
        for site, found in sorted(yards.items())
        if len(found) > 1
    ]
    fails += [
        f"the {recipe} seed {seed} is in the splits {', '.join(sorted(found))}"
        for (recipe, seed), found in sorted(seeds.items())
        if len(found) > 1
    ]
    fails += [f"{', '.join(keys)} are the same scene" for keys in scenes.values() if len(keys) > 1]
    return fails + _shared_ground(chips)


def is_for_release(report: Mapping[str, Any]) -> bool:
    """Whether a set may be released: complete, no check failed, no chip too noisy and no
    input of the chips limited. The one place that decides it; ``check.json`` states it as
    ``for_release``, and the command and the job report what it states."""
    return bool(report["complete"]) and not (
        report["fails"] or report["release"] or report["warnings"]
    )


def set_report(spec: DatasetSpec, chips: Mapping[str, Path]) -> dict[str, Any]:
    """The checks and the statistics of the chips ``{id: folder}`` of one dataset.

    ``fails`` lists what makes the set unusable, ``release`` what keeps it from release
    (the noise rule), ``noise`` how that rule was judged. The rest are numbers to judge the
    set by. A damaged chip is reported and left out of the numbers.
    """
    fails = [f"{key}: {p}" for key, folder in chips.items() for p in chip_problems(folder)]
    read: dict[str, dict[str, Any]] = {}
    for key, folder in chips.items():
        try:
            read[key] = _read_chip(folder)
        except _DAMAGE as exc:
            fails.append(f"{key}: left out of the statistics: {type(exc).__name__}: {exc}")
    fails += _split_problems(spec, read)
    # chips of one site may look alike (plain ground): their ground is checked instead
    pictures = _same_pictures({k: c["thumbnail"] for k, c in read.items() if c["recipe"] != "site"})
    fails += [f"{a} and {b} are the same picture" for a, b in pictures]
    site = {"objects_in_two_splits": _placed_in_two_splits(read)} if spec.recipe == "site" else {}
    noise = {k: c["noise"] for k, c in read.items()}
    judged = {band for n in noise.values() for band in n.judged}
    unjudged = {band for n in noise.values() for band in n.unjudged} - judged
    unfilled = fill_warning(spec)
    return {
        **site,
        # not a fault: the set may be released
        **({"fill_warning": unfilled} if unfilled else {}),
        "chips": len(chips),
        "fails": fails,
        "release": [f"{key}: {line}" for key, n in noise.items() for line in n.lines],
        "noise": {
            "judged_bands_nm": sorted(judged, key=float),
            "unjudged_bands_nm": sorted(unjudged, key=float),
            "chips_above": sum(n.state == "above" for n in noise.values()),
            "chips_unknown": sum(n.state == "unknown" for n in noise.values()),
            "regions": _noise_regions(noise),
        },
        "vehicle_pixels_of_another_class": sum(c["other_class"] for c in read.values()),
        "splits": _statistics(read),
        "drawn": _drawn(read),
    }


def _statistics(chips: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Per split: chips, vehicles, the shares of classes and surfaces, image percentiles per
    band, and the share of green among the grass."""
    out = {}
    for split in sorted({c["split"] for c in chips.values()}):
        here = [c for c in chips.values() if c["split"] == split]
        classes: Counter[int] = Counter()
        surfaces: Counter[int] = Counter()
        grass = dict.fromkeys((*_GREEN, *_DRY), 0.0)
        for chip in here:
            classes.update(chip["classes"])
            surfaces.update(chip["surfaces"])
            for name, share in chip["material_share"].items():
                if name in grass:
                    grass[name] += share
        total = sum(classes.values()) or 1
        instances: Counter[str] = Counter()
        for chip in here:
            instances.update(chip["instances"])
        all_grass = sum(grass.values())
        values = [c["values"] for c in here]
        bands = {v.shape[1] for v in values}
        out[split] = {
            "chips": len(here),
            "vehicles": sum(c["vehicles"] for c in here),
            "chips_without_vehicles": sum(c["vehicles"] == 0 for c in here),
            "instances": {n: instances[n] for n in INSTANCE_CLASSES},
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
            "image_percentiles_1_50_99": (
                np.percentile(np.concatenate(values), [1, 50, 99], axis=0).round(4).tolist()
                if len(bands) == 1
                else []
            ),
            "green_grass_share": (
                round(sum(grass[n] for n in _GREEN) / all_grass, 4) if all_grass else None
            ),
        }
    return out


def _drawn(chips: Mapping[str, Mapping[str, Any]]) -> dict[str, Sequence[float]]:
    """The least, median and greatest of each drawn number."""
    names = ("gsd_m", "off_nadir_deg", "solar_zenith_deg", "aod_550nm")
    return {
        name: [float(f(v)) for f in (np.min, np.median, np.max)]
        for name in names
        if (v := [c["drawn"][name] for c in chips.values()])
    }
