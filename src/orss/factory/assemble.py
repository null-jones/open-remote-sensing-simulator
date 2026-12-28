"""The dataset folder made from finished chips: annotations per split, manifest, contact
sheet and card."""

import json
import os
import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from orss import _os
from orss._site import doc_url
from orss.factory.checks import (
    file_digests,
    is_for_release,
    read_json,
    read_png,
    set_report,
)
from orss.factory.chip import OPAQUE_GROUND_SHARE, draw_overlay
from orss.factory.draws import fill_warning
from orss.factory.labels import CLASSES, INSTANCE_CLASSES, SURFACES
from orss.factory.noise import MIN_PIXELS, NOISE_LIMIT, region_name
from orss.factory.sensor import preset_assumptions, preset_licence
from orss.factory.spec import SPLITS, ChipSensor, DatasetSpec
from orss.instrument.spec.models import MtfBlur, PartsBlur, SensorSpec
from orss.io import SpectrumSource, group_sources

__all__ = [
    "CARD_NAME",
    "LIMITS",
    "assemble",
    "band_statistics",
    "card",
    "contact_sheet",
    "manifest_entry",
    "noise_summary",
    "split_annotations",
]

CARD_NAME = "README.md"
_SHEET_COLUMNS = 5
_SHEET_MOST = 40
_SHEET_PX = 256

LIMITS = (
    "Nothing beyond the site: outside a car park or lawn it is bare ground of one material; "
    "outside a container terminal the ground has no class and no surface.",
    "Seasons move the sun and the air only; plants look the same all year.",
    "Car paint and glass are flat; the turf's blotches are uniform.",
    "The look of a car park near condition 0.9 is not checked against photographs.",
    "Surfaces are Lambertian; the surroundings are one mean reflectance; the ground is flat.",
    "Bright litter under trees is labelled grass or vegetation.",
    "Only car parks, lawns and container terminals. Hand-drawn (illustrative) spectra stand in "
    "for several materials. Nothing is validated against field data.",
    "Thin lines rarely have the largest share of a pixel, so mask_surface.png mostly lacks "
    "them; abundance.npy keeps their share.",
    "abundance.npy and mask_surface.png are by surface, not by class: water and containers' "
    "paint have their own, but hulls and glass are among other. No shares by class are given.",
)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )


def _link(source: str, target: str) -> None:
    try:
        os.link(source, target)
    except OSError:  # another file system, or one without hard links
        shutil.copy2(source, target)


def split_annotations(chips: Mapping[str, Path]) -> dict[str, dict[str, Any]]:
    """The COCO file of each split that has chips, from the chips ``{id: folder}``."""
    images: dict[str, list[dict[str, Any]]] = {}
    annotations: dict[str, list[dict[str, Any]]] = {}
    for key, folder in sorted(chips.items()):
        split = read_json(folder / "chip.json")["split"]
        coco = read_json(folder / "annotations.json")
        images.setdefault(split, []).extend(
            {**i, "file_name": f"chips/{key}/{i['file_name']}"} for i in coco["images"]
        )
        annotations.setdefault(split, []).extend(coco["annotations"])
    return {
        split: {
            "images": images[split],
            "annotations": annotations[split],
            "categories": [{"id": i, "name": n} for i, n in enumerate(INSTANCE_CLASSES, 1)],
        }
        for split in SPLITS
        if split in images
    }


#: what each source licence asks, in a line; not legal advice
_TERMS = {
    "CC0-1.0": "nothing (public domain dedication).",
    "CC-BY-4.0": "credit the author, link the licence and say what was changed.",
    "ODC-By-1.0": "credit the source wherever the data, or works made from it, are used publicly.",
    "LicenseRef-EcoSIS-CC-BY": "credit the authors (CC-BY; no version is stated).",
    "LicenseRef-USGS-PublicDomain": "nothing (U.S. Government work); USGS asks to be credited.",
    "LicenseRef-NASA-EOSDIS-Open": "nothing (openly shared, without restriction).",
    "LicenseRef-ECOSTRESS-Terms": "free to use under the terms at https://speclib.jpl.nasa.gov; "
    "cite its publications wherever the spectra, or results derived from them, are published.",
    "MPL-2.0": "the files that hold the spectra stay under MPL-2.0, with its notice.",
    "none": "no source states terms.",
}


def manifest_entry(key: str, folder: Path) -> dict[str, Any]:
    """The line of ``manifest.jsonl`` for the chip in ``folder``."""
    chip = read_json(folder / "chip.json")
    entry = {
        "id": key,
        "split": chip["split"],
        "recipe": chip["recipe"],
        "input_documents_hash": chip["run"]["input_documents_hash"],
        "sha256_of_values": chip["sha256_of_values"],
        "sha256_of_files": file_digests(folder),
    }
    if chip["recipe"] == "site":
        entry["drawn"] = _drawn_of(chip)
    return entry


def _drawn_of(chip: Mapping[str, Any]) -> dict[str, Any]:
    """What was drawn for a chip of a site."""
    parameters = chip["parameters"]
    names = parameters["drawn"]
    out: dict[str, Any] = {
        "drawn": names,
        "centre_m": parameters["centre_m"],
        "view": {k: v for k, v in chip["view"].items() if k not in ("offset_share", "at_quay")},
        "render_seed": chip["render_seed"],
    }
    out |= {name: chip[name] for name in ("sun", "air") if name in names}
    if "scatter" in names:
        out["scatter_seeds"] = parameters["scatter_seeds"]
    return out


def assemble(
    spec: DatasetSpec,
    chips: Mapping[str, Path],
    out: Path,
    *,
    failures: Sequence[Mapping[str, Any]] = (),
    wanted: int,
    link: bool = False,
    sources: Mapping[str, str] | None = None,
    warnings: Sequence[str] = (),
    stopped: str = "",
) -> dict[str, Any]:
    """Write the dataset of the chips ``{id: folder}`` into the existing empty folder ``out``:
    the chips (copies; with ``link``, hard links to the given files),
    ``annotations/<split>.json``, ``manifest.jsonl``, ``failures.jsonl``, ``contact_sheet.png``,
    ``README.md`` and ``check.json``.

    Returns:
        The content of ``check.json`` (:func:`~orss.factory.checks.set_report`), with
        ``complete`` true if all ``wanted`` chips are there.
    """
    (out / "chips").mkdir()
    (out / "annotations").mkdir()
    linked = {}
    for key, folder in sorted(chips.items()):
        linked[key] = out / "chips" / key
        shutil.copytree(
            folder,
            linked[key],
            copy_function=_link if link else _os.clone_or_copy,
            ignore=shutil.ignore_patterns(".*"),
        )
    for split, coco in split_annotations(linked).items():
        _write_json(out / "annotations" / f"{split}.json", coco)
    with (out / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as manifest:
        for key, folder in linked.items():
            manifest.write(json.dumps(manifest_entry(key, folder), sort_keys=True) + "\n")
    with (out / "failures.jsonl").open("w", encoding="utf-8", newline="\n") as failed:
        for failure in failures:
            failed.write(json.dumps(failure, sort_keys=True) + "\n")
    report = set_report(spec, linked)
    report["complete"] = len(linked) == wanted and not failures
    report["warnings"] = list(warnings)
    report["stopped"] = stopped
    report["for_release"] = is_for_release(report)
    _write_json(out / "check.json", report)
    if linked:
        contact_sheet(linked).save(out / "contact_sheet.png")
    (out / CARD_NAME).write_text(
        card(spec, linked, report, sources or {}, warnings), encoding="utf-8", newline="\n"
    )
    return report


def contact_sheet(chips: Mapping[str, Path]) -> Image.Image:
    """Up to 40 chips, evenly spread, with their vehicle boxes, in rows of five."""
    keys = sorted(chips)
    step = max(1, -(-len(keys) // _SHEET_MOST))
    pictures = []
    for key in keys[::step]:
        folder = chips[key]
        rgb = read_png(folder / "rgb.png")
        instance = read_png(folder / "mask_instance.png")
        vehicles = read_json(folder / "annotations.json")["annotations"]
        # small chips are enlarged, so that the boxes and numbers do not cover the cars
        picture = draw_overlay(
            rgb, vehicles, instance, scale=max(1, round(_SHEET_PX / rgb.shape[1]))
        )
        ImageDraw.Draw(picture).text((3, picture.height - 12), key, fill=(255, 255, 255))
        pictures.append(picture)
    columns = min(_SHEET_COLUMNS, len(pictures))
    width, height = pictures[0].size
    sheet = Image.new("RGB", (columns * width, -(-len(pictures) // columns) * height))
    for i, picture in enumerate(pictures):
        sheet.paste(picture, ((i % columns) * width, (i // columns) * height))
    return sheet


def _credits(
    chips: Mapping[str, Path],
) -> tuple[list[str], list[SpectrumSource], list[str], list[str]]:
    assets: set[str] = set()
    used: set[str] = set()
    spectra: set[SpectrumSource] = set()
    notices: set[str] = set()
    licences: set[str] = set()
    for folder in chips.values():
        found = read_json(folder / "attributions.json")
        for a in found["assets"]:
            licence = str(a.get("licence"))
            licences.add(licence)
            url = f" ({a['licence_url']})" if a.get("licence_url") else ""
            changed = (
                ". Changed for ORSS; the chip's ATTRIBUTION.md says how"
                if licence.startswith("CC-BY")
                else ""
            )
            assets.add(
                f"{a.get('title')} by {a.get('author')}, {licence}{url}, "
                f"{a.get('source_url')}{changed}"
            )
        for s in found["spectra"]:
            used.add(str(s["id"]).partition(":")[0])
            licences.add(str(s["license"]))
            spectra.add(SpectrumSource(s["id"], s["license"], s["citation"]))
    for folder in chips.values():
        for c in read_json(folder / "attributions.json")["collections"]:
            # only the libraries that a spectrum of this set came from are due
            if (notice := c.get("notice")) and used.intersection(c.get("collections", [])):
                notices.add(str(notice))
    return sorted(assets), list(spectra), sorted(notices), sorted(licences)


def _hand_drawn(records: Sequence[Mapping[str, Any]]) -> list[str]:
    return sorted(
        {
            name
            for chip in records
            for name, share in chip["material_share"].items()
            if name.startswith("illustrative_") and share > 0
        }
    )


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _span(values: Sequence[float]) -> str:
    if not values:
        return "not estimated"
    low, high = f"{min(values):.2f}", f"{max(values):.2f}"
    return low if low == high else f"{low} to {high}"


def _noise_lines(report: Mapping[str, Any]) -> list[str]:
    noise = report["noise"]
    rows = [
        f"| {region_name(recipe)} | {region_name(region)} | {found['chips']} | "
        f"{found['above']} | {found['lowest']:.2f} to {found['highest']:.2f} "
        f"({found['highest_band_nm']} nm) | {'yes' if found['holds_back'] else 'no'} |"
        for recipe, regions in noise["regions"].items()
        for region, found in regions.items()
    ]
    accepted = [
        f"{region_name(recipe)} {region_name(region)} (up to {found['highest']:.1f} times)"
        for recipe, regions in noise["regions"].items()
        for region, found in regions.items()
        if found["above"] and not found["holds_back"]
    ]
    return [
        "Renderer noise divided by the sensor's noise, median pixel of a region, worst judged "
        "band of a chip. It is measured from four independent sets of samples in the bands "
        f"{', '.join(noise['judged_bands_nm']) or 'none'} nm; not in "
        f"{', '.join(noise['unjudged_bands_nm']) or 'none'} nm. The aim is at most 1; above "
        f"{NOISE_LIMIT:g} counts as above, because these medians read low (the renderer's errors "
        "are heavy tailed: 0.81 to 1.03 of the true noise when measured). A region of under "
        f"{MIN_PIXELS} pixels is left out, sunlit ground never. The renderer's noise is "
        "correlated between bands: they share the light paths.",
        "",
        "| scene | region | chips | above the limit | lowest to highest | holds the set back |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
        *(
            [
                "**Noisier than the sensor, and accepted:** " + "; ".join(accepted) + ".",
                "",
            ]
            if accepted
            else []
        ),
    ]


def _quality(records: Sequence[Mapping[str, Any]], report: Mapping[str, Any]) -> list[str]:
    """How good the numbers are: samples, renderer noise and estimated spectra."""
    samples: dict[str, set[int]] = {}
    for chip in records:
        samples.setdefault(chip["recipe"], set()).add(chip["samples_per_pixel"])
    lines = [
        "## How good the numbers are",
        "",
        "Samples per pixel: "
        + "; ".join(
            f"{recipe} {', '.join(map(str, sorted(found)))}"
            for recipe, found in sorted(samples.items())
        )
        + ".",
        "",
        *(
            [
                "The sensor states no noise, so the renderer's noise is not compared with "
                "one; `chip.json` gives it (`noise`, `render`).",
                "",
            ]
            if all(chip.get("sensor_noise") == "none" for chip in records)
            else _noise_lines(report)
        ),
    ]
    fills: dict[tuple[str, str, float, float], float | None] = {}
    for chip in records:
        for fill in chip["run"].get("gap_fills") or ():
            low, high = fill["range_nm"]
            key = (str(fill["spectrum_id"]), str(fill["quantity"]), float(low), float(high))
            fills[key] = fill["typical_error_p95"]
    if fills:
        lines += [
            "Spectra completed by estimate where they were not measured (typical error: 95th "
            "percentile, in reflectance):",
            "",
            *[
                f"* {name}, {quantity}, {low:g} to {high:g} nm: "
                + ("error not measured" if error is None else f"error {error:.3f}")
                for (name, quantity, low, high), error in sorted(fills.items())
            ],
            "",
        ]
    else:
        lines += ["No spectrum was completed by estimate.", ""]
    lines += ["A detector trained on these chips is untested on real images.", ""]
    return lines


def _blur_words(blur: MtfBlur | PartsBlur, document: str = "dataset.yaml") -> str:
    """What blurs the images, in words; widths are in native pixels."""
    if isinstance(blur, MtfBlur):
        words = (
            f"A system MTF at Nyquist of {blur.across_track:g} across track and "
            f"{blur.along_track:g} along track"
        )
    else:
        parts = [
            "diffraction" if blur.diffraction else "",
            f"a Gaussian of {blur.gaussian_px:g} pixels (standard deviation)"
            if blur.gaussian_px
            else "",
            f"jitter of {blur.jitter_px:g} pixels (standard deviation)" if blur.jitter_px else "",
            f"smear of {blur.smear_px:g} pixels from motion along track" if blur.smear_px else "",
        ]
        *rest, last = [part for part in parts if part] or ["no optical blur"]
        words = f"{', '.join(rest)} and {last}" if rest else last
        words = words[0].upper() + words[1:]
    if blur.bands:
        words += f", except in band {', '.join(sorted(blur.bands))} (see `{document}`)"
    return words


def band_statistics(
    chips: Mapping[str, Path], records: Mapping[str, Mapping[str, Any]], split: str = "train"
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """Mean and standard deviation of ``image.tif`` in each band over every pixel of the
    chips of ``split``, and the number of chips. Chips are read one at a time."""
    count: Any = 0
    total: Any = 0.0
    square: Any = 0.0
    found = 0
    for key, folder in sorted(chips.items()):
        if records[key]["split"] != split:
            continue
        image = tifffile.imread(folder / "image.tif").astype(np.float64)
        values = image.reshape(-1, image.shape[-1])
        good = np.isfinite(values)
        values = np.where(good, values, 0.0)
        count = count + good.sum(axis=0)
        total = total + values.sum(axis=0)
        square = square + (values**2).sum(axis=0)
        found += 1
    if not found:
        return np.empty(0), np.empty(0), 0
    mean = total / np.maximum(count, 1)
    spread = np.sqrt(np.maximum(square / np.maximum(count, 1) - mean**2, 0.0))
    return np.asarray(mean), np.asarray(spread), found


_NOISE_WORDS = {
    "none": (
        "**The sensor states no noise**, and no aperture: there is no detector or product "
        "noise and there are no digital numbers. image.tif is the camera's apparent "
        "reflectance; its only grain is the renderer's."
    ),
    "signal_to_noise": (
        "Noise is drawn from the signal-to-noise ratios {source}. `dn.tif` holds the "
        "product's digital numbers (0 is no data; `chip.json` turns them into radiance), and "
        "image.tif is calibrated from them."
    ),
    "detector": (
        "Noise is drawn by the sensor's detector (shot, read, dark, quantisation). `dn.tif` "
        "holds its digital numbers (`chip.json` turns them into radiance, as for a source with "
        "a flat spectrum: in a broad band this differs from the band's mean radiance by about "
        "1 % or less), and image.tif is calibrated from them."
    ),
}


def _source_lines(spec: DatasetSpec, named: SensorSpec) -> list[str]:
    """Where the sensor's numbers come from and which of them are assumed."""
    about = named.metadata
    preset = spec.sensor.preset
    lines = []
    if about.description:
        lines += ["What the sensor's document says of itself:", ""]
        lines += [f"> {line}" for line in about.description.strip().splitlines()]
        lines += [""]
    if preset is not None and (assumed := preset_assumptions(preset)):
        lines += [f"**Assumed by ORSS**, not the maker's figures: {assumed}", ""]
    if preset is None:
        lines += ["These values are as stated by the document; ORSS has not checked them.", ""]
    lines += ["Sources:", ""]
    lines += [f"* {r}" for r in about.references] or ["* The document names none."]
    lines += ["", "Nothing here says how a real instrument performs.", ""]
    if preset is not None and (licence := preset_licence(preset)):
        lines += [
            "The response curves in `sensor.yaml` come with this licence:",
            "",
            "```text",
            licence.strip(),
            "```",
            "",
        ]
    return lines


def _sensor_lines(
    spec: DatasetSpec, chips: Mapping[str, Path], records: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    """The card's account of a named sensor and its images."""
    named = spec.named_sensor()
    if named is None or not records:
        return []
    # the set's manifest keeps only part of a chip's record
    records = {
        key: json.loads((folder / "chip.json").read_text(encoding="utf-8"))
        | {"split": records[key]["split"]}
        for key, folder in sorted(chips.items())
    }
    first = next(iter(records.values()))
    wavelengths, fwhm = first["bands_nm"], first["fwhm_nm"]
    gsd = spec.gsd_range()
    pixel = f"{gsd.min:g}" if gsd.min == gsd.max else f"{gsd.min:g} to {gsd.max:g}"
    source = (
        f"preset `{spec.sensor.preset}`, a copy in `sensor.yaml`"
        if spec.sensor.preset is not None
        else "the sensor document `sensor.yaml`"
    )
    ratios = (
        "the preset takes from its sources"
        if spec.sensor.preset is not None
        else "stated by the document"
    )
    pixels = first["band_gsd_m"]
    unjudged = all(
        band["render"] is None
        for r in records.values()
        for region in r["noise"].values()
        for band in region["bands"].values()
    )
    closed = Counter(i for r in records.values() for i in r["bands_without_ground"])
    lines = [
        "## The sensor",
        "",
        f"{first['sensor_name']} ({source}): {len(wavelengths)} bands from "
        f"{min(wavelengths):g} to {max(wavelengths):g} nm, image pixel {pixel} m, "
        f"{spec.altitude_m():g} m up, {spec.sensor.chip_px} pixels square.",
        "",
        *(
            [
                "Bands are recorded at "
                + ", ".join(f"{g:g}" for g in sorted(set(pixels)))
                + " m on the ground (the table below says which); a coarser band's values "
                "repeat in blocks of image pixels.",
                "",
            ]
            if len(set(pixels)) > 1
            else []
        ),
        _NOISE_WORDS[first["sensor_noise"]].format(source=ratios),
        "",
        *(
            [
                "**The renderer's own noise cannot be judged for this sensor**: it is measured "
                "at 560 and 840 nm only, where the sensor has no band, so the set is not "
                "cleared for release.",
                "",
            ]
            if unjudged and first["sensor_noise"] != "none"
            else []
        ),
        *_source_lines(spec, named),
        *(
            [
                "**Bands the air closes** (a white ground would add under "
                f"{OPAQUE_GROUND_SHARE:.0%} apparent reflectance): image.tif holds what the "
                "sensor records there, air and noise, **not the ground**; leave them out of "
                "training on surfaces. surface_reflectance.tif is still the truth. A value there "
                "may be below zero: noise around nearly no light.",
                "",
                *[
                    f"* band {i}: {wavelengths[i]:g} nm (in {n} of {len(records)} chips)"
                    for i, n in sorted(closed.items())
                ],
                "",
            ]
            if closed
            else ["The ground shows in every band.", ""]
        ),
        *[f"* {line}" for line in spec.scale_warnings()],
        *([""] if spec.scale_warnings() else []),
        "Each chip's `image.npz` holds `image` (rows, columns, bands), `wavelength_nm`, "
        "`fwhm_nm`, `gsd_m` and `band_names`; the TIFF files give the same wavelengths and "
        "widths in their ImageDescription (JSON).",
        "",
    ]
    mean, spread, found = band_statistics(chips, records)
    if found:
        lines += [
            f"Apparent reflectance in each band over every pixel of the {_plural(found, 'chip')} "
            "of the training split (for normalising):",
            "",
            "| band | nm | FWHM nm | ground m | mean | standard deviation | |",
            "|---|---|---|---|---|---|---|",
            *[
                f"| {i} | {w:g} | {f:g} | {g:g} | {m:.5f} | {s:.5f} | "
                f"{'closed by the air' if i in closed else ''} |"
                for i, (w, f, g, m, s) in enumerate(
                    zip(wavelengths, fwhm, pixels, mean, spread, strict=True)
                )
            ],
            "",
        ]
    return lines


def _blur_line(spec: DatasetSpec) -> str:
    named = spec.named_sensor()
    blur = spec.sensor.blur if named is None else named.optics.blur
    if blur is None or (
        isinstance(blur, PartsBlur)
        and not any(
            part is not None
            and (part.diffraction or part.gaussian_px or part.jitter_px or part.smear_px)
            for part in (blur, *blur.bands.values())
        )
    ):
        return "No optical blur or motion blur: images are sharper than a real camera's."
    document = "dataset.yaml" if named is None else "sensor.yaml"
    text = (
        f"{_blur_words(blur, document)}: the blur of image.tif and radiance.tif; the labels and "
        "surface_reflectance.tif are not blurred."
    )
    if named is None and blur == ChipSensor().blur:
        text += (
            " It is our assumption for a small aerial camera, not a measurement of one. Blur "
            "also correlates the renderer's noise between neighbouring pixels (about 0.4): "
            "averaged over 4 x 4 pixels it is 1.7 times what independent pixels would give, "
            "while the sensor's noise is independent."
        )
    moving = isinstance(blur, PartsBlur) and any(
        part is not None and (part.jitter_px or part.smear_px)
        for part in (blur, *blur.bands.values())
    )
    if isinstance(blur, PartsBlur) and not moving:
        text += " No motion blur."
    return text


def _class_counts(splits: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Annotations and pixel shares of each class by split."""
    splits = {name: splits[name] for name in SPLITS if name in splits}
    names = sorted(
        {n for numbers in splits.values() for n in numbers["class_share"]},
        key=CLASSES.index,
    )
    counted = [n for n in INSTANCE_CLASSES if any(s["instances"][n] for s in splits.values())]
    return [
        "Annotated objects by class, and the share of the pixels of each class:",
        "",
        "| class | " + " | ".join(splits) + " |",
        "|---" * (len(splits) + 1) + "|",
        *[
            f"| {n} (objects) | "
            + " | ".join(str(s["instances"][n]) for s in splits.values())
            + " |"
            for n in counted
        ],
        *[
            f"| {n} | "
            + " | ".join(f"{s['class_share'].get(n, 0.0):.4f}" for s in splits.values())
            + " |"
            for n in names
        ],
    ]


def _layout_notes(records: Sequence[Mapping[str, Any]], *, own_layouts: bool) -> list[str]:
    """How far val and test scenes are unseen layouts, for the recipes in the set;
    ``own_layouts`` for car parks each drawn from its own seed (``car_park.fill_image``)."""
    recipes = {r["recipe"] for r in records}
    lines = []
    if "site" in recipes:
        lines += [
            "All chips are of one saved scene. No two splits see the same ground, but val and "
            "test are other ground of the same place, not another place: their scores say "
            "nothing about places the set has not seen.",
            "",
        ]
    if "car_park" in recipes and own_layouts:
        lines += [
            "Every car park is drawn from its own seed, so no two scenes have the same layout. "
            "All follow the same rules: the scores say nothing about car parks laid out by "
            "others.",
            "",
        ]
    elif "car_park" in recipes:
        lines += [
            "Val, test and test_assets car parks are not unseen layouts: the recipe builds "
            "every car park from the same grid of bays, so every val and test car park has all "
            "of its bays on bays of one training car park (test_assets: 98 % or more). See "
            f"{doc_url('guides/datasets.md')}",
            "",
        ]
    if "terminal" in recipes:
        lines += [
            "Val and test terminals have block grids of their own, and their own aisles, ship, "
            "cranes and warehouse side, but the same quay line, perimeter road, fence, gate and "
            "public road at the same places as every terminal: measured over 100 scenes of the "
            "guide's documents, " + _TERMINAL_SHARED + " See " + doc_url("guides/datasets.md"),
            "",
        ]
    return lines


_TERMINAL_SHARED = (
    "of a val or test chip's containers 42 % (27 % at 5 m) stand where the closest training "
    "scene also has one, and 91 % (96 %) where some training scene does."
)


_SITE_LIMITS = (
    "One saved scene: its objects placed by hand or by table stand where they are in every "
    "chip, and nothing of its ground or plants changes with the season.",
    "Surfaces are Lambertian unless the scene says otherwise; the surroundings are one mean "
    "reflectance; the ground is flat. A material without a surface group of the dataset is "
    "`other` in mask_surface.png and abundance.npy.",
    "Nothing is validated against field data.",
    "Thin lines rarely have the largest share of a pixel, so mask_surface.png mostly lacks "
    "them; abundance.npy keeps their share.",
)


def noise_summary(report: Mapping[str, Any]) -> str:
    """What keeps a set from release, in words; empty if nothing does."""
    noise, chips = report["noise"], _plural(report["chips"], "chip")
    parts = []
    if noise["chips_above"]:
        parts.append(
            f"the renderer's noise is above {NOISE_LIMIT:g} of the sensor's in "
            f"{noise['chips_above']} of {chips} ("
            + ", ".join(
                f"{region_name(recipe)} {region_name(region)} up to {found['highest']:.1f} times"
                for recipe, regions in noise["regions"].items()
                for region, found in regions.items()
                if found["above"] and found["holds_back"]
            )
            + ")"
        )
    if noise["chips_unknown"]:
        parts.append(f"the noise is not known in {noise['chips_unknown']} of {chips}")
    return "; ".join(parts)


def card(
    spec: DatasetSpec,
    chips: Mapping[str, Path],
    report: Mapping[str, Any],
    sources: Mapping[str, str],
    warnings: Sequence[str] = (),
) -> str:
    """The dataset card (Markdown). ``warnings`` are of the inputs of every chip (a synthetic
    sun, no gas absorption); they head the card and stand under its limits."""
    assets, spectra, notices, licences = _credits(chips)
    by_key = {key: read_json(f / "chip.json") for key, f in chips.items()}
    records = list(by_key.values())
    runs = [chip["run"] for chip in records]
    versions = sorted({json.dumps(run["versions"], sort_keys=True) for run in runs})
    renderers = sorted({str(run["renderer"]) for run in runs})
    # spectra completed by estimate have their own list above, with figures that a run's
    # warning repeats chip by chip
    said = Counter(
        w for chip in records for w in chip.get("warnings", ()) if "completed by estimate" not in w
    )
    lines = [
        f"# {spec.metadata.name or 'Synthetic chips'}",
        "",
        *[f"**Warning: {w}**\n" for w in warnings],
        *([spec.metadata.description, ""] if spec.metadata.description else []),
        f"{_plural(len(chips), 'chip')} made by ORSS from the dataset document in `dataset.yaml` "
        f"(seed {spec.seed}). See `check.json` for the checks and the numbers.",
        "",
        "The set is complete."
        if report["complete"]
        else "**This set is not complete.**"
        + (f" The build stopped: {report['stopped']}." if report.get("stopped") else ""),
    ]
    if report["fails"]:
        lines.append(f"**It failed {len(report['fails'])} checks** (check.json).")
    if held := noise_summary(report):
        lines.append(f"**Not for release:** {held} (check.json).")
    if warnings:
        lines.append("**Not for release:** the inputs of every chip are limited (see above).")
    lines += ["", "## Splits", ""]
    lines += [
        f"* {split}: {_plural(numbers['chips'], 'chip')}, "
        f"{_plural(numbers['vehicles'], 'vehicle annotation')}"
        for split, numbers in report["splits"].items()
    ]
    lines += ["", *_class_counts(report["splits"])]
    lines += [
        "",
        "Held-out vehicle models (test_assets only): "
        + (", ".join(spec.held_out_assets) or "none")
        + ".",
        "",
        *_layout_notes(records, own_layouts=bool(spec.car_park.fill_image)),
        *_sensor_lines(spec, chips, by_key),
        *_quality(records, report),
        "## Labels",
        "",
        "* classes: " + ", ".join(f"{i} {n}" for i, n in enumerate(CLASSES)),
        "* surfaces: " + ", ".join(f"{i} {n}" for i, n in enumerate(SURFACES)),
        "* `annotations/<split>.json`: COCO, the categories "
        + ", ".join(INSTANCE_CLASSES)
        + ", from visible pixels. `iscrowd` marks objects under 20 visible pixels, which is not "
        "COCO's meaning.",
        "* Chips have no georeference.",
        "",
        "## Known limits",
        "",
        *[f"* {w}" for w in warnings],
        f"* {_blur_line(spec)}",
        *[f"* {w}" for w in [fill_warning(spec)] if w],
        *[f"* {limit}" for limit in (_SITE_LIMITS if spec.recipe == "site" else LIMITS)],
        "",
        *(
            [
                "Warnings of the runs (chips that had each):",
                "",
                *[f"* {text} ({n})" for text, n in said.most_common(20)],
                *(
                    [f"* and {len(said) - 20} more, in the chips' chip.json"]
                    if len(said) > 20
                    else []
                ),
                "",
            ]
            if said
            else []
        ),
        "## Reproducing it",
        "",
        "The same dataset document, ORSS version, asset library, material packs, sun, gas table "
        "and package versions give the same values on the same machine; another machine may "
        "differ in the last bits. `manifest.jsonl` holds the hashes, which find damage and "
        "mistakes but not a forger who rewrites the manifest too.",
        "",
        "## Licence",
        "",
        "The licence of this set has not been decided. Do not publish it before the owner has "
        "chosen one. What the terms of its sources ask:",
        "",
        *[f"* {name}: {_TERMS.get(name, 'read its terms')}" for name in licences or ["none"]],
        "",
        "## Credits",
        "",
        "Each chip's `ATTRIBUTION.md` must travel with it.",
        "",
        "3D models:",
        *[f"* {a}" for a in assets or ["none"]],
        "",
        "Measured spectra:",
        *(
            [
                f"* {citation} Licence: {licence}. Spectra: {', '.join(ids)}."
                for citation, licence, ids in group_sources(spectra)
            ]
            or ["* none"]
        ),
        "",
        *notices,
        "",
        "Hand-drawn spectra: " + (", ".join(_hand_drawn(records)) or "none") + ".",
        "",
        "Software: " + ("; ".join(versions) or "unknown") + ".",
        "",
        "Renderer: " + ("; ".join(renderers) or "unknown") + ".",
        "",
        *[f"{name}: {value}." for name, value in sources.items()],
        "",
    ]
    return "\n".join(lines)
