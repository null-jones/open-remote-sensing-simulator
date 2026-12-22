"""The dataset folder made from finished chips: annotations per split, manifest, contact
sheet and card."""

import ctypes
import json
import os
import shutil
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from orss.factory.checks import NOISE_RATIO, chips_of, read_json, read_png, set_report
from orss.factory.chip import draw_overlay
from orss.factory.labels import CLASSES, SURFACES
from orss.factory.spec import SPLITS, DatasetSpec
from orss.io import SpectrumSource, group_sources

__all__ = ["CARD_NAME", "LIMITS", "assemble", "card", "contact_sheet"]

CARD_NAME = "README.md"
_SHEET_COLUMNS = 5
_SHEET_MOST = 40
_SHEET_PX = 256

LIMITS = (
    "No optical blur or motion blur: images are sharper than a real camera's.",
    "Val and test car parks are not unseen layouts: the recipe builds every car park from the "
    "same grid of bays (docs/datasets.md).",
    "Nothing beyond the site: outside it is bare ground of one material.",
    "Seasons move the sun and the air only; plants look the same all year.",
    "Car paint and glass are flat; the turf's blotches are uniform.",
    "The look of a car park near condition 0.9 is not checked against photographs.",
    "Surfaces are Lambertian; the surroundings are one mean reflectance; the ground is flat.",
    "Only car parks and lawns. Hand-drawn (illustrative) spectra stand in for several "
    "materials. Nothing is validated against field data.",
    "Thin lines rarely have the largest share of a pixel, so mask_surface.png mostly lacks "
    "them; abundance.npy keeps their share.",
)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def _link(source: str, target: str) -> None:
    try:
        os.link(source, target)
    except OSError:  # another file system, or one without hard links
        shutil.copy2(source, target)


def _copy(source: str, target: str) -> None:
    """A copy of its own, as a copy-on-write clone where the file system can (APFS; Btrfs
    and XFS through ``copy_file_range``)."""
    if sys.platform == "darwin":
        clone = getattr(ctypes.CDLL(None, use_errno=True), "clonefile", None)
        if clone is not None and clone(os.fsencode(source), os.fsencode(target), 0) == 0:
            return
    shutil.copy2(source, target)  # uses copy_file_range or sendfile on Linux


def assemble(
    spec: DatasetSpec,
    chips: Mapping[str, Path],
    out: Path,
    *,
    failures: Sequence[Mapping[str, Any]] = (),
    wanted: int,
    link: bool = False,
    sources: Mapping[str, str] | None = None,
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
        shutil.copytree(folder, linked[key], copy_function=_link if link else _copy)
    facts = {key: read_json(folder / "chip.json") for key, folder in linked.items()}
    for split in SPLITS:
        images: list[dict[str, Any]] = []
        annotations: list[dict[str, Any]] = []
        for key, chip in facts.items():
            if chip["split"] != split:
                continue
            coco = read_json(linked[key] / "annotations.json")
            images += [{**i, "file_name": f"chips/{key}/{i['file_name']}"} for i in coco["images"]]
            annotations += coco["annotations"]
        if images:
            _write_json(
                out / "annotations" / f"{split}.json",
                {
                    "images": images,
                    "annotations": annotations,
                    "categories": [{"id": 1, "name": "vehicle"}],
                },
            )
    with (out / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
        for key, chip in facts.items():
            line = {
                "id": key,
                "split": chip["split"],
                "recipe": chip["recipe"],
                "input_documents_hash": chip["run"]["input_documents_hash"],
                "sha256_of_values": chip["sha256_of_values"],
            }
            manifest.write(json.dumps(line, sort_keys=True) + "\n")
    with (out / "failures.jsonl").open("w", encoding="utf-8") as failed:
        for failure in failures:
            failed.write(json.dumps(failure, sort_keys=True) + "\n")
    report = set_report(spec, linked)
    report["complete"] = len(linked) == wanted and not failures
    _write_json(out / "check.json", report)
    if linked:
        contact_sheet(linked).save(out / "contact_sheet.png")
    (out / CARD_NAME).write_text(card(spec, linked, report, sources or {}), encoding="utf-8")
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
) -> tuple[list[str], list[SpectrumSource], list[str]]:
    assets: set[str] = set()
    used: set[str] = set()
    spectra: set[SpectrumSource] = set()
    notices: set[str] = set()
    for folder in chips.values():
        found = read_json(folder / "attributions.json")
        for a in found["assets"]:
            assets.add(
                f"{a.get('title')} by {a.get('author')}, {a.get('licence')}, {a.get('source_url')}"
            )
        for s in found["spectra"]:
            used.add(str(s["id"]).partition(":")[0])
            spectra.add(SpectrumSource(s["id"], s["license"], s["citation"]))
    for folder in chips.values():
        for c in read_json(folder / "attributions.json")["collections"]:
            # a run lists every library of its pack; only those a spectrum came from are due
            if (notice := c.get("notice")) and used.intersection(c.get("collections", [])):
                notices.add(str(notice))
    return sorted(assets), list(spectra), sorted(notices)


def _hand_drawn(chips: Mapping[str, Path]) -> list[str]:
    names: set[str] = set()
    for folder in chips.values():
        shares = read_json(folder / "chip.json")["material_share"]
        names |= {n for n in shares if n.startswith("illustrative_")}
    return sorted(names)


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _span(values: Sequence[float]) -> str:
    if not values:
        return "not estimated"
    low, high = f"{min(values):.2f}", f"{max(values):.2f}"
    return low if low == high else f"{low} to {high}"


def _quality(records: Sequence[Mapping[str, Any]]) -> list[str]:
    """How good the numbers are: samples, renderer noise and estimated spectra."""
    samples: dict[str, set[int]] = {}
    ratios: dict[str, dict[str, list[float]]] = {}
    over: Counter[str] = Counter()
    for chip in records:
        samples.setdefault(chip["recipe"], set()).add(chip["samples_per_pixel"])
        for light in ("sunlit", "shadowed"):
            for band, noise in chip["noise"][light]["bands"].items():
                found = ratios.setdefault(band, {"sunlit": [], "shadowed": []})
                if (
                    chip["noise"][light]["pixels"]
                    and noise["render"] is not None
                    and noise["sensor"]
                ):
                    ratio = noise["render"] / noise["sensor"]
                    found[light].append(ratio)
                    over[band] += light == "sunlit" and ratio > NOISE_RATIO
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
        "Renderer noise divided by the sensor's noise, median pixel of each chip, lowest to "
        f"highest chip. The aim is at most {NOISE_RATIO:g} in sunlight. The renderer's figure "
        "is the run's upper estimate.",
        "",
        "| band (nm) | sunlit | chips over the aim | shadow |",
        "|---|---|---|---|",
        *[
            f"| {band} | {_span(found['sunlit'])} | "
            f"{f'{over[band]} of {len(found["sunlit"])}' if found['sunlit'] else '-'} | "
            f"{_span(found['shadowed'])} |"
            for band, found in sorted(ratios.items(), key=lambda item: float(item[0]))
        ],
        "",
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


def card(
    spec: DatasetSpec,
    chips: Mapping[str, Path],
    report: Mapping[str, Any],
    sources: Mapping[str, str],
) -> str:
    """The dataset card (Markdown)."""
    assets, spectra, notices = _credits(chips)
    runs = [read_json(f / "chip.json")["run"] for f in chips.values()]
    versions = sorted({json.dumps(run["versions"], sort_keys=True) for run in runs})
    renderers = sorted({str(run["renderer"]) for run in runs})
    lines = [
        "# Synthetic car park and lawn chips",
        "",
        f"{_plural(len(chips), 'chip')} made by ORSS from the dataset document in `dataset.yaml` "
        f"(seed {spec.seed}). See `check.json` for the checks and the numbers.",
        "",
        "**This set is not complete.**" if not report["complete"] else "The set is complete.",
    ]
    if report["fails"]:
        lines.append(f"**It failed {len(report['fails'])} checks** (check.json).")
    if report["release"]:
        lines.append(
            f"**Not for release:** the renderer's noise is above half the sensor's in "
            f"{chips_of(report['release'])} of {_plural(len(chips), 'chip')} (check.json)."
        )
    lines += ["", "## Splits", ""]
    lines += [
        f"* {split}: {_plural(numbers['chips'], 'chip')}, "
        f"{_plural(numbers['vehicles'], 'vehicle annotation')}"
        for split, numbers in report["splits"].items()
    ]
    lines += [
        "",
        "Held-out vehicle models (test_assets only): " + ", ".join(spec.held_out_assets) + ".",
        "",
        *_quality([read_json(f / "chip.json") for f in chips.values()]),
        "## Labels",
        "",
        "* classes: " + ", ".join(f"{i} {n}" for i, n in enumerate(CLASSES)),
        "* surfaces: " + ", ".join(f"{i} {n}" for i, n in enumerate(SURFACES)),
        "* `annotations/<split>.json`: COCO, vehicles only, from visible pixels. `iscrowd` marks "
        "vehicles under 20 visible pixels, which is not COCO's meaning.",
        "* Chips have no georeference.",
        "",
        "## Known limits",
        "",
        *[f"* {limit}" for limit in LIMITS],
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
        "Hand-drawn spectra: " + (", ".join(_hand_drawn(chips)) or "none") + ".",
        "",
        "Software: " + ("; ".join(versions) or "unknown") + ".",
        "",
        "Renderer: " + ("; ".join(renderers) or "unknown") + ".",
        "",
        *[f"{name}: {value}." for name, value in sources.items()],
        "",
    ]
    return "\n".join(lines)
