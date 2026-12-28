"""A dataset build seen while it runs, after it stopped and when it is done.

The build appends a line for every image to ``chips.jsonl`` in its output folder, beside
``dataset/``. Reading a build takes that file and the image cache, so the list, the numbers and
the pictures are the same in every state: an image is made once its folder is in the cache
(it is renamed there whole, so a half-written one is never seen) or in the finished set.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from orss import _os
from orss.errors import (
    InvalidArgumentError,
    InvalidJobRequestError,
    OrssError,
    ProductNotFoundError,
)

if TYPE_CHECKING:
    from PIL import Image

    from orss.factory.spec import DatasetSpec
    from orss.services.jobs import JobRunner, JobStatus

__all__ = [
    "CHIP_ID",
    "JOURNAL",
    "LAYERS",
    "BuildView",
    "ChipDetail",
    "ChipPage",
    "ChipSummary",
    "ClassCount",
    "Journal",
    "append_line",
    "chip_detail",
    "chip_page",
    "chip_picture",
    "class_counts",
    "journal_chain",
    "open_view",
    "read_journal",
    "split_counts",
    "time_left_s",
]

JOURNAL = "chips.jsonl"
CHIP_ID = re.compile(r"[0-9]{5,6}")
_JOB_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_KEY = re.compile(r"[0-9a-f]{32}")
_MAX_JOURNAL_BYTES = 64 << 20
_MAX_CHAIN = 50
LAYERS = ("none", "objects", "classes", "materials", "shadow")
ChipState = Literal["made", "reused", "failed"]
_TIMED = 20  # the last images of each recipe that the time left is told from
_DRAWN = 200  # recipes of at most this many remaining scenes are drawn


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ChipSummary(_Model):
    id: str
    split: str
    recipe: str
    state: ChipState
    objects: dict[str, int] = Field(description="Objects with boxes, by class.")
    seconds: float | None = None
    noise_over_rule: bool = False
    samples_needed: int | None = Field(
        default=None,
        description=(
            "Where the noise is over the rule: about the samples per pixel at which it would "
            "not be, from this image's own noise."
        ),
    )
    error: str | None = None


class DrawnValue(_Model):
    title: str
    value: str | float | int
    unit: str | None = None


class ImageObject(_Model):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    class_: str = Field(alias="class", serialization_alias="class")
    bbox_px: tuple[int, int, int, int] = Field(description="x, y, width, height in pixels.")
    inside: float = Field(description="Share of the object's outline within the image.")


class ImageFile(_Model):
    name: str
    bytes: int


class ChipDetail(ChipSummary):
    draw: tuple[DrawnValue, ...] = ()
    objects_list: tuple[ImageObject, ...] = ()
    noise: float | None = Field(
        default=None, description="Renderer noise as a share of the sensor's, worst region."
    )
    files: tuple[ImageFile, ...] = ()


class ChipPage(_Model):
    chip_ids: tuple[str, ...] = Field(description="The images of this page that have pictures.")
    chips: tuple[ChipSummary, ...] = ()
    next_cursor: str | None = None


class ClassCount(_Model):
    """One class in the images made so far, by split."""

    id: str
    objects: dict[str, int] | None = Field(default=None, description="None: no boxes.")
    images: dict[str, int]
    area: float = Field(description="Share of the pixels.")
    few: Literal["test", "train"] | None = None


# ---------------------------------------------------------------------- the journal


def append_line(path: Path, value: Mapping[str, Any]) -> None:
    """Append one line of JSON; a reader ignores a line that is not finished."""
    with _os.open_append(path) as handle:
        handle.write((json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode())


@dataclass(frozen=True)
class Journal:
    start: Mapping[str, Any] = field(default_factory=dict)
    lines: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    @property
    def key(self) -> str | None:
        key = self.start.get("key")
        return key if isinstance(key, str) and _KEY.fullmatch(key) else None


def read_journal(path: Path) -> Journal:
    """What ``chips.jsonl`` holds; empty if it is not there."""
    try:
        if _os.is_link_path(path) or path.stat().st_size > _MAX_JOURNAL_BYTES:
            return Journal()
        data = path.read_bytes()
    except OSError:
        return Journal()
    start: Mapping[str, Any] = {}
    lines: dict[str, Mapping[str, Any]] = {}
    for raw in data.split(b"\n")[:-1]:  # what follows the last newline is being written
        try:
            value = json.loads(raw)
            if "start" in value:
                start = dict(value["start"])
            else:
                chip = dict(value["chip"])
                if CHIP_ID.fullmatch(str(chip["id"])):
                    lines[str(chip["id"])] = chip
        except (ValueError, TypeError, KeyError):
            continue
    return Journal(start, lines)


# ---------------------------------------------------------------------- one image


@dataclass(frozen=True)
class _Facts:
    split: str
    recipe: str
    vehicles: int
    objects: Mapping[str, int]  # annotations by the name of their category
    class_pixels: Mapping[str, int]
    pixels: int
    noise_over_rule: bool
    samples_needed: int | None


def _samples_needed(chip: Mapping[str, Any]) -> int | None:
    """The noise of a render falls with the square root of its samples, so the worst region that
    holds a set back says how many it would have taken."""
    from orss.factory.checks import chip_noise
    from orss.factory.noise import HELD, NOISE_LIMIT

    noise = chip_noise(chip)
    worst = max(
        (ratio for region, (ratio, _) in noise.ratios.items() if region in HELD[noise.recipe]),
        default=0.0,
    )
    if worst <= NOISE_LIMIT:
        return None
    return math.ceil(int(chip["samples_per_pixel"]) * (worst / NOISE_LIMIT) ** 2)


def _named(document: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    """Each annotation of a chip's ``annotations.json`` with the name of its category."""
    names = {c["id"]: str(c["name"]) for c in document["categories"]}
    return [(names[a["category_id"]], a) for a in document["annotations"]]


@lru_cache(maxsize=4096)
def _facts_at(folder: str, _stamp: int) -> _Facts:
    import numpy as np

    from orss.factory.checks import chip_noise, read_json, read_png
    from orss.factory.labels import CLASSES

    path = Path(folder)
    chip = read_json(path / "chip.json")
    found, numbers = np.unique(read_png(path / "mask_class.png"), return_counts=True)
    pixels = {
        CLASSES[int(i)]: int(n) for i, n in zip(found, numbers, strict=True) if i < len(CLASSES)
    }
    return _Facts(
        str(chip["split"]),
        str(chip["recipe"]),
        int(chip["vehicles"]),
        dict(Counter(name for name, _ in _named(read_json(path / "annotations.json")))),
        pixels,
        int(numbers.sum()),
        chip_noise(chip).state == "above",
        _samples_needed(chip),
    )


def _facts(folder: Path) -> _Facts | None:
    try:
        return _facts_at(str(folder), (folder / "chip.json").stat().st_mtime_ns)
    except Exception:  # a damaged or vanished image is not listed
        return None


# ---------------------------------------------------------------------- one build


@dataclass(frozen=True)
class BuildView:
    """A ``dataset.build`` or ``dataset.preview`` job, as its files show it now."""

    status: JobStatus
    root: Path
    name: str
    spec: DatasetSpec | None
    folder: Path
    """``dataset/`` in the job's output folder."""
    finished: bool
    count: int
    """The images the set has when done."""
    made: Mapping[str, Path]
    """The images that are there, by id: their folders."""
    failed: Mapping[str, str]
    """Id to why, for the images that could not be made."""
    lines: Mapping[str, Mapping[str, Any]]
    """What the journals say of each image (this build's, else the one it went on from)."""
    own: Mapping[str, Mapping[str, Any]]
    """This build's journal lines only."""

    @property
    def finishable(self) -> int:
        """The images that finishing the set now would keep: those from the first on."""
        n = 0
        while f"{n:05d}" in self.made:
            n += 1
        return n


def journal_chain(runner: JobRunner, root: Path, status: JobStatus) -> list[Journal]:
    """The journal of the build, then those of the builds it went on from."""
    chain: list[Journal] = []
    job_id, output = status.job_id, status.output_path
    seen: set[str] = set()
    while output is not None and job_id not in seen and len(seen) < _MAX_CHAIN:
        seen.add(job_id)
        journal = read_journal(root / output / JOURNAL)
        chain.append(journal)
        earlier = runner.parameters(job_id).get("resume_of")
        if not isinstance(earlier, str) or not _JOB_ID.fullmatch(earlier):
            break
        job_id, output = earlier, f"{output.split('/')[0]}/{earlier}"
    return chain


def open_view(runner: JobRunner, job_id: str) -> BuildView:
    """Read the build ``job_id``.

    Raises:
        UnknownJobError, InvalidJobRequestError: no such dataset build.
    """
    from orss.services.datasets import load_dataset
    from orss.services.projects import get_document

    status = runner.status(job_id, log_lines=0)
    if status.operation not in ("dataset.build", "dataset.preview"):
        raise InvalidJobRequestError(f"job {job_id!r} is not a dataset build")
    details = runner.inspect(job_id, log_lines=0)
    if details.output_dir is None or details.project_root is None:
        raise InvalidJobRequestError(f"job {job_id!r} has no output directory")
    root = Path(details.project_root)
    folder = Path(details.output_dir) / "dataset"
    item = next((i for i in status.inputs if i.kind == "dataset"), None)
    name = item.name if item else ""
    finished = (folder / "dataset.json").is_file()
    spec = None
    try:
        if finished:
            spec = load_dataset((folder / "dataset.yaml").read_bytes(), folder)
        elif item:
            spec = load_dataset(get_document(root, "dataset", name, item.revision_id).text, root)
    except (OSError, OrssError):
        spec = None
    chain = journal_chain(runner, root, status)
    merged: dict[str, Mapping[str, Any]] = {}
    for journal in reversed(chain):
        for key, line in journal.lines.items():
            merged[key] = {
                **merged.get(key, {}),
                **{k: v for k, v in line.items() if v is not None},
            }
    own = chain[0].lines if chain else {}
    count = spec.count if spec else 0
    started = chain[0].start.get("count") if chain else None
    if not finished and isinstance(started, int):
        count = started
    made: dict[str, Path] = {}
    failed: dict[str, str] = {}
    if finished:
        made = {p.name: p for p in _chip_folders(folder / "chips")}
        try:
            for text in (folder / "failures.jsonl").read_text("utf-8").splitlines():
                failure = json.loads(text)
                failed[f"{int(failure.get('scene', 0)):05d}"] = str(failure.get("error", ""))
        except (OSError, ValueError, AttributeError, TypeError):
            pass
    else:
        found_key = next((j.key for j in chain if j.key), None)
        if found_key is not None:
            # a preview keeps its images to itself
            own_cache = status.operation == "dataset.preview"
            cache = folder.parent / "cache" if own_cache else root / "cache" / "datasets"
            cache = cache / found_key
            made = {p.name: p for p in _chip_folders(cache) if int(p.name) < count}
        failed = {
            k: str(line.get("error", ""))
            for k, line in merged.items()
            if line.get("state") == "failed" and k not in made
        }
    return BuildView(status, root, name, spec, folder, finished, count, made, failed, merged, own)


def _chip_folders(folder: Path) -> list[Path]:
    try:
        with os.scandir(folder) as entries:
            names = sorted(
                e.name
                for e in entries
                if CHIP_ID.fullmatch(e.name) and e.is_dir(follow_symlinks=False)
            )
    except OSError:
        return []
    return [folder / n for n in names if (folder / n / "chip.json").is_file()]


# ---------------------------------------------------------------------- listing


def _summary(view: BuildView, key: str) -> ChipSummary | None:
    line = view.lines.get(key, {})
    seconds = line.get("seconds")
    if key in view.made:
        facts = _facts(view.made[key])
        if facts is None:
            return None
        own = view.own.get(key, {}).get("state")
        state: ChipState = own if own in ("made", "reused") else "made"
        return ChipSummary(
            id=key,
            split=facts.split,
            recipe=facts.recipe,
            state=state,
            objects=dict(facts.objects),
            seconds=seconds if isinstance(seconds, float | int) else None,
            noise_over_rule=facts.noise_over_rule,
            samples_needed=facts.samples_needed,
        )
    split, recipe = line.get("split"), line.get("recipe")
    if (split is None or recipe is None) and view.spec is not None:
        from orss.factory.draws import split_and_recipe

        split, recipe = split_and_recipe(view.spec, int(key))
    return ChipSummary(
        id=key,
        split=str(split or ""),
        recipe=str(recipe or ""),
        state="failed",
        objects={},
        error=view.failed[key][:2000],
    )


def _has_class(view: BuildView, key: str, wanted: str) -> bool:
    facts = _facts(view.made[key]) if key in view.made else None
    if facts is None:
        return False
    return facts.objects.get(wanted, 0) > 0 or facts.class_pixels.get(wanted, 0) > 0


def chip_page(
    view: BuildView,
    *,
    cursor: str | None = None,
    split: str | None = None,
    class_id: str | None = None,
    state: str | None = None,
    after: str | None = None,
    limit: int = 50,
) -> ChipPage:
    """A page of the images, by number, with the failed ones; ``after`` gives only those of
    higher numbers, which is what is new since a page ended there.

    Raises:
        InvalidCursorError, InvalidArgumentError.
    """
    from orss.errors import InvalidCursorError
    from orss.factory.labels import CLASSES
    from orss.factory.spec import SPLITS

    if cursor is not None and not re.fullmatch(r"[0-9]{1,9}", cursor):
        raise InvalidCursorError("cursor must be the next_cursor of a previous page")
    for given, valid, what in (
        (split, SPLITS, "split"),
        (class_id, CLASSES, "class"),
        (state, ("made", "reused", "failed"), "state"),
    ):
        if given is not None and given not in valid:
            raise InvalidArgumentError(f"{what} must be one of {', '.join(valid)}")
    if after is not None and not CHIP_ID.fullmatch(after):
        raise InvalidArgumentError("after must be an image id such as 00012")
    if not 1 <= limit <= 500:
        raise InvalidArgumentError("limit must be 1 to 500")
    keys = sorted({*view.made, *view.failed})
    if after is not None:
        keys = [k for k in keys if k > after]
    if class_id is not None:
        keys = [k for k in keys if _has_class(view, k, class_id)]
    if state == "failed":
        keys = [k for k in keys if k in view.failed]
    elif state is not None:
        keys = [
            k
            for k in keys
            if k in view.made and (view.own.get(k, {}).get("state") or "made") == state
        ]
    if split is not None:
        keys = [k for k in keys if (found := _summary(view, k)) and found.split == split]
    start = 0 if cursor is None else int(cursor)
    chips = tuple(c for k in keys[start : start + limit] if (c := _summary(view, k)))
    return ChipPage(
        chip_ids=tuple(c.id for c in chips if c.state != "failed"),
        chips=chips,
        next_cursor=str(start + limit) if start + limit < len(keys) else None,
    )


def class_counts(view: BuildView, ids: Iterable[str]) -> tuple[ClassCount, ...]:
    """Objects, images and area of each class of the images ``ids`` that are made."""
    from orss.factory.labels import CLASSES, INSTANCE_CLASSES
    from orss.services.dataset_kinds import few_of, kind_of, main_class

    facts = [f for k in ids if (f := _facts(view.made[k]))]
    total = sum(f.pixels for f in facts) or 1
    main = "vehicle" if view.spec is None else main_class(kind_of(view.spec))
    has_test = view.spec is None or view.spec.splits.test > 0
    out = []
    for name in CLASSES:
        have = [f for f in facts if f.class_pixels.get(name) or f.objects.get(name)]
        if not have:
            continue
        images: dict[str, int] = {}
        objects: dict[str, int] | None = {} if name in INSTANCE_CLASSES else None
        for f in facts:
            if f in have:
                images[f.split] = images.get(f.split, 0) + 1
            if objects is not None:
                objects[f.split] = objects.get(f.split, 0) + f.objects.get(name, 0)
        few = few_of(
            main=name == main,
            boxes=objects is not None,
            objects=objects or {},
            images=images,
            test=has_test,
        )
        out.append(
            ClassCount(
                id=name,
                objects=objects,
                images=images,
                area=round(sum(f.class_pixels.get(name, 0) for f in facts) / total, 5),
                few=few,
            )
        )
    return tuple(out)


def split_counts(view: BuildView, ids: Iterable[str]) -> tuple[tuple[str, int, int, int], ...]:
    """For each split of the images ``ids``: how many, how many without a vehicle, and how
    many vehicles (trucks among them)."""
    found: dict[str, list[int]] = {}
    for key in ids:
        if facts := _facts(view.made[key]):
            entry = found.setdefault(facts.split, [0, 0, 0])
            entry[0] += 1
            entry[1] += facts.vehicles == 0
            entry[2] += facts.vehicles
    return tuple((split, n, empty, seen) for split, (n, empty, seen) in sorted(found.items()))


def time_left_s(view: BuildView) -> float | None:
    """Seconds this build still needs, from the images it made itself, by kind of scene; None
    until it has timed two."""
    from orss.factory.draws import split_and_recipe
    from orss.services.dataset_jobs import chip_seconds

    if view.status.state != "running" or view.spec is None:
        return None
    timed: dict[str, list[float]] = {}
    for _, line in sorted(view.own.items()):
        seconds = line.get("seconds")
        if line.get("state") == "made" and isinstance(seconds, float | int):
            timed.setdefault(str(line.get("recipe")), []).append(float(seconds))
    if sum(map(len, timed.values())) < 2:
        return None
    spec = view.spec
    means = {r: math.fsum(v[-_TIMED:]) / len(v[-_TIMED:]) for r, v in timed.items()}
    ratio = math.fsum(m / chip_seconds(spec, r) for r, m in means.items()) / len(means)
    todo = [
        i
        for i in range(view.count)
        if f"{i:05d}" not in view.made and f"{i:05d}" not in view.failed
    ]
    drawn = [split_and_recipe(spec, i)[1] for i in todo[:_DRAWN]]
    if not drawn:
        return 0.0
    total = math.fsum(means.get(r, ratio * chip_seconds(spec, r)) for r in drawn)
    return round(total * len(todo) / len(drawn), 1)


# ---------------------------------------------------------------------- one image in full


def _chip_folder(view: BuildView, job_id: str, chip: str) -> Path:
    folder = view.made.get(chip) if CHIP_ID.fullmatch(chip) else None
    if folder is None:
        raise ProductNotFoundError(
            f"job {job_id!r} has no chip {chip[:20]!r}; get_dataset_report lists the ids"
        )
    return folder


def _draw_values(chip: Mapping[str, Any]) -> tuple[DrawnValue, ...]:
    sun, air, seen = chip["sun"], chip["air"], chip["view"]
    rows: list[tuple[str, Any, str | None]] = [
        (title, chip["parameters"][key], unit)
        for key, title, unit in (
            ("bays", "Bays", None),
            ("lot_width_m", "Lot width", "m"),
            ("lot_depth_m", "Lot depth", "m"),
            ("occupancy", "Occupancy", "fraction"),
            ("condition", "Wear", "fraction"),
            ("trees", "Trees", None),
        )
        if key in chip["parameters"]
    ]
    rows += [
        ("Time", sun["time_utc"], "UTC"),
        ("Latitude", sun["latitude_deg"], "deg"),
        ("Sun zenith", sun["solar_zenith_deg"], "deg"),
        ("Sun azimuth", sun["solar_azimuth_deg"], "deg"),
        ("Aerosol", air["aerosol_type"], None),
        ("Aerosol optical depth at 550 nm", air["aod_550nm"], None),
        ("Water vapour", air["water_vapour_cm"], "cm"),
        ("Ground pixel", seen["gsd_m"], "m"),
        ("Off nadir", seen["off_nadir_deg"], "deg"),
        ("View azimuth", seen["view_azimuth_deg"], "deg"),
        ("Samples per pixel", chip["samples_per_pixel"], None),
    ]
    return tuple(DrawnValue(title=t, value=v, unit=u) for t, v, u in rows)


def chip_detail(view: BuildView, job_id: str, chip: str) -> ChipDetail:
    """One image: its draw in words and numbers, its objects, noise and files.

    Raises:
        ProductNotFoundError: there is no such made image.
    """
    from orss.factory.checks import chip_noise, read_json

    folder = _chip_folder(view, job_id, chip)
    summary = _summary(view, chip)
    try:
        if summary is None:
            raise ValueError("unreadable")
        record = read_json(folder / "chip.json")
        annotations = _named(read_json(folder / "annotations.json"))
        ratios = chip_noise(record).ratios
        return ChipDetail(
            **summary.model_dump(),
            draw=_draw_values(record),
            objects_list=tuple(
                ImageObject(**{"class": name}, bbox_px=a["bbox"], inside=a["inside_fraction"])
                for name, a in annotations
            ),
            noise=round(max(r for r, _ in ratios.values()), 4) if ratios else None,
            files=tuple(
                ImageFile(name=p.name, bytes=p.stat().st_size)
                for p in sorted(folder.iterdir())
                if p.is_file() and not p.name.startswith(".")
            ),
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ProductNotFoundError(f"image {chip!r} of job {job_id!r} cannot be read") from exc


# one colour per class id and per surface id (ids without a label stay black), chosen to be told
# apart; a new class or surface needs one more here
_COLOURS = (
    (150, 132, 108), (84, 160, 60), (240, 200, 40), (178, 80, 70), (26, 100, 50),
    (140, 190, 90), (170, 170, 176), (200, 120, 200), (70, 120, 210), (240, 130, 40),
    (20, 40, 140), (80, 80, 88), (110, 60, 20), (0, 200, 200), (120, 40, 170),
    (255, 150, 180), (255, 250, 170), (120, 130, 0), (250, 250, 250),
)  # fmt: skip


def chip_etag(view: BuildView, job_id: str, chip: str, layer: str, size: int) -> str:
    """Changes when the picture does.

    Raises:
        ProductNotFoundError, InvalidArgumentError.
    """
    import orss

    if layer not in LAYERS:
        raise InvalidArgumentError(f"layer must be one of {', '.join(LAYERS)}")
    if not 16 <= size <= 2048:
        raise InvalidArgumentError("size must be 16 to 2048 pixels")
    folder = _chip_folder(view, job_id, chip)
    try:
        record = (folder / "chip.json").read_bytes()
    except OSError as exc:
        raise ProductNotFoundError(f"image {chip!r} of job {job_id!r} cannot be read") from exc
    digest = hashlib.sha256(record)
    digest.update(f"{layer}:{size}:{orss.__version__}".encode())
    return f'"{digest.hexdigest()[:32]}"'


def chip_picture(view: BuildView, job_id: str, chip: str, layer: str, size: int) -> bytes:
    """A PNG of one image, its longer side ``size`` pixels, showing ``layer``.

    Raises:
        ProductNotFoundError, InvalidArgumentError.
    """
    chip_etag(view, job_id, chip, layer, size)  # checks the arguments
    folder = _chip_folder(view, job_id, chip)
    try:
        picture = _draw(folder, layer, size)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ProductNotFoundError(f"image {chip!r} of job {job_id!r} cannot be read") from exc
    buffer = io.BytesIO()
    picture.save(buffer, "PNG")
    return buffer.getvalue()


def _draw(folder: Path, layer: str, size: int) -> Image.Image:
    import numpy as np
    import tifffile
    from PIL import Image, ImageDraw

    from orss.factory.checks import read_json, read_png

    base: Image.Image
    exact = Image.Resampling.NEAREST
    if layer in ("classes", "materials"):
        ids = read_png(folder / f"mask_{'class' if layer == 'classes' else 'surface'}.png")
        table = np.zeros((256, 3), np.uint8)
        table[: len(_COLOURS)] = _COLOURS
        base = Image.fromarray(table[ids])
        resample = exact
    elif layer == "shadow":
        shadow = tifffile.imread(folder / "shadow.tif")
        base = Image.fromarray((np.clip(1.0 - shadow, 0.0, 1.0) * 255).round().astype(np.uint8))
        resample = exact
    else:
        base = Image.fromarray(read_png(folder / "rgb.png"))
        # enlarged smoothly: boxes drawn afterwards stay sharp over a picture that is not blocky
        resample = Image.Resampling.BOX if size < max(base.size) else Image.Resampling.BICUBIC
    factor = size / max(base.size)
    shape = (max(1, round(base.width * factor)), max(1, round(base.height * factor)))
    picture = base.resize(shape, resample)
    if layer != "objects":
        return picture
    annotations = read_json(folder / "annotations.json")["annotations"]
    instance = read_png(folder / "mask_instance.png")
    tinted = np.array(picture.convert("RGB"), np.float64)
    seen = np.array(Image.fromarray(instance).resize(shape, exact))
    colours = [
        (160, 160, 160) if a["iscrowd"] else (255, 60, 60) if a["truncated"] else (255, 220, 0)
        for a in annotations
    ]
    for colour in sorted(set(colours)):  # one pass of the image for each colour
        numbers = [
            a["instance_id"] for a, c in zip(annotations, colours, strict=True) if c == colour
        ]
        mask = np.isin(seen, numbers)
        tinted[mask] = 0.6 * tinted[mask] + 0.4 * np.array(colour)
    picture = Image.fromarray(tinted.astype(np.uint8))
    draw = ImageDraw.Draw(picture)
    for vehicle, colour in zip(annotations, colours, strict=True):
        x, y, w, h = vehicle["bbox"]
        low = (round(x * factor), round(y * factor))
        high = (
            max(low[0], round((x + w) * factor) - 1),
            max(low[1], round((y + h) * factor) - 1),
        )
        draw.rectangle([*low, *high], outline=colour, width=max(1, round(size / 256)))
    return picture
