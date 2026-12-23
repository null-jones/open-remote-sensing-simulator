"""What a dataset would be before it is built: how long it will take on this computer, how many
objects its images will hold, and what is missing to build it (WP-2.4g3).

**Objects.** The scenes are drawn and written, not rendered, and a vehicle counts when its
middle, at half its height, falls inside the image. It stands for the labelled vehicles that are
at least half inside the frame; those cut by the edge are left out, as are those hidden
altogether only when nothing shows them. A class without boxes is counted by the images that
have an object of it near their frame.

**Time.** Each build notes how long every image took and what the model of
:func:`~orss.services.dataset_jobs.chip_seconds` expected. The ratio of the two is this
computer's; the range is widened by how much the ratios differ among themselves.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np

from orss.errors import ModelsMissingError, OrssError
from orss.factory.documents import scene_documents
from orss.factory.draws import SceneDraw, draw_scene
from orss.factory.spec import SPLITS, DatasetSpec
from orss.render.camera import Camera
from orss.scene.recipes.assets import AssetLibrary
from orss.services.dataset_kinds import (
    ClassForecast,
    Need,
    TimeEstimate,
    dataset_kinds,
    kind_of,
)

__all__ = [
    "FEW_TEST_OBJECTS",
    "FEW_TRAIN_IMAGES",
    "cached_forecast",
    "class_forecast",
    "data_needs",
    "journal_timings",
    "model_needs",
    "time_estimate",
]

FEW_TEST_OBJECTS = 100
"""A class with boxes is marked when the test split is expected to have fewer objects."""
FEW_TRAIN_IMAGES = 20
"""A class is marked when fewer training images are expected to have it. Chosen, no source."""
_STEP = 20
_MOST_DRAWN = 400
"""Most scenes written; above, the counts are scaled."""
_MOST_PROPOSED = 100_000
_RECIPE_SCENES = 2000
_UNTIMED = (0.7, 2.0)
_TIMED = (0.67, 1.5)
_MIN_TIMED = 2
_LATEST_TIMED = 40


# ---------------------------------------------------------------------- objects


def _camera(spec: DatasetSpec, draw: SceneDraw, run: Mapping[str, Any]) -> Camera:
    place = run["acquisition"]
    east, north = place["scene_centre_offset_m"]
    return Camera(
        spec.sensor.chip_px,
        spec.sensor.chip_px,
        draw.view.gsd_m,
        spec.sensor.altitude_m,
        place["view_zenith_deg"],
        place["view_azimuth_deg"],
        heading_deg=place["image_top_azimuth_deg"],
        target_m=(east, north, 0.0),
    )


def _seen(spec: DatasetSpec, draw: SceneDraw, library: AssetLibrary | None) -> dict[str, int]:
    """How many objects of each class have their middle in the image of one scene."""
    try:
        documents = scene_documents(spec, draw, library)
    except ModelsMissingError:  # simple shapes stand where the models will
        documents = scene_documents(spec, draw, None)
    camera = _camera(spec, draw, documents.run)
    places: dict[tuple[str, int], list[Sequence[float]]] = {}
    for obj in documents.scene["objects"].values():
        place = obj.get("transform", {}).get("translation_m", (0.0, 0.0, 0.0))
        key = (str(obj.get("semantic_class")), int(obj.get("instance_id", 0)))
        places.setdefault(key, []).append(place)
    seen: Counter[str] = Counter()
    if places:
        middles = np.array([np.mean(p, axis=0) for p in places.values()], dtype=np.float64)
        middles[:, 2] += 0.7  # about half the height of a car
        pixels, depth = camera.project(middles)
        inside = (
            (depth > 0)
            & (pixels[:, 0] >= 0)
            & (pixels[:, 0] < camera.cols)
            & (pixels[:, 1] >= 0)
            & (pixels[:, 1] < camera.rows)
        )
        for (name, _), ok in zip(places, inside, strict=True):
            seen[name] += int(ok)
    seen["ground"] += 1  # every image is mostly ground
    if draw.recipe == "lawn":
        seen["vegetation"] += 1
    return dict(+seen)


def _few(
    boxes: bool, objects: Mapping[str, float], images: Mapping[str, float], test: bool
) -> Literal["test", "train"] | None:
    if boxes and test and objects.get("test", 0) < FEW_TEST_OBJECTS:
        return "test"
    return "train" if images.get("train", 0) < FEW_TRAIN_IMAGES else None


def class_forecast(
    spec: DatasetSpec, library: AssetLibrary | None
) -> tuple[int, tuple[ClassForecast, ...]]:
    """``(scenes drawn, forecast per class of the set's kind)``. The same document gives the
    same figures; a set of up to 400 images is counted scene by scene, a larger one from its
    first 400."""
    kind = next(k for k in dataset_kinds() if k.id == kind_of(spec))
    drawn: list[tuple[str, dict[str, int]]] = []
    has_test = spec.splits.test > 0

    def draw_to(n: int) -> None:
        while len(drawn) < min(n, _MOST_DRAWN):
            draw = draw_scene(spec, len(drawn))
            drawn.append((draw.split, _seen(spec, draw, library)))

    def totals(name: str, n: int) -> tuple[dict[str, float], dict[str, float]]:
        draw_to(n)
        used = drawn[: min(n, len(drawn))]
        scale = n / len(used)
        objects = dict.fromkeys(SPLITS, 0.0)
        images = dict.fromkeys(SPLITS, 0.0)
        for split, seen in used:
            objects[split] += seen.get(name, 0) * scale
            images[split] += bool(seen.get(name)) * scale
        return objects, images

    out = []
    for item in kind.classes:
        objects, images = totals(item.id, spec.count)
        few = _few(item.boxes, objects, images, has_test)
        needed = None
        if few and item.boxes:
            for n in range(_STEP, _MOST_PROPOSED + 1, _STEP):
                if n <= spec.count:
                    continue
                if not _few(item.boxes, *totals(item.id, n), has_test):
                    needed = n
                    break
                if n >= _MOST_DRAWN and not sum(totals(item.id, n)[1].values()):
                    break  # no scene has it: more images would not help
        out.append(
            ClassForecast(
                id=item.id,
                boxes=item.boxes,
                objects={s: round(v) for s, v in objects.items()} if item.boxes else None,
                images={s: round(v) for s, v in images.items()},
                few=few,
                images_needed=needed,
            )
        )
    return min(spec.count, len(drawn)), tuple(out)


@lru_cache(maxsize=32)
def cached_forecast(
    revision_id: str, text: str, library_key: str
) -> tuple[int, tuple[ClassForecast, ...]]:
    """:func:`class_forecast`, kept per revision of a document and library."""
    from orss.services.datasets import load_dataset
    from orss.services.recipes import asset_library

    return class_forecast(load_dataset(text), asset_library(None))


# ---------------------------------------------------------------------- time


def time_estimate(
    spec: DatasetSpec,
    missing: Iterable[int],
    model_s: Mapping[str, float],
    timed: Sequence[tuple[str, float]],
) -> TimeEstimate:
    """The range of seconds to make the images ``missing``.

    Args:
        spec: the dataset.
        missing: the numbers of the images still to be made.
        model_s: seconds the model expects for one image, by recipe.
        timed: ``(recipe, seconds taken / seconds the model expected)`` of images made on this
            computer, the newest last.
    """
    numbers = list(missing)
    if not numbers:
        return TimeEstimate(low_s=0, high_s=0, measured_here=len(timed) >= _MIN_TIMED)
    looked = numbers[:_RECIPE_SCENES]
    recipes = Counter(draw_scene(spec, i).recipe for i in looked)
    scale = len(numbers) / len(looked)
    timed = list(timed)[-_LATEST_TIMED:]
    if len(timed) < _MIN_TIMED:
        total = math.fsum(n * model_s[r] for r, n in recipes.items()) * scale
        return TimeEstimate(
            low_s=round(total * _UNTIMED[0]),
            high_s=round(total * _UNTIMED[1]),
            measured_here=False,
        )
    by_recipe = {r: statistics.median(v for k, v in timed if k == r) for r, _ in timed}
    overall = statistics.median(v for _, v in timed)
    total = math.fsum(n * model_s[r] * by_recipe.get(r, overall) for r, n in recipes.items())
    spread = [v / by_recipe[r] for r, v in timed]
    return TimeEstimate(
        low_s=math.floor(total * scale * min(_TIMED[0], *spread)),
        high_s=math.ceil(total * scale * max(_TIMED[1], *spread)),
        measured_here=True,
    )


# ---------------------------------------------------------------------- needs


def data_needs() -> tuple[tuple[Need, str], ...]:
    """The data a build lacks, each with its name in the catalogue. Spectra are needed to
    build at all; without the measured sun or the gas table the build runs with a warning."""
    from orss.services.data_setup import data_listing

    out = []
    for item in data_listing():
        if (
            item.needed
            and item.blocked is None
            and item.kind != "manual"
            and item.state in ("missing", "partial")
            and item.provides in ("spectra", "sun", "gas")
        ):
            need = Need(
                what="data",
                title=item.title,
                bytes=max((item.bytes or 0) - (item.present_bytes or 0), 0),
                licence=item.licence,
                required=item.provides == "spectra",
            )
            out.append((need, item.name))
    return tuple(out)


def model_needs(requests: Mapping[str, bool]) -> Need | None:
    """The published models of ``requests`` as one need."""
    from orss.services.models import needed_models

    found = needed_models(requests).models
    if not found:
        return None
    licences = ", ".join(sorted({m.licence for m in found}))
    return Need(
        what="models",
        title=f"{len(found)} 3D model{'' if len(found) == 1 else 's'}",
        bytes=sum(m.download_bytes for m in found),
        licence=licences,
        required=True,
    )


def journal_timings(folders: Iterable[Path]) -> list[tuple[str, float]]:
    """``(recipe, taken / expected)`` of the images the builds in ``folders`` made."""
    from orss.services.dataset_view import JOURNAL, read_journal

    out: list[tuple[str, float]] = []
    for folder in folders:
        try:
            journal = read_journal(folder / JOURNAL)
        except OrssError:
            continue
        model = journal.start.get("model_s")
        if not isinstance(model, dict):
            continue
        for line in journal.lines.values():
            recipe, seconds = line.get("recipe"), line.get("seconds")
            expected = model.get(recipe) if isinstance(recipe, str) else None
            if (
                line.get("state") == "made"
                and isinstance(seconds, float | int)
                and isinstance(expected, float | int)
                and expected > 0
                and seconds > 0
            ):
                out.append((str(recipe), seconds / expected))
    return out
