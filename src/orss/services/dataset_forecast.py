"""What a dataset would be before it is built: how long it will take on this computer, how many
objects its images will hold, and what is missing to build it (WP-2.4g3).

**Objects.** The scenes are drawn and written, not rendered, and a vehicle counts when its
middle, at half its height, falls inside the image. It stands for the labelled vehicles that are
at least half inside the frame; those cut by the edge are left out, as are those hidden
altogether only when nothing shows them. A class without boxes is counted by the images that
have an object of it near their frame.

"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any

import numpy as np

from orss.errors import ModelsMissingError
from orss.factory.documents import scene_documents
from orss.factory.draws import SceneDraw, draw_scene, split_of
from orss.factory.spec import SPLITS, DatasetSpec
from orss.render.camera import Camera
from orss.scene.recipes.assets import AssetLibrary
from orss.services.dataset_kinds import (
    FEW_TRAIN_IMAGES,
    ClassForecast,
    Need,
    dataset_document,
    dataset_kinds,
    few_of,
    kind_of,
)
from orss.services.models import NeededModel

__all__ = [
    "cached_forecast",
    "class_forecast",
    "data_needs",
    "kind_needs",
    "model_needs",
]

_STEP = 20
_MOST_DRAWN = 400
"""Most scenes written; above, the counts are scaled."""
_MOST_PROPOSED = 1000


# ---------------------------------------------------------------------- objects


def _camera(spec: DatasetSpec, draw: SceneDraw, run: Mapping[str, Any]) -> Camera:
    place = run["acquisition"]
    east, north = place["scene_centre_offset_m"]
    return Camera(
        spec.sensor.chip_px,
        spec.sensor.chip_px,
        draw.view.gsd_m,
        spec.altitude_m(),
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


def class_forecast(
    spec: DatasetSpec, library: AssetLibrary | None
) -> tuple[int, tuple[ClassForecast, ...]]:
    """``(scenes drawn, forecast per class of the set's kind)``. The same document gives the
    same figures; a set of up to 400 images is counted scene by scene, a larger one from its
    first 400. Only the kind's main class is given a number of images that would do, for which
    only scenes of the test and train splits are drawn. Nothing is forecast for a site."""
    if spec.recipe == "site":
        return 0, ()
    kind = next(k for k in dataset_kinds() if k.id == kind_of(spec))
    memo: dict[int, dict[str, int]] = {}
    has_test = spec.splits.test > 0

    def seen(index: int) -> dict[str, int]:
        if index not in memo:
            memo[index] = _seen(spec, draw_scene(spec, index), library)
        return memo[index]

    def totals(name: str, n: int) -> tuple[dict[str, float], dict[str, float]]:
        used = range(min(n, _MOST_DRAWN))
        scale = n / len(used)
        objects = dict.fromkeys(SPLITS, 0.0)
        images = dict.fromkeys(SPLITS, 0.0)
        for i in used:
            split = split_of(spec, i)
            objects[split] += seen(i).get(name, 0) * scale
            images[split] += bool(seen(i).get(name)) * scale
        return objects, images

    def enough(name: str, n: int) -> bool:
        if n > _MOST_DRAWN:
            objects, images = totals(name, n)
        else:  # exactly what a set of n images counts, drawing no scene of the other splits
            of = {s: [i for i in range(n) if split_of(spec, i) == s] for s in ("test", "train")}
            objects = {"test": sum(seen(i).get(name, 0) for i in of["test"]) if has_test else 0}
            images = {"train": 0}
            for i in of["train"]:
                images["train"] += bool(seen(i).get(name))
                if images["train"] >= FEW_TRAIN_IMAGES:
                    break
        return few_of(main=True, boxes=True, objects=objects, images=images, test=has_test) is None

    out = []
    for item in kind.classes:
        objects, images = totals(item.id, spec.count)
        main = item.id == kind.main_class
        few = few_of(main=main, boxes=item.boxes, objects=objects, images=images, test=has_test)
        needed = None
        if few and main and item.boxes:
            first = (spec.count // _STEP + 1) * _STEP
            needed = next(
                (n for n in range(first, _MOST_PROPOSED + 1, _STEP) if enough(item.id, n)), None
            )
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
    return min(spec.count, _MOST_DRAWN), tuple(out)


def cached_forecast(
    revision_id: str, text: str, library_key: str, folder: str | None = None
) -> tuple[int, tuple[ClassForecast, ...]]:
    """:func:`class_forecast`, kept per revision of a document and library, and per content of
    the sensor document it names."""
    from orss.services.datasets import load_dataset

    spec = load_dataset(text, folder)
    sensor = None if spec.sensor.document is None else spec.named_sensor()
    content = "" if sensor is None else sensor.model_dump_json()
    return _forecast(revision_id, text, library_key, folder, content)


@lru_cache(maxsize=32)
def _forecast(
    revision_id: str, text: str, library_key: str, folder: str | None, sensor: str
) -> tuple[int, tuple[ClassForecast, ...]]:
    from orss.services.datasets import load_dataset
    from orss.services.recipes import asset_library

    return class_forecast(load_dataset(text, folder), asset_library(None))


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


def kind_needs(kind: str) -> tuple[Need, ...]:
    """What a new set of ``kind`` lacks before one is written: exactly what getting its data
    would download, the data of the catalogue and the models its scenes name.

    Raises:
        UnknownDatasetKindError: no such kind.
    """
    from orss.services.models import dataset_requests, needed_models
    from orss.services.recipes import asset_library

    requests = dataset_requests(dataset_document(kind, 1), asset_library(None))
    models = model_needs(needed_models(requests).models if requests else ())
    return tuple(need for need, _ in data_needs()) + (() if models is None else (models,))


def model_needs(found: Sequence[NeededModel]) -> Need | None:
    """The published models ``found`` missing, as one need."""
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
