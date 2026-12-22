"""Datasets: plan, build and check a dataset of labelled chips (docs/datasets.md).

A build renders one scene per chip. Each finished chip is kept in a cache under a key of the
dataset document, the ORSS sources, the asset library, the material pack, the sun and the gas
table, so a build that stopped resumes where it was, and a change of any of these starts anew.
"""

import contextlib
import fcntl
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import ValidationError

from orss.errors import OrssError, SpecValidationError
from orss.factory.assemble import assemble
from orss.factory.checks import changed_files, read_json, set_report
from orss.factory.chip import export_chip
from orss.factory.documents import SceneDocuments, check_held_out, scene_documents
from orss.factory.draws import SceneDraw, draw_facts, draw_scene
from orss.factory.spec import DatasetSpec
from orss.instrument.spec.models import SensorSpec
from orss.materials.pack import MaterialPack
from orss.scene.recipes.assets import AssetLibrary, install_assets
from orss.scene.spec.models import SceneSpec
from orss.services.specs.serialization import dump_yaml, parse_yaml
from orss.specs.issues import issues_from_validation_error

__all__ = [
    "CHIP_BYTES",
    "BuildReport",
    "DatasetPlan",
    "Rendered",
    "build_dataset",
    "check_dataset",
    "dataset_chip",
    "load_dataset",
    "plan_dataset",
    "render_scene",
]

CHIP_BYTES = 5_000_000
"""One chip on disk, measured at 256 x 256 pixels and five bands."""
_MOST_FAILED = 0.1
_PLAN_DRAWS = 2000
_MARKER = "dataset.json"

Progress = Callable[[float, str], None]


def load_dataset(text: str | bytes) -> DatasetSpec:
    """Read a dataset document (YAML or JSON).

    Raises:
        SpecLoadError: the text cannot be read.
        SpecValidationError: naming each field that is wrong and what would be valid.
    """
    data = parse_yaml(text, document="dataset").data
    try:
        return DatasetSpec.model_validate(data)
    except ValidationError as exc:
        raise SpecValidationError(
            issues_from_validation_error(exc, DatasetSpec, "dataset")
        ) from None


@dataclass(frozen=True)
class Rendered:
    """A run made from a scene's documents."""

    run_dir: Path
    scene: SceneSpec
    sensor: SensorSpec
    input_hash: str


Renderer = Callable[..., Rendered]


def render_scene(
    documents: SceneDocuments,
    work: Path,
    *,
    library: AssetLibrary | None,
    pack: MaterialPack | None,
    check_cancelled: Callable[[], None] | None = None,
) -> Rendered:
    """Write the documents (and their meshes) into ``work`` and run them."""
    from orss.services.run import execute_run, load_run, plan_run

    for name in ("scene", "sensor", "atmosphere", "run"):
        (work / f"{name}.yaml").write_text(dump_yaml(getattr(documents, name)), encoding="utf-8")
    if library is not None:
        install_assets(documents.scene, library, work)
    bundle, found = load_run(work / "run.yaml", pack)
    plan = plan_run(bundle, work, pack=found)
    execute_run(plan, work / "run", check_cancelled=check_cancelled)
    return Rendered(work / "run", bundle.scene, bundle.sensor, plan.input_hash)


def _chip_id(index: int) -> str:
    return f"{index:05d}"


def _chip_bytes(spec: DatasetSpec) -> int:
    bands = len(spec.sensor.bands.items)
    return int(CHIP_BYTES * (spec.sensor.chip_px / 256) ** 2 * bands / 5)


def _existing(path: Path) -> Path:
    path = path.resolve()
    while not path.exists():
        path = path.parent
    return path


def _check_disk(spec: DatasetSpec, cache: Path, out: Path, link: bool) -> None:
    """The chips must fit in the cache and in the dataset; twice over if both are on one file
    system and the dataset does not link (a clone takes less, which is not counted on)."""
    count = spec.count
    together = _existing(cache).stat().st_dev == _existing(out).stat().st_dev
    need = count * _chip_bytes(spec) * (2 if together and not link else 1)
    for folder in (cache, out):
        free = shutil.disk_usage(_existing(folder)).free
        if need > free:
            raise OrssError(
                f"{count} chips need about {need / 1e9:.2f} GB and {folder} has "
                f"{free / 1e9:.2f} GB free"
            )


@dataclass(frozen=True)
class DatasetPlan:
    """What a build would make, without rendering."""

    count: int
    splits: dict[str, int]
    recipes: dict[str, int]
    bytes: int
    held_out_assets: tuple[str, ...]


def plan_dataset(spec: DatasetSpec, library: AssetLibrary | None = None) -> DatasetPlan:
    """The chips of ``spec`` by split and recipe, and what they will weigh. Above 2000 chips
    the counts by split and recipe are those of the first 2000 scenes, scaled.

    Raises:
        AssetLibraryError: ``held_out_assets`` does not fit the library.
    """
    if library is not None:
        check_held_out(spec, library)
    # a very large set is judged by its first scenes: drawing them all takes minutes
    drawn = min(spec.count, _PLAN_DRAWS)
    draws = [draw_scene(spec, i) for i in range(drawn)]
    scale = spec.count / drawn

    def counts(names: list[str]) -> dict[str, int]:
        return {k: round(v * scale) for k, v in sorted(Counter(names).items())}

    return DatasetPlan(
        spec.count,
        counts([d.split for d in draws]),
        counts([d.recipe for d in draws]),
        spec.count * _chip_bytes(spec),
        tuple(spec.held_out_assets),
    )


@lru_cache(maxsize=1)
def _code_fingerprint() -> str:
    package = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for source in sorted(package.rglob("*.py")):
        digest.update(source.relative_to(package).as_posix().encode())
        digest.update(source.read_bytes())
    digest.update(f"numpy={np.__version__};{sys.version_info[:2]}".encode())
    return digest.hexdigest()


def _sources(pack: MaterialPack | None) -> dict[str, str]:
    """The inputs of every chip that are not in the chips, for the dataset card."""
    from orss.services.solar import open_solar

    gas = os.environ.get("ORSS_GAS_TABLE")
    if gas:
        with Path(gas).open("rb") as table:
            gas = f"{Path(gas).name}, SHA-256 {hashlib.file_digest(table, 'sha256').hexdigest()}"
    return {
        "Sun spectrum": open_solar().spectrum.label,
        "Gas absorption table": gas or "none (no gas absorption beyond the atmosphere model's)",
        "Material pack": f"SHA-256 {pack.content_sha256}" if pack is not None else "none",
    }


def _build_key(spec: DatasetSpec, library: AssetLibrary | None, pack: MaterialPack | None) -> str:
    """Of everything a chip depends on besides its number. Not of ``count`` or ``metadata``:
    adding scenes keeps the chips already made."""
    from orss.services.solar import open_solar

    parts = [
        json.dumps(spec.model_dump(mode="json", exclude={"count", "metadata"}), sort_keys=True),
        _code_fingerprint(),
        pack.content_sha256 if pack is not None else "",
        open_solar().spectrum.digest(),
    ]
    if library is not None:
        parts += [
            f"{name}:{hashlib.sha256(asset.manifest).hexdigest()}"
            for name, asset in sorted(library.assets.items())
        ]
    if gas := os.environ.get("ORSS_GAS_TABLE"):
        with Path(gas).open("rb") as table:
            parts.append(hashlib.file_digest(table, "sha256").hexdigest())
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:32]


def default_cache() -> Path:
    """``$ORSS_DATASET_CACHE``, else the user's cache directory."""
    if given := os.environ.get("ORSS_DATASET_CACHE"):
        return Path(given).expanduser()
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "orss" / "datasets"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _remove_abandoned(folder: Path) -> None:
    """The work folders of builds that were killed."""
    for work in folder.glob(".work-*"):
        pid = work.name.split("-")[1]
        if pid.isdigit() and not _alive(int(pid)):
            shutil.rmtree(work, ignore_errors=True)


def _left(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    return f"{seconds / 60:.0f} min" if seconds < 5400 else f"{seconds / 3600:.1f} h"


@contextlib.contextmanager
def _one_build(folder: Path, owner: str) -> Iterator[None]:
    """Hold the cache ``folder`` for one build; a second one is told who has it. The lock
    dies with its process."""
    with (folder / ".lock").open("a+", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.seek(0)
            raise OrssError(
                f"another build of this dataset is running ({lock.read() or 'unknown'}); wait "
                "for it or cancel it"
            ) from None
        lock.truncate(0)
        lock.write(owner)
        lock.flush()
        yield


def _make_chip(
    spec: DatasetSpec,
    draw: SceneDraw,
    out: Path,
    *,
    library: AssetLibrary | None,
    pack: MaterialPack | None,
    render: Renderer,
    check_cancelled: Callable[[], None] | None,
) -> None:
    documents = scene_documents(spec, draw, library)
    with tempfile.TemporaryDirectory(prefix=f".work-{os.getpid()}-", dir=out.parent) as folder:
        work = Path(folder)
        made = render(documents, work, library=library, pack=pack, check_cancelled=check_cancelled)
        export_chip(
            made.run_dir,
            made.scene,
            made.sensor,
            work,
            out,
            _chip_id(draw.index),
            draw_facts(spec, draw),
            image_id=draw.index,
            input_hash=made.input_hash,
        )


def dataset_chip(
    spec: DatasetSpec,
    index: int,
    out: str | os.PathLike[str],
    *,
    library: AssetLibrary | None = None,
    pack: MaterialPack | None = None,
    render: Renderer | None = None,
) -> Path:
    """Render chip ``index`` of the dataset alone, into the new folder ``out``."""
    target = Path(out)
    if target.exists():
        raise OrssError(f"{target} already exists; choose a new folder")
    target.parent.mkdir(parents=True, exist_ok=True)
    _make_chip(
        spec,
        draw_scene(spec, index),
        target,
        library=library,
        pack=pack,
        render=render or render_scene,
        check_cancelled=None,
    )
    return target


@dataclass(frozen=True)
class BuildReport:
    """What a build made."""

    out: Path
    chips: int
    reused: int
    failed: int
    complete: bool
    fails: tuple[str, ...]
    release: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return self.complete and not self.fails


def build_dataset(
    spec: DatasetSpec,
    out: str | os.PathLike[str],
    *,
    library: AssetLibrary | None = None,
    pack: MaterialPack | None = None,
    cache: str | os.PathLike[str] | None = None,
    link: bool = False,
    render: Renderer | None = None,
    progress: Progress | None = None,
    check_cancelled: Callable[[], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    rendered: Callable[[Path], None] | None = None,
    owner: str = "",
) -> BuildReport:
    """Render the chips of ``spec``, one at a time, and write the dataset into ``out``.

    Chips already in the cache are not rendered again. A chip that fails is recorded in
    ``failures.jsonl`` with its draw and the build goes on, without another seed (that would
    bias the set); the build stops once more than a tenth of the chips have failed, and the
    set is then marked incomplete.

    Args:
        spec: the dataset document.
        out: the dataset's folder; must not exist or be empty.
        library, pack: asset library and material pack for the recipes.
        cache: where finished chips are kept; default :func:`default_cache`.
        link: the dataset's chip files are hard links to the cache's (no extra space; editing
            one in place changes the cache) instead of copies.
        render: makes a run from a scene's documents; default :func:`render_scene`.
        progress: told the fraction done and a message; after two chips rendered in this
            build, the expected total time.
        rendered: told the folder of each chip rendered by this build.
        owner: who is building, said to a second build of the same cache.
        check_cancelled: raises to stop the build; finished chips stay in the cache.

    Raises:
        OrssError: ``out`` is not empty, the disk is too small for the chips, or another
            build is using the cache.
        AssetLibraryError: ``held_out_assets`` does not fit the library.
    """
    target = Path(out)
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise OrssError(f"{target} exists and is not empty; choose a new folder")
    if library is not None:
        check_held_out(spec, library)
    root = Path(cache) if cache is not None else default_cache()
    _check_disk(spec, root, target, link)
    folder = root / _build_key(spec, library, pack)
    folder.mkdir(parents=True, exist_ok=True)
    with _one_build(folder, owner or f"process {os.getpid()}"):
        _remove_abandoned(folder)

        cancelled = False

        def stop() -> None:
            nonlocal cancelled
            if check_cancelled is not None:
                try:
                    check_cancelled()
                except BaseException:
                    cancelled = True
                    raise

        def tell(done: int, message: str) -> None:
            if progress is not None:
                progress(done / spec.count, message)

        chips: dict[str, Path] = {}
        failures: list[dict[str, Any]] = []
        reused = 0
        seconds: list[float] = []
        for index in range(spec.count):
            stop()
            chip = folder / _chip_id(index)
            if chip.exists():
                if not changed_files(chip):
                    chips[chip.name] = chip
                    reused += 1
                    continue
                tell(index, f"chip {index + 1} in the cache was changed; rendering it again")
                shutil.rmtree(chip)
            need = 2 * _chip_bytes(spec)
            if min(shutil.disk_usage(_existing(p)).free for p in (folder, target)) < need:
                tell(index, f"under {need / 1e6:.0f} MB of disk is free; stopping")
                break
            draw = draw_scene(spec, index)
            eta = ""
            if len(seconds) >= 2:
                left = math.fsum(seconds) / len(seconds) * (spec.count - index)
                eta = f"; about {_left(left)} left"
            tell(index, f"chip {index + 1} of {spec.count}: {draw.recipe}, {draw.split}{eta}")
            began = clock()
            try:
                _make_chip(
                    spec,
                    draw,
                    chip,
                    library=library,
                    pack=pack,
                    render=render or render_scene,
                    check_cancelled=stop,
                )
            except Exception as exc:
                if cancelled:
                    raise
                failures.append(
                    {**draw_facts(spec, draw), "error": f"{type(exc).__name__}: {exc}"[:2000]}
                )
                tell(index + 1, f"chip {index + 1} failed: {type(exc).__name__}: {exc}"[:300])
                if len(failures) > _MOST_FAILED * spec.count:
                    tell(index + 1, "more than a tenth of the chips failed; stopping")
                    break
                continue
            chips[chip.name] = chip
            seconds.append(clock() - began)
            if rendered is not None:
                rendered(chip)
            left = spec.count - index - 1
            if len(seconds) == 2 and left:
                total = math.fsum(seconds) / 2 * left
                tell(
                    index + 1,
                    f"from the first two chips: about {total / 60:.0f} min for the other {left}",
                )

        target.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
        try:
            report = assemble(
                spec,
                chips,
                staging,
                failures=failures,
                wanted=spec.count,
                link=link,
                sources=_sources(pack),
            )
            (staging / "dataset.yaml").write_text(
                dump_yaml(spec.model_dump(mode="json", exclude_defaults=False)), encoding="utf-8"
            )
            (staging / _MARKER).write_text(
                json.dumps({"kind": "orss-dataset", "cache_key": folder.name}) + "\n",
                encoding="utf-8",
            )
            staging.chmod(0o755)
            if target.exists():
                target.rmdir()  # empty, checked above
            staging.rename(target)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        tell(spec.count, "written")
        return BuildReport(
            target,
            len(chips),
            reused,
            len(failures),
            report["complete"],
            tuple(report["fails"]),
            tuple(report["release"]),
        )


def check_dataset(out: str | os.PathLike[str]) -> dict[str, Any]:
    """Check a built dataset again (:func:`~orss.factory.checks.set_report`), writing nothing.

    Raises:
        OrssError: ``out`` is not a dataset folder.
    """
    folder = Path(out)
    if not (folder / _MARKER).is_file():
        raise OrssError(f"{folder} is not a dataset: it has no {_MARKER}")
    spec = load_dataset((folder / "dataset.yaml").read_text(encoding="utf-8"))
    chips = {p.name: p for p in sorted((folder / "chips").iterdir()) if p.is_dir()}
    report = set_report(spec, chips)
    # the manifest holds each chip's hashes, so that an edited chip.json is found too
    for line in (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        chip = chips.get(entry["id"])
        if chip is None:
            report["fails"].append(f"{entry['id']}: in the manifest but not in chips")
        elif read_json(chip / "chip.json").get("sha256_of_values") != entry["sha256_of_values"]:
            report["fails"].append(f"{entry['id']}: its hashes differ from the manifest's")
    report["complete"] = len(chips) == spec.count
    return report
