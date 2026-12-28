"""Datasets: plan, build and check a dataset of labelled chips (docs/guides/datasets.md).

A build renders one scene per chip. Each finished chip is kept in a cache under a key of the
dataset document, the ORSS sources and package versions, the asset library, the material and
leaf packs, the sun and the gas table, so a build that stopped resumes where it was, and a
change of any of these starts anew. Builds may share a cache: one renders a chip while the
others wait for it. One build at a time writes to an output folder.
"""

import errno
import glob
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache, partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError
from pydantic_core import PydanticCustomError

from orss import _os, rust_core
from orss._folders import cache_dir
from orss.errors import (
    AssetLibraryError,
    DiskSpaceError,
    GasError,
    ModelsMissingError,
    NothingMadeError,
    OrssError,
    SiteChangedError,
    SpecValidationError,
)
from orss.factory.assemble import assemble, manifest_entry, noise_summary, split_annotations
from orss.factory.checks import (
    damaged_files,
    file_digests,
    hash_record,
    is_for_release,
    read_json,
    set_report,
)
from orss.factory.chip import BandFacts, export_chip
from orss.factory.documents import SceneDocuments, check_held_out, scene_documents
from orss.factory.draws import SceneDraw, draw_facts, draw_scene, fill_warning, split_and_recipe
from orss.factory.noise import HELD, SAMPLES_NEEDED, region_name
from orss.factory.sensor import preset_licence
from orss.factory.site import SiteModel
from orss.factory.spec import DatasetSpec
from orss.instrument import band_radiance
from orss.instrument.spec.models import SensorSpec
from orss.materials.pack import MaterialPack
from orss.scene.recipes.assets import AssetLibrary, install_assets
from orss.scene.spec.models import SceneSpec
from orss.services.data_files import gas_record, sun_record
from orss.services.file_lock import held
from orss.services.specs.serialization import dump_yaml, parse_yaml
from orss.specs.base import pointer_of
from orss.specs.codes import IssueCode
from orss.specs.issues import Issue, issues_from_validation_error

if TYPE_CHECKING:
    from orss.services.models import NeededModel
    from orss.services.run.plan import RunPlan

__all__ = [
    "BuildReport",
    "DatasetPlan",
    "Rendered",
    "build_dataset",
    "check_dataset",
    "current_build_key",
    "dataset_chip",
    "finish_dataset",
    "input_gaps",
    "input_warnings",
    "load_dataset",
    "noise_outlook",
    "plan_dataset",
    "render_scene",
]

# a named sensor's chip also holds image.npz and dn.tif, per pixel and band
_BYTES_PIXEL_BAND_NAMED = 18
# one chip on disk: a part per pixel (labels) and a part per pixel and band (the images),
# above what 64, 128 and 256 pixel chips of five bands weighed
_BYTES_PIXEL, _BYTES_PIXEL_BAND, _BYTES_CHIP = 40, 10, 30_000
# samples per pixel at which the trial chips (256 pixels, five bands) would have met the noise
# the versions that can change a chip's values besides ORSS itself
_PACKAGES = ("numpy", "scipy", "PythonicDISORT", "mitsuba", "drjit", "tifffile", "pillow")
_MOST_FAILED = 0.1
_MOST_SENSOR_BYTES = 4_000_000
_PLAN_DRAWS = 2000
_MARKER = "dataset.json"

Progress = Callable[[float, str], None]
Journal = Callable[[Mapping[str, Any]], None]


def load_dataset(text: str | bytes, folder: str | os.PathLike[str] | None = None) -> DatasetSpec:
    """Read a dataset document (YAML or JSON). ``folder`` is where ``sensor.document`` starts:
    the dataset document's folder, or the project's.

    Raises:
        SpecLoadError: the text cannot be read.
        SpecValidationError: naming each field that is wrong and what would be valid.
    """
    data = parse_yaml(text, document="dataset").data
    try:
        spec = DatasetSpec.model_validate(data)
    except ValidationError as exc:
        raise SpecValidationError(
            issues_from_validation_error(exc, DatasetSpec, "dataset")
        ) from None
    if spec.sensor.document is None or folder is None:
        return spec
    sensor = _read_sensor(Path(folder), spec.sensor.document)
    try:
        return spec.with_sensor_document(sensor)
    except PydanticCustomError as exc:
        problems = (exc.context or {}).get("problems", ())
        raise SpecValidationError(
            [Issue("dataset", pointer_of(p.path), p.code, p.message, p.value) for p in problems]
        ) from None


def _read_sensor(folder: Path, path: str) -> SensorSpec:
    from orss.services.specs.documents import load_text

    def refuse(message: str) -> SpecValidationError:
        return SpecValidationError(
            [Issue("dataset", "/sensor/document", IssueCode.REFERENCE_NOT_FOUND, message, path)]
        )

    target = (folder / path).resolve()
    if folder.resolve() not in target.parents:
        raise refuse("must stay within the folder of the dataset document")
    try:
        if target.stat().st_size > _MOST_SENSOR_BYTES:
            raise refuse(f"is larger than {_MOST_SENSOR_BYTES} bytes")
        text = target.read_bytes()
    except OSError:
        raise refuse(f"there is no sensor document {path} beside the dataset document") from None
    found = load_text(text, kind="sensor", source=path)
    assert isinstance(found, SensorSpec)  # noqa: S101 - the kind was asked for
    return found


@dataclass(frozen=True)
class Rendered:
    """A run made from a scene's documents."""

    run_dir: Path
    scene: SceneSpec
    sensor: SensorSpec
    input_hash: str
    warnings: tuple[str, ...] = ()
    """What the run said limits its picture."""
    assets_dir: Path | None = None
    """Where the scene's mesh files are; the work folder if ``None``."""
    bands: BandFacts | None = None
    """For a set with a named sensor."""


Renderer = Callable[..., Rendered]


def render_scene(
    documents: SceneDocuments,
    work: Path,
    *,
    library: AssetLibrary | None,
    pack: MaterialPack | None,
    check_cancelled: Callable[[], None] | None = None,
    leaves: MaterialPack | None = None,
) -> Rendered:
    """Write the documents (and their meshes) into ``work`` and run them. A site chip's scene
    is already validated: no document of it is written or read."""
    from orss.services.run import execute_run, load_run, plan_run

    if documents.site is not None:
        return _render_site(
            documents, work, pack=pack, check_cancelled=check_cancelled, leaves=leaves
        )
    for name in ("scene", "sensor", "atmosphere", "run"):
        (work / f"{name}.yaml").write_text(dump_yaml(getattr(documents, name)), encoding="utf-8")
    if library is not None:
        install_assets(documents.scene, library, work)
    bundle, found = load_run(work / "run.yaml", pack)
    plan = plan_run(bundle, work, pack=found, leaves=leaves)
    execute_run(plan, work / "run", check_cancelled=check_cancelled)
    said = tuple(dict.fromkeys(i.message.replace(str(work), ".") for i in plan.warnings))
    facts = _band_facts(plan) if documents.named_sensor else None
    return Rendered(work / "run", bundle.scene, bundle.sensor, plan.input_hash, said, bands=facts)


def _band_facts(plan: "RunPlan") -> BandFacts:
    """The atmosphere's share of each band, from the tables of the run (read from their
    cache). The share is ``(E_dir T_dir + E_sky T_dir + E_global t_diff) / E_toa`` with the
    irradiances on the level ground: what a white, level ground adds to the apparent
    reflectance, without the light between ground and sky."""
    from orss.services.run.colour import irradiance_factor
    from orss.services.run.pipeline import reflectance_per_radiance

    tables = plan.atmosphere.compute_tables()
    cos_sun = tables.geometry.cos_solar_zenith
    views = np.array([b.horizontal_irradiance_factor for b in tables.sky_bases])
    arriving = (
        tables.two_way_direct_w_m2_nm * cos_sun
        + views @ tables.two_way_sky_w_m2_sr_nm
        + tables.transmittance_up_diffuse * tables.global_horizontal_irradiance_w_m2_nm()
    )

    def mean(spectrum: "NDArray[np.float64]") -> "NDArray[np.float64]":
        found = band_radiance(spectrum, plan.grid, plan.band_set)
        return np.asarray(found.mean_radiance_w_m2_sr_nm, np.float64)

    share = mean(arriving) / mean(tables.solar_irradiance_toa_w_m2_nm * cos_sun)
    ratio = plan.ratio
    return BandFacts(
        np.asarray(share, np.float64),
        irradiance_factor(plan, tables),
        ratio,
        None if ratio is None else reflectance_per_radiance(plan, tables),
    )


def _render_site(
    documents: SceneDocuments,
    work: Path,
    *,
    pack: MaterialPack | None,
    check_cancelled: Callable[[], None] | None,
    leaves: MaterialPack | None,
) -> Rendered:
    from orss.services.dataset_site import site_bundle
    from orss.services.run import execute_run, plan_run

    assert documents.site is not None  # noqa: S101 - a site chip
    folder = documents.site.folder
    bundle = site_bundle(documents)
    plan = plan_run(bundle, folder, pack=pack, leaves=leaves)
    execute_run(plan, work / "run", check_cancelled=check_cancelled)
    said = tuple(
        dict.fromkeys(
            i.message.replace(str(work), ".").replace(str(folder), ".") for i in plan.warnings
        )
    )
    facts = _band_facts(plan) if documents.named_sensor else None
    return Rendered(
        work / "run", bundle.expanded_scene, bundle.sensor, plan.input_hash, said, folder, facts
    )


def _chip_id(index: int) -> str:
    return f"{index:05d}"


def _chip_bytes(spec: DatasetSpec) -> int:
    each = _BYTES_PIXEL_BAND_NAMED if spec.sensor.is_named() else _BYTES_PIXEL_BAND
    pixel = _BYTES_PIXEL + each * spec.band_count()
    return spec.sensor.chip_px**2 * pixel + _BYTES_CHIP


def _existing(path: Path) -> Path:
    path = path.resolve()
    while not path.exists():
        path = path.parent
    return path


def _check_disk(spec: DatasetSpec, folder: Path, out: Path, link: bool) -> None:
    """The chips still to be made must fit in the cache's ``folder`` and in the dataset; twice
    over if both are on one file system and the dataset does not link (a clone takes less,
    which is not counted on)."""
    missing = sum(not (folder / _chip_id(i) / "chip.json").is_file() for i in range(spec.count))
    together = _existing(folder).stat().st_dev == _existing(out).stat().st_dev
    each = _chip_bytes(spec)
    needs = (
        [(folder, missing * each * (1 if link else 2))]
        if together
        else [(folder, missing * each), (out, spec.count * each)]
    )
    for place, need in needs:
        free = shutil.disk_usage(_existing(place)).free
        if need > free:
            raise DiskSpaceError(
                f"{missing} chips to render need about {need / 1e9:.2f} GB and {place} has "
                f"{free / 1e9:.2f} GB free"
            )


def memory_shortage(spec: DatasetSpec) -> str | None:
    """Why one chip does not fit in this computer's memory, with ways out; None if it does."""
    from orss.services.dataset_timing import chip_memory_bytes
    from orss.services.run.estimate import memory_budget_bytes

    if not spec.sensor.is_named():  # the drone camera's sets run as they did
        return None
    need, budget = chip_memory_bytes(spec), memory_budget_bytes()
    if need <= budget:
        return None
    return (
        f"one chip needs about {need / 1e9:.0f} GB of memory and {budget / 1e9:.0f} GB can be "
        f"used (80 % of this machine, or ORSS_MEMORY_BUDGET_GB): lower sensor.chip_px (now "
        f"{spec.sensor.chip_px}), take a sensor with fewer bands (now {spec.band_count()}), or "
        "build on a computer with more memory"
    )


def _check_memory(spec: DatasetSpec) -> None:
    if why := memory_shortage(spec):
        raise SpecValidationError(
            [Issue("dataset", "/sensor/chip_px", IssueCode.TOO_LARGE, why, spec.sensor.chip_px)]
        )


def noise_outlook(recipe: str, samples: int) -> str:
    """Which regions of chips of ``recipe`` at ``samples`` per pixel were noisier than the rule
    allows in trial scenes (:mod:`orss.factory.noise`): a hint, not a forecast. The terminal's
    figures were measured with the default blur, the others without."""
    if recipe == "site":
        return (
            f"site: {samples} samples per pixel; how noisy your scene comes out is not measured "
            "beforehand, check.json says after a build"
        )
    needed = SAMPLES_NEEDED[recipe]
    above = [
        f"{region_name(region)} (needs about {n}{'' if region in HELD[recipe] else ', accepted'})"
        for region, n in needed.items()
        if samples < n
    ]
    found = f"noisier than the rule allows: {', '.join(above)}" if above else "no region noisier"
    if recipe == "terminal":
        how, note = "with the default blur", "a few chips only"
    else:
        how = "without blur"
        note = "blur lowers noise, and these figures have not been measured with it"
    return f"{recipe}: {samples} samples per pixel; in trial scenes {how}, {found} ({note})"


def named_sensor_notes(spec: DatasetSpec) -> tuple[str, ...]:
    """What a plan must say of a named sensor beside its numbers."""
    sensor = spec.named_sensor()
    if sensor is None:
        return ()
    notes = ["the time shown for a named sensor is a rough figure, not measured"]
    if sensor.has_digital_numbers:
        table = sensor.band_table()
        judged = any(abs(b.center_nm - w) <= b.fwhm_nm / 2 for b in table for w in (560, 840))
        if not judged:
            notes.append(
                "the renderer's noise is measured at 560 and 840 nm only, where this sensor has "
                "no band: it cannot be judged, and the set is not cleared for release"
            )
        elif sensor.noise is None and len(table) >= 100:
            notes.append(
                "narrow bands collect little light, so the renderer's noise is large beside the "
                "sensor's: a releasable set needs many more samples_per_pixel (for the 211-band "
                "example about 700 for a car park instead of 96; an estimate)"
            )
    return tuple(notes)


@dataclass(frozen=True)
class DatasetPlan:
    """What a build would make, without rendering."""

    count: int
    splits: dict[str, int]
    recipes: dict[str, int]
    bytes: int
    """One copy of the chips; a build needs as much again for its cache."""
    held_out_assets: tuple[str, ...]
    noise: tuple[str, ...] = ()
    missing_models: "tuple[NeededModel, ...]" = ()
    """Published models its scenes name that have not been fetched."""
    scenes_looked_at: int = 0
    """For ``missing_models``; below ``count``, later scenes may name more."""
    site: tuple[str, ...] = ()
    """For a site dataset read with its scene: blocks, objects and classes per split."""
    site_warnings: tuple[str, ...] = ()


_PLAN_SCENES = 500
"""Most scenes a plan writes to find missing models; a build writes all."""


def plan_dataset(
    spec: DatasetSpec,
    library: AssetLibrary | None = None,
    *,
    scenes: int = _PLAN_SCENES,
    folder: str | os.PathLike[str] | None = None,
    scene_text: str | None = None,
) -> DatasetPlan:
    """The chips of ``spec`` by split and recipe, what they will weigh, and whether their
    samples are likely to meet the noise rule. Above 2000 chips the counts by split and recipe
    are those of the first 2000 scenes, scaled.

    With ``folder``, a site dataset's scene is read and checked too
    (:func:`~orss.services.dataset_site.open_site`).

    Raises:
        AssetLibraryError: ``held_out_assets`` does not fit the library.
        OrssError, SpecValidationError: a site that cannot be used.
    """
    lines: tuple[str, ...] = ()
    said: tuple[str, ...] = ()
    if spec.recipe == "site":
        library = None  # the scene's own objects
        if folder is not None:
            from orss.services.dataset_site import open_site, site_summary

            lines, said = site_summary(open_site(spec, folder, scene_text=scene_text))
    if warning := fill_warning(spec):
        said = (*said, warning)
    if library is not None:
        check_held_out(spec, library)
    # a very large set is judged by its first scenes: drawing them all takes minutes
    drawn = min(spec.count, _PLAN_DRAWS)
    draws = [split_and_recipe(spec, i) for i in range(drawn)]
    scale = spec.count / drawn

    def counts(names: list[str]) -> dict[str, int]:
        return {k: round(v * scale) for k, v in sorted(Counter(names).items())}

    recipes = counts([recipe for _, recipe in draws])
    said = (*said, *spec.scale_warnings(), *named_sensor_notes(spec))
    if short := memory_shortage(spec):
        said = (*said, f"the build will be refused: {short}")
    from orss.services.models import dataset_requests, needed_models

    requests = dataset_requests(spec, library, scenes=scenes)
    missing = needed_models(requests).models if requests else ()
    return DatasetPlan(
        spec.count,
        counts([split for split, _ in draws]),
        recipes,
        spec.count * _chip_bytes(spec),
        tuple(spec.held_out_assets),
        tuple(noise_outlook(r, spec.samples_of(r)) for r in recipes),
        missing,
        min(spec.count, scenes),
        lines,
        said,
    )


_SUN_GAP = {
    "off": "the measured solar spectrum is switched off",
    "missing": "the measured solar spectrum is not here",
    "rejected": "the measured solar spectrum that is here cannot be used",
}
_GAS_GAP = {
    "off": "the gas table is switched off",
    "missing": "the gas table is not here",
    "rejected": "the gas table that is here cannot be used (damaged, or an old build)",
}


def input_gaps() -> tuple[tuple[str, str, str], ...]:
    """``("sun" | "gas", "off" | "missing" | "rejected", sentence)`` for each input of a build
    that is not there, so that an interface can add what to do."""
    from orss.services.find_data import data_absence
    from orss.services.solar import open_solar

    found: list[tuple[str, str, str]] = []
    if open_solar().spectrum.is_synthetic:
        state = data_absence("sun")
        said = f"the sun is a synthetic black body, not a measurement: {_SUN_GAP[state]}"
        found.append(("sun", state, said))
    if not os.environ.get("ORSS_GAS_TABLE"):
        state = data_absence("gas")
        said = f"no gas absorption, so water vapour and oxygen bands are missing: {_GAS_GAP[state]}"
        found.append(("gas", state, said))
    return tuple(found)


def input_warnings() -> tuple[str, ...]:
    """What is wrong with the inputs of every chip a build would make now."""
    return tuple(said for *_, said in input_gaps())


@lru_cache(maxsize=1)
def _code_fingerprint() -> str:
    package = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    # data files too (as for the pack cache): tables and presets feed recorded values
    for source in sorted(package.rglob("*")):
        if not source.is_file() or source.suffix == ".pyc":
            continue
        digest.update(source.relative_to(package).as_posix().encode())
        digest.update(source.read_bytes())
    digest.update(f"{sys.version_info[:2]}".encode())
    return digest.hexdigest()


def _package_versions() -> str:
    found = []
    for name in _PACKAGES:
        try:
            found.append(f"{name}={version(name)}")
        except PackageNotFoundError:
            found.append(f"{name}=none")
    return ";".join(found)


def _file_sha256(path: str) -> str:
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _sources(pack: MaterialPack | None, leaves: MaterialPack | None) -> dict[str, str]:
    """The inputs of every chip that are not in the chips, with what cites them, for the
    dataset card."""
    from orss.atmosphere.gas import load_gas_table
    from orss.services.solar import open_solar

    spectrum = open_solar().spectrum
    record = sun_record(spectrum.label, spectrum.is_synthetic)
    sun = spectrum.label if record is None else record.line()
    gas = os.environ.get("ORSS_GAS_TABLE")
    terms = "none (no gas absorption beyond the atmosphere model's)"
    if gas:
        try:
            terms = gas_record(load_gas_table(gas)).line()
        except (GasError, OSError):
            terms = f"a file that cannot be read, SHA-256 {_file_sha256(gas)}"
    return {
        "Sun spectrum": sun,
        "Gas absorption table": terms,
        "Material pack": f"SHA-256 {pack.content_sha256}" if pack is not None else "none",
        "Leaf pack": f"SHA-256 {leaves.content_sha256}" if leaves is not None else "none",
    }


def _plain(spec: DatasetSpec, **dump: Any) -> dict[str, Any]:
    """The document as data; ``recipe``, ``site`` and ``car_park.fill_image`` only where it has
    them, so that others are written as before there were any."""
    data = spec.model_dump(mode="json", **dump)
    if spec.recipe is None:
        data.pop("recipe", None)
        data.pop("site", None)
    if spec.car_park.fill_image is None:
        data.get("car_park", {}).pop("fill_image", None)
    _plain_sensor(spec, data)
    return data


def _plain_sensor(spec: DatasetSpec, data: dict[str, Any]) -> None:
    """A named sensor is written without the defaults it replaces, which the document may not
    hold; a set of ``bands`` without the names, as before there were any."""
    sensor = data.get("sensor", {})
    if not spec.sensor.is_named():
        sensor.pop("preset", None)
        sensor.pop("document", None)
        return
    keep = {"chip_px", "preset", "document"}
    data["sensor"] = {k: v for k, v in sensor.items() if k in keep and v is not None}
    if "gsd_m" not in spec.view.model_fields_set:
        data.get("view", {}).pop("gsd_m", None)


def _build_key(
    spec: DatasetSpec,
    library: AssetLibrary | None,
    pack: MaterialPack | None,
    leaves: MaterialPack | None = None,
    site: SiteModel | None = None,
) -> str:
    """Of everything a chip depends on besides its number. Not of ``count`` or ``metadata``:
    adding scenes keeps the chips already made."""
    from orss.services.solar import open_solar

    parts = [
        json.dumps(_plain(spec, exclude={"count", "metadata"}), sort_keys=True),
        _code_fingerprint(),
        _package_versions(),
        json.dumps(rust_core.core_in_use(), sort_keys=True),  # the last bits may differ
        pack.content_sha256 if pack is not None else "",
        leaves.content_sha256 if leaves is not None else "",
        open_solar().spectrum.digest(),
    ]
    if library is not None:
        parts += [
            f"{name}:{hashlib.sha256(asset.manifest).hexdigest()}:"
            f"{hashlib.sha256(asset.attribution).hexdigest()}"
            + (f":{asset.plays}:{asset.kind}" if asset.plays else "")
            for name, asset in sorted(library.assets.items())
        ]
    if spec.sensor.document is not None:  # presets are part of the code's fingerprint
        named = spec.named_sensor()
        assert named is not None  # noqa: S101 - the set names a document
        parts.append(named.model_dump_json())
    if site is not None:
        parts.append(site.digest)
    if gas := os.environ.get("ORSS_GAS_TABLE"):
        parts.append(_file_sha256(gas))
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:32]


def current_build_key(
    spec: DatasetSpec,
    library: AssetLibrary | None,
    *,
    folder: str | os.PathLike[str] | None = None,
    scene_text: str | None = None,
) -> str | None:
    """The folder of the cache a build of ``spec`` started now would use; None if its inputs
    cannot be opened (the build would refuse)."""
    from orss.services.run.plan import open_leaves, open_materials

    try:
        pack, leaves = open_materials(None), open_leaves(None)
        site = None
        if spec.recipe == "site":
            from orss.services.dataset_site import open_site

            if folder is None:
                return None
            library = None
            site = open_site(spec, folder, scene_text=scene_text, pack=pack)
        return _build_key(spec, library, pack, leaves, site)
    except (OrssError, OSError):
        return None


def default_cache() -> Path:
    """``$ORSS_DATASET_CACHE``, else the user's cache directory."""
    if given := os.environ.get("ORSS_DATASET_CACHE"):
        return Path(given).expanduser()
    if (base := cache_dir()) is None:
        raise OrssError("no home directory; set ORSS_DATASET_CACHE to a folder for the chips")
    return base / "datasets"


def _remove_abandoned(folder: Path, prefix: str) -> None:
    """The folders ``<prefix><pid>-...`` of builds that were killed."""
    for work in folder.glob(f"{glob.escape(prefix)}*"):
        pid = work.name[len(prefix) :].split("-")[0]
        if pid.isdigit() and not _os.process_alive(int(pid)):
            _os.remove_tree(work, ignore_errors=True)


def _left(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    return f"{seconds / 60:.0f} min" if seconds < 5400 else f"{seconds / 3600:.1f} h"


def _require_unchanged(site: SiteModel) -> None:
    from orss.services.dataset_site import require_unchanged

    require_unchanged(site)


def _make_chip(
    spec: DatasetSpec,
    draw: SceneDraw,
    out: Path,
    *,
    library: AssetLibrary | None,
    pack: MaterialPack | None,
    render: Renderer,
    check_cancelled: Callable[[], None] | None,
    record: bool,
    sources: Mapping[str, str],
    site: SiteModel | None = None,
) -> None:
    """Make the chip's folder ``out``, whole or not at all; with ``record`` also the hashes of
    its files beside it (:func:`~orss.factory.checks.hash_record`)."""
    documents = scene_documents(spec, draw, library, site)
    work = Path(tempfile.mkdtemp(prefix=f".work-{os.getpid()}-", dir=out.parent))
    try:
        made = render(documents, work, library=library, pack=pack, check_cancelled=check_cancelled)
        chip = work / "chip"
        export_chip(
            made.run_dir,
            made.scene,
            made.sensor,
            made.assets_dir or work,
            chip,
            _chip_id(draw.index),
            {
                **draw_facts(spec, draw),
                "warnings": [*made.warnings, *(() if site is None else site.warnings)],
            },
            image_id=draw.index,
            input_hash=made.input_hash,
            sources=sources,
            extent=documents.extent,
            other_surfaces=site is not None,
            bands=made.bands,
        )
        if site is not None:
            _require_unchanged(site)  # right before the chip is stored under the site's key
        if record:
            written = work / "hashes.json"
            written.write_text(json.dumps(file_digests(chip)), encoding="utf-8")
            _os.replace(written, hash_record(out))
        _os.rename(chip, out)
        del made  # it may map files in the work folder
    finally:
        _os.remove_tree(work, ignore_errors=True)


def dataset_chip(
    spec: DatasetSpec,
    index: int,
    out: str | os.PathLike[str],
    *,
    library: AssetLibrary | None = None,
    pack: MaterialPack | None = None,
    render: Renderer | None = None,
    folder: str | os.PathLike[str] | None = None,
) -> Path:
    """Render chip ``index`` of the dataset alone, into the new folder ``out``. ``folder``: a
    site dataset's (:func:`build_dataset`)."""
    target = Path(out)
    if target.exists():
        raise OrssError(f"{target} already exists; choose a new folder")
    from orss.services.run.plan import open_leaves, open_materials

    target.parent.mkdir(parents=True, exist_ok=True)
    pack, leaves = open_materials(pack), open_leaves(None)
    site = _open_site(spec, folder, None, pack)
    if site is not None:
        library = None
    _make_chip(
        spec,
        draw_scene(spec, index, None if site is None else site.facts),
        target,
        library=library,
        pack=pack,
        render=render or partial(render_scene, leaves=leaves),
        check_cancelled=None,
        record=False,
        sources=_sources(pack, leaves),
        site=site,
    )
    return target


STOPPED_DISK_FULL = "disk_full"
"""The marker's ``stopped_code`` for a build that ran out of disk."""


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
    """Why the set is not for release, chip by chip."""
    held_back: str = ""
    """The same in one line."""
    warnings: tuple[str, ...] = ()
    """What is wrong with the inputs of every chip."""
    stopped: str = ""
    """Why the build ended before its last chip, if it did."""
    for_release: bool = False
    """As ``check.json`` states it (:func:`~orss.factory.checks.is_for_release`)."""

    @property
    def ok(self) -> bool:
        return self.complete and not self.fails


def _destination(out: str | os.PathLike[str], cache: Path) -> Path:
    """``out`` resolved, refused where writing a dataset there would harm something."""
    given = Path(out)
    if _os.is_link_path(given):
        raise OrssError(f"{given} is a link; name the folder itself")
    target = given.resolve()
    if target == Path.cwd().resolve():
        raise OrssError(f"{out} is the current folder; name a new folder for the dataset")
    root = cache.resolve()
    if target == root or root in target.parents or target in root.parents:
        raise OrssError(f"{target} and the cache {root} must lie outside each other")
    if (target / _MARKER).is_file():
        raise OrssError(
            f"{target} exists and is not empty: it holds a dataset already, finished or not. "
            "Delete or rename it, or choose a new folder; finished chips come from the cache"
        )
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise OrssError(f"{target} exists and is not empty; choose a new folder")
    return target


def _move_into_place(staging: Path, target: Path) -> Path:
    """Rename ``staging`` to ``target``, or beside it if something has appeared there."""
    final = target
    for number in range(2, 1000):
        try:
            if final.is_dir() and not _os.is_link_path(final):
                final.rmdir()  # only an empty one
            if not os.path.lexists(final):
                _os.rename(staging, final)
                return final
        except OSError as exc:
            if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                raise
        final = target.with_name(f"{target.name}-{number}")
    raise OrssError(f"no free name beside {target} for the dataset")


def _ends_the_build(exc: BaseException | None) -> bool:
    """A full disk, too little memory, a place that may not be written or a model that cannot
    be used: not a fault of the chip that met it."""
    while exc is not None:
        # a model that is missing or damaged: dropping its chips would bias the dataset
        if isinstance(exc, (MemoryError, AssetLibraryError)):
            return True
        if isinstance(exc, OSError) and exc.errno in (
            errno.ENOSPC,
            errno.EDQUOT,
            errno.EACCES,
            errno.EPERM,
            errno.EROFS,
        ):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _open_site(
    spec: DatasetSpec,
    folder: str | os.PathLike[str] | None,
    scene_text: str | None,
    pack: MaterialPack | None,
) -> SiteModel | None:
    if spec.recipe != "site":
        return None
    from orss.services.dataset_site import open_site

    if folder is None:
        raise OrssError("a site dataset needs the folder its site.scene starts at")
    return open_site(spec, folder, scene_text=scene_text, pack=pack)


def build_dataset(
    spec: DatasetSpec,
    out: str | os.PathLike[str],
    *,
    library: AssetLibrary | None = None,
    pack: MaterialPack | None = None,
    leaves: MaterialPack | None = None,
    cache: str | os.PathLike[str] | None = None,
    link: bool = False,
    render: Renderer | None = None,
    progress: Progress | None = None,
    check_cancelled: Callable[[], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    journal: Journal | None = None,
    folder: str | os.PathLike[str] | None = None,
    scene_text: str | None = None,
) -> BuildReport:
    """Render the chips of ``spec``, one at a time, and write the dataset into ``out``.

    Chips already in the cache are not rendered again. A chip that fails is recorded in
    ``failures.jsonl`` with its draw and the build goes on, without another seed (that would
    bias the set); the build stops once more than a tenth of the chips have failed, and the
    set is then marked incomplete. A full disk, too little memory or denied access ends the build.

    Args:
        spec: the dataset document.
        out: the dataset's folder; must not exist or be empty, and not be a link, the current
            folder or the cache. If it is filled while the build runs, the dataset is written
            beside it (:attr:`BuildReport.out` says where).
        library, pack, leaves: asset library, material pack and leaf pack for the recipes;
            a pack that is ``None`` is opened as for a run.
        cache: where finished chips are kept; default :func:`default_cache`.
        link: the dataset's chip files are hard links to the cache's (no extra space; editing
            one in place changes the cache) instead of copies.
        render: makes a run from a scene's documents; default :func:`render_scene`.
        progress: told the fraction done and a message; after two chips rendered in this
            build, the expected total time.
        check_cancelled: raises to stop the build; finished chips stay in the cache.
        journal: told ``{"start": {...}}`` (the cache key, the count and the inputs) and then
            ``{"chip": {...}}`` for each chip as it is made, reused or failed, so that the
            build can be seen while it runs.
        folder: for a site dataset, where ``site.scene`` starts: the dataset document's folder.
        scene_text: a site's scene, if not the file's.

    Raises:
        OrssError: ``out`` will not do or another build is writing it, or the disk is too
            small for the chips.
        AssetLibraryError: ``held_out_assets`` does not fit the library.
    """
    from orss.services.run.plan import open_leaves, open_materials

    root = Path(cache) if cache is not None else default_cache()
    target = _destination(out, root)
    if spec.recipe == "site":
        library = None  # the scene's own objects
    if library is not None:
        check_held_out(spec, library)
        _refuse_unfetched(spec, library, progress, check_cancelled)

    def another(owner: str) -> None:
        raise OrssError(f"another build (process {owner}) is writing {target}")

    target.parent.mkdir(parents=True, exist_ok=True)
    with held(target.parent / f".{target.name}.orss-lock", another, remove=True):
        _destination(out, root)  # it may have been written while the lock was taken
        pack, leaves = open_materials(pack), open_leaves(leaves)
        site = _open_site(spec, folder, scene_text, pack)
        return _build(
            spec,
            target,
            root,
            library=library,
            pack=pack,
            leaves=leaves,
            link=link,
            render=render or partial(render_scene, leaves=leaves),
            progress=progress,
            check_cancelled=check_cancelled,
            clock=clock,
            journal=journal or (lambda _: None),
            site=site,
        )


def _refuse_unfetched(
    spec: DatasetSpec,
    library: AssetLibrary,
    progress: Progress | None,
    check_cancelled: Callable[[], None] | None,
) -> None:
    """Refuse, before anything is written or rendered, a build some scene of which names a
    published model that has not been fetched."""
    from orss.services.models import dataset_requests, needed_models

    if not any(a.published for a in library.assets.values()):
        return
    if progress is not None:
        progress(0.0, "looking for models that have to be fetched")
    requests = dataset_requests(spec, library, check_cancelled=check_cancelled)
    if not requests:
        return
    size = needed_models(requests).total_bytes
    raise ModelsMissingError(
        list(requests),
        f"to build this dataset ({size / 1e6:.1f} MB to download)",
        fine=any(requests.values()),
    )


def _build(
    spec: DatasetSpec,
    target: Path,
    root: Path,
    *,
    library: AssetLibrary | None,
    pack: MaterialPack | None,
    leaves: MaterialPack | None,
    link: bool,
    render: Renderer,
    progress: Progress | None,
    check_cancelled: Callable[[], None] | None,
    clock: Callable[[], float],
    journal: Journal,
    site: SiteModel | None,
) -> BuildReport:
    _check_memory(spec)
    folder = root / _build_key(spec, library, pack, leaves, site)
    _check_disk(spec, folder, target, link)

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

    warnings = input_warnings()
    for warning in warnings:
        tell(0, f"warning: {warning}")
    folder.mkdir(parents=True, exist_ok=True)
    _remove_abandoned(folder, ".work-")

    sources = _sources(pack, leaves)
    journal(
        {
            "start": {
                "key": folder.name,
                "count": spec.count,
                "warnings": list(warnings),
                "sources": sources,
                **({} if site is None else {"scene_sha256": site.scene_sha256}),
            }
        }
    )
    stopped = stopped_code = ""  # the code says why; the text is for people
    chips: dict[str, Path] = {}
    failures: list[dict[str, Any]] = []
    reused, told = 0, set[str]()
    seconds: list[float] = []
    for index in range(spec.count):
        stop()
        chip = folder / _chip_id(index)
        draw = draw_scene(spec, index, None if site is None else site.facts)
        line = {"id": chip.name, "split": draw.split, "recipe": draw.recipe}
        waited = False

        def waiting(owner: str, number: int = index + 1) -> None:
            nonlocal waited
            stop()
            if not waited:
                tell(number - 1, f"waiting for chip {number}, rendered by process {owner}")
                waited = True

        with held(folder / f".{chip.name}.lock", waiting):
            if chip.exists():
                if not damaged_files(chip):
                    chips[chip.name] = chip
                    reused += 1
                    journal({"chip": {**line, "state": "reused"}})
                    continue
                tell(index, f"chip {index + 1} in the cache was changed; rendering it again")
                _os.remove_tree(chip)
            need = 2 * _chip_bytes(spec)
            if min(shutil.disk_usage(_existing(p)).free for p in (folder, target)) < need:
                stopped = f"under {need / 1e6:.0f} MB of disk was free"
                stopped_code = STOPPED_DISK_FULL
                tell(index, f"{stopped}; stopping")
                break
            eta = ""
            if len(seconds) >= 2:
                left_s = math.fsum(seconds) / len(seconds) * (spec.count - index)
                eta = f"; about {_left(left_s)} left"
            tell(index, f"chip {index + 1} of {spec.count}: {draw.recipe}, {draw.split}{eta}")
            began = clock()
            try:
                _make_chip(
                    spec,
                    draw,
                    chip,
                    library=library,
                    pack=pack,
                    render=render,
                    check_cancelled=stop,
                    record=True,
                    sources=sources,
                    site=site,
                )
            except Exception as exc:
                if cancelled or _ends_the_build(exc) or isinstance(exc, SiteChangedError):
                    raise
                if site is not None:
                    _require_unchanged(site)  # a changed file, not a failed chip
                if min(shutil.disk_usage(_existing(p)).free for p in (folder, target)) < need:
                    # not the image's fault: what met a full disk says so in its own words
                    stopped = f"under {need / 1e6:.0f} MB of disk was free"
                    stopped_code = STOPPED_DISK_FULL
                    tell(index, f"{stopped}; stopping")
                    break
                failures.append(
                    {**draw_facts(spec, draw), "error": f"{type(exc).__name__}: {exc}"[:2000]}
                )
                error = f"{type(exc).__name__}: {exc}"[:2000]
                journal({"chip": {**line, "state": "failed", "error": error}})
                tell(index + 1, f"chip {index + 1} failed: {type(exc).__name__}: {exc}"[:300])
                if len(failures) > _MOST_FAILED * spec.count:
                    stopped = "more than a tenth of the chips failed"
                    tell(index + 1, f"{stopped}; stopping")
                    break
                continue
        chips[chip.name] = chip
        seconds.append(clock() - began)
        journal({"chip": {**line, "state": "made", "seconds": round(seconds[-1], 3)}})
        for warning in read_json(chip / "chip.json")["warnings"]:
            if warning not in told:
                told.add(warning)
                tell(index + 1, f"warning: {warning}")
        left = spec.count - index - 1
        if len(seconds) == 2 and left:
            total = math.fsum(seconds) / 2 * left
            tell(
                index + 1,
                f"from the first two chips: about {total / 60:.0f} min for the other {left}",
            )

    report, written = _write_set(
        spec,
        target,
        chips,
        failures=failures,
        link=link,
        sources=sources,
        warnings=warnings,
        stopped=stopped,
        stopped_code=stopped_code,
        key=folder.name,
        scene_sha256="" if site is None else site.scene_sha256,
    )
    if written != target:
        tell(spec.count, f"{target} was filled meanwhile; written to {written}")
    tell(spec.count, "written")
    return _report(written, report, len(chips), reused, len(failures), warnings, stopped)


def _write_set(
    spec: DatasetSpec,
    target: Path,
    chips: Mapping[str, Path],
    *,
    failures: list[dict[str, Any]],
    link: bool,
    sources: Mapping[str, str],
    warnings: tuple[str, ...],
    stopped: str,
    stopped_code: str = "",
    key: str,
    scene_sha256: str = "",
) -> tuple[dict[str, Any], Path]:
    """Write the dataset folder of ``chips`` in a staging folder and rename it to ``target``."""
    staged = f".{target.name}.orss-staging-"
    _remove_abandoned(target.parent, staged)
    staging = Path(tempfile.mkdtemp(prefix=f"{staged}{os.getpid()}-", dir=target.parent))
    try:
        report = assemble(
            spec,
            chips,
            staging,
            failures=failures,
            wanted=spec.count,
            link=link,
            sources=sources,
            warnings=warnings,
            stopped=stopped,
        )
        written_spec = _plain(spec, exclude_defaults=False)
        if spec.sensor.is_named():  # the set holds the sensor it was made with
            named = spec.named_sensor()
            assert named is not None  # noqa: S101 - the set names a sensor
            if spec.sensor.document is not None:
                written_spec["sensor"]["document"] = "sensor.yaml"
            (staging / "sensor.yaml").write_text(
                dump_yaml(
                    named.model_dump(mode="json", exclude_defaults=True)
                    | {"kind": "sensor", "schema_version": 0}
                ),
                encoding="utf-8",
            )
            if spec.sensor.preset is not None and (licence := preset_licence(spec.sensor.preset)):
                (staging / "WYVERN-LICENSE.txt").write_text(licence, encoding="utf-8")
        (staging / "dataset.yaml").write_text(dump_yaml(written_spec), encoding="utf-8")
        (staging / _MARKER).write_text(
            json.dumps(
                {
                    "kind": "orss-dataset",
                    "cache_key": key,
                    "warnings": warnings,
                    "stopped": stopped,
                    "stopped_code": stopped_code,
                    **({"site_scene_sha256": scene_sha256} if scene_sha256 else {}),
                }
            )
            + "\n",
            encoding="utf-8",
        )
        staging.chmod(0o755)
        written = _move_into_place(staging, target)
    finally:
        _os.remove_tree(staging, ignore_errors=True)
    return report, written


def _report(
    written: Path,
    report: Mapping[str, Any],
    chips: int,
    reused: int,
    failed: int,
    warnings: tuple[str, ...],
    stopped: str,
) -> BuildReport:
    return BuildReport(
        written,
        chips,
        reused,
        failed,
        report["complete"],
        tuple(report["fails"]),
        tuple(report["release"]),
        noise_summary(report),
        warnings,
        stopped,
        report["for_release"],
    )


def finish_dataset(
    spec: DatasetSpec,
    out: str | os.PathLike[str],
    folder: Path,
    *,
    sources: Mapping[str, str],
    warnings: tuple[str, ...] = (),
    journal: Journal | None = None,
    scene_sha256: str = "",
) -> BuildReport:
    """Write into ``out`` the set of the first chips that the cache folder ``folder`` holds
    intact, rendering nothing; its ``count`` is their number.

    Args:
        spec: the document the chips were made from.
        folder: the cache folder of that build.
        sources, warnings: what the build recorded of its inputs.
        journal: told of each chip, as by :func:`build_dataset`.

    Raises:
        NothingMadeError: the first chip is not there.
        OrssError: ``out`` will not do.
    """
    target = _destination(out, folder.parent)
    chips: dict[str, Path] = {}
    for index in range(spec.count):
        chip = folder / _chip_id(index)
        if not chip.is_dir() or damaged_files(chip):
            break
        chips[chip.name] = chip
    if not chips:
        raise NothingMadeError("no image of this set has been made, so there is nothing to finish")
    spec = spec.model_copy(update={"count": len(chips)})
    tell = journal or (lambda _: None)
    tell(
        {
            "start": {
                "key": folder.name,
                "count": spec.count,
                "warnings": list(warnings),
                "sources": dict(sources),
            }
        }
    )
    for index, key in enumerate(chips):
        split, recipe = split_and_recipe(spec, index)
        tell({"chip": {"id": key, "split": split, "recipe": recipe, "state": "reused"}})
    target.parent.mkdir(parents=True, exist_ok=True)
    report, written = _write_set(
        spec,
        target,
        chips,
        failures=[],
        link=False,
        sources=sources,
        warnings=warnings,
        stopped="",
        key=folder.name,
        scene_sha256=scene_sha256,
    )
    return _report(written, report, len(chips), len(chips), 0, warnings, "")


def check_dataset(out: str | os.PathLike[str]) -> dict[str, Any]:
    """Check a built dataset again (:func:`~orss.factory.checks.set_report`), and its manifest
    and annotation files against its chips, writing nothing. A damaged file is reported.

    The hashes find damage and mistakes, not a forger who rewrites the manifest too.

    Raises:
        OrssError: ``out`` is not a dataset folder, or its ``dataset.yaml`` cannot be read.
    """
    folder = Path(out)
    if not (folder / _MARKER).is_file():
        raise OrssError(f"{folder} is not a dataset: it has no {_MARKER}")
    try:
        spec = load_dataset((folder / "dataset.yaml").read_bytes(), folder)
        chips = {p.name: p for p in sorted((folder / "chips").iterdir()) if p.is_dir()}
    except OSError as exc:
        raise OrssError(f"{folder} cannot be read: {exc}") from None
    report = set_report(spec, chips)
    try:
        marker = read_json(folder / _MARKER)
        report["warnings"] = [str(w) for w in marker.get("warnings", ())]
        report["stopped"] = str(marker.get("stopped", ""))
    except (OSError, ValueError, AttributeError, TypeError):
        report["warnings"], report["stopped"] = [], ""
    report["fill_warning"] = fill_warning(spec) or ""  # not a fault: it may be released
    fails = report["fails"]
    fails += _manifest_problems(folder, chips)
    fails += _split_file_problems(folder, chips)
    report["complete"] = set(chips) == {_chip_id(i) for i in range(spec.count)}
    report["for_release"] = is_for_release(report)
    return report


def _manifest_problems(folder: Path, chips: dict[str, Path]) -> list[str]:
    try:
        lines = (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        entries = [dict(json.loads(line)) for line in lines]
        listed = Counter(str(e["id"]) for e in entries)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [f"manifest.jsonl cannot be read: {type(exc).__name__}: {exc}"]
    fails = [f"{key}: {n} lines in the manifest" for key, n in sorted(listed.items()) if n > 1]
    fails += [
        f"{key}: in chips but not in the manifest" for key in sorted(set(chips) - set(listed))
    ]
    for entry in entries:
        key = str(entry["id"])
        if key not in chips:
            fails.append(f"{key}: in the manifest but not in chips")
            continue
        try:
            now = manifest_entry(key, chips[key])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            fails.append(f"{key}: cannot be compared with the manifest: {type(exc).__name__}")
            continue
        files = entry.get("sha256_of_files")
        files = files if isinstance(files, dict) else {}
        differ = [n for n, sha in now["sha256_of_files"].items() if files.get(n) != sha]
        differ += [k for k, v in now.items() if k != "sha256_of_files" and entry.get(k) != v]
        if differ:
            fails.append(f"{key}: differs from the manifest in {', '.join(differ)}")
    return fails


def _split_file_problems(folder: Path, chips: dict[str, Path]) -> list[str]:
    readable = {}
    for key, chip in chips.items():
        try:
            manifest_entry(key, chip)
            read_json(chip / "annotations.json")["images"]
        except (OSError, ValueError, KeyError, TypeError):
            continue  # reported already
        readable[key] = chip
    try:
        wanted = split_annotations(readable)
        found = {p.stem: read_json(p) for p in sorted((folder / "annotations").glob("*.json"))}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [f"annotations cannot be read: {type(exc).__name__}: {exc}"]
    return [
        f"annotations/{split}.json is not what the chips give"
        for split in sorted(wanted.keys() | found.keys())
        if not _same_annotations(found.get(split), wanted.get(split))
    ]


def _same_annotations(found: Any, wanted: dict[str, Any] | None) -> bool:
    """Whether a split's file holds the chips' images and annotations. Its categories may be
    the first of today's, as a set made before a category was added has."""
    if wanted is None or not isinstance(found, dict):
        return False
    categories = found.get("categories")
    return bool(
        set(found) == set(wanted)
        and all(found[k] == wanted[k] for k in ("images", "annotations"))
        and isinstance(categories, list)
        and bool(categories)
        and categories == wanted["categories"][: len(categories)]
    )
