"""Resolve a run before anything slow starts: everything that can be refused is refused here."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orss.atmosphere.gas_tables import stated_range_nm
from orss.atmosphere.solar_irradiance import SolarSpectrum
from orss.atmosphere.spec.models import StandardProfileAtmosphere
from orss.core import BandSet, SpectralGrid
from orss.errors import (
    FrameOutsideTerrainError,
    OrssError,
    RenderError,
    SpecValidationError,
    StarterPackDataError,
)
from orss.instrument import (
    SensorBlur,
    band_radiance,
    band_set_from_spec,
    detector_parameters_from_spec,
)
from orss.instrument.params import DetectorParameters
from orss.instrument.ratio import RatioNoise, ratio_noise_from_spec
from orss.instrument.spec.models import CORE_SUPPORT_LOG2, SensorSpec
from orss.io import SpectrumSource
from orss.materials.pack import MaterialPack
from orss.materials.parts import LEAVES_FILE, SPECTRA_FILES, load_pack_folder
from orss.render.assembly import DIFFUSE_LIMIT_SR
from orss.render.intersect import plan_storage
from orss.render.scene import RenderScene
from orss.render.view_geometry import slant_range_m
from orss.scene.placement import SEATING_BYTES
from orss.scene.spec import SceneSpec
from orss.scene.spec.models import TerrainGround
from orss.scene.terrain import follow_memory_bytes
from orss.services.atmosphere import SPACE_ALTITUDE_M, AtmosphereSetup, resolve_atmosphere
from orss.services.geometry.camera import Camera
from orss.services.geometry.run import check_run
from orss.services.geometry.sun import sun_angles
from orss.services.material_classes import (
    class_catalog,
    pack_catalog,
    settled_by_pack,
    with_configured_pack,
)
from orss.services.run.accuracy import noise_wavelengths
from orss.services.run.credits import AssetCredit, asset_credits, used_attributions
from orss.services.run.estimate import (
    PreviewSettings,
    RunEstimate,
    estimate_run,
    estimate_workers,
    in_memory_mode,
    run_blur,
    run_camera,
    sky_bases,
    surface_thread_bytes,
    traced_camera,
    with_gas_atmosphere,
)
from orss.services.run.fills import fill_note
from orss.services.run.materials import RunSpectra, needs_pack
from orss.services.run.notes import sun_override_warning
from orss.services.run.product import product_issues, require_product
from orss.services.run.renderer import RenderBackend, default_backend
from orss.services.run.terrain import RunGround, load_run_ground
from orss.services.run.views import frame_views
from orss.services.solar import open_solar
from orss.services.specs.acquisition import ELEVATION_TOLERANCE_M
from orss.services.specs.crosscheck import RunBundle, load_run_bundle, read_mesh_extents
from orss.services.specs.files import FileProblem
from orss.services.specs.optical_range import thermal_issues
from orss.specs.codes import IssueCode, Severity
from orss.specs.hashing import INPUT_HASH, hashed_form
from orss.specs.issues import Issue

__all__ = [
    "LEAF_PACK_VARIABLE",
    "MATERIAL_PACK_VARIABLE",
    "PreviewSettings",
    "RunPlan",
    "load_run",
    "materials_problem",
    "open_leaves",
    "open_materials",
    "plan_run",
    "refuse_atmosphere",
    "run_blur",
    "run_needs_spectra",
    "spectra_issues",
]

#: Environment variable naming a saved material pack.
LEAF_PACK_VARIABLE = "ORSS_LEAF_PACK"
MATERIAL_PACK_VARIABLE = "ORSS_MATERIAL_PACK"


@dataclass(frozen=True)
class RunPlan:
    """A run resolved down to what the slow part needs."""

    bundle: RunBundle
    base_dir: Path
    scene_dir: str
    camera: Camera
    grid: SpectralGrid
    band_set: BandSet
    transfer_nm: NDArray[np.float64]
    samples_per_pixel: int
    atmosphere: AtmosphereSetup
    scene: RenderScene
    spectra: tuple[SpectrumSource, ...]
    surroundings: NDArray[np.float64] | None
    detector: DetectorParameters | None
    backend: RenderBackend
    pack_sha256: str | None
    attributions: tuple[object, ...]
    #: who made the 3D models
    credits: tuple[AssetCredit, ...]
    warnings: tuple[Issue, ...]
    geometry_problems: tuple[str, ...]
    preview: bool
    #: ``sha256:`` over the documents, the mesh files, the pack and what preview changes; taken
    #: before anything is rendered
    input_hash: str
    estimate: RunEstimate
    solar_1au: SolarSpectrum
    #: the run's sun replaced the scene's (the warning's text), or None
    sun_override: str | None = None
    #: the sensor's blur and coarser bands; None: the image is what the renderer gives
    blur: SensorBlur | None = None
    #: what is not known about the sensor's blur; part of ``warnings``, and kept out of the
    #: product so that a run without blur writes the same bytes as before there was one
    blur_warnings: tuple[Issue, ...] = ()

    @property
    def blur_mtf(self) -> tuple[str, ...]:
        """The MTF the image has beside the one the sensor states, one line per group of
        bands; empty without blur."""
        if self.blur is None:
            return ()
        return self.blur.reached([band.id for band in self.bundle.sensor.band_table()])

    @property
    def margin_px(self) -> int:
        """Pixels rendered beyond every side of the frame."""
        if self.blur is None:
            return 0
        return self.blur.margin(self.camera.rows, self.camera.columns)

    @property
    def traced_camera(self) -> Camera:
        """What is rendered: the frame and its margin."""
        return traced_camera(self.camera, self.margin_px)

    #: the estimated stretches of the spectra drawn (``RunSpectra.gap_fills``)
    gap_fills: tuple[dict[str, object], ...] = ()
    #: the terrain under the run; None on flat ground
    ground: RunGround | None = None
    #: on terrain, the bundle with the heights the atmosphere is computed for
    atmosphere_bundle: RunBundle | None = None
    #: digital numbers from a published signal-to-noise ratio, instead of ``detector``
    ratio: RatioNoise | None = None

    @property
    def image_extent_m(self) -> tuple[float, float]:
        """Height and width of the image on the ground, metres, from the size of its centre
        pixels (the distance to them is that on the sphere); on terrain, the mean sides of what
        its corners see."""
        camera = self.camera
        if camera.terrain is not None and (corners := camera.footprint()) is not None:
            top_left, top_right, bottom_right, bottom_left = corners
            return (
                (math.dist(top_left, bottom_left) + math.dist(top_right, bottom_right)) / 2,
                (math.dist(top_left, top_right) + math.dist(bottom_left, bottom_right)) / 2,
            )
        stretch = slant_range_m(camera.altitude_m, camera.view_zenith_deg) / camera.altitude_m
        return (
            camera.rows * camera.nadir_gsd_m * stretch,
            camera.columns * camera.nadir_gsd_m * stretch,
        )

    @property
    def diffuse_limit(self) -> float | None:
        """Where ``K_dir``, sr^-1, is cut for the surroundings' light: only where there is
        glass, metal, coated paint or water, which mirror the sun, so that other scenes keep
        the same bytes (ADR-0004, ADR-0009)."""
        table = self.scene.materials
        mirrors = table.has_specular or table.has_coat or self.scene.water is not None
        return DIFFUSE_LIMIT_SR if mirrors else None


def _without_seating(scene: dict[str, Any]) -> None:
    """Drop what only says how an object stands on terrain: flat ground is rendered the same
    with and without it, so a flat scene hashes as it did before recipes wrote it."""
    objects = list((scene.get("objects") or {}).values())
    for entry in (scene.get("scatter") or {}).values():
        objects += entry.get("choices") or []
    for entry in objects:
        for name in ("seat", "level_with", "plinth_material"):
            entry.pop(name, None)


def _input_hash(
    bundle: RunBundle,
    files: Mapping[str, str],
    pack_sha256: Sequence[str],
    preview: bool,
    samples_per_pixel: int,
    gas_sha256: str | None,
    solar: SolarSpectrum,
) -> str:
    digest = hashlib.sha256()
    for spec in (bundle.run, bundle.scene, bundle.sensor, bundle.atmosphere):
        data = hashed_form(spec, INPUT_HASH)
        if spec is bundle.sensor and "dn" not in bundle.run.outputs:
            data.pop("noise", None)  # the noise changes only the digital numbers
        if spec is bundle.scene and bundle.scene.ground.type == "flat":
            _without_seating(data)
        digest.update(json.dumps(data, sort_keys=True, separators=(",", ":")).encode())
    digest.update(json.dumps(dict(files), sort_keys=True).encode())
    digest.update(f"{list(pack_sha256)}|{preview}|{samples_per_pixel}".encode())
    digest.update(_map_grid_mark(bundle))
    model = bundle.atmosphere.model
    if gas_sha256 is not None:
        digest.update(f"|gas:{gas_sha256}".encode())
    if isinstance(model, StandardProfileAtmosphere):
        # The marks of what changed the image of unchanged documents: the gases took ORSS's own
        # US Standard shapes whatever the profile, and so did the surface pressure, until the
        # profile took effect and us_standard_1976 took the shapes of the AFGL table.
        if model.profile != "us_standard_1976" and model.surface_pressure_hpa is None:
            digest.update(b"|surface-pressure:profile")
        if gas_sha256 is not None:
            digest.update(b"|gas-profile:2")
    if not solar.is_synthetic:
        digest.update(f"|sun:{solar.digest()}".encode())
    return f"sha256:{digest.hexdigest()}"


def _map_grid_mark(bundle: RunBundle) -> bytes:
    """What the input hash holds of how a map grid is seen: a tilted view's rays changed, for
    unchanged documents, so its old results must not be taken for new ones."""
    asked = bundle.run.acquisition
    if asked is None or asked.map_grid is None:
        return b""
    zenith = asked.view_zenith_deg
    if zenith is None:
        zenith = bundle.sensor.platform.view_zenith_deg
    return b"|map-grid:level" if zenith > 0 else b""


def _blur_warnings(sensor: SensorSpec, blur: SensorBlur, camera: Camera) -> list[Issue]:
    """What the image's sharpness does not know about the sensor."""

    def issue(code: IssueCode, message: str) -> Issue:
        return Issue("sensor", "/optics/blur", code, message, severity=Severity.WARNING)

    ids = [band.id for band in sensor.band_table()]
    found = [issue(IssueCode.APPROXIMATED, text) for text in blur.notes(ids)]
    if blur.rounded:
        found.append(
            issue(
                IssueCode.APPROXIMATED,
                f"bands {', '.join(blur.rounded)} have pixels that are not a whole number of "
                f"the image's {camera.nadir_gsd_m:.3g} m ones; the nearest number is used",
            )
        )
    return found


def _object_path(scene: SceneSpec, expanded: SceneSpec, pointer: str | None, message: str) -> str:
    """Where in the scene document the renderer's complaint is about: its pointer, turned back
    from a scattered copy to the scatter entry."""
    if pointer is None:
        named = re.search(r"object '([^']+)'", message)
        if named is None:
            return "/objects"
        pointer = f"/objects/{named[1]}"
    parts = pointer.split("/")
    if len(parts) > 2 and parts[1] == "objects" and parts[2] not in scene.objects:
        # A copy is ``<entry>-<number or row id>``, and neither of those holds a '-'.
        name = parts[2].rpartition("-")[0]
        if name in (scene.scatter or {}):
            copy = expanded.objects.get(parts[2])
            if "detail" not in parts or copy is None:
                return f"/scatter/{name}"
            for number, choice in enumerate(scene.scatter[name].choices):
                if (choice.geometry, choice.detail) == (copy.geometry, copy.detail):
                    rest = "/".join(parts[3:])
                    return f"/scatter/{name}/choices/{number}/{rest}"
            return f"/scatter/{name}"
    return pointer


def run_needs_spectra(run_path: str | os.PathLike[str]) -> bool:
    """Whether the run takes spectra from a material pack; ``False`` for documents that are
    not valid, which the run itself reports."""
    try:
        bundle = load_run_bundle(Path(run_path))
    except (OrssError, OSError):
        return False
    surroundings = bundle.run.surroundings
    return needs_pack(
        bundle.expanded_scene, None if surroundings is None else surroundings.reflectance
    )


def materials_problem() -> str | None:
    """Why :func:`open_materials` without a source would not find a usable pack, or ``None``.

    A cheap look, not a load: the saved pack is a Parquet file, or the release folder holds the
    files the starter pack is built from. No path is named: the text reaches clients.
    """
    from orss.materials.starter import (
        OPENSPECLIB_DIR_VARIABLE,
        load_starter_definition,
        starter_sources,
    )

    pack = os.environ.get(MATERIAL_PACK_VARIABLE)
    if pack and Path(pack).is_dir():
        if any((Path(pack) / name).is_file() for name in SPECTRA_FILES):
            return None
        return f"the folder {MATERIAL_PACK_VARIABLE} names holds none of {', '.join(SPECTRA_FILES)}"
    if pack:
        try:
            with Path(pack).open("rb") as handle:
                magic = handle.read(4)
        except OSError as exc:
            return f"the configured material pack cannot be read ({exc.strerror})"
        return None if magic == b"PAR1" else "the configured material pack is not a pack file"
    folder = os.environ.get(OPENSPECLIB_DIR_VARIABLE)
    if not folder:
        return "no material spectra are set up; surfaces take their measured reflectance from them"
    if not Path(folder).is_dir():
        return "the configured spectral library folder does not exist"
    try:
        starter_sources()
    except StarterPackDataError:
        names = sorted(f"{n}.parquet" for n in load_starter_definition().collections)
        lacking = [n for n in names if not (Path(folder) / n).is_file()]
        return f"the configured spectral library folder lacks {', '.join(lacking)}"
    return None


def open_materials(
    source: MaterialPack | str | os.PathLike[str] | None,
    *,
    progress: Callable[[float | None], None] | None = None,
    check_cancelled: Callable[[], None] | None = None,
    wait: bool = True,
) -> MaterialPack | None:
    """The pack a run takes spectra from.

    ``source`` is a pack, the path of a saved pack or of a folder of data files (see
    :func:`~orss.materials.load_pack_folder`), or ``None``: then ``ORSS_MATERIAL_PACK``
    names one of those, or ``ORSS_OPENSPECLIB_DIR`` a folder to build the starter pack from
    (under a minute; the built pack is
    cached, see :mod:`orss.services.pack_cache`), or there is none. ``progress``,
    ``check_cancelled`` and ``wait`` are those of
    :func:`~orss.services.pack_cache.cached_pack`, used only where a pack is built.

    Raises:
        MaterialError: the file or folder cannot be read.
    """
    if isinstance(source, MaterialPack):
        return source
    path = source or os.environ.get(MATERIAL_PACK_VARIABLE)
    if path:
        return load_pack_folder(path) if Path(path).is_dir() else MaterialPack.load(path)
    from orss.materials.starter import OPENSPECLIB_DIR_VARIABLE
    from orss.services.pack_cache import cached_starter_pack

    if os.environ.get(OPENSPECLIB_DIR_VARIABLE):
        return cached_starter_pack(progress=progress, check_cancelled=check_cancelled, wait=wait)
    return None


def open_leaves(source: MaterialPack | str | os.PathLike[str] | None) -> MaterialPack | None:
    """The pack of leaf transmittances: ``source`` (a pack or the path of a saved one), else
    the pack ``ORSS_LEAF_PACK`` names, else that of the data folder ``ORSS_MATERIAL_PACK``
    names, else built from ``ORSS_OPENSPECLIB_DIR``, else none. A data folder without its
    ``leaves.parquet`` has none.

    Raises:
        MaterialError: the file or folder cannot be read.
    """
    if isinstance(source, MaterialPack):
        return source
    path = source or os.environ.get(LEAF_PACK_VARIABLE)
    if not path:
        folder = os.environ.get(MATERIAL_PACK_VARIABLE, "")
        path = folder if folder and Path(folder).is_dir() else None
    if path:
        if Path(path).is_dir():
            path = Path(path) / LEAVES_FILE
            if not path.is_file():
                return None
        return MaterialPack.load(path)
    from orss.materials.starter import OPENSPECLIB_DIR_VARIABLE
    from orss.services.pack_cache import cached_starter_transmittance_pack

    if os.environ.get(OPENSPECLIB_DIR_VARIABLE):
        return cached_starter_transmittance_pack()
    return None


def load_run(
    run_path: str | os.PathLike[str],
    materials: MaterialPack | str | os.PathLike[str] | None = None,
) -> tuple[RunBundle, MaterialPack | None]:
    """Load a run file and, if its scene needs one, the material pack.

    With a pack, unknown classes and spectrum ids are reported as document errors.

    Raises:
        SpecLoadError, SpecValidationError: as :func:`load_run_bundle`.
    """
    path = Path(run_path)
    try:
        bundle = load_run_bundle(path)
    except SpecValidationError as exc:
        # with a pack here, "cannot be checked without one" is not so: it is checked below,
        # once the other problems are gone
        kept = [i for i in exc.issues if i.code is not IssueCode.UNVERIFIED_REFERENCE]
        named = materials or os.environ.get(MATERIAL_PACK_VARIABLE)
        if not named or len(kept) == len(exc.issues):
            raise
        raise SpecValidationError(kept) from None
    surroundings = bundle.run.surroundings
    if not needs_pack(
        bundle.expanded_scene, None if surroundings is None else surroundings.reflectance
    ):
        return bundle, None
    pack = open_materials(materials)
    catalog = (
        class_catalog()  # no pack: an unknown class is still the first thing to say
        if pack is None
        else pack_catalog(pack)
    )
    return load_run_bundle(path, catalog=catalog), pack


def _view(
    bundle: RunBundle, preview: bool, settings: PreviewSettings, warnings: list[Issue]
) -> tuple[Camera, int, float]:
    """The camera, samples per pixel and transfer step; a preview's are reduced and warned
    about."""
    if Camera.of(bundle.sensor, bundle.acquisition).footprint() is None:
        document, _, path = bundle.acquisition.sources["view_zenith_deg"].partition(":")
        raise SpecValidationError(
            [
                Issue(
                    document,
                    path,
                    IssueCode.UNSUPPORTED_BY_BACKEND,
                    "the horizon is in view; reduce the view zenith angle or the field of view",
                    bundle.acquisition.view_zenith_deg,
                )
            ]
        )
    camera = run_camera(bundle, preview, settings)
    samples, step = bundle.run.samples_per_pixel, _transfer_step(bundle, preview, settings)
    if preview:
        samples = min(samples, settings.samples_per_pixel)
        warnings.append(
            Issue(
                "run",
                "",
                IssueCode.APPROXIMATED,
                f"preview: {camera.columns} x {camera.rows} pixels of "
                f"{camera.nadir_gsd_m:.3g} m, {samples} samples per pixel; digital numbers and "
                "noise are not those of the full run",
                severity=Severity.WARNING,
            )
        )
    return camera, samples, step


def _transfer_step(bundle: RunBundle, preview: bool, settings: PreviewSettings) -> float:
    step = bundle.run.transfer_step_nm
    return max(step, settings.transfer_step_nm) if preview else step


def _transfer_grid(grid: SpectralGrid, step_nm: float) -> NDArray[np.float64]:
    steps = math.ceil((grid.stop_nm - grid.start_nm) / step_nm - 1e-9)
    return np.round(grid.start_nm + step_nm * np.arange(max(steps, 1) + 1), 9)


def _run_spectra(
    bundle: RunBundle,
    transfer_nm: NDArray[np.float64],
    pack: MaterialPack | None,
    leaves: MaterialPack | str | os.PathLike[str] | None,
) -> RunSpectra:
    needed = [b.support_nm(CORE_SUPPORT_LOG2) for b in bundle.sensor.band_table()]
    return RunSpectra(
        transfer_nm,
        pack,
        needed,
        lambda: open_leaves(leaves),
        strict=bundle.run.strict_spectra,
    )


def spectra_issues(
    bundle: RunBundle,
    *,
    preview: bool = False,
    preview_settings: PreviewSettings | None = None,
    pack: MaterialPack | None = None,
) -> tuple[Issue, ...]:
    """Why :func:`plan_run` would refuse this run for its spectra; empty if it would not.

    The same calls the run makes, without the renderer: the surroundings, then every material of
    the scene, against ``pack``, else the configured one. Says nothing where there is no pack to
    hand (a run without one is refused for that, see :func:`materials_problem`, and a starter
    pack that is not built yet is not built here). Spectra of leaf transmittance are not looked at.
    """
    surroundings = bundle.run.surroundings
    source = None if surroundings is None else surroundings.reflectance
    if not needs_pack(bundle.expanded_scene, source):
        return ()
    try:
        pack = pack or pack_to_hand()
    except (OrssError, OSError):
        return ()  # materials_problem, or the run, says what is wrong with it
    if pack is None:
        return ()
    step = _transfer_step(bundle, preview, preview_settings or PreviewSettings())
    grid = SpectralGrid(np.array(bundle.spectral_grid.wavelengths_nm()))
    resolver = _run_spectra(bundle, _transfer_grid(grid, step), pack, None)
    try:
        if source is not None:
            resolver.surroundings(source, bundle.run.seed)
        resolver.prepare(bundle.expanded_scene)
    except SpecValidationError as exc:
        return tuple(exc.issues)
    return ()


def pack_to_hand() -> MaterialPack | None:
    """The configured pack if it can be read without building one, kept for the next check."""
    from orss.materials.starter import OPENSPECLIB_DIR_VARIABLE
    from orss.services.pack_cache import starter_pack_cached

    saved = os.environ.get(MATERIAL_PACK_VARIABLE)
    if saved:
        status = Path(saved).stat()
        return _kept_pack((saved, status.st_mtime_ns, status.st_size))
    folder = os.environ.get(OPENSPECLIB_DIR_VARIABLE)
    if folder and starter_pack_cached():
        return _kept_pack((folder, 0, 0))
    return None


@lru_cache(maxsize=1)
def _kept_pack(key: tuple[str, int, int]) -> MaterialPack | None:
    return open_materials(None)


def _compile(
    bundle: RunBundle,
    scene: SceneSpec,
    resolver: RunSpectra,
    backend: RenderBackend,
    assets_dir: Path,
    gsd_m: float,
    ground: RunGround | None,
) -> tuple[NDArray[np.float64] | None, RenderScene]:
    """The surroundings' albedo and the scene ready for the renderer."""
    run = bundle.run
    surroundings = None
    if run.surroundings is not None:
        surroundings = resolver.surroundings(run.surroundings.reflectance, run.seed)
    prepared = resolver.prepare(scene)
    try:
        terrain = {} if ground is None else {"terrain": ground.surface}
        return surroundings, backend.compile(
            prepared, resolver, run.seed, assets_dir, gsd_m, **terrain
        )
    except RenderError as exc:
        message = str(exc)
        where = _object_path(bundle.scene, bundle.expanded_scene, exc.pointer, message)
        raise SpecValidationError([Issue("scene", where, _refusal_code(exc), message)]) from exc


def _refusal_code(exc: BaseException) -> IssueCode:
    """Why the backend refused: the code of a file it could not read (a mesh that is not there
    is ``reference_not_found``), else that it does not support what was asked."""
    cause: BaseException | None = exc
    while cause is not None:
        if isinstance(cause, FileProblem):
            return cause.code
        cause = cause.__cause__
    return IssueCode.UNSUPPORTED_BY_BACKEND


#: A band with more than this share of its response beyond the gas table is named.
_BEYOND_SHARE = 0.01
_BEYOND_NAMED = 8


def _held_aerosol_optics(atmosphere: AtmosphereSetup, sensor: SensorSpec) -> list[Issue]:
    """Which bands lie outside the wavelengths an aerosol optic was given at, so that its
    nearest value is used there."""
    found = []
    for field, spectrum in (
        ("single_scattering_albedo", atmosphere.state.ssa_spectrum),
        ("asymmetry_parameter", atmosphere.state.asymmetry_spectrum),
    ):
        if spectrum is None:
            continue
        low, high = spectrum[0][0], spectrum[-1][0]
        outside = [
            f"{band.center_nm:g}"
            for band in sensor.band_table()
            if not low <= band.center_nm <= high
        ]
        if outside:
            found.append(
                Issue(
                    "atmosphere",
                    f"/model/{field}",
                    IssueCode.APPROXIMATED,
                    f"given from {low:g} to {high:g} nm: the bands at {', '.join(outside)} nm "
                    "lie outside and take the nearest value",
                    severity=Severity.WARNING,
                )
            )
    return found


def _beyond_gas_table(
    atmosphere: AtmosphereSetup, grid: SpectralGrid, band_set: BandSet, sensor: SensorSpec
) -> list[Issue]:
    """Which bands rest on gas absorption extrapolated beyond the table, and how much."""
    table = getattr(atmosphere.backend, "gas_table", None)
    if table is None:
        return []
    low, high = stated_range_nm(table)
    edges = grid.bin_edges_nm
    inside = np.clip(np.minimum(edges[1:], high) - np.maximum(edges[:-1], low), 0.0, None)
    outside = 1.0 - inside / np.diff(edges)
    if not outside.any():
        return []
    share = band_radiance(outside, grid, band_set).mean_radiance_w_m2_sr_nm
    named = [
        f"{band.center_nm:g} nm ({100 * s:.0f} %)"
        for band, s in zip(sensor.band_table(), share, strict=True)
        if s > _BEYOND_SHARE
    ]
    if not named:
        return []
    more = f" and {len(named) - _BEYOND_NAMED} more" if len(named) > _BEYOND_NAMED else ""
    message = (
        f"gas absorption beyond the table (stated range {low:g} to {high:g} nm) is an "
        "extrapolation of its end cell; share of the response there: "
        + ", ".join(named[:_BEYOND_NAMED])
        + more
    )
    return [
        Issue(
            "atmosphere",
            "/model/profile",
            IssueCode.APPROXIMATED,
            message,
            severity=Severity.WARNING,
        )
    ]


def _ground(
    bundle: RunBundle, directory: Path, scene_dir: str, camera: Camera, margin_px: int
) -> RunGround | None:
    """The terrain of a run; None on flat ground."""
    if not isinstance(bundle.expanded_scene.ground, TerrainGround):
        return None
    sun = sun_angles(bundle.acquisition)
    if sun is None:  # a time without a place: the atmosphere says so
        return None
    bounds, _ = read_mesh_extents(bundle.expanded_scene, directory, scene_dir)
    # a sun below the horizon is refused by the atmosphere
    sun = (min(sun[0], 89.9), sun[1])
    return load_run_ground(
        bundle.expanded_scene,
        directory / scene_dir,
        camera,
        sun,
        mesh_bounds=bounds,
        margin_px=margin_px,
    )


def _over_terrain(bundle: RunBundle, ground: RunGround) -> RunBundle:
    """``bundle`` as the atmosphere sees it over terrain: its surface is the mean ground in
    view and the sensor's height is the camera's above that (ADR-0003, decision 2)."""
    atmosphere, acquisition = bundle.atmosphere, bundle.acquisition
    model = atmosphere.model
    mean = ground.mean_elevation_m
    if isinstance(model, StandardProfileAtmosphere) and model.surface_pressure_hpa is None:
        if model.surface_elevation_m is None:
            model = model.model_copy(update={"surface_elevation_m": min(max(mean, -500.0), 9000.0)})
            atmosphere = atmosphere.model_copy(update={"model": model})
        elif abs(model.surface_elevation_m - mean) > ELEVATION_TOLERANCE_M:
            raise SpecValidationError(
                [
                    Issue(
                        "atmosphere",
                        "/model/surface_elevation_m",
                        IssueCode.ELEVATION_MISMATCH,
                        f"is {model.surface_elevation_m:.10g} m but the ground in view is "
                        f"{mean:.0f} m on average; they should agree within "
                        f"{ELEVATION_TOLERANCE_M:g} m, or leave it out to use the terrain's",
                        model.surface_elevation_m,
                    )
                ]
            )
    if acquisition.sensor_altitude_m < SPACE_ALTITUDE_M:
        acquisition = replace(acquisition, sensor_altitude_m=max(ground.sensor_height_m, 1.0))
    return replace(bundle, atmosphere=atmosphere, acquisition=acquisition)


def _heaviest(scene: RenderScene, document: SceneSpec) -> tuple[str, int, int] | None:
    """``(name, copies, triangles)`` of the largest set of like objects: a scatter entry, a
    group, or objects whose names differ only in a number."""
    found: dict[str, tuple[int, int]] = {}
    scattered = document.scatter or {}
    stored = plan_storage(
        [len(m.faces) for m in scene.meshes],
        [i.mesh for i in scene.instances],
        np.array([i.matrix[:, :3] for i in scene.instances]).reshape(-1, 3, 3),
    )
    for item, instanced in zip(scene.instances, stored.instanced, strict=True):
        if instanced:  # its mesh is held once: fewer copies would save little
            continue
        name = scene.labels.instances.get(item.instance_id, "")
        written = document.objects.get(name)
        if written is not None and written.group:
            key = written.group
        elif written is None and (entry := name.rpartition("-")[0]) in scattered:
            key = entry
        else:
            key = re.sub(r"[-_ ]?\d+$", "", name) or name
        copies, triangles = found.get(key, (0, 0))
        found[key] = (copies + 1, triangles + len(scene.meshes[item.mesh].faces))
    if not found:
        return None
    key = max(found, key=lambda k: found[k][1])
    return key, *found[key]


def refuse_atmosphere(bundle: RunBundle, base_dir: str | os.PathLike[str]) -> None:
    """Refuse, in the words of a run, a sun, air or site the atmosphere cannot compute, such as
    a sun more than 70 degrees from the zenith. Nothing is rendered or computed.

    Args:
        bundle: from :func:`load_run_bundle`.
        base_dir: the run document's directory (a terrain file is read from there).

    Raises:
        SpecValidationError: as :func:`plan_run` for its atmosphere.
    """
    seen = bundle
    if isinstance(bundle.expanded_scene.ground, TerrainGround):
        camera = Camera.of(bundle.sensor, bundle.acquisition)
        margin = run_blur(bundle, camera).margin(camera.rows, camera.columns)
        scene_dir = bundle.run.scene.path.rpartition("/")[0]
        # A frame past the file is the geometry report's to say, with the rest of what it finds;
        # the sun and the air are then looked at for the ground at the scene's origin.
        with contextlib.suppress(FrameOutsideTerrainError):
            if ground := _ground(bundle, Path(base_dir), scene_dir, camera, margin):
                seen = _over_terrain(bundle, ground)
    resolve_atmosphere(
        seen.atmosphere,
        acquisition=seen.acquisition,
        solar_1au=open_solar().spectrum,
        grid=SpectralGrid(np.array(bundle.spectral_grid.wavelengths_nm())),
    )


def plan_run(
    bundle: RunBundle,
    base_dir: str | os.PathLike[str],
    *,
    pack: MaterialPack | None = None,
    leaves: MaterialPack | str | os.PathLike[str] | None = None,
    preview: bool = False,
    preview_settings: PreviewSettings | None = None,
    backend: RenderBackend | None = None,
    solar_1au: SolarSpectrum | None = None,
) -> RunPlan:
    """Resolve everything about a loaded run that needs no rendering.

    Args:
        bundle: from :func:`load_run_bundle`.
        base_dir: the run document's directory (mesh paths start there).
        pack: material pack, if the scene needs one (:func:`load_run`).
        leaves: leaf transmittance pack (:func:`open_leaves`), opened only if needed.
        preview: a quick low-quality version: at most ``max_side_px`` pixels a side over the
            same ground, fewer samples and a coarser transfer grid.
        backend: renderer; default :func:`default_backend`.
        solar_1au: solar irradiance; default :func:`~orss.services.solar.open_solar`.

    Raises:
        SpecValidationError: anything the run asks for that cannot be done, naming the
            document and field the value came from.
    """
    base = Path(base_dir)
    run, sensor = bundle.run, bundle.sensor
    if thermal := thermal_issues(run, sensor):  # also for a bundle that was not loaded from files
        raise SpecValidationError(thermal)
    scene = bundle.expanded_scene
    scene_dir = run.scene.path.rpartition("/")[0]
    from orss.services.models import missing_model_issues

    if missing := missing_model_issues(bundle.scene, base / scene_dir):
        raise SpecValidationError(list(missing))
    backend = backend or default_backend()
    settings = preview_settings or PreviewSettings()
    # A project's run is loaded without its pack, which this has: what "cannot be checked"
    # then is checked here.
    warnings: list[Issue] = (
        with_configured_pack(bundle.warnings, bundle.scene)
        if pack is None
        else settled_by_pack(bundle.warnings, bundle.scene, pack)
    )
    sun_warning = sun_override_warning(bundle)
    if sun_warning is not None:
        warnings.insert(0, sun_warning)

    camera, samples, transfer_step = _view(bundle, preview, settings, warnings)
    require_product(bundle, preview=preview)
    blur = run_blur(bundle, camera)
    blur_warnings = _blur_warnings(sensor, blur, camera)
    warnings.extend(blur_warnings)
    traced_image = traced_camera(camera, blur.margin(camera.rows, camera.columns))

    grid = SpectralGrid(np.array(bundle.spectral_grid.wavelengths_nm()))
    band_set = band_set_from_spec(sensor, grid)
    transfer_nm = _transfer_grid(grid, transfer_step)

    detector = ratio = None
    if "dn" in run.outputs:
        if sensor.noise is None:
            detector = detector_parameters_from_spec(sensor)
        else:
            ratio = ratio_noise_from_spec(sensor).at_pixel_size(blur.native_gsd_m)

    if solar_1au is None:
        solar_1au = open_solar().spectrum
    ground = _ground(bundle, base, scene_dir, camera, blur.margin(camera.rows, camera.columns))
    seen = bundle
    if ground is not None:
        camera = replace(camera, terrain=ground.surface)
        seen = _over_terrain(bundle, ground)
        warnings.extend(ground.warnings)
    atmosphere = resolve_atmosphere(
        seen.atmosphere,
        acquisition=seen.acquisition,
        solar_1au=solar_1au,
        grid=grid,
    )
    if ground is not None:
        said = len(ground.warnings)
        centres = [b.center_nm for b in sensor.band_table()]
        ground = ground.with_height_note(centres, atmosphere.gas_table_sha256 is not None)
        warnings.extend(ground.warnings[said:])
    warnings.extend(atmosphere.warnings)
    warnings.extend(_beyond_gas_table(atmosphere, grid, band_set, sensor))
    warnings.extend(_held_aerosol_optics(atmosphere, sensor))

    resolver = _run_spectra(bundle, transfer_nm, pack, leaves)
    surroundings, compiled = _compile(
        bundle, scene, resolver, backend, base / scene_dir, camera.nadir_gsd_m, ground
    )
    warnings.extend(resolver.warnings)
    # again with the compiled materials, which the abundance layer has one channel each of
    if refused := product_issues(
        bundle, preview=preview, settings=settings, materials=len(compiled.labels.materials)
    ):
        raise SpecValidationError(refused)
    note = fill_note(resolver.gap_fills, sensor.band_table(), camera.altitude_m)
    if note is not None:
        warnings.append(
            Issue("run", "/strict_spectra", IssueCode.APPROXIMATED, note, severity=Severity.WARNING)
        )

    terrain = None if ground is None else ground.surface
    geometry = check_run(bundle, base, scene_dir, terrain=terrain).geometry
    packs = [pack if resolver.used else None, resolver.leaf_pack]
    shas = [p.content_sha256 for p in packs if p is not None]
    attributions = used_attributions(
        [a for p in packs if p is not None for a in p.metadata.get("attributions", ())],
        resolver.spectra,
    )
    estimate = estimate_run(bundle, preview=preview, settings=settings)
    noise_nm = noise_wavelengths(grid.wavelength_nm, samples) if run.noise_estimate else ()
    traced, figures = backend.memory_bytes(
        compiled,
        traced_image,
        samples,
        1
        if bundle.atmosphere.model.type == "none"
        else sky_bases(atmosphere.gas_table_sha256 is not None),
        transfer_nm.size,
        noise_nm,
        shadow_splits=run.shadow_splits,
    )
    per_thread = surface_thread_bytes(bundle)
    workers = estimate_workers()
    estimate = replace(
        estimate,
        memory_bytes=traced
        - figures.total_bytes
        + max(figures.total_bytes + workers * per_thread, estimate.after_bytes)
        + estimate.beside_bytes
        + follow_memory_bytes(bundle.expanded_scene, base / scene_dir),
        follow_bytes=follow_memory_bytes(bundle.expanded_scene, base / scene_dir),
        heaviest=_heaviest(compiled, bundle.scene),
        thrifty=False,  # until the plan is whole, as is any tighter plan of the documents
        tiles_in_flight=0,
        history_budget_bytes=0,
        terrain_bytes=0
        if ground is None
        else ground.surface.triangle_count * 200 + (SEATING_BYTES if compiled.instances else 0),
    )
    plan = RunPlan(
        bundle,
        base,
        scene_dir,
        camera,
        grid,
        band_set,
        transfer_nm,
        samples,
        atmosphere,
        compiled,
        resolver.spectra,
        surroundings,
        detector,
        backend,
        shas[0] if packs[0] is not None else None,
        tuple(attributions),
        asset_credits(scene, base / scene_dir),
        tuple(dict.fromkeys(warnings)),
        tuple(f"{p.code}: {p.message}" for p in geometry.problems),
        preview,
        _input_hash(
            bundle,
            compiled.files,
            shas,
            preview,
            samples,
            atmosphere.gas_table_sha256,
            solar_1au,
        ),
        estimate,
        solar_1au,
        None if sun_warning is None else sun_warning.message,
        None if blur.is_identity else blur,
        tuple(blur_warnings),
        resolver.gap_fills,
        ground,
        None if ground is None else seen,
        ratio,
    )
    if atmosphere.gas_table_sha256 is not None:
        views, _ = frame_views(plan)
        count = 0 if views is None else len(views.nodes)
        estimate = with_gas_atmosphere(estimate, grid.stop_nm - grid.start_nm, count)
    estimate = in_memory_mode(estimate, figures, per_tile_bytes=per_thread, workers=workers)
    return replace(plan, estimate=estimate)
