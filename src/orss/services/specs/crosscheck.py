"""Checks across a run's documents, and loading a run with everything it references.

Single-document rules live in the models. The rules here need more than one
document. Band supports follow each band's shape (see
:mod:`orss.instrument.spec.models`): the *core* support reaches down to a
response of 2^-4 (±1 FWHM for a Gaussian) and the *full* support to 2^-9 (±1.5
FWHM for a Gaussian, ±0.66 FWHM for a super-Gaussian of order 8).

=====================  =========================================  ==================================
Code                   Error                                      Warning
=====================  =========================================  ==================================
band_outside_grid      core support not covered by the grid       full support not covered
grid_too_coarse        step > narrowest FWHM / 2                  step > narrowest FWHM / 3
spectrum_outside_grid  tabulated material misses the bands' core  misses part of the grid
thermal_not_simulated  a band's full support, or the grid, ends
                       beyond 2600 nm (ADR-0007)
missing_dependency     'dn' requested, sensor has no aperture
elevation_mismatch     acquisition place and atmosphere surface   scene origin and atmosphere
                       differ by > 200 m                          surface differ by > 200 m
missing_dependency     acquisition time without any place
conflicting_fields     earth_sun_distance_au with a timed sun
aerosol_profile_sensitive                                         sensor below 3000 m and AOD
                                                                  above 0.3, scale height not
                                                                  stated
=====================  =========================================  ==================================

When the run omits ``spectral_grid`` it is derived from the sensor
(:func:`effective_grid`), so the band coverage rules hold by construction. When a
preset sensor's band is not covered, one more issue at the run's grid states the
range needed, since a preset cannot be edited. Library spectra are checked when
material packs are built, or here when a material catalog is given. Mesh files
are opened only for objects that map material slots or have detail maps.
"""

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from pydantic import ValidationError

from orss.atmosphere.spec.models import AtmosphereSpec, StandardProfileAtmosphere
from orss.errors import OrssError, RenderError, SpecError, SpecLoadError, SpecValidationError
from orss.instrument.spec.models import (
    CORE_SUPPORT_LOG2,
    FULL_SUPPORT_LOG2,
    FramingCamera,
    RegularBands,
    ResolvedBand,
    SensorSpec,
)
from orss.scene.catalog import MaterialCatalog
from orss.scene.contact import Contact, MeshExtent
from orss.scene.copies import Expansion
from orss.scene.mesh_slots import (
    MeshFormatError,
    read_mesh_bounds,
    read_mesh_slots,
    slot_problems,
)
from orss.scene.scatter import Bounds, expand_copies
from orss.scene.spec.models import (
    GlassMaterial,
    Material,
    Mesh,
    MetalMaterial,
    SceneSpec,
    SlotDetail,
    TabulatedSpectrum,
    slot_maps,
)
from orss.scene.spec.water import LOWEST_WAVELENGTH_NM as WATER_FROM_NM
from orss.services.specs.acquisition import (
    ELEVATION_TOLERANCE_M,
    EffectiveAcquisition,
    acquisition_problems,
    effective_acquisition,
)
from orss.services.specs.documents import (
    AnySpec,
    DocumentKind,
    check_data,
    check_text,
    format_for_path,
    parse_text,
    read_bounded,
    with_source,
)
from orss.services.specs.files import FileProblem, read_relative_file
from orss.services.specs.optical_range import (
    MAX_SIMULATED_WAVELENGTH_NM,
    beyond_simulated_range,
    thermal_issues,
)
from orss.services.specs.presets import load_preset
from orss.services.specs.run import MAX_GRID_POINTS, RegularGrid, RunSpec
from orss.services.specs.serialization import MAX_DOCUMENT_BYTES
from orss.services.specs.tables import read_tables
from orss.specs.base import DERIVED_GRID_SAMPLES, MIN_GRID_STEP_NM
from orss.specs.codes import IssueCode, Severity
from orss.specs.issues import (
    MAX_ISSUES,
    Issue,
    cap_issues,
    issues_from_problems,
    json_pointer,
    sort_issues,
)

__all__ = [
    "ELEVATION_TOLERANCE_M",
    "MAX_MESH_BYTES",
    "RunBundle",
    "check_mesh_slots",
    "effective_acquisition",
    "effective_grid",
    "expand_scene",
    "load_run_bundle",
    "map_pixels_of",
    "read_mesh_extents",
    "validate_run_documents",
]

GRID_ERROR_SAMPLES = 2.0
"""Fewest grid steps per narrowest FWHM before ``grid_too_coarse`` is an error."""
GRID_WARNING_SAMPLES = DERIVED_GRID_SAMPLES
"""Fewest grid steps per narrowest FWHM before ``grid_too_coarse`` is a warning."""
MAX_MESH_BYTES = 64 * 1024 * 1024
"""Largest mesh file read for its material names."""
MAX_TOTAL_MESH_BYTES = 256 * 1024 * 1024
"""Most mesh bytes read for one scene."""
DERIVED_MAX_STEP_NM = 1.0
"""Largest step of a derived spectral grid."""
MIN_COVERAGE = 0.999
"""``orss.core.response.DEFAULT_MIN_COVERAGE``, repeated because importing it loads NumPy, which
opening a document must not. A test holds the two together."""


LOW_SENSOR_ALTITUDE_M = 3000.0
"""A sensor below this height is inside enough of the aerosol for its profile to matter."""
HAZY_AOD_550NM = 0.3
"""Aerosol optical depth above which the profile can change at-sensor radiance by 10 %."""


class GridError(ValueError):
    """No valid spectral grid can be derived for a sensor."""


def _g(value: float) -> str:
    return f"{value:.10g}"


def _near(value: float) -> str:
    """A wavelength or width for a message, to 0.01 nm."""
    return _g(round(value, 2))


def _down(value: float) -> str:
    """To 0.1 nm, rounding down: never states more than is there, or less than is needed
    of a lower end."""
    return _g(math.floor(round(value * 10, 6)) / 10)


def _up(value: float) -> str:
    """To 0.1 nm, rounding up."""
    return _g(math.ceil(round(value * 10, 6)) / 10)


def effective_grid(run: RunSpec, sensor: SensorSpec) -> RegularGrid:
    """The run's spectral grid, or the one derived from the sensor when it is omitted.

    Derived: from the lowest to the highest full band support (2^-9), on multiples
    of the step min(1 nm, narrowest FWHM / 3), clamped to 100 to 100 000 nm (a grid whose
    last multiple would pass 100 000 nm is counted back from 100 000 nm instead, and one for
    bands that end by 2600 nm likewise never passes 2600 nm). The step is
    at least the run's minimum step (the sensor's minimum FWHM makes that hold up to
    rounding). Raises :class:`GridError` if the derived grid would have more than
    :data:`~orss.services.specs.run.MAX_GRID_POINTS` points.
    """
    if run.spectral_grid is not None:
        return run.spectral_grid
    table = sensor.band_table()
    low = min(b.support_nm(FULL_SUPPORT_LOG2)[0] for b in table)
    high = max(b.support_nm(FULL_SUPPORT_LOG2)[1] for b in table)
    narrowest = min(table, key=lambda b: b.fwhm_nm)
    step = max(MIN_GRID_STEP_NM, min(DERIVED_MAX_STEP_NM, narrowest.fwhm_nm / DERIVED_GRID_SAMPLES))
    start = max(100.0, math.floor(low / step) * step)
    # rounding up to the step must not take a sensor out of the range that is simulated
    limit = 100_000.0 if beyond_simulated_range(high) else MAX_SIMULATED_WAVELENGTH_NM
    end = min(high, limit)
    steps = max(1, math.ceil((end - start) / step - 1e-9))
    if start + steps * step > limit + 1e-9:
        # The last multiple of the step would pass the limit: end the grid there instead and
        # count back from it (or, if that passes 100 nm, shrink the step a little).
        if limit - steps * step >= 100.0:
            start = limit - steps * step
        else:
            step = (limit - start) / steps
    if steps + 1 > MAX_GRID_POINTS:
        raise GridError(
            f"the sensor's bands span {_g(low)} to {_g(high)} nm and its narrowest band "
            f"({narrowest.id!r}, FWHM {_g(narrowest.fwhm_nm)} nm) needs a grid step of "
            f"{_g(step)} nm; together they need about {steps + 1} spectral grid points, more than "
            f"the {MAX_GRID_POINTS} allowed. Narrow the sensor's span, widen its narrowest "
            "band, or give the run an explicit spectral_grid with a larger step"
        )
    try:
        return RegularGrid(
            start_nm=round(start, 9),
            stop_nm=min(limit, round(start + steps * step, 9)),
            step_nm=step,
        )
    except ValidationError as exc:  # pragma: no cover - the checks above leave a valid grid
        raise GridError(
            f"no valid spectral grid covers the sensor's bands: {exc.errors()[0]['msg']}"
        ) from None


def _covers(grid: RegularGrid, interval: tuple[float, float]) -> bool:
    return grid.start_nm <= interval[0] and interval[1] <= grid.stop_nm


def _band_issues(
    run: RunSpec, sensor: SensorSpec, grid: RegularGrid, *, preset: bool
) -> list[Issue]:
    table = sensor.band_table()
    covered = f"the run's spectral grid covers {_up(grid.start_nm)} to {_down(grid.stop_nm)} nm"
    hint = (
        "widen the run's spectral_grid or omit it to derive one"
        if run.spectral_grid is not None
        else "the grid was derived from the sensor, so this should not happen; please report it"
    )
    issues: list[Issue] = []
    worst: dict[tuple[str | int, ...], tuple[Severity, ResolvedBand]] = {}
    for band in table:
        core, full = band.support_nm(CORE_SUPPORT_LOG2), band.support_nm(FULL_SUPPORT_LOG2)
        if beyond_simulated_range(full[1]):
            continue  # refused by thermal_issues; a wider grid would not help
        short = (
            band.response is not None
            and band.response.coverage(grid.start_nm, grid.stop_nm) < MIN_COVERAGE
        )
        if short:
            severity = Severity.ERROR  # the run's band averages refuse it
        elif not _covers(grid, core):
            severity = Severity.ERROR
        elif not _covers(grid, full):
            severity = Severity.WARNING
        else:
            continue
        previous = worst.get(band.path)
        if previous is None or (severity is Severity.ERROR and previous[0] is Severity.WARNING):
            worst[band.path] = (severity, band)
    needed_low, needed_high = grid.start_nm, grid.stop_nm
    for path, (severity, band) in worst.items():
        if len(issues) > MAX_ISSUES:
            break  # more than can be shown; the caller's cap says so
        level = CORE_SUPPORT_LOG2 if severity is Severity.ERROR else FULL_SUPPORT_LOG2
        share = (
            None if band.response is None else band.response.coverage(grid.start_nm, grid.stop_nm)
        )
        if share is not None and share < MIN_COVERAGE:
            level = FULL_SUPPORT_LOG2
        low, high = band.support_nm(level)
        needed_low, needed_high = min(needed_low, low), max(needed_high, high)
        what = "must" if severity is Severity.ERROR else "should"
        if isinstance(sensor.bands, RegularBands):
            subject = f"the generated band {band.id!r}"
        else:
            subject = f"band {band.id!r}"
        detail = f"response down to 2^-{level:g}"
        if share is not None and share < MIN_COVERAGE:
            detail = (
                f"the grid must hold {MIN_COVERAGE:g} of its response and holds "
                f"{math.floor(share * 1e5) / 1e5:g}"
            )
        issues.append(
            Issue(
                "sensor",
                json_pointer(path),
                IssueCode.BAND_OUTSIDE_GRID,
                f"{subject} (centre {_near(band.center_nm)} nm, "
                f"FWHM {_near(band.fwhm_nm)} nm) {what} be "
                f"covered from {_down(low)} to {_up(high)} nm ({detail}), but "
                f"{covered}; {hint}",
                band.id,
                severity=severity,
            )
        )
    if worst and preset and run.spectral_grid is not None:
        severity = (
            Severity.ERROR
            if any(s is Severity.ERROR for s, _ in worst.values())
            else Severity.WARNING
        )
        issues.append(
            Issue(
                "run",
                "/spectral_grid",
                IssueCode.BAND_OUTSIDE_GRID,
                f"the preset sensor's bands need the grid to cover {_down(needed_low)} to "
                f"{_up(needed_high)} nm, but {covered}; change start_nm and stop_nm or omit "
                "spectral_grid to derive it",
                None,
                severity=severity,
            )
        )
    narrowest = min(table, key=lambda band: band.fwhm_nm)
    for samples, severity in (
        (GRID_ERROR_SAMPLES, Severity.ERROR),
        (GRID_WARNING_SAMPLES, Severity.WARNING),
    ):
        limit = narrowest.fwhm_nm / samples
        if grid.step_nm > limit and run.spectral_grid is not None:
            issues.append(
                Issue(
                    "run",
                    "/spectral_grid/step_nm",
                    IssueCode.GRID_TOO_COARSE,
                    f"{'must' if severity is Severity.ERROR else 'should'} be at most "
                    f"{_g(math.floor(round(limit * 1000, 6)) / 1000)} nm so that the narrowest "
                    f"band ({narrowest.id!r}, "
                    f"FWHM {_near(narrowest.fwhm_nm)} nm) "
                    f"gets at least {samples:g} samples per FWHM; got {_g(grid.step_nm)} nm",
                    grid.step_nm,
                    severity=severity,
                )
            )
            break
    return issues


def _material_issues(scene: SceneSpec, sensor: SensorSpec, grid: RegularGrid) -> list[Issue]:
    table = sensor.band_table()
    need_low = min(b.support_nm(CORE_SUPPORT_LOG2)[0] for b in table)
    need_high = max(b.support_nm(CORE_SUPPORT_LOG2)[1] for b in table)
    issues: list[Issue] = []
    for name, material in scene.materials.items():
        if len(issues) > MAX_ISSUES:
            break
        if isinstance(material, GlassMaterial | MetalMaterial):
            issues += _optical_range_issues(name, material, need_low, need_high)
            continue
        if not isinstance(material, Material):
            continue  # a layered surface names materials of this table, checked on their own
        spectrum = material.reflectance
        if not isinstance(spectrum, TabulatedSpectrum):
            continue
        low, high = spectrum.wavelength_nm[0], spectrum.wavelength_nm[-1]
        if low > need_low or high < need_high:
            severity, needed, why = Severity.ERROR, (need_low, need_high), "the sensor's bands need"
        elif low > grid.start_nm or high < grid.stop_nm:
            severity, needed, why = (
                Severity.WARNING,
                (grid.start_nm, grid.stop_nm),
                "the spectral grid spans",
            )
        else:
            continue
        issues.append(
            Issue(
                "scene",
                json_pointer(["materials", name, "reflectance", "wavelength_nm"]),
                IssueCode.SPECTRUM_OUTSIDE_GRID,
                f"material {name!r} is tabulated from {_up(low)} to {_down(high)} nm but {why} "
                f"{_down(needed[0])} to {_up(needed[1])} nm; spectra are never extrapolated",
                name,
                severity=severity,
            )
        )
    return issues


def _optical_range_issues(
    name: str, material: GlassMaterial | MetalMaterial, need_low: float, need_high: float
) -> list[Issue]:
    """Optical constants are never extrapolated, so the sensor's bands must lie within them."""
    # here, not at the top: it loads NumPy, which checking other documents does without
    from orss.scene.smooth import constants_name, optical_grid

    grid = optical_grid(constants_name(material))
    low, high = float(grid[0]), float(grid[-1])
    what = constants_name(material).replace("_", " ")
    if isinstance(material, GlassMaterial) and isinstance(material.interior, TabulatedSpectrum):
        inside = material.interior.wavelength_nm
        low, high = max(low, inside[0]), min(high, inside[-1])
    if low <= need_low and high >= need_high:
        return []
    return [
        Issue(
            "scene",
            json_pointer(["materials", name]),
            IssueCode.SPECTRUM_OUTSIDE_GRID,
            f"material {name!r} ({what}) is known from {_up(low)} to {_down(high)} nm but the "
            f"sensor's bands need {_down(need_low)} to {_up(need_high)} nm; spectra are never "
            "extrapolated: use bands inside that range or another material",
            name,
        )
    ]


def _output_issues(run: RunSpec, sensor: SensorSpec) -> list[Issue]:
    if "dn" not in run.outputs or sensor.has_digital_numbers:
        return []
    index = run.outputs.index("dn")
    return [
        Issue(
            "run",
            f"/outputs/{index}",
            IssueCode.MISSING_DEPENDENCY,
            "'dn' needs the sensor's optics.aperture_diameter_mm to convert radiance to electrons, "
            "or its noise (published signal-to-noise ratios); add one to the sensor or remove "
            "'dn' (the WorldView Legion preset has neither)",
            "dn",
        )
    ]


def _water_issues(
    run: RunSpec, scene: SceneSpec, grid: RegularGrid | None, altitude_m: float
) -> list[Issue]:
    """What a run asks of water that it cannot give, or of a scene without water."""
    if scene.water is None:
        return [
            Issue(
                "run",
                f"/outputs/{index}",
                IssueCode.MISSING_DEPENDENCY,
                f"{name!r} needs water in the scene: add a water block to it, or remove "
                f"{name!r} from outputs",
                name,
            )
            for index, name in enumerate(run.outputs)
            if name.startswith("water_depth")
        ]
    level = scene.water.level_m
    if level >= altitude_m:
        return [
            Issue(
                "scene",
                "/water/level_m",
                IssueCode.INVALID_RANGE,
                f"the water's level, {_g(level)} m, is not below the sensor, {_g(altitude_m)} m "
                "up: lower level_m or raise the sensor",
            )
        ]
    if grid is None or grid.start_nm >= WATER_FROM_NM:
        return []
    what = (
        f"water's absorption is known from {WATER_FROM_NM:g} nm, and the run's spectral grid "
        f"starts at {_g(grid.start_nm)} nm"
    )
    if run.spectral_grid is not None:
        return [
            Issue(
                "run",
                "/spectral_grid/start_nm",
                IssueCode.UNSUPPORTED_BY_BACKEND,
                f"{what}: start it at {WATER_FROM_NM:g} nm or above",
            )
        ]
    return [
        Issue(
            "scene",
            "/water",
            IssueCode.UNSUPPORTED_BY_BACKEND,
            f"{what} to cover the sensor's bands: leave the shortest band out of the sensor",
        )
    ]


def _image_size_issues(run: RunSpec, sensor: SensorSpec) -> list[Issue]:
    """A run that asks for more of the sensor's image than there is."""
    cut = None if run.acquisition is None else run.acquisition.image_size_px
    if cut is None:
        return []
    camera = sensor.camera
    if isinstance(camera, FramingCamera):
        rows, columns = camera.rows, camera.columns
    else:
        rows, columns = camera.rows(), camera.columns()
    if cut[0] <= rows and cut[1] <= columns:
        return []
    return [
        Issue(
            "run",
            "/acquisition/image_size_px",
            IssueCode.INVALID_RANGE,
            f"asks for {cut[0]} rows by {cut[1]} columns of a sensor whose image has {rows} by "
            f"{columns}: give at most that, or remove image_size_px",
            f"{cut[0]} x {cut[1]}",
        )
    ]


def _acquisition_issues(run: RunSpec, scene: SceneSpec, atmosphere: AtmosphereSpec) -> list[Issue]:
    return [
        issue
        for document, problem in acquisition_problems(run.acquisition, scene, atmosphere)
        for issue in issues_from_problems([problem], document)
    ]


def _aerosol_profile_issues(altitude_m: float, atmosphere: AtmosphereSpec) -> list[Issue]:
    model = atmosphere.model
    if (
        not isinstance(model, StandardProfileAtmosphere)
        or model.effective_aod_550nm() <= HAZY_AOD_550NM
        or altitude_m >= LOW_SENSOR_ALTITUDE_M
        or model.aerosol_scale_height_m is not None
    ):
        return []
    return [
        Issue(
            "atmosphere",
            "/model/aerosol_scale_height_m",
            IssueCode.AEROSOL_PROFILE_SENSITIVE,
            f"the sensor is at {_g(altitude_m)} m, inside an aerosol of optical "
            f"depth {_g(model.effective_aod_550nm())}: the assumed scale height (2000 m) "
            "can change the "
            "radiance at the sensor by up to 14 %; give the scale height you mean (stating "
            "2000 also removes this warning)",
            None,
            severity=Severity.WARNING,
        )
    ]


def validate_run_documents(
    run: RunSpec,
    scene: SceneSpec,
    sensor: SensorSpec,
    atmosphere: AtmosphereSpec,
    *,
    sensor_is_preset: bool | None = None,
) -> list[Issue]:
    """Every cross-document issue (errors and warnings) for a run and its documents, sorted.

    ``sensor_is_preset`` defaults to whether the run names a sensor preset.
    """
    preset = run.sensor.preset is not None if sensor_is_preset is None else sensor_is_preset
    thermal = thermal_issues(run, sensor)
    try:
        grid = effective_grid(run, sensor)
    except GridError as exc:
        # the grid's advice (a larger step) is of no use for bands that are refused anyway
        return thermal or [Issue("run", "/spectral_grid", IssueCode.TOO_MANY, str(exc))]
    return sort_issues(
        [
            *thermal,
            *_band_issues(run, sensor, grid, preset=preset),
            # no spectrum need reach a band that is refused
            *([] if thermal else _material_issues(scene, sensor, grid)),
            *_output_issues(run, sensor),
            *_water_issues(
                run,
                scene,
                grid,
                effective_acquisition(run.acquisition, scene, sensor).sensor_altitude_m,
            ),
            *_acquisition_issues(run, scene, atmosphere),
            *_image_size_issues(run, sensor),
            *_aerosol_profile_issues(
                effective_acquisition(run.acquisition, scene, sensor).sensor_altitude_m, atmosphere
            ),
        ]
    )


# --------------------------------------------------------------------------- loading a run


@dataclass(frozen=True, slots=True)
class RunBundle:
    """A validated run with the documents it references, its grid and any warnings."""

    run: RunSpec
    scene: SceneSpec
    """The scene as written."""
    sensor: SensorSpec
    atmosphere: AtmosphereSpec
    spectral_grid: RegularGrid
    acquisition: EffectiveAcquisition
    """The sun, site and view this run uses: record these, not the documents' values."""
    expansion: Expansion
    """The scene to render, scatter placed and copies kept out of every object, its copies
    still as arrays."""
    warnings: tuple[Issue, ...] = ()
    map_pixels: int = 0
    """Pixels of the distinct maps (``detail``) of the scene to render, from their headers."""

    @property
    def expanded_scene(self) -> SceneSpec:
        """The scene to render as ordinary objects (:meth:`~orss.scene.copies.Expansion.spec`),
        for consumers that do not read :attr:`expansion`. Made on first use."""
        return self.expansion.spec()


def map_pixels_of(scene: SceneSpec | Expansion, base_dir: Path, scene_dir: str) -> int:
    """The pixels of the distinct maps the scene's objects name (files already checked)."""
    from orss.render.detail import png_shape  # imports NumPy: only a scene with maps pays

    expansion = scene if isinstance(scene, Expansion) else Expansion.of(scene)
    written = expansion.written
    details = [o.detail for o in written.objects.values()]
    details += [choice.detail for _, choice in expansion.used_choices()]
    paths = {
        chosen.sha256: chosen.path
        for detail in details
        for entry in slot_maps(written, detail).values()
        for _, chosen in entry.maps()
    }
    total = 0
    for path in paths.values():
        relative = f"{scene_dir}/{path}" if scene_dir else path
        height, width = png_shape(read_relative_file(base_dir, relative, 64))
        total += height * width
    return total


def check_mesh_slots(scene: SceneSpec, base_dir: Path, scene_dir: str = "") -> list[Issue]:
    """Unknown and unmapped material slots, reading each mesh whose slots are mapped.

    Mesh paths are relative to ``base_dir / scene_dir`` and are opened without
    following symbolic links below ``base_dir``.
    """
    surfaces: list[tuple[tuple[str | int, ...], object, Mapping[str, str] | None]] = [
        (("objects", k), o.geometry, o.slots) for k, o in scene.objects.items()
    ]
    surfaces += [
        (("scatter", k, "choices", i), c.geometry, c.slots)
        for k, entry in scene.scatter.items()
        for i, c in enumerate(entry.choices)
    ]
    details: list[tuple[tuple[str | int, ...], object, Mapping[str, SlotDetail] | None]] = [
        (("objects", k), o.geometry, slot_maps(scene, o.detail)) for k, o in scene.objects.items()
    ]
    details += [
        (("scatter", k, "choices", i), c.geometry, slot_maps(scene, c.detail))
        for k, entry in scene.scatter.items()
        for i, c in enumerate(entry.choices)
    ]
    wanted = [(where, g.path) for where, g, slots in surfaces if slots and isinstance(g, Mesh)]
    wanted += [(where, g.path) for where, g, maps in details if maps and isinstance(g, Mesh)]
    meshes, issues = _read_meshes(wanted, read_mesh_slots, base_dir, scene_dir)
    issues += _map_file_issues(details, base_dir, scene_dir)
    return [*issues, *issues_from_problems(slot_problems(scene, meshes), "scene")]


def _map_file_issues(
    details: Sequence[tuple[tuple[str | int, ...], object, Mapping[str, SlotDetail] | None]],
    base_dir: Path,
    scene_dir: str,
) -> list[Issue]:
    """Maps that cannot be read, are not the files the document names by their hash, or are
    not 8-bit greyscale PNGs by their header. The pixels are checked when the scene is
    built."""
    found: dict[str, str | None] = {}  # path -> SHA-256, None if it cannot be read
    issues: list[Issue] = []
    budget = MAX_TOTAL_MESH_BYTES
    for where, _, detail in details:
        named = [
            (slot, field, chosen)
            for slot, entry in (detail or {}).items()
            for field, chosen in entry.maps()
        ]
        for slot, field, chosen in named:
            if len(issues) > MAX_ISSUES:
                return issues
            path = chosen.path
            pointer = json_pointer((*where, "detail", slot, field, "map"))
            if path not in found:
                found[path] = None
                limit = min(MAX_MESH_BYTES, budget)
                try:
                    relative = f"{scene_dir}/{path}" if scene_dir else path
                    data = read_relative_file(base_dir, relative, limit + 1)
                except FileProblem as problem:
                    message = problem.message
                    if path.startswith("assets/"):
                        message += (
                            "; the maps of a library asset come with its third-party files: "
                            "fetch them in the asset library ('orss-assets import') and generate "
                            "the scene again"
                        )
                    issues.append(Issue("scene", pointer, problem.code, message, path))
                    continue
                if len(data) > limit:
                    message = f"the map is larger than can be read ({MAX_MESH_BYTES} bytes a file)"
                    issues.append(Issue("scene", pointer, IssueCode.TOO_MANY, message, path))
                    continue
                budget -= len(data)
                found[path] = hashlib.sha256(data).hexdigest()
                from orss.render.detail import png_shape  # imports NumPy, as above

                try:
                    png_shape(data)
                except RenderError as exc:
                    message = f"the map {exc}"
                    issues.append(Issue("scene", pointer, IssueCode.INVALID_VALUE, message, path))
            sha256 = found[path]
            if sha256 is not None and sha256 != chosen.sha256:
                message = (
                    f"the file has SHA-256 {sha256}, not the {chosen.sha256} named here; "
                    "use that file, or put this file's hash in the document"
                )
                issues.append(Issue("scene", pointer, IssueCode.INVALID_VALUE, message, path))
    return issues


def _read_meshes[T](
    wanted: Sequence[tuple[tuple[str | int, ...], str]],
    read: Callable[[bytes, str], T],
    base_dir: Path,
    scene_dir: str,
) -> tuple[dict[str, T], list[Issue]]:
    """``read`` applied to each mesh file once, within the byte limits."""
    found: dict[str, T] = {}
    failed: set[str] = set()
    issues: list[Issue] = []
    budget = MAX_TOTAL_MESH_BYTES
    for where, path in wanted:
        if path in found or path in failed or len(issues) > MAX_ISSUES:
            continue
        pointer = json_pointer((*where, "geometry", "path"))
        limit = min(MAX_MESH_BYTES, budget)
        try:
            relative = f"{scene_dir}/{path}" if scene_dir else path
            data = read_relative_file(base_dir, relative, limit + 1)
            if len(data) > limit:
                raise MeshFormatError(
                    f"is larger than can be read ({MAX_MESH_BYTES} bytes a file, "
                    f"{MAX_TOTAL_MESH_BYTES} a scene)"
                )
            budget -= len(data)
            found[path] = read(data, path)
        except FileProblem as problem:
            failed.add(path)
            issues.append(Issue("scene", pointer, problem.code, problem.message, path))
        except MeshFormatError as exc:
            failed.add(path)
            issues.append(Issue("scene", pointer, IssueCode.INVALID_VALUE, f"the mesh {exc}", path))
    return found, issues


def read_mesh_extents(
    scene: SceneSpec | Expansion, base_dir: Path, scene_dir: str = ""
) -> tuple[dict[str, Bounds], list[Issue]]:
    """The extent of every mesh ``scene`` uses, by mesh path as written, and the files that
    could not be read. Paths are relative to ``base_dir / scene_dir``, as for
    :func:`check_mesh_slots`."""
    if isinstance(scene, Expansion):
        uses = [(("objects", name), path) for name, path in scene.mesh_uses()]
        return _read_meshes(uses, read_mesh_bounds, base_dir, scene_dir)
    wanted: list[tuple[tuple[str | int, ...], str]] = [
        (("objects", k), o.geometry.path)
        for k, o in scene.objects.items()
        if isinstance(o.geometry, Mesh)
    ]
    wanted += [
        (("scatter", k, "choices", i), c.geometry.path)
        for k, entry in scene.scatter.items()
        for i, c in enumerate(entry.choices)
        if isinstance(c.geometry, Mesh)
    ]
    unfetched = _unfetched_extents({p for _, p in wanted}, base_dir, scene_dir)
    wanted = [w for w in wanted if w[1] not in unfetched]
    found, issues = _read_meshes(wanted, read_mesh_bounds, base_dir, scene_dir)
    found, issues = _with_contacts(scene, found, issues, base_dir, scene_dir)
    return {**found, **unfetched}, issues


def _unfetched_extents(paths: set[str], base_dir: Path, scene_dir: str) -> dict[str, Bounds]:
    """The extent, by their published size, of the meshes of published models that have not
    been fetched: as with objects, their absence does not stop a check (running needs them),
    and copies can be placed around them."""
    absent = {p for p in paths if not (base_dir / scene_dir / p).is_file()}
    if not absent:
        return {}
    from orss.services.models import published_assets  # it reads documents through here

    library = published_assets()
    if library is None:
        return {}
    found: dict[str, Bounds] = {}
    for asset in (*library.assets.values(), *library.shadowed.values()):
        for level in asset.levels:
            if (path := asset.mesh_path(level)) in absent:
                half = (asset.length_m / 2, asset.width_m / 2)
                found[path] = ((-half[0], -half[1], 0.0), (*half, asset.height_m))
    return found


def _with_contacts(
    scene: SceneSpec,
    found: dict[str, Bounds],
    issues: list[Issue],
    base_dir: Path,
    scene_dir: str,
) -> tuple[dict[str, Bounds], list[Issue]]:
    """``found`` with the ground outline of each mesh that an entry with ``on`` or ``not_on``
    places (:mod:`orss.scene.contact`), which needs its vertices."""
    wanted = {
        c.geometry.path: ("scatter", k, "choices", i)
        for k, entry in scene.scatter.items()
        if entry.on is not None or entry.not_on is not None
        for i, c in enumerate(entry.choices)
        if isinstance(c.geometry, Mesh) and c.geometry.path in found
    }
    if not wanted:
        return found, issues
    import numpy as np

    from orss.render.meshio import load_mesh

    for path, where in wanted.items():
        relative = PurePosixPath(scene_dir, path)

        def read(name: str, folder: PurePosixPath = relative.parent) -> bytes:
            return read_relative_file(base_dir, str(folder / name), MAX_MESH_BYTES + 1)

        try:
            data = read_relative_file(base_dir, str(relative), MAX_MESH_BYTES + 1)
            mesh = load_mesh(data, path, read)
        except (FileProblem, RenderError) as exc:
            message = exc.message if isinstance(exc, FileProblem) else f"the mesh {exc}"
            pointer = json_pointer((*where, "geometry", "path"))
            issues.append(Issue("scene", pointer, IssueCode.INVALID_VALUE, message, path))
            continue
        used = mesh.vertices[np.unique(mesh.faces)]
        found[path] = MeshExtent(found[path], Contact(used))
    return found, issues


def _expand(
    scene: SceneSpec, base_dir: Path, scene_dir: str
) -> tuple[Expansion | None, list[Issue]]:
    """The scene with its scatter placed around the real extents of its meshes."""
    if not scene.scatter:
        return Expansion.of(scene), []
    bounds, issues = read_mesh_extents(scene, base_dir, scene_dir)
    tables, wrong = read_tables(scene, base_dir, scene_dir)
    if issues or wrong:
        return None, [*issues, *wrong]
    # Imported here: it loads numpy, which opening a document without scatter does not need.
    from orss.scene.terrain import scatter_heights

    try:
        heights = scatter_heights(scene, base_dir / scene_dir)
    except OrssError as exc:
        pointer = "/ground/elevation"
        return None, [Issue("scene", pointer, IssueCode.INVALID_VALUE, str(exc), None)]
    try:
        return expand_copies(scene, bounds, tables, heights), []
    except SpecValidationError as exc:
        return None, list(exc.issues)


def expand_scene(scene: SceneSpec, base_dir: Path, scene_dir: str = "") -> SceneSpec:
    """``scene`` with its scatter expanded, reading the meshes it needs for their extents and
    the tables of its table entries.

    Mesh and table paths are relative to ``base_dir / scene_dir``, as for
    :func:`check_mesh_slots`. Raises :class:`~orss.errors.SpecValidationError`.
    """
    expanded, issues = _expand(scene, base_dir, scene_dir)
    if expanded is None:
        raise SpecValidationError(issues)
    return expanded.spec()


def _load_path(
    relative: str,
    kind: DocumentKind,
    base_dir: Path,
    run_source: str,
    catalog: MaterialCatalog | None = None,
) -> tuple[AnySpec | None, list[Issue], str]:
    pointer = f"/{kind}/path"
    source = str(base_dir / relative)
    try:
        text_format = format_for_path(Path(relative))
        raw = read_relative_file(base_dir, relative, MAX_DOCUMENT_BYTES + 1)
    except FileProblem as problem:
        return (
            None,
            [Issue("run", pointer, problem.code, problem.message, relative, source=run_source)],
            source,
        )
    except SpecLoadError as exc:  # not a file type that is read
        issue = exc.issues[0]
        return (
            None,
            [Issue("run", pointer, issue.code, issue.message, relative, source=run_source)],
            source,
        )
    result = check_text(raw, text_format=text_format, kind=kind, source=source, catalog=catalog)
    return (result.spec if result.ok else None), list(result.issues), source


def _load_ref(
    kind: DocumentKind, path: str | None, preset: str | None, base_dir: Path, run_source: str
) -> tuple[AnySpec | None, list[Issue], str]:
    if preset is not None:
        source = f"preset:{preset}"
        try:
            return load_preset(kind, preset), [], source
        except SpecError as exc:
            return None, with_source(exc.issues, source), source
    return _load_path(path or "", kind, base_dir, run_source)


def load_run_bundle(run_path: Path, *, catalog: MaterialCatalog | None = None) -> RunBundle:
    """Load a run file and every document it references, then check them together.

    Paths are resolved against the run file's directory without following any
    symbolic link; presets by id. Raises :class:`~orss.errors.SpecLoadError` if the
    run itself cannot be read, and :class:`~orss.errors.SpecValidationError`
    listing every issue (errors and warnings, each with its source) otherwise.
    Warnings of a valid bundle are in :attr:`RunBundle.warnings`. ``catalog`` (from a
    taxonomy or material pack) makes unknown material classes and spectrum ids errors.
    """
    run_source = str(run_path)
    raw = read_bounded(run_path, "run")
    try:
        parsed = parse_text(raw, format_for_path(run_path), "run")
    except SpecLoadError as exc:
        raise SpecLoadError(with_source(exc.issues, run_source)) from None
    run_result = check_data(
        parsed.data,
        "run",
        lines=parsed.lines,
        source=run_source,
        catalog=catalog,
        _from_text=True,
    )
    if not run_result.ok or not isinstance(run_result.spec, RunSpec):
        raise SpecValidationError(run_result.issues)
    run = run_result.spec
    base_dir = run_path.parent
    issues: list[Issue] = list(run_result.issues)
    scene, found, scene_source = _load_path(run.scene.path, "scene", base_dir, run_source, catalog)
    issues += found
    expanded: Expansion | None = None
    if isinstance(scene, SceneSpec):
        scene_dir = run.scene.path.rpartition("/")[0]
        issues += with_source(check_mesh_slots(scene, base_dir, scene_dir), scene_source)
        expanded, found = _expand(scene, base_dir, scene_dir)
        issues += with_source(found, scene_source)
    sensor, found, sensor_source = _load_ref(
        "sensor", run.sensor.path, run.sensor.preset, base_dir, run_source
    )
    issues += found
    atmosphere, found, atmosphere_source = _load_ref(
        "atmosphere", run.atmosphere.path, run.atmosphere.preset, base_dir, run_source
    )
    issues += found
    if (
        isinstance(scene, SceneSpec)
        and isinstance(sensor, SensorSpec)
        and isinstance(atmosphere, AtmosphereSpec)
        and not any(i.is_error for i in issues)
    ):
        sources: Mapping[str, str] = {
            "run": run_source,
            "scene": str(base_dir / run.scene.path),
            "sensor": sensor_source,
            "atmosphere": atmosphere_source,
        }
        cross = validate_run_documents(run, scene, sensor, atmosphere)
        issues += [
            Issue(
                i.document,
                i.path,
                i.code,
                i.message,
                i.value,
                i.line,
                i.severity,
                sources.get(i.document, ""),
            )
            for i in cross
        ]
        if not any(i.is_error for i in issues) and expanded is not None:
            return RunBundle(
                run,
                scene,
                sensor,
                atmosphere,
                effective_grid(run, sensor),
                effective_acquisition(run.acquisition, scene, sensor),
                expanded,
                tuple(_sorted(issues)),
                map_pixels_of(expanded, base_dir, scene_dir),
            )
    if isinstance(scene, SceneSpec):
        folder = base_dir / run.scene.path.rpartition("/")[0]
        issues = _with_missing_models(issues, scene, folder, scene_source)
    raise SpecValidationError(_sorted(issues))


def _with_missing_models(
    issues: list[Issue], scene: SceneSpec, scene_dir: Path, source: str
) -> list[Issue]:
    """``issues`` with one ``missing_models`` in place of a "no file" for each mesh of a
    published model that has not been fetched."""
    from orss.services.models import missing_model_issues  # it reads documents through here

    missing = missing_model_issues(scene, scene_dir)
    if not missing:
        return issues
    kept = [
        i
        for i in issues
        if not (i.code is IssueCode.REFERENCE_NOT_FOUND and "assets/" in i.message)
    ]
    return [*with_source(missing, source), *kept]


def _sorted(issues: Sequence[Issue]) -> list[Issue]:
    return cap_issues(sort_issues(issues), at_least=len(issues) > MAX_ISSUES)
