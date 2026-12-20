"""Checks across a run's documents, and loading a run with everything it references.

Single-document rules live in the models. The rules here need more than one
document:

- **Band coverage** (``band_outside_grid``): every Gaussian band's support,
  centre ± :data:`GAUSSIAN_SUPPORT_FWHM` FWHM, lies inside the run's spectral
  grid. At 1.5 FWHM (3.53 standard deviations) the response has fallen to
  2**-9 of its peak and 99.96% of its area is inside, so truncating there
  changes a band average by well under 0.1% for smooth spectra.
- **Grid resolution** (``grid_too_coarse``): the grid step is at most
  FWHM / :data:`MIN_SAMPLES_PER_FWHM` for the narrowest band, so every band is
  sampled by at least two grid points across its half-maximum width.
- **Inline spectra** (``spectrum_outside_grid``): every tabulated material
  reflectance covers the whole grid, because resampling never extrapolates.

Bands given by a response file cannot be checked until the file is read by a
later stage, and library spectra until material packs are built; both are
skipped here.
"""

from dataclasses import dataclass
from pathlib import Path

from orss.atmosphere.spec.models import AtmosphereSpec
from orss.errors import SpecError, SpecValidationError
from orss.instrument.spec.models import BandList, RegularBands, SensorSpec
from orss.scene.spec.models import SceneSpec, TabulatedReflectance
from orss.services.specs.codes import IssueCode
from orss.services.specs.documents import DocumentKind, load_file
from orss.services.specs.issues import Issue, json_pointer, sort_issues
from orss.services.specs.presets import PresetKind, load_preset
from orss.services.specs.run import DocumentRef, RunSpec

__all__ = [
    "GAUSSIAN_SUPPORT_FWHM",
    "MIN_SAMPLES_PER_FWHM",
    "RunBundle",
    "band_support_nm",
    "load_run_bundle",
    "resolve_relative",
    "validate_run_documents",
]

GAUSSIAN_SUPPORT_FWHM = 1.5
"""Half-width of a Gaussian band's support, in FWHM."""

MIN_SAMPLES_PER_FWHM = 2.0
"""Fewest grid steps per band FWHM."""


def band_support_nm(center_nm: float, fwhm_nm: float) -> tuple[float, float]:
    """The wavelength interval a Gaussian band needs, in nm: centre ± 1.5 FWHM."""
    half = GAUSSIAN_SUPPORT_FWHM * fwhm_nm
    return center_nm - half, center_nm + half


def _g(value: float) -> str:
    return f"{value:.10g}"


def _band_issues(run: RunSpec, sensor: SensorSpec) -> list[Issue]:
    grid = run.spectral_grid
    start, stop = grid.start_nm, grid.stop_nm
    covered = f"the run's spectral grid covers {_g(start)} to {_g(stop)} nm"
    issues: list[Issue] = []
    bands = sensor.bands
    if isinstance(bands, BandList):
        for index, band in enumerate(bands.items):
            low, high = band_support_nm(band.center_nm, band.fwhm_nm)
            if low < start or high > stop:
                issues.append(
                    Issue(
                        "sensor",
                        json_pointer(["bands", "items", index]),
                        IssueCode.BAND_OUTSIDE_GRID,
                        f"band {band.id!r} (centre {_g(band.center_nm)} nm, "
                        f"FWHM {_g(band.fwhm_nm)} nm) "
                        f"needs {_g(low)} to {_g(high)} nm "
                        f"(centre ± {GAUSSIAN_SUPPORT_FWHM} FWHM), "
                        f"but {covered}; widen the run's spectral_grid or remove the band",
                        band.id,
                    )
                )
    elif isinstance(bands, RegularBands):
        generated = sensor.band_table() or ()
        first_low = band_support_nm(generated[0].center_nm, bands.fwhm_nm)[0]
        last_high = band_support_nm(generated[-1].center_nm, bands.fwhm_nm)[1]
        for field, outside, needed in (
            ("start_nm", first_low < start, first_low),
            ("stop_nm", last_high > stop, last_high),
        ):
            if outside:
                issues.append(
                    Issue(
                        "sensor",
                        json_pointer(["bands", field]),
                        IssueCode.BAND_OUTSIDE_GRID,
                        f"the generated bands need wavelengths down to {_g(first_low)} nm "
                        "and up to "
                        f"{_g(last_high)} nm (centre ± {GAUSSIAN_SUPPORT_FWHM} FWHM), "
                        f"but {covered}; "
                        f"the grid must reach {_g(needed)} nm",
                        getattr(bands, field),
                    )
                )
    table = sensor.band_table()
    if table:
        narrowest = min(table, key=lambda band: band.fwhm_nm)
        limit = narrowest.fwhm_nm / MIN_SAMPLES_PER_FWHM
        if grid.step_nm > limit:
            issues.append(
                Issue(
                    "run",
                    "/spectral_grid/step_nm",
                    IssueCode.GRID_TOO_COARSE,
                    f"must be at most {_g(limit)} nm so that the narrowest band ({narrowest.id!r}, "
                    f"FWHM {_g(narrowest.fwhm_nm)} nm) gets at least "
                    f"{MIN_SAMPLES_PER_FWHM:g} samples "
                    f"per FWHM; got {_g(grid.step_nm)} nm",
                    grid.step_nm,
                )
            )
    return issues


def _material_issues(run: RunSpec, scene: SceneSpec) -> list[Issue]:
    start, stop = run.spectral_grid.start_nm, run.spectral_grid.stop_nm
    issues = []
    for name, material in scene.materials.items():
        spectrum = material.reflectance
        if isinstance(spectrum, TabulatedReflectance):
            low, high = spectrum.wavelength_nm[0], spectrum.wavelength_nm[-1]
            if low > start or high < stop:
                issues.append(
                    Issue(
                        "scene",
                        json_pointer(["materials", name, "reflectance", "wavelength_nm"]),
                        IssueCode.SPECTRUM_OUTSIDE_GRID,
                        f"material {name!r} is tabulated from {_g(low)} to {_g(high)} nm "
                        "but the run's "
                        f"spectral grid is {_g(start)} to {_g(stop)} nm; "
                        "the table must cover the whole "
                        "grid because spectra are never extrapolated",
                        name,
                    )
                )
    return issues


def validate_run_documents(
    run: RunSpec, scene: SceneSpec, sensor: SensorSpec, atmosphere: AtmosphereSpec
) -> list[Issue]:
    """Every cross-document problem for a run and its loaded documents, sorted.

    ``atmosphere`` is accepted so that later rules can use it; v0 has no rule that
    needs it.
    """
    del atmosphere  # no cross-document atmosphere rule in v0
    return sort_issues([*_band_issues(run, sensor), *_material_issues(run, scene)])


# --------------------------------------------------------------------------- loading a run


@dataclass(frozen=True, slots=True)
class RunBundle:
    """A validated run with the documents it references."""

    run: RunSpec
    scene: SceneSpec
    sensor: SensorSpec
    atmosphere: AtmosphereSpec


def resolve_relative(base_dir: Path, relative: str) -> Path:
    """Join a validated relative path to ``base_dir`` and refuse results outside it.

    The path rule already forbids ``..`` and absolute paths; this also catches a
    symbolic link that points out of the directory. Raises ``ValueError``.
    """
    base = base_dir.resolve()
    target = (base / relative).resolve()
    if not target.is_relative_to(base):
        raise ValueError(f"{relative!r} resolves outside {base_dir.name!r}")
    return target


def _load_ref(ref: DocumentRef, kind: PresetKind, base_dir: Path, problems: list[Issue]) -> object:
    """Load a sensor or atmosphere reference; record problems and return ``None`` on failure."""
    try:
        if ref.preset is not None:
            return load_preset(kind, ref.preset)
        return _load_path(ref.path or "", kind, base_dir, problems)
    except SpecError as exc:
        problems.extend(exc.issues)
        return None


def _load_path(relative: str, kind: DocumentKind, base_dir: Path, problems: list[Issue]) -> object:
    pointer = f"/{kind}/path"
    try:
        target = resolve_relative(base_dir, relative)
    except ValueError:
        problems.append(
            Issue(
                "run",
                pointer,
                IssueCode.INVALID_PATH,
                f"{relative!r} resolves outside the run document's directory (through a symbolic "
                "link); referenced files must be inside it",
                relative,
            )
        )
        return None
    if not target.is_file():
        problems.append(
            Issue(
                "run",
                pointer,
                IssueCode.REFERENCE_NOT_FOUND,
                f"no {kind} document at {relative!r} (relative to the run document's directory)",
                relative,
            )
        )
        return None
    return load_file(target, kind)


def load_run_bundle(run_path: Path) -> RunBundle:
    """Load a run file and every document it references, then check them together.

    Paths are resolved against the run file's directory; presets by id. Raises
    :class:`~orss.errors.SpecLoadError` if the run itself cannot be read and
    :class:`~orss.errors.SpecValidationError` listing every problem otherwise.
    """
    run = load_file(run_path, "run")
    if not isinstance(run, RunSpec):  # pragma: no cover - load_file checks the kind
        raise TypeError("expected a run document")
    base_dir = run_path.parent
    problems: list[Issue] = []
    scene: object = None
    try:
        scene = _load_path(run.scene.path, "scene", base_dir, problems)
    except SpecError as exc:
        problems.extend(exc.issues)
    sensor = _load_ref(run.sensor, "sensor", base_dir, problems)
    atmosphere = _load_ref(run.atmosphere, "atmosphere", base_dir, problems)
    if (
        isinstance(scene, SceneSpec)
        and isinstance(sensor, SensorSpec)
        and isinstance(atmosphere, AtmosphereSpec)
        and not problems
    ):
        problems = validate_run_documents(run, scene, sensor, atmosphere)
        if not problems:
            return RunBundle(run, scene, sensor, atmosphere)
    raise SpecValidationError(sort_issues(problems))
