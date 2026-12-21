"""Shared helpers for spike S1 (WP-0.2): Mitsuba 3 across 400-2500 nm.

Everything here is deliberately small and explicit so a reviewer can re-derive
every expected value by hand. Nothing in this module is imported by library code.

Conventions (from CLAUDE.md): wavelengths in nm (float64), spectral radiance in
W m^-2 sr^-1 nm^-1, spectral irradiance in W m^-2 nm^-1, angles in degrees in
public signatures.

Radiometric meaning of a ``specfilm`` channel (derived in RESULT.md, section 4a):

    film_j = integral R_j(lambda) * L(lambda) d lambda          [W m^-2 sr^-1]

i.e. the *band-integrated* radiance weighted by the (un-normalised) response
R_j. The band-averaged spectral radiance is film_j / integral R_j d lambda.
"""

from __future__ import annotations

import json
import math
import os
import platform
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPIKE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = (
    Path(os.environ["S1C_OUTPUT_DIR"]) if "S1C_OUTPUT_DIR" in os.environ else SPIKE_DIR / "outputs"
)  # S1c change: tests redirect outputs

WAVELENGTH_MIN_NM = 400.0
WAVELENGTH_MAX_NM = 2500.0
# Scene test spectra are tabulated wider than 400-2500 nm so that every band's response
# support (Gaussian SRFs truncated at +/- 2 FWHM) lies inside every scene table; the scene
# builders assert this (see assert_covers).
TABLE_MIN_NM = 250.0
TABLE_MAX_NM = 2650.0
# Fixed integrator block size: the scalar renderer otherwise picks it from the thread count,
# which changes the per-pixel RNG streams (RESULT.md, Q6).
BLOCK_SIZE_PX = 16

# Physical constants (CODATA 2018, exact SI values)
PLANCK_H_J_S = 6.62607015e-34
SPEED_OF_LIGHT_M_S = 299792458.0
BOLTZMANN_K_J_PER_K = 1.380649e-23
SUN_RADIUS_M = 6.957e8  # IAU 2015 nominal solar radius
AU_M = 1.495978707e11


# ---------------------------------------------------------------------------
# Tabulated spectra
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TabulatedSpectrum:
    """A piecewise-linear spectrum on a regular grid (what Mitsuba's ``regular`` plugin evaluates).

    Mitsuba's ``regular`` plugin linearly interpolates between regularly spaced
    samples and returns 0 outside ``[wavelength_min, wavelength_max]``.
    ``evaluate`` reproduces exactly that, in float64.
    """

    wavelength_nm: np.ndarray
    values: np.ndarray

    def __post_init__(self) -> None:
        if self.wavelength_nm.shape != self.values.shape or self.wavelength_nm.ndim != 1:
            raise ValueError("wavelength_nm and values must be 1-D arrays of equal length")
        steps = np.diff(self.wavelength_nm)
        if not np.all(steps > 0):
            raise ValueError("wavelength_nm must be strictly increasing")
        if not np.allclose(steps, steps[0], rtol=1e-9, atol=1e-9):
            raise ValueError("wavelength_nm must be regularly spaced for Mitsuba's 'regular' plugin")

    @property
    def min_nm(self) -> float:
        return float(self.wavelength_nm[0])

    @property
    def max_nm(self) -> float:
        return float(self.wavelength_nm[-1])

    def evaluate(self, wavelength_nm: np.ndarray) -> np.ndarray:
        """Piecewise-linear interpolation, zero outside the tabulated range."""
        wl = np.asarray(wavelength_nm, dtype=np.float64)
        out = np.interp(wl, self.wavelength_nm, self.values, left=0.0, right=0.0)
        return np.where((wl >= self.min_nm) & (wl <= self.max_nm), out, 0.0)

    def to_mitsuba(self) -> dict:
        """Mitsuba ``regular`` spectrum dict. Values are written with 17 significant digits."""
        return {
            "type": "regular",
            "wavelength_min": self.min_nm,
            "wavelength_max": self.max_nm,
            "values": ", ".join(f"{v:.17g}" for v in self.values),
        }


def regular_grid_nm(start_nm: float, stop_nm: float, step_nm: float) -> np.ndarray:
    """Regular wavelength grid including both end points."""
    n = round((stop_nm - start_nm) / step_nm) + 1
    return np.linspace(start_nm, stop_nm, n, dtype=np.float64)


def planck_spectral_radiance_w_m2_sr_nm(wavelength_nm: np.ndarray, temperature_k: float) -> np.ndarray:
    """Planck's law, B(lambda, T) in W m^-2 sr^-1 nm^-1.

    B = 2 h c^2 / lambda^5 / (exp(h c / (lambda k T)) - 1), with lambda in m, then
    divided by 1e9 to express per nm.
    """
    wl_m = np.asarray(wavelength_nm, dtype=np.float64) * 1e-9
    c1 = 2.0 * PLANCK_H_J_S * SPEED_OF_LIGHT_M_S**2
    c2 = PLANCK_H_J_S * SPEED_OF_LIGHT_M_S / BOLTZMANN_K_J_PER_K
    return c1 / wl_m**5 / np.expm1(c2 / (wl_m * temperature_k)) * 1e-9


def gaussian(x: np.ndarray, centre: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - centre) / sigma) ** 2)


def plate_reflectance_spectrum() -> TabulatedSpectrum:
    """Non-flat test reflectance rho(lambda) for the Lambertian plate (case 4a).

    rho = 0.32 + 0.12 sin(2 pi (lambda - 400) / 730) + 0.18 G(1250, 120)
          - 0.14 G(1450, 40) - 0.16 G(1940, 55) + 0.10 G(2200, 90)
    on a 5 nm grid from 250 to 2650 nm, G(c, s) a unit-height Gaussian.
    The shape is arbitrary (not a real material); what matters is that it is
    known exactly and differs strongly between bands. Range is about 0.20-0.61.
    """
    wl = regular_grid_nm(TABLE_MIN_NM, TABLE_MAX_NM, 5.0)
    rho = (
        0.32
        + 0.12 * np.sin(2.0 * np.pi * (wl - 400.0) / 730.0)
        + 0.18 * gaussian(wl, 1250.0, 120.0)
        - 0.14 * gaussian(wl, 1450.0, 40.0)
        - 0.16 * gaussian(wl, 1940.0, 55.0)
        + 0.10 * gaussian(wl, 2200.0, 90.0)
    )
    return TabulatedSpectrum(wl, rho)


def solar_like_irradiance_spectrum() -> TabulatedSpectrum:
    """Known, spectrally varying irradiance E(lambda) in W m^-2 nm^-1 (case 4a).

    E = pi * B(lambda, 5778 K) * (R_sun / AU)^2 * (1 - 0.7 G(1380, 25)) * (1 - 0.8 G(1870, 35))
    on a 5 nm grid from 250 to 2650 nm. This is a blackbody Sun at 1 AU with two
    synthetic absorption dips; about 1.79 W m^-2 nm^-1 at 500 nm and 0.049 at 2500 nm.
    """
    wl = regular_grid_nm(TABLE_MIN_NM, TABLE_MAX_NM, 5.0)
    e = (
        math.pi
        * planck_spectral_radiance_w_m2_sr_nm(wl, 5778.0)
        * (SUN_RADIUS_M / AU_M) ** 2
        * (1.0 - 0.7 * gaussian(wl, 1380.0, 25.0))
        * (1.0 - 0.8 * gaussian(wl, 1870.0, 35.0))
    )
    return TabulatedSpectrum(wl, e)


def furnace_reflectance_spectrum() -> TabulatedSpectrum:
    """Fast-oscillating wall reflectance for the closed furnace (case 4b).

    rho = 0.45 + 0.30 sin(2 pi lambda / 50 nm) on a 1 nm grid (250-2650 nm),
    range 0.15-0.75. The 50 nm period is shorter than the 60 nm FWHM of the
    furnace bands, so within one band rho swings over its whole range and
    L_e / (1 - rho) cannot be predicted from the band-mean rho: only a
    per-wavelength transport gets the right answer.
    """
    wl = regular_grid_nm(TABLE_MIN_NM, TABLE_MAX_NM, 1.0)
    return TabulatedSpectrum(wl, 0.45 + 0.30 * np.sin(2.0 * np.pi * wl / 50.0))


def furnace_emission_spectrum() -> TabulatedSpectrum:
    """Wall emitted radiance L_e(lambda) in W m^-2 sr^-1 nm^-1 for the closed furnace (case 4b).

    L_e = 0.02 + 0.08 * (lambda / 2500)^2 * (1 + 0.5 cos(2 pi lambda / 700)) on a 5 nm grid
    from 250 to 2650 nm.
    """
    wl = regular_grid_nm(TABLE_MIN_NM, TABLE_MAX_NM, 5.0)
    le = 0.02 + 0.08 * (wl / 2500.0) ** 2 * (1.0 + 0.5 * np.cos(2.0 * np.pi * wl / 700.0))
    return TabulatedSpectrum(wl, le)


def gaussian_srf(centre_nm: float, fwhm_nm: float, step_nm: float = 1.0, half_width_fwhm: float = 2.0) -> TabulatedSpectrum:
    """Tabulated Gaussian SRF (peak 1) on a regular grid, truncated at +/- half_width_fwhm * FWHM.

    The truncation is irrelevant for the comparison because the expected value is
    computed from exactly this tabulated, piecewise-linear function.
    """
    lo = centre_nm - half_width_fwhm * fwhm_nm
    hi = centre_nm + half_width_fwhm * fwhm_nm
    lo = step_nm * math.floor(lo / step_nm)
    hi = step_nm * math.ceil(hi / step_nm)
    wl = regular_grid_nm(lo, hi, step_nm)
    sigma = fwhm_nm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    return TabulatedSpectrum(wl, gaussian(wl, centre_nm, sigma))


@dataclass(frozen=True)
class BandSet:
    names: tuple[str, ...]
    centres_nm: np.ndarray
    fwhm_nm: np.ndarray
    srfs: tuple[TabulatedSpectrum, ...]

    def __len__(self) -> int:
        return len(self.srfs)

    def specfilm_entries(self) -> dict:
        return {name: srf.to_mitsuba() for name, srf in zip(self.names, self.srfs, strict=True)}


def even_bandset(
    n_bands: int, first_centre_nm: float, last_centre_nm: float, fwhm_nm: float | None = None, step_nm: float = 1.0
) -> BandSet:
    """``n_bands`` Gaussian bands with evenly spaced centres; FWHM defaults to the centre spacing.

    Band names are ``band_000``, ``band_001``, ... so alphabetical order equals
    spectral order (see pitfall P8 in RESULT.md).
    """
    centres = np.linspace(first_centre_nm, last_centre_nm, n_bands)
    spacing = (last_centre_nm - first_centre_nm) / max(n_bands - 1, 1)
    fwhm = float(fwhm_nm) if fwhm_nm is not None else spacing
    srfs = tuple(gaussian_srf(float(c), fwhm, step_nm=step_nm) for c in centres)
    names = tuple(f"band_{i:03d}" for i in range(n_bands))
    return BandSet(names, centres, np.full(n_bands, fwhm), srfs)


def tiling_bandset(n_bands: int, step_nm: float = 1.0) -> BandSet:
    """N contiguous Gaussian bands tiling 400-2500 nm: FWHM = centre spacing = 2100/N nm."""
    spacing = 2100.0 / n_bands
    return even_bandset(n_bands, 400.0 + spacing / 2, 2500.0 - spacing / 2, fwhm_nm=spacing, step_nm=step_nm)


def flat_spectrum(value: float) -> TabulatedSpectrum:
    """Spectrally flat table over the full scene-table range."""
    return TabulatedSpectrum(np.array([TABLE_MIN_NM, TABLE_MAX_NM]), np.array([value, value]))


# ---------------------------------------------------------------------------
# Exact quadrature of products of piecewise-linear spectra
# ---------------------------------------------------------------------------

_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(5)


def integrate_product(
    srf: TabulatedSpectrum,
    factors: Sequence[TabulatedSpectrum],
    transform: Callable[[list[np.ndarray]], np.ndarray] | None = None,
    subdivisions: int = 1,
) -> float:
    """integral srf(lambda) * f(lambda) d lambda over the SRF support, in float64.

    By default f is the product of ``factors``. All inputs are piecewise linear, so
    between consecutive knots of the union grid the integrand is a polynomial of
    degree 1 + len(factors); 5-point Gauss-Legendre per interval is exact up to
    degree 9. With ``transform`` (a non-polynomial function of the factor values,
    e.g. L_e / (1 - rho)) use ``subdivisions`` > 1; the error is then far below
    float32 precision for the smooth functions used here.
    """
    knots = [srf.wavelength_nm]
    for f in factors:
        k = f.wavelength_nm
        knots.append(k[(k > srf.min_nm) & (k < srf.max_nm)])
    grid = np.unique(np.concatenate(knots))
    if subdivisions > 1:
        t = np.linspace(0.0, 1.0, subdivisions + 1)[:-1]
        inner = (grid[:-1, None] + t[None, :] * np.diff(grid)[:, None]).ravel()
        grid = np.append(inner, grid[-1])
    a, b = grid[:-1], grid[1:]
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    x = mid[:, None] + half[:, None] * _GL_NODES[None, :]
    vals = [f.evaluate(x) for f in factors]
    f_x = transform(vals) if transform is not None else np.prod(np.stack(vals), axis=0) if vals else np.ones_like(x)
    integrand = srf.evaluate(x) * f_x
    return float(np.sum(half * (integrand @ _GL_WEIGHTS)))


def srf_integral_nm(srf: TabulatedSpectrum) -> float:
    """integral R(lambda) d lambda (trapezoid rule is exact for piecewise-linear R)."""
    return float(np.trapezoid(srf.values, srf.wavelength_nm))


# ---------------------------------------------------------------------------
# Mitsuba scene builders
# ---------------------------------------------------------------------------


def assert_covers(spectrum: TabulatedSpectrum, bands: BandSet, what: str) -> None:
    """Raise ValueError unless ``spectrum``'s table covers the support of every band's response.

    Mitsuba returns 0 outside a table without warning (RESULT.md pitfall P6), so a band that
    runs off a scene table is silently biased low.
    """
    lo = min(srf.min_nm for srf in bands.srfs)
    hi = max(srf.max_nm for srf in bands.srfs)
    if spectrum.min_nm > lo or spectrum.max_nm < hi:
        raise ValueError(
            f"{what}: table covers {spectrum.min_nm:g}-{spectrum.max_nm:g} nm but the band responses "
            f"span {lo:g}-{hi:g} nm; extend the table"
        )


def _scene_spectrum(value: TabulatedSpectrum | dict | float, bands: BandSet, what: str) -> dict | float:
    """Tabulated spectra are coverage-checked and converted; raw dicts/floats pass through
    unchecked (only the pitfall probes use those, deliberately)."""
    if isinstance(value, TabulatedSpectrum):
        assert_covers(value, bands, what)
        return value.to_mitsuba()
    return value


def directional_direction(incidence_deg: float) -> list[float]:
    """Propagation direction of a directional emitter making ``incidence_deg`` with the plate normal +z."""
    incidence_rad = math.radians(incidence_deg)
    return [math.sin(incidence_rad), 0.0, -math.cos(incidence_rad)]


def plate_scene_dict(
    bands: BandSet,
    reflectance: TabulatedSpectrum | dict | float,
    irradiance: TabulatedSpectrum | dict | float,
    incidence_deg: float,
    width_px: int,
    height_px: int,
    sampler_type: str = "independent",
    film_type: str = "specfilm",
    rfilter: str = "box",
    block_size_px: int = BLOCK_SIZE_PX,
) -> dict:
    """Lambertian plate (normal +z, 20 m x 20 m) under a directional emitter, seen by an
    orthographic camera looking straight down that only sees the plate.

    Box reconstruction filter and a fixed integrator block size by default, so the output is
    bit-identical for a given seed regardless of thread count (RESULT.md, Q6)."""
    import mitsuba as mi

    film: dict = {"type": film_type, "width": width_px, "height": height_px, "rfilter": {"type": rfilter}}
    if film_type == "specfilm":
        film["component_format"] = "float32"
        film.update(bands.specfilm_entries())
    else:
        film["pixel_format"] = "rgb"
    return {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": -1, "block_size": block_size_px},
        "sensor": {
            "type": "orthographic",
            "to_world": mi.ScalarTransform4f().look_at(origin=[0, 0, 5], target=[0, 0, 0], up=[0, 1, 0]),
            "sampler": {"type": sampler_type, "sample_count": 1},
            "film": film,
        },
        "plate": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().scale([10.0, 10.0, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": _scene_spectrum(reflectance, bands, "reflectance")},
        },
        "sun": {
            "type": "directional",
            "direction": directional_direction(incidence_deg),
            "irradiance": _scene_spectrum(irradiance, bands, "irradiance"),
        },
    }


def furnace_scene_dict(
    bands: BandSet,
    reflectance: TabulatedSpectrum | dict | float,
    radiance: TabulatedSpectrum | dict | float,
    width_px: int,
    height_px: int,
    sampler_type: str = "independent",
    enclosure: str = "cube",
    block_size_px: int = BLOCK_SIZE_PX,
    max_depth: int = -1,
    rr_depth: int = 5,
) -> dict:
    """Closed enclosure with inward normals whose diffuse walls (reflectance rho) also emit
    radiance L_e; camera at the centre. Closed form for any closed enclosure:
    L = L_e / (1 - rho) everywhere.

    ``enclosure`` is "cube" (Mitsuba's 2 m triangle-mesh cube, the default) or "sphere"
    (Mitsuba's analytic sphere, radius 1 m). In Mitsuba 3.9.1 the analytic sphere is biased
    when it is both emitter and reflector (MIS pdf mismatch for reference points on its own
    surface); see s04b_sphere_emitter_bias.py.
    """
    import mitsuba as mi

    film: dict = {"type": "specfilm", "width": width_px, "height": height_px, "rfilter": {"type": "box"}, "component_format": "float32"}
    film.update(bands.specfilm_entries())
    walls: dict = {
        "type": enclosure,
        "flip_normals": True,
        "bsdf": {"type": "diffuse", "reflectance": _scene_spectrum(reflectance, bands, "reflectance")},
        "emitter": {"type": "area", "radiance": _scene_spectrum(radiance, bands, "radiance")},
    }
    if enclosure == "sphere":
        walls["radius"] = 1.0
    return {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": max_depth, "rr_depth": rr_depth, "block_size": block_size_px},
        "sensor": {
            "type": "perspective",
            "fov": 60.0,
            "to_world": mi.ScalarTransform4f().look_at(origin=[0, 0, 0], target=[0, 0, 1], up=[0, 1, 0]),
            "sampler": {"type": sampler_type, "sample_count": 1},
            "film": film,
        },
        "furnace": walls,
    }


def render_band_images(scene, spp: int, seed: int) -> np.ndarray:
    """Render and return a float64 array (height, width, n_bands)."""
    import mitsuba as mi

    image = mi.render(scene, spp=spp, seed=seed)
    return np.array(image, dtype=np.float64)


def derive_seeds(base_seed: int, n: int) -> list[int]:
    """``n`` well-mixed 32-bit render seeds from one base seed (numpy SeedSequence hashing).

    Consecutive integers are avoided on purpose: Mitsuba's scalar renderer derives per-pixel
    RNG seeds as seed * n_pixels + offset, and hashed seeds keep runs that use different base
    seeds or counts from sharing streams.
    """
    return [int(x) for x in np.random.SeedSequence(base_seed).generate_state(n, dtype=np.uint32)]


def compare_bands(per_seed_band_means: np.ndarray, expected: np.ndarray) -> dict:
    """Mean over seeds, standard error, relative error and z-score per band."""
    mean, se = seed_statistics(per_seed_band_means)
    return {
        "mean": mean,
        "se": se,
        "rel_err": mean / expected - 1.0,
        "rel_se": se / expected,
        "z": (mean - expected) / se,
    }


def effective_dof(per_seed_band_means: np.ndarray, rel_tol: float = 0.05) -> dict:
    """Numerical rank of the across-seed correlation matrix (eigenvalues above rel_tol x the largest).

    Bands whose errors are driven by the same random choices are strongly correlated, so the
    number of independent z-scores is the rank, not the band count.
    """
    corr = np.corrcoef(per_seed_band_means, rowvar=False)
    eig = np.sort(np.linalg.eigvalsh(corr))[::-1]
    return {"eigenvalues_top8": eig[:8].tolist(), "rank": int(np.sum(eig > rel_tol * eig[0]))}


def seed_statistics(per_seed_band_means: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean over independent seeds and its standard error (sample std, ddof=1, / sqrt(K))."""
    k = per_seed_band_means.shape[0]
    mean = per_seed_band_means.mean(axis=0)
    se = per_seed_band_means.std(axis=0, ddof=1) / math.sqrt(k)
    return mean, se


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def environment_info() -> dict:
    import drjit as dr
    import mitsuba as mi

    return {
        "mitsuba_version": mi.__version__,
        "drjit_version": dr.__version__,
        "variant": mi.variant(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "processor": platform.processor(),
    }


def write_json(name: str, payload: dict) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / name
    path.write_text(json.dumps(payload, indent=2, sort_keys=False, default=_json_default) + "\n")
    return path


def write_csv(name: str, header: Sequence[str], rows: Sequence[Sequence[object]]) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / name
    lines = [",".join(header)]
    for row in rows:
        lines.append(",".join(_fmt(v) for v in row))
    path.write_text("\n".join(lines) + "\n")
    return path


def _fmt(v: object) -> str:
    if isinstance(v, float | np.floating):
        return f"{float(v):.9g}"
    return str(v)


def _json_default(o: object) -> object:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.floating | np.integer):
        return o.item()
    raise TypeError(f"not JSON serialisable: {type(o)}")


class Timer:
    def __enter__(self) -> Timer:
        self.start_s = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed_s = time.perf_counter() - self.start_s
