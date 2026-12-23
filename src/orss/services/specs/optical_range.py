"""The longest wavelength ORSS simulates, and the refusal of runs that need more (WP-6.0b).

Beyond about 2600 nm the heat radiation of the scene itself matters. It is not simulated yet
(ADR-0007), so an image there would hold reflected sunlight only: at 10.9 um about 2000 times
too dark. A band counts by its response, not its centre: it reaches as far as its full support
(down to 2^-9 of the peak), which is also what a derived spectral grid covers.
"""

from orss.instrument.spec.models import (
    FULL_SUPPORT_LOG2,
    RegularBands,
    ResolvedBand,
    SensorSpec,
)
from orss.services.specs.run import RunSpec
from orss.specs.codes import IssueCode
from orss.specs.issues import MAX_ISSUES, Issue, json_pointer

__all__ = [
    "MAX_SIMULATED_WAVELENGTH_NM",
    "beyond_simulated_range",
    "grid_beyond_range",
    "thermal_issues",
]

MAX_SIMULATED_WAVELENGTH_NM = 2600.0
"""Longest simulated wavelength, nm: the limit of the atmosphere's formulas as well
(:data:`orss.atmosphere.analytic.MAX_WAVELENGTH_NM`)."""
_ROUNDING_NM = 1e-6

_REASON = "the scene's own heat radiation (thermal emission) is not simulated yet"


def beyond_simulated_range(wavelength_nm: float) -> bool:
    """Whether a band or grid that ends at ``wavelength_nm`` ends too far, but for rounding."""
    return wavelength_nm > MAX_SIMULATED_WAVELENGTH_NM + _ROUNDING_NM


def grid_beyond_range(stop_nm: float) -> Issue:
    """The error for a spectral grid that ends at ``stop_nm``, beyond the limit."""
    return Issue(
        "run",
        "/spectral_grid/stop_nm",
        IssueCode.THERMAL_NOT_SIMULATED,
        f"the spectral grid ends at {stop_nm:.10g} nm, but ORSS simulates wavelengths up to "
        f"{MAX_SIMULATED_WAVELENGTH_NM:g} nm: beyond that {_REASON}; end the grid at "
        f"{MAX_SIMULATED_WAVELENGTH_NM:g} nm or below, or omit spectral_grid to derive it from "
        "the sensor",
        stop_nm,
    )


def thermal_issues(run: RunSpec, sensor: SensorSpec) -> list[Issue]:
    """An error for each band, and for the run's own grid, that reaches beyond the limit."""
    first: dict[tuple[str | int, ...], ResolvedBand] = {}
    for band in sensor.band_table():
        if len(first) > MAX_ISSUES:
            break  # more than can be shown; the caller's cap says so
        if beyond_simulated_range(band.support_nm(FULL_SUPPORT_LOG2)[1]):
            first.setdefault(band.path, band)
    generated = isinstance(sensor.bands, RegularBands)
    remedy = "lower stop_nm (or fwhm_nm)" if generated else "remove the band"
    issues = [
        Issue(
            "sensor",
            json_pointer(path),
            IssueCode.THERMAL_NOT_SIMULATED,
            f"{'the generated band' if generated else 'band'} {band.id!r} (centre "
            f"{band.center_nm:.10g} nm, FWHM {band.fwhm_nm:.10g} nm) responds up to "
            f"{band.support_nm(FULL_SUPPORT_LOG2)[1]:.1f} nm (response down to "
            f"2^-{FULL_SUPPORT_LOG2:g}), but ORSS simulates wavelengths up to "
            f"{MAX_SIMULATED_WAVELENGTH_NM:g} nm: beyond that {_REASON}; {remedy} so that every "
            f"response ends by {MAX_SIMULATED_WAVELENGTH_NM:g} nm",
            band.id,
        )
        for path, band in first.items()
    ]
    if run.spectral_grid is not None and beyond_simulated_range(run.spectral_grid.stop_nm):
        issues.append(grid_beyond_range(run.spectral_grid.stop_nm))
    return issues
