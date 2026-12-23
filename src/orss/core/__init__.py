"""Spectral core: wavelength grids, spectra, resampling, spectral responses and radiometry.

Every other ORSS subpackage builds on these types and conventions:

* wavelengths are float64 nanometres, strictly increasing and finite
  (:class:`SpectralGrid`);
* spectral radiance is W m^-2 sr^-1 nm^-1, irradiance W m^-2 nm^-1, and fractions are
  0-1 (:class:`Quantity`);
* NaN marks a missing spectral value and never becomes a number silently;
* nothing is resampled implicitly: :func:`interpolate` (point values) and :func:`rebin`
  (bin averages) are explicit, and out-of-range targets give NaN, never extrapolation;
* :class:`Spectrum` is for spectra and small stacks; image cubes stay plain arrays and use
  :func:`interpolate_array`, :func:`rebin_array` and :meth:`BandSet.apply`;
* band integration refuses, rather than silently mis-computes, bands that the grid does not
  resolve or that a grid end cuts off.

The equations, quadrature rule, NaN rules and references are in
``docs/science/physics/spectral.md``.
"""

from orss.core.grid import SpectralGrid
from orss.core.radiometry import (
    photon_radiance_to_radiance,
    planck_spectral_radiance,
    radiance_to_photon_radiance,
)
from orss.core.resample import interpolate, interpolate_array, rebin, rebin_array
from orss.core.response import (
    DEFAULT_MIN_COVERAGE,
    DEFAULT_TRUNCATION_SIGMA,
    FWHM_PER_SIGMA,
    BandSet,
    GaussianResponse,
    Quadrature,
    SpectralResponse,
    SuperGaussianResponse,
    TabulatedResponse,
)
from orss.core.spectrum import Quantity, Spectrum, integrate
from orss.core.units import (
    density_per_cm1_to_per_nm,
    density_per_um_to_per_nm,
    nm_to_um,
    nm_to_wavenumber_cm1,
    spectrum_from_um,
    spectrum_from_wavenumber_cm1,
    um_to_nm,
    wavenumber_cm1_to_nm,
)

__all__ = [
    "DEFAULT_MIN_COVERAGE",
    "DEFAULT_TRUNCATION_SIGMA",
    "FWHM_PER_SIGMA",
    "BandSet",
    "GaussianResponse",
    "Quadrature",
    "Quantity",
    "SpectralGrid",
    "SpectralResponse",
    "Spectrum",
    "SuperGaussianResponse",
    "TabulatedResponse",
    "density_per_cm1_to_per_nm",
    "density_per_um_to_per_nm",
    "integrate",
    "interpolate",
    "interpolate_array",
    "nm_to_um",
    "nm_to_wavenumber_cm1",
    "photon_radiance_to_radiance",
    "planck_spectral_radiance",
    "radiance_to_photon_radiance",
    "rebin",
    "rebin_array",
    "spectrum_from_um",
    "spectrum_from_wavenumber_cm1",
    "um_to_nm",
    "wavenumber_cm1_to_nm",
]
