"""Instrument: optics, spectral response, detector and noise; sensor presets.

Instrument model v0: turns an at-aperture spectral radiance cube into the detector signal a
sensor described by a sensor document would record. Spatial effects (point spread function,
smile, keystone, pushbroom geometry) are not modelled here.

* :func:`band_radiance`: response-weighted mean and band-integrated radiance per band.
* :func:`band_photon_radiance`, :func:`band_responsivity_electrons`, :func:`signal_electrons`:
  the radiometric equation as photon-weighted band integration times per-band responsivity.
* :func:`make_prnu_map`, :func:`make_dark_current_map`, :func:`make_offset_map` and the lazy
  :class:`FixedPatternMap` (:func:`prnu_pattern` and others): fixed-pattern maps that can be
  generated whole or block by block.
* :func:`collect_charge`, :func:`add_read_noise`, :func:`add_offset_pattern`,
  :func:`electrons_to_dn`, :func:`detect`, :func:`detect_block`: noise, saturation, bias, gain
  and quantisation, with a validity mask for no-data pixels.
* :func:`simulate_dn`, :func:`simulate_dn_block`: radiance cube (or a tile of it) to digital
  numbers, streamed in row blocks; bit-identical at any block size.
* :func:`simulate_ratio_dn`: noise and digital numbers from a published signal-to-noise ratio,
  for a sensor without optics.
* :func:`calibration`, :func:`radiance_from_dn`: digital numbers back to radiance.
* :func:`analytic_snr`, :func:`snr_for_radiance`: the analytic noise budget and SNR.
* :func:`detector_parameters_from_spec`, :func:`band_set_from_spec`: inputs from a sensor
  document.

Random streams (one per detector row and column group, derived from the seed):
:mod:`orss.instrument.streams`.
Equations, assumptions and what is not modelled: ``docs/science/physics/instrument.md``. The sensor
document models are in :mod:`orss.instrument.spec`; sensor presets are YAML in
``spec/presets/``.
"""

import importlib
from typing import TYPE_CHECKING, Any

# The sensor-document models in ``orss.instrument.spec`` must import without numpy, SciPy or the
# spectral core (a tested rule of the spec foundation), and importing ``orss.instrument.spec``
# first imports this package. The numerical API is therefore loaded on first use (PEP 562).
if TYPE_CHECKING:
    from orss.instrument.calibrated import Calibration, calibration, radiance_from_dn
    from orss.instrument.edge import (
        EdgeMtf,
        measure_edge_mtf,
    )
    from orss.instrument.noise import (
        MAX_DRNU_RELATIVE_STD,
        MAX_PRNU_RELATIVE_STD,
        NO_DATA_DN,
        DnResult,
        FixedPatternMap,
        add_offset_pattern,
        add_read_noise,
        collect_charge,
        dark_current_pattern,
        detect,
        detect_block,
        electrons_to_dn,
        make_dark_current_map,
        make_offset_map,
        make_prnu_map,
        offset_pattern,
        prnu_pattern,
    )
    from orss.instrument.params import (
        DetectorParameters,
        band_set_from_spec,
        default_bias_dn,
        default_gain_electrons_per_dn,
        detector_parameters_from_spec,
        max_dn_for_bit_depth,
    )
    from orss.instrument.pattern import detector_pattern, pattern_record
    from orss.instrument.pipeline import (
        simulate_dn,
        simulate_dn_block,
    )
    from orss.instrument.psf import (
        MAX_KERNEL_HALF_WIDTH_PX,
        PIXEL_MTF_AT_NYQUIST,
        BlurModel,
        apply_blur,
        blur_kernel,
        blur_kernels,
        diffraction_cutoff_cyc_px,
        diffraction_mtf,
        gaussian_mtf,
        gaussian_sigma_for_mtf_px,
        kernel_mtf_error,
        pixel_mtf,
        smear_mtf,
    )
    from orss.instrument.radiance import (
        BandRadiance,
        band_photon_radiance,
        band_radiance,
        band_responsivity_electrons,
        photon_band_weights,
        signal_electrons,
    )
    from orss.instrument.ratio import (
        RatioNoise,
        ratio_noise_from_spec,
        simulate_ratio_dn,
    )
    from orss.instrument.sensor_blur import (
        BlurStatementError,
        SensorBlur,
        block_mean,
        block_repeat,
        blur_from_sensor,
    )
    from orss.instrument.snr import (
        SnrResult,
        analytic_snr,
        snr_for_radiance,
    )
    from orss.instrument.streams import (
        SeedLike,
        as_seed_sequence,
        row_generator,
    )

_MODULE_OF = {
    "DnResult": "orss.instrument.noise",
    "EdgeMtf": "orss.instrument.edge",
    "measure_edge_mtf": "orss.instrument.edge",
    "FixedPatternMap": "orss.instrument.noise",
    "MAX_DRNU_RELATIVE_STD": "orss.instrument.noise",
    "MAX_PRNU_RELATIVE_STD": "orss.instrument.noise",
    "NO_DATA_DN": "orss.instrument.noise",
    "add_offset_pattern": "orss.instrument.noise",
    "add_read_noise": "orss.instrument.noise",
    "collect_charge": "orss.instrument.noise",
    "dark_current_pattern": "orss.instrument.noise",
    "detect": "orss.instrument.noise",
    "detect_block": "orss.instrument.noise",
    "electrons_to_dn": "orss.instrument.noise",
    "make_dark_current_map": "orss.instrument.noise",
    "make_offset_map": "orss.instrument.noise",
    "make_prnu_map": "orss.instrument.noise",
    "offset_pattern": "orss.instrument.noise",
    "prnu_pattern": "orss.instrument.noise",
    "detector_pattern": "orss.instrument.pattern",
    "pattern_record": "orss.instrument.pattern",
    "DetectorParameters": "orss.instrument.params",
    "band_set_from_spec": "orss.instrument.params",
    "default_bias_dn": "orss.instrument.params",
    "default_gain_electrons_per_dn": "orss.instrument.params",
    "detector_parameters_from_spec": "orss.instrument.params",
    "max_dn_for_bit_depth": "orss.instrument.params",
    "simulate_dn": "orss.instrument.pipeline",
    "simulate_dn_block": "orss.instrument.pipeline",
    "Calibration": "orss.instrument.calibrated",
    "RatioNoise": "orss.instrument.ratio",
    "ratio_noise_from_spec": "orss.instrument.ratio",
    "simulate_ratio_dn": "orss.instrument.ratio",
    "calibration": "orss.instrument.calibrated",
    "radiance_from_dn": "orss.instrument.calibrated",
    "BandRadiance": "orss.instrument.radiance",
    "band_photon_radiance": "orss.instrument.radiance",
    "band_radiance": "orss.instrument.radiance",
    "band_responsivity_electrons": "orss.instrument.radiance",
    "photon_band_weights": "orss.instrument.radiance",
    "signal_electrons": "orss.instrument.radiance",
    "SnrResult": "orss.instrument.snr",
    "SensorBlur": "orss.instrument.sensor_blur",
    "BlurStatementError": "orss.instrument.sensor_blur",
    "block_mean": "orss.instrument.sensor_blur",
    "block_repeat": "orss.instrument.sensor_blur",
    "blur_from_sensor": "orss.instrument.sensor_blur",
    "MAX_KERNEL_HALF_WIDTH_PX": "orss.instrument.psf",
    "PIXEL_MTF_AT_NYQUIST": "orss.instrument.psf",
    "BlurModel": "orss.instrument.psf",
    "apply_blur": "orss.instrument.psf",
    "blur_kernel": "orss.instrument.psf",
    "blur_kernels": "orss.instrument.psf",
    "diffraction_cutoff_cyc_px": "orss.instrument.psf",
    "diffraction_mtf": "orss.instrument.psf",
    "gaussian_mtf": "orss.instrument.psf",
    "gaussian_sigma_for_mtf_px": "orss.instrument.psf",
    "kernel_mtf_error": "orss.instrument.psf",
    "pixel_mtf": "orss.instrument.psf",
    "smear_mtf": "orss.instrument.psf",
    "analytic_snr": "orss.instrument.snr",
    "snr_for_radiance": "orss.instrument.snr",
    "SeedLike": "orss.instrument.streams",
    "as_seed_sequence": "orss.instrument.streams",
    "row_generator": "orss.instrument.streams",
}

__all__ = [
    "MAX_DRNU_RELATIVE_STD",
    "MAX_KERNEL_HALF_WIDTH_PX",
    "MAX_PRNU_RELATIVE_STD",
    "NO_DATA_DN",
    "PIXEL_MTF_AT_NYQUIST",
    "BandRadiance",
    "BlurModel",
    "BlurStatementError",
    "Calibration",
    "DetectorParameters",
    "DnResult",
    "EdgeMtf",
    "FixedPatternMap",
    "RatioNoise",
    "SeedLike",
    "SensorBlur",
    "SnrResult",
    "add_offset_pattern",
    "add_read_noise",
    "analytic_snr",
    "apply_blur",
    "as_seed_sequence",
    "band_photon_radiance",
    "band_radiance",
    "band_responsivity_electrons",
    "band_set_from_spec",
    "block_mean",
    "block_repeat",
    "blur_from_sensor",
    "blur_kernel",
    "blur_kernels",
    "calibration",
    "collect_charge",
    "dark_current_pattern",
    "default_bias_dn",
    "default_gain_electrons_per_dn",
    "detect",
    "detect_block",
    "detector_parameters_from_spec",
    "detector_pattern",
    "diffraction_cutoff_cyc_px",
    "diffraction_mtf",
    "electrons_to_dn",
    "gaussian_mtf",
    "gaussian_sigma_for_mtf_px",
    "kernel_mtf_error",
    "make_dark_current_map",
    "make_offset_map",
    "make_prnu_map",
    "max_dn_for_bit_depth",
    "measure_edge_mtf",
    "offset_pattern",
    "pattern_record",
    "photon_band_weights",
    "pixel_mtf",
    "prnu_pattern",
    "radiance_from_dn",
    "ratio_noise_from_spec",
    "row_generator",
    "signal_electrons",
    "simulate_dn",
    "simulate_dn_block",
    "simulate_ratio_dn",
    "smear_mtf",
    "snr_for_radiance",
]


def __getattr__(name: str) -> Any:
    module = _MODULE_OF.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
