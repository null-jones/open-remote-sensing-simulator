"""Instrument: optics, spectral response, detector and noise; sensor presets.

Instrument model v0: turns an at-aperture spectral radiance cube into the detector signal a
sensor described by a sensor document would record. Spatial effects (point spread function,
smile, keystone, pushbroom geometry) are not modelled here.

* :func:`band_radiance`: response-weighted mean and band-integrated radiance per band.
* :func:`signal_electrons`: the radiometric equation, radiance to mean electrons.
* :func:`make_prnu_map`, :func:`make_dark_current_map`, :func:`make_offset_map`: fixed-pattern
  maps (PRNU, dark-current non-uniformity, offset non-uniformity).
* :func:`collect_charge`, :func:`add_read_noise`, :func:`add_offset_pattern`,
  :func:`electrons_to_dn`, :func:`detect`: noise, saturation, bias, gain and quantisation.
* :func:`simulate_dn`: radiance cube to digital numbers in one call.
* :func:`analytic_snr`, :func:`snr_for_radiance`: the analytic noise budget and SNR.
* :func:`detector_parameters_from_spec`, :func:`band_set_from_spec`: inputs from a sensor
  document.

Equations, assumptions and what is not modelled: ``docs/physics/instrument.md``. The sensor
document models are in :mod:`orss.instrument.spec`; sensor presets are YAML in
``spec/presets/``.
"""

import importlib
from typing import TYPE_CHECKING, Any

# The sensor-document models in ``orss.instrument.spec`` must import without numpy, SciPy or the
# spectral core (a tested rule of the spec foundation), and importing ``orss.instrument.spec``
# first imports this package. The numerical API is therefore loaded on first use (PEP 562).
if TYPE_CHECKING:
    from orss.instrument.noise import (
        MAX_DRNU_RELATIVE_STD,
        MAX_PRNU_RELATIVE_STD,
        add_offset_pattern,
        add_read_noise,
        collect_charge,
        detect,
        electrons_to_dn,
        make_dark_current_map,
        make_offset_map,
        make_prnu_map,
    )
    from orss.instrument.params import (
        DetectorParameters,
        band_set_from_spec,
        detector_parameters_from_spec,
    )
    from orss.instrument.pipeline import simulate_dn
    from orss.instrument.radiance import BandRadiance, band_radiance, signal_electrons
    from orss.instrument.snr import SnrResult, analytic_snr, snr_for_radiance

_MODULE_OF = {
    "MAX_PRNU_RELATIVE_STD": "orss.instrument.noise",
    "add_read_noise": "orss.instrument.noise",
    "collect_charge": "orss.instrument.noise",
    "detect": "orss.instrument.noise",
    "electrons_to_dn": "orss.instrument.noise",
    "make_dark_current_map": "orss.instrument.noise",
    "make_offset_map": "orss.instrument.noise",
    "add_offset_pattern": "orss.instrument.noise",
    "MAX_DRNU_RELATIVE_STD": "orss.instrument.noise",
    "make_prnu_map": "orss.instrument.noise",
    "DetectorParameters": "orss.instrument.params",
    "band_set_from_spec": "orss.instrument.params",
    "detector_parameters_from_spec": "orss.instrument.params",
    "simulate_dn": "orss.instrument.pipeline",
    "BandRadiance": "orss.instrument.radiance",
    "band_radiance": "orss.instrument.radiance",
    "signal_electrons": "orss.instrument.radiance",
    "SnrResult": "orss.instrument.snr",
    "analytic_snr": "orss.instrument.snr",
    "snr_for_radiance": "orss.instrument.snr",
}

__all__ = [
    "MAX_DRNU_RELATIVE_STD",
    "MAX_PRNU_RELATIVE_STD",
    "BandRadiance",
    "DetectorParameters",
    "SnrResult",
    "add_offset_pattern",
    "add_read_noise",
    "analytic_snr",
    "band_radiance",
    "band_set_from_spec",
    "collect_charge",
    "detect",
    "detector_parameters_from_spec",
    "electrons_to_dn",
    "make_dark_current_map",
    "make_offset_map",
    "make_prnu_map",
    "signal_electrons",
    "simulate_dn",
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
    return sorted(__all__)
