"""Regenerate ``references.json``: brute-force reference values for the analytic backend tests.

The default test run asserts the implementation against these stored numbers, so that it does
not run ``scipy.integrate.quad`` nested three deep (3 to 7 s per case). The oracles are in
``oracles.py`` (independent of ``orss``). Run from the repository root::

    mise exec -- uv run python tests/atmosphere/reference/make_references.py

and commit the changed ``references.json``. The slow test
``test_stored_references_still_match_a_fresh_run`` runs the same code and compares.

Integration tolerances (recorded in the data file too): the spherical albedo uses ``quad`` with
``epsrel = 2e-8`` at every level (azimuth, inner cosine, outer cosine), ``epsabs = 0``,
``limit = 300``, with the cosine axes split at 1e-6, 1e-4, 1e-2, 0.1, 0.5, 1 and at the
backscatter peak ``mu_d = mu_u``; the diffuse upward transmittance uses ``epsrel`` 1e-12
(optical depth), 1e-10 (azimuth) and 1e-9 (cosine) with the same splits and limit.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
DATA = HERE / "references.json"

# (asymmetry g, optical depth tau): the default-run albedo cases (one negative g, one positive).
ALBEDO_CASES = [(-0.99, 0.5), (0.9, 0.1)]
# (tau_rayleigh, tau_aerosol, aerosol single-scattering albedo, g, view zenith in degrees)
TRANSMITTANCE_CASES = [(0.05, 0.2, 0.9, 0.7, 45.0)]
ALBEDO_EPSREL = 2e-8
TRANSMITTANCE_EPSRELS = {"depth": 1e-12, "azimuth": 1e-10, "cosine": 1e-9}


def _oracles() -> Any:
    spec = importlib.util.spec_from_file_location(
        "atmosphere_reference_oracles", HERE / "oracles.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compute() -> dict[str, Any]:
    """Run the brute-force oracles for every stored case."""
    oracles = _oracles()
    return {
        "description": "Brute-force reference values; regenerate with make_references.py",
        "integration": {
            "albedo": {"epsrel": ALBEDO_EPSREL, "epsabs": 0.0, "quad_limit": 300},
            "diffuse_upward_transmittance": {
                "epsrel": TRANSMITTANCE_EPSRELS,
                "epsabs": 0.0,
                "quad_limit": 300,
            },
        },
        "albedo": [
            {
                "g": g,
                "tau": tau,
                "kind": "hg",
                "value": oracles.brute_force_albedo(tau, g, "hg", ALBEDO_EPSREL),
            }
            for g, tau in ALBEDO_CASES
        ],
        "diffuse_upward_transmittance": [
            {
                "tau_rayleigh": tau_r,
                "tau_aerosol": tau_a,
                "aerosol_single_scattering_albedo": omega,
                "g": g,
                "view_zenith_deg": zenith,
                "value": oracles.brute_force_upward_transmittance(tau_r, tau_a, omega, g, zenith),
            }
            for tau_r, tau_a, omega, g, zenith in TRANSMITTANCE_CASES
        ],
    }


def main() -> None:
    DATA.write_text(json.dumps(compute(), indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(f"wrote {DATA}\n")


if __name__ == "__main__":
    main()
