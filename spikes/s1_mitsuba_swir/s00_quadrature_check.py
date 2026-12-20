"""Evidence for the accuracy of the expected values: exact quadrature versus brute-force trapezoid.

s1lib.integrate_product computes integral R_j * f d lambda with 5-point Gauss-Legendre on the
union of table knots (exact for products of piecewise-linear tables; 16 subdivisions per knot
interval for the furnace's rational integrand L_e / (1 - rho)). This script compares it, for
every band of cases 4a and 4b, with a trapezoid rule on 2e6 (plate) or 4e6 (furnace) points
across the band's response support, and records the largest relative difference.

Output: outputs/00_quadrature_check.json
Run:    uv run --project spikes/s1_mitsuba_swir python spikes/s1_mitsuba_swir/s00_quadrature_check.py
"""

from __future__ import annotations

import sys

import numpy as np

import s04a_lambertian_plate as case4a
import s04b_furnace as case4b
import s1lib


def main(argv: list[str]) -> int:
    rho = s1lib.plate_reflectance_spectrum()
    e = s1lib.solar_like_irradiance_spectrum()
    plate = []
    for srf in case4a.plate_bandset().srfs:
        exact = s1lib.integrate_product(srf, [rho, e])
        x = np.linspace(srf.min_nm, srf.max_nm, 2_000_001)
        brute = np.trapezoid(srf.evaluate(x) * rho.evaluate(x) * e.evaluate(x), x)
        plate.append(exact / brute - 1.0)
    rho_f = s1lib.furnace_reflectance_spectrum()
    le = s1lib.furnace_emission_spectrum()
    furnace = []
    for srf in case4b.furnace_bandset().srfs:
        exact = s1lib.integrate_product(srf, [le, rho_f], transform=lambda v: v[0] / (1.0 - v[1]), subdivisions=16)
        x = np.linspace(srf.min_nm, srf.max_nm, 4_000_001)
        brute = np.trapezoid(srf.evaluate(x) * le.evaluate(x) / (1.0 - rho_f.evaluate(x)), x)
        furnace.append(exact / brute - 1.0)
    payload = {
        "plate_4a": {"trapezoid_points": 2_000_001, "max_abs_rel_diff": float(np.max(np.abs(plate))), "per_band": plate},
        "furnace_4b": {"trapezoid_points": 4_000_001, "max_abs_rel_diff": float(np.max(np.abs(furnace))), "per_band": furnace},
    }
    print({k: v["max_abs_rel_diff"] for k, v in payload.items()})
    s1lib.write_json("00_quadrature_check.json", payload)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
