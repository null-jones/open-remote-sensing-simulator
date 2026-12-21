"""Q5 units: what is the film value? Spectral variant (specfilm) vs the monochrome route, hand-computed case.

Usage: python q5_units.py            (runs ``scalar_spectral`` in this process; the monochrome value is the hand value rho cos(35 deg)/pi)

Plate rho = 0.4 (flat), sun of irradiance 1 W m-2 nm-1 (flat table), 14 bands. Hand values:
  monochrome route, one wavelength:        pixel = rho cos(theta) / pi                        [sr-1: radiance per unit irradiance on a plane normal to the beam]
  specfilm band j (S1, S1b):               film_j = (rho cos(theta) / pi) * integral R_j(l) dl [nm sr-1]
so the band transfer K_j = film_j / integral R_j dl, and an assembled band value is sum_i A_ji K(l_i) with A = integral R_j w K-hat
(``crn.assembly_matrix``), which is film-like (carries the integral of R_j) unless divided by it.
"""

from __future__ import annotations

import math

import numpy as np

import crn
import s1lib


def main() -> None:
    import mitsuba as mi

    mi.set_variant("scalar_spectral")
    mi.set_log_level(mi.LogLevel.Error)
    bs = crn.bandset()
    flat = s1lib.flat_spectrum(1.0)
    d = s1lib.plate_scene_dict(bs, s1lib.flat_spectrum(0.4), flat, crn.SUN_ZENITH_DEG, 8, 8)
    scene = mi.load_dict(d)
    seeds = s1lib.derive_seeds(20270440, 16)
    film = np.array([s1lib.render_band_images(scene, 256, s).mean(axis=(0, 1)) for s in seeds])
    m, se = film.mean(0), film.std(0, ddof=1) / math.sqrt(len(seeds))
    k_hand = 0.4 * crn.COS_SUN_OVER_PI
    r_int = np.array([s1lib.srf_integral_nm(s) for s in bs.srfs])
    rows = [
        {
            "band": j,
            "film": float(m[j]),
            "film_se": float(se[j]),
            "hand_K": k_hand,
            "integral_R_nm": float(r_int[j]),
            "film_over_integralR": float(m[j] / r_int[j]),
            "ratio_to_hand_K": float(m[j] / r_int[j] / k_hand),
        }
        for j in range(len(bs))
    ]
    for r in rows:
        print(r)
    s1lib.write_json("q5_units.json", {"seeds": seeds, "rows": rows, "hand_K_sr-1": k_hand})


if __name__ == "__main__":
    main()
