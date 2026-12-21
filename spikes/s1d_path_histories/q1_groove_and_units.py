"""Q1 (independent oracles) and Q2 (units): V-groove radiosity, a leaf sheet and a plate."""

from __future__ import annotations

import math

import numpy as np

import common as C
import scenes as S
import tracer as T

GROOVE_RHO = [(0.05, 0.03), (0.3, 0.6), (0.5, 0.3), (0.9, 0.9)]  # (left, right)
ORACLE_REL_UNC = 5e-4  # S1c's figure for its Richardson-extrapolated radiosity solution


def groove(n_seeds: int = 32, spp: int = 512, max_depth: int = 40) -> dict:
    """Depth 40: the tail is about (0.645 rho)**depth (S1c), below 1e-9 at rho 0.9."""
    import crn  # S1c

    shapes, material, surfaces, camera = S.groove(S.lambert(2))
    scene = S.build(shapes, material, surfaces, 2)
    table = np.array(GROOVE_RHO).T  # (2 symbols, 4 "wavelengths")
    runs = []
    for seed in C.seeds(404, n_seeds):
        t = T.trace(
            scene, camera, np.array([0.0, 0.0, 1.0]), (S.sphere,), spp, max_depth, C.generator(seed)
        )
        runs.append(t.histories.expand(table).reshape(2, camera.rows, camera.cols, -1))
    columns = np.array(runs, np.float64).mean(2)  # (seeds, channel, column, wavelength)
    result = {"n_seeds": n_seeds, "spp": spp, "max_depth": max_depth, "rows_averaged": camera.rows}
    for c, emitter in enumerate(("sun", "constant")):
        oracle = np.stack([crn.groove_radiosity_oracle(*pair, emitter) for pair in GROOVE_RHO], -1)
        mean = columns[:, c].mean(0)
        se_mc = columns[:, c].std(0, ddof=1) / math.sqrt(n_seeds)
        z = (mean - oracle) / np.sqrt(se_mc**2 + (ORACLE_REL_UNC * oracle) ** 2)
        result[emitter] = {
            "rho_left_right": GROOVE_RHO,
            "image_mean_rel_err": mean.mean(0) / oracle.mean(0) - 1,
            "image_mean_rel_se": columns[:, c].mean(1).std(0, ddof=1)
            / math.sqrt(n_seeds)
            / oracle.mean(0),
            "max_abs_column_rel_err": np.abs(mean / oracle - 1).max(0),
            "max_abs_z": float(np.abs(z).max()),
            "z_rms": float(np.sqrt(np.mean(z**2))),
        }
    return result


def leaf_sheet_exact(rho_floor, rho, tau):
    """Sheet (rho, tau) over a floor rho_floor, seen from above, per unit incident flux ratio.

    Infinite parallel planes: R = rho + tau^2 rho_floor / (1 - rho rho_floor). The same expression
    holds for the sun (times cos(zenith)/pi) and for an isotropic sky (radiance 1).
    """
    return rho + tau**2 * rho_floor / (1 - rho * rho_floor)


def leaf_and_plate(n_seeds: int = 16, spp: int = 256, max_depth: int = 40) -> dict:
    sun = T.sun_direction(35.0, 20.0)
    mu = sun[2]
    table = np.array([[0.2, 0.5, 0.6], [0.45, 0.1, 0.5], [0.45, 0.02, 0.49]])  # floor, R, T
    shapes, material, surfaces, camera = S.leaf_sheet()
    scene = S.build(shapes, material, surfaces, 3)
    runs = []
    for seed in C.seeds(505, n_seeds):
        t = T.trace(scene, camera, sun, (S.iso,), spp, max_depth, C.generator(seed))
        runs.append(t.histories.expand(table).mean(1))  # (channel, wavelength)
    runs = np.array(runs, np.float64)
    r = leaf_sheet_exact(*table)
    # sun: below the sheet the floor is lit only through it (the sheet shadows it)
    exact = np.stack([r * mu / math.pi, r])
    se = runs.std(0, ddof=1) / math.sqrt(n_seeds)
    leaf = {
        "exact": exact,
        "history": runs.mean(0),
        "rel_err": runs.mean(0) / exact - 1,
        "z": (runs.mean(0) - exact) / np.maximum(se, 1e-9 * exact),
    }

    # plate: one Lambertian rectangle, the unit definitions of ADR-0001
    shapes = {"plate": shapes["floor"]}
    scene = S.build(shapes, [0], S.lambert(1), 1)
    rho = np.array([[0.4, 0.0]])
    t = T.trace(scene, camera, sun, S.BASES, 4096, 3, C.generator(7))
    value = t.histories.expand(rho).mean(1)[:, 0]
    a = math.atan2(S.SUN[1], S.SUN[0])
    expected = {
        "K_dir = rho cos(zenith)/pi [sr-1]": 0.4 * mu / math.pi,
        "K_sky iso = rho": 0.4,
        "K_sky zenith(1+1.5mu) = 2 rho": 0.8,
        "K_sky sunward(1+sin cos(dphi)) = rho": 0.4,
    }
    plate = {
        "expected": expected,
        "measured": value[:4].tolist(),
        "rel_err": [float(v / e - 1) for v, e in zip(value, expected.values(), strict=False)],
        "zero_reflectance_max": float(np.abs(t.histories.expand(rho)[..., 1]).max()),
        "azimuth_of_sunward_deg": math.degrees(a),
    }
    return {"leaf_sheet": leaf, "plate": plate}


if __name__ == "__main__":
    C.setup()
    C.save("q1_groove", groove())
    C.save("q2_units_and_leaf", leaf_and_plate())
