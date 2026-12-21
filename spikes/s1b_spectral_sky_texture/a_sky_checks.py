"""A1-A4: spectral sky mechanisms against closed forms (spike S1b).

Usage:
    uv run --project spikes/s1b_spectral_sky_texture python spikes/s1b_spectral_sky_texture/a_sky_checks.py \
        MECHANISM VARIANT [N_SEEDS] [SPP] [--cases A1,A2_sep,...]

MECHANISM: constant | pyemitter | directional | dome
VARIANT:   scalar_spectral | metal_ad_spectral

Scene: Lambertian plate (rho = S1's plate reflectance, normal +z, or tilted for A2_azimuth) seen
by a nadir orthographic camera (16 x 16 px). The camera sees a 2 m x 2 m region for open cases and
a 1 cm x 1 cm region at the bottom of the well for well cases. ``path`` integrator, independent
sampler, box filter. Bands: 14 Gaussian SRFs, FWHM 20 nm, centres 420..2480 nm.

Expected film value (S1: film_j = integral R_j L d lambda) for reflected radiance L_r = rho E / pi:

    film_j = (1/pi) integral R_j(l) rho(l) E(l) dl

with E = E_sky + E_sun:
- open plate, sky L0 (1 + a mu):           E_sky = pi L0 (1 + 2a/3)
- black well, visible cone theta < alpha:  E_sky = 2 pi L0 [(1 - mu0^2)/2 + a (1 - mu0^3)/3], mu0 = cos(alpha)
- sun (directional, irradiance E_s normal to the beam, zenith theta_s): E_sun = E_s cos(theta_s) if visible
- tilted plate under the azimuthal sky:     E_sky = sum_knots W_knot L_knot(l)  (sky.knot_weights_tilted_plate)
Every factor is piecewise linear in wavelength, so the integrals are exact (s1lib.integrate_product).

For the discretised mechanisms a second, "discretised" oracle gives what the mechanism should
produce if it is implemented correctly:
- directional quadrature: E = sum_i visible_i * mu_i * w_i * L(mu_i)
- dome: E = sum_p PSA_p * L(mu_mid,p)   (exact projected solid angle of every flat patch)
"""

from __future__ import annotations

import argparse
import math
import resource
import sys
import time
from dataclasses import dataclass

import numpy as np

import s1lib
import sky as S

WELL_RADIUS_M = 1.0
WELL_DEPTH_M = 1.0  # cone half angle alpha = atan(r / h) = 45 deg
WELL_ALPHA_DEG = math.degrees(math.atan2(WELL_RADIUS_M, WELL_DEPTH_M))
TILT_DEG = 40.0
DOME_RADIUS_M = 1000.0


@dataclass(frozen=True)
class Case:
    name: str
    sky_kind: str  # uniform | separable | non_separable | azimuthal
    geometry: str  # open | well | tilted
    sun_zenith_deg: float | None  # None: no sun
    sun_visible: bool = True


CASES = {
    c.name: c
    for c in [
        Case("A1", "uniform", "open", None),
        Case("A2_sep", "separable", "open", None),
        Case("A2_nonsep", "non_separable", "open", None),
        Case("A2_azimuth", "azimuthal", "tilted", None),
        Case("A3_uniform", "uniform", "well", None),
        Case("A3", "non_separable", "well", None),
        Case("A4_open", "non_separable", "open", 35.0),
        Case("A4_lit", "non_separable", "well", 30.0, True),
        Case("A4_shadow", "non_separable", "well", 60.0, False),
        Case("A4_open_uniform", "uniform", "open", 35.0),
        Case("A4_shadow_uniform", "uniform", "well", 60.0, False),
    ]
}

SUPPORTED = {
    "constant": [n for n, c in CASES.items() if c.sky_kind == "uniform"],
    "pyemitter": list(CASES),
    "directional": [n for n, c in CASES.items() if c.sky_kind != "azimuthal"],
    # The dome is checked unoccluded only (clipping flat patches by the well's cone has no simple
    # oracle). A4_open is included on purpose: the dome occludes the directional sun.
    "dome": ["A1", "A2_sep", "A2_nonsep", "A4_open", "A4_open_uniform"],
}

# Discretisation of the mechanisms
PY_N_MU, PY_N_PHI = 9, 4  # L is linear in mu: exact
QUAD_N_MU, QUAD_N_PHI = 4, 8
DOME_N_RINGS, DOME_N_SECTORS = 8, 16


def bands() -> s1lib.BandSet:
    return s1lib.even_bandset(14, 420.0, 2480.0, fwhm_nm=20.0)


def black() -> dict:
    """Black Lambertian BSDF. An all-zero `regular` spectrum is rejected by Mitsuba
    ("ContinuousDistribution: no probability mass found!"), so use `uniform` 0, which is
    0 at every wavelength (S1 pitfall P4: uniform is safe)."""
    return {"type": "diffuse", "reflectance": {"type": "uniform", "value": 0.0}}


def sky_tables(case: Case) -> tuple[s1lib.TabulatedSpectrum, s1lib.TabulatedSpectrum]:
    kind = "non_separable" if case.sky_kind == "azimuthal" else case.sky_kind
    return S.sky_base_radiance_spectrum(), S.sky_anisotropy_spectrum(kind)


def radiance_at_mu(l0: s1lib.TabulatedSpectrum, a: s1lib.TabulatedSpectrum, mu: float, scale: float = 1.0) -> s1lib.TabulatedSpectrum:
    return s1lib.TabulatedSpectrum(l0.wavelength_nm, scale * l0.values * (1.0 + a.values * mu))


def plate_normal(case: Case) -> np.ndarray:
    if case.geometry == "tilted":
        t = math.radians(TILT_DEG)
        return np.array([math.sin(t), 0.0, math.cos(t)])
    return np.array([0.0, 0.0, 1.0])


def build_scene_dict(mechanism: str, case: Case, bs: s1lib.BandSet, width_px: int) -> tuple[dict, dict]:
    """Return (scene dict, info). ``info`` carries what the discretised oracle needs."""
    import mitsuba as mi

    rho = s1lib.plate_reflectance_spectrum()
    l0, a = sky_tables(case)
    for spec, what in ((rho, "reflectance"), (l0, "L0"), (a, "a"), (s1lib.solar_like_irradiance_spectrum(), "sun")):
        s1lib.assert_covers(spec, bs, what)  # Mitsuba returns 0 beyond a table (S1 P6)
    view_half_m = 0.005 if case.geometry == "well" else 1.0
    film = {"type": "specfilm", "width": width_px, "height": width_px, "rfilter": {"type": "box"}, "component_format": "float32"}
    film.update(bs.specfilm_entries())
    n = plate_normal(case)
    plate_to_world = mi.ScalarTransform4f().scale([10.0, 10.0, 1.0])
    if case.geometry == "tilted":
        plate_to_world = mi.ScalarTransform4f().rotate([0.0, 1.0, 0.0], TILT_DEG) @ plate_to_world
    d: dict = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": -1, "block_size": s1lib.BLOCK_SIZE_PX},
        "sensor": {
            "type": "orthographic",
            "to_world": mi.ScalarTransform4f().look_at(origin=(5.0 * n).tolist(), target=[0, 0, 0], up=[0, 1, 0])
            @ mi.ScalarTransform4f().scale([view_half_m, view_half_m, 1.0]),
            "sampler": {"type": "independent", "sample_count": 1},
            "film": film,
        },
        "plate": {"type": "rectangle", "to_world": plate_to_world, "bsdf": {"type": "diffuse", "reflectance": rho.to_mitsuba()}},
    }
    if case.geometry == "well":
        d["well"] = {"type": "cylinder", "p0": [0, 0, 0], "p1": [0, 0, WELL_DEPTH_M], "radius": WELL_RADIUS_M, "bsdf": black()}
    if case.sun_zenith_deg is not None:
        d["sun"] = {
            "type": "directional",
            "direction": s1lib.directional_direction(case.sun_zenith_deg),
            "irradiance": s1lib.solar_like_irradiance_spectrum().to_mitsuba(),
        }
    info: dict = {}
    if mechanism == "constant":
        if case.sky_kind != "uniform":
            raise ValueError("constant emitter is uniform over direction")
        d["sky"] = {"type": "constant", "radiance": l0.to_mitsuba()}
    elif mechanism == "pyemitter":
        sky_tab = S.azimuthal_sky(l0, a) if case.sky_kind == "azimuthal" else S.TabulatedSky.from_separable_model(l0, a, PY_N_MU, PY_N_PHI)
        d["sky"] = S.install_sky(case.name, sky_tab)
        info["sky_table"] = sky_tab
    elif mechanism == "directional":
        nodes = S.sky_quadrature(QUAD_N_MU, QUAD_N_PHI)
        proxy = lambda mu: float(np.sum(l0.values * (1.0 + a.values * mu)))  # noqa: E731
        d.update(S.quadrature_emitters(nodes, lambda mu, w: radiance_at_mu(l0, a, mu, w).to_mitsuba(), proxy))
        info["nodes"] = nodes
        if "sun" in d:
            # Emitter selection weights must be in the same units for every emitter. With the
            # default weight 1 the sun is picked ~0.1% of the time next to the 32 power-weighted
            # sky nodes: unbiased, but the variance explodes (first run: 12% error at 4 seeds).
            sun_e = s1lib.solar_like_irradiance_spectrum().values
            d["sun"]["sampling_weight"] = float(np.sum(sun_e) * math.cos(math.radians(case.sun_zenith_deg)))
    elif mechanism == "dome":
        patches = S.dome_patches(DOME_N_RINGS, DOME_N_SECTORS, DOME_RADIUS_M)
        d.update(S.dome_meshes(patches, lambda mu: radiance_at_mu(l0, a, mu).to_mitsuba(), black()))
        info["patches"] = patches
    else:
        raise ValueError(f"unknown mechanism {mechanism!r}")
    return d, info


def expected(mechanism: str, case: Case, bs: s1lib.BandSet, info: dict) -> tuple[np.ndarray, np.ndarray]:
    """(continuous oracle, discretised oracle) per band, film units W m^-2 sr^-1."""
    rho = s1lib.plate_reflectance_spectrum()
    l0, a = sky_tables(case)
    sun = s1lib.solar_like_irradiance_spectrum()
    cont = np.zeros(len(bs))
    disc = np.zeros(len(bs))
    alpha = WELL_ALPHA_DEG if case.geometry == "well" else 90.0
    mu0 = math.cos(math.radians(alpha)) if case.geometry == "well" else 0.0
    for j, srf in enumerate(bs.srfs):
        sun_term = 0.0
        if case.sun_zenith_deg is not None and case.sun_visible:
            sun_term = math.cos(math.radians(case.sun_zenith_deg)) * s1lib.integrate_product(srf, [rho, sun]) / math.pi
        i_rl0 = s1lib.integrate_product(srf, [rho, l0])  # integral R rho L0
        i_rl0a = s1lib.integrate_product(srf, [rho, l0, a])  # integral R rho L0 a
        if case.sky_kind == "azimuthal":
            sky_tab = info.get("sky_table") or S.azimuthal_sky(l0, a)
            w = S.knot_weights_tilted_plate(sky_tab, plate_normal(case))
            sky_term = 0.0
            for i in range(w.shape[0]):
                for k in range(w.shape[1]):
                    knot = s1lib.TabulatedSpectrum(sky_tab.wavelength_nm, sky_tab.radiance[i, k])
                    sky_term += w[i, k] * s1lib.integrate_product(srf, [rho, knot])
            sky_term /= math.pi
        else:
            # (1/pi) * integral R rho * 2 pi L0 [(1 - mu0^2)/2 + a (1 - mu0^3)/3]
            sky_term = 2.0 * ((1.0 - mu0**2) / 2.0 * i_rl0 + (1.0 - mu0**3) / 3.0 * i_rl0a)
        cont[j] = sky_term + sun_term
        if mechanism == "directional":
            s_disc = 0.0
            for nd in info["nodes"]:
                if case.geometry == "well" and nd.mu <= mu0:
                    continue
                s_disc += nd.mu * nd.solid_angle_weight_sr * (i_rl0 + nd.mu * i_rl0a)
            disc[j] = s_disc / math.pi + sun_term
        elif mechanism == "dome":
            # the dome blocks the directional sun: the discretised oracle is sky-only
            disc[j] = sum(p.projected_solid_angle_sr * (i_rl0 + p.mu_mid * i_rl0a) for p in info["patches"]) / math.pi
        else:
            disc[j] = cont[j]
    return cont, disc


BASE_SEED = 20261220  # numpy SeedSequence base; render seeds = s1lib.derive_seeds(BASE_SEED + seed_offset, n_seeds)


def run(mechanism: str, variant: str, n_seeds: int, spp: int, case_names: list[str], width_px: int = 16, seed_offset: int = 0) -> dict:
    import drjit as dr
    import mitsuba as mi

    mi.set_variant(variant)
    if variant.startswith("metal") and mechanism == "pyemitter":
        # A Python emitter inside the symbolic path loop did not finish compiling on Metal in
        # > 5 min (a0_probes.py); wavefront (evaluated) loops work.
        dr.set_flag(dr.JitFlag.SymbolicLoops, False)
    if mechanism == "pyemitter":
        S.register_tabulated_sky_emitter()
    bs = bands()
    results = {}
    for name in case_names:
        case = CASES[name]
        t0 = time.perf_counter()
        scene_dict, info = build_scene_dict(mechanism, case, bs, width_px)
        scene = mi.load_dict(scene_dict)
        build_s = time.perf_counter() - t0
        cont, disc = expected(mechanism, case, bs, info)
        if variant.startswith("metal"):
            mi.render(scene, spp=4, seed=s1lib.derive_seeds(BASE_SEED + 999_999, 1)[0])  # warm-up / kernel compilation
        per_seed = []
        cpu0 = resource.getrusage(resource.RUSAGE_SELF)
        t1 = time.perf_counter()
        for seed in s1lib.derive_seeds(BASE_SEED + seed_offset, n_seeds):
            img = s1lib.render_band_images(scene, spp, seed)
            per_seed.append(img.reshape(-1, len(bs)).mean(axis=0))
        render_s = time.perf_counter() - t1
        cpu1 = resource.getrusage(resource.RUSAGE_SELF)
        cpu_s = (cpu1.ru_utime - cpu0.ru_utime) + (cpu1.ru_stime - cpu0.ru_stime)
        mean, se = s1lib.seed_statistics(np.array(per_seed))
        rows = []
        for j in range(len(bs)):
            rows.append(
                {
                    "band": bs.names[j],
                    "centre_nm": float(bs.centres_nm[j]),
                    "expected_continuous": float(cont[j]),
                    "expected_discretised": float(disc[j]),
                    "rendered": float(mean[j]),
                    "se": float(se[j]),
                    "rel_err_continuous": float(mean[j] / cont[j] - 1.0),
                    "rel_err_discretised": float(mean[j] / disc[j] - 1.0) if disc[j] != 0 else float("nan"),
                    "rel_se": float(se[j] / mean[j]) if mean[j] != 0 else float("nan"),
                    "z_continuous": float((mean[j] - cont[j]) / se[j]),
                    "z_discretised": float((mean[j] - disc[j]) / se[j]),
                }
            )
        n_samples = n_seeds * spp * width_px * width_px
        results[name] = {
            "case": case.__dict__,
            "build_s": build_s,
            "render_s": render_s,
            "samples": n_samples,
            "us_per_sample": 1e6 * render_s / n_samples,
            "cpu_s_per_wall_s": cpu_s / render_s,
            "max_abs_rel_err_continuous": max(abs(r["rel_err_continuous"]) for r in rows),
            "max_abs_rel_err_discretised": max(abs(r["rel_err_discretised"]) for r in rows),
            "max_abs_z_discretised": max(abs(r["z_discretised"]) for r in rows),
            "max_abs_z_continuous": max(abs(r["z_continuous"]) for r in rows),
            "all_within_1pct_continuous": all(abs(r["rel_err_continuous"]) < 0.01 for r in rows),
            "bands": rows,
        }
        print(
            f"{mechanism:11s} {variant:17s} {name:18s} max|rel err| cont {results[name]['max_abs_rel_err_continuous']:.2e} "
            f"disc {results[name]['max_abs_rel_err_discretised']:.2e}  max|z| disc {results[name]['max_abs_z_discretised']:.2f}  "
            f"{results[name]['us_per_sample']:.2f} us/sample, build {build_s:.2f} s",
            flush=True,
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mechanism", choices=sorted(SUPPORTED))
    ap.add_argument("variant")
    ap.add_argument("n_seeds", type=int, nargs="?", default=16)
    ap.add_argument("spp", type=int, nargs="?", default=256)
    ap.add_argument("--cases", default=None, help="comma-separated subset of " + ",".join(CASES))
    ap.add_argument(
        "--seed-offset", type=int, default=0, help="hash seeds from base BASE_SEED + offset instead (outputs get a _seedsN suffix)"
    )
    args = ap.parse_args()
    names = args.cases.split(",") if args.cases else SUPPORTED[args.mechanism]
    bad = [n for n in names if n not in SUPPORTED[args.mechanism]]
    if bad:
        sys.exit(f"cases {bad} are not supported by mechanism {args.mechanism}; supported: {SUPPORTED[args.mechanism]}")
    results = run(args.mechanism, args.variant, args.n_seeds, args.spp, names, seed_offset=args.seed_offset)
    stem = f"a_{args.mechanism}_{args.variant}" + (f"_seeds{args.seed_offset}" if args.seed_offset else "")
    header = [
        "case",
        "band",
        "centre_nm",
        "expected_continuous",
        "expected_discretised",
        "rendered",
        "se",
        "rel_err_continuous",
        "rel_err_discretised",
        "rel_se",
        "z_continuous",
        "z_discretised",
    ]
    rows = [[name] + [r[h] for h in header[1:]] for name, res in results.items() for r in res["bands"]]
    s1lib.write_csv(stem + ".csv", header, rows)
    s1lib.write_json(
        stem + ".json",
        {
            "script": "a_sky_checks.py",
            "args": vars(args),
            "seed_base": BASE_SEED + args.seed_offset,
            "seeds": s1lib.derive_seeds(BASE_SEED + args.seed_offset, args.n_seeds),
            "environment": s1lib.environment_info(),
            "discretisation": {
                "pyemitter_n_mu_n_phi": [PY_N_MU, PY_N_PHI],
                "directional_n_mu_n_phi": [QUAD_N_MU, QUAD_N_PHI],
                "dome_rings_sectors_radius_m": [DOME_N_RINGS, DOME_N_SECTORS, DOME_RADIUS_M],
                "well_radius_depth_alpha_deg": [WELL_RADIUS_M, WELL_DEPTH_M, WELL_ALPHA_DEG],
                "tilt_deg": TILT_DEG,
            },
            "results": {k: {kk: vv for kk, vv in v.items() if kk != "bands"} for k, v in results.items()},
        },
    )


if __name__ == "__main__":
    main()
