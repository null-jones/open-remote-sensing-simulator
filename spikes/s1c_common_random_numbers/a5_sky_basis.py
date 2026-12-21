"""A5: unit-radiance sky angular basis functions, one per render (ADR-0001 framing), spike S1b.

Usage:
    uv run --project spikes/s1b_spectral_sky_texture python spikes/s1b_spectral_sky_texture/a5_sky_basis.py \
        MECHANISM VARIANT [N_SEEDS] [SPP]

MECHANISM: constant | texdome | pyemitter       VARIANT: scalar_spectral | metal_ad_spectral

ADR-0001 asks the renderer for K_sky,j(lambda): the surface-leaving radiance per unit sky radiance
for a small set of angular basis functions g_j(omega), each rendered on its own with a spectrally
flat radiance L(omega, lambda) = g_j(omega) * 1 W m^-2 sr^-1 nm^-1. All spectral structure of the sky
is applied afterwards, so the emitter only needs a direction-dependent, wavelength-independent value.

Basis functions (omega towards the sky, mu = cos zenith):
- ``iso``:   g = 1
- ``zenith``: g = 1 + 1.5 mu
- ``cs_hz``:  g = exp(-gamma / 5 deg) + 0.5 exp(-mu / 0.1): a circumsolar cusp around a sun at
             40 deg zenith, 180 deg azimuth (gamma = angle to the sun) plus a horizon band.

Geometry: Lambertian plate (S1's rho), horizontal, at the origin; ``open`` (whole hemisphere) or
``well`` (black cylinder radius 1 m, depth 1 m: only the cone theta < 45 deg is visible from the
floor centre). Nadir orthographic camera viewing 1 cm x 1 cm at the origin, 16 x 16 px.

Expected film value: film_j = (G / pi) * integral R_j rho d lambda, with the geometric factor
G = integral_visible g(omega) mu d omega (sr), which does not depend on wavelength.
- Continuous G: closed form for iso (pi, pi sin^2 45 = pi/2) and zenith (2 pi (1/2 + 1.5/3) = 2 pi;
  well: 2 pi [(1 - mu0^2)/2 + 1.5 (1 - mu0^3)/3]); for cs_hz a 2048 x 4096 midpoint rule over
  (mu in [mu_min, 1], phi), with mu_min = 0 or cos 45 deg aligned with a cell edge. The horizon
  term alone has the closed form 2 pi mu_h^2 (1 - e^{-1/mu_h} (1 + 1/mu_h)), checked in the output.
- Discretised G, i.e. what the mechanism represents:
  * texdome: the integral over the dome's flat triangles of the bilinear texture value at the
    barycentrically interpolated uv, times mu * |cos at the triangle| / d^2, by an 8 x 8 sub-
    triangle centroid rule (16 x 16 recorded as a convergence check);
  * pyemitter: the same midpoint rule applied to the trilinear knot table.

Mechanisms:
- ``constant``: Mitsuba's ``constant`` emitter with a flat tabulated spectrum (iso only).
- ``texdome``: ONE hemispherical triangle mesh (radius 1000 m, rings uniform in mu, uv = (phi / 2 pi, mu))
  with an ``area`` emitter whose radiance is a 1-channel ``bitmap`` of g in (phi, mu). A
  1-channel bitmap is spectrally flat, at every wavelength (S1 P12), and an emissive texture
  object is used as is (no D65 factor). The area emitter importance-samples the bitmap.
- ``pyemitter``: the Python ``orss_tabulated_sky`` emitter with a flat two-knot spectrum.
"""

from __future__ import annotations

import argparse
import math
import resource
import time

import numpy as np

import s1lib
import sky as S

BASE_SEED = 20261260
WELL_ALPHA_DEG = 45.0
SUN_ZENITH_DEG, SUN_AZIMUTH_DEG = 40.0, 180.0
CS_WIDTH_DEG, HZ_WEIGHT, HZ_MU = 5.0, 0.5, 0.1
DOME_RADIUS_M = 1000.0
DOME_RINGS, DOME_SECTORS = 64, 128
TEX_H_MU, TEX_W_PHI = 256, 512
PY_N_MU, PY_N_PHI = 129, 256
BASES = ("iso", "zenith", "cs_hz")
GEOMETRIES = ("open", "well")


def g_basis(name: str, mu: np.ndarray, phi_rad: np.ndarray) -> np.ndarray:
    """Basis radiance multiplier g(mu, phi), dimensionless; 0 below the horizon."""
    mu = np.asarray(mu, dtype=np.float64)
    phi_rad = np.asarray(phi_rad, dtype=np.float64)
    if name == "iso":
        g = np.ones(np.broadcast(mu, phi_rad).shape)
    elif name == "zenith":
        g = 1.0 + 1.5 * mu + 0.0 * phi_rad
    elif name == "cs_hz":
        ts, ps = math.radians(SUN_ZENITH_DEG), math.radians(SUN_AZIMUTH_DEG)
        st = np.sqrt(np.clip(1.0 - mu**2, 0.0, None))
        cos_gamma = st * math.sin(ts) * np.cos(phi_rad - ps) + mu * math.cos(ts)
        gamma = np.arccos(np.clip(cos_gamma, -1.0, 1.0))
        g = np.exp(-gamma / math.radians(CS_WIDTH_DEG)) + HZ_WEIGHT * np.exp(-mu / HZ_MU)
    else:
        raise ValueError(f"unknown basis {name!r}; expected one of {BASES}")
    return np.where(mu >= 0.0, g, 0.0)


def mu_min(geometry: str) -> float:
    return math.cos(math.radians(WELL_ALPHA_DEG)) if geometry == "well" else 0.0


def g_continuous(name: str, geometry: str, n_mu: int = 2048, n_phi: int = 4096) -> float:
    """G = integral over the visible sky of g mu d omega, in sr."""
    m0 = mu_min(geometry)
    if name == "iso":
        return math.pi * (1.0 - m0**2)
    if name == "zenith":
        return 2.0 * math.pi * ((1.0 - m0**2) / 2.0 + 1.5 * (1.0 - m0**3) / 3.0)
    mu = m0 + (1.0 - m0) * (np.arange(n_mu) + 0.5) / n_mu
    phi = (np.arange(n_phi) + 0.5) * 2.0 * math.pi / n_phi
    vals = g_basis(name, mu[:, None], phi[None, :]) * mu[:, None]
    return float(vals.sum() * (1.0 - m0) / n_mu * 2.0 * math.pi / n_phi)


def horizon_term_check() -> dict:
    """Closed form of the open-sky horizon term against the midpoint rule used for cs_hz."""
    closed = 2.0 * math.pi * HZ_MU**2 * (1.0 - math.exp(-1.0 / HZ_MU) * (1.0 + 1.0 / HZ_MU))
    mu = (np.arange(2048) + 0.5) / 2048
    numeric = float(np.sum(np.exp(-mu / HZ_MU) * mu) / 2048 * 2.0 * math.pi)
    return {"closed_form_sr": closed, "midpoint_2048_sr": numeric, "rel_diff": numeric / closed - 1.0}


# ---------------------------------------------------------------------------
# Textured dome
# ---------------------------------------------------------------------------


def texture_values(name: str) -> np.ndarray:
    """(H, W) = (mu, phi) texel-centre samples of g; row r <-> v = mu in [r/H, (r+1)/H)."""
    mu = (np.arange(TEX_H_MU) + 0.5) / TEX_H_MU
    phi = (np.arange(TEX_W_PHI) + 0.5) / TEX_W_PHI * 2.0 * math.pi
    return g_basis(name, mu[:, None], phi[None, :])


def bilinear_clamp(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Mitsuba's bilinear lookup with wrap_mode clamp: pos = uv * res - 0.5, edge texels clamped."""
    h, w = tex.shape
    x = u * w - 0.5
    y = v * h - 0.5
    x0 = np.floor(x)
    y0 = np.floor(y)
    tx, ty = x - x0, y - y0
    x0i, y0i = x0.astype(int), y0.astype(int)

    def at(yy, xx):
        return tex[np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)]

    return (1 - ty) * ((1 - tx) * at(y0i, x0i) + tx * at(y0i, x0i + 1)) + ty * ((1 - tx) * at(y0i + 1, x0i) + tx * at(y0i + 1, x0i + 1))


def dome_mesh_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertices (n, 3), uv (n, 2) and faces (m, 3) of the textured dome. The seam (phi = 0 / 2 pi)
    and the zenith are duplicated vertices so every triangle has its own uv; triangles wind with
    their normal towards the centre. The top ring's second triangle per quad is degenerate in 3D
    (both upper vertices are the zenith) and is dropped; its uv area then maps to no surface,
    which only wastes the texture samples that land there (no bias, see RESULT.md)."""
    mu_e = np.linspace(0.0, 1.0, DOME_RINGS + 1)
    phi_e = np.linspace(0.0, 2.0 * math.pi, DOME_SECTORS + 1)
    mu_g, phi_g = np.meshgrid(mu_e, phi_e, indexing="ij")
    st = np.sqrt(np.clip(1.0 - mu_g**2, 0.0, None))
    verts = DOME_RADIUS_M * np.stack([st * np.cos(phi_g), st * np.sin(phi_g), mu_g], axis=-1).reshape(-1, 3)
    uv = np.stack([phi_g / (2.0 * math.pi), mu_g], axis=-1).reshape(-1, 2)
    idx = lambda r, c: r * (DOME_SECTORS + 1) + c  # noqa: E731
    faces = []
    for r in range(DOME_RINGS):
        for c in range(DOME_SECTORS):
            a, b, cc, d = idx(r, c), idx(r, c + 1), idx(r + 1, c + 1), idx(r + 1, c)
            faces.append((a, cc, b))  # (a, b, cc) has an outward normal; reversed -> inward
            if r < DOME_RINGS - 1:
                faces.append((a, d, cc))
    faces = np.array(faces, dtype=np.uint32)
    # check winding: normals towards the centre
    p = verts[faces]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    if not np.all(np.einsum("ij,ij->i", n, p.mean(axis=1)) < 0):
        raise AssertionError("dome winding is not inward")
    return verts, uv, faces


def g_texdome_discretised(name: str, geometry: str, sub: int = 8) -> float:
    """G of the textured dome as rendered: sum over triangles of a sub x sub centroid rule."""
    verts, uv, faces = dome_mesh_arrays()
    tex = texture_values(name)
    m0 = mu_min(geometry)
    # barycentric centroids of the sub x sub subdivision (sub^2 equal-area sub-triangles)
    bary = []
    for i in range(sub):
        for j in range(sub - i):
            bary.append(((i + 1 / 3) / sub, (j + 1 / 3) / sub))  # upward sub-triangles
            if i + j < sub - 1:
                bary.append(((i + 2 / 3) / sub, (j + 2 / 3) / sub))  # downward sub-triangles
    bary = np.array(bary)
    b1, b2 = bary[:, 0], bary[:, 1]
    b0 = 1.0 - b1 - b2
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    t0, t1, t2 = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    area = 0.5 * np.linalg.norm(cross, axis=1)
    n_hat = cross / (2.0 * area[:, None])
    total = 0.0
    for k in range(len(bary)):
        p = b0[k] * p0 + b1[k] * p1 + b2[k] * p2
        t = b0[k] * t0 + b1[k] * t1 + b2[k] * t2
        d = np.linalg.norm(p, axis=1)
        dirn = p / d[:, None]
        mu_p = dirn[:, 2]
        cos_e = np.abs(np.einsum("ij,ij->i", n_hat, dirn))
        gv = bilinear_clamp(tex, t[:, 0], t[:, 1])
        vis = mu_p > m0
        total += float(np.sum(np.where(vis, gv * mu_p * cos_e / d**2 * area / len(bary), 0.0)))
    return total


def texdome_shape(name: str) -> object:
    import mitsuba as mi

    verts, uv, faces = dome_mesh_arrays()
    tex = texture_values(name).astype(np.float32)
    props = mi.Properties()
    props["emitter"] = mi.load_dict(
        {
            "type": "area",
            "radiance": {
                "type": "bitmap",
                "data": mi.TensorXf(tex[:, :, None]),
                "raw": True,
                "filter_type": "bilinear",
                "wrap_mode": "clamp",
            },
        }
    )
    props["bsdf"] = mi.load_dict({"type": "diffuse", "reflectance": {"type": "uniform", "value": 0.0}})
    mesh = mi.Mesh("sky_dome", len(verts), len(faces), props, has_vertex_normals=False, has_vertex_texcoords=True)
    params = mi.traverse(mesh)
    jit = hasattr(mi.Float, "__len__")
    params["vertex_positions"] = mi.Float(verts.astype(np.float32).ravel()) if jit else verts.astype(np.float32).ravel().tolist()
    params["vertex_texcoords"] = mi.Float(uv.astype(np.float32).ravel()) if jit else uv.astype(np.float32).ravel().tolist()
    params["faces"] = mi.UInt32(faces.ravel()) if jit else faces.ravel().tolist()
    params.update()
    return mesh


# ---------------------------------------------------------------------------
# Python emitter table
# ---------------------------------------------------------------------------


def py_table(name: str) -> S.TabulatedSky:
    mu = np.linspace(0.0, 1.0, PY_N_MU)
    phi_deg = np.linspace(0.0, 360.0, PY_N_PHI, endpoint=False)
    g = g_basis(name, mu[:, None], np.radians(phi_deg)[None, :])
    wl = np.array([s1lib.TABLE_MIN_NM, s1lib.TABLE_MAX_NM])
    return S.TabulatedSky(mu, phi_deg, wl, np.repeat(g[:, :, None], 2, axis=2))


def g_py_discretised(name: str, geometry: str, n_mu: int = 2048, n_phi: int = 4096) -> float:
    m0 = mu_min(geometry)
    table = py_table(name)
    mu = m0 + (1.0 - m0) * (np.arange(n_mu) + 0.5) / n_mu
    phi_deg = (np.arange(n_phi) + 0.5) * 360.0 / n_phi
    total = 0.0
    for chunk in np.array_split(np.arange(n_mu), 16):
        vals = table.evaluate(mu[chunk][:, None], phi_deg[None, :], np.full((1, 1), 1000.0))
        total += float(np.sum(vals * mu[chunk][:, None]))
    return total * (1.0 - m0) / n_mu * 2.0 * math.pi / n_phi


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def build_scene(mechanism: str, basis: str, geometry: str, bs: s1lib.BandSet):
    import mitsuba as mi

    rho = s1lib.plate_reflectance_spectrum()
    s1lib.assert_covers(rho, bs, "reflectance")
    flat = s1lib.flat_spectrum(1.0)
    film = {"type": "specfilm", "width": 16, "height": 16, "rfilter": {"type": "box"}, "component_format": "float32"}
    film.update(bs.specfilm_entries())
    d: dict = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": -1, "block_size": s1lib.BLOCK_SIZE_PX},
        "sensor": {
            "type": "orthographic",
            "to_world": mi.ScalarTransform4f().look_at(origin=[0, 0, 5], target=[0, 0, 0], up=[0, 1, 0])
            @ mi.ScalarTransform4f().scale([0.005, 0.005, 1.0]),
            "sampler": {"type": "independent", "sample_count": 1},
            "film": film,
        },
        "plate": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().scale([10.0, 10.0, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": rho.to_mitsuba()},
        },
    }
    if geometry == "well":
        d["well"] = {
            "type": "cylinder",
            "p0": [0, 0, 0],
            "p1": [0, 0, 1.0],
            "radius": 1.0,
            "bsdf": {"type": "diffuse", "reflectance": {"type": "uniform", "value": 0.0}},
        }
    if mechanism == "constant":
        if basis != "iso":
            raise ValueError("constant is isotropic only")
        d["sky"] = {"type": "constant", "radiance": flat.to_mitsuba()}
    elif mechanism == "texdome":
        d["sky"] = texdome_shape(basis)
    elif mechanism == "pyemitter":
        d["sky"] = S.install_sky(f"{basis}_{geometry}", py_table(basis))
    else:
        raise ValueError(mechanism)
    return mi.load_dict(d)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mechanism", choices=["constant", "texdome", "pyemitter"])
    ap.add_argument("variant")
    ap.add_argument("n_seeds", type=int, nargs="?", default=16)
    ap.add_argument("spp", type=int, nargs="?", default=256)
    args = ap.parse_args()

    import drjit as dr
    import mitsuba as mi

    mi.set_variant(args.variant)
    if args.mechanism == "pyemitter":
        if args.variant.startswith("metal"):
            dr.set_flag(dr.JitFlag.SymbolicLoops, False)
        S.register_tabulated_sky_emitter()
    bs = s1lib.even_bandset(14, 420.0, 2480.0, fwhm_nm=20.0)
    rho = s1lib.plate_reflectance_spectrum()
    rho_int = np.array([s1lib.integrate_product(srf, [rho]) for srf in bs.srfs])  # integral R rho
    seeds = s1lib.derive_seeds(BASE_SEED, args.n_seeds)
    bases = ["iso"] if args.mechanism == "constant" else list(BASES)
    results, rows = {}, []
    for basis in bases:
        for geometry in GEOMETRIES:
            g_cont = g_continuous(basis, geometry)
            if args.mechanism == "texdome":
                g_disc = g_texdome_discretised(basis, geometry)
                g_disc_check = g_texdome_discretised(basis, geometry, sub=16)
            elif args.mechanism == "pyemitter":
                g_disc = g_py_discretised(basis, geometry)
                g_disc_check = g_py_discretised(basis, geometry, 4096, 8192)
            else:
                g_disc = g_disc_check = g_cont
            t0 = time.perf_counter()
            scene = build_scene(args.mechanism, basis, geometry, bs)
            build_s = time.perf_counter() - t0
            if args.variant.startswith("metal"):
                mi.render(scene, spp=4, seed=s1lib.derive_seeds(BASE_SEED + 1, 1)[0])
            cpu0 = resource.getrusage(resource.RUSAGE_SELF)
            t1 = time.perf_counter()
            per_seed = np.array([s1lib.render_band_images(scene, args.spp, s).reshape(-1, len(bs)).mean(axis=0) for s in seeds])
            render_s = time.perf_counter() - t1
            cpu1 = resource.getrusage(resource.RUSAGE_SELF)
            exp_cont = g_cont / math.pi * rho_int
            exp_disc = g_disc / math.pi * rho_int
            c = s1lib.compare_bands(per_seed, exp_disc)
            rel_cont = c["mean"] / exp_cont - 1.0
            z_cont = (c["mean"] - exp_cont) / c["se"]
            n_samples = args.n_seeds * args.spp * 256
            key = f"{basis}_{geometry}"
            results[key] = {
                "G_continuous_sr": g_cont,
                "G_discretised_sr": g_disc,
                "G_discretised_refined_sr": g_disc_check,
                "representation_error": g_disc / g_cont - 1.0,
                "max_abs_rel_err_vs_discretised": float(np.max(np.abs(c["rel_err"]))),
                "max_abs_z_vs_discretised": float(np.max(np.abs(c["z"]))),
                "max_abs_rel_err_vs_continuous": float(np.max(np.abs(rel_cont))),
                "max_abs_z_vs_continuous": float(np.max(np.abs(z_cont))),
                "worst_band_rel_se": float(np.max(c["rel_se"])),
                "per_sample_rel_sd": float(np.max(c["rel_se"]) * math.sqrt(n_samples)),
                "us_per_sample": 1e6 * render_s / n_samples,
                "cpu_s_per_wall_s": ((cpu1.ru_utime - cpu0.ru_utime) + (cpu1.ru_stime - cpu0.ru_stime)) / render_s,
                "build_s": build_s,
                "samples": n_samples,
                "effective_dof": s1lib.effective_dof(per_seed)["rank"],
            }
            for j in range(len(bs)):
                rows.append(
                    [
                        key,
                        bs.names[j],
                        float(bs.centres_nm[j]),
                        exp_cont[j],
                        exp_disc[j],
                        c["mean"][j],
                        c["se"][j],
                        rel_cont[j],
                        c["rel_err"][j],
                        z_cont[j],
                        c["z"][j],
                    ]
                )
            r = results[key]
            print(
                f"{args.mechanism:9s} {args.variant:17s} {key:12s} G cont {g_cont:.5f} disc {g_disc:.5f} (repr. err {r['representation_error']:+.2e}) | "
                f"vs disc max|rel| {r['max_abs_rel_err_vs_discretised']:.1e} max|z| {r['max_abs_z_vs_discretised']:.2f} | vs cont {r['max_abs_rel_err_vs_continuous']:.1e} | "
                f"sigma1 {r['per_sample_rel_sd']:.2f} | {r['us_per_sample']:.2f} us/sample",
                flush=True,
            )
    stem = f"a5_{args.mechanism}_{args.variant}"
    s1lib.write_csv(
        stem + ".csv",
        [
            "case",
            "band",
            "centre_nm",
            "expected_continuous",
            "expected_discretised",
            "rendered",
            "se",
            "rel_err_continuous",
            "rel_err_discretised",
            "z_continuous",
            "z_discretised",
        ],
        rows,
    )
    s1lib.write_json(
        stem + ".json",
        {
            "script": "a5_sky_basis.py",
            "args": vars(args),
            "seed_base": BASE_SEED,
            "seeds": seeds,
            "environment": s1lib.environment_info(),
            "settings": {
                "dome_rings_sectors_radius_m": [DOME_RINGS, DOME_SECTORS, DOME_RADIUS_M],
                "texture_h_mu_w_phi": [TEX_H_MU, TEX_W_PHI],
                "pyemitter_knots_mu_phi": [PY_N_MU, PY_N_PHI],
                "sun_zenith_azimuth_deg": [SUN_ZENITH_DEG, SUN_AZIMUTH_DEG],
                "cs_width_deg": CS_WIDTH_DEG,
                "horizon_weight_mu": [HZ_WEIGHT, HZ_MU],
                "well_alpha_deg": WELL_ALPHA_DEG,
            },
            "horizon_term_check": horizon_term_check(),
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
