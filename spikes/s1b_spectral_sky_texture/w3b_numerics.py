"""WP-0.3b C2, C3, C7: numerical tables without Mitsuba.

Usage:
    uv run --project spikes/s1b_spectral_sky_texture python spikes/s1b_spectral_sky_texture/w3b_numerics.py

- C2 (dome radius): geometric factor G of a horizontal Lambertian receiver displaced from the centre of a
  hemispherical dome of radius R, for the circumsolar-plus-horizon basis (a5 ``cs_hz``), open and in a 45 deg well,
  relative to the centred receiver. Direction w from the receiver at x hits the dome at p = x + t w and sees
  g(direction of p) if p_z >= 0 (a ray leaving below the base plane z = 0 sees nothing). Midpoint rule in (mu, phi).
- C3 (uv map): error of the spike's discretised dome integral (a5_sky_basis.g_texdome_discretised: 256 x 512 texture,
  64 x 128 mesh) against a sun-centred continuous integral of the cusp alone, open plate, for several suns and cusp widths.
- C7 (directional quadrature): relative error of Gauss-Legendre-in-mu quadrature, isotropic and zenith-dependent
  sky, in the 45 deg well, against the number of polar nodes.
Output: outputs/w3b_numerics.json (and a text log from the caller).
"""

from __future__ import annotations

import math

import numpy as np

import a5_sky_basis as A5
import s1lib

M45 = math.cos(math.radians(45.0))


def g_generic(width_deg: float, sun_zen_deg: float, mu: np.ndarray, phi: np.ndarray, hz: bool = True) -> np.ndarray:
    ts, ps = math.radians(sun_zen_deg), math.pi
    st = np.sqrt(np.clip(1 - mu**2, 0, None))
    cg = st * math.sin(ts) * np.cos(phi - ps) + mu * math.cos(ts)
    g = np.exp(-np.arccos(np.clip(cg, -1, 1)) / math.radians(width_deg))
    if hz:
        g = g + 0.5 * np.exp(-mu / 0.1)
    return np.where(mu >= 0, g, 0.0)


def g_parallax(
    offset_over_r: tuple[float, float, float], width_deg: float, m0: float, sun_zen_deg: float = 40.0, n_mu: int = 1500, n_phi: int = 3000
) -> float:
    mu = m0 + (1 - m0) * (np.arange(n_mu) + 0.5) / n_mu
    phi = (np.arange(n_phi) + 0.5) * 2 * math.pi / n_phi
    mu_g, phi_g = np.meshgrid(mu, phi, indexing="ij")
    st = np.sqrt(1 - mu_g**2)
    w = np.stack([st * np.cos(phi_g), st * np.sin(phi_g), mu_g], -1)
    x = np.array(offset_over_r)
    bq = w @ x
    t = -bq + np.sqrt(bq**2 - (x @ x - 1.0))
    p = x + t[..., None] * w
    vals = g_generic(width_deg, sun_zen_deg, p[..., 2], np.arctan2(p[..., 1], p[..., 0]) % (2 * math.pi))
    vals = np.where(p[..., 2] >= 0, vals, 0.0)
    return float(np.sum(vals * mu_g) * (1 - m0) / n_mu * 2 * math.pi / n_phi)


def g_cusp_suncentred(width_deg: float, sun_zen_deg: float, m0: float, n: int = 800_000) -> float:
    """int exp(-gamma/w) mu dOmega over mu > m0, sun-centred polar coordinates (gamma, psi); the psi range with
    mu = cos g cos ts + sin g sin ts cos psi > m0 is analytic."""
    w, ts = math.radians(width_deg), math.radians(sun_zen_deg)
    g = (np.arange(n) + 0.5) * math.pi / n
    a = np.cos(g) * math.cos(ts)
    b = np.sin(g) * math.sin(ts)
    c = np.clip((m0 - a) / np.where(b > 0, b, 1e-300), -1.0, 1.0)
    psim = np.arccos(c)
    inner = 2.0 * (a * psim + b * np.sin(psim))
    return float(np.sum(np.exp(-g / w) * np.sin(g) * inner) * math.pi / n)


def parallax_table() -> list[dict]:
    rows = []
    for width in (5.0, 1.0):
        for geom, m0 in (("open", 0.0), ("well45", M45)):
            g0 = g_parallax((0, 0, 0), width, m0)
            for d in (0.001, 0.01, 0.05, 0.1):
                errs = {n: g_parallax(o, width, m0) / g0 - 1 for n, o in (("+x", (d, 0, 0)), ("-x", (-d, 0, 0)), ("+y", (0, d, 0)))}
                rows.append(
                    {
                        "cusp_width_deg": width,
                        "geometry": geom,
                        "d_over_R": d,
                        "rel_err_by_offset_direction": errs,
                        "max_abs": max(abs(v) for v in errs.values()),
                        "G_centred_sr": g0,
                    }
                )
                print(
                    f"parallax cusp {width} deg {geom:6s} d/R {d:5.3f}: " + " ".join(f"{k} {v:+.4f}" for k, v in errs.items()), flush=True
                )
    for geom, m0 in (("open", 0.0),):
        g0 = g_parallax((0, 0, 0), 5.0, m0)
        for dz in (0.01, 0.05, -0.01, -0.05):
            e = g_parallax((0, 0, dz), 5.0, m0) / g0 - 1
            rows.append({"cusp_width_deg": 5.0, "geometry": geom, "height_over_R": dz, "rel_err": e})
            print(f"parallax cusp 5 deg {geom}: receiver at height {dz:+.2f} R: {e:+.4f}", flush=True)
    return rows


def cusp_table() -> list[dict]:
    rows = []
    hz0 = A5.HZ_WEIGHT
    A5.HZ_WEIGHT = 0.0
    try:
        for sun in (40.0, 75.0, 10.0, 2.0):
            for width in (5.0, 1.0, 0.25):
                A5.SUN_ZENITH_DEG, A5.CS_WIDTH_DEG = sun, width
                cont = g_cusp_suncentred(width, sun, 0.0)
                disc8 = A5.g_texdome_discretised("cs_hz", "open", sub=8)
                disc16 = A5.g_texdome_discretised("cs_hz", "open", sub=16)
                rows.append(
                    {
                        "sun_zenith_deg": sun,
                        "cusp_efold_deg": width,
                        "G_cusp_continuous_sr": cont,
                        "G_cusp_discretised_sub8_sr": disc8,
                        "G_cusp_discretised_sub16_sr": disc16,
                        "rel_err_sub8": disc8 / cont - 1,
                        "rel_err_sub16": disc16 / cont - 1,
                        "max_texel_value": float(A5.texture_values("cs_hz").max()),
                    }
                )
                print(
                    f"cusp sun {sun:4.0f} deg e-fold {width:4.2f} deg: rel err sub8 {disc8 / cont - 1:+.4f} sub16 {disc16 / cont - 1:+.4f} (G cont {cont:.3e} sr)",
                    flush=True,
                )
    finally:
        A5.SUN_ZENITH_DEG, A5.CS_WIDTH_DEG, A5.HZ_WEIGHT = 40.0, 5.0, hz0
    return rows


def texel_sizes() -> list[dict]:
    rows = []
    first = math.degrees(math.acos(1 - 1 / A5.TEX_H_MU))
    for th in (0.0, 2.0, 5.0, 10.0, 20.0, 40.0, 60.0, 80.0):
        s = math.sin(math.radians(th))
        dth = first if th <= first else math.degrees(1 / A5.TEX_H_MU / s)
        rows.append({"zenith_deg": th, "row_height_deg_of_zenith_angle": dth, "column_arc_deg": 360.0 / A5.TEX_W_PHI * s})
        print(f"texel at zenith {th:4.0f} deg: row {dth:6.3f} deg, column arc {360 / A5.TEX_W_PHI * s:6.3f} deg")
    print(
        f"top texture row spans theta in [0, {first:.2f}] deg; top mesh ring spans [0, {math.degrees(math.acos(1 - 1 / A5.DOME_RINGS)):.2f}] deg"
    )
    return rows


def quadrature_table() -> list[dict]:
    rows = []
    for n in (4, 8, 16, 32, 64, 128, 256):
        x, w = np.polynomial.legendre.leggauss(n)
        mu, wt = 0.5 * (x + 1), 0.5 * w
        g_iso = 2 * math.pi * np.sum(wt * mu * (mu > M45))
        g_z = 2 * math.pi * np.sum(wt * mu * (1 + 1.5 * mu) * (mu > M45))
        g_z_exact = 2 * math.pi * ((1 - M45**2) / 2 + 1.5 * (1 - M45**3) / 3)
        rows.append(
            {
                "n_polar_nodes": n,
                "nodes_inside_45deg_cone": int(np.sum(mu > M45)),
                "iso_rel_err": g_iso / (math.pi / 2) - 1,
                "zenith_rel_err": g_z / g_z_exact - 1,
            }
        )
        print(
            f"quadrature n_mu {n:4d} ({rows[-1]['nodes_inside_45deg_cone']:3d} in cone): iso {rows[-1]['iso_rel_err']:+.3f} zenith {rows[-1]['zenith_rel_err']:+.3f}"
        )
    return rows


def main() -> None:
    out = {
        "script": "w3b_numerics.py",
        "note": __doc__,
        "parallax": parallax_table(),
        "cusp_uv_map": cusp_table(),
        "texel_sizes": texel_sizes(),
        "directional_quadrature": quadrature_table(),
    }
    s1lib.write_json("w3b_numerics.json", out)


if __name__ == "__main__":
    main()
