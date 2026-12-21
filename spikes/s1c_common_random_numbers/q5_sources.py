"""Q5: how do the monochrome variants read a float, a tabulated spectrum, an RGB value and a bitmap, for reflectance and for emitters?

Usage: python q5_sources.py VARIANT

Part 1 (semantics): a horizontal Lambertian plate seen from above by an orthographic camera; expected values by hand:
  sun (``directional``, nadir, irradiance E):          pixel = rho E / pi
  ``constant`` emitter of radiance L (open plate):      pixel = rho L
  ``area`` emitter plane (uniform bitmap radiance L, big, above the plate, plate black-and-diffuse rho): pixel = rho L
Part 2 (sources for K): K_dir, K_sky,iso (``constant``), K_sky,zenith and the well (S1b's textured dome, copied a5_sky_basis.py):
  per-wavelength K against the hand-computed value with 16 hashed seeds, |z| < 5.
"""

from __future__ import annotations

import argparse
import math

import numpy as np

import crn
import s1lib

BASE_SEED = 20270410


def _plate_scene(refl, emitter: dict, px: int = 4):
    import mitsuba as mi

    d = {
        "type": "scene",
        "integrator": crn.integrator_dict(rr_depth=100, max_depth=-1),
        "sensor": {
            "type": "orthographic",
            "to_world": mi.ScalarTransform4f().look_at(origin=[0, 0, 5], target=[0, 0, 0], up=[0, 1, 0]),
            "sampler": {"type": "independent", "sample_count": 1},
            "film": crn.film_dict(px),
        },
        "plate": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().scale([10.0, 10.0, 1.0]),
            "bsdf": {"type": "diffuse", "reflectance": refl},
        },
    }
    d.update(emitter)
    return mi.load_dict(d)


def _value(scene, spp=1024, seed=7) -> list[float]:
    import mitsuba as mi

    a = np.array(mi.render(scene, spp=spp, seed=seed), dtype=np.float64)
    a = a.reshape(-1, a.shape[-1]) if a.ndim == 3 else a.reshape(-1, 1)
    return [float(x) for x in a.mean(axis=0)]


def _bitmap(values, raw=True, filt="bilinear"):
    import mitsuba as mi

    arr = np.asarray(values, np.float32)
    arr = np.tile(arr, (2, 2, 1))
    return {"type": "bitmap", "data": mi.TensorXf(arr), "raw": raw, "filter_type": filt}


def semantics() -> list[dict]:
    """Each row: what was passed, what Mitsuba rendered (per output channel) and the hand-computed expectation."""
    import mitsuba as mi

    tab = lambda lo, hi, vals: {"type": "regular", "wavelength_min": lo, "wavelength_max": hi, "values": ", ".join(str(v) for v in vals)}  # noqa: E731
    irr = lambda w: {"type": "directional", "direction": [0, 0, -1], "irradiance": w}  # noqa: E731
    rows = []

    def case(group, name, build, expected, note=""):
        try:
            got = build()
            err = None
        except Exception as e:  # noqa: BLE001  (record every failure mode, loud or not)
            got, err = None, str(e).strip().splitlines()[0][:160]
        rows.append({"group": group, "passed": name, "measured_channels": got, "expected": expected, "error": err, "note": note})

    # ---- reflectance, sun with irradiance 1 (float): expected rho / pi
    sun1 = {"sun": irr(1.0)}
    for name, refl, exp, note in [
        ("float 0.4", 0.4, 0.4 / math.pi, ""),
        ("uniform 0.4", {"type": "uniform", "value": 0.4}, 0.4 / math.pi, ""),
        (
            "rgb [0.2, 0.5, 0.8]",
            {"type": "rgb", "value": [0.2, 0.5, 0.8]},
            None,
            "mono: Rec.709 luminance 0.4579; scalar_rgb: three different channels",
        ),
        ("rgb [0.4, 0.4, 0.4]", {"type": "rgb", "value": [0.4, 0.4, 0.4]}, 0.4 / math.pi, ""),
        ("regular table (flat 0.4)", tab(400.0, 2500.0, [0.4] * 22), None, "tabulated spectra are not evaluable in a non-spectral variant"),
        ("irregular table", {"type": "irregular", "wavelengths": "400, 2500", "values": "0.4, 0.4"}, None, ""),
        ("spectrum [(400, 0.4), (2500, 0.4)]", {"type": "spectrum", "value": [(400.0, 0.4), (2500.0, 0.4)]}, None, ""),
        (
            "spectrum [(400, .4), (700, .4), (701, .9), (2500, .9)]",
            {"type": "spectrum", "value": [(400.0, 0.4), (700.0, 0.4), (701.0, 0.9), (2500.0, 0.9)]},
            None,
            "silently converted to RGB through the CIE curves: the 0.9 beyond 700 nm is ignored (expected 0.9/pi = 0.2865 at 1600 nm)",
        ),
        ("bitmap 1 channel float, raw", _bitmap([0.4]), 0.4 / math.pi, ""),
        ("bitmap 1 channel float, not raw", _bitmap([0.4], raw=False), 0.4 / math.pi, ""),
        ("bitmap 3 channel, raw [0.2, 0.5, 0.8]", _bitmap([0.2, 0.5, 0.8]), None, "as rgb"),
        ("bitmap 1 channel, nearest filter", _bitmap([0.4], filt="nearest"), 0.4 / math.pi, ""),
    ]:
        case("reflectance", name, lambda r=refl: _value(_plate_scene(r, sun1)), exp, note)
    # ---- sun irradiance types with rho = 0.5: expected E * 0.5 / pi
    for name, w, exp in [
        ("float 2", 2.0, 2.0 * 0.5 / math.pi),
        ("uniform 2", {"type": "uniform", "value": 2.0}, 2.0 * 0.5 / math.pi),
        ("rgb [2, 2, 2]", {"type": "rgb", "value": [2.0, 2.0, 2.0]}, 2.0 * 0.5 / math.pi),
        ("regular table", tab(400.0, 2500.0, [2.0] * 22), None),
        ("d65 (default illuminant)", {"type": "d65"}, None),
    ]:
        case("directional irradiance", name, lambda w=w: _value(_plate_scene(0.5, {"sun": irr(w)})), exp)
    # ---- constant emitter radiance L = 2: expected rho L = 1
    for name, w, exp in [
        ("float 2", 2.0, 1.0),
        ("uniform 2", {"type": "uniform", "value": 2.0}, 1.0),
        ("rgb [2, 2, 2]", {"type": "rgb", "value": [2.0, 2.0, 2.0]}, 1.0),
        ("regular table", tab(400.0, 2500.0, [2.0] * 22), None),
    ]:
        case("constant radiance", name, lambda w=w: _value(_plate_scene(0.5, {"sky": {"type": "constant", "radiance": w}})), exp)
    # ---- area emitter, a large disc above the plate facing down, radiance by bitmap; expected: rho * L * (view factor of the disc) ~ use hemisphere-filling bowl instead
    for name, rad, _unused in [
        ("1-ch bitmap raw 2", _bitmap([2.0]), None),
        ("float 2", 2.0, None),
        ("3-ch bitmap raw [2, 2, 2]", _bitmap([2.0, 2.0, 2.0]), None),
        ("rgb [2, 2, 2]", {"type": "rgb", "value": [2.0, 2.0, 2.0]}, None),
        ("regular table", tab(400.0, 2500.0, [2.0] * 22), None),
    ]:
        case("area radiance (dome, Part 2 expected 2 rho)", name, lambda rad=rad: _dome_value(rad), 1.0)
    del mi
    return rows


def _dome_value(radiance) -> list[float]:
    """Plate rho = 0.5 under an inward-facing dome (S1b's mesh, radius 1000 m) with the given radiance: expected rho L / 1 = 0.5 L."""
    import mitsuba as mi

    import a5_sky_basis as A5

    verts, uv, faces = A5.dome_mesh_arrays()
    props = mi.Properties()
    props["emitter"] = mi.load_dict({"type": "area", "radiance": radiance})
    props["bsdf"] = mi.load_dict({"type": "diffuse", "reflectance": {"type": "uniform", "value": 0.0}})
    mesh = mi.Mesh("dome", len(verts), len(faces), props, has_vertex_normals=False, has_vertex_texcoords=True)
    params = mi.traverse(mesh)
    jit = hasattr(mi.Float, "__len__")
    params["vertex_positions"] = mi.Float(verts.astype(np.float32).ravel()) if jit else verts.astype(np.float32).ravel().tolist()
    params["vertex_texcoords"] = mi.Float(uv.astype(np.float32).ravel()) if jit else uv.astype(np.float32).ravel().tolist()
    params["faces"] = mi.UInt32(faces.ravel()) if jit else faces.ravel().tolist()
    params.update()
    scene = _plate_scene(0.5, {"sky": mesh})
    return _value(scene, spp=4096)


# ---------------------------------------------------------------------------
# Part 2: sources for K_dir, K_sky
# ---------------------------------------------------------------------------


def _k_scene(source: str, basis: str = "iso", geometry: str = "open"):
    import mitsuba as mi

    import a5_sky_basis as A5

    d: dict = {
        "type": "scene",
        "integrator": crn.integrator_dict(rr_depth=100, max_depth=-1),
        "sensor": {
            "type": "orthographic",
            "to_world": mi.ScalarTransform4f().look_at(origin=[0, 0, 5], target=[0, 0, 0], up=[0, 1, 0])
            @ mi.ScalarTransform4f().scale([0.005, 0.005, 1.0]),
            "sampler": {"type": "independent", "sample_count": 1},
            "film": crn.film_dict(16),
        },
        "plate": {"type": "rectangle", "to_world": mi.ScalarTransform4f().scale([10.0, 10.0, 1.0]), "bsdf": crn.uniform_bsdf(0.5)},
    }
    if geometry == "well":
        d["well"] = {"type": "cylinder", "p0": [0, 0, 0], "p1": [0, 0, 1.0], "radius": 1.0, "bsdf": crn.BLACK()}
    if source == "sun":
        d["sun"] = {"type": "directional", "direction": s1lib.directional_direction(35.0), "irradiance": 1.0}
    elif source == "constant":
        d["sky"] = {"type": "constant", "radiance": 1.0}
    elif source == "texdome":
        d["sky"] = A5.texdome_shape(basis)
    scene = mi.load_dict(d)
    return scene, mi.traverse(scene)


def source_checks(n_seeds: int, spp: int) -> list[dict]:
    import a5_sky_basis as A5

    sp = crn.library()
    wls = [500.0, 1000.0, 1650.0, 2300.0]
    seeds = s1lib.derive_seeds(BASE_SEED, n_seeds)
    rows = []
    for source, basis, geometry in [
        ("sun", "-", "open"),
        ("constant", "iso", "open"),
        ("texdome", "iso", "open"),
        ("texdome", "zenith", "open"),
        ("texdome", "zenith", "well"),
        ("texdome", "cs_hz", "open"),
    ]:
        scene, params = _k_scene(source, basis if basis != "-" else "iso", geometry)
        key = "plate.bsdf.reflectance.value"
        if source == "sun":
            g = g_disc = math.cos(math.radians(35.0)) / math.pi
        elif source == "constant":
            g = g_disc = 1.0  # E = pi L, L_out = rho E / pi
        else:
            g = A5.g_continuous(basis, geometry) / math.pi
            g_disc = A5.g_texdome_discretised(basis, geometry) / math.pi if source == "texdome" else g
        for wl in wls:
            rho = float(sp[0].evaluate(np.array([wl]))[0])
            import drjit as dr
            import mitsuba as mi

            params[key] = mi.Float(rho) if dr.is_jit_v(mi.Float) else rho
            params.update()
            means = np.array([crn.render(scene, spp, s).mean() for s in seeds])
            exp = rho * g
            exp_disc = rho * g_disc if source == "texdome" else exp
            se = means.std(ddof=1) / math.sqrt(n_seeds)
            rows.append(
                {
                    "source": source,
                    "basis": basis,
                    "geometry": geometry,
                    "wavelength_nm": wl,
                    "rho": rho,
                    "expected": exp,
                    "measured": float(means.mean()),
                    "expected_discretised_dome": exp_disc,
                    "rel_err_vs_discretised": float(means.mean() / exp_disc - 1),
                    "rel_err": float(means.mean() / exp - 1),
                    "se_rel": float(se / exp),
                    "z": float((means.mean() - exp) / se) if se > 0 else 0.0,
                }
            )
    return rows


def _tilted_scene(source: str, radius_m: float):
    """Plate tilted 60 deg about x (normal (0, -sin 60, cos 60)), no ground; camera along the normal; the receiver is the plate centre."""
    import mitsuba as mi

    import a5_sky_basis as A5

    A5.DOME_RADIUS_M = radius_m
    t = mi.ScalarTransform4f
    n = np.array([0.0, -math.sin(math.radians(60.0)), math.cos(math.radians(60.0))])
    d: dict = {
        "type": "scene",
        "integrator": crn.integrator_dict(rr_depth=100, max_depth=-1),
        "sensor": {
            "type": "orthographic",
            "to_world": t().look_at(origin=(5.0 * n).tolist(), target=[0, 0, 0], up=[1, 0, 0]) @ t().scale([0.005, 0.005, 1.0]),
            "sampler": {"type": "independent", "sample_count": 1},
            "film": crn.film_dict(16),
        },
        "plate": {
            "type": "rectangle",
            "to_world": t().rotate([1, 0, 0], 60.0) @ t().scale([10.0, 10.0, 1.0]),
            "bsdf": crn.uniform_bsdf(0.5),
        },
    }
    d["sky"] = {"type": "constant", "radiance": 1.0} if source == "constant" else A5.texdome_shape("iso")
    return mi.load_dict(d)


def tilted_plate_checks(radius_m: float, n_seeds: int = 16, spp: int = 512) -> list[dict]:
    """Reviewer point 3a: `constant` radiates from below the horizon, the dome does not. Hand values for rho = 0.5, L = 1 and a plate tilted
    by theta from horizontal: constant -> rho (the whole hemisphere about the plate normal), dome (upper hemisphere only) ->
    rho (1 + cos theta) / 2 = 0.375 at 60 deg."""
    seeds = s1lib.derive_seeds(BASE_SEED + 1, n_seeds)
    rows = []
    for source, expected in (("constant", 0.5), ("texdome", 0.5 * (1.0 + math.cos(math.radians(60.0))) / 2.0)):
        sc = _tilted_scene(source, radius_m)
        means = np.array([crn.render(sc, spp, s).mean() for s in seeds])
        se = means.std(ddof=1) / math.sqrt(n_seeds)
        rows.append(
            {
                "source": source,
                "dome_radius_m": radius_m,
                "expected": expected,
                "measured": float(means.mean()),
                "rel_err": float(means.mean() / expected - 1),
                "z": float((means.mean() - expected) / se),
            }
        )
    return rows


def offcentre_checks(offset_m: float, radii_m: list[float], n_seeds: int = 16, spp: int = 512, basis: str = "cs_hz") -> list[dict]:
    """Reviewer point 3b: parallax of the textured dome. Receiver (plate point, with a black cylindrical well of radius 1, depth 1 m, or open)
    offset by ``offset_m`` from the dome centre; basis cs_hz (5 deg circumsolar cusp: the case sensitive to a 0.57 deg shift; the smooth zenith basis shows no parallax at 1e-3); expected rho G_disc / pi, G_disc the integral over the dome mesh seen from its centre."""
    import mitsuba as mi

    import a5_sky_basis as A5

    seeds = s1lib.derive_seeds(BASE_SEED + 2, n_seeds)
    rows = []
    for geometry in ("open", "well"):
        for radius in radii_m:
            A5.DOME_RADIUS_M = radius
            t = mi.ScalarTransform4f
            d: dict = {
                "type": "scene",
                "integrator": crn.integrator_dict(rr_depth=100, max_depth=-1),
                "sensor": {
                    "type": "orthographic",
                    "to_world": t().look_at(origin=[offset_m, 0, 5], target=[offset_m, 0, 0], up=[0, 1, 0])
                    @ t().scale([0.005, 0.005, 1.0]),
                    "sampler": {"type": "independent", "sample_count": 1},
                    "film": crn.film_dict(16),
                },
                "plate": {
                    "type": "rectangle",
                    "to_world": t().translate([offset_m, 0, 0]) @ t().scale([10.0, 10.0, 1.0]),
                    "bsdf": crn.uniform_bsdf(0.5),
                },
                "sky": A5.texdome_shape(basis),
            }
            if geometry == "well":
                d["well"] = {"type": "cylinder", "p0": [offset_m, 0, 0], "p1": [offset_m, 0, 1.0], "radius": 1.0, "bsdf": crn.BLACK()}
            sc = mi.load_dict(d)
            expected = (
                0.5 * A5.g_texdome_discretised(basis, geometry) / math.pi
            )  # the dome as built (centre-based); parallax is the departure from it
            means = np.array([crn.render(sc, spp, s).mean() for s in seeds])
            se = means.std(ddof=1) / math.sqrt(n_seeds)
            rows.append(
                {
                    "basis": basis,
                    "geometry": geometry,
                    "offset_m": offset_m,
                    "dome_radius_m": radius,
                    "d_over_R": offset_m / radius,
                    "expected": expected,
                    "measured": float(means.mean()),
                    "rel_err": float(means.mean() / expected - 1),
                    "z": float((means.mean() - expected) / se),
                }
            )
    return rows


def shared_camera_samples_check(n_pix_spp: int = 64) -> dict:
    """Reviewer point 3c: K_dir (sun) and K_sky (constant) are separate renders; with a shared seed they share camera samples.
    Material 0 gets rho = 1, the others ~0: the sun pixel value is then (cos/pi) times the fraction of the pixel's samples on material 0
    Correlation over pixels of the *deviation from the oracle expectation* (cos/pi f_p0 for the sun, f_p0 for the sky), same seed vs different seeds."""
    import crn as C

    sc, p, case, present = C.mixed_pixel_scene("B2")
    sc2 = None
    del sc2
    scene_sun = sc
    set_ref = {k: (1.0 if k == 0 else 1e-6) for k in present}
    C.set_reflectances(p, set_ref)
    seeds = s1lib.derive_seeds(BASE_SEED + 3, 4)
    import mitsuba as mi

    d = {
        "type": "scene",
        "integrator": C.integrator_dict(rr_depth=100),
        "sensor": C.top_camera("independent"),
        "sky": {"type": "constant", "radiance": 1.0},
    }
    import material as M

    for k in present:
        d[f"mat_{k:03d}"] = M.texel_quads_mesh(f"mat_{k:03d}", case.index_map, k, 1.0, C.uniform_bsdf(0.4 + 0.01 * k), None)
    scene_sky = mi.load_dict(d)
    p2 = mi.traverse(scene_sky)
    C.set_reflectances(p2, set_ref)
    f0 = C.B.material_fractions(case)[:, :, 0].ravel()  # oracle: area fraction of material 0 per pixel
    same, diff = [], []
    for s in seeds:
        a = C.render(scene_sun, n_pix_spp, s).ravel() - C.COS_SUN_OVER_PI * f0  # deviation from the expectation: the camera-sample noise
        b = C.render(scene_sky, n_pix_spp, s).ravel() - f0
        c = C.render(scene_sky, n_pix_spp, (s ^ 0x5DEECE66) & 0xFFFFFFFF).ravel() - f0
        same.append(np.corrcoef(a, b)[0, 1])
        diff.append(np.corrcoef(a, c)[0, 1])
    return {
        "spp": n_pix_spp,
        "corr_sun_vs_sky_same_seed": [float(x) for x in same],
        "corr_sun_vs_sky_different_seed": [float(x) for x in diff],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("variant")
    a = ap.parse_args()
    crn.set_variant(a.variant)
    sem = semantics()
    for r in sem:
        print(r["group"], "|", r["passed"], "|", r["measured_channels"], "| expected", r["expected"], "|", r["error"])
    src = source_checks(16, 256)
    for r in src:
        print(r["source"], r["basis"], r["geometry"], r["wavelength_nm"], f"rel {r['rel_err']:+.2e} se {r['se_rel']:.1e} z {r['z']:+.2f}")
    radius = 1.0e6 if a.variant.startswith("metal") else 1.0e7
    import a5_sky_basis as A5

    A5.DOME_RADIUS_M = radius
    # sources at the production radius (the table above used the S1b radius of 1000 m only for the semantics rows)
    src_big = source_checks(16, 256)
    tilt = tilted_plate_checks(radius)
    off = offcentre_checks(10.0, [1.0e3, radius])
    shared = shared_camera_samples_check()
    for r in tilt + off:
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    print(shared)
    s1lib.write_json(
        f"q5_sources_{a.variant}.json",
        {
            "variant": a.variant,
            "base_seed": BASE_SEED,
            "seeds": s1lib.derive_seeds(BASE_SEED, 16),
            "dome_radius_m_production": radius,
            "semantics": sem,
            "sources_radius_1000m": src,
            "sources_production_radius": src_big,
            "tilted_plate": tilt,
            "offcentre_dome": off,
            "shared_camera_samples": shared,
        },
    )


if __name__ == "__main__":
    main()
