"""Common-random-numbers library for spike S1c: per-wavelength monochrome rendering of transfer values.

Copied unchanged from spike S1b (same directory): ``s1lib.py`` (SPIKE_DIR renamed), ``material.py`` and
``b_material_checks.py`` (map cases, geometry-split mesh builder, area-overlap oracle).

Mechanism: the scene holds *scalar* reflectances (``uniform`` spectra); for wavelength lambda the
reflectance of material k is set to rho_k(lambda) with ``mi.traverse`` + ``params.update()`` and the
scene is rendered with the same seed. The source is a float 1 (spectrally flat, unit irradiance).

Variants: ``scalar_rgb`` on the CPU (there is no ``scalar_mono``; a float reflectance is (rho, rho, rho),
channel 0 is read) and ``metal_ad_mono`` on the GPU (1 channel).
"""

from __future__ import annotations

import math

import numpy as np

import b_material_checks as B
import material as M
import s1lib

CPU_VARIANT = "scalar_rgb"
METAL_VARIANT = "metal_ad_mono"
IMAGE_PX = B.IMAGE_PX
SUN_ZENITH_DEG = B.SUN_ZENITH_DEG
COS_SUN_OVER_PI = math.cos(math.radians(SUN_ZENITH_DEG)) / math.pi
TRANSFER_GRID_NM = np.arange(400.0, 2500.1, 5.0)


def set_variant(variant: str) -> None:
    import mitsuba as mi

    mi.set_variant(variant)
    mi.set_log_level(mi.LogLevel.Error)


def to_image(img) -> np.ndarray:
    """(H, W) float64 from a render of either variant (channel 0 of an RGB render)."""
    a = np.array(img, dtype=np.float64)
    return a[..., 0] if a.ndim == 3 else a


def film_dict(px: int = IMAGE_PX) -> dict:
    return {"type": "hdrfilm", "width": px, "height": px, "rfilter": {"type": "box"}, "pixel_format": "rgb", "component_format": "float32"}


def integrator_dict(rr_depth: int = 5, max_depth: int = -1) -> dict:
    return {"type": "path", "max_depth": max_depth, "rr_depth": rr_depth, "block_size": s1lib.BLOCK_SIZE_PX}


def top_camera(sampler: str = "independent", px: int = IMAGE_PX, height_m: float = 5.0) -> dict:
    import mitsuba as mi

    return {
        "type": "orthographic",
        "to_world": mi.ScalarTransform4f().look_at(origin=[0, 0, height_m], target=[0, 0, 0], up=[0, 1, 0]),
        "sampler": {"type": sampler, "sample_count": 1},
        "film": film_dict(px),
    }


def BLACK() -> dict:
    """A zero-reflectance diffuse BSDF (`uniform` 0 is accepted; an all-zero `regular` spectrum is not)."""
    return {"type": "diffuse", "reflectance": {"type": "uniform", "value": 0.0}}


def rgb_bsdf(rho: float) -> dict:
    """Diffuse BSDF with an `rgb` reflectance: in ``scalar_rgb`` three wavelengths per render (one per channel), see q6_cost.rgb_packing."""
    return {"type": "diffuse", "reflectance": {"type": "rgb", "value": [float(rho)] * 3}}


def uniform_bsdf(rho: float) -> dict:
    return {"type": "diffuse", "reflectance": {"type": "uniform", "value": float(rho)}}


def mixed_pixel_scene(
    case_name: str = "B2",
    sampler: str = "independent",
    rr_depth: int = 5,
    with_brightness: bool = False,
    px: int = IMAGE_PX,
    rgb: bool = False,
):
    """S1b's mixed-pixel scene (map B2, or B3 with brightness weights) by geometry split, scalar reflectances.

    Returns (scene, params, case, mesh_keys) with mesh_keys[k] the traverse key of material k's reflectance.
    """
    import mitsuba as mi

    case = B.b_cases()["B3" if with_brightness else case_name]
    d = {
        "type": "scene",
        "integrator": integrator_dict(rr_depth),
        "sensor": top_camera(sampler, px),
        "sun": {"type": "directional", "direction": s1lib.directional_direction(SUN_ZENITH_DEG), "irradiance": 1.0},
    }
    present = []
    for k in range(case.n_materials):
        bsdf = (
            rgb_bsdf(0.4 + 0.01 * k) if rgb else uniform_bsdf(0.4 + 0.01 * k)
        )  # distinct initial values: identical BSDFs are merged (RESULT.md, pitfall)
        if case.brightness is not None:
            bsdf = {
                "type": "blendbsdf",
                "weight": {"type": "mesh_attribute", "name": "face_brightness"},
                "bsdf_0": M.BLACK_DIFFUSE,
                "bsdf_1": bsdf,
            }
        mesh = M.texel_quads_mesh(f"mat_{k:03d}", case.index_map, k, 1.0, bsdf, case.brightness)
        if mesh is not None:
            d[f"mat_{k:03d}"] = mesh
            present.append(k)
    scene = mi.load_dict(d)
    params = mi.traverse(scene)
    return scene, params, case, present


def reflectance_key(params, k: int) -> str:
    keys = [s for s in params.keys() if s.startswith(f"mat_{k:03d}.") and s.endswith("reflectance.value")]  # noqa: SIM118
    if len(keys) == 2:  # blendbsdf(weight, black, rho): the second child carries rho
        keys = [x for x in keys if "bsdf_1" in x]
    if len(keys) != 1:
        raise KeyError(f"reflectance key for material {k}: {keys}")
    return keys[0]


def set_reflectances(params, rho_by_material: dict[int, float]) -> None:
    import drjit as dr
    import mitsuba as mi

    for k, rho in rho_by_material.items():
        key = reflectance_key(params, k)
        if np.ndim(rho) == 1:  # three values: an `rgb` reflectance (three wavelengths in one render)
            params[key] = mi.Color3f(*[float(x) for x in rho])
        else:
            params[key] = mi.Float(float(rho)) if dr.is_jit_v(mi.Float) else float(rho)
    params.update()


def render(scene, spp: int, seed: int, channels: bool = False) -> np.ndarray:
    import mitsuba as mi

    if channels:
        return np.array(mi.render(scene, spp=spp, seed=seed), dtype=np.float64)
    return to_image(mi.render(scene, spp=spp, seed=seed))


def library():
    return M.material_library(6)


def rho_at(spectra, wavelength_nm: float) -> np.ndarray:
    return np.array([float(s.evaluate(np.array([wavelength_nm]))[0]) for s in spectra])


def mixed_expected_at(case, spectra, wavelength_nm: float) -> np.ndarray:
    """Oracle: area-weighted mixture, (H, W): (cos/pi) * sum_k f_pk rho_k(lambda), from texel coverage only."""
    f = B.material_fractions(case)
    return COS_SUN_OVER_PI * (f @ rho_at(spectra, wavelength_nm))


def render_wavelengths(scene, params, present, spectra, wavelengths_nm, spp: int, seed: int) -> np.ndarray:
    """One render per wavelength, same seed: (n_wl, H, W)."""
    out = []
    for wl in wavelengths_nm:
        r = rho_at(spectra, wl)
        set_reflectances(params, {k: r[k] for k in present})
        out.append(render(scene, spp, seed))
    return np.array(out)


# ---------------------------------------------------------------------------
# V-groove: two Lambertian faces, real interreflection, closed form
# ---------------------------------------------------------------------------

GROOVE_TILT_DEG = 60.0  # face tilt beta from horizontal; opening angle alpha = 180 - 2 beta = 60 deg
GROOVE_HALF_LENGTH_M = 25.0  # converged for the CPU from 10 m; on Metal long thin triangles lose accuracy beyond ~100 m (RESULT.md)


def _groove_radiosity(rho_left: float, rho_right: float, emitter: str, n: int, tilt_deg: float) -> np.ndarray:
    """Per-pixel-column radiance (W m-2 sr-1) of an infinitely long V-groove seen from the nadir: independent 2-D radiosity.

    Not a render: a Nystrom (midpoint) solution of the radiosity equation of the cross-section,
        B_i(s) = rho_i ( E_i(s) + integral K(s, t) B_j(t) dt ),   K = (n_s . d)(-n_t . d) / (2 r^3),  d = x_t - x_s,
    (2-D kernel of two infinitely long strips: dF = cos(th_1) cos(th_2) dt / (2 r)), n = 1500 midpoints per face.
    The face-averaged radiosity does NOT obey B = rho (E + F B) with the whole-face view factor F = 1 - sin(alpha/2),
    because the radiosity varies along a face (brighter near the apex): that closed form is 5% off at rho = 0.9.
    emitter 'sun': nadir beam of unit irradiance on a plane normal to it, E = cos(beta) (no shadowing at nadir).
    emitter 'constant': unit-radiance sky through the opening, treated as a third strip of radiance 1 (kernel as above).
    Returns an array of 16 values: the mean radiance over each pixel column (x from -1 to 1, 16 columns).
    """
    beta = math.radians(tilt_deg)
    h = 2.0 / n
    s = (np.arange(n) + 0.5) * h  # slant distance from the apex, face length 2 m
    # left face: apex at origin, rising towards -x; normal (+sin b, +cos b) in (x, z)
    pts = [np.stack([-s * math.cos(beta), s * math.sin(beta)], 1), np.stack([s * math.cos(beta), s * math.sin(beta)], 1)]
    nrm = [np.array([math.sin(beta), math.cos(beta)]), np.array([-math.sin(beta), math.cos(beta)])]
    rho = [rho_left, rho_right]

    def kernel(pa, na, pb, nb, width):
        d = pb[None, :, :] - pa[:, None, :]
        r2 = np.sum(d * d, axis=2)
        num = (d @ na) * (-(d @ nb))
        return np.where(num > 0, num / (2.0 * r2**1.5), 0.0) * width

    k01 = kernel(pts[0], nrm[0], pts[1], nrm[1], h)
    kern = [k01, kernel(pts[1], nrm[1], pts[0], nrm[0], h)]
    if emitter == "sun":
        e = [np.full(n, math.cos(beta))] * 2
    elif emitter == "constant":
        top = 2.0 * math.cos(beta)
        m = 4000
        xs = -top + (np.arange(m) + 0.5) * (2.0 * top / m)
        sky = np.stack([xs, np.full(m, 2.0 * math.sin(beta))], 1)
        sky_n = np.array([0.0, -1.0])
        e = [math.pi * (kernel(pts[i], nrm[i], sky, sky_n, 2.0 * top / m).sum(axis=1)) for i in range(2)]
    else:
        raise ValueError(emitter)
    # solve (I - diag(rho) K) B = rho E, 2n unknowns
    a = np.eye(2 * n)
    a[:n, n:] -= rho[0] * kern[0]
    a[n:, :n] -= rho[1] * kern[1]
    b = np.concatenate([rho[0] * e[0], rho[1] * e[1]])
    sol = np.linalg.solve(a, b) / math.pi  # radiance
    # pixel columns: column c covers x in [-1 + c/8, -1 + (c+1)/8]; x = -/+ s cos(beta); average over x
    np.zeros(IMAGE_PX)
    xl = -pts[0][:, 0]  # |x| of left-face midpoints, increasing with s
    np.linspace(-1.0, 1.0, IMAGE_PX + 1)
    xs_all = np.concatenate([-xl, pts[1][:, 0]])
    order = np.argsort(xs_all)
    xs_sorted, l_sorted = xs_all[order], sol[order]
    fine = 20000
    xf = -1.0 + (np.arange(fine) + 0.5) * (2.0 / fine)
    lf = np.interp(xf, xs_sorted, l_sorted)
    return lf.reshape(IMAGE_PX, fine // IMAGE_PX).mean(axis=1)


def groove_radiosity_oracle(
    rho_left: float, rho_right: float, emitter: str = "sun", n: int = 1500, tilt_deg: float = GROOVE_TILT_DEG
) -> np.ndarray:
    """``_groove_radiosity`` with one Richardson step, 2 R(n) - R(n/2) (midpoint error is O(1/n) near the apex).

    The step removes the discretisation error to well below the Monte Carlo errors used here (q3 script records
    the difference between (n, n/2) and (2n/3, n/3) extrapolations as the oracle's own uncertainty).
    """
    return 2.0 * _groove_radiosity(rho_left, rho_right, emitter, n, tilt_deg) - _groove_radiosity(
        rho_left, rho_right, emitter, n // 2, tilt_deg
    )


def groove_scene(
    emitter: str = "sun",
    rr_depth: int = 5,
    max_depth: int = -1,
    sampler: str = "independent",
    half_length_m: float = GROOVE_HALF_LENGTH_M,
    bsdf_left=None,
    bsdf_right=None,
    extra: dict | None = None,
):
    import mitsuba as mi

    beta = math.radians(GROOVE_TILT_DEG)
    T = mi.ScalarTransform4f

    def face(sign: float):
        # in-plane x axis after rotating about y by phi = -sign*beta ... see groove_expected_radiance docstring
        phi_deg = sign * GROOVE_TILT_DEG
        centre = [-sign * math.cos(beta), 0.0, math.sin(beta)]
        return T().translate(centre) @ T().rotate([0, 1, 0], phi_deg) @ T().scale([1.0, half_length_m, 1.0])

    d = {
        "type": "scene",
        "integrator": integrator_dict(rr_depth, max_depth),
        "sensor": top_camera(sampler),
        "face_l": {"type": "rectangle", "to_world": face(+1.0), "bsdf": bsdf_left or uniform_bsdf(0.4)},
        "face_r": {"type": "rectangle", "to_world": face(-1.0), "bsdf": bsdf_right or uniform_bsdf(0.6)},
    }
    if emitter == "sun":
        d["sun"] = {"type": "directional", "direction": [0.0, 0.0, -1.0], "irradiance": 1.0}
    elif emitter == "constant":
        d["sky"] = {"type": "constant", "radiance": 1.0}
    else:
        raise ValueError(emitter)
    d.update(extra or {})
    scene = mi.load_dict(d)
    return scene, mi.traverse(scene)


def set_groove(params, rho_left: float, rho_right: float) -> None:
    import drjit as dr
    import mitsuba as mi

    for key, rho in ((_gkey(params, "face_l"), rho_left), (_gkey(params, "face_r"), rho_right)):
        params[key] = mi.Float(float(rho)) if dr.is_jit_v(mi.Float) else float(rho)
    params.update()


def set_reflectances_by_key(params, values_by_face: dict) -> None:
    """Set the reflectance of the groove faces (``face_l``, ``face_r``) to scalars or to three-channel values (an `rgb` BSDF), then update."""
    import drjit as dr
    import mitsuba as mi

    for face, v in values_by_face.items():
        if np.ndim(v) == 1:
            params[_gkey(params, face)] = mi.Color3f(*[float(x) for x in v])
        else:
            params[_gkey(params, face)] = mi.Float(float(v)) if dr.is_jit_v(mi.Float) else float(v)
    params.update()


def _gkey(params, face: str) -> str:
    """Traverse key of the reflectance value of a face, whether its BSDF is a plain diffuse or a blendbsdf's second child."""
    keys = [k for k in params.keys() if k.startswith(face + ".") and k.endswith("reflectance.value")]  # noqa: SIM118
    if len(keys) == 2:
        keys = [k for k in keys if "bsdf_1" in k]
    if len(keys) != 1:
        raise KeyError((face, keys))
    return keys[0]


# ---------------------------------------------------------------------------
# Transfer grid, band assembly operator, cubes
# ---------------------------------------------------------------------------

_BANDS: dict = {}


def bandset(n_bands: int = 14):
    """n_bands = 14: the 14 Gaussian bands of S1b (FWHM 20 nm, centres 420..2480 nm, SRF on a 1 nm grid, +/- 2 FWHM).
    Any other n_bands: ``n_bands`` contiguous Gaussian bands tiling 400-2500 nm (FWHM = centre spacing, S1's ``tiling_bandset``)."""
    if n_bands not in _BANDS:
        _BANDS[n_bands] = s1lib.even_bandset(14, 420.0, 2480.0, fwhm_nm=20.0) if n_bands == 14 else s1lib.tiling_bandset(n_bands)
    return _BANDS[n_bands]


def grid_nm(bs=None, step_nm: float = 5.0) -> np.ndarray:
    """Transfer grid covering the support of every band: 5 nm steps, 380..2520 nm for the 14 bands.

    (ADR-0001's default 400..2500 nm would cut the first and last band's response; see RESULT.md.)
    """
    bs = bs or bandset()
    lo = min(s.min_nm for s in bs.srfs)
    hi = max(s.max_nm for s in bs.srfs)
    return np.arange(5.0 * math.floor(lo / 5.0), 5.0 * math.ceil(hi / 5.0) + 0.1, step_nm)


def assembly_matrix(bs, grid: np.ndarray, weight: s1lib.TabulatedSpectrum | None = None) -> np.ndarray:
    """A[j, i] such that band_j = sum_i A[j, i] K(grid_i) = integral R_j(l) w(l) K(l) dl with K linearly interpolated
    between grid nodes (K is piecewise linear on the 5 nm grid when the reflectances are, as in the single-bounce scenes).
    Built exactly from hat functions with S1's exact piecewise-polynomial quadrature (``s1lib.integrate_product``).
    """
    a = np.zeros((len(bs), len(grid)))
    for i in range(len(grid)):
        hat = np.zeros(len(grid))
        hat[i] = 1.0
        spec = s1lib.TabulatedSpectrum(grid, hat)
        for j, srf in enumerate(bs.srfs):
            if srf.min_nm < grid[min(i + 1, len(grid) - 1)] and srf.max_nm > grid[max(i - 1, 0)]:
                a[j, i] = s1lib.integrate_product(srf, [spec] + ([weight] if weight is not None else []))
    return a


def render_cube(scene, params, present, spectra, grid: np.ndarray, spp: int, seed: int, nodes: np.ndarray | None = None) -> np.ndarray:
    """K(lambda_i) images, (n_nodes, H, W) float32, one monochrome render per node, same seed."""
    idx = np.arange(len(grid)) if nodes is None else nodes
    return render_wavelengths(scene, params, present, spectra, grid[idx], spp, seed).astype(np.float32)
