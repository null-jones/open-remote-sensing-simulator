"""Q5: diffuse plus Schlick-Fresnel gloss, against an independent brute-force Monte Carlo.

The oracle shares no code with the tracer: the same V-groove (50 m long) intersected analytically,
uniform hemisphere sampling, and the full BRDF evaluated at every vertex for each wavelength.
"""

from __future__ import annotations

import math

import numpy as np

import common as C
import scenes as S
import tracer as T

ALPHA = 0.35
HALF_LENGTH_M = 25.0
DIFFUSE = np.array([0.10, 0.50, 0.30, 0.0])
F0 = np.array([0.04, 0.04, 0.60, 0.90])
SUN = T.sun_direction(30.0, 40.0)


def brdf(n, wo, wi, rho, f0):
    """(rows, wavelengths) sr^-1: rho/pi + D G F / (4 cos_i cos_o).

    Smith G1 = 2c / (c + sqrt(a2 + (1 - a2) c^2)).
    """
    h = wo + wi
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    ci, co = (wi * n).sum(1), (wo * n).sum(1)
    ch, oh = (h * n).sum(1), (h * wo).sum(1)
    a2 = ALPHA**2
    d = a2 / (math.pi * (1 + ch**2 * (a2 - 1)) ** 2)
    g = (
        4
        * ci
        * co
        / ((ci + np.sqrt(a2 + (1 - a2) * ci**2)) * (co + np.sqrt(a2 + (1 - a2) * co**2)))
    )
    schlick = f0[None, :] + (1 - f0[None, :]) * ((1 - np.clip(oh, 0, 1)) ** 5)[:, None]
    return rho[None, :] / math.pi + schlick * (d * g / (4 * ci * co))[:, None]


def oracle(n_samples: int, depth: int, rng) -> np.ndarray:
    """(2, 16, wavelengths): sun and constant-sky radiance per image column."""
    b = math.radians(60.0)
    along = np.array([[-math.cos(b), 0, math.sin(b)], [math.cos(b), 0, math.sin(b)]])
    normal = np.array([[math.sin(b), 0, math.cos(b)], [-math.sin(b), 0, math.cos(b)]])

    def other_face(face, s, y, d):
        """Does the ray from (slant position s, y) on ``face`` hit the other face, and where?"""
        p, q = s[:, None] * along[face], along[1 - face]
        # p + t d = u q in the (x, z) plane
        det = d[:, 0] * -q[:, 2] + q[:, 0] * d[:, 2]
        t = (-p[:, 0] * -q[:, 2] - q[:, 0] * p[:, 2]) / det
        u = (d[:, 0] * -p[:, 2] + d[:, 2] * p[:, 0]) / det
        y_hit = y + t * d[:, 1]
        return (t > 1e-9) & (u >= 0) & (u <= 2) & (np.abs(y_hit) <= HALF_LENGTH_M), u, y_hit

    x = (np.repeat(np.arange(16), n_samples) + rng.random(16 * n_samples)) / 8 - 1
    column = np.repeat(np.arange(16), n_samples)
    face = (x > 0).astype(int)
    s = np.abs(x) / math.cos(b)
    y = 2 * rng.random(len(x)) - 1
    wo = np.tile([0.0, 0.0, 1.0], (len(x), 1))
    weight = np.ones((len(x), len(F0)))
    total = np.zeros((2, 16, len(F0)))
    for _ in range(depth):
        n = normal[face]
        sun = np.tile(SUN, (len(x), 1))
        cos_sun = (n * sun).sum(1)
        lit = (cos_sun > 0) & ~other_face(face, s, y, sun)[0]
        value = weight[lit] * brdf(n[lit], wo[lit], sun[lit], DIFFUSE, F0) * cos_sun[lit, None]
        for k in range(len(F0)):
            total[0, :, k] += np.bincount(column[lit], value[:, k], 16)
        # uniform hemisphere about the face normal, pdf 1/(2 pi)
        cos_t, phi = rng.random(len(x)), 2 * math.pi * rng.random(len(x))
        sin_t = np.sqrt(1 - cos_t**2)
        tangent = along[face]
        bitangent = np.tile([0.0, 1.0, 0.0], (len(x), 1))
        wi = tangent * (sin_t * np.cos(phi))[:, None] + bitangent * (sin_t * np.sin(phi))[:, None]
        wi += n * cos_t[:, None]
        weight = weight * brdf(n, wo, wi, DIFFUSE, F0) * (cos_t * 2 * math.pi)[:, None]
        hit, u, y_hit = other_face(face, s, y, wi)
        for k in range(len(F0)):
            total[1, :, k] += np.bincount(column[~hit], weight[~hit, k], 16)
        face, s, y, wo = 1 - face[hit], u[hit], y_hit[hit], -wi[hit]
        weight, column, x = weight[hit], column[hit], x[hit]
    return total / n_samples


def history(seeds, spp: int, depth: int) -> np.ndarray:
    """(n_seeds, 2, 16 columns, wavelengths)."""
    surfaces = [T.Surface(T.GLOSS, 0, 1, ALPHA), T.Surface(T.GLOSS, 0, 1, ALPHA)]
    shapes, material, _, camera = S.groove(surfaces, HALF_LENGTH_M)
    scene = S.build(shapes, material, surfaces, 2)
    out = []
    # one trace per wavelength pair would hide nothing: the same paths serve all four
    for seed in seeds:
        t = T.trace(scene, camera, SUN, (S.sphere,), spp, depth, C.generator(seed))
        cubes = []
        for rho, f0 in zip(DIFFUSE, F0, strict=True):
            cubes.append(t.histories.expand(np.array([[rho], [f0]]))[..., 0])
        out.append(np.stack(cubes, -1).reshape(2, 16, 16, len(F0)).mean(1))
    return np.array(out, np.float64)


def run(n_seeds: int = 16, spp: int = 512, depth: int = 12) -> dict:
    hist = history(C.seeds(1001, n_seeds), spp, depth)
    ref = np.array(
        [oracle(spp * 16, depth, C.generator(s)) for s in C.seeds(1002, n_seeds)]
    )  # 16 rows of the image are averaged in the history columns
    se = np.sqrt((hist.var(0, ddof=1) + ref.var(0, ddof=1)) / n_seeds)
    z = (hist.mean(0) - ref.mean(0)) / se
    result = {
        "alpha": ALPHA,
        "diffuse": DIFFUSE,
        "f0": F0,
        "depth": depth,
        "n_seeds": n_seeds,
        "spp": spp,
    }
    for c, name in enumerate(("sun", "constant_sky")):
        a, b = hist[:, c].mean(1), ref[:, c].mean(1)  # image means (seeds, wavelengths)
        se_image = np.sqrt((a.var(0, ddof=1) + b.var(0, ddof=1)) / n_seeds)
        result[name] = {
            "image_mean": a.mean(0),
            "image_mean_rel_diff": a.mean(0) / b.mean(0) - 1,
            "image_mean_rel_se": se_image / b.mean(0),
            "column_z_rms": float(np.sqrt(np.mean(z[c] ** 2))),
            "column_z_max": float(np.abs(z[c]).max()),
            "noise_history_over_oracle": float(hist[:, c].std(0).mean() / ref[:, c].std(0).mean()),
        }
    return result


if __name__ == "__main__":
    C.setup()
    C.save("q5_gloss", run())
