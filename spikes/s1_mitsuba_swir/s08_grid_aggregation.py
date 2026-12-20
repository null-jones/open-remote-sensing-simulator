"""Rendering narrow box channels and applying response functions afterwards (review item A2).

Part 1, noise. The case-4a plate (uniform pixels, independent sampler, 64x64 px, 1024 spp)
is rendered two ways:
  direct      a specfilm whose channels are the N target Gaussian responses (tiling bands);
  aggregated  a specfilm of contiguous boxes of width w covering every response's support,
              then film_j ~= sum_k rbar_jk * box_k, where rbar_jk is the mean of R_j over box k.
Per-box noise is large, but the response-weighted sum of boxes has about the same variance
as rendering the response directly, because both spend the same samples on R_j's support.
Configurations: N = 30 from 5 nm boxes, N = 200 from 2.5 nm boxes. Metric: median over bands
of the per-pixel relative noise; also the image-mean relative error against the closed form
(the aggregation error from within-box variation of R_j is small but not zero).

Part 2, a hard limit: a specfilm with too many channels cannot be developed in
scalar_spectral. Each channel is a float32 field of one record (plus the weight channel), and
Struct records are capped at 4095 bytes, i.e. at most 1022 response channels. Tried with
1022, 1023 and 2100 one-nanometre boxes (2100 = a 1 nm grid over 400-2500 nm).

Output: outputs/08_grid_aggregation_<variant>.json
Run:    uv run --project spikes/s1_mitsuba_swir python spikes/s1_mitsuba_swir/s08_grid_aggregation.py
"""

from __future__ import annotations

import itertools
import math
import sys

import mitsuba as mi
import numpy as np

import s1lib

SIZE_PX = 64
SPP = 1024
INCIDENCE_DEG = 35.0
BASE_SEED = 801


def box_bandset(lo_nm: float, hi_nm: float, width_nm: float) -> s1lib.BandSet:
    edges = s1lib.regular_grid_nm(lo_nm, hi_nm, width_nm)
    srfs = tuple(s1lib.TabulatedSpectrum(np.array([a, b]), np.ones(2)) for a, b in itertools.pairwise(edges))
    names = tuple(f"box_{i:04d}" for i in range(len(srfs)))
    return s1lib.BandSet(names, 0.5 * (edges[:-1] + edges[1:]), np.full(len(srfs), width_nm), srfs)


def mean_over_boxes(srf: s1lib.TabulatedSpectrum, boxes: s1lib.BandSet) -> np.ndarray:
    """rbar_jk: mean of R_j over each box (exact for piecewise-linear R_j)."""
    return np.array([s1lib.integrate_product(box, [srf]) / s1lib.srf_integral_nm(box) for box in boxes.srfs])


def render(bands: s1lib.BandSet, seed: int) -> np.ndarray:
    rho = s1lib.plate_reflectance_spectrum()
    e = s1lib.solar_like_irradiance_spectrum()
    sc = mi.load_dict(s1lib.plate_scene_dict(bands, rho, e, INCIDENCE_DEG, SIZE_PX, SIZE_PX))
    return s1lib.render_band_images(sc, SPP, seed)


def noise(img: np.ndarray) -> float:
    m = img.reshape(-1, img.shape[2])
    return float(np.median(m.std(axis=0, ddof=1) / m.mean(axis=0)))


def part1() -> list[dict]:
    rho = s1lib.plate_reflectance_spectrum()
    e = s1lib.solar_like_irradiance_spectrum()
    cos_t = math.cos(math.radians(INCIDENCE_DEG))
    seeds = s1lib.derive_seeds(BASE_SEED, 4)
    out = []
    for i, (n, width) in enumerate([(30, 5.0), (200, 2.5)]):
        target = s1lib.tiling_bandset(n)
        lo = width * math.floor(min(s.min_nm for s in target.srfs) / width)
        hi = width * math.ceil(max(s.max_nm for s in target.srfs) / width)
        boxes = box_bandset(lo, hi, width)
        expected = np.array([s1lib.integrate_product(s, [rho, e]) for s in target.srfs]) * cos_t / math.pi
        direct = render(target, seeds[2 * i])
        box_img = render(boxes, seeds[2 * i + 1])
        weights = np.array([mean_over_boxes(s, boxes) for s in target.srfs])  # (N, K)
        aggregated = box_img @ weights.T  # (H, W, N)
        rec = {
            "n_bands": n,
            "box_width_nm": width,
            "n_boxes": len(boxes),
            "noise_direct": noise(direct),
            "noise_aggregated": noise(aggregated),
            "noise_single_box_median": noise(box_img),
            "max_abs_rel_err_direct": float(np.max(np.abs(direct.mean(axis=(0, 1)) / expected - 1))),
            "max_abs_rel_err_aggregated": float(np.max(np.abs(aggregated.mean(axis=(0, 1)) / expected - 1))),
            "seeds": [seeds[2 * i], seeds[2 * i + 1]],
        }
        print(rec)
        out.append(rec)
    return out


def part2() -> dict:
    results = {}
    for n in (1022, 1023, 2100):
        boxes = box_bandset(400.0, 400.0 + n, 1.0)
        film = {"type": "specfilm", "width": 2, "height": 2, "component_format": "float32", "rfilter": {"type": "box"}}
        film.update(boxes.specfilm_entries())
        try:
            sc = mi.load_dict(
                {
                    "type": "scene",
                    "integrator": {"type": "path"},
                    "sensor": {"type": "perspective", "film": film},
                    "emitter": {"type": "constant", "radiance": {"type": "uniform", "value": 1.0}},
                }
            )
            img = s1lib.render_band_images(sc, 4, 0)
            results[str(n)] = f"ok: tensor shape {list(img.shape)}"
        except Exception as exc:  # noqa: BLE001 - recording the exact error is the point
            results[str(n)] = f"{type(exc).__name__}: {str(exc).strip().splitlines()[-1][:300]}"
        print(n, results[str(n)])
    return results


def main(argv: list[str]) -> int:
    variant = argv[1] if len(argv) > 1 else "scalar_spectral"
    mi.set_variant(variant)
    payload = {"environment": s1lib.environment_info(), "spp": SPP, "size_px": SIZE_PX}
    payload["aggregation"] = part1()
    payload["channel_limit"] = part2()
    s1lib.write_json(f"08_grid_aggregation_{variant}.json", payload)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
