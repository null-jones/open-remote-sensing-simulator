"""Summarise the A and B outputs into compact tables (outputs/summary_a.csv, outputs/summary_b.csv).

Usage:
    uv run --project spikes/s1b_spectral_sky_texture python spikes/s1b_spectral_sky_texture/summarize.py

Variance figure of merit: per-sample relative standard deviation
    sigma_1 = (worst-band relative SE of the seed mean) * sqrt(total samples),
so the number of samples for a 1 % relative SE on the plate mean is (sigma_1 / 0.01)^2 and the
wall time for it is that times the measured us/sample (all cores of the M2 for C++ mechanisms;
see cpu_s_per_wall_s for how many cores were actually busy).
"""

from __future__ import annotations

import csv
import json
import math

import s1lib


def _load(stem: str) -> tuple[dict, list[dict]] | None:
    jp, cp = s1lib.OUTPUT_DIR / f"{stem}.json", s1lib.OUTPUT_DIR / f"{stem}.csv"
    if not jp.exists() or not cp.exists():
        return None
    with cp.open() as f:
        return json.loads(jp.read_text()), list(csv.DictReader(f))


def summary_a() -> None:
    rows = []
    for mech in ("constant", "directional", "dome", "pyemitter"):
        for variant in ("scalar_spectral", "metal_ad_spectral"):
            loaded = _load(f"a_{mech}_{variant}")
            if loaded is None:
                continue
            meta, bands = loaded
            for case, res in meta["results"].items():
                cb = [b for b in bands if b["case"] == case]
                worst_rel_se = max(float(b["rel_se"]) for b in cb)
                sigma_1 = worst_rel_se * math.sqrt(res["samples"])
                n_1pct = (sigma_1 / 0.01) ** 2
                rows.append(
                    [
                        mech,
                        variant,
                        case,
                        res["samples"],
                        res["max_abs_rel_err_continuous"],
                        res["max_abs_rel_err_discretised"],
                        res["max_abs_z_continuous"],
                        res["max_abs_z_discretised"],
                        worst_rel_se,
                        sigma_1,
                        res["us_per_sample"],
                        res.get("cpu_s_per_wall_s", float("nan")),
                        n_1pct * res["us_per_sample"] * 1e-6,
                    ]
                )
    s1lib.write_csv(
        "summary_a.csv",
        [
            "mechanism",
            "variant",
            "case",
            "samples",
            "max_abs_rel_err_continuous",
            "max_abs_rel_err_discretised",
            "max_abs_z_continuous",
            "max_abs_z_discretised",
            "worst_band_rel_se",
            "per_sample_rel_sd",
            "us_per_sample",
            "cpu_s_per_wall_s",
            "wall_s_for_1pct_rel_se_of_plate_mean",
        ],
        rows,
    )


def summary_b() -> None:
    rows = []
    for mech in ("chain", "bitplane", "geometry", "pytexture"):
        for variant in ("scalar_spectral", "metal_ad_spectral"):
            loaded = _load(f"b_{mech}_{variant}")
            if loaded is None:
                continue
            meta, _ = loaded
            for case, r in meta["results"].items():
                rows.append(
                    [
                        mech,
                        variant,
                        case,
                        r["samples"],
                        r["n_mixed_pixels"],
                        r["pixel_z_rms_all_bands"],
                        r["pixel_z_max_all_bands"],
                        r["fraction_pixels_abs_z_gt_3"],
                        r["pixel_rel_se_median"],
                        r["image_mean_rel_err_max"],
                        r["image_mean_z_max"],
                        r["us_per_sample"],
                        r.get("cpu_s_per_wall_s", float("nan")),
                    ]
                )
    s1lib.write_csv(
        "summary_b.csv",
        [
            "mechanism",
            "variant",
            "case",
            "samples",
            "n_mixed_pixels",
            "pixel_z_rms",
            "pixel_z_max",
            "fraction_pixel_bands_abs_z_gt_3",
            "pixel_rel_se_median",
            "image_mean_max_abs_rel_err",
            "image_mean_max_abs_z",
            "us_per_sample",
            "cpu_s_per_wall_s",
        ],
        rows,
    )


if __name__ == "__main__":
    summary_a()
    summary_b()
    print((s1lib.OUTPUT_DIR / "summary_a.csv").read_text())
    print((s1lib.OUTPUT_DIR / "summary_b.csv").read_text())
