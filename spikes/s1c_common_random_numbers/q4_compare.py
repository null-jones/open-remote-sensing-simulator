"""Q4: monochrome transfer values (assembled into the 14 bands with the sun spectrum) vs S1b's spectral-variant film, same scene, same seeds.

Usage: python q4_compare.py            (reads outputs/q2_*.npz written by q2_noise.py and q2_spectral.py)
z = (m_mono - m_spectral) / sqrt(se_mono^2 + se_spectral^2) per pixel and band (64 seeds each, independent renders).
Also reports the image-mean relative difference per band and its z. The band values are the film-like quantity sum_i A_ji K_i
(integral of R_j E K dl, W m-2 sr-1 after the sun spectrum is applied: E is W m-2 nm-1 and R_j integrates over nm).
"""

from __future__ import annotations

import math

import numpy as np

import s1lib


def main() -> None:
    rows = []
    for mono_tag in ("metal_ad_mono", "scalar_rgb"):
        for samp in ("independent", "stratified"):
            for spp in (256, 1024):
                f1 = s1lib.OUTPUT_DIR / f"q2_{mono_tag}_B2_{samp}_{spp}.npz"
                f2 = s1lib.OUTPUT_DIR / f"q2_scalar_spectral_B2_{samp}_{spp}.npz"
                if not (f1.exists() and f2.exists()):
                    continue
                a, b = np.load(f1), np.load(f2)
                if "band_mean" not in a or "band_mean" not in b:
                    continue
                m1, s1 = a["band_mean"].astype(float), a["band_se"].astype(float)
                m2, s2 = b["band_mean"].astype(float), b["band_se"].astype(float)
                z = (m1 - m2) / np.sqrt(s1**2 + s2**2)
                im1, im2 = m1.mean(axis=(0, 1)), m2.mean(axis=(0, 1))
                ise = np.sqrt((s1**2).sum(axis=(0, 1)) + (s2**2).sum(axis=(0, 1))) / (m1.shape[0] * m1.shape[1])
                zi = (im1 - im2) / ise
                row = {
                    "mono_variant": mono_tag,
                    "sampler": samp,
                    "spp": spp,
                    "pixel_band_z_rms": float(math.sqrt(np.mean(z**2))),
                    "pixel_band_max_abs_z": float(np.abs(z).max()),
                    "fraction_beyond_4": float(np.mean(np.abs(z) > 4)),
                    "image_mean_max_abs_rel_diff": float(np.max(np.abs(im1 / im2 - 1))),
                    "image_mean_max_abs_z_independent_pixels_bound": float(np.abs(zi).max()),
                    "mono_vs_oracle_image_mean_max_rel": float(
                        np.max(np.abs(im1 / a["band_expected"].astype(float).mean(axis=(0, 1)) - 1))
                    ),
                    "spectral_vs_oracle_image_mean_max_rel": float(
                        np.max(np.abs(im2 / b["band_expected"].astype(float).mean(axis=(0, 1)) - 1))
                    ),
                }
                rows.append(row)
                print(row)
    s1lib.write_json("q4_compare.json", {"rows": rows})


if __name__ == "__main__":
    main()
