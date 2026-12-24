# Gas absorption, solar spectrum and reference data (survey, 2026-12-21)

Web survey, pages read only. "Unconfirmed" means it was seen only in a search result or inferred.

## Decision

**Build our own absorption table from HITRAN lines instead of installing libRadtran.** Offline, compute line-by-line cross-sections with SASKTRAN2 (MIT, wheels for Apple silicon and Linux) and check them with HAPI (MIT). Reduce each narrow spectral cell to a few representative wavenumbers with weights (the idea behind REPTRAN, our own fit). At run time, with NumPy and SciPy only, look up layer optical depth per point, solve with the discrete-ordinates backend, and average to bands last. Every point is monochromatic, so sun, down-path and up-path products are formed before averaging, as ADR-0001 requires. libRadtran (GPL, compiled) stays an optional external check.

HAPI2LIBIS (GMD 2025) is close precedent: line-by-line at 0.01 cm-1 and REPTRAN fine agreed after a 0.3 nm slit. It also found outliers up to 50% from interpolating between atmospheres, so interpolate in pressure and temperature on a designed grid and test the error.

## Terms that limit us

| Item | Terms found | Consequence |
|---|---|---|
| HITRAN lines | Free, needs an account and API key; no redistribution terms found | Never commit line lists. Decided by the owner on 2026-12-23: the calculated table is published with its citation ([the data set-up design](../../development/design/data-setup.md)). Asking HITRAN is still open for HITRAN |
| MT_CKD water-vapour continuum | "for scientific and research purposes only"; commercial products need consent | Optional file the user fetches; never in the package. Products record its absence |
| TSIS-1 HSRS v2 solar spectrum (doi:10.25980/ta3f-7h90) | CC BY 4.0 (LASP LISIRD, tab Acknowledgments, read 2026-12-23; an earlier version of this table said none was found) | Passed on unchanged in `data-v1`. Best quality: 0.3% over 460-2365 nm; vacuum wavelengths |
| Eradiate absorption tables, AER line file | No terms, and research only | Not used |
| `sasktran2_ext` | No licence found | Not used |

At the time of this research no solar spectrum was confirmed redistributable. Since then TSIS-1 HSRS was found to be CC BY 4.0 (2026-12-23), and ORSS brings it ([the data set-up design](../../development/design/data-setup.md)); the synthetic sun remains for when there is no file.

## Accuracy to expect

Water-vapour continuum models differ by up to about 5 to 6% in near-infrared transmittance (unconfirmed), and measurements suggest MT_CKD 3.2 is several times too weak in the 2.1 um window (AMT 13, 2335, 2020). Agreement of 1 to 2% with a reference model there does not mean 1 to 2% physical accuracy.

## Reference values and the first real-image check

- No usable published table of band-by-band gas transmittance was found: computed references are needed. HAPI against SASKTRAN2 tests our numerics, not the spectroscopy, since both use HITRAN.
- AFGL standard atmospheres (AFGL-TR-86-0110) are marked approved for public release (unconfirmed): transcribe from the report and cite it. The `joseki` package is LGPL: do not copy from it.
- **Gobabeb, Namibia, with Sentinel-2 L1C** is the best first comparison: HYPERNETS (CC BY 4.0, Zenodo 15710647, 6.7 GB) and RadCalNet (free, registration needed) both measure there, and a published study agreed within about 4 to 5% in most bands (Frontiers in Remote Sensing, 10.3389/frsen.2024.1323998). Use about 5% in window bands as the pass level.
