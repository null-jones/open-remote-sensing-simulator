# Sensor blur (WP-1.7d)

Accepted. Its error and cause are summarised in [instrument.md](../physics/instrument.md) section 7.

## 1. The footprint is already in the image
`render.tracer._camera_paths` casts every sample through `(column + jx, row + jy)`, `j` uniform on [0, 1)² (a scrambled net per pixel), all weighted equally: a box filter of exactly one pixel in the image plane (fill factor 1), no other reconstruction filter. A rendered slanted edge gives MTF 0.630 at Nyquist (sinc: 0.637). So a kernel holds diffraction, Gaussian aberrations, jitter and smear only; the system MTF is that blur times `sinc(fx) sinc(fy)`.

## 2. Method: a small kernel on each band's pixel image
Error against a 16× finer reference, rms / largest, % of the scene's contrast, over pixels the blur changes. "MTF" is the blur's own at Nyquist. (b) is Monte Carlo noise at 64 samples (it has no bias; (a) and (c) have their usual render noise besides, about 1 % here); (c2, c4) render 2× and 4× finer.

| MTF, scene | none | (a) kernel | (b) spread rays | c2 | c4 |
|---|---|---|---|---|---|
| 0.8, slanted edge | 3.7 / 7.8 | 1.7 / 4.1 | 1.9 | 1.2 / 2.7 | 0.3 / 0.6 |
| 0.8, random shapes | 2.6 / 14 | 1.0 / 8.2 | 1.7 | 0.5 / 5.1 | 0.1 / 1.4 |
| 0.8, 0.3 px lines | 3.8 / 8.0 | 2.6 / 5.9 | 2.5 | 1.9 / 4.2 | 0.2 / 1.2 |
| 0.4, slanted edge | 7.9 / 16 | 2.0 / 4.4 | 1.9 | 0.6 / 1.4 | 0.1 / 0.2 |
| 0.4, random shapes | 6.1 / 29 | 1.1 / 8.3 | 1.7 | 0.3 / 2.8 | 0.0 / 0.6 |
| 0.4, 0.3 px lines | 6.6 / 13 | 2.7 / 5.9 | 2.5 | 0.9 / 2.3 | 0.1 / 0.5 |
| 0.2, slanted edge | 10 / 24 | 1.6 / 3.3 | 1.8 | 0.3 / 0.7 | 0.0 / 0.1 |
| 0.2, random shapes | 8.2 / 39 | 0.9 / 6.3 | 1.8 | 0.2 / 1.6 | 0.0 / 0.3 |
| 0.2, 0.3 px lines | 7.7 / 15 | 2.2 / 4.7 | 2.4 | 0.5 / 1.4 | 0.0 / 0.3 |

**Recommend (a).** It is exact at zero and Nyquist, within 0.03 elsewhere, differs per band, costs almost nothing, and keeps ADR-0001 (a new sensor needs no new trace). Its error is the pixel image's aliasing, which no kernel on pixel values can remove.
- (b) is exact in the mean, but one blur serves all bands unless the path histories gain a weight channel per blur, and every change of optics re-traces. Diffraction varies: 5 µm pixels at f/8 give MTF 0.60 at 400 nm and 0.10 at 1000 nm (30 µm at f/2: 0.98 to 0.89). Labels would need their own rays.
- (c) costs 4× (16×) the transfer scratch, shading and assembly. It is prepared, not built: an integer setting `supersample` (default 1) would trace a camera of `supersample` times the pixels over the same frame and margin, build the kernels with widths `supersample` times as large, blur, then `block_mean(image, supersample × block)`. `blur_from_sensor` already takes the image's pixel size, and `SensorBlur.apply` is the only place that averages down. Labels would be averaged down too (abundance exactly; masks by majority).
- Rejected kernels: the point spread function sampled at pixel centres (MTF at Nyquist 1.25 to 2× too high) or integrated over pixels (1.2 to 1.3×); the exact band-limited kernel (same errors as (a), but about 50 pixels wide when truncated to 0.005).

**Labels stay the geometric truth of the pixel** (abundance, masks, height, shadow, surface_reflectance), not blurred, not offered twice: they say what is there, and whoever wants the sensor's mixture can apply the recorded kernel to them.

## 3. Frame edges and tiles
Trace `h` (the kernel's half width, 4 to 6 for the cases above) more pixels on every side with the same target and GSD, assemble, blur, crop every layer; the environment mean uses the frame only. Cost `(1 + 2h/N)²`: at h = 6, +20 % for N = 128, +10 % for 256, +2 % for 1024. The blur is a direct sum over the band cube, bit-identical for any strips. A blurred run's render noise differs from the unblurred one's (tiles are seeded by position). Mirroring the edge instead is free but invents scenery. Negative values (kernel lobes beside something dark) are set to 0 and counted.

## 4. The sensor document
Existing: aperture, focal length, pixel pitch or GSD, altitude, integration time. There is no velocity, so smear is stated in pixels. New, optional `optics.blur`, one of:
- `mtf_at_nyquist`: system MTF (pixel included, as agencies publish it) across and along track, one number or per band id, at most 0.637; the rest is taken as Gaussian.
- `parts`: `diffraction: true` (needs the aperture; band centre), `gaussian_px`, `jitter_px`, `smear_px`. No "quality factor": a Gaussian width says the same with one meaning.

Nothing given: **no blur, and a plain warning** in the plan and the key notes; the product files are unchanged. A default would invent an instrument.
Presets:
- Sentinel-2A/B/C: 0.25 at each band's own pixel size for the 10 and 20 m bands, representative within ESA's requirement of 0.15 to 0.3 (SentiWiki "S2 Mission", https://sentiwiki.copernicus.eu/web/s2-mission), not measured; 60 m bands (only an upper limit, 0.45) no optical blur, warned. Gascon et al. 2017 (doi:10.3390/rs9060584, §4.3.7) reports in-flight values only as figures.
- Coarser bands (`native_gsd_m`): blur, average whole blocks aligned to the frame's top left corner, repeat on the image grid; the margin completes the last blocks; noise and DN are drawn once per block, with the block's area in the solid angle; labels stay on the image grid.
- Landsat 8: smear only (0.85 of a sample: the multispectral detectors integrate about 85 % of the sample time, https://www.usgs.gov/landsat-missions/spatial-performance-landsat-8-instruments; 0.425 image pixels for the 15 m pan band). Its optical blur is not known to us, so images are sharper than real, and the run says so. The pan band is rendered with a 30 m footprint.
- Generic spectrometer (synthetic): `parts`, diffraction and 0.3 px Gaussian, illustrative.

## 5. Checks
Done (`tests/instrument/test_psf*.py`): slanted edge within 3 % of the system MTF at Nyquist on an exact and on a rendered edge (ISO 12233 with the edge's position known); sum and uniform scene to rounding; no dark border; bit-identical strips; diffraction against the overlap of two discs, pixel, smear and Gaussian against integrals of their spreads. Step 2 adds the same edge through a whole run and DN from the blurred radiance.

## 6. What changes, and the record
No `optics.blur`: bit-identical to today. With it: radiance, toa_reflectance, dn, saturated, quicklook and the sampling-noise layers (blurred group by group) change; labels change only by render noise. Presets that gain a blur change their results. Provenance and `summary.json` record the source, each band's parameters, MTF at Nyquist and kernel, the margin and the clipped count; rows are taken as along track (heading 0).

Step 2 would touch: `instrument/spec/models.py` (`Optics`, `SensorSpec._check`), `schemas/`, the presets, a `blur_models_from_spec` in `instrument`; `services/run/plan.py` (`RunPlan`, `plan_run`, `_view`), `estimate.py` (`estimate_run`), `pipeline.py` (`_render`, `_assemble`, `_noise`, `_provenance`, `_write`), `notes.py`. `_assemble` would call `band_photon_radiance`, `apply_blur`, `detect_block` in place of `simulate_dn_block` when blurring. The renderer is not touched.
