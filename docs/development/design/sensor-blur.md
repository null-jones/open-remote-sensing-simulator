# Sensor blur (WP-1.7d)

Accepted. Its error and cause are summarised in [instrument.md](../../science/physics/instrument.md) section 7.

## 1. The footprint is already in the image
`render.tracer._camera_paths` casts every sample through `(column + jx, row + jy)`, `j` uniform on [0, 1)² (a scrambled net per pixel), all weighted equally: a box filter of exactly one pixel in the image plane (fill factor 1), no other reconstruction filter. A rendered slanted edge gives MTF 0.630 at Nyquist (sinc: 0.637). So a kernel holds diffraction, Gaussian aberrations, jitter and smear only; the system MTF is that blur times `sinc(fx) sinc(fy)`.

## 2. Method: a small kernel on each band's pixel image
Error against a 16× finer reference, rms / largest, % of the scene's contrast, over pixels the blur changes. "MTF" is the blur's own at Nyquist. (b) is Monte Carlo noise at 64 samples (it has no bias; (a) and (c) have their usual render noise besides, about 1 % here); (c2, c4) render 2× and 4× finer.

| MTF, scene | none | (a) kernel | (b) spread rays | c2 | c4 |
|---|---|---|---|---|---|
| 0.8, slanted edge | 4.1 / 7.9 | 1.7 / 3.9 | 1.9 | 1.3 / 2.4 | 0.3 / 0.7 |
| 0.8, random shapes | 2.6 / 13 | 1.0 / 7.7 | 1.7 | 0.8 / 3.3 | 0.1 / 1.1 |
| 0.8, 0.3 px lines | 3.5 / 6.0 | 2.4 / 4.7 | 2.5 | 1.7 / 2.6 | 0.1 / 0.2 |
| 0.4, slanted edge | 8.9 / 18 | 2.4 / 3.9 | 1.9 | 0.6 / 1.4 | 0.2 / 0.3 |
| 0.4, random shapes | 6.1 / 29 | 1.4 / 8.3 | 1.7 | 0.3 / 2.4 | 0.1 / 0.6 |
| 0.4, 0.3 px lines | 6.1 / 10 | 2.4 / 5.2 | 2.5 | 0.9 / 1.7 | 0.1 / 0.1 |
| 0.2, slanted edge | 11 / 25 | 1.8 / 3.4 | 1.8 | 0.3 / 0.7 | 0.1 / 0.2 |
| 0.2, random shapes | 8.3 / 39 | 1.1 / 6.4 | 1.8 | 0.1 / 1.4 | 0.1 / 0.3 |
| 0.2, 0.3 px lines | 7.1 / 13 | 2.0 / 4.2 | 2.4 | 0.5 / 0.9 | 0.0 / 0.0 |

**Chosen: (a), with non-negative taps of sum 1.** A real point spread is never negative and incoherent imaging cannot undershoot; a kernel with negative lobes (the first choice, exact at Nyquist) left stripes in the shadows beside white cars. Each kernel has the smallest largest difference of system MTF that non-negative taps allow (a linear programme), differs per band, costs almost nothing and keeps ADR-0001 (a new sensor needs no new trace).

**What that costs.** `K(1/4) <= (1 + K(1/2)) / 2` for any such kernel, so a blur narrower than about a pixel is only approached: the image is blurrier at middle frequencies and sharper at Nyquist. Largest difference of system MTF with the presets: Sentinel-2 10 m bands 0.055 (MTF at Nyquist about 0.05 above the stated), red-edge and other bands 0.025 or less; Landsat 8 0.049 (0.40 → 0.45); generic spectrometer 0.048; worst found, smear of 1.75 pixels 0.077, Gaussian of 0.4 pixels 0.056. The plan, `summary.json` and the provenance give the MTF reached beside the one stated; the run and `orss check` warn only above 0.06, or above the document's `optics.blur.mtf_tolerance`. Nothing is sharpened. A spectrometer's kernels are solved at 6 wavelengths and interpolated. Only (c) removes the gap.
- (b) is exact in the mean, but one blur serves all bands unless the path histories gain a weight channel per blur, and every change of optics re-traces. Diffraction varies: 5 µm pixels at f/8 give MTF 0.60 at 400 nm and 0.10 at 1000 nm (30 µm at f/2: 0.98 to 0.89). Labels would need their own rays.
- (c) costs 4× (16×) the transfer scratch, shading and assembly. It is prepared, not built: an integer setting `supersample` (default 1) would trace a camera of `supersample` times the pixels over the same frame and margin, build the kernels with widths `supersample` times as large, blur, then `block_mean(image, supersample × block)`. `blur_from_sensor` already takes the image's pixel size, and `SensorBlur.apply` is the only place that averages down. Labels would be averaged down too (abundance exactly; masks by majority).
- Rejected kernels: the point spread function sampled at pixel centres (MTF at Nyquist 1.25 to 2× too high) or integrated over pixels (1.2 to 1.3×); the exact band-limited kernel (same errors as (a), but about 50 pixels wide when truncated to 0.005).

**Labels stay the geometric truth of the pixel** (abundance, masks, height, shadow, surface_reflectance), not blurred, not offered twice: they say what is there, and whoever wants the sensor's mixture can rebuild the kernel from the recorded parameters (`blur_kernel`; its half width is recorded).

## 3. Frame edges and tiles
Trace `h` (the kernel's half width, usually 1 or 2) more pixels on every side with the same target and GSD, assemble, blur, crop every layer; the environment mean uses the frame only. Cost `(1 + 2h/N)²`, more with coarse bands (Sentinel-2: 11 pixels). The blur is a direct sum over the band cube, bit-identical for any strips. A blurred run's render noise differs from the unblurred one's (tiles are seeded by position). Mirroring the edge instead is free but invents scenery.

**Measured: 2 x 2 subpixels at equal total samples (WP-1.7e; not built).** 1x → 2x, 64 samples against 4 × 16. MTF and aliasing come from the kernels on the synthetic scenes of `validation/l4/blur_aliasing.py`, not from renders; aliasing is the worst single pixel in % of the scene's contrast (edge/shapes/lines). Time and memory are real runs (satellite scenes 256² pixels, car park 640×480) on a loaded machine, two seeds each, so trust CPU time over wall time.

| Case | Largest MTF difference | Worst pixel | CPU s | Wall s | Peak GB |
|---|---|---|---|---|---|
| Sentinel-2 10 m | 0.055 → 0.006 | 5.8/6.7/4.4 → 1.4/1.3/1.3 | 38→65, 32→67 | 72→130, 45→161 | 4.5→6.1 |
| Landsat 8 | 0.034 → 0.053 | 4.5/4.8/1.1 → 2.8/3.9/0.9 | 35→66, 36→70 | 70→136, 97→194 | 2.8–4.3→5.1–5.6 |
| Spectrometer | 0.048 → 0.016 | 4.6/5.9/4.2 → 1.7/1.9/2.2 | 40→74, 36→79 | 92→158, 91→230 | 3.7–4.4→6.0–7.0 |
| Car park, diffraction only | 0.011 → 0.021 | 3.1/2.9/2.5 → 2.2/2.5/1.7 | 222→216, 163→223 | 213→271, 148→235 | 3.6–4.0→6.1–6.3 |
| Car park + 0.45 px | 0.037 → 0.010 | 3.7/5.6/3.6 → 1.3/1.0/1.0 | not run | not run | not run |

| Noise after the blur, % of signal, 2x binned to 1x pixels (one pair of seeds) | rms | median-based |
|---|---|---|
| Sentinel-2 | 0.224 → 0.222 | 0.066 → 0.085 |
| Landsat 8 | 0.670 → 0.670 | 0.116 → 0.171 |
| Spectrometer | 0.429 → 0.413 | 0.035 → 0.071 |
| Car park, diffraction only | 1.51 → 1.75 | 0.36 → 0.44 |

The scientific review's own figures for Sentinel-2 10 m at a stated 0.25, image error rms / largest, % of contrast (edge; line; shapes): whole-pixel kernel 2.4/3.7; 3.0/5.7; 1.4/5.3. Kernel forced to 0.25 at Nyquist: 3.0/4.9; 2.9/4.5; 1.8/7.0, worse overall, so stated values are not lowered. 2 x finer: 0.5/1.0; 0.4/0.8; 0.3/1.2.

**Decided: not now.** It would halve the speed for a gain only the 10 m bands need; it becomes an option of the document when the tracer's loop is in Rust.

Conditions for building it: bin transfer and labels back to the image grid; add each sample group across the 2 × 2 subpixels before taking the variance; repeat these measurements with WP-1.10g (its record merging is per pixel, so it changes both cost and memory).

## 4. The sensor document
Existing: aperture, focal length, pixel pitch or GSD, altitude, integration time. There is no velocity, so smear is stated in pixels. New, optional `optics.blur`, one of:
- `mtf_at_nyquist`: system MTF (pixel included, as agencies publish it) across and along track, one number or per band id, at most 0.637; the rest is taken as Gaussian.
- `parts`: `diffraction: true` (needs the aperture; band centre), `gaussian_px`, `jitter_px`, `smear_px`. No "quality factor": a Gaussian width says the same with one meaning.

Nothing given: **no blur, and a plain warning** in the plan and the key notes; the product files are unchanged. A default would invent an instrument.
Presets:
- Sentinel-2A/B/C: MTF per band and direction measured in flight in 2025 (ESA, L1C Data Quality Report, October 2026, OMPC.CS.DQR.01.09-2026, issue 128.0, Table 9; accuracy 6 % of the value per measurement). B10 is not measured: 0.38, a representative stand-in.
- Coarser bands (`native_gsd_m`): blur, average whole blocks aligned to the frame's top left corner, repeat on the image grid; the margin completes the last blocks; noise and DN are drawn once per block, with the block's area in the solid angle; labels stay on the image grid.
- Landsat 8: derived, not published: MTF 0.41 across and 0.40 along track from a 30 m pixel, a Gaussian (0.30 and 0.17 px) and 0.85 px smear (integration time, https://www.usgs.gov/landsat-missions/spatial-performance-landsat-8-instruments) fitted to an edge slope of 0.030 per metre (USGS, Choate, Landsat 9 along track; 0.032 to 0.035 across). The pan band assumes the same optics and half the smear: 0.41 and 0.51, rendered with a 30 m footprint.
- Generic spectrometer (synthetic): `parts`, diffraction and 0.3 px Gaussian, illustrative.

## 5. Checks
Done (`tests/instrument/test_psf*.py`): slanted edge within 3 % of the kernel's MTF at Nyquist on an exact and on a rendered edge, and within 0.06 of the stated one; a step stays within its two sides (ISO 12233 with the edge's position known); sum and uniform scene to rounding; no dark border; bit-identical strips; diffraction against the overlap of two discs, pixel, smear and Gaussian against integrals of their spreads. Through whole runs (`tests/services/run/test_blurred_runs.py`): the slanted edge, a uniform scene, strips and tile order, coarse blocks, DN.

## 6. What changes, and the record
No `optics.blur`: bit-identical to today. With it: radiance, toa_reflectance, dn, saturated, quicklook and the sampling-noise layers (blurred group by group) change; labels change only by render noise. Presets that gain a blur change their results. Provenance records the source, each band's parameters, MTF at Nyquist stated and had, the kernel's largest difference and half width, and the margin; `summary.json` the MTF stated and had; the image's rows are taken as along track, whatever the camera's heading.

The blur is applied in `services/run/pipeline.py` (`_assemble_blurred`, `_blur_noise`, `_blur_record`) and `spatial.py`; a run without blur takes the code path it took before. The live preview does not apply it.
