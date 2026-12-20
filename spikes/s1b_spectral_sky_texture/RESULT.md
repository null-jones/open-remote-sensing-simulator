# Spike S1b (WP-0.3): spectral sky and spatially varying spectral materials in stock Mitsuba 3

**Verdict.**

- **A. Spectral sky.** Stock Mitsuba 3.9.1 has no built-in emitter for a sky that varies with both direction and wavelength across 400–2500 nm:
  - `envmap` is sRGB-upsampled and multiplied by D65, so it is exactly 0 beyond 830 nm.
  - `sunsky` stops at 720 nm.
  - `constant` is uniform over direction.

  Four routes work, each checked against closed forms in 14 bands from 420 to 2480 nm (10 of them beyond 830 nm):
  - **A Python-registered emitter, `orss_tabulated_sky`** (`sky.py`), is the only exact one. It handles any tabulated L(μ, φ, λ), occlusion and a separate sun. Every case agrees within 0.34% in every band, and there is no detectable bias.
  - **Its cost is the problem.** It runs at 33–69 µs per sample in `scalar_spectral`, against 0.3–0.9 µs for the C++ mechanisms. That is about 100× slower, because Python plugin calls hold the GIL and the renderer runs on about one core.
  - **On Metal it is fast when it compiles** (0.2 µs per sample). But kernel compilation stalls indefinitely for some scene and sample-count combinations, so it is not usable there.
  - **The C++-only alternatives are each correct for what they represent, and each has a limitation that matters for WP-1.5:**
    - a `directional`-emitter quadrature is exact in open terrain, but quantises sky occlusion: 35–40% error at the bottom of a 45° well with 32 nodes;
    - a mesh dome of `area` patches handles occlusion, but blocks the directional sun, and anything outside it, including the camera;
    - `constant` is exact, but uniform only.
- **B. Spatially varying spectral reflectance.** Stock Mitsuba can do it, exactly and with linear sub-pixel mixing, by three routes:
  - **Geometry split:** one mesh per material.
  - **`blendbsdf` trees** whose weights are nearest-filtered 1-channel bitmaps.
  - **A Python-registered spectral index texture.**

  For the same seeds and spp all three give **the same image to within 5 × 10⁻⁶** (float32 rounding of different intersection code; `chain` and `bitplane` are bit-identical on the CPU). All pass B1 (pure regions), B2 (pixels straddling up to 25 partial texels of 6 materials) and B3 (a brightness map times a material index) per band and per pixel. Pixel z-scores have RMS 1.06–1.10, against 1.07 expected for t₁₅.

  Cost against the number of spectra K (B4):
  - Geometry split costs the same per sample at K = 4 and at K = 1024 (0.22–0.27 µs).
  - `blendbsdf` trees grow linearly in K: 31 µs per sample for a chain at K = 1024.
  - The Python texture is flat in K but costs about 24 µs per sample in scalar, and is fast and stable on Metal.

  **Bilinear filtering of an index map corrupts the result:** 9–10% error in the image mean and up to 55% per pixel. Index maps must be nearest-filtered.
- **C. Recommendation.** Use the geometry split for materials, with a per-face scalar attribute plus `blendbsdf` for brightness. Use the Python tabulated sky emitter as the reference sky, with its oracle tests.

  For production throughput, port the two Python plugins (about 300 lines in total) to C++. Spike S1c should first check whether a plugin can be compiled out of tree against the PyPI wheel, which ships headers and a CMake package. Until then, a dome or a directional quadrature can stand in for the sky where their limits are acceptable.

All numbers below come from the scripts and committed outputs in this directory. Machine: Apple M2, macOS, Python 3.12, `mitsuba==3.9.1`, `drjit==1.5.0` (pinned in `uv.lock`, the same versions as S1).

```bash
bash spikes/s1b_spectral_sky_texture/run_all.sh [cpu|metal|probes|all]   # regenerates every output
uv run --project spikes/s1b_spectral_sky_texture pytest spikes/s1b_spectral_sky_texture/tests -m slow
```

| Script | Question | Output |
|---|---|---|
| `a0_probes.py` | which stock sky emitters reach the SWIR; pitfalls; Python emitter on Metal; determinism | `outputs/a0_probes.json` |
| `a_sky_checks.py MECH VARIANT` | A1–A4 for `constant`, `directional`, `dome`, `pyemitter` | `outputs/a_{mech}_{variant}.{csv,json}` |
| `a_metal_pyemitter_cases.py` | A1–A4, Python emitter on Metal, one process per case | `outputs/a_pyemitter_metal_ad_spectral.{csv,json}` |
| `b_material_checks.py MECH VARIANT` | B1–B3 and bilinear corruption for `chain`, `bitplane`, `geometry`, `pytexture` | `outputs/b_{mech}_{variant}.{csv,json}` |
| `b4_scaling.py VARIANT` | B4: time and memory against K | `outputs/b4_scaling_{variant}.{csv,json}` |
| `c_recommended.py` | C: the recommended mechanisms, self-checking | `outputs/c_recommended.json` |
| `summarize.py` | cross-mechanism tables | `outputs/summary_{a,b}.csv` |
| `tests/test_sky_a2_slow.py`, `tests/test_material_b2_slow.py` | A2 and B2 at low sample counts | pytest, `slow` |
| `sky.py`, `material.py`, `s1lib.py` | mechanisms, oracles, helpers (`s1lib.py` is copied unchanged from S1) | n/a |

**Conventions** (shared with S1):
- **Film value.** `film_j = ∫ R_j(λ) L(λ) dλ` in W m⁻² sr⁻¹, for tabulated SRFs R_j with peak 1.
- **Bands.** 14 Gaussian bands, FWHM 20 nm, centres 420, 578.5, ..., 2480 nm.
- **Spectra.** All scene spectra are `regular` tables on a 5 nm grid. Expected values are integrated exactly with `s1lib.integrate_product`, which is exact for products of piecewise-linear tables.
- **Statistics.** Statistics come from independent seeds 0..K−1 with the `independent` sampler. SE = sample SD over seeds / √K, and z = (rendered − expected) / SE.
- **Correlated z-scores.** One camera sample carries 4 wavelengths, ¼ of the SRF-sum CDF apart. With 14 equal bands, bands j and j + 7 always share a draw. The 14 z-scores are therefore about 7 independent values, often fewer, and visibly repeat with period 7. A maximum |z| over 14 bands is not a 14-way maximum.

---

## A. Spectral sky

### A.0 What exists in stock Mitsuba (probes)

Evidence: `a0_probes.py` → `outputs/a0_probes.json`, plus source reading of v3.9.1. A plate with ρ = 0.5 sits under a "white" sky (L = 1 at all λ), so the ideal ratio film_j / (ρ ∫R_j) is 1.

[[A0_TABLE]]

Mechanisms for an L(direction, λ) sky:

| # | Mechanism | Works beyond 830 nm? | Direction dependence | Notes |
|---|---|---|---|---|
| 1 | `constant` + `regular` spectrum | yes | none | Uniform-sphere sampling: half the samples go below the horizon. |
| 2 | Dome of flat triangle patches, each a mesh with an `area` emitter and its own `regular` spectrum (`sky.dome_patches`, `dome_meshes`) | yes | piecewise constant per patch | One emitter per patch. The dome is a real surface: it occludes the directional sun and the camera if the camera is outside (A4). Needs an explicit black BSDF; see pitfalls. |
| 3 | Quadrature of `directional` emitters, E_i = L(ω_i, λ) w_i (`sky.sky_quadrature`) | yes | N delta directions | Exact unoccluded when L is a low-order polynomial in μ. Occlusion is all-or-nothing per node (A3). Needs `sampling_weight` in common units with the sun (see A4). |
| 4 | Python-registered environment emitter `orss_tabulated_sky` (`sky.register_tabulated_sky_emitter`) | yes | trilinear in (μ, φ, λ) | Exact for the tabulated sky. Alias-table importance sampling over (μ, φ) cells. Scalar: works, slow, GIL-bound. Metal: compile stalls. |
| 5a | `envmap` (RGB bitmap or its 4-channel spectral `data` tensor) | **no**: exactly 0 | yes | `envmap.cpp` evaluates `srgb_model_eval(coeff) × scale × D65`, and D65 is 0 beyond 830 nm. Even sigmoid coefficients that give a flat 1 reproduce D65's shape. |
| 5b | `sunsky` | **no**: 0 beyond 720 nm | yes | Tabulates 11 wavelengths at 320–720 nm (`sunsky.h`: `WAVELENGTH_COUNT = 11`, step 40). |
| 5c | A second environment emitter (for example `constant` + Python sky) | n/a | n/a | `Scene` throws "Only one environment emitter can be specified per scene": the whole sky must be one emitter. |

Not tried: a `null`-BSDF dome, which camera rays pass through but which still blocks shadow rays in `path`, and band-by-band rendering in a mono variant with an RGB `envmap` (see Limitations).

### A.1–A.4 Closed-form checks

**Scene** (`a_sky_checks.py`):
- **Plate:** Lambertian, ρ(λ) = S1's plate reflectance (0.20–0.61), normal +z, 20 m × 20 m.
- **Camera:** orthographic, nadir, 16 × 16 px. It views 2 m × 2 m for open cases and 1 cm × 1 cm at the centre of the well floor.
- **Integrator and sampler:** `path` (unlimited depth), `independent` sampler, box filter.
- **Sky:** L(θ, λ) = L0(λ)(1 + a(λ) cos θ).
  - L0 = 0.08 (450/λ)³ + 0.004 − 0.003 G(1380, 30) − 0.0035 G(1870, 40), in W m⁻² sr⁻¹ nm⁻¹. This is a λ⁻³ blue sky with two absorption dips: 0.08 at 450 nm and 4.3 × 10⁻³ at 2500 nm. G(c, s) is a unit-height Gaussian.
  - a(λ) is 0 for A1 (uniform) and 1.5 for A2-separable. For A2-non-separable it falls linearly from +2.0 at 400 nm to −0.6 at 2500 nm: zenith-bright in the blue, horizon-bright in the SWIR, crossing 0 at 1015 nm.
- **Sun** (A4): S1's solar-like irradiance, 1.79 W m⁻² nm⁻¹ at 500 nm.

**Closed forms.** The reflected film value is film_j = (1/π) ∫ R_j ρ E dλ, with E = E_sky + E_sun:

| Case | Geometry | E_sky(λ) | Derivation |
|---|---|---|---|
| A1 | open horizontal plate, uniform sky | π L0 | ∫ L cos θ dω over the hemisphere = π L |
| A2 | open horizontal plate | π L0 (1 + 2a/3) | 2π L0 ∫₀¹ (1 + aμ) μ dμ = 2π L0 (½ + a/3) |
| A2_azimuth | plate tilted 40° about y, sky with an azimuthal lobe L0(1 + aμ)(1 + c(λ) sin θ cos(φ − 30°)), c = 0.8 → 0.2 | Σ_knots W_knot L_knot(λ) | The weights W are integrals of the bilinear angular basis × max(0, n·ω), computed by a 2048 × 4096 midpoint rule (error about 3 × 10⁻⁶, `sky.knot_weights_tilted_plate`). Below the horizon the sky is 0. |
| A3 | floor centre of a black, open cylindrical well, radius 1 m, depth 1 m: the visible sky is the cone θ < α = 45° | 2π L0 [(1 − μ0²)/2 + a(1 − μ0³)/3], μ0 = cos α | the A2 integral from μ0 to 1; uniform sky: π L0 sin²α |
| A4_open / A4_lit / A4_shadow | open plate / well / well, with a directional sun at 35° / 30° / 60° zenith | E_sky as above; E_sun = E_s cos θ_s for open and lit, 0 for shadow | At 30° the sun's ray from the floor centre leaves the well (tan 30° < 1); at 60° it hits the wall (tan 60° > 1). |

Every factor (ρ, L0, a, and hence 1 + 2a/3 and the well factor) is piecewise linear in λ on the 5 nm grid, so the integrals are exact. Off-centre points of the 1 cm well view change E only at second order, (δ/r)² ≈ 2 × 10⁻⁵ relative.

For the discretised mechanisms a second oracle gives what the mechanism must produce if it is implemented correctly:
- **Directional quadrature:** Σ_i visible_i μ_i w_i L(μ_i). The nodes are 4-point Gauss–Legendre in μ on [0, 1] × 8 azimuths, so 32 emitters.
- **Dome:** Σ_p PSA_p L(μ_mid,p). PSA is the exact projected solid angle of each flat triangle, from Lambert's polygon formula (Arvo 1995). The dome has 8 rings uniform in μ × 16 sectors, 240 triangles (one emitter each), at radius 1000 m.

**Results, max over the 14 bands** (`outputs/summary_a.csv` has every case; CPU = `scalar_spectral`, 32 seeds; the Python emitter used 256 spp, the C++ mechanisms 1024 spp):

Each cell gives the maximum |relative error| over the bands, with the maximum |z| in brackets. *n/a*: the mechanism cannot represent the case (constant: anisotropic skies; directional: azimuthal lobe not implemented) or has no simple oracle (dome in the well). The last row is the per-sample cost on the 16 × 16 px images.

| Case | constant | directional (4 × 8 nodes): vs continuous / vs discretised | dome (240 patches): vs continuous / vs discretised | Python emitter |
|---|---|---|---|---|
| A1 | 1.1e-03 (z 1.9) | 9.5e-04 / 9.5e-04 (z 1.8) | 8.8e-04 / 8.8e-04 (z 1.6) | 5.2e-04 (z 0.5) |
| A2_sep | n/a | 9.5e-04 / 9.5e-04 (z 1.8) | 5.4e-03 / 9.1e-04 (z 1.9) | 5.9e-04 (z 0.5) |
| A2_nonsep | n/a | 9.7e-04 / 9.7e-04 (z 1.8) | 5.9e-03 / 9.4e-04 (z 1.9) | 6.0e-04 (z 0.5) |
| A2_azimuth | n/a | n/a | n/a | 8.9e-04 (z 0.8) |
| A3_uniform | 1.0e-03 (z 1.2) | 3.5e-01 / 1.6e-03 (z 1.3) | n/a | 2.5e-03 (z 1.5) |
| A3 | n/a | 4.0e-01 / 2.3e-03 (z 2.0) | n/a | 2.1e-03 (z 1.6) |
| A4_open | n/a | 9.5e-04 / 9.5e-04 (z 1.8) | 9.0e-01 / 9.2e-04 (z 1.8) | 2.8e-03 (z 1.9) |
| A4_lit | n/a | 7.4e-02 / 1.0e-03 (z 1.8) | n/a | 2.6e-03 (z 1.6) |
| A4_shadow | n/a | 4.0e-01 / 4.2e-03 (z 2.2) | n/a | 3.4e-03 (z 2.3) |
| A4_open_uniform | 1.1e-03 (z 1.2) | 1.0e-03 / 1.0e-03 (z 1.9) | 9.4e-01 / 8.6e-04 (z 1.6) | 3.0e-03 (z 1.9) |
| A4_shadow_uniform | 1.2e-03 (z 1.3) | 3.5e-01 / 6.3e-03 (z 2.9) | n/a | 3.2e-03 (z 2.1) |
| µs/sample (CPU-s per wall-s) | 0.27–0.56 (2.0–2.8) | 0.31–0.52 (2.0–2.6) | 0.75–0.86 (1.8–2.1) | 32.30–69.29 (1.0–1.2) |

**A2, Python emitter, `scalar_spectral`, 32 seeds × 256 spp × 16 × 16 px** (`outputs/a_pyemitter_scalar_spectral.csv`):

Separable sky (a = 1.5):

| Band | Centre (nm) | Expected film (W m⁻² sr⁻¹) | Rendered | SE | Rel. error | Rel. SE | z | < 1% |
|---|---|---|---|---|---|---|---|---|
| 00 | 420.0 | 1.47088 | 1.47143 | 0.0017 | +3.74e-04 | 1.2e-03 | +0.32 | yes |
| 01 | 578.5 | 0.780736 | 0.780751 | 0.00093 | +1.88e-05 | 1.2e-03 | +0.02 | yes |
| 02 | 736.9 | 0.330266 | 0.330192 | 0.00034 | -2.22e-04 | 1.0e-03 | -0.21 | yes |
| 03 | 895.4 | 0.129383 | 0.12937 | 0.00014 | -1.05e-04 | 1.1e-03 | -0.09 | yes |
| 04 | 1053.8 | 0.128255 | 0.12833 | 0.00015 | +5.85e-04 | 1.2e-03 | +0.49 | yes |
| 05 | 1212.3 | 0.195954 | 0.195912 | 0.00023 | -2.17e-04 | 1.2e-03 | -0.18 | yes |
| 06 | 1370.8 | 0.0891002 | 0.0890653 | 0.00012 | -3.92e-04 | 1.3e-03 | -0.30 | yes |
| 07 | 1529.2 | 0.0710647 | 0.07109 | 8.6e-05 | +3.56e-04 | 1.2e-03 | +0.29 | yes |
| 08 | 1687.7 | 0.04722 | 0.0472216 | 5.5e-05 | +3.33e-05 | 1.2e-03 | +0.03 | yes |
| 09 | 1846.2 | 0.0259136 | 0.0259078 | 2.8e-05 | -2.24e-04 | 1.1e-03 | -0.21 | yes |
| 10 | 2004.6 | 0.0754473 | 0.0754368 | 8.5e-05 | -1.39e-04 | 1.1e-03 | -0.12 | yes |
| 11 | 2163.1 | 0.094931 | 0.0949856 | 0.00011 | +5.75e-04 | 1.2e-03 | +0.48 | yes |
| 12 | 2321.5 | 0.0530686 | 0.0530545 | 6.3e-05 | -2.66e-04 | 1.2e-03 | -0.23 | yes |
| 13 | 2480.0 | 0.0422304 | 0.0422087 | 5.4e-05 | -5.14e-04 | 1.3e-03 | -0.40 | yes |

Non-separable sky (a from +2.0 to −0.6):

| Band | Centre (nm) | Expected film (W m⁻² sr⁻¹) | Rendered | SE | Rel. error | Rel. SE | z | < 1% |
|---|---|---|---|---|---|---|---|---|
| 00 | 420.0 | 1.70391 | 1.70456 | 0.002 | +3.79e-04 | 1.2e-03 | +0.32 | yes |
| 01 | 578.5 | 0.853465 | 0.853483 | 0.001 | +2.16e-05 | 1.2e-03 | +0.02 | yes |
| 02 | 736.9 | 0.339448 | 0.339387 | 0.00035 | -1.81e-04 | 1.0e-03 | -0.17 | yes |
| 03 | 895.4 | 0.124512 | 0.124498 | 0.00014 | -1.13e-04 | 1.1e-03 | -0.10 | yes |
| 04 | 1053.8 | 0.11501 | 0.115079 | 0.00014 | +5.97e-04 | 1.2e-03 | +0.50 | yes |
| 05 | 1212.3 | 0.162917 | 0.16289 | 0.00019 | -1.62e-04 | 1.2e-03 | -0.14 | yes |
| 06 | 1370.8 | 0.0682874 | 0.0682632 | 9e-05 | -3.54e-04 | 1.3e-03 | -0.27 | yes |
| 07 | 1529.2 | 0.0497936 | 0.0498098 | 5.9e-05 | +3.25e-04 | 1.2e-03 | +0.27 | yes |
| 08 | 1687.7 | 0.0299961 | 0.0300013 | 3.5e-05 | +1.76e-04 | 1.2e-03 | +0.15 | yes |
| 09 | 1846.2 | 0.0147815 | 0.0147792 | 1.6e-05 | -1.57e-04 | 1.1e-03 | -0.15 | yes |
| 10 | 2004.6 | 0.0380451 | 0.0380439 | 4.1e-05 | -3.28e-05 | 1.1e-03 | -0.03 | yes |
| 11 | 2163.1 | 0.0416827 | 0.0417041 | 4.7e-05 | +5.16e-04 | 1.1e-03 | +0.46 | yes |
| 12 | 2321.5 | 0.0198369 | 0.0198352 | 2.2e-05 | -8.49e-05 | 1.1e-03 | -0.08 | yes |
| 13 | 2480.0 | 0.0130186 | 0.0130125 | 1.6e-05 | -4.67e-04 | 1.2e-03 | -0.38 | yes |

**1% per-band agreement is reached in every band of every case for the Python emitter and for the `constant` emitter (A1, A3, A4 with a uniform sky).**
- **Python emitter.** Worst |relative error| is 6.0 × 10⁻⁴ for A2 and 3.4 × 10⁻³ for any case. A2 per-band relative SE is about 1.2 × 10⁻³.
- **Directional quadrature and dome.** They reach 1% wherever their discretisation is exact or fine. Both match their discretised oracle within noise in every case: |z| ≤ 2.9, with |relative error| ≤ 6 × 10⁻³ against the discretised oracle in the noisiest shadowed cases.
  - Directional, unoccluded: exact even for the non-separable sky. L μ is a quadratic in μ, which 4-point Gauss–Legendre integrates exactly.
  - Dome, open: within 0.6% of the continuous sky. The piecewise-constant patches carry a discretisation error of up to 0.6%.
  - Directional, occluded: misses the continuous truth by 35–40% (A3, A4_shadow) and 7.4% (A4_lit). Only the 8 nodes at μ = 0.93 are inside the 45° cone. This is the angular-resolution limit, not a bug.
- **Dome, A4_open:** −90%. The dome occludes the directional sun, so its result equals the sky-only discretised oracle within 9 × 10⁻⁴.

**Bias versus noise.**
- **Python emitter, A2 and open cases.** The A2 rows above have |z| ≤ 0.5, smaller than chance would suggest. A1, A2_sep and A2_nonsep share their seeds and hence their wavelength draws, which dominate the noise, so the three are one draw, not three.
- **Python emitter, well cases.** In A3, A3_uniform and the A4 well cases the errors lean positive (z between +1 and +2.3 in most groups). This is a potential +0.1–0.2% bias.
- **Independent seeds.** To separate the two, A2_nonsep, A3 and A4_open were re-rendered with independent seeds 1000–1031 (`outputs/a_pyemitter_scalar_spectral_seeds1000.csv`). The two seed sets disagree in sign and both look like noise:

  | Case | z by band, seeds 0–31 | z by band, seeds 1000–1031 |
  |---|---|---|
  | A2_nonsep | +0.3 +0.0 −0.2 −0.1 +0.5 −0.1 −0.3 +0.3 +0.1 −0.1 −0.0 +0.5 −0.1 −0.4 | −1.8 +0.4 −0.1 +1.2 −2.2 +1.4 +2.0 −2.0 +0.5 −0.1 +0.9 −2.2 +1.5 +2.1 |
  | A3 | +1.3 −0.2 +1.2 +1.4 +0.0 +0.5 +1.5 +1.3 −0.2 +1.1 +1.4 +0.1 +0.5 +1.6 | +0.4 +0.1 −2.6 +0.7 −0.2 −1.1 −1.2 +0.3 +0.1 −2.6 +0.7 −0.1 −1.1 −0.9 |
  | A4_open | +0.4 +1.8 −0.6 +0.7 +1.4 −0.4 +0.1 +0.5 +1.9 −0.6 +0.7 +1.3 −0.4 −0.3 | −1.6 +0.2 −0.1 +1.0 −1.5 +0.8 +1.3 −1.2 +0.2 −0.1 +0.8 −1.6 +1.0 +1.4 |

  Pooling both sets (64 seeds), the mean relative error over the 14 bands is +7 × 10⁻⁵ (A2_nonsep), +2.3 × 10⁻⁴ (A3) and +3.9 × 10⁻⁴ (A4_open), and every pooled |z| is ≤ 1.5. **No bias is detectable; the small A2 z-scores and the positive lean in the well were chance.** The period-7 repetition of the z-scores is visible in every row.
- **Detection floor.** A per-band bias above about 3 SE (0.4% for A2, 0.5% for the well) would have shown in the main run.

### Variance, cost, variants and limits

**Variance and cost** (`outputs/summary_a.csv`). The per-sample relative SD σ₁ (worst band) is the relative SE × √samples. It is the same order for all mechanisms in open-plate cases, because wavelength-selection noise dominates (S1):
- Open plate: constant 1.9, directional 2.0, dome 1.6–1.7, Python emitter 1.9–2.1.
- Well, where most sky directions are occluded: constant 2.7, Python emitter 2.5, directional 3.7.
- Shadowed well with the sun: directional 7–10. Emitter selection keeps picking the occluded sun and nodes.

Per-sample wall time on the CPU:
- C++ mechanisms: 0.27–0.9 µs.
- Python emitter: 33–69 µs.

The renderer is multithreaded, but with a Python plugin the process uses 1.0–1.2 CPU-seconds per wall-second, against 1.8–2.8 for the C++ mechanisms on these tiny 16 × 16 images (`cpu_s_per_wall_s`). Python plugin calls serialise on the GIL. On a large image the C++ mechanisms would use all 8 cores, so expect about 300× in wall time.

**JIT variant** (`metal_ad_spectral`; the LLVM variants still lack libLLVM, as in S1):
- **C++ mechanisms.** `constant`, `directional` and `dome` work on Metal with the same accuracy: worst errors 1.2 × 10⁻³, 8.3 × 10⁻⁴ and 6.8 × 10⁻⁴ against their discretised oracles. They run at 0.03–0.04 µs per sample for constant and directional, and 0.22–0.27 µs for the dome.
- **The Python emitter is not usable on Metal.** Findings:
  1. **`mi.DiscreteDistribution` stalls compilation.** Its sampler, a binary search, puts a symbolic loop inside the emitter's symbolic call. Rendering never finished: killed after more than 5 minutes even with the `direct` integrator. Replacing it with a loop-free Walker alias table fixed `direct`.
  2. **The `path` integrator still stalled** with symbolic loops on.
  3. **Disabling symbolic loops makes it run, but only sometimes.** With `dr.set_flag(dr.JitFlag.SymbolicLoops, False)` (wavefront mode) A1 runs at 0.2 µs per sample. But the same scene compiles in about 1 s at 64 and 128 spp and does not finish in 120 s at 32 spp. Per A case, with a 180 s timeout: 3 of 11 cases compiled and ran (A1, A3, A4_open); 8 stalled (A2_sep, A2_nonsep, A2_azimuth, A3_uniform, A4_lit, A4_shadow, A4_open_uniform, A4_shadow_uniform) (`outputs/a_pyemitter_metal_ad_spectral.json`, 64 seeds × 128 spp). The cases that ran agree with the closed forms: max |relative error| A1 1.0e-03 (|z| ≤ 1.0), A3 2.2e-03 (|z| ≤ 1.4), A4_open 1.8e-03 (|z| ≤ 1.2), at 0.18–0.21 µs per sample.

  The stall is in kernel compilation (CPU-bound, no GPU work), and once a kernel has been compiled it is served from Dr.Jit's cache. Root cause unknown; possibly the Metal shader compiler on a large kernel with many gathers. CUDA and LLVM are untested.
- **The Python texture of part B works on Metal** in the `path` integrator, with symbolic loops on, in every case tried.

**Limits by mechanism:**
- **Python emitter:**
  - Angular resolution is set by the table. Memory is n_μ × n_φ × n_λ float32, for example 91 × 180 × 421 values = 28 MB.
  - Sampling is piecewise constant over (μ, φ) cells (pdf = p_cell / (Δμ Δφ)). It is exact near the horizon, where μ is uniform within a cell, and is 0 below it. A sharp circumsolar peak needs fine cells near the sun.
  - The sun stays a separate `directional` emitter (A4: no double counting).
  - Emitter selection between sun and sky is 50/50 by default. That is correct, but setting `sampling_weight` from the respective powers would reduce variance.
- **Directional quadrature:**
  - Hard, quantised sky shadows. N nodes give at most N shadow directions; smooth terrain occlusion needs thousands of nodes, each sampled with probability ∝ `sampling_weight`.
  - Emitter selection weights must be in common units for every emitter, including the sun. With the default weight 1 next to power-weighted sky nodes, the sun was picked about 0.1% of the time. The result was unbiased but 12% off at 4 seeds (first run; fixed in the script).
- **Dome:**
  - Angular resolution equals the patch count (one emitter per patch).
  - It occludes the directional sun. A4_open lost the sun entirely: −90% against the continuous oracle, while it matches the sky-only discretised oracle. The sun would have to become an area emitter inside the dome, or the dome would need a hole on the sun line.
  - It occludes a camera placed outside it, so the camera must be inside. That is easy for orthographic views, awkward for a satellite perspective camera.
  - It needs an explicit black BSDF. Without one Mitsuba gives every shape `diffuse` 0.5, and the dome reflects the scene's light back: [[DOME_DEFAULT_BSDF]].
- **Constant:** isotropic only.

## B. Spatially varying spectral reflectance

**Scene** (`b_material_checks.py`):
- **Plate:** [−1, 1]² m.
- **Camera:** orthographic, nadir, 16 × 16 px (pixel 0.125 m).
- **Light:** a directional sun at 35° only, so the only noise is wavelength selection and sub-pixel position.
- **Materials:** K made-up but distinct tabulated spectra (`material.material_library`, seeded).

**Oracle.**

  film_pj = (cos 35°/π) Σ_k f_pk ∫ R_j ρ_k E dλ,  f_pk = Σ_{texels t: index k} s_t · area(p ∩ t) / area(p),

where s_t = 1 without brightness, and the areas are products of 1-D interval overlaps (`material_fractions`). The image orientation and the texel convention (texture row 0 at y = −1; film row 0 at y = +1) are implicitly checked: B1's asymmetric block map fails under any other convention.

**Cases:**
- **B1:** K = 6. The 64 × 64 index map is constant on 2 × 2-pixel blocks, so every pixel sees one material.
- **B2:** K = 6, a 60 × 60 map with a random label per texel. That is 3.75 texels per pixel, so texel edges cut pixels at fractional positions. All 256 pixels are mixed, of up to 25 partial texels.
- **B3:** the B2 map × a brightness map s ∈ [0.2, 1].
- **B2_bilinear:** the B2 map with `filter_type: bilinear`.

**Mechanisms:**
1. **`chain`:** K − 1 nested `blendbsdf` with weight w_k = [index > k], from 1-channel `bitmap` textures (`raw: true`, `filter_type: nearest`). Leaves are `diffuse` with `regular` spectra.
2. **`bitplane`:** a balanced `blendbsdf` tree of depth ⌈log₂K⌉. All nodes at one depth share one bit-plane bitmap object, and every spectrum is one shared `diffuse` object.
3. **`geometry`:** one triangle mesh per material, built from its texels' quads (`mi.Mesh`).
4. **`pytexture`:** a Python-registered texture `orss_spectral_index`. It reads an index map and a brightness map (nearest texel) and linearly interpolates a K × n_λ table at the 4 hero wavelengths.

Brightness (B3) for the C++ routes uses `blendbsdf(weight = s, black, ρ_k)`, which equals s ρ_k:
- `chain` and `bitplane`: s is a nearest bitmap.
- `geometry`: s is a 1-channel **face attribute** read by `mesh_attribute`.

**Results** (`outputs/summary_b.csv`; CPU: 16 seeds × 1024 spp, the Python texture 16 × 256; Metal: 16 × 1024).

**All four routes return the same image for the same seeds and spp.**
- On the CPU, `chain` and `bitplane` are bit-identical, and `geometry` differs from them by at most 3.6 × 10⁻⁶ relative in any band's image mean.
- On Metal, `chain`, `bitplane` and `pytexture` agree to 8 × 10⁻⁹ and `geometry` to 4.8 × 10⁻⁶.

The four compute the same estimator from the same random numbers. The geometry route computes hit points through a different code path, hence the float32-level difference. On the CPU the Python texture was run at 256 spp instead of 1024 (cost), so it is not directly comparable there.

| Mechanism | Variant | B1 image-mean max \|rel err\| (\|z\|) | B2 | B3 | pixel z RMS (B1/B2/B3) | B2_bilinear image-mean err (pixel max) | µs/sample (CPU-s per wall-s) |
|---|---|---|---|---|---|---|---|
| chain | scalar (16 × 1024 spp) | 1.8e-03 (2.0) | 2.0e-03 (2.2) | 2.0e-03 (2.1) | 1.06 / 1.07 / 1.07 | 9.7% (56%) | 0.24–0.32 (3.4–3.8) |
| chain | metal (16 × 1024 spp) | 2.5e-03 (3.4) | 1.7e-03 (2.1) | 1.9e-03 (3.7) | 1.08 / 1.09 / 1.08 | 9.7% (54%) | 0.05–0.06 (0.3–0.3) |
| bitplane | scalar (16 × 1024 spp) | 1.8e-03 (2.0) | 2.0e-03 (2.2) | 2.0e-03 (2.1) | 1.06 / 1.07 / 1.07 | 8.9% (44%) | 0.25–0.26 (3.9–3.9) |
| bitplane | metal (16 × 1024 spp) | 2.5e-03 (3.4) | 1.7e-03 (2.1) | 1.9e-03 (3.7) | 1.08 / 1.09 / 1.08 | 8.9% (43%) | 0.05–0.07 (0.3–0.3) |
| geometry | scalar (16 × 1024 spp) | 1.8e-03 (2.0) | 2.0e-03 (2.2) | 2.0e-03 (2.1) | 1.06 / 1.07 / 1.07 | n/a | 0.21–0.24 (3.6–3.7) |
| geometry | metal (16 × 1024 spp) | 2.5e-03 (3.4) | 1.7e-03 (2.1) | 1.9e-03 (3.7) | 1.08 / 1.09 / 1.08 | n/a | 0.02–0.03 (0.3–0.5) |
| pytexture | scalar (16 × 256 spp) | 3.5e-03 (1.8) | 4.8e-03 (2.8) | 5.7e-03 (3.3) | 1.10 / 1.09 / 1.09 | n/a | 22.79–24.57 (1.3–1.3) |
| pytexture | metal (16 × 1024 spp) | 2.5e-03 (3.4) | 1.7e-03 (2.1) | 1.9e-03 (3.7) | 1.08 / 1.09 / 1.08 | n/a | 0.02–0.02 (0.3–0.4) |

**B2 per band, geometry split, `scalar_spectral`, 16 seeds × 1024 spp** (chain and bitplane agree to within 3.6 × 10⁻⁶; `outputs/b_geometry_scalar_spectral.csv`). "Expected" is the mean over the 256 mixed pixels of the area-weighted mixture. The per-pixel columns summarise 256 pixels.

| Band | Centre (nm) | Expected image mean | Rendered | SE | Rel. error | z | max pixel abs z | RMS pixel z | median pixel rel. SE |
|---|---|---|---|---|---|---|---|---|---|
| 00 | 420.0 | 1.63428 | 1.63354 | 0.0013 | -4.54e-04 | -0.59 | 2.67 | 1.00 | 1.4e-02 |
| 01 | 578.5 | 2.12414 | 2.12656 | 0.0015 | +1.14e-03 | +1.65 | 3.43 | 1.04 | 1.3e-02 |
| 02 | 736.9 | 1.99749 | 1.99586 | 0.0015 | -8.15e-04 | -1.11 | 3.75 | 1.03 | 1.3e-02 |
| 03 | 895.4 | 1.2731 | 1.27272 | 0.0009 | -2.95e-04 | -0.42 | 4.56 | 1.14 | 1.4e-02 |
| 04 | 1053.8 | 0.788093 | 0.789455 | 0.00066 | +1.73e-03 | +2.07 | 2.73 | 1.05 | 1.4e-02 |
| 05 | 1212.3 | 0.800074 | 0.799464 | 0.00071 | -7.63e-04 | -0.86 | 3.56 | 1.10 | 1.5e-02 |
| 06 | 1370.8 | 0.196235 | 0.19641 | 0.0002 | +8.92e-04 | +0.87 | 3.29 | 1.07 | 1.6e-02 |
| 07 | 1529.2 | 0.385853 | 0.386129 | 0.00044 | +7.18e-04 | +0.63 | 3.00 | 1.09 | 1.6e-02 |
| 08 | 1687.7 | 0.223982 | 0.224422 | 0.0002 | +1.96e-03 | +2.19 | 3.33 | 1.11 | 1.6e-02 |
| 09 | 1846.2 | 0.0540649 | 0.0539904 | 4.7e-05 | -1.38e-03 | -1.60 | 4.81 | 1.04 | 1.8e-02 |
| 10 | 2004.6 | 0.10167 | 0.101716 | 8.1e-05 | +4.50e-04 | +0.57 | 3.75 | 1.04 | 1.4e-02 |
| 11 | 2163.1 | 0.100435 | 0.10048 | 6.9e-05 | +4.49e-04 | +0.65 | 3.14 | 1.07 | 1.5e-02 |
| 12 | 2321.5 | 0.0848358 | 0.0848007 | 8.1e-05 | -4.14e-04 | -0.44 | 3.13 | 1.07 | 1.6e-02 |
| 13 | 2480.0 | 0.0737981 | 0.0738247 | 7.1e-05 | +3.61e-04 | +0.37 | 4.32 | 1.09 | 1.6e-02 |

- **B1 and B2.** 1% agreement holds in every band for the image mean:
  - CPU: worst |relative error| 2.0 × 10⁻³, |z| ≤ 2.2.
  - Metal: worst |relative error| 2.5 × 10⁻³. |z| reaches 3.4 (B1) and 3.7 (B3) in one band. This is a single draw shared by all four mechanisms, and with 16 seeds the t₁₅ tail probability is about 0.2% per independent band group, so it is unusual but not a bias signal at this sample count.
  - Per pixel, where the relative SE is about 1.5%, z-scores have RMS 1.06–1.09 (t₁₅ expects 1.074) and no outliers beyond chance: max |z| 4.8 of 3584 on the CPU, 5.0 on Metal.
- **Sub-pixel mixing is linear and area-weighted to within noise.** The B2 slow test also shows the comparison has power: a point-sampled (no mixing) prediction is rejected with RMS z > 5.
- **B3:** the same. Brightness modulation combined with the material index behaves as s(x) ρ_k(λ) by all three C++ routes and by the Python texture.
- **Filtering corrupts.** With bilinear filtering the image mean is off by 9.7% (chain) and 8.9% (bitplane), with per-pixel errors up to 55% and z up to 120. Interpolating an index or bit-plane map invents mixtures of materials that are not adjacent (worked example in `material.py`). Note that bitmaps default to `filter_type: bilinear`.

### B4. Scaling with K

`b4_scaling.py`: a 256 × 256 texel map with random labels in [0, K), a 64 × 64 px film, 14 bands, 4 renders of 16 spp. The per-pixel median |z| is about 0.77 in every row, against 0.765 expected for t₃: every configuration is unbiased. Peak RSS is that of the whole process: Mitsuba alone is about 70 MB.

[[B4_TABLE]]

- **Geometry split:** cost per sample is independent of K. It is a BVH lookup plus one `diffuse` evaluation. Memory and load time grow with the number of texel quads, not with K.
- **`blendbsdf` trees:** O(K) per evaluation, because `blendbsdf::eval` and `eval_pdf` always evaluate both children (`blendbsdf.cpp`). The chain also stores K − 1 full-resolution weight maps; the bit-plane tree stores ⌈log₂K⌉.
- **Python texture:** flat in K, but about 24 µs per sample in scalar (GIL-bound, about 1.3 CPU-seconds per wall-second).

**Practical limit on the number of spectra.**
- Geometry split and the Python texture: none seen up to K = 1024.
- `blendbsdf` trees: K ≲ 32 if they should cost no more than about 2× a plain `diffuse`.

## C. Recommendation for WP-1.5

### Sky

- **Reference implementation.** Use the Python-registered tabulated sky emitter (`sky.py`: `TabulatedSky`, `register_tabulated_sky_emitter`, `install_sky`). The atmosphere backend fills its table L(μ, φ, λ) from the LUT (plan 4.3), and the `directional` sun is kept separate. It is the only stock route that is exact for an arbitrary tabulated sky with correct occlusion. It passed every check, A1–A4, including the tilted plate under an azimuth-dependent sky.
- **Runtime.** Run it in `scalar_spectral` for validation, golden tests and small renders. Budget about 50 µs per sample on a single core: a 512 × 512 image at 1.5 × 10³ spp, S1's stratified plate projection, would take about 5 CPU-hours instead of about 3 minutes.
- **Production path: port it to C++.** It is about 200 lines, essentially `envmap.cpp` with an N-wavelength table and a 2-D alias table. The decisive unknown is whether a plugin can be built out of tree against the PyPI wheel. The wheel ships `mitsuba/include` and `mitsuba/cmake/mitsuba/mitsubaConfig.cmake`; that is untested. If not, a custom Mitsuba build is needed. Proposed follow-up spike S1c, half a day.
- **C++-only fallbacks** until then:
  - for open terrain without significant sky occlusion, a `directional` quadrature, exact for skies polynomial in μ;
  - for scenes where sky occlusion matters (urban canyons, steep terrain), a mesh dome with the sun as an area emitter inside it and the camera inside it.

  Both must be validated against the Python emitter on the scene class at hand.

Minimal working sample (`c_recommended.py`, `sky_sample`; it ran and its output is in `outputs/c_recommended.json`):

```python
import mitsuba as mi
mi.set_variant("scalar_spectral")
import s1lib, sky as S                                   # this spike's modules

S.register_tabulated_sky_emitter()                       # registers "orss_tabulated_sky"
l0, a = S.sky_base_radiance_spectrum(), S.sky_anisotropy_spectrum("non_separable")
sky_table = S.TabulatedSky.from_separable_model(l0, a, n_mu=9, n_phi=4)   # WP-1.5: from the atmosphere LUT
scene = mi.load_dict({
    "type": "scene",
    "integrator": {"type": "path", "max_depth": -1, "block_size": 16},
    "sensor": {...},                                     # orthographic + specfilm with tabulated SRFs (S1)
    "ground": {"type": "rectangle", "bsdf": {"type": "diffuse", "reflectance": rho.to_mitsuba()}},
    "sun": {"type": "directional", "direction": s1lib.directional_direction(35.0),
            "irradiance": s1lib.solar_like_irradiance_spectrum().to_mitsuba()},
    "sky": S.install_sky("my_sky", sky_table),           # one environment emitter per scene
})
```

[[C_SKY_RESULT]]

### Spatially varying materials

**Use the geometry split.** One mesh per material id, or per (class, spectrum) id. Brightness or within-class scaling comes from a 1-channel face (or vertex) attribute driving `blendbsdf(weight = mesh_attribute, black, ρ_k)`.
- It is stock C++.
- It runs on every variant with the same results (to float32 rounding).
- Its cost is flat in K, and it is exact.
- Its sub-pixel mixing is the true area-weighted mixture, matching the plan's abundance truth (B2).

For terrain draped with a land-cover raster, tessellate the terrain at the raster resolution (2 triangles per texel) and split the triangles by id. Keep the Python texture as an alternative where geometry cannot follow the map (very fine maps on coarse meshes), on JIT variants or after a C++ port.

Minimal working sample (`c_recommended.py`, `material_sample`, run):

```python
bsdf_k = {"type": "blendbsdf",
          "weight": {"type": "mesh_attribute", "name": "face_brightness"},     # 1-channel, s in [0, 1]
          "bsdf_0": {"type": "diffuse", "reflectance": {"type": "uniform", "value": 0.0}},
          "bsdf_1": {"type": "diffuse", "reflectance": rho_k.to_mitsuba()}}  # tabulated spectrum k
mesh_k = material.texel_quads_mesh(f"material_{k:03d}", index_map, k, 1.0, bsdf_k, face_brightness=brightness)
```

[[C_MAT_RESULT]]

### Guard rails the backend must enforce (in addition to S1's seven)

Each guard rail corresponds to a finding above, and each deserves a unit test.
1. **One environment emitter**, the sky. A second one is a load error. The sun is a separate `directional`.
2. **No `envmap` or `sunsky` in spectral renders**, since both are 0 beyond 830 or 720 nm (A.0). Extend S1's "reject non-tabulated spectra" to these plugins.
3. **Index and material maps are nearest-filtered.** Reject `bitmap` textures without `filter_type: nearest` as `blendbsdf` weights or index maps (B2_bilinear: 9–10% error). Mitsuba's default is bilinear.
4. **`blendbsdf` weights must lie in [0, 1]**, because `blendbsdf` clips them silently (`eval_weight`). Brightness above 1 therefore needs scaled spectra, not a weight.
5. **Black needs `uniform` 0.** An all-zero `regular` spectrum is a load error ("no probability mass found", `a0_probes.json`). Every helper shape (domes, occluders, wells) needs an explicit BSDF, or it gets `diffuse` 0.5.
6. **Emitter `sampling_weight` in common units.** If any emitter sets `sampling_weight`, all must, in the same units (for example band-summed power), or variance explodes (A, directional).
7. **Python plugins in production:**
   - avoid `mi.DiscreteDistribution`, or any loop, inside a JIT-traced plugin;
   - expect GIL-bound scalar performance;
   - on Metal, always run with a compile timeout.
8. **Determinism.** With a box filter and a fixed `block_size` (S1), the Python sky emitter and the Python texture give bit-identical output across thread counts 1, 3 and 8 and across repeats; without `block_size` the hash changes with the thread count, as S1 found (`a0_probes.json`, `python_plugin_determinism`).

### Not possible in stock Mitsuba without C++

- A fast (C++-speed, multi-core) environment emitter with direction- and wavelength-dependent tabulated radiance in the SWIR.
- A per-texel spectral texture: a K-spectrum lookup by index, or a multi-channel spectral texture. Spatially varying spectra are possible only through geometry, `blendbsdf` mixtures of fixed spectra, or Python plugins. `bitmap`, `volume` (`gridvolume`) and `mesh_attribute` accept only 1 or 3 channels: 3 are sRGB-upsampled and 1 is spectrally flat (source: `bitmap.cpp`, `grid.cpp`, `mesh.cpp` `interpolate_attribute`).

Both gaps are small C++ plugins. Whether they can be added without rebuilding Mitsuba is the S1c question.

## Findings that refine S1

- **Python plugins.** S1 listed `mi.register_{emitter,texture,...}` as untested. They work in `scalar_spectral`, but run under the GIL on about one core; S1's Python-integrator "terrible performance" warning understated this. On Metal a Python emitter can stall kernel compilation indefinitely, while a Python texture worked.
- **S1 guard rail 1 needs one exception.** It rejects non-tabulated spectra, but black must be `uniform` 0, because an all-zero `regular` is a load error.
- **S1's sky options.** S1 suggested "`constant` or `envmap`-style emitters or meshes" for the sky. `envmap` is unusable beyond 830 nm in spectral variants, not just "RGB-based": it multiplies by D65. Meshes work but occlude the sun.
- **Unchanged:** S1's mechanism, film semantics and determinism recipe all held here.

## Limitations and unknowns

- **Untested variants:** CUDA/OptiX and LLVM (no NVIDIA GPU; no libLLVM, which the brief forbids installing). Whether the Python emitter compiles reliably there is unknown and is the first thing to try on the NVIDIA machine. CUDA uses a different compiler (NVRTC/PTX), so the Metal stall may not occur.
- **The Metal compile stall is characterised, not explained.** The evidence is that it is configuration-dependent, CPU-bound during compilation, and cured by caching.
- **Out-of-tree C++ plugins against the PyPI wheel** are untried; `cmake` is not installed here.
- **Only analytic, smooth test skies.** Real libRadtran skies have a circumsolar peak and a bright horizon band. The Python emitter's cell-based sampling handles them in principle, but the variance with a sharp aureole is unmeasured.
- **Not tried:**
  - a `null`-BSDF dome (camera rays would pass, shadow rays would still be blocked in `path`);
  - a sun disk as an area emitter inside the dome;
  - band-by-band rendering in a mono variant with an RGB `envmap`. That variant gives up hero-wavelength transport and is biased within a band (S1's furnace: 16%).
- **Small images.** The B4 and A costs are for 16 × 16 and 64 × 64 px images, which do not occupy all 8 cores. C++ costs per sample will drop further on large images, and Python costs will not.
- **Python emitter bias.** In the well cases its errors lean positive in the main seed set. The independent-seed repeat above is the evidence on whether this is chance.
- **The analytic `cylinder`** was used as an occluder only. S1's sphere MIS bias concerned emitters, and the cylinder is not an emitter here.
- **Packaging:** as in S1, the spike has its own `pyproject.toml` and `uv.lock`. Nothing outside `spikes/s1b_spectral_sky_texture/` was changed apart from the merge of S1.
