# Spike S1 (WP-0.2): Mitsuba 3 across 400–2500 nm

**Verdict.** Stock Mitsuba 3.9.1 from PyPI renders spectrally correct radiance from 400 to 2500 nm on this Apple M2 CPU, with no custom build. The mechanism is the `specfilm` film with user-supplied spectral response functions (SRFs) as tabulated `regular` or `irregular` spectra. The film importance-samples wavelengths from the sum of the SRFs, which may lie anywhere; the compile-time 360–830 nm CIE range is not involved. Every scene spectrum must also be an explicit tabulated spectrum covering the full SRF range, because floats, RGB values and default illuminants silently become D65 or sRGB-upsampled curves that are zero or meaningless beyond 830 nm.

Accuracy against closed forms:
- **Lambertian plate (4a):** 24 bands from 420 to 2480 nm, 19 of them beyond 830 nm and 6 beyond 2000 nm. Every band agrees within 0.031% (largest |z| 1.3).
- **Spectral closed furnace (4b):** 21 bands; multi-bounce transport is per wavelength. Every band agrees within 0.076%, and the result lies about 470 standard errors from the band-averaged ("RGB-like") prediction.

The 1% target is met in every band on both CPU and the Metal GPU variant.

Two costs dominate the decision for WP-1.5:
- **Band count.** Per-band noise grows as √N for N bands, and per-sample film cost grows linearly in N. With the default independent sampler a 512 × 512, 200-band image at 1% per-band noise needs about 3 × 10⁵ spp, roughly 10 to 20 CPU-hours even for trivial scenes. The `stratified` sampler cuts this to about 1.5 × 10³ spp (minutes) when only spectral noise matters, and to about 1.7 × 10⁴ spp (about an hour) in a strongly inter-reflecting scene.
- **Determinism.** Bit-identical output needs a box reconstruction filter and a fixed `block_size` on the CPU. The Metal backend is not bit-reproducible above about 1000 spp.

All numbers below come from the scripts and committed outputs in this directory. Machine: Apple M2 (4 performance and 4 efficiency cores, 24 GB), macOS, Python 3.12, `mitsuba==3.9.1`, `drjit==1.5.0` (pinned in `uv.lock`).

```bash
uv run --project spikes/s1_mitsuba_swir python spikes/s1_mitsuba_swir/<script>.py [args]
uv run --project spikes/s1_mitsuba_swir pytest spikes/s1_mitsuba_swir/tests -m slow
```

| Script | Question | Output |
|---|---|---|
| `s01_variants.py` | Q1 variants | `outputs/01_variants.json` |
| `s02_mechanism.py` | Q2 mechanism, film semantics | `outputs/02_mechanism_scalar_spectral.json` |
| `s03_pitfalls.py` | Q3 naive failure modes | `outputs/03_pitfalls.json` |
| `s04a_lambertian_plate.py` | Q4a plate | `outputs/04a_lambertian_{scalar,metal_ad}_spectral.{csv,json}` |
| `s04b_furnace.py` | Q4b furnace | `outputs/04b_furnace_{scalar,metal_ad}_spectral.{csv,json}` |
| `s04b_sphere_emitter_bias.py` | side finding (analytic sphere bias) | `outputs/04b_sphere_emitter_bias.json` |
| `s05_cost.py` | Q5 cost | `outputs/05_cost_{scalar,metal_ad}_spectral.{csv,json}`, `outputs/05_cost_accuracy_*.csv` |
| `s06_determinism.py` | Q6 determinism | `outputs/06_determinism.json` |
| `tests/test_lambertian_slow.py` | criterion 7 | pytest (3 tests, `slow`) |
| `s1lib.py` | shared spectra, quadrature, scene builders | n/a |

---

## Q1. Which variants run here

Evidence: `s01_variants.py` → `outputs/01_variants.json`. Each variant renders a tiny scene with a 2000–2400 nm band in a fresh subprocess.

| Variant | Runs? | Note |
|---|---|---|
| `scalar_rgb`, `scalar_spectral`, `scalar_spectral_polarized` | yes | CPU, multithreaded over image blocks. **Primary path.** |
| `llvm_ad_*` (rgb, mono, spectral, polarized) | **no** | `ImportError: ... the LLVM shared library ("libLLVM.dylib") could not be found! Set the DRJIT_LIBLLVM_PATH environment variable` |
| `metal_ad_*` (rgb, mono, spectral, polarized) | **yes** (bonus) | Apple GPU. All Q4 to Q6 checks were repeated on `metal_ad_spectral`. Logs "Metal backend does not support double precision (Float64) ... demotes them to Float32". |

What the LLVM variants need: a `libLLVM.dylib` shared library. `strings libdrjit-core.dylib` shows Dr.Jit searching for `libLLVM.dylib` on the default dyld path and `/opt/homebrew/Cellar/llvm/*/lib/libLLVM.dylib`, or the path in `DRJIT_LIBLLVM_PATH`. None exists on this machine (searched `/opt/homebrew`, the CommandLineTools SDKs contain only `.tbd` stubs). Homebrew's `llvm` formula would provide it; per the brief I did not install it. On Ubuntu CI, the distribution's `libllvm` package should satisfy it (unverified).

This confirms two claims from plan section 13: the PyPI wheels do ship Metal variants (`metal_ad_*`, macOS arm64), and Mitsuba and Dr.Jit are BSD-3-Clause (`licenses/LICENSE` in both dist-infos, with the three-clause "Neither the name ..." text).

## Q2. How wavelengths beyond 830 nm are sampled

**Mechanism: `specfilm` + tabulated SRFs. It works on the first try with stock PyPI Mitsuba.**

From the source (v3.9.1, read from GitHub; the wheel ships headers but not plugin sources):
1. `SpecFilm::compute_srf_sampling()` (`src/films/specfilm.cpp`) evaluates the sum S(λ) = Σⱼ Rⱼ(λ) on a regular grid over [min λ, max λ] of all SRFs. The grid spacing is at most the finest SRF resolution. It stores the result as a `regular` spectrum and hands it to the sensor (`Sensor` constructor, `src/render/sensor.cpp`: `m_srf = m_film->sensor_response_function()`).
2. `Sensor::sample_wavelengths()` then calls `m_srf->sample_spectrum(..., math::sample_shifted<Wavelength>(u))`. That draws 4 wavelengths (`Spectrum::Size` = 4, stratified by shifts of ¼) from the piecewise-linear density S/∫S, with no reference to `MI_CIE_MIN`/`MI_CIE_MAX`. Without an SRF it falls back to `sample_rgb_spectrum()`, which only covers 360–830 nm (`include/mitsuba/core/spectrum.h`).
3. `regular`, `irregular` and `uniform` spectra carry their own range. `regular` and `irregular` evaluate by linear interpolation and return 0 outside their table. `uniform` returns its value at every wavelength; its `wavelength_min/max` (default 360/830) only affect its own sampling.

Numerical confirmation (`outputs/02_mechanism_scalar_spectral.json`):
- **M1.** 21 box SRFs tiling 400–2500 nm under a uniform L = 1. Every band is ≈ 100 (= box width), mean over bands 100.1; the scatter is wavelength-selection noise.
- **M2.** A **Python-registered integrator** (`mi.register_integrator`) returns the sampled wavelength itself as radiance. The integrator received wavelengths from 381 to 2512 nm, the support of the Gaussian SRFs. The film-derived SRF centroids match theory within 0.1 standard error (8 seeds). This also verifies that custom integrators can be registered from Python. `mi.register_{film,sensor,emitter,texture,bsdf,...}` exist too, but only the integrator was exercised. Python integrators in `scalar_*` log "terrible performance" warnings.
- **M3.** `hdrfilm` in a spectral variant, with radiance only in 2000–2400 nm, gives exactly 0 in R, G and B, with or without a sensor-level `srf`. Its XYZ development uses CIE curves that are zero beyond 830 nm. `hdrfilm` cannot be used.
- **M4.** See "Film semantics" below.

The alternatives listed in the brief were not needed: wavelength windows, a custom film, or a custom build. Rendering in windows is simply several `specfilm`s with subsets of the bands; it is valid but gives no accuracy benefit.

### Film semantics (what a `specfilm` channel means radiometrically)

Derivation, following the code path above. Write S_d for the discretised sum of SRFs. Each camera sample draws λₖ with pdf p(λ) = S_d(λ)/∫S_d. The `regular` plugin returns the importance weight w = ∫S_d (`regular.cpp`: `return { m_distr.sample(...), m_distr.integral() }`), so the path integrator returns w·L̂(λₖ), with L̂ an unbiased estimate of the spectral radiance L(λₖ) arriving along the ray. `SpecFilm::prepare_sample` divides by S_d(λₖ) and accumulates, per band j,

  aovⱼ = ¼ Σₖ Rⱼ(λₖ) · w · L̂(λₖ) / S_d(λₖ).

The image block also accumulates the sample weight (1 per sample for a box filter), and `develop()` divides by it, giving a per-pixel mean over samples. Taking expectations:

  E[aovⱼ] = ∫ p(λ) Rⱼ(λ) (∫S_d) L(λ) / S_d(λ) dλ = ∫ Rⱼ(λ) L(λ) dλ,

which is exact wherever S_d > 0 on the support of Rⱼ. That holds by construction: the grid is at least as fine as every SRF. The discretisation of S_d only changes the variance, never the mean.

**So `film_j = ∫ Rⱼ(λ) L(λ) dλ`, the band-integrated radiance weighted by the raw (un-normalised) response.** With L in W m⁻² sr⁻¹ nm⁻¹ and dimensionless R, the unit is W m⁻² sr⁻¹. The band-averaged spectral radiance is `film_j / ∫Rⱼ dλ`, in W m⁻² sr⁻¹ nm⁻¹. Confirmed by M4: two boxes over 2000–2100 nm with heights 1.0 and 0.25 under L = 1 give exactly **100.0 and 25.0**, not 1 and 1. The 2000–2400 box in Q1 gives exactly 400.0.

## Q3. What silently goes wrong when done naively

Evidence: `s03_pitfalls.py` → `outputs/03_pitfalls.json`, plus M3 above. Plate of case 4a, bands at 450, 650, 800, 900, 1200, 1600, 2100 and 2450 nm (FWHM 20). The ±1% alternation in the "correct" cases is Monte Carlo noise of a single 256-spp render.

| # | Naive input | What Mitsuba does | Effect |
|---|---|---|---|
| P1 | emitter `irradiance: 1.0` (a float) | becomes `d65` (`Properties::get_texture_impl`, emitter branch) | ratio to intended: 1.15, 0.81, 0.60 in the VNIR, then **exactly 0 beyond 830 nm**. No warning. |
| P2 | emitter `irradiance: {"type": "rgb", ...}` | `d65` × sRGB upsampling | identical to P1: zero beyond 830 nm |
| P3 | reflectance `{"type": "rgb", "value": [...]}` | sRGB sigmoid-polynomial upsampling, evaluated at any λ | grey 0.5 stays 0.5 (fine). "Vegetation green" [0.05, 0.30, 0.04] gives ρ = 0.0011 at 800 nm and ≈ 0 beyond (real leaves ≈ 0.5 in the NIR). "Soil" [0.35, 0.25, 0.15] gives 0.41 at 800 nm and 0.002 at 2100 nm. Arbitrary extrapolation, no warning. |
| P4 | reflectance `0.5` (a float) | `uniform`, constant at every λ | correct (0.50 in all bands): safe |
| P5 | SRF given as `uniform` | `std::bad_alloc` while building `specfilm` (loud) | use tabulated SRFs |
| P6 | irradiance table ending at 2400 nm, band at 2450 | `regular` returns 0 beyond its table | 2450 nm band is **exactly 0**, no warning. A band straddling the end would be biased low. |
| P7 | `blackbody` emitter, default range | `wavelength_min/max` default to 360/830 and it returns 0 outside | **0 beyond 830 nm.** With `wavelength_min=400, wavelength_max=2500` it matches Planck within MC noise (±1.8% at 64 spp). Matters for Phase 6 (thermal). |
| P8 | relying on channel order | the docs say channels appear in alphabetical order; v3.9.1 returns them **in definition order** in both the tensor and the bitmap | name bands `band_000`, `band_001`, ... so both orders agree, and map channels by name |
| P9 | `Film.write()` with the default `component_format` | `float16` in the EXR | 4.7 × 10⁻⁴ relative quantisation; `mi.render()` tensors are float32. Set `component_format="float32"`. |
| P10 | sensor `srf` together with `specfilm` | error: "Spectral response function defined previously in sensor, but another was found in film." | loud, good |
| P11 | `{"type": "spectrum", "value": [(λ, v), ...]}` | becomes `irregular` (or `regular` if evenly spaced) | correct to 2500 nm: safe |
| P12 | `bitmap` textures as reflectance | 1 channel: spectrally flat. 3 channels from a file or `mi.Bitmap`: sRGB upsampling (as P3). 3-channel **`data` tensor without `raw=true`**: values read as upsampling coefficients, giving **ρ ≈ 1.0 at all wavelengths** (docs require `raw=true` but nothing enforces it). With `raw=true`: error when queried as a spectrum. | Mitsuba has no spectral (per-texel) texture: spatially varying spectra need another route (see Limitations) |
| M3 | `hdrfilm` in a spectral variant | CIE XYZ development | **0 for all SWIR radiance** |

## Q4. Absolute radiometric correctness

### Q4a. Lambertian plate under a directional emitter

Script: `s04a_lambertian_plate.py` (defaults: `scalar_spectral 32 4096`). Output: `outputs/04a_lambertian_scalar_spectral.csv` and `.json`.

**Setup:**
- **Plate:** Lambertian (`diffuse`), normal +z, 20 m × 20 m.
- **Reflectance** ρ(λ) = 0.32 + 0.12 sin(2π(λ−400)/730) + 0.18 G(1250, 120) − 0.14 G(1450, 40) − 0.16 G(1940, 55) + 0.10 G(2200, 90), where G(c, s) is a unit-height Gaussian. Tabulated at 5 nm; range 0.20–0.61.
- **Irradiance** E(λ) = π B(λ, 5778 K) (R_sun/AU)² (1 − 0.7 G(1380, 25)) (1 − 0.8 G(1870, 35)), in W m⁻² nm⁻¹ on a surface normal to the beam (the `directional` emitter's documented meaning). Tabulated at 5 nm; 1.79 at 500 nm and 0.049 at 2500 nm.
- **Geometry and sensor:** incidence θ = 35°. Orthographic nadir camera that sees only the plate, 32 × 32 px, box filter, `path` integrator.
- **Bands:** 24 Gaussian SRFs, FWHM 20 nm, centres evenly spaced from 420 to 2480 nm, tabulated at 1 nm and truncated at ±2 FWHM.

**Expected value.** L(λ) = ρ(λ) E(λ) cos θ / π, so expected filmⱼ = (cos θ/π) ∫ Rⱼ ρ E dλ. ρ, E and Rⱼ are piecewise-linear tables, exactly what the `regular` plugin evaluates. Between knots of their union grid the integrand is a cubic, and `s1lib.integrate_product` integrates it with 5-point Gauss–Legendre, which is exact. It was checked against a 2 × 10⁶-point trapezoid (agreement 1.4 × 10⁻¹⁴). cos(35°)/π = 0.260744.

**Noise model.** The sun is a delta light sampled deterministically and every pixel sees the same flat plate, so the only Monte Carlo noise is wavelength selection. Estimate = mean over K = 32 independent seeds of the per-seed image mean (4096 spp each, 1.3 × 10⁸ samples in total). Standard error SE = sample standard deviation over seeds / √K.

| Band | Centre (nm) | Expected filmⱼ (W m⁻² sr⁻¹) | Rendered | SE | Expected band-avg L (W m⁻² sr⁻¹ nm⁻¹) | Rel. error | Rel. SE | z | < 1% |
|---|---|---|---|---|---|---|---|---|---|
| 00 | 420.0 | 3.09542 | 3.09531 | 0.00062 | 0.1454 | −3.5e−05 | 2.0e−04 | −0.18 | yes |
| 01 | 509.6 | 4.14134 | 4.14054 | 0.00062 | 0.19453 | −1.9e−04 | 1.5e−04 | −1.29 | yes |
| 02 | 599.1 | 4.05969 | 4.05980 | 0.00070 | 0.19069 | +2.7e−05 | 1.7e−04 | +0.15 | yes |
| 03 | 688.7 | 3.15105 | 3.15077 | 0.00050 | 0.14801 | −9.0e−05 | 1.6e−04 | −0.57 | yes |
| 04 | 778.3 | 2.05107 | 2.05109 | 0.00029 | 0.096343 | +9.2e−06 | 1.4e−04 | +0.07 | yes |
| 05 | 867.8 | 1.25530 | 1.25566 | 0.00030 | 0.058964 | +2.8e−04 | 2.4e−04 | +1.17 | yes |
| 06 | 957.4 | 0.940464 | 0.940422 | 0.00018 | 0.044175 | −4.5e−05 | 2.0e−04 | −0.23 | yes |
| 07 | 1047.0 | 1.03847 | 1.03827 | 0.00016 | 0.048779 | −1.9e−04 | 1.5e−04 | −1.29 | yes |
| 08 | 1136.5 | 1.31679 | 1.31682 | 0.00023 | 0.061852 | +2.1e−05 | 1.7e−04 | +0.12 | yes |
| 09 | 1226.1 | 1.43004 | 1.42993 | 0.00023 | 0.067172 | −8.0e−05 | 1.6e−04 | −0.50 | yes |
| 10 | 1315.7 | 1.16017 | 1.16019 | 0.00016 | 0.054495 | +1.5e−05 | 1.4e−04 | +0.11 | yes |
| 11 | 1405.2 | 0.388268 | 0.388374 | 9.4e−05 | 0.018238 | +2.7e−04 | 2.4e−04 | +1.14 | yes |
| 12 | 1494.8 | 0.375509 | 0.375491 | 7.3e−05 | 0.017638 | −4.6e−05 | 2.0e−04 | −0.24 | yes |
| 13 | 1584.3 | 0.283195 | 0.283141 | 4.2e−05 | 0.013302 | −1.9e−04 | 1.5e−04 | −1.27 | yes |
| 14 | 1673.9 | 0.200305 | 0.200312 | 3.5e−05 | 0.0094087 | +3.2e−05 | 1.7e−04 | +0.19 | yes |
| 15 | 1763.5 | 0.193677 | 0.193662 | 3.1e−05 | 0.0090974 | −8.1e−05 | 1.6e−04 | −0.51 | yes |
| 16 | 1853.0 | 0.0592794 | 0.0592781 | 9.0e−06 | 0.0027845 | −2.2e−05 | 1.5e−04 | −0.14 | yes |
| 17 | 1942.6 | 0.135552 | 0.135590 | 3.3e−05 | 0.0063672 | +2.8e−04 | 2.4e−04 | +1.15 | yes |
| 18 | 2032.2 | 0.224513 | 0.224503 | 4.4e−05 | 0.010546 | −4.4e−05 | 2.0e−04 | −0.22 | yes |
| 19 | 2121.7 | 0.224784 | 0.224741 | 3.4e−05 | 0.010559 | −1.9e−04 | 1.5e−04 | −1.28 | yes |
| 20 | 2211.3 | 0.176560 | 0.176565 | 3.0e−05 | 0.0082934 | +3.0e−05 | 1.7e−04 | +0.17 | yes |
| 21 | 2300.9 | 0.107423 | 0.107413 | 1.7e−05 | 0.0050459 | −1.0e−04 | 1.6e−04 | −0.63 | yes |
| 22 | 2390.4 | 0.0666915 | 0.0666919 | 9.3e−06 | 0.0031326 | +5.0e−06 | 1.4e−04 | +0.04 | yes |
| 23 | 2480.0 | 0.0613356 | 0.0613546 | 1.4e−05 | 0.0028811 | +3.1e−04 | 2.4e−04 | +1.31 | yes |

∫Rⱼ dλ = 21.289 nm for every band.

**1% agreement is reached in every band, including all 19 beyond 830 nm and all 6 beyond 2000 nm.** The worst |relative error| is 3.1 × 10⁻⁴ and the worst |z| is 1.31.

**Bias versus noise.** The z-scores repeat with period 6 (24 bands ÷ 4 shifted wavelengths). The four wavelengths of one sample always land in bands j, j+6, j+12 and j+18, so those four errors are one random variable, and there are about 6 independent z values, not 24. The Σz² values quoted in the JSON overstate the degrees of freedom and should not be read as a χ² test. No bias is detectable. A per-band bias larger than about 3 SE ≈ 7 × 10⁻⁴ would have shown.

Metal (`metal_ad_spectral`, 256 seeds × 4096 spp, `outputs/04a_lambertian_metal_ad_spectral.csv`): worst |relative error| 1.45 × 10⁻⁴, worst |z| 2.24 (the same period-6 grouping, so about 6 independent draws). SE is about 7 × 10⁻⁵, so any bias is below about 2 × 10⁻⁴. Wall time 14.6 s for 1.07 × 10⁹ samples, against 20.8 s for 1.3 × 10⁸ on the CPU.

### Q4b. Multi-bounce: spectral closed furnace

Script: `s04b_furnace.py scalar_spectral 64 1024`. Output: `outputs/04b_furnace_scalar_spectral.csv` and `.json`.

**Setup:**
- **Enclosure:** Mitsuba's 2 m `cube` mesh with `flip_normals`. Its walls are diffuse with reflectance ρ(λ) and are also `area` emitters with radiance L_e(λ). The camera sits at the centre, 32 × 32 px.
- **Integrator:** `path` with unlimited depth and Russian roulette from depth 5 (unbiased).
- **Reflectance** ρ(λ) = 0.45 + 0.30 sin(2πλ/50 nm), tabulated at 1 nm, range 0.15–0.75.
- **Emission** L_e(λ) = 0.02 + 0.08 (λ/2500)² (1 + 0.5 cos(2πλ/700)), in W m⁻² sr⁻¹ nm⁻¹.
- **Bands:** 21 Gaussian SRFs, FWHM 60 nm, centres 450, 550, ..., 2450 nm.

**Expected value.** For any closed enclosure with uniform walls, L = L_e + ρL everywhere, so L = L_e/(1−ρ) and expected filmⱼ = ∫ Rⱼ L_e/(1−ρ) dλ. This is computed by Gauss–Legendre on 16 sub-intervals per knot interval, with agreement 2 × 10⁻¹³ against a 4 × 10⁶-point trapezoid.

**Why the test discriminates.** The 50 nm period of ρ is shorter than the 60 nm FWHM, so ρ swings over its whole range inside every band. A transport that used band-averaged inputs, or any RGB-like approximation, would give the "coarse" value ∫Rⱼ L_e / (1 − ρ̄ⱼ), which is 16–18% lower.

| Band | Centre (nm) | Expected (per-λ) | Coarse (band-mean ρ) | Rendered | SE | Rel. error | Rel. SE | z | Coarse gap | z vs coarse | < 1% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 00 | 450 | 2.97471 | 2.4424 | 2.97583 | 0.0010 | +3.8e−04 | 3.4e−04 | +1.10 | −17.9% | +523 | yes |
| 01 | 550 | 3.37175 | 2.8264 | 3.37117 | 0.0010 | −1.7e−04 | 3.0e−04 | −0.57 | −16.2% | +536 | yes |
| 02 | 650 | 3.85283 | 3.2298 | 3.85112 | 0.0012 | −4.4e−04 | 3.0e−04 | −1.48 | −16.2% | +536 | yes |
| 03 | 750 | 4.20282 | 3.5240 | 4.20042 | 0.0012 | −5.7e−04 | 2.8e−04 | −2.06 | −16.2% | +581 | yes |
| 04 | 850 | 4.18097 | 3.5068 | 4.18058 | 0.0012 | −9.2e−05 | 2.8e−04 | −0.33 | −16.1% | +584 | yes |
| 05 | 950 | 3.87555 | 3.2510 | 3.87684 | 0.0011 | +3.3e−04 | 2.8e−04 | +1.18 | −16.1% | +569 | yes |
| 06 | 1050 | 3.77294 | 3.1636 | 3.77502 | 0.0012 | +5.5e−04 | 3.3e−04 | +1.68 | −16.1% | +493 | yes |
| 07 | 1150 | 4.41489 | 3.6996 | 4.41464 | 0.0011 | −5.9e−05 | 2.5e−04 | −0.24 | −16.2% | +655 | yes |
| 08 | 1250 | 5.85774 | 4.9080 | 5.85619 | 0.0018 | −2.6e−04 | 3.0e−04 | −0.88 | −16.2% | +537 | yes |
| 09 | 1350 | 7.42868 | 6.2264 | 7.43011 | 0.0021 | +1.9e−04 | 2.8e−04 | +0.69 | −16.2% | +579 | yes |
| 10 | 1450 | 8.12645 | 6.8148 | 8.12572 | 0.0026 | −9.1e−05 | 3.2e−04 | −0.28 | −16.1% | +502 | yes |
| 11 | 1550 | 7.47128 | 6.2687 | 7.47401 | 0.0026 | +3.7e−04 | 3.4e−04 | +1.07 | −16.1% | +471 | yes |
| 12 | 1650 | 6.11333 | 5.1301 | 6.11197 | 0.0016 | −2.2e−04 | 2.7e−04 | −0.83 | −16.1% | +601 | yes |
| 13 | 1750 | 5.55535 | 4.6581 | 5.55420 | 0.0015 | −2.1e−04 | 2.7e−04 | −0.75 | −16.2% | +587 | yes |
| 14 | 1850 | 7.01679 | 5.8779 | 7.01647 | 0.0018 | −4.6e−05 | 2.6e−04 | −0.17 | −16.2% | +620 | yes |
| 15 | 1950 | 10.2713 | 8.6041 | 10.2790 | 0.0029 | +7.6e−04 | 2.9e−04 | +2.63 | −16.2% | +568 | yes |
| 16 | 2050 | 13.5047 | 11.319 | 13.5085 | 0.0043 | +2.8e−04 | 3.2e−04 | +0.89 | −16.2% | +509 | yes |
| 17 | 2150 | 14.5482 | 12.201 | 14.5444 | 0.0042 | −2.6e−04 | 2.9e−04 | −0.92 | −16.1% | +561 | yes |
| 18 | 2250 | 12.6845 | 10.645 | 12.6764 | 0.0037 | −6.4e−04 | 2.9e−04 | −2.16 | −16.1% | +543 | yes |
| 19 | 2350 | 9.55882 | 8.0236 | 9.55765 | 0.0026 | −1.2e−04 | 2.7e−04 | −0.46 | −16.1% | +597 | yes |
| 20 | 2450 | 7.93845 | 6.5303 | 7.93911 | 0.0028 | +8.4e−05 | 3.5e−04 | +0.24 | −17.7% | +510 | yes |

Values are filmⱼ in W m⁻² sr⁻¹.

**1% agreement in every band.** The worst |relative error| is 7.6 × 10⁻⁴ and the worst |z| is 2.6 among 21 correlated bands. The rendered values sit at least **471 standard errors** from the coarse prediction, so inter-reflection is transported per wavelength, with the same wavelengths carried along the whole path. There is no evidence of bias at the 3 × 10⁻⁴ (1 SE) level. Russian-roulette paths are heavy-tailed; 64 seeds keep the SE estimate stable. A 16-seed run gave |z| up to 3.4 with the same mean errors, which I attribute to an underestimated SE. Metal (`outputs/04b_furnace_metal_ad_spectral.csv`, 64 × 1024): worst |relative error| 8.9 × 10⁻⁴, worst |z| 3.7, |z| vs coarse ≥ 480.

**Side finding: the analytic `sphere` is biased as an inward-facing emitter.** I first built the furnace from Mitsuba's analytic `sphere` with `flip_normals`. It renders **+0.65% high per bounce** (+0.83% at unbounded depth for ρ = 0.5, z ≈ 70) in **both `scalar_rgb` and `scalar_spectral`**, so it is not a spectral problem. With emitter-only or BSDF-only sampling (the `direct` integrator) it is exact; only MIS is biased, and the cube mesh is unbiased in every mode. Evidence: `s04b_sphere_emitter_bias.py` → `outputs/04b_sphere_emitter_bias.json`.

Hypothesis from reading `src/shapes/sphere.cpp`: `sample_direction()` treats a point on the sphere as *inside*, using the threshold radius·(1 + RayEpsilon) when `flip_normals` is set, and returns the area-sampling pdf (= cos/π here). `pdf_direction()`, used for the MIS weight of BSDF-sampled hits, tests `sin_alpha < OneMinusEpsilon` and can classify the same point as *outside*, returning the uniform-cone pdf with cos α ≈ 0, which is 1/(2π). The MIS weights then no longer sum to one. This is not confirmed with a patched build. **Implication for WP-1.5: do not model a sky dome or enclosure with an analytic sphere area emitter.** Use `constant` or `envmap`-style emitters or meshes, and keep a furnace test in the suite.

## Q5. Cost

Script: `s05_cost.py [variant]`. Outputs: `outputs/05_cost_scalar_spectral.{csv,json}`, `outputs/05_cost_metal_ad_spectral.{csv,json}` and `outputs/05_cost_accuracy_*.csv`.

**Setup:**
- **Bands:** N contiguous Gaussian bands tiling 400–2500 nm, FWHM = spacing = 2100/N nm (70 nm for N = 30, 7 nm for N = 300).
- **Image:** 64 × 64 px.
- **Metric:** per-pixel relative noise of a band = standard deviation over pixels / mean. Pixels are statistically identical in both scenes. The median over bands is reported.
- **Scenes:** "plate" is pure wavelength-selection noise; "furnace" adds heavy multi-bounce path noise.
- **Timing:** wall time of `mi.render()` only, after a warm-up render on JIT variants. Run-to-run timing scatter is about ±20%.

**Noise versus spp, independent sampler** (experiment A). Noise follows rel ≈ c √(N/spp) exactly across 4–1024 spp. Fitted c:

| Scene | N = 30 | N = 300 |
|---|---|---|
| plate (CPU and Metal) | 0.365 | 0.400 |
| furnace (CPU and Metal) | 0.447 | 0.408 |

For example, plate N = 30: 1.00 at 4 spp, 0.063 at 1024 spp. Plate N = 300: 3.45 at 4 spp, 0.216 at 1024 spp. A pure Bernoulli band selection with 4 wavelengths per sample would give c = 0.5; overlapping Gaussian SRFs lower it. At N = 300 the furnace (multi-bounce) is barely noisier than the flat plate: **with many bands, wavelength-selection noise dominates everything else.**

**Noise versus number of bands at fixed spp** (experiment B, plate, 64 spp). Per-band noise ∝ √N: c = 0.28, 0.36, 0.39, 0.40, 0.40, 0.39 for N = 10, 30, 100, 200, 300, 1000. To hold per-band noise fixed, samples must grow ∝ N.

**Cost per sample grows linearly with N** (experiment B, µs per sample):

| N | 10 | 30 | 100 | 200 | 300 | 1000 |
|---|---|---|---|---|---|---|
| CPU `scalar_spectral` | 0.15 | 0.18 | 0.26 | 0.40 | 0.66 | 1.76 |
| GPU `metal_ad_spectral` | 0.018 | 0.031 | 0.096 | 0.28 | 0.42 | 2.0 |

That is ≈ 0.14 µs + 1.6 ns × N on the CPU and ≈ 2 ns × N on Metal: `specfilm::prepare_sample` evaluates every SRF at 4 wavelengths per sample and splats N channels. Metal is 6–11× faster than the CPU at N ≤ 30, but **only 1.4–1.6× faster at N = 200–300 and slower at N = 1000**. Together, the total cost of a fixed per-band noise level is O(N²) for large N with the independent sampler.

**Samplers** (experiments C and D, 256 spp). Stratified samplers stratify the 1D wavelength dimension per pixel:

| Case | independent | stratified | multijitter | ldsampler |
|---|---|---|---|---|
| plate, N = 30 | 0.126 | 0.0080 | 0.0079 | 0.0000* |
| plate, N = 300 | 0.43 | 0.21 | 0.21 | 0.072 |
| furnace, N = 30 | 0.154 | 0.066 | 0.067 | 0.067 |
| furnace, N = 300 | 0.44 | 0.25 | 0.25 | 0.12 |

Stratification helps strongly once spp ≫ N. Accuracy (experiment D, plate, 8 seeds): `stratified` and `multijitter` are unbiased (mean relative error ≤ 3 × 10⁻⁶ across bands; max |z| 2.4 and 3.0 among 30 bands; 3.0 and 3.7 among 300).

\* `ldsampler` gives results that are nearly identical across seeds (relative SE 2 × 10⁻⁸, max |z| = 15 at N = 30, while the actual error is about 1 × 10⁻⁴). Its randomisation does not depend on the render seed in a way that makes seed-to-seed scatter a valid error estimate, so **seed-based error bars are invalid with `ldsampler`.** Use `stratified` or `multijitter`.

**Projection: 512 × 512 px, 200 bands, 1% per-pixel per-band noise** (`projection_512x512_200_bands_1pct` in the JSON). Uses the asymptotic local log-log slope from the two highest-spp points (experiment E) and measured throughput at N = 200.

| Scene / sampler | spp needed | samples | CPU (scalar) | Metal |
|---|---|---|---|---|
| plate, independent | 3.2 × 10⁵ | 8.3 × 10¹⁰ | ≈ 9.6 h | ≈ 7.8 h |
| furnace, independent | 3.3 × 10⁵ | 8.8 × 10¹⁰ | ≈ 21 h | ≈ 6.3 h |
| plate, stratified | 1.5 × 10³ | 3.9 × 10⁸ | ≈ 3 min | ≈ 2 min |
| furnace, stratified | 1.7 × 10⁴ | 4.4 × 10⁹ | ≈ 1.1 h | ≈ 0.3 h† |

† The Metal run was capped at 1024 spp, so its own fit (0.13 h) uses a steeper pre-asymptotic slope. Applying the CPU's asymptotic slope (−0.56) to the Metal 1024-spp point gives about 0.3 h.

The plate rows are a lower bound: spectral noise only, trivial geometry. The furnace is pessimistic for outdoor scenes (ρ up to 0.75, unbounded bounces). Real scenes will also spend more time per sample on geometry, which dilutes the O(N) film overhead.

## Q6. Determinism

Script: `s06_determinism.py` → `outputs/06_determinism.json`. 64 × 64 px, 64 spp unless stated. SHA-256 of the float32 tensor.

| Configuration | Same seed, repeated / new process | Across thread counts (1, 3, 7, default) | 1024 spp |
|---|---|---|---|
| CPU, `box` filter, automatic block size | identical / identical | **different** (threads 1 and 3 vs default) | n/a |
| CPU, `box` filter, `block_size: 16` | identical | **identical** | identical |
| CPU, `gaussian` filter (Mitsuba's default) | **differs** (max pixel diff 3.5 × 10⁻⁷ of band mean) | differs | differs |
| Metal, `box` | identical at 64 spp | n/a | **differs** (5.6 × 10⁻⁷) |
| Metal, `gaussian` | differs (6 × 10⁻⁷) | n/a | differs (1.6 × 10⁻⁶) |

A different seed always gives a different hash. Causes:
- With no `block_size`, the scalar renderer picks a block size from the thread count (`integrator.cpp`: halve the block until there are at least as many blocks as threads), and each pixel's RNG seed depends on block id and size.
- Filters with a footprint wider than a pixel make neighbouring blocks overlap, and the order of their float additions depends on thread scheduling.
- Metal accumulates with atomics in arbitrary order.

**Recipe for bit-reproducible CPU output: box reconstruction filter plus an explicit integrator `block_size`.** It was confirmed again by reruns: `s04b_furnace.py` produced byte-identical numbers in two separate runs, and `s03` re-produced identical values. GPU results are reproducible only to float32 rounding (about 10⁻⁶ relative). ORSS's determinism rule ("same inputs and seed give the same output") is achievable on the CPU and must be relaxed to a tolerance on the GPU.

---

## Recommendation for WP-1.5

Use `specfilm` with the sensor's (or an intermediate grid's) SRFs as tabulated spectra, every scene spectrum as an explicit tabulated spectrum covering the SRF range, the `stratified` sampler, a box filter and a fixed block size. Divide by ∫Rⱼ to get band-averaged spectral radiance.

```python
import math
import mitsuba as mi
import numpy as np

mi.set_variant("scalar_spectral")  # "metal_ad_spectral" on Apple GPU; "llvm_ad_spectral" needs libLLVM


def tabulated(wavelength_nm: np.ndarray, values: np.ndarray) -> dict:
    """Regular grid, linear interpolation, ZERO outside [wavelength_nm[0], wavelength_nm[-1]]."""
    return {"type": "regular", "wavelength_min": float(wavelength_nm[0]), "wavelength_max": float(wavelength_nm[-1]),
            "values": ", ".join(f"{v:.17g}" for v in values)}


wl_nm = np.linspace(400.0, 2500.0, 421)                            # 5 nm grid for scene spectra
srf_wl_nm = [np.arange(c - 40.0, c + 41.0) for c in (550.0, 1650.0, 2200.0)]
srfs = [np.exp(-0.5 * ((w - w.mean()) / 8.5) ** 2) for w in srf_wl_nm]  # FWHM 20 nm
film = {"type": "specfilm", "width": 64, "height": 64, "component_format": "float32", "rfilter": {"type": "box"}}
film |= {f"band_{j:03d}": tabulated(w, r) for j, (w, r) in enumerate(zip(srf_wl_nm, srfs))}  # zero-padded names

incidence_rad = math.radians(35.0)
scene = mi.load_dict({
    "type": "scene",
    "integrator": {"type": "path", "max_depth": -1, "block_size": 16},  # fixed block size: reproducible
    "sensor": {"type": "orthographic",
               "to_world": mi.ScalarTransform4f().look_at(origin=[0, 0, 5], target=[0, 0, 0], up=[0, 1, 0]),
               "sampler": {"type": "stratified", "sample_count": 1024},
               "film": film},
    "ground": {"type": "rectangle", "to_world": mi.ScalarTransform4f().scale([10, 10, 1]),
               "bsdf": {"type": "diffuse", "reflectance": tabulated(wl_nm, rho)}},        # rho: your spectrum
    "sun": {"type": "directional", "direction": [math.sin(incidence_rad), 0.0, -math.cos(incidence_rad)],
            "irradiance": tabulated(wl_nm, e_w_m2_nm)},                                    # W m^-2 nm^-1, normal to beam
})
band_integrated = np.array(mi.render(scene, seed=0))                        # (H, W, N): ∫ R_j L dλ, W m^-2 sr^-1
srf_integral_nm = np.array([np.trapezoid(r, w) for w, r in zip(srf_wl_nm, srfs)])
band_avg_radiance_w_m2_sr_nm = band_integrated / srf_integral_nm           # W m^-2 sr^-1 nm^-1
```

Guards the backend must implement. Each one corresponds to a finding above, and each deserves a unit test:
1. **Reject non-tabulated spectra** for every emitter, BSDF parameter and SRF: floats on emitters (become D65), `rgb` values, 3-channel bitmaps, `d65`, `blackbody` without an explicit range, and `uniform` SRFs (P1–P5, P7, P12, M3). Build all spectra from the material pack as `regular` or `irregular`.
2. **Check coverage:** each spectrum's table must cover [min SRF λ, max SRF λ], because Mitsuba returns 0 outside a table without warning (P6).
3. Use `specfilm` only (never `hdrfilm`) and read channels **by name** (P8). Set `component_format = "float32"` (P9).
4. **Reproducibility:** box filter and a fixed `block_size` on the CPU. Treat GPU output as reproducible to about 10⁻⁶ only (Q6).
5. **Sampler:** default to `stratified` (or `multijitter`), never `ldsampler` when error bars come from seed scatter (Q5 D).
6. **No analytic `sphere` area emitter seen from inside** (Q4b side finding). Keep the cube furnace as a regression test.
7. Keep the case 4a and 4b oracles from this spike as L1 validation tests.

**On the simulation grid** (plan 6.3: "nominally 1 nm ... SRFs applied afterwards"): with Mitsuba that would mean a 2100-channel `specfilm`. Per-band noise would grow as √2100 and per-sample film cost would be about 3.5 µs. **Not viable.** Render directly with the sensor's SRFs. Where post-hoc resampling is needed (smile, keystone, several sensors from one render), render a modest intermediate grid, for example 50–100 box or triangular bands, and resample from that. Decide this together with WP-1.6.

## Limitations and unknowns

- **Untested variants:** `llvm_ad_*` (no libLLVM; brief says do not install) and CUDA/OptiX (no NVIDIA GPU). The code paths are the same as Metal and scalar, so LLVM should agree, but it is unverified. LLVM is the vectorised CPU path and the only CPU path where Python plugins are fast; its determinism (likely atomics, like Metal) is unknown.
- **Spatially varying spectral materials are unsolved.** Mitsuba has no per-texel spectral texture: 3-channel bitmaps are RGB-upsampled and 1-channel bitmaps are spectrally flat (P12). Untested options: one BSDF per material id (split meshes), `blendbsdf` between spectral end-members with a scalar weight map, a Python `register_texture` plugin (slow in scalar), or a custom C++ plugin (a custom build). This affects WP-1.3 and 1.5 directly and probably deserves its own spike.
- **Spectral sky illumination is untested.** `envmap` is RGB-based, so a spectral sky dome needs `constant` or `directional` emitters with tabulated spectra, a mesh dome with spectral area emitters, or a custom emitter. Combined with the sphere finding, the sky-dome design needs its own check.
- **Only two scenes**, flat and trivial geometry. Timing and noise projections for real scenes, with textures, BVH depth and shadows, are extrapolations.
- **Only the directional emitter, `diffuse` BSDF, `area` emitter and `path` integrator** were exercised beyond smoke tests. Rough BSDFs and media (`volpath`) are not checked across 400–2500 nm.
- **Python plugins:** only a Python integrator was run. Python films, emitters and sensors exist (`mi.register_*`) but are untested.
- **Floating-point floor:** Mitsuba works in float32, both the wavelength CDF and the accumulation. No bias is visible at about 1 × 10⁻⁴ (Metal) or 7 × 10⁻⁴ (CPU, 3 SE). Behaviour at 10⁵+ spp per pixel, where float32 accumulation could start to matter, is untested.
- **The sphere-emitter root cause is a hypothesis** from reading the source, not verified with a patched build. It has not been reported upstream: that would be an outward-facing action for the orchestrator or user to decide.
- **`d65` source oddity:** `d65.cpp` has `spectral_resolution() { return (MI_CIE_MAX - MI_CIE_MAX) / ... }`, which always returns 0. It had no observable effect here; noted only.
- **The 0.65% sphere bias was a surprise**, as were the definition-order channels (contradicting the docs), the silently accepted 3-channel `data` tensor, and Metal's lack of speed-up at many bands.
- **Packaging:** WP-0.2 lists "a `spike` optional dependency group" at the repo root. Per the brief the spike has its own `pyproject.toml` and `uv.lock` instead, and nothing at the root was touched.
