# Spike S1c (WP-0.4): common random numbers by rendering one wavelength at a time in a monochrome variant

## Verdict

**The method buys shape consistency and sensor independence, not cheapness.** At equal variance, for a sensor with few bands or any broad band, the conventional spectral (hero-wavelength) render is **5 to 30 times cheaper** on CPU (review estimate). The monochrome method wins for adjacent-band shape and for hundreds of channels: its pixel spectrum is a mixture of the material spectra to about 1 × 10⁻⁸, against 4–18% for a hero render at 256 spp.

**The shared-path hypothesis holds, with conditions.** Rendering each transfer wavelength separately in a monochrome variant, with scalar reflectances set in place and the same sampler seed, makes every wavelength follow identical light paths, provided:
- the integrator's Russian roulette is off (`rr_depth` beyond a finite `max_depth`);
- the BSDFs are of the safe kind (Q7);
- on `scalar_rgb`, no material has zero throughput in every channel (a keep-alive channel is needed, Q1c). Without it, one exactly-zero reflectance decorrelates the whole render.

- **Primary acceptance measure (reviewer's criterion a).** The RMS relative residual of a single-render pixel spectrum from the span of the six material spectra is **1 × 10⁻⁸ (Metal) and 8 × 10⁻⁸ (CPU)**, which is float32 level. The hero-wavelength render has 2.1% (independent sampler) and 0.8% (stratified), 1024 spp, 64 seeds.
- **Noise matches the ideal common-sample estimator.** It equals the prediction computed from the area fractions and the material spectra: adjacent-band correlation +0.738 (predicted +0.737), lag 7 −0.196 (−0.199), one-render SD 1.73% (1.75%) at 1024 spp.
- **Unbiased and in agreement with the spectral variant.** Image means agree with the area-weighted mixture and with an independent 2-D radiosity solution of a V-groove (|z| < 5 throughout). Pixel × band z against S1b's spectral-variant result has RMS 1.00–1.02.
- **Cost.** One render per transfer wavelength, 421 of them. In-place update is ~0.2 ms and never rebuilds the acceleration structure or recompiles a Metal kernel.
  - For 421 wavelengths at 256 spp per wavelength (measured per-wavelength cost, extrapolated ×421 and in spp for 512²): **CPU 64² 62 s, 512² 73 min; Metal 64² 3.3 s, 512² 95 s.**
  - On the CPU, packing three wavelengths into the three channels of `scalar_rgb` is bit-identical and 3.0× faster (24 min at 512²). With a keep-alive channel only two channels carry wavelengths, so expect about 2× rather than 3× (not measured).
  - One hero-wavelength `specfilm` render with 421 channels and the same samples per wavelength (26,944 spp) is extrapolated at 1.7× the CPU time and **32× (64²) to 60× (512²) the Metal time**. It also gives no shared noise.
  - The method needs about 421× more path samples than an integrator that carried all wavelengths along one path, which stock Mitsuba does not have.
- **Scope.** The method breaks for any surface or medium whose sampling depends on wavelength: `plastic`, `roughplastic`, `dielectric`, `roughdielectric`, `mask`, media, and a `blendbsdf` with a wavelength-dependent weight. Lambertian, `roughconductor` (with wavelength-dependent eta, k and fixed α), `conductor` and constant-weight `blendbsdf` are safe.
- **Backend recommendation: use it for spectral shape, under the "Requirements for the render backend" below.** See also "Review corrections".

All numbers come from scripts and committed outputs in this directory. Machine: Apple M2, macOS, `mitsuba==3.9.1`, `drjit==1.5.0` (pinned in `uv.lock`). Other agents were using the machine, so timings are rough.

```bash
bash spikes/s1c_common_random_numbers/run_all.sh [metal|cpu|all]
mise exec -- uv run --project spikes/s1c_common_random_numbers pytest spikes/s1c_common_random_numbers/tests -m slow   # 33 tests, about 2 minutes (132 s, loaded machine)
```

## Setup facts

- **Variants.** `mi.variants()` lists `scalar_rgb`, `scalar_spectral(_polarized)`, `llvm_ad_{rgb,mono,spectral}(_polarized)` and `metal_ad_{rgb,mono,spectral}(_polarized)`. On this machine `llvm_*` fails to initialise (no system LLVM) and CUDA is absent.
  - **There is no `scalar_mono`.** The only runnable monochrome variant is `metal_ad_mono`, which reads 1-channel images.
  - **On the CPU the equivalent is `scalar_rgb`.** A float or `uniform` reflectance is (ρ, ρ, ρ), so channel 0 is read (and the three channels equal to float32).
  - All CPU numbers below are `scalar_rgb` channel 0; "mono" means `metal_ad_mono` or that.
- **Reused code.** Copied unchanged from S1b into this directory: `material.py`, `b_material_checks.py` (maps B1/B2/B3, the geometry-split mesh builder, the area-overlap oracle), `a5_sky_basis.py` and `sky.py` (textured dome). `s1lib.py` is the S1b copy with `OUTPUT_DIR` overridable by `S1C_OUTPUT_DIR`.
- **Seeds.** All render seeds are hashed with `numpy.random.SeedSequence` from the base seeds in each script, and recorded in every JSON.
- **Conventions.** Box filter, `block_size` 16, independent sampler unless stated.
- **Mechanism.** `crn.py`:
  - scene with `uniform` reflectances, distinct initial values per material;
  - for wavelength λ `params[...reflectance.value] = ρ_k(λ)` then `params.update()`;
  - same seed; the source is a float 1.
- **Transfer grid.** The 14 S1b bands need nodes from 380 to 2520 nm (SRF support ±2 FWHM), 250 render wavelengths at 5 nm (441 for 64 contiguous bands). ADR-0001's default 400–2500 nm would cut the first and last band.

## Q1. Are the paths identical? Yes, with `rr_depth` beyond `max_depth`

**(a) Single bounce** (`q1_paths.py`, tests `test_q1a_*`). S1b's mixed-pixel scenes B2 (up to 25 partial texels of 6 materials per pixel) and B3 (× brightness through `blendbsdf`), 64 spp, `independent` and `stratified`.

- Per pixel, 6 material weights are solved by float64 least squares from 8 wavelengths; 4 other wavelengths are predicted.
- Residual of the prediction (max over 1536 pixel-wavelengths):

| | same seed | different seed per wavelength (control) |
|---|---|---|
| CPU | 6.1 × 10⁻⁷ – 9.2 × 10⁻⁷ | 26% – 47% |
| Metal | 2.4 × 10⁻⁷ – 2.9 × 10⁻⁷ | 32% – 53% |

- **Why this level.** float32 accumulation of 64 samples gives ~1 × 10⁻⁷ per value. The 6-column fit amplifies it by the condition number (< 20), so a residual of a few 10⁻⁷ is exactly what shared paths give.
- **Recovered weights.** They match the area fractions within the Monte Carlo noise (max |Δ| 0.16 at 64 spp, 2.7σ of √(¼/64) over 1536 values).

**(b) Interreflection** (`groove_line`, tests `test_q1b_*`). V-groove of two faces (opening 60°), nadir sun or constant sky.

- **Oracle.** With paths fixed, a path contributes a product of reflectances, so the pixel is a polynomial of degree ≤ `max_depth − 1` in the reflectances. Chebyshev fit on 17 values of r (ρ_left = r, ρ_right = 0.6 r), prediction of 5 held-out values:

| setting | held-out relative residual, CPU / Metal |
|---|---|
| default `path`: `rr_depth` 5 (sun, independent) | **6.2 × 10⁻² / 2.2 × 10⁻²** |
| default `path`, constant sky | 9.9 × 10⁻² / 4.7 × 10⁻² |
| default `path`, sun + sky | 6.8 × 10⁻² / 4.1 × 10⁻² |
| **`rr_depth` 100 > `max_depth` 9** (all of the above, both samplers) | **6.2 × 10⁻⁷ … 1.4 × 10⁻⁶ / 3.0 × 10⁻⁷ … 3.2 × 10⁻⁷** |

- **Every place a random number can depend on reflectance** (from `path.cpp`, `diffuse.cpp`, `blendbsdf.cpp`; tests in `outputs/q1_paths_*.json`):

| place | depends on reflectance? | evidence |
|---|---|---|
| Russian roulette `rr_prob = min(max(throughput)·η², 0.95)` | **yes** (once `depth ≥ rr_depth`) | residual 2–10% above |
| roulette's `next_1d()` call | no: the call is made at every bounce whether roulette is active or not | read in `path.cpp`; consumption cannot differ |
| `diffuse::sample` | no: `sample1` unused, `sample2` → cosine hemisphere, ρ only in the weight | source; Q1a |
| `blendbsdf` component choice `sample1 > weight` | only through `weight`; a constant (or per-texel, wavelength-independent) brightness is safe | `test_q1b_other_...[blend=0.7]` 1.1 × 10⁻⁶; Q7 unsafe case with a wavelength-dependent weight |
| emitter selection and emitter direction sampling | no: by `sampling_weight` and geometry; two emitters in one render (sun + constant) are safe | 6.4 × 10⁻⁷ |
| BSDF/emitter MIS weights | no: they depend on pdfs, not on reflectance; the constant-sky scene uses MIS | 6.6 × 10⁻⁷ |
| integrator stops a path at exactly zero throughput (`throughput_max != 0`) | **yes on `scalar_rgb`; harmless on wavefront variants** | see Q1c |
| `stratified` sampler | same result as `independent` | all rows |

- **Setting that removes the roulette dependence:** `"rr_depth": N` with N larger than a *finite* `max_depth`. Roulette off is unbiased for the truncated sum. `max_depth = -1` with roulette off would never end in a closed scene.
- **`max_depth` counts the camera ray:** `max_depth = N` gives N − 1 bounces (checked against the series).
- **Depth is a per-scene choice** (review slab model, ω = single-scattering albedo, soil 0.2, ω 0.95): truncating at depth 20 misses 1.7% of the energy for LAI 6 and 3.9% for LAI 10. So 20 is too low for dense canopies: use ≥ 40 for canopies at 0.5% tolerance, ≥ 60 for 0.1% up to LAI 10, and 1 + ln(tol)/ln(ρ) for closed cavities. Record the truncation bias with the output. In the V-groove the tail decays about as (0.645 ρ)^N, not (0.5 ρ)^N.

**(c) An exactly-zero reflectance** (`q1c_zero.py`, `outputs/q1c_zero_*.json`, two tests). Mitsuba's `path` stops a path when `throughput_max == 0`. In scalar mode the sampler is seeded once per pixel and its stream runs on through that pixel's samples, so one early stop shifts every later sample. V-groove under a `constant` sky, ρ_right 0.6, 32 spp, 4 hashed seeds, right face; reference ρ_left = 10⁻⁶; per-render noise (spatial SD/mean) 0.34:

| render, compared with the reference | difference |
|---|---|
| `scalar_rgb`, ρ_left = 0 | **RMS 21–26%** (decorrelated) |
| `scalar_rgb`, ρ_left = 10⁻⁵ (control) | max 2–3 × 10⁻⁵ (shared) |
| `scalar_rgb`, ρ_left = 0 in channel 0, **keep-alive** 0.5 in channel 2 | max 2.4–3.0 × 10⁻⁶ |
| packed `rgb`, a material zero in **all** channels | RMS 21–26% |
| packed `rgb`, a material zero in one channel, positive in another | RMS 9 × 10⁻⁷ |
| `metal_ad_mono`, ρ_left = 0 | RMS 9 × 10⁻⁷ (harmless: one random stream per sample) |

- The review also found that float32 underflow of very small reflectances (10⁻⁹ and below over several bounces) has the same effect on `scalar_rgb`; clamping to a small positive number is therefore not a fix.
- The stop criterion is the maximum over channels. A single zero channel is harmless while another channel of the same material is positive; a packed render fails only when a material is zero (or underflows) in all of its channels.
- The keep-alive channel must be positive for **every** material. It costs one of the three channels.

## Q2. Is noise shared in practice? Yes: it equals the prediction of an ideal common-sample estimator

`q2_noise.py`, `q2_spectral.py`, `q2_prediction.py`. S1b's B2 scene (16 × 16 px), 14 bands, **64 hashed seeds**, the same seeds in both methods. Mono band values are assembled with the S1b sun spectrum: band_j = Σᵢ Aⱼᵢ K(λᵢ), where A is the exact (S1 quadrature) integral of response × E × hat function. They are therefore S1b's film quantity.

**Following the scientific review of S1b**, the discriminating measures are:
- (a) the residual of each single-render pixel spectrum from the span of the six pure-material band spectra (G w, least squares, no constraints; RMS over bands relative to RMS of the spectrum; median over 64 × 256 pixel-seeds);
- (b) the adjacent and lag-7 correlation against the prediction for an ideal common-sample estimator (`common_sample_prediction`, which uses no render: the multinomial covariance of the area fractions, mapped through the exact material band spectra);
- (c) the one-render noise level.

Correlations are pooled over pixels and seeds as in S1b b5. The 95% bootstrap CI over seeds is in brackets. Jitter is the SD over bands of the relative error, median over pixel-seeds.

| scene / method | sampler, spp | (a) mixture residual | (b) adjacent corr | (b) lag 7 corr | (c) one-render SD | jitter |
|---|---|---|---|---|---|---|
| **B2 mixed, this method (Metal, 64 seeds)** | independent, 1024 | **1.3 × 10⁻⁸** | **+0.738** [0.737, 0.739] | **−0.196** [−0.203, −0.189] | 1.73% | 1.33% |
| prediction, ideal common-sample estimator | independent, 1024 | 0 | +0.737 | −0.199 | 1.75% | 1.55% |
| **B2, this method (Metal)** | stratified, 1024 | **1.3 × 10⁻⁸** | +0.738 | −0.206 | **0.484%** | **0.375%** |
| B2, this method (CPU `scalar_rgb`, 64 seeds) | independent, 256 | 7.7 × 10⁻⁸ | +0.737 | −0.193 | 3.46% | 2.66% |
| B2, this method (Metal) | independent, 256 | 9.3 × 10⁻⁹ | +0.738 | −0.197 | 3.44% | 2.64% |
| B2, hero-wavelength `scalar_spectral` (reproduced here) | independent, 1024 | 2.1 × 10⁻² | −0.269 | +0.622 | 5.95% | 5.60% |
| B2, hero-wavelength (reproduced here) | stratified, 1024 | 8.1 × 10⁻³ | −0.263 | −0.164 | 2.82% | 2.83% |
| **S1b published**, B2 | independent / stratified, 1024 | not measured | −0.27 / **−0.26** | +0.63 / **−0.17** | 5.88% / 2.71% | 5.62% / **2.83%** |
| B1 pure pixel, hero (reproduced) | stratified, 1024 | 1.9 × 10⁻³ | | | 0.42% | **0.39%** (S1b: 0.39%) |
| **B1 pure pixel, this method (Metal)** | any | **3 × 10⁻⁸** | | | **0** (deterministic; float32 ~10⁻⁷) | **1 × 10⁻⁷** |

- **S1b's two numbers are reproduced** by `q2_spectral.py` with the same code and scene, which validates the comparison.
- **The shared-noise requirement is met.** The mixed-pixel spectrum of one mono render is a mixture of the six materials to 10⁻⁸. The hero render's is 0.8–2.1% off the mixture span (4.2% at 256 spp).
- **The "right target" is the prediction, not +1.** The mono render's noise is exactly the noise of the mixture fractions. Its adjacent correlation (+0.74) and lag 7 (−0.2) are the spectral contrast of the six materials, as the reviewer said.
- **S1b's 2.8% mixed-pixel jitter is mostly decorrelation, not fraction noise.** Of it, 0.375% (stratified, 1024 spp) is the fraction noise that any method has at that spp (the mono render's own jitter, equal to the prediction in the reviewer's 0.37–0.39%); the rest is shape error that sharing removes. For the independent sampler the mono jitter is 1.3% against 5.6%.
- **Noise level at equal spp.** Mono is about 3.4× (independent) and 5.8× (stratified) lower than the hero render at equal spp *per render*. At equal cost this is not an advantage (Q6).
- **Contiguous grid (reviewer point 4).** 64 contiguous Gaussian bands tile 400–2500 nm (FWHM 33 nm), B2, 16 seeds, independent:

| method | (a) residual | adjacent | lag 7 | SD |
|---|---|---|---|---|
| mono, 256 spp per wavelength (Metal) | 1.8 × 10⁻⁸ | +0.985 | +0.543 | 3.38% |
| prediction | 0 | +0.985 | +0.544 | 3.55% |
| hero, 256 spp | 18% | +0.195 | −0.074 | 22.2% |
| hero, **4096 spp** (= 256 × 64 / 4 samples per band) | **4.5%** | +0.195 | −0.072 | 5.5% |

  Hero-render noise falls as 1/√spp; the residual does too, but it is nowhere near float level at any affordable spp.
- **B1 z-scores.** The per-wavelength image-mean z reaches 5.1 for B1 (pure pixels) because the standard error is float32 rounding (~10⁻⁷) of a deterministic value, with a relative bias of 5 × 10⁻⁷. Read that z as noise-free; B2 is the statistical case.

## Q3. Is it unbiased? Yes

**(a) Mixed pixels** (`q2_noise.py` outputs; test `test_q3a_*`). Oracle: area fractions from texel/pixel overlap × tabulated ρ_k(λ), no render. 64 seeds, 250 wavelengths (nodes), `independent`.

| spp | variant | max over wavelengths of image-mean relative error | max \|z\| (SE from the seeds) |
|---|---|---|---|
| 256 | CPU | 4.3 × 10⁻⁴ | 1.54 |
| 256 | Metal | 4.2 × 10⁻⁴ | 2.29 |
| 1024 | Metal | 4.4 × 10⁻⁴ | 2.93 |
| 1024 stratified | Metal | 5.0 × 10⁻⁵ | 1.48 |

`test_q3a_*` (24 seeds, 128 spp) accepts an image-mean error up to 1.5% and |z| < 5 with SE about 0.3%, so it detects only biases of about **1.5% and above**; the table above is the finer measurement.

The z-scores of different wavelengths are strongly correlated because the noise is common, so 250 wavelengths are not 250 independent tests. Band image means: z ≤ 2.9.

**(b) Interreflection** (`q3_groove.py`, `crn.groove_radiosity_oracle`). V-groove, 2 m faces, opening 60°, nadir sun and constant sky.

- **Oracle:** a Nyström solution of the 2-D radiosity integral equation with the exact strip–strip kernel, Richardson-extrapolated. Self-consistency (n 1500/750 vs 1000/500) ≤ 2 × 10⁻⁴ (4 × 10⁻⁴ at ρ = 0.9).
  - It is an independent code, not a render. The textbook closed form B = ρ(E + F·B) with F = 1 − sin(α/2) assumes uniform radiosity and is **low by about 5% at ρ = 0.9** (−5.07%) (test `..._closed_form_uniform_radiosity_is_not_exact`).
- **Result.** Per pixel column, 4 wavelengths of the S1b library plus a synthetic (0.9, 0.9) pair, default roulette (`rr_depth` 5, `max_depth` −1) and `rr_depth` 100:
  - Metal: 32 seeds × 512 spp, max |z| 2.28, max image-mean error 6.6 × 10⁻⁴.
  - CPU: 16 seeds × 256 spp, max |z| 3.2, max image-mean error 2.0 × 10⁻³ (the SE of the image mean at 16 seeds × 256 spp is about 1 × 10⁻³).
  - SE includes the oracle's 5 × 10⁻⁴.
- **Roulette is unbiased:** it changes variance only. Both settings pass.
- **Finite length.** On the CPU the groove length does not matter above 25 m half-length (image mean identical to 4 digits from 25 to 4000 m). On Metal, long thin triangles are inaccurate (pitfall 4).

## Q4. Does it reproduce the spectral variant? Yes

`q4_compare.py`. Same scene, same 64 seeds, 14 bands, assembled with the S1b sun spectrum. z = (m_mono − m_spec) / √(SE²_mono + SE²_spec) per pixel and band (3584 values):

| mono variant | sampler, spp | z RMS | max \|z\| | fraction beyond 4 | image mean, max relative difference |
|---|---|---|---|---|---|
| Metal | independent, 256 | 1.003 | 3.94 | 0 | 2.5 × 10⁻³ |
| Metal | independent, 1024 | 1.018 | 4.22 | 2.8 × 10⁻⁴ | 9.6 × 10⁻⁴ |
| Metal | stratified, 256 | 1.009 | 3.61 | 0 | 4.5 × 10⁻⁴ |
| Metal | stratified, 1024 | 1.013 | 3.89 | 0 | 4.9 × 10⁻⁴ |
| CPU | independent, 256 | 0.995 | 3.95 | 0 | 1.9 × 10⁻³ |

`test_q4_*` (24 seeds, 128 spp) likewise detects only biases of about **1.5% and above** (per-band image mean); smaller ones are bounded only by the 64-seed table above.

The z-RMS of 1.00 shows that the two methods agree within their Monte Carlo errors. The image-mean difference is dominated by the hero render's noise (its error against the oracle is 2.1 × 10⁻³ at 256 spp independent; the mono one is 4 × 10⁻⁴).

## Q5. Sources and what Mitsuba reads (non-spectral variants)

`q5_sources.py`, `q5_units.py`; hand values; both `scalar_rgb` and `metal_ad_mono`.

**Semantics.** Plate ρ under a nadir sun of irradiance E: pixel = ρE/π; under `constant` radiance L: pixel = ρL.

| passed as | reflectance | emitter radiance / irradiance |
|---|---|---|
| **float**, or `uniform` | exact (0.4 → 0.4/π to 3 × 10⁻⁶) in all channels | exact (E = 2 → 2ρ/π; L = 2 → 2ρ) |
| **1-channel float `bitmap`** (raw or not, any filter) | exact | exact (`area` dome, 3-channel bitmap with equal channels too) |
| `rgb` with equal components | exact | exact |
| `rgb` unequal | `scalar_rgb`: **three channels carry the three values** (0.2, 0.5, 0.8 → channels 0, 1, 2); channel 0 reads only red. Mono: **luminance** 0.2126 r + 0.7152 g + 0.0722 b (0.4579) | same |
| 3-channel `bitmap` | as `rgb` (raw or not) | as `rgb` |
| `regular`, `irregular` table | **error** (`eval(): not implemented!`; on Metal an opaque "error while performing a custom differentiable operation") | same |
| `{"type": "spectrum", "value": [(λ, v)…]}` | **silently converted to RGB through the CIE curves**: a table with 0.4 up to 700 nm and 0.9 beyond renders 0.1273 = 0.4/π; the SWIR 0.9 is ignored | not tested |
| `d65` default illuminant | | 1.0 (normalised): no trap in these variants |

- **Safe parameter types:** float, `uniform`, 1-channel float `bitmap`, grey `rgb`. Prove: `test_q5_value_semantics_...`.
- **Unsafe:** tabulated spectra (loud), `spectrum` lists (quiet), non-grey `rgb`.
- **Units: what the film value is** (reviewer point 5). In the monochrome route there is no band response. The pixel value is the transfer itself, K_dir = ρ cos θ/π in sr⁻¹ (radiance per unit irradiance on a plane normal to the beam).
  - In the spectral variant the `specfilm` band value is film_j = K·∫R_j dλ. For ρ = 0.4, E = 1: film_j/∫R_j dλ is within 0.34% of 0.4 cos35°/π for each of the 14 bands (16 seeds; `outputs/q5_units.json`), and film_j ≈ 21.3 × K because ∫R_j = 21.3 nm.
  - **A band's transfer is therefore the film value divided by ∫R_j dλ.** The assembled mono band values in Q2/Q4 are film-like (they include ∫R_jE), exactly as S1b's.

**Sources, per-wavelength K** (16 seeds × 256 spp, 4 wavelengths each, |z| < 5).

| source | hand value | CPU rel. error (z) | Metal rel. error (z) |
|---|---|---|---|
| `directional` irradiance 1 (K_dir) | ρ cos35°/π | 2 × 10⁻⁶ (deterministic) | 2 × 10⁻⁷ |
| `constant` radiance 1, open horizontal plate | ρ | +1.4 × 10⁻⁴ (0.6) | −4.1 × 10⁻⁴ (−1.8) |
| textured dome, iso | ρ | −3.9 × 10⁻⁵ (−0.2) | −2.3 × 10⁻⁴ (−1.3) |
| dome, zenith 1 + 1.5 μ, open / **well** | ρ G/π, G = closed form | −1.1 × 10⁻⁴ / −2.1 × 10⁻⁴ | −3.5 × 10⁻⁴ / +2.8 × 10⁻⁵ |
| dome, circumsolar + horizon (cs_hz), open | ρ G/π, G continuous | +2.6 × 10⁻³ (2.8) | +2.6 × 10⁻³ (1.8) |

- cs_hz differs from the dome as built (G_disc) by +2.1 × 10⁻³; S1b found the same representation error (0.29%).
- The relative error is **identical at every wavelength** (same seed, ρ factors out), which is the common-noise property made visible.

**Three further checks** (coordinator point 3; `outputs/q5_sources_*.json`):
- **(a) `constant` lights from below the horizon.** Plate tilted 60°, no ground, ρ = 0.5, L = 1: `constant` gives **0.50025**; the dome (upper hemisphere only) gives **0.37492** (hand: ρ(1 + cos 60°)/2 = 0.375, z −0.7).
  - **The isotropic basis for 3D scenes is the dome's.** `constant` equals it only for an open horizontal receiver.
  - Use `constant` only for K_sky,iso of a horizontal, unobstructed receiver. Otherwise use the dome with an isotropic bitmap.
- **(b) Parallax.** Receiver 10 m off the dome centre, cs_hz basis (5° cusp), result vs the centre-based dome:

| dome radius | d/R | open plate | in a well |
|---|---|---|---|
| 1 × 10³ m | 0.01 | **−0.9%** (z −13) | **−3.4%** (z −18) |
| 1 × 10⁷ m CPU (d/R = 10⁻⁶) | | +0.09% (z 1.3) | +0.22% (z 1.2) |
| 1 × 10⁶ m Metal (d/R = 10⁻⁵) | | +0.06% (z 0.8) | +0.21% (z 1.0) |

  With the smooth zenith basis the parallax is below 10⁻³ at d/R = 0.01, so the basis matters. **Dome radius 10⁷ m on the CPU, 10⁶ m on Metal** (10⁷ was not tried on Metal). S1b's 10³ m is too small.
- **(c) Direct and sky renders share camera samples.** Material 0 at ρ = 1, others ≈ 0, deviations of each pixel from the area-fraction expectation, same seed: correlation 0.960–0.969 (CPU) between the sun render and the constant-sky render, against −0.07–0.13 with different seeds. (0.99 on Metal.) The 4% not shared is the sky's own direction-sampling noise.

## Q6. Cost

`q6_cost.py`, `q6_extrapolate.py`, S1b scene B2 (7200 triangles). "Measured" is a timed render; "extrapolated" multiplies it.

**Measured.**

| | CPU `scalar_rgb` | Metal `metal_ad_mono` |
|---|---|---|
| (a) scene load | 9–41 ms (first load 41 ms) | 5–41 ms |
| in-place `params.update()` of 6 reflectances | 0.1–0.5 ms | 0.1–0.4 ms |
| (b) one wavelength, 64², 256 spp | 0.148 s | 7.8 ms (first render in a process: 0.23 s cold, 17 ms with the on-disk kernel cache) |
| one wavelength, 512² | 0.65 s at 16 spp | 0.226 s at 256 spp |
| reload + render instead of update + render | 0.17–0.22 s vs 0.15 s (render dominates; the 14 ms reload is hidden at 64²) | **0.17–0.18 s the first two times (kernel recompiled), 12–26 ms later**; update + render never recompiles |

- **Acceleration structure.** Time of update + 1-spp render after a reflectance change vs a plain 1-spp render, CPU 64²: 1.33 ms vs 1.19 ms (+0.14 ms). After moving the vertices: 5.45 ms (+4.3 ms rebuild). Metal: 2.14 vs 1.95 ms, vertex move 4.16 ms. **A reflectance update does not rebuild the BVH.**
- **JIT.** `dr.kernel_history` after warm-up: every render after an update is a `cache_hit` in all 4 wavelengths tried, so the kernel is reused. Only the first render of the process compiles.
- **Spectral variant, per-sample cost** with N contiguous `specfilm` channels (64², 16 spp):

| channels | CPU µs/sample | Metal µs/sample |
|---|---|---|
| 14 | 0.18 | 0.053 |
| 64 | 0.29 | 0.14 |
| 128 | 0.40 | 0.29 |
| 256 | 0.59 | 0.63 |
| 421 | 0.94 | 0.96 |
| 421 at 512² (4 / 16 spp) | 1.03 | 0.81 |

  The cost is linear in channels with a fixed part: 421 channels are 5.3× the cost of 14 (CPU), 18× (Metal at 512²). Measured directly with a contiguous 421-channel `specfilm` (below the 1022 cap), so nothing is inferred from 14 separated bands.

**Extrapolated** (×421 wavelengths; CPU 512² from 16 to 256 spp linearly; the spectral render at 26,944 spp = 256 × 421/4, i.e. the same samples per wavelength with 4 wavelengths per hero sample):

| size | CPU mono ×421 | CPU mono, 3 wavelengths per render | CPU spectral, same samples | Metal mono ×421 | Metal spectral, same samples |
|---|---|---|---|---|---|
| 64², 256 spp | 62 s | 21 s | 104 s | **3.3 s** | 106 s |
| 512², 256 spp | 4400 s (73 min) | 1470 s (24 min) | 7300 s | **95 s** | 5700 s (95 min) |

- **RGB packing (CPU, measured).** Setting the three channels of an `rgb` reflectance to three wavelengths gives images bit-identical to three separate renders (max relative difference 0) and 3.0× faster (12 triples, 256 spp). It needs the same shared-path conditions.
- **Cost relative to an ideal.** The shared-noise result rests on ≈ 421 times more path samples than a one-path-all-wavelengths integrator would need (stock Mitsuba has none). Against the hero render at equal samples per wavelength, mono wins only because the spectral per-sample cost grows with the channel count.
- **Hero render at equal noise level.** In the 64-band comparison (Q2) the hero render at 4096 spp has 5.5% SD and 4.5% mixture residual, against 3.4% and 2 × 10⁻⁸ for mono at 256 spp per wavelength. Mono uses 441 × 256 = 113 k path samples per pixel there and the hero render 4.1 k, 27× fewer. **Mono buys shape consistency, not raw noise per path sample.**
- **Quote cost at equal variance.** For few-band or broad-band sensors the review estimates that the hero render is 5–30× cheaper on CPU at equal variance. Equal-spp or equal-samples-per-wavelength comparisons (the tables above) overstate the method's advantage. The method pays off for adjacent-band shape, hundreds of channels, and reuse of one cube for many sensors.

## Q7. Limits

`q7_limits.py`. Plate under a constant sky (MIS), 16 spp, 32 seeds, two parameter settings A and B standing for two wavelengths.

- **Corr** is the correlation of per-pixel relative noise between A and B.
- **SD ln(x_B/x_A)** is the single-render jitter of the *ratio* K_B/K_A (spectrum shape); 0 with shared paths.

| case | corr | SD ln(x_B/x_A) | verdict (from source) |
|---|---|---|---|
| `diffuse`, ρ 0.2 vs 0.7 | 1.0000 | 0 | safe |
| `roughconductor`, η, k, specular_reflectance vary, α fixed | 1.0000 | 1 × 10⁻⁵ | **safe with fixed α** (source: sampling uses α only; Fresnel only scales the weight) |
| `blendbsdf`, constant weight, child ρ varies | 1.0000 | 0 | safe |
| `blendbsdf`, weight 0.2 vs 0.8 | **0.707** | **7.1%** | unsafe |
| `plastic`, diffuse ρ 0.1 vs 0.8 | **0.857** | **3.9%** | unsafe (`m_specular_sampling_weight = s/(d_mean + s)`; probability uses Fresnel and the diffuse mean) |
| `roughplastic`, diffuse ρ 0.1 vs 0.8 | **0.931** | **2.7%** | unsafe (same) |
| `roughplastic`, int_ior 1.3 vs 1.7 | **0.972** | **1.6%** | unsafe |

Metal reproduces these to 3 digits. For comparison the noise itself is 6–10% per render here.

**Plugin inventory** (`outputs/q7_limits_*.json`, from the wheel's plugin list). BSDFs present in 3.9.1: blendbsdf, bumpmap, conductor, dielectric, diffuse, hair, mask, measured, measured_polarized, normalmap, null, plastic, pplastic, principled, principledthin, roughconductor, roughdielectric, roughplastic, thindielectric, twosided. **Absent:** rpv, hapke, ward, phong, roughdiffuse, difftrans.

The classification is from reading the v3.7.1 source on GitHub (the installed 3.9.1 plugins were tested numerically only for the rows above):

| BSDF | verdict | reason |
|---|---|---|
| `diffuse`, `twosided` (of a safe child), `null`, `bumpmap`/`normalmap` (normal map wavelength independent) | safe | sampling ignores ρ |
| `conductor` | safe | deterministic mirror; Fresnel only in the weight |
| `roughconductor` | safe unless α depends on wavelength | `sample1` unused; VNDF sampling uses α only |
| `blendbsdf` | safe iff the weight is wavelength independent | `sample1 > weight` |
| `dielectric`, `thindielectric` | **unsafe** if η varies with wavelength (dispersion) | `sample1 ≤ F(η)` selects reflection; refraction direction uses η. η is a scalar in this version, so dispersion exists only by changing it per render |
| `roughdielectric` | **unsafe** with dispersion | same, plus the refracted direction |
| `plastic`, `roughplastic`, `pplastic` | **unsafe** | lobe probabilities use Fresnel(η) and `m_specular_sampling_weight` from the diffuse mean (tested) |
| `principled` | **unsafe if specular/metallic/η vary** | lobe probabilities use `metallic`, `spec_trans`, Fresnel(η); not `base_color`. Not tested |
| `principledthin` | safe only with wavelength-independent `diff_trans` and `spec_trans` | it has a diffuse-transmission lobe whose choice never uses `base_color` (review, source reading) |
| custom bi-Lambertian leaf (ρ, τ) | safe with a **fixed** lobe probability and compensating weights | review verified to 1.6 × 10⁻⁶; choosing the lobe by ρ/(ρ+τ) breaks sharing |
| `mask` | **unsafe** if opacity varies | `sample1 < opacity` |
| `hair`, `measured` | not examined | |

Media (`homogeneous`, `heterogeneous`) and `volpath` sample distance with σ_t(λ), so any chromatic medium is unsafe. Not tested.

## Requirements for the render backend

For WP-1.5. Mechanism: per-wavelength monochrome rendering with one seed (common random numbers), chosen for shape consistency and sensor independence.

1. **Prefer a wavefront variant** (`metal_ad_mono`; `llvm_ad_mono` or CUDA once verified). Use `scalar_rgb` only with a keep-alive channel.
2. **Never rely on clamping** reflectances away from zero. Keep a regression test with an exact zero.
3. **Integrator:** `path` with `rr_depth` > a finite `max_depth`. Choose the depth per scene from the highest single-scattering albedo (Q1) and record the truncation bias.
4. **Transfer grid** chosen from the scene's material spectra to a stated tolerance, on ρ and on a nonlinear proxy (such as ρ²), covering every band's support. Never a fixed 5 nm default (see below).
5. **Sources:** float or `uniform` unit sources; `directional` for the direct term; textured dome for the sky bases.
6. **Materials allowed:** `diffuse`; `twosided` of a safe child; `conductor`; `roughconductor` with fixed α; `blendbsdf` with a wavelength-independent weight; `principledthin` with fixed `diff_trans` and `spec_trans`; a custom bi-Lambertian leaf with a fixed lobe probability. **Reject everything else.**
7. **Metal geometry:** triangle aspect ratio ≤ 25:1, and validate centimetre-scale geometry.
8. **One seed per cube**, box filter, fixed `block_size`.
9. **Quote cost at equal variance.**

**Transfer grid evidence** (review, real leaf spectra from OpenSpecLib). Uniform 5 nm nodes give 2.0–3.2% maximum pointwise error across the red edge for one bounce and 3.9–6.1% for a canopy form, with a systematic positive bias at the foot of the edge; ADR-0001's 0.6% is optimistic. An adaptive grid built from the material spectra meets 0.2% with about the same node count (383–407 over 400–2400 nm). Interpolation is on top of the render noise and is not reduced by more samples.

**Other settings.**
- Set reflectances as `uniform` parameters with `mi.traverse` + `params.update()` (never reload; on Metal a reload recompiles). Give every material a distinct initial value (pitfall 1). Never pass tables, `spectrum` lists or non-grey RGB.
- **K_dir** (per unit irradiance on a plane normal to the beam): `directional`, irradiance 1.0. The value carries no ∫R.
- **K_sky,iso:** `constant` radiance 1.0 only for a horizontal unobstructed receiver; otherwise the textured dome with an isotropic bitmap, because `constant` also radiates from below the horizon (60° plate: 0.50 against 0.375). The ADR's K_sky,iso should name the dome as the definition.
- **K_sky,j:** S1b's textured mesh dome with a 1-channel float bitmap, radius 10⁷ m on CPU and 10⁶ m on Metal. Direct and sky renders are separate and use the same seed (correlation 0.96–0.99).
- **Band assembly:** exact hat-function integrals (`crn.assembly_matrix`) on the chosen nodes; a band transfer is film/∫R_j dλ. Nodes must reach the SRF support (±2 FWHM; 380–2520 nm for S1b's 14 bands).
- **Cost expectation:** a 512² cube of 421 wavelengths at 256 spp is about 95 s on Metal and 24–73 min on the CPU without keep-alive packing (measured per wavelength, extrapolated).

## Pitfalls found

1. **Identical BSDFs are merged.** Shapes with equal BSDF properties become one mesh (`name = " + "`) with one traverse key; in-place updates then address several materials at once or the key for the second shape does not exist (`KeyError`). Use distinct initial values (the helper does; a test guards it).
2. **No `scalar_mono`.** The CPU monochrome route is `scalar_rgb` and a plain RGB image is returned: take channel 0, and never pass unequal `rgb`.
3. **Default Russian roulette breaks path sharing.** Use `rr_depth` beyond a finite `max_depth`. `max_depth` counts the camera ray (N − 1 bounces).
4. **Metal accuracy for long thin geometry.** In the groove, half-lengths of 100 m (faces 2 m wide) give −0.18% (z 4.6), 200 m give −2.3% and 1000 m give −8% (sun) or −16% (constant). The CPU is exact from 25 m up to 4000 m. The review traced this to triangle aspect ratio (−8.2% at 1000:1; 25:1 is safe). Separately, centimetre-scale creases lose about 0.5% on both variants (indication only, 4 seeds).
5. **`spectrum` lists are silently turned into RGB** (visible only), tabulated `regular`/`irregular` raise (with an opaque error on Metal); non-grey `rgb` becomes luminance on Metal and separate channels on the CPU.
6. **`constant` emitter radiates from below the horizon**; it equals the isotropic dome basis only for an open horizontal receiver.
7. **Dome parallax and radius.** 1000 m radius gives −0.9% (open) and −3.4% (well) at 10 m offset (cs_hz); use 10⁷ (CPU) / 10⁶ m (Metal).
8. **Film value vs transfer.** The spectral film carries ∫R_j dλ; the mono value does not.
9. **A deterministic pixel makes z meaningless.** B1 pure pixels have SE at float32 level: use an absolute tolerance. (5 × 10⁻⁷ relative error appears as z = 5.)
10. **`blendbsdf`, `plastic` and other lobe-selecting BSDFs decorrelate** if their parameters vary with wavelength (Q7).
11. **Metal reload recompiles kernels** (0.17 s) where an in-place update does not.
12. **The transfer grid must cover the band supports** (380–2520 nm for the 14 bands).
13. **The textbook V-groove closed form is wrong** (about 5% low at ρ = 0.9): the radiosity varies along a face.
14. **An exactly-zero (or underflowing) reflectance decorrelates a `scalar_rgb` render** (Q1c).
15. **Float32 level.** Shared-path identity is verified to a few 10⁻⁷ (Metal) and 10⁻⁶ (CPU); "identical" means identical decisions, not bit-identical sums across different reflectances.

## Tests

33 slow tests in `tests/`, about 2 minutes (132 s, loaded machine) on an Apple M2 (one uses Metal and is skipped without it). They need `-m slow`.

| file | questions | oracle |
|---|---|---|
| `test_q1_paths_slow.py` (10) | Q1a, Q1b, Q1c (zero reflectance, keep-alive, RGB packing, Metal), update keys | linear mixture algebra; polynomial in r (degree `max_depth` − 1) with a control that must fail; a shared-path reference render |
| `test_q2_q3_q4_slow.py` (6) | Q2, Q3a, Q4 | exact material band spectra (mixture residual); the multinomial prediction; area-overlap fractions; the spectral variant in a subprocess with the same seeds |
| `test_q3b_q5_q6_q7_slow.py` (17) | Q3b, Q5, Q6, Q7 | 2-D radiosity solution; hand values (ρ/π, ρ, ρ(1 + cos60°)/2, ρG/π); spectral film/∫R; bit equality of update vs reload; source-derived safe/unsafe classification |

Tolerances are stated in each docstring with their origin: float32 accumulation, a z-score bound |z| < 5 against the SE of independent seeds, the oracle's own uncertainty, and a margin against the control.

## Not verified

- **CUDA** (`cuda_ad_*`) and **LLVM** (`llvm_ad_mono`, `llvm_ad_rgb`): not available on this machine. The Linux CPU route is unmeasured. CI runs on Ubuntu, where the last float32 bit can differ (the tests use tolerances ≥ 10× the observed residuals).
- **Dome radius 10⁷ m on Metal** (10⁶ m tested). Dome parallax was tested with the cs_hz basis only.
- **Interpolation error of K between 5 nm nodes** for interreflecting scenes; only single-bounce linear K is exact.
- **Float32 underflow decorrelation, the canopy depth figures, the grid errors, the aspect-ratio and crease biases, the bi-Lambertian leaf and the 5–30× equal-variance cost** come from the scientific review's scripts, which are not committed here; they were not re-run for this revision.
- **Speed-up of RGB packing with a keep-alive channel** (two wavelengths per render) is not measured.
- **`principled`, `principledthin`, `hair`, `measured`, `mask`, `dielectric`, media** were classified from the source (v3.7.1, not 3.9.1) without a numerical test.
- **CPU mixed-pixel run at 1024 spp**: dropped (the 64-seed run was aborted at 28 min on a loaded machine); CPU is covered at 256 spp × 64 seeds. The cost figures were measured while other jobs shared the machine.
- **512² timings** are single-wavelength renders at reduced spp (CPU 16) scaled linearly (linearity checked only at 64²); the spectral 512² per-sample cost was measured at 4 (CPU) and 16 (Metal) spp.
- **Metal spectral with 421 channels** compiled and ran here (shown in `q6_cost_metal_ad_spectral.json`), but Metal spectral stalls S1b saw with Python plugins were not revisited.
- **Closed scenes with high albedo** (P13) and multi-material interreflection beyond the 2-face groove were not tested.

## Review corrections

| change | evidence |
|---|---|
| Zero reflectance is not harmless on `scalar_rgb`; the earlier test was vacuous (deterministic pixels) and is replaced; keep-alive channel added | Q1c, `q1c_zero.py`, `test_q1b_exact_zero_reflectance_*` (measured here) |
| RGB packing fails when a material is zero in every channel. The review said one packed zero is enough; we measured that one zero channel beside a positive one is harmless | Q1c table (measured here) |
| `max_depth` 20–40 replaced by a per-scene rule; groove tail (0.645 ρ)^N | review slab and groove models |
| Fixed 5 nm grid replaced by an adaptive grid to a stated tolerance | review, OpenSpecLib leaf spectra |
| Headline: cost at equal variance; the justification is shape consistency and sensor independence | review equal-variance comparison |
| Metal error follows aspect ratio; crease bias noted | review |
| `principledthin` safe with fixed `diff_trans`/`spec_trans`; bi-Lambertian leaf rule; fixed α for rough conductors | review source reading and test |
| Closed form B = ρ(E + F·B) is about 5% low, not 5.5% high | −5.07% at ρ 0.9 (review); the test already asserted this direction |
| `test_q6` no longer asserts a timing ratio | flaky on a loaded runner; bit equality and unchanged traverse keys kept |
| Detection limit of `test_q3a`/`test_q4` stated (about 1.5%) | their tolerances |
