# Spike S1b (WP-0.3): spectral sky and spatially varying spectral materials in stock Mitsuba 3

## Verdict

*Revised in WP-0.3b after the scientific review. Corrections C1–C10 of that package are marked "(0.3b)". Numbers marked (0.3b) come from `w3b_*.py` and `outputs/w3b_*`; every other number comes from the committed outputs of the original spike.*

**A. Sky illumination.**

*In the framing of ADR-0001* (the renderer outputs K_dir and K_sky,j for unit-radiance, spectrally flat sky basis functions g_j(ω), one per render), the best stock route is a **textured mesh dome**:
- one hemispherical triangle mesh carrying an `area` emitter whose radiance is a **1-channel `bitmap` of g_j in (φ, μ)**;
- a 1-channel bitmap is spectrally flat at every wavelength, and Mitsuba importance-samples it;
- it is C++ only and ran on both variants tested here (`scalar_spectral` and `metal_ad_spectral`).

Three basis shapes were tested, with a black well as occluder and in the open: isotropic, zenith-dependent (1 + 1.5 μ), and circumsolar cusp plus horizon band. The dome matches what it represents within 0.21% on the CPU and 0.14% on Metal (|z| ≤ 2.6). It matches the continuous basis within 0.29%, at a 256 × 512 texture and 64 × 128 mesh, where the representation error is ≤ 7.6 × 10⁻⁴. Cost: 2.9 µs per sample on the CPU (one block, so one core) and 0.10 µs on Metal, on 16 × 16 px images. The camera must be inside the dome. Its occlusion of the directional sun does not matter under ADR-0001, because K_dir is a separate render.

**Limits of the textured dome (0.3b; A.6):**
- **Radius.** It must be at least 1000 times the scene half-extent plus relief, or a fixed 1 × 10⁷ m. The spike's 1000 m dome with a 1 cm receiver at the centre never tested this. A receiver offset by d from the centre sees the circumsolar-plus-horizon basis wrong by about 0.1% (open plate) and 0.37% (45° well) at d/R = 0.001, by 1% and 3.7% at 0.01, and by up to 11% and 37% at 0.1; a receiver 0.01 R above the dome's base plane loses 3.7%. Two entries were confirmed by render. R = 10⁷ m reproduces R = 10³ m for the centred case (≤ 5 × 10⁻⁵, same seeds).
- **The map uv = (azimuth / 2π, cos zenith).** It was tested for one sun (40° zenith) and one 5° cusp. At 256 × 512 texels and a 64 × 128 mesh, the error in the cusp's contribution on an open plate is under 0.1% for a 5° cusp at 40° and 75° sun zenith, +0.5% at 10°, and −16% at 2°; for a 1° cusp it is −0.05% at 40°, +22% at 10° and −77% at 2°; for a 0.25° cusp it is −4% even at 40°. **This parameterisation is unsuitable for suns within about 15° of the zenith and for any realistic solar aureole**, which falls by an order of magnitude within about a degree of the limb. The render backend must either fold the aureole inside a stated angular radius into the direct term, or use a sun-centred parameterisation. That is an open decision, not designed here.
- **`constant` is not the dome's isotropic basis in 3D.** For the isotropic basis, `constant` with a flat table is **exact for an open horizontal plate** and cheapest. But it lights from below the horizon. On a plate tilted by 60° with no ground, `constant` gives 1.00 × reflectance, the dome's isotropic basis (1 + cos 60°)/2 = 0.75 (rendered 0.7499). For 3D scenes the lower-hemisphere boundary must be defined; the two disagree on slopes and at scene edges. That is also an open decision.

*For the brief's original question* (one emitter for an arbitrary L_sky(direction, λ)), stock Mitsuba has no such emitter:
- `envmap` is sRGB × D65, so 0 beyond 830 nm (tested exactly 0 at 900 and 1650 nm).
- `sunsky` is 0 beyond about 720 nm (tested exactly 0 at 760 nm and beyond).
- `constant` is isotropic.

Four routes work:
- **Python-registered emitter, `orss_tabulated_sky`:** exact, every A1–A4 case within 0.25% in every band. It is GIL-bound at 22–71 µs per sample in scalar, and on Metal its kernels compile only for some configurations.
- **`directional` quadrature:** exact unoccluded. The earlier "35–40% wrong with 32 nodes" came from 4 polar nodes × 8 azimuths, of which one polar node lies inside the 45° cone. Against the number of polar nodes in the 45° well (0.3b): −35% at 4, +7.7% at 8, +6.0% at 16, +5.2% at 32, −1.4% at 64, +1.5% at 128, −0.2% at 256. The rejection stands because convergence is slow and non-monotone, and the shadows are hard-edged.
- **Dome of per-patch `area` emitters:** within 0.6% of the continuous sky at 8 × 16. Its real disadvantages are one emitter (and one mesh) per patch, and piecewise-constant radiance. "It blocks the directional sun" applies equally to the recommended textured dome and is not what separates them.
- **`constant`:** isotropic only.

Under ADR-0001 the λ-dependence of the sky moves out of the renderer. That removes the need for any of these. **Every 1% check passed for every mechanism in what it represents. Their failures are of representation (quantised occlusion, sun blocking, the limits above), never of transport.**

**B. Spatially varying spectral reflectance.**

Stock Mitsuba does it exactly by three routes, and a Python texture is a fourth:
- **Geometry split:** one mesh per material, with brightness as a face attribute driving `blendbsdf`.
- **`blendbsdf` trees** over nearest-filtered 1-channel bitmaps: either a chain or a bit-plane tree.
- **A Python spectral index texture.**

All four compute the same estimator from the same random numbers: images agree to ≤ 5 × 10⁻⁶. All pass B1 (pure pixels), B2 (pixels mixing up to 25 partial texels of 6 materials) and B3 (brightness × index) per band and per pixel.

**The mixture is exact per band in expectation.** Every band's image mean is within 0.4% of the area-weighted mixture in B1–B3 (0.28% in B2), and per-pixel z-scores have RMS 1.04–1.09 (t₁₅ expects 1.07).

**It is not exact per render, and a single multi-channel `specfilm` render does not give common noise across bands (0.3b rewrite of the earlier mechanism).** A mixed pixel's per-band noise stays at the √(N/spp) level even with the `stratified` sampler: c = 0.23, against 0.035 for a pure pixel.
- *Mechanism.* There is one wavelength number per camera sample, and 4 lanes a quarter of the cumulative response apart. 14 equal bands therefore form 7 sample groups, and each band uses 2 of them. Bands j and j + 7 use the same two groups and **do share sub-pixel positions**. Their correlation of −0.17 is not decorrelation: it is the spectral contrast between the six test materials. An ideal common-sample estimator on the same scene gives −0.21 at lag 7.
- *What discriminates* (B2 mixed map, 1024 spp, `stratified`). Hero render against ideal common-sample estimator; the NumPy model (16 seeds) and the renders (16 seeds, hero against one render per channel with a shared seed) agree:

  | Statistic | Hero, model | Hero, render | Ideal common sample, model | Shared-seed renders |
  |---|---|---|---|---|
  | adjacent-band correlation | −0.27 | −0.27 | +0.74 | +0.73 |
  | one-render relative SD | 2.7% | 2.7% | 0.46% | 0.46% |
  | shape jitter | 2.8% | 2.8% | 0.37% | 0.38% |
  | RMS relative residual from the span of the six material spectra | 4.6 × 10⁻² | 4.7 × 10⁻² | 10⁻¹⁴ | 7.6 × 10⁻⁴ |

  The reviewer's values (−0.26 against +0.73; 2.7% against 0.46%; 2.8% against 0.37–0.39%; 4.6 × 10⁻² against 7.5 × 10⁻⁴) agree within the confidence intervals (±0.01 for the adjacent correlation). The residual of the shared-seed renders is float32 and filter-weight rounding.
- *Pure pixels.* The adjacent-band value of −0.40 with the `independent` sampler is the multinomial result −2p/(1 − 2p) with p = 1/7 (committed run −0.39; with `stratified` −0.50).
- *Conclusion.* ADR-0001 decision 3 (common noise across channels) is not met by one multi-channel `specfilm` render. **But stock Mitsuba can meet it: one render per channel with the same seed does**, shown here for single-bounce Lambertian with a directional source. Adjacent correlation +0.73, one-render SD 0.46%, jitter 0.38%, residual 7.6 × 10⁻⁴. Two renders with the same seed and different emitters agree per pixel and band to 4 × 10⁻⁷. This holds for every mechanism. Whether it holds with multiple bounces and MIS, and at what cost (14 renders here), is S1c's question.

**Cost against the number of spectra K, and against the number of texels:**
- Geometry split: flat in K, about 0.26–0.29 µs per sample up to K = 1024, **on the CPU only**. On Metal the committed data rise from 0.084 to 4.62 µs per sample (55 times).
- Geometry split against texel count (0.3b, CPU, K = 32): load time 2.6–5.9 µs per texel and 360–770 B per texel, linear in the texel count; time per sample flat within noise (0.25–0.45 µs) from 128² to 1024² texels. A large raster therefore costs memory and load time (linear extrapolation: 10⁸ texels ≈ 36 GB and ≈ 5 min to load), and needs quads merged into rectangles or one coarser mesh per material.
- `blendbsdf` trees: O(K), 33 µs per sample for a chain at K = 1024. On Metal they do not compile at K ≥ 256 within 300 s, and bit-plane K = 1024 fails with a kernel error.
- Python texture: flat in K, but about 24 µs per sample in scalar. On Metal it is fast when it compiles; at K = 4 and 32 it stalled for more than 300 s.

**Bilinear filtering of an index map is wrong.** Index maps must be nearest-filtered. The image-mean error depends on the map: 8.8–10.0% for random per-texel labels (B2), and for random labels on blocks of 1, 4 and 15 texels about 9.6–9.7%, 2.6–3.0% and 1.0% (0.3b; noise floor 0.45%). Per-pixel errors at block boundaries exceed 100%. Nearest filtering has no bias at the pixel scale.

**`blendbsdf` weights above 1 are clipped** (0.3b): a weight of 1.5 gives the unblended material. Brightness above 1 must go into the spectrum, with the product kept at or below 1.

**C. Recommendation for WP-1.5.**
- **Sky basis functions** (ADR-0001 with Amendment 1):
  - `K_sky,iso`, which the renderer must always produce, comes from a `constant` emitter with a flat tabulated radiance of 1 W m⁻² sr⁻¹ nm⁻¹. This is exact **for an open horizontal plate** (A5 `iso`): film_j = ∫R_j K_sky,iso dλ, so the band's transfer is K_j = film_j / ∫R_j dλ (∫R_j dλ = 21.29 nm for these bands). For 3D scenes the dome's isotropic basis, with a defined lower boundary, replaces it (open decision).
  - Every anisotropic `K_sky,j` comes from a textured mesh dome whose bitmap holds g_j, within the limits above (radius, sun near the zenith, aureole). Basis shapes are normalised as in A.5.
  - `K_dir` comes from a `directional` emitter with flat irradiance of 1 W m⁻² nm⁻¹ on a plane normal to the beam, Mitsuba's `directional` convention (S1). It is a separate render without a dome.
- **Materials:** geometry split, with face-attribute brightness in [0, 1].
- **Python plugins:** keep `orss_tabulated_sky` and `orss_spectral_index` as reference implementations, not production paths. Both can stall Metal compilation.
- **Mixed-pixel noise:** needs common random numbers. One render per channel with a shared seed does it in stock Mitsuba for the case tested; one multi-channel render cannot. S1c decides the mechanism.
- **Open decisions (not designed here):** (1) how the aureole inside a stated angular radius of the sun is handled: folded into the direct term, or a sun-centred dome parameterisation; (2) the lower-hemisphere boundary of the isotropic basis in 3D scenes; (3) the normalisation convention of the basis functions (A.5).

---

All numbers come from the scripts and committed outputs in this directory: the original spike's, and, where marked (0.3b), those of WP-0.3b (`w3b_*.py`, `outputs/w3b_*`, tests `test_*` with `wp03b` in the name). Machine: Apple M2, macOS, Python 3.12, `mitsuba==3.9.1`, `drjit==1.5.0` (pinned in `uv.lock`, as in S1).

**Conventions, revised to follow the merged S1 and ADR-0001:**
- **Seeds.** Render seeds are hashed from fixed base seeds with `numpy.random.SeedSequence` (`s1lib.derive_seeds`) and recorded in every output JSON.
- **Determinism.** Every scene uses a box filter and `block_size` 16.
- **Tables.** Every scene table spans 250–2650 nm and is checked to cover every band's support (`s1lib.assert_covers`; S1 P6/P20).
- **Statistical rule.** Every Monte Carlo check is |z| < 5 against an SE from independent seeds, besides the 1% criterion.
- **Helpers.** `s1lib.py` is the merged S1 version, copied unchanged.
- **WP-0.3b seeds.** Each `w3b_*` script records its base seed (in the file and in its JSON): noise model 20263101 (`SeedSequence.spawn`), noise renders 20263102, renders 20263110–20263150, texel scaling 20263160; tests use the bases 4401–4433 and 4242 named in each test.

```bash
bash spikes/s1b_spectral_sky_texture/run_all.sh [cpu|metal|probes|all]   # regenerates every output
uv run --project spikes/s1b_spectral_sky_texture pytest spikes/s1b_spectral_sky_texture/tests -m slow
```

| Script | Question | Output |
|---|---|---|
| `a0_probes.py` | which stock emitters reach the SWIR; pitfalls; Python emitter on Metal; determinism | `outputs/a0_probes.json` |
| `a_sky_checks.py MECH VARIANT` | A1–A4, L(ω, λ) skies: `constant`, `directional`, `dome`, `pyemitter` | `outputs/a_{mech}_{variant}.{csv,json}` |
| `a_metal_pyemitter_cases.py` | A1–A4, Python emitter on Metal, one process per case | `outputs/a_pyemitter_metal_ad_spectral.{csv,json}` |
| `a5_sky_basis.py MECH VARIANT` | ADR-0001 framing: unit-radiance basis functions, `constant`, `texdome`, `pyemitter` | `outputs/a5_{mech}_{variant}.{csv,json}` |
| `b_material_checks.py MECH VARIANT` | B1–B3 and bilinear corruption: `chain`, `bitplane`, `geometry`, `pytexture` | `outputs/b_{mech}_{variant}.{csv,json}` |
| `b5_mixed_pixel_noise.py` | is the mixture exact per band; mixed-pixel noise across bands | `outputs/b5_mixed_pixel_noise.{csv,json}` |
| `b4_scaling.py VARIANT` | B4: time and memory against K | `outputs/b4_scaling_{variant}.{csv,json}` |
| `c_recommended.py` | C: the recommended material route and the sky emitter, self-checking | `outputs/c_recommended.json` |
| `summarize.py` | cross-mechanism tables | `outputs/summary_{a,b}.csv` |
| `w3b_noise_model.py` (0.3b) | NumPy model (no Mitsuba) of hero-wavelength sampling against an ideal common-sample estimator | `outputs/w3b_noise_model.{json,log}` |
| `w3b_noise_renders.py` (0.3b) | hero render against one render per channel with a shared seed; same seed, other emitter | `outputs/w3b_noise_renders.{json,log}` |
| `w3b_numerics.py` (0.3b) | dome parallax, uv-map cusp error, texel sizes, quadrature against node count | `outputs/w3b_numerics.{json,log}` |
| `w3b_renders.py PART` (0.3b) | `radius`, `parallax`, `tilt`, `blend`, `bilinear` renders | `outputs/w3b_renders_PART.json` |
| `w3b_texel_scaling.py` (0.3b) | geometry split against texel count | `outputs/w3b_texel_scaling.{json,log}` |
| `w3b_lib.py` (0.3b) | shared helpers (noise statistics, sky scenes) | n/a |
| `tests/` | A2 (Python emitter), A5 (textured dome), B2 (three mechanisms); 0.3b: `constant` and stock emitters, dome radius and parallax, band noise, filtering and blend weights | pytest `-m slow` |
| `sky.py`, `material.py`, `s1lib.py` | mechanisms, oracles, helpers | n/a |

**Bands and units:**
- 14 Gaussian bands, FWHM 20 nm, centres 420, 578.5, ..., 2480 nm; 10 lie beyond 830 nm.
- `film_j = ∫ R_j L dλ` in W m⁻² sr⁻¹ (S1).
- Expected values come from `s1lib.integrate_product`, which is exact for products of piecewise-linear tables.

**z-scores are correlated.** One camera sample carries 4 wavelengths, ¼ of the SRF-sum CDF apart. With 14 equal bands, bands j and j + 7 share a draw, so the 14 z-scores are about 7 independent values and visibly repeat with period 7. In the summary tables, "max |z|" is the maximum over bands, not a 14-way test.

---

## A. Sky illumination

### A.0 What exists in stock Mitsuba (probes)

Evidence: `a0_probes.py` → `outputs/a0_probes.json`, plus source reading of v3.9.1. A plate with ρ = 0.5 sits under a "white" sky (L = 1 at all λ), so the ideal ratio film_j / (ρ ∫R_j) is 1.

| Emitter | 450 nm | 550 nm | 700 nm | 800 nm | 900 nm | 1650 nm | 2200 nm |
|---|---|---|---|---|---|---|---|
| `constant`, tabulated L = 1 | 0.994 | 1.011 | 0.993 | 1.006 | 1.001 | 0.994 | 1.013 |
| `envmap`, white RGB bitmap | 1.133 | 1.052 | 0.718 | 0.599 | 0.000 | 0.000 | 0.000 |
| `envmap`, spectral data with sigmoid = 1 | 1.133 | 1.051 | 0.717 | 0.599 | 0.000 | 0.000 | 0.000 |
| `sunsky`, band-averaged plate radiance (W m⁻² sr⁻¹ nm⁻¹) | 0.213 | 0.208 | 0.166 | 0 | 0 | 0 | 0 |
| patch dome 8 × 16, black BSDF | 1.011 | 0.994 | 1.005 | 0.996 | 1.005 | 0.997 | 1.004 |
| patch dome 8 × 16, no BSDF (default `diffuse` 0.5) | 1.011 | 0.994 | 1.005 | 0.996 | 1.005 | 0.997 | 1.004 |

The patch dome's flat triangles subtend a projected solid angle of 3.14159 sr against π, so a black dome should give 1.00000.

Other probes:
- Two environment emitters → `[parser.cpp:1720] At dictionary node "root": failed to instantiate scene plugin of type "scene": [Scene] Only one environment emitter can be specified per scene.`.
- An all-zero `regular` reflectance → `[parser.cpp:1720] At dictionary node "reflectance": failed to instantiate texture plugin of type "regular": [distr_1d.h:586] ContinuousDistribution: no probability mass found!`.
- Python-plugin determinism (sky emitter + index texture, box filter, `block_size` 16): identical across thread counts and repeats: **True**. Control without `block_size`: hashes differ: True.

Python emitter on Metal, 8 × 8 px, 64 spp:

| Direction sampler | Integrator | Symbolic loops | Status | First render incl. compile (s) |
|---|---|---|---|---|
| discrete_distribution | direct | True | did not finish within 120 s (killed) | – |
| alias | direct | True | did not finish within 120 s (killed) | – |
| alias | path | True | did not finish within 120 s (killed) | – |
| alias | path | False | did not finish within 120 s (killed) | – |

| # | Mechanism | Beyond 830 nm? | Direction dependence | Notes |
|---|---|---|---|---|
| 1 | `constant` + tabulated spectrum | yes | none | Uniform-sphere sampling: half the samples go below the horizon. It lights a tilted plate from below the horizon too (A.6). |
| 2 | Dome of flat triangle patches, each a mesh with its own `area` emitter and `regular` spectrum (`sky.dome_patches`, `dome_meshes`) | yes | piecewise constant per patch | One emitter per patch. A real surface: it occludes the `directional` sun and an outside camera. Needs an explicit black BSDF. |
| 3 | Quadrature of `directional` emitters, E_i = L(ω_i, λ) w_i (`sky.sky_quadrature`) | yes | N delta directions | Exact unoccluded when L is a low-order polynomial in μ. Occlusion is all-or-nothing per node; the error under occlusion against the number of polar nodes is in A.6. Every emitter's `sampling_weight` must be in common units with the sun's. |
| 4 | Python environment emitter `orss_tabulated_sky` (`sky.register_tabulated_sky_emitter`) | yes | trilinear in (μ, φ, λ) | Exact. Alias-table importance sampling over (μ, φ) cells. GIL-bound in scalar; Metal compile stalls. |
| 5 | **Textured dome** (`a5_sky_basis.texdome_shape`): one hemisphere mesh, uv = (φ/2π, μ), `area` emitter whose radiance is a 1-channel `bitmap` of g(φ, μ) | yes, spectrally flat | bilinear in (φ, μ) | C++ only; ran on scalar and Metal. The emitter importance-samples the bitmap: `area.cpp` calls `sample_position` on spatially varying radiance and maps uv through `eval_parameterization`. For a λ-dependent sky this needs one dome per separable term; for ADR-0001 basis functions one dome per basis. |
| 6a | `envmap` (RGB bitmap or 4-channel spectral `data`) | **no** | yes | `srgb_model_eval(coeff) × scale × D65`; D65 is 0 beyond 830 nm. |
| 6b | `sunsky` | **no** | yes | 11 wavelengths, 320–720 nm (`sunsky.h`). |
| 6c | Two environment emitters | n/a | n/a | "Only one environment emitter can be specified per scene." |

### A.1–A.4: an L(direction, λ) sky, against closed forms

**Scene** (`a_sky_checks.py`):
- **Plate:** Lambertian, ρ = S1's plate reflectance (0.20–0.61), horizontal, 20 m × 20 m.
- **Camera:** orthographic, nadir, 16 × 16 px. It views 2 m × 2 m in open cases and 1 cm × 1 cm at the floor centre of a black open well (radius 1 m, depth 1 m: only the cone θ < 45° is visible).
- **Integrator and sampler:** `path` (unlimited depth), `independent` sampler.
- **Sky:** L(θ, λ) = L0(λ)(1 + a(λ) cos θ).
  - L0 = 0.08 (450/λ)³ + 0.004 − 0.003 G(1380, 30) − 0.0035 G(1870, 40), in W m⁻² sr⁻¹ nm⁻¹.
  - a = 0 for A1 and 1.5 for A2_sep. For A2_nonsep, a falls from +2.0 at 400 nm to −0.6 at 2500 nm.
  - A2_azimuth uses a 40°-tilted plate under L0(1 + aμ)(1 + c(λ) sin θ cos(φ − 30°)).
- **Sun** (A4): S1's solar irradiance at 35° (open), 30° (visible through the well) or 60° (blocked by the wall).

**Closed forms.** film_j = (1/π) ∫ R_j ρ E dλ, with:
- E_sky = π L0 (1 + 2a/3) for the open plate;
- E_sky = 2π L0 [(1 − μ0²)/2 + a(1 − μ0³)/3], μ0 = cos 45°, in the well;
- E_sun = E_s cos θ_s when the sun is visible.

For A2_azimuth: E = Σ W_knot L_knot, where the weights W integrate the bilinear angular basis × max(0, n·ω) on a 2048 × 4096 grid (error about 3 × 10⁻⁶).

**Discretised oracles:**
- Directional (4 GL nodes in μ × 8 azimuths): Σ visible_i μ_i w_i L(μ_i).
- Patch dome (8 × 16, 240 triangles): Σ_p PSA_p L(μ_mid,p), with exact projected solid angles from Lambert's polygon formula.

**Results**, CPU, 32 hashed seeds (1024 spp for the C++ mechanisms, 256 for the Python emitter). Each cell gives the maximum |relative error| over the 14 bands, with the maximum |z| in brackets. *n/a*: the mechanism cannot represent the case, or has no simple oracle (patch dome in the well). Metal results are in `outputs/a_*_metal_ad_spectral.*` and summarised below.

| Case | constant | directional: vs continuous / vs discretised | patch dome: vs continuous / vs discretised | Python emitter |
|---|---|---|---|---|
| A1 | 5.6e-04 (1.0) | 5.0e-04 / 5.0e-04 (0.9) | 7.4e-04 / 7.4e-04 (1.6) | 1.8e-03 (1.5) |
| A2_sep | n/a | 5.0e-04 / 5.0e-04 (0.9) | 5.1e-03 / 9.5e-04 (1.9) | 2.0e-03 (1.8) |
| A2_nonsep | n/a | 6.0e-04 / 6.0e-04 (1.1) | 5.6e-03 / 9.0e-04 (1.7) | 1.7e-03 (1.5) |
| A2_azimuth | n/a | n/a | n/a | 1.5e-03 (1.4) |
| A3_uniform | 1.3e-03 (2.2) | 3.5e-01 / 1.3e-03 (1.0) | n/a | 2.4e-03 (1.7) |
| A3 | n/a | 4.0e-01 / 2.1e-03 (2.4) | n/a | 2.5e-03 (1.7) |
| A4_open | n/a | 7.4e-04 / 7.4e-04 (1.3) | 9.0e-01 / 9.3e-04 (1.8) | 2.1e-03 (1.4) |
| A4_lit | n/a | 7.4e-02 / 1.4e-03 (1.9) | n/a | 2.0e-03 (1.4) |
| A4_shadow | n/a | 4.0e-01 / 1.5e-03 (1.0) | n/a | 2.5e-03 (1.6) |
| A4_open_uniform | 1.3e-03 (1.4) | 6.0e-04 / 6.0e-04 (1.2) | 9.4e-01 / 7.8e-04 (1.6) | 2.1e-03 (1.5) |
| A4_shadow_uniform | 1.2e-03 (2.1) | 3.6e-01 / 5.1e-03 (3.1) | n/a | 2.5e-03 (1.6) |
| µs/sample (CPU-s per wall-s) | 0.56–0.85 (0.9–1.0) | 0.51–0.90 (0.9–1.0) | 1.18–1.55 (0.8–1.0) | 22.22–70.86 (0.5–1.0) |

Metal (64 seeds × 1024 spp), worst over cases against the discretised oracle: constant 1.5e-03 (max |z| 2.5, 0.03–0.04 µs/sample); directional 1.7e-03 (max |z| 2.4, 0.04–0.04 µs/sample); dome 1.2e-03 (max |z| 2.8, 0.25–0.31 µs/sample).

**A2, Python emitter, separable sky (a = 1.5)** (`outputs/a_pyemitter_scalar_spectral.csv`):

| Band | Centre (nm) | Expected film (W m⁻² sr⁻¹) | Rendered | SE | Rel. error | Rel. SE | z | < 1% |
|---|---|---|---|---|---|---|---|---|
| 00 | 420.0 | 1.48605 | 1.48439 | 0.0013 | -1.11e-03 | 8.8e-04 | -1.26 | yes |
| 01 | 578.5 | 0.780736 | 0.781064 | 0.00084 | +4.19e-04 | 1.1e-03 | +0.39 | yes |
| 02 | 736.9 | 0.330266 | 0.33021 | 0.00034 | -1.69e-04 | 1.0e-03 | -0.16 | yes |
| 03 | 895.4 | 0.129383 | 0.129486 | 0.00013 | +7.91e-04 | 1.0e-03 | +0.76 | yes |
| 04 | 1053.8 | 0.128255 | 0.128271 | 0.00014 | +1.20e-04 | 1.1e-03 | +0.11 | yes |
| 05 | 1212.3 | 0.195954 | 0.195937 | 0.00021 | -8.90e-05 | 1.0e-03 | -0.08 | yes |
| 06 | 1370.8 | 0.0891002 | 0.0892651 | 0.0001 | +1.85e-03 | 1.2e-03 | +1.60 | yes |
| 07 | 1529.2 | 0.0710647 | 0.0709866 | 6.3e-05 | -1.10e-03 | 8.8e-04 | -1.25 | yes |
| 08 | 1687.7 | 0.04722 | 0.04724 | 5.1e-05 | +4.24e-04 | 1.1e-03 | +0.39 | yes |
| 09 | 1846.2 | 0.0259136 | 0.0259049 | 2.6e-05 | -3.35e-04 | 1.0e-03 | -0.33 | yes |
| 10 | 2004.6 | 0.0754473 | 0.0754916 | 7.7e-05 | +5.88e-04 | 1.0e-03 | +0.57 | yes |
| 11 | 2163.1 | 0.094931 | 0.0949376 | 0.0001 | +6.95e-05 | 1.1e-03 | +0.06 | yes |
| 12 | 2321.5 | 0.0530686 | 0.0530656 | 5.6e-05 | -5.76e-05 | 1.1e-03 | -0.05 | yes |
| 13 | 2480.0 | 0.0426537 | 0.0427404 | 4.9e-05 | +2.03e-03 | 1.2e-03 | +1.76 | yes |

**A2, Python emitter, non-separable sky (a from +2.0 to −0.6):**

| Band | Centre (nm) | Expected film (W m⁻² sr⁻¹) | Rendered | SE | Rel. error | Rel. SE | z | < 1% |
|---|---|---|---|---|---|---|---|---|
| 00 | 420.0 | 1.72163 | 1.71974 | 0.0015 | -1.10e-03 | 9.0e-04 | -1.23 | yes |
| 01 | 578.5 | 0.853465 | 0.853845 | 0.00092 | +4.45e-04 | 1.1e-03 | +0.41 | yes |
| 02 | 736.9 | 0.339448 | 0.339393 | 0.00035 | -1.64e-04 | 1.0e-03 | -0.16 | yes |
| 03 | 895.4 | 0.124512 | 0.124611 | 0.00013 | +7.98e-04 | 1.0e-03 | +0.77 | yes |
| 04 | 1053.8 | 0.11501 | 0.115024 | 0.00013 | +1.23e-04 | 1.1e-03 | +0.11 | yes |
| 05 | 1212.3 | 0.162917 | 0.162899 | 0.00017 | -1.06e-04 | 1.0e-03 | -0.10 | yes |
| 06 | 1370.8 | 0.0682874 | 0.0684066 | 7.8e-05 | +1.75e-03 | 1.1e-03 | +1.52 | yes |
| 07 | 1529.2 | 0.0497936 | 0.0497418 | 4.4e-05 | -1.04e-03 | 8.8e-04 | -1.19 | yes |
| 08 | 1687.7 | 0.0299961 | 0.0300068 | 3.2e-05 | +3.59e-04 | 1.1e-03 | +0.34 | yes |
| 09 | 1846.2 | 0.0147815 | 0.014774 | 1.5e-05 | -5.12e-04 | 1.0e-03 | -0.50 | yes |
| 10 | 2004.6 | 0.0380451 | 0.0380709 | 3.9e-05 | +6.79e-04 | 1.0e-03 | +0.67 | yes |
| 11 | 2163.1 | 0.0416827 | 0.0416796 | 4.6e-05 | -7.35e-05 | 1.1e-03 | -0.07 | yes |
| 12 | 2321.5 | 0.0198369 | 0.0198299 | 1.9e-05 | -3.53e-04 | 9.7e-04 | -0.36 | yes |
| 13 | 2480.0 | 0.0131451 | 0.0131658 | 1.5e-05 | +1.57e-03 | 1.1e-03 | +1.39 | yes |

**Findings:**
- **1% per-band agreement.** It is reached in every band of every case by the Python emitter and by `constant`. The directional and patch-dome mechanisms reach it wherever their representation is fine, and always against their discretised oracles.
- **Directional quadrature under occlusion.** It misses the continuous truth by 35–40% in the well and 7.4% in A4_lit: with its 4 polar nodes (× 8 azimuths), only the 8 nodes at μ = 0.93 lie inside the 45° cone. More polar nodes do not fix it quickly (A.6, 0.3b).
- **Patch dome with a sun.** It loses the sun (−90%) and matches its sky-only oracle. The textured dome does the same if it shares a render with the sun, which ADR-0001 avoids by rendering K_dir separately.

**Bias versus noise.** The repeat with independent seeds (`outputs/a_pyemitter_scalar_spectral_seeds1000.csv`, base seed + 1000):

| Case | z by band, main seeds | z by band, base seed + 1000 | pooled max abs z | pooled mean rel. error |
|---|---|---|---|---|
| A2_nonsep | -1.2 +0.4 -0.2 +0.8 +0.1 -0.1 +1.5 -1.2 +0.3 -0.5 +0.7 -0.1 -0.4 +1.4 | +0.7 +0.9 +0.2 -1.2 +0.5 +0.9 -0.6 +0.7 +0.9 +0.2 -1.4 +0.6 +1.1 -0.9 | 0.9 | +2.2e-04 |
| A3 | -0.8 +1.6 -0.2 -0.1 +1.6 -1.7 +1.1 -0.8 +1.5 -0.3 -0.2 +1.3 -1.6 +1.0 | +1.2 +0.5 -0.5 -0.1 +0.6 +0.5 -1.1 +1.2 +0.6 -0.4 -0.1 +0.5 +0.6 -1.1 | 1.6 | +2.7e-04 |
| A4_open | -1.1 +0.2 -0.6 +0.9 -0.9 -0.1 +0.9 -1.0 +0.2 -1.0 +0.7 -0.9 -0.1 +1.4 | +1.0 +0.1 -0.4 -1.2 +0.8 +0.3 -0.7 +0.9 +0.0 -0.4 -1.2 +0.9 +0.4 -0.8 | 0.9 | -6.9e-05 |

### A.5: unit-radiance sky basis functions (ADR-0001)

`a5_sky_basis.py`. One basis per render, with radiance g_j(ω) × 1 at every wavelength. The plate's expected value is film_j = (G_j/π) ∫R_j ρ dλ, with the purely geometric factor G_j = ∫_visible g_j μ dω.

**Basis functions:**
- **iso:** g = 1. G = π open, π/2 in the well.
- **zenith:** g = 1 + 1.5 μ. G = 2π open, and 2π[(1 − μ0²)/2 + 1.5(1 − μ0³)/3] in the well.
- **cs_hz:** g = exp(−γ/5°) + 0.5 exp(−μ/0.1). This is a circumsolar cusp around a sun at 40° zenith and 180° azimuth, plus a horizon band. G comes from a 2048 × 4096 midpoint rule; the horizon term agrees with its closed form 2π μ_h²(1 − e^{−1/μ_h}(1 + 1/μ_h)) to 1 × 10⁻⁶.

**Normalisation of the shapes (0.3b).** The atmosphere's coefficients multiply g_j, so the normalisation is part of the basis definition. No single convention was used here: `iso` has g = 1 everywhere; `zenith` has g = 1 at the horizon and 2.5 at the zenith (peak value 2.5, not 1); `cs_hz` has a cusp amplitude of 1 at the sun's direction (peak value 1.0002 including the horizon term there) and a horizon term of 0.5 at μ = 0 (so the peak over the sky is 1 near the sun). A production definition must state one rule (for example peak value 1, or unit G over the open hemisphere) next to each basis, in ADR-0001, because K_sky,j is per unit of that g_j.

**Discretised oracles:**
- **Textured dome:** the exact integral over its flat triangles of the bilinear texture at the barycentrically interpolated uv. It uses an 8 × 8 sub-triangle centroid rule, checked against 16 × 16.
- **Python emitter:** the same midpoint rule on its 129 × 256 knot table.

Results: 32 hashed seeds on the CPU and 64 on Metal. Each cell gives the maximum |relative error| over bands against the discretised oracle and, after the slash, against the continuous one; max |z| against the discretised oracle in brackets.

| Mechanism | Variant | iso_open | iso_well | zenith_open | zenith_well | cs_hz_open | cs_hz_well | µs/sample |
|---|---|---|---|---|---|---|---|---|
| constant | scalar | 1.1e-03 / 1.1e-03 (1.5) | 1.1e-03 / 1.1e-03 (1.5) | n/a | n/a | n/a | n/a | 0.53–0.77 |
| constant | metal | 1.2e-03 / 1.2e-03 (2.6) | 1.8e-03 / 1.8e-03 (3.2) | n/a | n/a | n/a | n/a | 0.03–0.04 |
| texdome | scalar | 1.1e-03 / 1.1e-03 (2.0) | 1.7e-03 / 1.7e-03 (2.0) | 1.1e-03 / 1.3e-03 (2.1) | 1.6e-03 / 1.8e-03 (2.1) | 1.2e-03 / 1.3e-03 (1.7) | 2.1e-03 / 2.9e-03 (1.1) | 2.61–3.37 |
| texdome | metal | 1.0e-03 / 9.9e-04 (2.6) | 1.3e-03 / 1.3e-03 (2.6) | 9.9e-04 / 1.1e-03 (2.5) | 1.1e-03 / 1.1e-03 (2.2) | 9.1e-04 / 1.0e-03 (1.7) | 1.4e-03 / 2.2e-03 (1.4) | 0.09–0.11 |
| pyemitter | scalar | 2.6e-03 / 2.6e-03 (1.8) | 6.0e-03 / 6.0e-03 (3.2) | 2.9e-03 / 2.9e-03 (1.9) | 5.0e-03 / 5.0e-03 (2.7) | 2.9e-03 / 3.2e-03 (1.2) | 7.2e-03 / 7.1e-03 (1.5) | 42.75–91.43 |

**Findings:**
- **Textured dome.** It is correct on both variants, including the cusp cut by the well's rim. Its representation error (discretised against continuous G) is 5 × 10⁻⁶ to 7.6 × 10⁻⁴, and it shrinks with texture and mesh resolution.
- **Noise.** The per-sample relative SD σ₁ (worst band) is about the same for all three mechanisms (`a5_*.json`, `per_sample_rel_sd`): 1.7–3.0 open, 2.3–2.6 in the well, and 5.4–5.9 for cs_hz in the well. The bitmap importance sampling is therefore as good as the Python emitter's cell sampling.
- **Speed.** The textured dome is about 15–30× faster per sample than the Python emitter on the CPU. Both ran on one core here: a 16 × 16 image with `block_size` 16 is a single block. On a large image the dome would also use every core, and the GIL-bound Python emitter would not. On Metal the dome compiled first time in every case: no compile stall.
- **Uv gaps waste samples but cause no bias.** A triangulated hemisphere cannot cover the whole uv square: the zenith ring's degenerate triangles are dropped. Texture samples that land in the gap map to no surface and contribute 0. The pdf of the samples that do land is still the true density, so the estimator stays unbiased, which the zenith and iso cases confirm.
- **Seam.** Clamp wrap mode makes the φ = 0/2π seam non-periodic within half a texel. Keep sharp features away from it, or pad the texture.

**Answers to the original A questions, per mechanism:**

| Mechanism | Correct? | Variance (σ₁, open) | Cost, CPU / Metal (µs per sample) | Scalar / JIT | Limits |
|---|---|---|---|---|---|
| `constant` | exact | about 1.9–2.0 | 0.5–0.9 / 0.02–0.04 | yes / yes | isotropic only |
| Textured dome | exact for its bilinear (φ, μ) table | 1.9–3.0 | 2.6–3.4 / 0.09–0.11 | yes / yes | flat spectrum per dome; camera inside; radius ≥ 1000 × scene extent (A.6); (φ/2π, μ) map unsuitable for suns within about 15° of the zenith and for realistic aureoles (A.6); dome occludes a `directional` sun in the same render; φ seam |
| Python emitter | exact for its trilinear (μ, φ, λ) table | 1.7–2.7 | 22–91, GIL-bound / 0.2–0.45 when it compiles | yes / compile stalls | slow scalar; Metal unreliable; CUDA untested |
| Patch dome | exact for piecewise-constant patches (0.6% vs continuous at 8 × 16) | 1.6–1.7 | 1.2–1.6 / 0.25–0.31 | yes / yes | one emitter and one mesh per patch (240 at 8 × 16); piecewise-constant radiance; occludes the sun and an outside camera, as the textured dome does |
| `directional` quadrature | exact for its nodes; −35% under occlusion with 4 polar nodes (32 nodes), +5% at 32 polar nodes, slow non-monotone convergence (A.6) | about 2.0 (3.7 occluded, 7–10 shadowed with sun) | 0.5–0.9 / 0.04 | yes / yes | hard, quantised sky shadows; common-unit `sampling_weight` needed |

**Python emitter on Metal** (A cases run with symbolic loops disabled):

With a 120 s timeout per case (64 seeds × 128 spp, `outputs/a_pyemitter_metal_ad_spectral.json`), 1 of 11 cases compiled (A4_shadow_uniform) and 10 stalled (A1, A2_sep, A2_nonsep, A2_azimuth, A3_uniform, A3, A4_open, A4_lit, A4_shadow, A4_open_uniform). The cases that ran agree with the closed forms: A4_shadow_uniform max |rel. error| 4.6e-03, |z| ≤ 2.5, at 0.45–0.45 µs per sample. During development the outcome even depended on the sample count: the same A1 scene compiled in about 1 s at 64 and 128 spp, and not within 120 s at 32 spp. In that session `mi.DiscreteDistribution` stalled while the alias table compiled with `direct`, and `path` compiled only with symbolic loops off. In the committed probe run all four configurations stalled (table in A.0). Kernels compiled once are served from Dr.Jit's on-disk cache, so outcomes on another machine may differ.

The stall is in kernel compilation: CPU-bound, no GPU work, and cured by Dr.Jit's kernel cache once a kernel has compiled. In the first full run, 3 of 11 cases compiled; in this regeneration, with different seeds and kernels, only 1 of 11.

The Python *texture* is affected too. It compiled in every B case, but stalled in B4 at K = 4 and 32 (more than 300 s), while compiling at K = 256 and 1024. Every C++-only route compiled in every case, except `blendbsdf` trees at large K (B4).

**Pitfalls found:**
- An all-zero `regular` spectrum is a load error; use `uniform` 0 (merged S1 P16).
- Default BSDFs: a Python-built *emitting* mesh with no BSDF behaved as black (`a0_probes.json`: identical to an explicit black BSDF). A non-emitting shape gets `diffuse` 0.5. A helper occluder such as the well therefore needs an explicit black BSDF; set one on domes too, rather than relying on the default. A correction to the first draft, which assumed the dome default was 0.5.
- With mixed `sampling_weight`s the sun was picked about 0.1% of the time (unbiased, but variance exploded).
- `mi.DiscreteDistribution` inside a JIT-traced Python plugin stalls Metal compilation; use an alias table.
- Python plugins in scalar variants run on about one core (CPU-seconds per wall-second 1.0–1.3).

### A.6 Limits of the textured dome and of `constant` (0.3b)

Scripts: `w3b_numerics.py` (integrals), `w3b_renders.py radius|parallax|tilt` (renders). Outputs: `outputs/w3b_numerics.json`, `outputs/w3b_renders_{radius,parallax,tilt}.json`.

**Dome radius and receiver offset.** A horizontal Lambertian receiver at x, offset from the centre of a hemispherical dome of unit radius with base plane z = 0. A ray from x in direction w meets the dome at p = x + t w and sees g(direction of p) if p_z ≥ 0; a ray that leaves below the base plane sees nothing. G is the integral of that over the receiver's visible hemisphere (midpoint rule 1500 × 3000; doubling the resolution changes G by < 7 × 10⁻⁷, and the centred value agrees with the sun-centred integral to 1 × 10⁻⁶). Basis `cs_hz` (sun at 40° zenith, azimuth 180° = −x). Relative change of G against the centred receiver; offsets along −x and +x (the sun is on the −x side), and the largest change for a +y offset:

| d/R | 5° cusp, open plate: −x / +x | 5° cusp, 45° well: −x / +x | 1° cusp, open: max abs | 1° cusp, well: max abs |
|---|---|---|---|---|
| 0.001 | +0.10% / −0.10% | +0.37% / −0.37% | 0.01% | 0.19% |
| 0.01 | +0.99% / −0.97% | +3.65% / −3.67% | 0.10% | 1.9% |
| 0.05 | +5.3% / −4.5% | +18.0% / −18.5% | 0.86% | 10.8% |
| 0.1 | +11.2% / −8.3% | +35.5% / −37.2% | 2.6% | 31.9% |

For a +y offset the 5° cusp changes by at most 0.13% (open) and 3.1% (well) at d/R = 0.1. A receiver 0.01 R above the base plane changes G by −3.7% (open, 5° cusp), 0.05 R above by −15.0%; 0.01 R below by +3.9%, 0.05 R below by +18.9%. The error is first order in d/R, set by how far the sky point moves: the cusp and the well's rim are where it matters.

*Confirmation by render* (`w3b_renders.py parallax`, 32 hashed seeds from 20263120, R = 20 m, 512 spp open and 1024 spp well, receiver and well offset together towards +x):

| Case | predicted change of G | rendered / centred oracle − 1 | rendered against the offset prediction: max abs rel. error (max abs z) |
|---|---|---|---|
| open, d/R = 0 | 0 | +0.03% | 1.9e-03 (1.6) |
| open, d/R = 0.05 | −4.55% | −4.51% | 1.8e-03 (1.6) |
| open, d/R = 0.1 | −8.32% | −8.30% | 1.8e-03 (1.5) |
| well, d/R = 0 | 0 | +0.13% | 3.3e-03 (1.6) |
| well, d/R = 0.05 | −18.51% | −18.38% | 3.8e-03 (1.7) |

*R = 10⁷ m, centred* (`w3b_renders.py radius`, 32 hashed seeds from 20263110, the same seeds at both radii, so the comparison is paired and not an independent test; the independent-seed comparison is the slow test). Against the integral, R = 10³ m and R = 10⁷ m give the same result: iso open 3.0 × 10⁻³ max abs rel. error (|z| 2.5) at both; `cs_hz` well 3.4 × 10⁻³ and 3.5 × 10⁻³ (|z| 1.1); `cs_hz` open 2.2 × 10⁻³ at both (|z| 1.7). Ratio R = 10⁷ / R = 10³ − 1: at most 1.9 × 10⁻⁵, 4.9 × 10⁻⁵ and 5.0 × 10⁻⁵. Float32 vertices at 10⁷ m resolve about 1 m (10⁻⁷ R) and do no harm.

**Rule.** Use R ≥ 1000 × (scene half-extent + relief), which keeps the parallax error at or below about 0.1% (open plate) to 0.4% (45° well) for a 5° cusp, or a fixed R = 10⁷ m. The spike's 1000 m with a 1 cm receiver at the centre is d/R = 10⁻⁵ and never tested this.

**The map uv = (φ/2π, μ) against a sun-centred integral.** Error of the spike's own discretised dome integral (`a5_sky_basis.g_texdome_discretised`: 256 × 512 texture, 64 × 128 mesh; 8 × 8 sub-triangle rule, and 16 × 16 agrees to 10⁻⁴) against a sun-centred continuous integral of the cusp alone, exp(−γ/w) μ over the open hemisphere:

| Sun zenith | 5° e-fold width | 1° | 0.25° |
|---|---|---|---|
| 75° | +0.03% | −0.19% | −11.0% |
| 40° | +0.04% | −0.05% | −4.1% |
| 10° | +0.54% | +22.0% | −9.1% |
| 2° | −15.7% | −77.2% | −99.0% |

The reviewer's values (5° cusp: < 0.1% at 40° and 75°, +0.5% at 10°, −16% at 2°; 1°: −0.05%, +22%, −77%; 0.25° at 40°: −4%) agree. Texel size of the 256-row map: a row is 0.35° of zenith angle at 40°, 1.29° at 10°, and 5.07° for the top row (the row nearest the zenith spans θ from 0 to 5.07°; the top ring of the 64-ring mesh spans 10.1°). A column spans 0.45° of arc at 40° and 0.12° at 10°.

**This parameterisation is unsuitable for suns within about 15° of the zenith and for any realistic solar aureole,** which falls by an order of magnitude within about a degree of the limb. The render backend must either fold the aureole inside a stated angular radius into the direct term or use a sun-centred parameterisation. Open decision, not designed here.

**`constant` is not the dome's isotropic basis in 3D** (`w3b_renders.py tilt`, 16 hashed seeds from 20263130 × 256 spp; ratio film_j / (ρ ∫R_j dλ), mean over bands):

| Plate tilt (no ground) | `constant`, flat radiance 1 | textured dome, g = 1 | closed form for the dome: (1 + cos β)/2 |
|---|---|---|---|
| 0° | 1.0001 | 1.0004 | 1 |
| 60° | 0.9999 | 0.7499 | 0.75 |

(max |z| 1.4 to 2.5 against 1 and the closed form.) `constant` lights the plate from the whole sphere, so the tilted plate sees the lower hemisphere too. It is therefore exact for an open horizontal plate and nothing else. For 3D scenes the lower-hemisphere boundary must be defined (ground, or nothing), and `constant` and the dome's isotropic basis disagree on slopes and at scene edges.

**Directional quadrature against the number of polar nodes** (Gauss–Legendre in μ over the 45° well; isotropic g = 1 and zenith-dependent g = 1 + 1.5 μ):

| Polar nodes | nodes inside the cone | isotropic error | zenith-dependent error |
|---|---|---|---|
| 4 | 1 | −35.3% | −32.4% |
| 8 | 3 | +7.7% | +7.0% |
| 16 | 6 | +6.0% | +5.4% |
| 32 | 12 | +5.2% | +4.7% |
| 64 | 23 | −1.4% | −1.3% |
| 128 | 47 | +1.5% | +1.3% |
| 256 | 93 | −0.2% | −0.2% |

Same as the reviewer's values. The spike's 32 nodes were 4 polar × 8 azimuth nodes. Convergence is slow and non-monotone (the cone edge cuts between nodes) and the shadows are hard-edged, so the rejection stands.

## B. Spatially varying spectral reflectance

**Scene** (`b_material_checks.py`):
- **Plate:** [−1, 1]² m.
- **Camera:** orthographic, nadir, 16 × 16 px (pixel 0.125 m).
- **Light:** directional sun at 35°, nothing else.
- **Materials:** K made-up distinct tabulated spectra (`material.material_library`).

**Oracle.** film_pj = (cos 35°/π) Σ_k f_pk ∫R_j ρ_k E dλ, where f_pk = Σ_{texels t of material k} s_t · area(p ∩ t)/area(p), from exact 1-D interval overlaps.

**Cases:**
- **B1:** a 64 × 64 map constant on 2 × 2-pixel blocks, so every pixel is pure.
- **B2:** a random label per texel of a 60 × 60 map. That is 3.75 texels per pixel, so every pixel is mixed.
- **B3:** B2 × a brightness s ∈ [0.2, 1].
- **B2_bilinear:** B2 with bilinear filtering.

**Mechanisms:**
- **chain:** K − 1 nested `blendbsdf` with weights [index > k], from nearest-filtered 1-channel `bitmap`s.
- **bitplane:** a balanced `blendbsdf` tree whose nodes at each depth share one bit-plane bitmap object.
- **geometry:** one mesh per material.
- **pytexture:** the Python `orss_spectral_index` texture.

Brightness: `blendbsdf(weight = s, black, ρ_k)`, with s from a bitmap, or from a 1-channel face attribute through `mesh_attribute` for the geometry route.

| Mechanism | Variant (seeds × spp) | B1 image mean: max abs rel. error (max abs z) | B2 | B3 | pixel z RMS B1 / B2 / B3 | B2_bilinear: image-mean error (pixel max) | µs/sample |
|---|---|---|---|---|---|---|---|
| chain | scalar (16 × 1024) | 1.9e-03 (2.6) | 2.8e-03 (2.2) | 3.5e-03 (3.1) | 1.08 / 1.09 / 1.08 | 10.0% (53%) | 0.76–0.83 |
| chain | metal (16 × 1024) | 1.6e-03 (3.8) | 2.1e-03 (2.6) | 2.0e-03 (3.3) | 1.04 / 1.06 / 1.05 | 9.8% (54%) | 0.07–0.08 |
| bitplane | scalar (16 × 1024) | 1.9e-03 (2.6) | 2.8e-03 (2.2) | 3.5e-03 (3.1) | 1.08 / 1.09 / 1.08 | 8.8% (41%) | 0.97–1.07 |
| bitplane | metal (16 × 1024) | 1.6e-03 (3.8) | 2.1e-03 (2.6) | 2.0e-03 (3.3) | 1.04 / 1.06 / 1.05 | 8.8% (43%) | 0.07–0.09 |
| geometry | scalar (16 × 1024) | 1.9e-03 (2.6) | 2.8e-03 (2.2) | 3.5e-03 (3.1) | 1.08 / 1.09 / 1.08 | n/a | 0.68–0.82 |
| geometry | metal (16 × 1024) | 1.6e-03 (3.8) | 2.1e-03 (2.6) | 2.0e-03 (3.3) | 1.04 / 1.06 / 1.05 | n/a | 0.04–0.06 |
| pytexture | scalar (16 × 256) | 4.0e-03 (2.0) | 2.1e-03 (1.0) | 2.7e-03 (1.4) | 1.08 / 1.09 / 1.09 | n/a | 13.95–14.40 |
| pytexture | metal (16 × 1024) | 1.6e-03 (3.8) | 2.1e-03 (2.6) | 2.0e-03 (3.3) | 1.04 / 1.06 / 1.05 | n/a | 0.04–0.04 |

**B2 per band, geometry split, CPU, 16 seeds × 1024 spp** (`outputs/b_geometry_scalar_spectral.csv`). "Expected" is the mean of the 256 mixed pixels' area-weighted mixtures. The last three columns summarise the per-pixel z-scores and SEs.

| Band | Centre (nm) | Expected image mean | Rendered | SE | Rel. error | z | max pixel abs z | RMS pixel z | median pixel rel. SE |
|---|---|---|---|---|---|---|---|---|---|
| 00 | 420.0 | 1.64862 | 1.64773 | 0.0016 | -5.42e-04 | -0.58 | 4.11 | 1.03 | 1.4e-02 |
| 01 | 578.5 | 2.12414 | 2.12214 | 0.00091 | -9.39e-04 | -2.19 | 4.48 | 1.09 | 1.3e-02 |
| 02 | 736.9 | 1.99749 | 1.99821 | 0.0016 | +3.57e-04 | +0.46 | 4.44 | 1.10 | 1.3e-02 |
| 03 | 895.4 | 1.2731 | 1.27329 | 0.0012 | +1.50e-04 | +0.16 | 3.33 | 1.03 | 1.3e-02 |
| 04 | 1053.8 | 0.788093 | 0.788159 | 0.00094 | +8.36e-05 | +0.07 | 4.07 | 1.02 | 1.4e-02 |
| 05 | 1212.3 | 0.800074 | 0.799335 | 0.00089 | -9.25e-04 | -0.83 | 4.13 | 1.22 | 1.4e-02 |
| 06 | 1370.8 | 0.196235 | 0.196608 | 0.0002 | +1.90e-03 | +1.87 | 4.66 | 1.14 | 1.6e-02 |
| 07 | 1529.2 | 0.385853 | 0.385772 | 0.00026 | -2.08e-04 | -0.31 | 3.10 | 1.05 | 1.5e-02 |
| 08 | 1687.7 | 0.223982 | 0.223722 | 0.00014 | -1.16e-03 | -1.92 | 4.66 | 1.17 | 1.6e-02 |
| 09 | 1846.2 | 0.0540649 | 0.054214 | 7.5e-05 | +2.76e-03 | +1.99 | 3.88 | 1.13 | 1.8e-02 |
| 10 | 2004.6 | 0.10167 | 0.101687 | 8.1e-05 | +1.66e-04 | +0.21 | 2.91 | 1.03 | 1.4e-02 |
| 11 | 2163.1 | 0.100435 | 0.10028 | 0.00015 | -1.54e-03 | -1.01 | 3.47 | 1.05 | 1.5e-02 |
| 12 | 2321.5 | 0.0848358 | 0.084832 | 7.1e-05 | -4.44e-05 | -0.05 | 3.41 | 1.04 | 1.5e-02 |
| 13 | 2480.0 | 0.0744823 | 0.0745751 | 6.9e-05 | +1.25e-03 | +1.35 | 3.01 | 1.09 | 1.5e-02 |

**Agreement between mechanisms.** All four routes give the same image for the same seeds and spp:
- `chain` and `bitplane` are bit-identical on the CPU.
- `geometry` differs by ≤ 3.9 × 10⁻⁶ on the CPU and ≤ 3.3 × 10⁻⁶ on Metal, because intersection takes a different float32 path.
- On Metal the Python texture agrees with the trees to 1.7 × 10⁻⁶. On the CPU it ran at 256 spp, so it is not directly comparable there.

**Bilinear filtering.** It invents mixtures of non-adjacent materials: an image-mean error of 8.8–10.0% (chain 10.0% and 9.8%, bit-plane 8.8% and 8.8%) and per-pixel errors up to 41–54%, for random per-texel labels. Bitmaps default to bilinear.

**Bilinear against map structure, and nearest filtering (0.3b)** (`w3b_renders.py bilinear`, 16 hashed seeds from 20263150 × 256 spp, 4 independent label draws per block size, labels constant on b × b texel blocks of the 60 × 60 map, 3.75 texels per pixel; image-mean error is the maximum over bands and includes a noise floor of about 0.45%):

| Block | bilinear image-mean error, chain (range over 4 draws) | bilinear, bit-plane | nearest | worst pixel error, bilinear |
|---|---|---|---|---|
| 1 texel (random per texel) | 9.6% (8.4–10.6%) | 9.7% (9.1–10.0%) | 0.4–0.5% | 96% |
| 4 texels | 2.6% (2.0–3.4%) | 3.0% (2.5–3.2%) | 0.4–0.6% | 178% |
| 15 texels | 1.0% (0.8–1.6%) | 0.9% (0.8–1.3%) | 0.4–0.5% | 223% |

The reviewer's 9%, 2% and 1.3% fall within these ranges (the error depends on which labels meet). The "9 to 10%" of the first draft is for random per-texel labels only, and a bit-plane run measured 8.8%. Per-pixel errors at block boundaries exceed 100% for blocks of 4 and 15 texels. **Nearest filtering has no bias at the pixel scale**: image-mean error 0.3% and per-pixel z RMS 1.04 (t₃₁: 1.03) for the B2 map with 32 seeds × 256 spp (slow test); 0.4–0.6% with 16 seeds in the table above.

**`blendbsdf` weights (0.3b)** (`w3b_renders.py blend`, 32 hashed seeds from 20263140 × 256 spp, open plate under a flat `constant` sky, `blendbsdf(weight w, black, diffuse ρ)`; ratio film_j / (ρ ∫R_j dλ)):

| w | 0.5 | 1.0 | 1.5 |
|---|---|---|---|
| ratio | 0.5000 | 0.9999 | 0.9999 |

A weight above 1 is clipped to 1: 1.5 gives the unblended material, not 1.5 times it (max |z| 2.7 against min(w, 1) × ρ). Brightness above 1 therefore goes into the spectrum, with the product (weight × spectrum) kept at or below 1: weight 0.6 over 1.5 ρ gave 0.9 ρ (slow test). The helper `material.brightness_blend` refuses a map above 1.

### B2 and B5: is the mixture exact per band, and how does mixed-pixel noise behave across bands?

`b5_mixed_pixel_noise.py`: geometry split (all four mechanisms share the estimator), B1 (pure) and B2 (mixed) maps, `independent` and `stratified` samplers, 256 and 1024 spp, 16 hashed seeds.

| Map | Sampler | spp | image mean: max abs rel. error (max abs z) | pixel z RMS | one-render rel. SD (median) | c = SD √(spp/N) | corr. adjacent bands | corr. bands j, j+7 | spectral shape jitter |
|---|---|---|---|---|---|---|---|---|---|
| B1 (pure) | independent | 256 | 3.2e-03 (1.84) | 1.07 | 0.0981 | 0.419 | -0.39 | +0.99 | 9.07% |
| B1 (pure) | stratified | 256 | 7.4e-04 (5.21) | 1.04 | 0.0159 | 0.068 | -0.50 | +0.98 | 1.58% |
| B2 (mixed) | independent | 256 | 5.5e-03 (2.18) | 1.09 | 0.1177 | 0.503 | -0.27 | +0.63 | 11.26% |
| B2 (mixed) | stratified | 256 | 3.3e-03 (4.22) | 1.10 | 0.0566 | 0.242 | -0.25 | -0.10 | 5.90% |
| B1 (pure) | independent | 1024 | 1.7e-03 (2.57) | 1.06 | 0.0490 | 0.419 | -0.39 | +0.99 | 4.54% |
| B1 (pure) | stratified | 1024 | 1.7e-04 (1.77) | 1.10 | 0.0041 | 0.035 | -0.50 | +0.97 | 0.39% |
| B2 (mixed) | independent | 1024 | 1.6e-03 (2.54) | 1.07 | 0.0588 | 0.503 | -0.27 | +0.63 | 5.62% |
| B2 (mixed) | stratified | 1024 | 5.7e-04 (1.24) | 1.06 | 0.0271 | 0.232 | -0.26 | -0.17 | 2.83% |

**Exact per band, in expectation.** Every band's image mean equals the area-weighted mixture within noise, and the per-pixel z-scores have RMS 1.04–1.10 (t₁₅: 1.07) in every configuration.

One configuration (B1, stratified, 256 spp, 16 seeds) had a band at |z| = 5.21, against relative error 7 × 10⁻⁴. Rechecked with 64 seeds from four different base seeds, its max |z| was 1.7, 3.5, 2.7 and 1.5 (`recheck_B1_stratified_256spp` in the JSON). It was a fluctuation of the 16-seed SE estimate, not a bias. The mixture weights f_pk are the exact sub-pixel area fractions, independent of wavelength. Sub-pixel abundance truth computed from geometry is therefore the right label for the expected radiance.

**Not exact per render.** Per-band noise behaves as S1 found for its checkerboard:
- **For pure pixels,** `stratified` removes almost all wavelength-selection noise. c falls from 0.42 to 0.07 at 256 spp and to 0.035 at 1024 spp, faster than 1/√spp.
- **For mixed pixels,** it only halves it: c = 0.24 at 256 and 0.23 at 1024 spp. That is back on the √(N/spp) law, because sub-pixel position is a second random variable: a band's estimate is the average of its own samples' materials, and a band only receives the samples whose wavelength number falls in its groups.
- **Spectral shape jitter.** A single 1024-spp render of a mixed pixel has a band-to-band jitter of 2.8% (SD over bands of the relative error, after removing its band mean), against 0.39% for a pure pixel.

**Mechanism, and why bands j and j + 7 are not "uncorrelated" (0.3b rewrite).** The first draft attributed the correlation of −0.17 between bands j and j + 7 to each band seeing a different random subset of sub-pixel positions, and concluded that the shared-noise requirement cannot be met in stock Mitsuba. Both statements were wrong.
- With one wavelength number per camera sample and 4 lanes a quarter of the cumulative response apart, 14 equal bands form 7 sample groups (the band edges cut the period 1/4 of the wavelength number into 7 intervals of width 1/28) and each band covers 2 of them. Bands j and j + 7 are half a response apart, use the same two groups, and so **share sub-pixel positions**. In a pure pixel they are correlated at +0.97 to +1.00, as measured.
- In a mixed pixel the lag-7 correlation is the spectral contrast between the six test materials, not decorrelation: an ideal common-sample estimator (every band evaluated on every path) gives −0.21 at lag 7 on the same scene, because the abundance error of one material raises some bands and lowers others.
- The pure-pixel adjacent-band value comes from the multinomial band shares: with p = 1/7 a band receives a fixed total of lane hits split among bands, and corr = −2p/(1 − 2p) = −0.40 (independent sampler; model −0.40, committed run −0.39). With `stratified` it is −0.50 (model −0.51, committed run −0.50).

**First-principles model** (`w3b_noise_model.py`, NumPy, no Mitsuba; `outputs/w3b_noise_model.json`; B1 and B2 maps, 16 seeds per row from `SeedSequence(20263101).spawn(16)`; 1024 spp). Each camera sample draws a sub-pixel position and one wavelength number u; lane l falls in band ⌊14 ((u + l/4) mod 1)⌋ and adds that band's value for the material at the position. `stratified` is a jittered grid in position and a stratified u over a pixel's samples. Confidence intervals: bootstrap over pixels and seeds.

| Map | Sampler | Estimator | adjacent-band correlation (95% CI) | lag-7 correlation | one-render relative SD | shape jitter | RMS residual from the span of the material spectra |
|---|---|---|---|---|---|---|---|
| B1 (pure) | independent | hero | -0.40 [-0.41, -0.39] | +1.00 [+1.00, +1.00] | 4.79% | 4.44% | 1.8e-01 |
| B1 (pure) | independent | ideal common sample | zero variance: every sample of a pure pixel gives the same spectrum | | | | |
| B1 (pure) | stratified | hero | -0.51 [-0.53, -0.50] | +1.00 [+1.00, +1.00] | 0.37% | 0.36% | 1.5e-02 |
| B1 (pure) | stratified | ideal common sample | zero variance: every sample of a pure pixel gives the same spectrum | | | | |
| B2 (mixed) | independent | hero | -0.27 [-0.28, -0.26] | +0.63 [+0.61, +0.64] | 5.87% | 5.57% | 1.1e-01 |
| B2 (mixed) | independent | ideal common sample | +0.74 [+0.73, +0.74] | -0.20 [-0.23, -0.17] | 1.67% | 1.35% | 8.8e-15 |
| B2 (mixed) | stratified | hero | -0.27 [-0.28, -0.26] | -0.17 [-0.19, -0.15] | 2.71% | 2.79% | 4.6e-02 |
| B2 (mixed) | stratified | ideal common sample | +0.74 [+0.73, +0.74] | -0.21 [-0.24, -0.18] | 0.46% | 0.37% | 1.1e-14 |

**Renders** (`w3b_noise_renders.py`, B2 map, geometry split, 16 hashed seeds from base 20263102, 1024 spp; the per-channel rows are 14 single-band renders per seed with the same seed; `outputs/w3b_noise_renders.json`):

| Sampler | Estimator | adjacent | lag-7 | one-render relative SD | shape jitter | span residual | image-mean max abs rel. error |
|---|---|---|---|---|---|---|---|
| stratified | hero (one multi-channel render) | -0.27 [-0.28, -0.26] | -0.15 [-0.18, -0.13] | 2.74% | 2.85% | 4.7e-02 | 8.1e-04 |
| stratified | one render per channel, shared seed | +0.73 [+0.72, +0.73] | -0.20 [-0.23, -0.17] | 0.46% | 0.38% | 7.6e-04 | 2.6e-04 |
| independent | hero (one multi-channel render) | -0.27 [-0.28, -0.26] | +0.62 [+0.61, +0.64] | 5.81% | 5.52% | 1.1e-01 | 1.6e-03 |
| independent | one render per channel, shared seed | +0.73 [+0.73, +0.74] | -0.21 [-0.24, -0.17] | 1.65% | 1.32% | 1.1e-03 | 3.1e-04 |

The hero renders reproduce the model, and the shared-seed renders reproduce the ideal common-sample estimator, within the confidence intervals. Two renders with the same seed and different emitters (sun at 35° and 10°, 64 spp) agree per pixel and band to 4.4 × 10⁻⁷ (the ratio against cos 10°/cos 35°); with a different seed the RMS deviation is 0.41. So the sub-pixel positions and wavelengths are identical across separate renders that share a seed, for this scene: single-bounce Lambertian reflection with a directional source. Multi-bounce paths and emitter sampling were not tested.

**Consequences:**
- ADR-0001 decision 3 (common noise across channels) is **not met by a single multi-channel `specfilm` render**, with any of these material mechanisms. **Stock Mitsuba can meet it with one render per channel and the same seed** (cost: one render per channel, 14 here).
- The alternative is an integrator that carries all channels along each path. That is S1c's question, with the cost and generality of both.
- **For B2 at the spike's sample counts:** the image mean is exact per band within 0.2% (|z| < 5). An individual pixel's spectrum at 1024 spp from a hero render is a correct mixture only to about ±3% per band, and it lies 4.6 × 10⁻² (RMS, relative) off the span of the material spectra; with a shared seed per channel it lies 7.6 × 10⁻⁴ off.

### B4. Scaling with K

`b4_scaling.py`: a 256 × 256 random map with K labels, a 64 × 64 px film, 4 × 16 spp. The per-pixel median |z| is about 0.77 in every completed row, against 0.765 expected for t₃: unbiased.

| Mechanism | K | CPU: load (s) | CPU: µs/sample | CPU-s per wall-s | CPU: peak RSS (MB) | Metal: first render incl. compile (s) | Metal: µs/sample | median pixel abs z (CPU) |
|---|---|---|---|---|---|---|---|---|
| chain | 4 | 0.04 | 0.23 | 3.6 | 84 | 0.8 | 0.171 | 0.762 |
| chain | 32 | 0.06 | 0.77 | 3.6 | 95 | 129.5 | 16.323 | 0.764 |
| chain | 256 | 0.16 | 5.95 | 3.7 | 198 | timeout after 300 s | – | 0.763 |
| chain | 1024 | 0.67 | 33.44 | 3.7 | 503 | timeout after 300 s | – | 0.761 |
| bitplane | 4 | 0.03 | 0.24 | 3.8 | 86 | 0.8 | 0.150 | 0.762 |
| bitplane | 32 | 0.05 | 0.59 | 3.7 | 82 | 5.4 | 1.341 | 0.764 |
| bitplane | 256 | 0.14 | 4.63 | 3.4 | 88 | timeout after 300 s | – | 0.763 |
| bitplane | 1024 | 0.44 | 16.97 | 3.6 | 95 | error | – | 0.761 |
| geometry | 4 | 0.17 | 0.27 | 3.2 | 107 | 0.4 | 0.084 | 0.762 |
| geometry | 32 | 0.19 | 0.27 | 3.5 | 102 | 0.4 | 0.160 | 0.764 |
| geometry | 256 | 0.39 | 0.26 | 3.5 | 98 | 0.4 | 0.606 | 0.763 |
| geometry | 1024 | 0.81 | 0.29 | 3.5 | 106 | 0.9 | 4.624 | 0.761 |
| pytexture | 4 | 0.04 | 26.30 | 1.3 | 84 | timeout after 300 s | – | 0.762 |
| pytexture | 32 | 0.03 | 24.73 | 1.3 | 86 | timeout after 300 s | – | 0.764 |
| pytexture | 256 | 0.03 | 24.71 | 1.3 | 88 | 0.3 | 0.079 | 0.763 |
| pytexture | 1024 | 0.05 | 24.69 | 1.3 | 114 | 0.0 | 0.038 | 0.761 |

**Practical limit on K:**
- Geometry split and the Python texture: none seen up to 1024 **on the CPU**.
- On Metal the geometry split's per-sample cost does grow with K (55 times): from 0.08 µs at K = 4 to 4.6 µs at K = 1024, with one BSDF instance per material, through the GPU's dispatch over distinct BSDFs. Sharing BSDF objects per class, or bucketing materials, would be needed at large K on the GPU. This is not tested.
- `blendbsdf` trees: O(K) cost per evaluation, because `blendbsdf` always evaluates both children. Keep K ≲ 32 on the CPU, and do not use trees on Metal beyond small K.

### B4b. Scaling with the number of texels (0.3b)

`w3b_texel_scaling.py` (`outputs/w3b_texel_scaling.json`): geometry split, CPU, K = 32, an N × N random map (PCG64 seed 11), one mesh per material, a 64 × 64 px film, 1 warm-up and 4 timed renders at 16 spp, each size in a fresh process. Timings were taken on a shared machine; the per-sample column varies by about ±40% between runs (an earlier run of the same script gave 0.36, 0.25, 0.34, 0.38 µs).

| Texels | Triangles | Load (s) | Load (µs per texel) | Peak RSS (MB) | RSS growth (B per texel) | µs per sample |
|---|---|---|---|---|---|---|
| 128² | 32768 | 0.10 | 5.9 | 72 → 84 | 768 | 0.251 |
| 256² | 131072 | 0.21 | 3.2 | 68 → 97 | 464 | 0.250 |
| 512² | 524288 | 0.82 | 3.1 | 78 → 171 | 371 | 0.428 |
| 1024² | 2097152 | 2.93 | 2.8 | 70 → 431 | 361 | 0.445 |

Load time and memory are linear in the texel count (about 3 µs and 360 B per texel at 10⁶ texels, more at small sizes where fixed costs dominate); the time per sample does not depend on the texel count within the noise. A 10⁸-texel raster would cost about 36 GB and about 5 min to load (linear extrapolation, not measured). For a large raster, merge adjacent texels of one material into rectangles (the triangle count then follows the number of regions, not texels), or use one coarser mesh per material. The Metal cost grows with K (B4), not with the texel count.

## C. Recommendation for WP-1.5

### Sky (ADR-0001: K_sky,j for unit-radiance basis functions)

In ADR-0001 terms (Amendment 1):
- K_dir is the response to a unit irradiance on a plane normal to the beam.
- K_sky,j is the response per unit radiance of basis j.
- K_sky,iso is always required.

**For K_sky,iso, render a `constant` emitter** with the flat table `s1lib.flat_spectrum(1.0)`, which is exact **for an open horizontal plate**. The band's transfer is the film value divided by the integral of its response: K_j = film_j / ∫R_j dλ (∫R_j dλ = 21.29 nm for these bands); the raw film value is about 21 times K. On a horizontal open plate, K_sky,iso,j is the band average of ρ. In 3D `constant` lights from below the horizon as well (A.6), so the lower-hemisphere boundary must be defined and the dome's isotropic basis used where it matters.

**For K_dir, render a `directional` emitter** with flat irradiance 1 along the sun direction, no sky and no dome. S1's 4a plate validated that this convention (irradiance normal to the beam) gives K_dir = ρ cos θ_s / π.

**Render each anisotropic basis function g_j with a textured mesh dome:**
- one hemispherical triangle mesh with uv = (φ/2π, μ), rings uniform in μ;
- an `area` emitter whose `radiance` is a 1-channel, `raw`, bilinear `bitmap` of g_j on (φ, μ);
- an explicit black BSDF;
- radius at least 1000 times the scene half-extent plus relief, or a fixed 10⁷ m (A.6), with the camera inside it;
- `constant` with a flat table for the isotropic basis.

Render K_dir separately, with the `directional` unit sun and no dome. This is stock C++, multi-core, importance-sampled, correct on CPU and Metal, and its representation error is controlled by texture and mesh resolution, **within the limits of A.6**: the (φ/2π, μ) map is unsuitable for suns within about 15° of the zenith and for realistic aureoles, which needs an open decision (fold the aureole into the direct term, or a sun-centred parameterisation).

Minimal working sample (`a5_sky_basis.texdome_shape`, run in `a5_sky_basis.py` and in `tests/test_sky_basis_texdome_slow.py`):

```python
# g: (H_mu, W_phi) array, row r <-> mu in [r/H, (r+1)/H), column c <-> phi in [2 pi c/W, 2 pi (c+1)/W)
props = mi.Properties()
props["emitter"] = mi.load_dict({"type": "area", "radiance": {
    "type": "bitmap", "data": mi.TensorXf(g.astype(np.float32)[:, :, None]),
    "raw": True, "filter_type": "bilinear", "wrap_mode": "clamp"}})        # 1 channel: flat at every lambda
props["bsdf"] = mi.load_dict({"type": "diffuse", "reflectance": {"type": "uniform", "value": 0.0}})
dome = mi.Mesh("sky_dome", n_vertices, n_faces, props, has_vertex_texcoords=True)
params = mi.traverse(dome)
params["vertex_positions"], params["vertex_texcoords"], params["faces"] = positions, uvs, faces   # inward winding
params.update()
scene = mi.load_dict({"type": "scene", ..., "sky_basis": dome})   # camera inside the dome
```

**Python tabulated sky emitter.** Keep it (`sky.py`) as the reference for L(ω, λ) skies and as the validation oracle. If WP-1.5 ever needs a λ-dependent sky inside the renderer, it should be ported to C++. Its minimal sample is `c_recommended.sky_sample`:

It ran: relative error per band -1.5e-03, -9.2e-04, -1.7e-03, -1.9e-03, -8.3e-04, -1.5e-03 (|z| ≤ 1.2; 8 hashed seeds × 256 spp, sun + sky, 6 bands 450–2400 nm, 14 s on the CPU).

### Spatially varying materials

**Geometry split**, one mesh per material or (class, spectrum) id, with brightness as a 1-channel face (or vertex) attribute driving `blendbsdf(weight = mesh_attribute, black, ρ_k)`. It is exact and ran on both variants tested. Its cost is flat in K on the CPU, but on Metal it grows with K (B4). For a land-cover raster, tessellate the terrain at raster resolution and split the triangles by id. The Python texture is the fallback where geometry cannot follow the map; a C++ port would be needed for production.

```python
bsdf_k = {
    "type": "blendbsdf",
    "weight": {"type": "mesh_attribute", "name": "face_brightness"},  # 1-channel, s in [0, 1]
    "bsdf_0": {"type": "diffuse", "reflectance": {"type": "uniform", "value": 0.0}},
    "bsdf_1": {"type": "diffuse", "reflectance": rho_k.to_mitsuba()},
}  # tabulated spectrum k
mesh_k = material.texel_quads_mesh(f"material_{k:03d}", index_map, k, 1.0, bsdf_k, face_brightness=brightness)
```

Output of `c_recommended.material_sample` (K = 8, a 40 × 40 texel map with brightness): image-mean relative error per band -5.7e-04, +7.4e-04, -7.2e-04, -4.8e-04, -6.0e-04, -1.6e-03; per-pixel z RMS 1.17 (t₇ expects 1.18); fraction with |z| > 4: 0.005; 0.3 s.

**Mixed pixels:** the material mechanism does not fix the band noise of a multi-channel render (B5). One render per channel with a shared seed does, for single-bounce Lambertian with a directional source. WP-1.5's channel design must follow S1c.

### Guard rails, in addition to S1's and ADR-0001's

Each guard rail corresponds to a finding above, and each deserves a unit test.
1. **One environment emitter per scene.** Sky basis domes are area emitters, not environment emitters. The sun is rendered separately (ADR-0001); if it ever shares a render with a dome, the dome blocks it.
2. **No `envmap` or `sunsky` in spectral renders.**
3. **Index and weight maps are nearest-filtered.** Reject `bitmap` weights or index maps without `filter_type: nearest`. Basis-radiance bitmaps are bilinear on purpose.
4. **`blendbsdf` weights lie in [0, 1]**, because `blendbsdf` clips them silently (a weight of 1.5 gives the unblended material). Brightness above 1 goes into the spectrum, with the product kept at or below 1.
5. **Every helper shape** (dome, occluder) has an explicit BSDF. Black is `uniform` 0.
6. **`sampling_weight` in common units** for every emitter, or for none.
7. **Python plugins:**
   - not in production paths;
   - no `mi.DiscreteDistribution` or loops in JIT-traced plugins;
   - compile timeouts on Metal.
8. **Determinism.** With a box filter and `block_size` 16, the Python plugins too give bit-identical output across thread counts 1, 3 and 8 (`a0_probes.json`; a control without `block_size` differs).

### Not possible in stock Mitsuba without C++

- A fast environment emitter with λ-dependent tabulated radiance in the SWIR. Not needed under ADR-0001.
- A per-texel spectral texture.
- Common random numbers inside one multi-channel render: `specfilm` assigns each sample 4 hero wavelengths. Stock Mitsuba does give common noise with one render per channel and shared seeds (B5, 0.3b); an integrator plugin would avoid the per-channel renders. S1c will decide.

## Slow tests

`uv run --project spikes/s1b_spectral_sky_texture pytest spikes/s1b_spectral_sky_texture/tests -m slow` runs **49 tests, all passing, in 3 min 36 s** (two runs: 3:33 and 3:36) (26 from the original spike, about 2 min; 23 added in 0.3b). Every test states its tolerance basis in its docstring, uses hashed seeds independent of the committed runs, applies |z| < 5 alongside an absolute tolerance, guards the measured noise level, and includes negative controls.

| File | Cases | What it asserts |
|---|---|---|
| `test_sky_a2_slow.py` | A2_sep, A2_nonsep (Python emitter) | every band within 1% (6.1 SE) and |z| < 5. Rejected wrong predictions: an isotropic sky, and a(λ) replaced by its mean. |
| `test_sky_basis_texdome_slow.py` | zenith_open, cs_hz_well (textured dome) | |z| < 5 against the discretised G; within 1% and 3% of the continuous G. Rejected wrong predictions: an isotropic sky, and the sun at 50°. |
| `test_material_b2_slow.py` | B2 with geometry, bitplane, Python texture | image mean per band within 1% and |z| < 5; per-pixel z RMS in [0.85, 1.35]; under 1% of pixel-bands beyond |z| = 4. Rejected wrong prediction: point sampling (no mixing). |
| `test_sky_basis_texdome_slow.py` (0.3b change) | `cs_hz_well` now 32 seeds × 1024 spp | within 1% of the continuous G per band (was 3%; 5 SE of 2.2e-3), and a bias of 1% in G (band-averaged, SE 1.0e-3) is resolved: the 0.99 and 1.01 predictions are rejected at 10 SE |
| `test_sky_constant_stock_slow.py` (0.3b) | `constant` open and tilted plate; `envmap`, `sunsky` | transfer = ρ on the open plate; tilted plate 1.0 (not the dome's 0.75, > 10 SE); dome isotropic basis 0.75; `envmap` exactly 0 at 900 and 1650 nm, `sunsky` exactly 0 at 760, 900, 1650 nm |
| `test_sky_dome_radius_slow.py` (0.3b) | off-centre receiver at d/R = 0.05, open and well; R = 10⁷ m | matches the parallax integral (1% open, 3% well, |z| < 5); the centred prediction is rejected at > 10 SE; R = 10⁷ m matches the integral and R = 10³ m with independent seeds |
| `test_material_band_noise_slow.py` (0.3b) | hero against one render per channel with a shared seed | hero adjacent correlation negative and equal to the NumPy model within 0.06; shared-seed renders equal the common-sample prediction (adjacent +0.74, lag-7 −0.21); span residual ≥ 10 × smaller (measured 60 ×); same seed gives identical samples under a different emitter |
| `test_material_filter_blend_slow.py` (0.3b) | bilinear against nearest index maps; `blendbsdf` weights; B3 | bilinear image-mean error > 5% and > nearest + 4%; nearest unbiased; weight 1.5 = 1; brightness in the spectrum; B3 through geometry and chain per band and per pixel |

## Findings that refine S1

- **Python plugins.** `mi.register_emitter` and `mi.register_texture` work in `scalar_spectral` but are GIL-bound. On Metal both can stall kernel compilation indefinitely, depending on the configuration.
- **Spectrally flat emission without D65.** A 1-channel bitmap as an emitter's radiance is spectrally flat to 2480 nm, with no D65 factor: an emissive texture object is used as is (`Properties::get_texture_impl`).
- **Sphere bias.** The corrected sphere finding (bias only for reference points on the sphere's own surface) does not touch this spike: the analytic `cylinder` here is an occluder, and every dome is a triangle mesh.

## Limitations and unknowns

- **Untested variants:** CUDA/OptiX and LLVM (no NVIDIA GPU, no libLLVM). Whether the Python emitter compiles reliably under NVRTC is unknown. The textured dome needs no Python and should behave as on Metal, but that is unverified.
- **The Metal compile stall is characterised, not explained.**
- **Only smooth analytic test skies.** A real circumsolar aureole is sharper than 5°. The (φ/2π, μ) textured dome fails for it, and for suns near the zenith (A.6, 0.3b). A finer texture does not cure the pole singularity of the map; the options are listed as open decisions in the verdict.
- **Common noise by one render per channel (0.3b)** was shown for single-bounce Lambertian reflection with a directional source, a plate and a sun, on the CPU. Multi-bounce, MIS, area emitters and Metal were not tested.
- **Texel scaling (0.3b)** was measured on the CPU only, at K = 32, up to 1024² texels; the 10⁸-texel figures are linear extrapolations.
- **Dome resolution versus cost** was not scanned. One configuration was measured: 64 × 128 mesh, 256 × 512 texture.
- **Out-of-tree C++ plugins** against the PyPI wheel were not tried.
- **Small images.** Per-sample costs come from 16 × 16 and 64 × 64 px images that do not occupy all CPU cores.
- **One mechanism for B5.** Mixed-pixel noise was measured with the geometry route only. The other routes share its estimator and random numbers, so they behave identically.
- **Packaging:** the spike has its own `pyproject.toml` and `uv.lock`. Outside this directory only the merges of S1 and `main` changed files.
