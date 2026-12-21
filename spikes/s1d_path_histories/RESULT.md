# Spike S1d (WP-1.5a): path histories

## Verdict

**Adopt, with limits.** Tracing each path once, recording which spectra it met, and multiplying the
spectra in afterwards is unbiased against every oracle tried, and at 421 wavelengths it costs about
as much as a few dozen single-wavelength renders.

The limits:

1. **Sampling must not depend on wavelength.** Surfaces whose BSDF is a sum of terms, each a
   wavelength-independent factor times a spectrum (or product of spectra), fit: Lambertian,
   bi-Lambertian leaves, textured mixtures, grey maps, diffuse plus Schlick gloss. Dispersion,
   wavelength-dependent roughness, exact conductor Fresnel and participating media do not.
2. **Shading cost grows with (distinct histories × depth × wavelengths).** It is negligible for a few
   materials, even at 60 bounces. It dominates when many spectra meet deep multiple scattering
   (30 leaf species): see Q4 and Q7.
3. **Sharp sky features are noisier than with Mitsuba** (this tracer has no sky next-event
   estimation): 1.7 times the noise for a 20° circumsolar lobe, equal for a uniform sky.
4. **Fast only on Metal here.** Without LLVM the CPU route is a per-ray Python loop, about 8 times
   slower (Q7).

Apple M2 (8 cores, 24 GB), `mitsuba==3.9.1`, `metal_ad_mono`. Other agents shared the machine; every
timing below has the load average it was taken at.

```bash
spikes/s1d_path_histories/run_all.sh accuracy   # outputs/*.json, about 25 min
spikes/s1d_path_histories/run_all.sh timing
cd spikes/s1d_path_histories && mise exec -- uv run --locked pytest -m slow   # 12 tests, ~70 s
```

## How it works

| file | role |
|---|---|
| `geometry.py` | the only Mitsuba dependency of the tracer: nearest hit and occlusion for arrays of rays |
| `tracer.py` | wavefront path tracer on the host: records (pixel, multiset key, symbols, weight) and truth |
| `histories.py` | the history table: one row per distinct multiset, sparse (pixel, multiset) weights, `expand(spectra)` |
| `transfer.py` | tiles and `TransferBlock` |
| `reference.py` | Mitsuba `path`, one render per wavelength (the check) |

A **symbol** is a row of the spectra table. A path's value is `weight × Π spectrum[symbol]`, which
does not depend on order, so a history is a multiset. Its key is the sum mod 2⁶⁴ of one random number
per symbol, built up bounce by bounce (two different multisets collide with probability about 2⁻⁶⁴).
Records are merged by sort and sum (`compact`), and shading is one sparse matrix product per channel,
32 wavelengths at a time. No random decision looks at a spectrum. Random numbers come from the
`numpy.random.Generator` passed in (a child per sample batch).

## Q1. Unbiased: yes

All z-scores use standard errors from independent renders with `SeedSequence` seeds.

**Box city** (6 materials, 40 boxes, 4 vertices, 64², 3 wavelengths, 16 + 16 seeds × 128 spp;
`q1_unbiased.py`). One trace gives the sun and all four sky bases; Mitsuba renders each separately
(sky bases as a textured dome).

| channel | pixel z RMS / max | image-mean relative difference (3 wavelengths) | image-mean z | noise, histories / Mitsuba |
|---|---|---|---|---|
| sun | 1.03 / 4.95 | −2.9e-4, −2.7e-4, −1.8e-5 | −2.0, −1.5, −0.1 | 0.037 / 0.037 |
| sky iso | 1.04 / 4.07 | ≤ 1.4e-4 | ≤ 0.6 | 0.044 / 0.046 |
| sky 1 + 1.5 μ | 1.04 / 4.19 | ≤ 4.4e-4 | ≤ 1.3 | 0.049 / 0.047 |
| sky 1 + sinθ cos Δφ | 1.04 / 4.21 | ≤ 6.1e-4 | ≤ 2.0 | 0.071 / 0.054 |
| sky circumsolar + horizon | 1.07 / 4.73 | ≤ 4.6e-4 | ≤ 0.8 | 0.130 / 0.075 |

**Against S1c** (its mixed-pixel scene and method, common seed per wavelength): z RMS 1.12, max 4.9 at
24 seeds; 0.98 and 3.7 when repeated with 96 seeds, image-mean |z| ≤ 1.1.

**Against S1c's V-groove radiosity solution** (independent, not a render; ρ up to 0.9, sun and constant
sky, 32 seeds × 512 spp, 40 bounces): column |z| ≤ 1.9, image means within 5e-5.

**Leaf sheet over a floor** (closed form R = ρ + τ² r / (1 − ρ r), sun and sky): |z| ≤ 0.3, within 3e-4.

**The 3.2 standard error difference was chance.** The same scene (70 boxes, sun 35°) and the
reviewer's, with 384 + 384 seeds × 64 spp at 128² (`q1_bias.py`):

| scene | image-mean relative difference (3 wavelengths) | standard error | z |
|---|---|---|---|
| 70 boxes (the orchestrator's) | +3.8e-5, +3.1e-5, +1.0e-5 | 2.1–2.5e-5 | 1.6, 1.3, 0.5 |
| 40 boxes (the reviewer's) | −4.6e-5, −1.0e-5, −2.4e-5 | 1.9–2.4e-5 | −1.9, −0.4, −1.3 |

A bias of 2.3e-4 (0.023%) would have shown as 10 standard errors.

## Q2. The transfer is ADR-0001's: yes

Channel 0 is `K_dir` (sr⁻¹): radiance per unit irradiance on a plane normal to the beam. Channel j is
`K_sky,j`: radiance per unit radiance of basis j. On a plate (ρ = 0.4, sun zenith 35°):

| quantity | expected | relative error |
|---|---|---|
| K_dir | ρ cos 35° / π = 0.104298 | 3e-7 |
| K_sky iso | ρ = 0.4 | 6e-7 |
| K_sky 1 + 1.5 μ | 2ρ = 0.8 | 5e-5 |
| K_sky 1 + sinθ cos Δφ | ρ = 0.4 | 2e-4 |

(Sun and iso are deterministic on an open plate; the last two carry Monte Carlo noise.) The bases
cover the upper hemisphere only (S1c: Mitsuba's `constant` emitter also lights from below).

## Q3. Memory: bounded by distinct histories, not materials^depth

128² pixels, 64 spp, sun + 4 sky bases, box city with the ground cut into patches (`q3_memory.py`).
"Peak" is the history arrays during a merge; "dense" is the prototype's ordered-sequence buffer.

Times were taken at load average 90–140 and are pessimistic (a first run at lower load traced in
1.7–3.5 s and shaded in 0.14–0.64 s).

| materials | depth | distinct histories | (pixel, history) pairs per pixel | table MB | peak MB | dense MB | trace s | shade s |
|---|---|---|---|---|---|---|---|---|
| 6 | 4 | 199 | 9.3 | 8.6 | 78 | 510 | 3.7 | 0.45 |
| 6 | 8 | 2,119 | 13.7 | 12.6 | 96 | 6.6e5 | 3.8 | 0.50 |
| 30 | 4 | 9,533 | 11.5 | 10.7 | 82 | 2.7e5 | 3.3 | 0.36 |
| 30 | 8 | 43,045 | 15.9 | 15.8 | 102 | 2.2e11 | 4.2 | 1.1 |
| 300 | 4 | 46,071 | 12.8 | 12.6 | 87 | 2.7e9 | 4.3 | 1.0 |
| 300 | 8 | 102,528 | 17.2 | 18.7 | 109 | 2.2e19 | 6.7 | 1.9 |

- The table is 9–19 MB per 128² tile (under 1.2 kB per pixel); the dense buffer is impossible from 30
  materials at depth 8.
- 276 of the 300 materials are visible. At 300 materials the result is still unbiased against Mitsuba:
  pixel z RMS 1.03, max 4.3, image-mean |z| ≤ 1.1.
- Memory is bounded in the tile and the buffer limit (`buffer_limit`, 4 million records), not in depth.

## Q4. Depth

Canopy: 900,000 triangles of bi-Lambertian leaves (two symbols, side chosen with probability ½),
LAI 5, over soil; near infrared ρ 0.50, τ 0.45; 64², 64 spp (`q4_depth.py`).

"Missed" is the near-infrared sun radiance relative to depth 120 (same seed, so paths are prefixes).
Times were taken at load average 90–160 and are pessimistic.

| depth | paths unfinished | vertices per path | distinct histories | pairs / records | table MB | peak MB | trace s | shade s | missed |
|---|---|---|---|---|---|---|---|---|---|
| 5 | 56% | 3.8 | 47 | 0.20 | 2.6 | 15 | 1.8 | 0.01 | 25% |
| 10 | 39% | 6.2 | 222 | 0.33 | 5.9 | 29 | 2.6 | 0.03 | 8.6% |
| 20 | 20% | 9.2 | 1,044 | 0.45 | 10.6 | 49 | 4.8 | 0.05 | 1.1% |
| 40 | 5.6% | 11.5 | 4,104 | 0.52 | 14.8 | 74 | 6.0 | 0.14 | 0.02% |
| 60 | 1.5% | 12.2 | 8,013 | 0.54 | 16.6 | 89 | 9.0 | 0.04 | 3e-6 |
| 120 | 0.02% | 12.4 | 13,800 | 0.55 | 19.4 | 125 | 11.1 | 0.15 | — |
| 60, roulette | 0.002% | 6.5 | 2,021 | 0.38 | 7.7 | 49 | 9.2 | 0.02 | — |
| 30 species, 10 | 39% | 6.2 | 255,629 | 0.71 | 21 | 64 | 3.4 | 0.3 | — |
| 30 species, 40 | 5.6% | 11.5 | 533,342 | 0.78 | 71 | 211 | 6.9 | 0.7 | — |
| 30 species, 60 | 1.6% | 12.2 | 567,153 | 0.79 | 97 | 289 | 8.8 | 0.9 | — |

(Shading here is at 3 wavelengths; Q7 has 421.)

- **One leaf type stays cheap at any depth**: 3 symbols gave at most 13,800 distinct
  multisets in the image, shading stays under 0.1 s.
- **Truncation:** depth 20 misses 1.1% of the near-infrared radiance, depth 40 0.02% (5.6% of camera
  paths are still unfinished there, but they carry little), depth 60 about 3e-6.
- **Russian roulette fits**, because its probability comes from a fixed per-symbol proxy and not from
  the running spectrum: from bounce 5 it halves the vertices per path (12.2 → 6.5), with no measurable
  bias and depth 60 in effect untruncated.
- **Many spectra and depth is the bad case.** With 30 leaf species (61 symbols) at depth 60 there are
  567,000 distinct histories for 892,000 records, and shading work is close to records × depth × wavelengths.

## Q5. Beyond Lambertian

**On paper.** The method needs `f(λ) cos / pdf = Σ_t c_t · Φ_t(λ)`, with c_t and the pdf independent
of λ and Φ_t a product of spectra. Schlick's Fresnel is `F = F0(λ)(1 − s) + s`, s = (1 − cos θ_h)⁵:
linear in F0. So diffuse plus gloss has three terms, `ρ`, `F0` and `1`, with weights
`cos/π`, `(DG/4cos_o)(1 − s)` and `(DG/4cos_o) s`. The sun term records all three; a scattering vertex
samples a direction from a wavelength-independent mixture pdf, then one term in proportion to its
weight (the `1` term adds no symbol). No branching, no negative weights.

**Fits:** anything of that form: sums of fixed lobes with spectral coefficients (also linear-kernel
BRDF models such as Ross–Li, and thermal emission as one more symbol); a (1 − F) coating factor on the
diffuse term (a product of two symbols).

**Does not fit (use S1c's per-wavelength rendering):** anything non-polynomial in the spectral
quantity or that moves the samples: exact conductor or dielectric Fresnel with η(λ), k(λ)
(unless fitted to Schlick), dispersion, wavelength-dependent roughness, the closed-form internal
reflection of a plastic coating 1/(1 − ρ r), and media (exp(−σ(λ) d) over a continuous d).

**Test** (`q5_gloss.py`): a glossy V-groove (GGX α 0.35; (ρ, F0) = (0.1, 0.04), (0.5, 0.04), (0.3, 0.6),
(0, 0.9); 12 bounces) against an independent brute force with uniform hemisphere sampling and analytic
intersection. 16 + 16 seeds: column z RMS 1.15, max 3.4; image-mean differences ≤ 4e-3, all within
1.8 standard errors. Noise is 0.72–0.79 of the brute force.

## Q6. Truth from the same paths

`Truth` per pixel: abundance of each material (first hit of the camera samples), most frequent object
ID, and shadowed fraction (surface samples the sun does not light). `q6_truth.py`: a box on a plane
with edges crossing pixels, and S1b's mixed-pixel map with up to 25 texels of 6 materials.

- Box area, shadow area: largest error 0.08 at 256 spp (2.6 binomial σ), image means within 2e-5.
- Mixed pixels: max 3.6 σ; object ID correct in every pure pixel.

## Q7. Cost

421 wavelengths, sun + 4 sky bases, 64 spp, tiles of 128², 16 samples per batch (`q7_cost.py`).
The output cube (rows × cols × 421 × 5 float32) is produced block by block and not held.

One timing run, load average 5–9 on 8 cores, at low process priority (`nice 15`).

| scene | image | depth | trace | shade (421 λ) | total | largest tile table | process peak |
|---|---|---|---|---|---|---|---|
| boxes, 6 materials | 256² | 4 | 5.6 s | 0.6 s | 6.1–6.6 s (3 runs) | 9 MB | 0.73 GB |
| boxes, 6 materials | 1024² | 4 | 93 s | 8 s | 100 s | 14 MB | 0.85 GB |
| canopy, 1 leaf type, roulette | 256² | 60 | 23 s | 2.2 s | 25–36 s (3 runs) | 51 MB | 1.1 GB |
| canopy, 1 leaf type, roulette | 1024² | 60 | 522 s | 32 s | 9 min (4 of 64 tiles, scaled) | 50 MB | 1.3 GB |
| canopy, 30 leaf species, roulette | 256² | 60 | 31 s | 28 s | 60–80 s (3 runs) | 235 MB | 2.1 GB |

For comparison, one Mitsuba render of one wavelength and one channel of the box scene at 256²,
64 spp takes 0.17 s, so 421 wavelengths × 5 channels would take about 350 s (extrapolated): the
histories are some 55 times faster, the price of about 37 single renders. About half the trace time
is NumPy work on the host, so a tracer kept on the GPU should be faster.

**CPU.** Mitsuba's vectorised CPU variants need LLVM, which does not initialise here. There is still
a route: `scalar_rgb` answering one ray per Python call, behind the same two `Geometry` methods. A
trial traced the box scene (65,536 paths, depth 4) in 0.69 s, about 10 µs per path, so roughly 45 s
for 256² at 64 spp: about 8 times Metal, usable for tests and small chips. Same seed, image means
within 3.4e-4 of Metal. It is a scratch trial (not committed, load average 7). Shading is plain
NumPy/SciPy. `llvm_ad_mono` should run the tracer unchanged on Linux (not verified).

## Q8. Exact zero, and new spectra without a new trace

`expand` is a pure function of the stored table: a new spectrum costs only shading. Exact zeros are
ordinary numbers in the product: no decorrelation (S1c's `scalar_rgb` problem cannot occur), black
ground pixels are exactly 0, all-zero spectra give exactly 0
(`test_exact_zero_reflectance_and_new_spectra_need_no_new_trace`). NaN is rejected.

## Textures and detailed models (owner's additions)

**(a) A texture mixing two materials with weight m(u, v).** Box city with the ground mixed, against
Mitsuba's `blendbsdf`; 16 + 16 seeds × 128 spp (`q9_textures.py`). All variants are unbiased (image-mean
|z| ≤ 2.2, pixel z RMS 1.03–1.05; the largest pixel z, 5.6, fell to 4.7 with 48 seeds).

| treatment at a mixed point | records | distinct histories | noise, sun / sky (Mitsuba 0.040 / 0.048) |
|---|---|---|---|
| choose one material with probability m | 0.98 M | 18 | 0.056 / 0.060 |
| split the sun term, choose for the next bounce | 1.22 M (+25%) | 18 | 0.041 / 0.060 |
| split both (paths branch) | 1.78 M (+81%) | 18 | 0.040 / 0.044 |

Splitting the sun term is the one to use: it removes the direct-light mixing noise for 25% more
records. Full branching can reach 2^depth paths and should not be used in canopies. No treatment adds
histories: the multisets are the same.

**(b) A grey map s(u, v) scaling reflectance** is a weight factor: unbiased against a Mitsuba
reflectance bitmap (image-mean |z| ≤ 1.6), no extra records or histories, noise 0.039 / 0.054 against
0.039 / 0.052. **s·ρ ≤ 1 must hold at every wavelength**: clipping the product is not linear in ρ and
cannot be applied afterwards, so the map has to be limited when the asset is prepared.

**(c) 300 instances of a 500,000-triangle mesh** (150 million effective triangles; `q9_instances.py`):

256², 64 spp, depth 4, sun + 4 sky bases, three repeats, load average 10–16.

| mesh (300 instances) | trace | process peak memory |
|---|---|---|
| 2,000 triangles | 22–24 s | 1.3 GB |
| 500,000 triangles | 23–27 s | 1.3 GB |

Mesh detail costs almost nothing: the mesh is stored once and traversal is logarithmic. The layout
(overlapping instances, 5–6 million records) is what costs time. Instancing needs the hit's instance
for the object label and the inner mesh for the material; both are available.

## Contract for production

`TransferBlock` (`orss.render.transfer`, built by WP-1.12) is what the histories expand to; the spike's
`transfer.py` mirrors it: `wavelength_nm` (n, float64), `k_dir` (rows, cols, n), `k_sky`
(basis, rows, cols, n) with basis 0 isotropic, `row`, `col`. Histories stay inside the renderer and are
expanded one tile at a time (`transfer.render_blocks`). A 128² tile at 421 wavelengths with 5 channels
is 138 MB; the image cube is never needed whole.

## Requirements for the render backend (WP-1.5b)

1. **Pipeline:** trace a tile → history table → `TransferBlock`. Fixed tile size; seed each tile from
   (seed, row, col), so results do not depend on scheduling. Changing tile size or batch changes the
   noise, so record them in provenance.
2. **No spectrum may influence sampling.** Roulette uses a fixed proxy albedo per symbol. Lobe
   probabilities are geometric.
3. **Materials:** Lambertian, bi-Lambertian (fixed lobe probability), textured two-material mixes
   (split the sun term), grey maps with s·ρ ≤ 1, diffuse + Schlick GGX with one α per material.
   Reject everything else, or render it with S1c's method.
4. **Symbols, not materials, index spectra** (a leaf has two; a gloss material has ρ and F0).
   `uint16` allows 65,536.
5. **Depth** per scene (≥ 60 for dense canopies at 0.1%), roulette from bounce 5, and record the
   truncated fraction with the product.
6. **Memory:** set `buffer_limit` and tile size; report shading cost, which is the part that grows with
   scene complexity. Warn when pairs/records approaches 1.
7. **Sky:** K_sky is over the upper hemisphere, basis 0 = 1. Add sky next-event estimation with
   wavelength-independent MIS before using bases sharper than about 20°.
8. **Truth** comes from the same camera samples; instance ID from the instance, material from the mesh.
9. **Geometry:** one material per Mitsuba shape here; a real backend needs per-face material IDs
   (mesh attributes), not tried. S1c's Metal limit on long thin triangles applies.
10. **Keep the checks:** plate, leaf sheet, V-groove, one Mitsuba comparison.

## Not verified

- LLVM, CUDA, Linux: nothing ran there.
- Per-face materials, smooth shading normals, normal maps, bilinear texture filtering, perspective or
  pushbroom cameras, non-zero view angles.
- Gloss was tested only in the groove, without a Mitsuba comparison; the (1 − F) coating factor and
  thermal emission are argued, not implemented.
- Sky next-event estimation is not implemented.
- The host/GPU split (NumPy between bounces) is a spike choice; a tracer kept on the GPU should be
  faster (not measured). Shading on the GPU was not tried.
- 1024² canopy cost is extrapolated from 4 tiles.

## Draft: ADR-0001 Amendment 2 (not applied to the ADR)

> ### Amendment 2: the renderer records path histories
>
> Decision 3 (all channels share sub-pixel samples) is met by tracing each light path once and applying
> spectra afterwards, not by one render per wavelength.
>
> 1. A path's contribution is a wavelength-independent weight times a product of spectra. The renderer
>    stores, per pixel, the summed weight of each multiset of spectra, for the sun and each sky basis,
>    and expands it to transfer blocks tile by tile. All wavelengths share all paths exactly.
> 2. The transfer terms are unchanged: `K_dir` per unit irradiance normal to the beam, `K_sky,j` per
>    unit radiance of basis `j` over the upper hemisphere, basis 0 isotropic.
> 3. The transfer is evaluated directly at the material spectra's wavelengths, so there is no
>    interpolation error from a coarse transfer grid.
> 4. Surfaces must be linear in their spectra with wavelength-independent sampling. Others are rejected,
>    or rendered by common random numbers (S1c), which stays as the independent check.
> 5. The renderer's ray intersection comes from Mitsuba; its sampling, weights and truth labels are
>    ORSS code and carry ORSS's own physics tests.
>
> **Consequences.** A new material spectrum, or a new wavelength grid, needs only shading while the
> table is kept. Point 5 is a change from "Mitsuba is the renderer": estimator correctness is now ours.
