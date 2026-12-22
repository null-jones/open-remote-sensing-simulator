# Rendering

`orss.render` turns a scene, a camera, a sun and the sky bases into scene transfer
(`TransferBlock`) and truth, tile by tile. The method is ADR-0001, Amendment 2: every light path
is traced once, and the spectra are multiplied in afterwards.

```python
scene = compile_scene(
    expanded_scene, seed=seed, resolver=resolver, assets_dir=scene_dir, gsd_m=gsd_m
)
camera = Camera(rows, cols, gsd_m, altitude_m, view_zenith_deg, view_azimuth_deg)
renderer = Renderer(scene, camera, sun_zenith_deg, sun_azimuth_deg, tables.sky_bases, settings)
for tile in renderer.tiles():
    block, truth = tile.transfer(wavelength_nm), tile.truth
```

`orss.services.run` does this from a run's documents. A `resolver` supplies `class` and `library`
spectra; one with `transmittance(reflectance)` makes planes and meshes two-sided leaves.

## Path histories

For each pixel the renderer sums the weight of every multiset of spectra that its paths met:

```
K_dir(λ)   = Σ_h w_dir(h)   Π_{s ∈ h} ρ_s(λ)        [sr⁻¹]
K_sky_j(λ) = Σ_h w_sky_j(h) Π_{s ∈ h} ρ_s(λ)        [1]
```

Nothing that decides where a path goes depends on a spectrum: roulette survives with a fixed
probability, and a choice between two spectral terms uses geometry and texture only. So one trace
serves any wavelengths and, with `tile.transfer(wl, spectra=...)`, new spectra.

## Surfaces

| Material | BSDF | Notes |
|---|---|---|
| Lambertian | `ρ/π` | two-sided; a greyscale map multiplies it, with `scale·ρ ≤ 1` |
| BiLambertian (leaf) | `ρ/π` reflected, `τ/π` transmitted | `ρ + τ ≤ 1`; planes and meshes whose spectrum has a paired transmittance |
| Mixture | `((1−w) ρ_a + w ρ_b)/π` | `w` constant or a map; abundance truth is split by `w` |
| Gloss | Schlick GGX lobe over a coupled diffuse substrate | below |

Alpha-masked mesh cards are holes where the map is below the cut-off. The ground is the endless
plane `z = 0`.

### Gloss

```
f(o, i) = D G F(o·h) / (4 cos_o cos_i) + ρ/π · g(cos_o) g(cos_i) / n
F = f0 + (1 − f0)(1 − o·h)⁵,   g(μ) = 1 − E(μ),   n = 2 ∫₀¹ g(μ) μ dμ
```

`D` is GGX with roughness `alpha` in [0.01, 1] and `G` the separable Smith term (Walter et al.,
EGSR 2007, eqs. 33, 34); `F` is Schlick's (CGF 13(3), 1994). `E(μ)` is the directional albedo of
the lobe evaluated with the largest `f0` of the material at any wavelength, so the substrate
weight does not depend on wavelength (Kelemen and Szirmay-Kalos, Eurographics short
presentations, 2001). Albedo towards `o` is at most `E(cos_o) + ρ (1 − E(cos_o)) ≤ 1`, and `f`
is reciprocal. Two approximations follow: at wavelengths where `f0` is below its maximum the
substrate is darker than it could be, and the single-scattering lobe loses the light that would
scatter twice between microfacets: with `alpha` = 1 and `f0` = 1 the lobe returns only 0.31 to
0.61 of the light, a loss of up to 69 %.

`E` is tabulated at 128 cosines by quadrature over the visible normals (Heitz, JCGT 7(4), 2018),
with 0.001 added so that the tabulation error cannot create energy.

## Missing values and repaired inputs

A spectrum without a value where the sensor's bands need it is an error. Outside that range the
transfer is NaN and `renderer.issues` (also in `provenance()`) says which spectrum and where.
Pixels whose camera rays
leave the scene are NaN.

## Scene files

`compile_scene` reads every mesh, buffer and texture once through `orss.render.assets`, with the
path rule and size limits of the planning checks, and records path and SHA-256 of the bytes used
(`RenderScene.files`, `provenance()["files"]`). Spheres are divided so that their facets lie
within 5 mm (or a tenth of `gsd_m`) of the sphere, from 320 to 20480 triangles. Smooth shading on
fewer facets loses energy (white furnace: 2.7 % at 20, 0.8 % at 80, 0.2 % at 320), so 320 is the
fewest used.

## Memory

`settings.memory_budget_bytes` (default: a quarter of the machine's memory, at most 2 GiB) limits
the tiles in flight: `renderer.tiles_in_flight(n_wavelengths)`. A tile costs about
`pixels * (3 kB + 20 B * (1 + sky bases) * wavelengths)` on top of about 0.8 GiB for the process and is never split, so one tile can
exceed a small budget. `estimate_render(...)` gives peak bytes and an order of magnitude for the
time before tracing. The image does not depend on the budget.

## Noise

Results depend on the seed, the tile size and the samples per batch, not on the number of
threads or the memory budget. Three scrambled Sobol nets per pixel (position in the pixel, first
scattering direction, sky direction) each have their own random permutation of the sample index,
so that they pair as independent nets would, and their own Owen scramble of the values. The sky
direction takes one number for the zenith and one for the azimuth, so both are stratified. Use a
power of two of samples. The permutations take 6 bytes per pixel and sample.

Error of one 10 m pixel of a town under a clear sky (550 nm, 48 seeds):

| samples | radiance | sky-lit part | radiance, with the noise estimate | sky-lit part |
|---|---|---|---|---|
| 64 | 2.0 % | 5.9 % | 3.2 % | 7.8 % |
| 256 | 1.1 % | 3.3 % | 1.4 % | 3.4 % |
| 4096 | 0.14 % | 0.9 % | 0.17 % | 0.7 % |

Production stratifies the position within the pixel. That leaves the mean unchanged but the
noise of a pixel cut by an edge is not then binomial, so the validation runs use independent
positions; `test_oracle_case_with_stratified_pixels` runs cases with stratification on.

### Noise estimate per pixel

`settings.noise_wavelength_nm` splits each pixel's samples into four independent sub-nets and
gives `tile.noise`: four estimates of the transfer at those wavelengths.
`relative_standard_error(tile.noise, sun=, sky=, offset=)` turns them into the standard error of
radiance relative to radiance. One pixel's figure is itself uncertain by about 40 %; summarise
over many pixels as a root mean square. The smaller nets make the image noisier (table above),
so ask only when the estimate is wanted. Below 4 samples per pixel `tile.noise` is None.

## Checks

`validation/l1` judges the renderer against closed forms; `tests/render` adds a leaf sheet
(`R = ρ + τ² r / (1 − ρ r)`), mixtures, gloss by quadrature and a white furnace, brute-force
ray casting, and (external) Mitsuba's `path` integrator and a second intersector.

## Limits

Frame cameras only (no pushbroom motion); triangle meshes are flattened for Embree (at most
20 million triangles; Mitsuba instances them); path tracing runs on the CPU in NumPy.
