# Rendering

`orss.render` turns a scene, a camera, a sun and the sky bases into scene transfer
(`TransferBlock`) and truth, tile by tile. The method is ADR-0001, Amendment 2: every light path
is traced once, and the spectra are multiplied in afterwards.

```python
renderer = renderer_for_run(bundle, assets_dir=scene_dir, sky_bases=tables.sky_bases,
                            resolver=PackResolver(pack, transmittance=transmittance_pack))
for tile in renderer.tiles():
    block, truth = tile.transfer(wavelength_nm), tile.truth
```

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
scatter twice between microfacets (large for rough, bright gloss).

`E` is tabulated at 128 cosines by quadrature over the visible normals (Heitz, JCGT 7(4), 2018),
with 0.001 added so that the tabulation error cannot create energy.

## Missing values and repaired inputs

A spectrum without a value where the sensor's bands need it is an error. Outside that range the
transfer is NaN and `renderer.issues` (also in `provenance()`) says which spectrum and where.
`PackResolver` uses only spectra measured over the run's range. A measured leaf pair with
`ρ + τ > 1` has `τ` lowered to `1 − ρ` there, and this too is listed. Pixels whose camera rays
leave the scene are NaN.

## Noise

Results depend on the seed, the tile size and the samples per batch, not on the number of
threads. Production stratifies the position within the pixel. That leaves the mean unchanged but
the noise of a pixel cut by an edge is not then independent from sample to sample, so the
validation runs use independent positions and a test checks that the two agree in the mean.

## Checks

`validation/l1` judges the renderer against closed forms; `tests/render` adds a leaf sheet
(`R = ρ + τ² r / (1 − ρ r)`), mixtures, gloss by quadrature and a white furnace, brute-force
ray casting, and (external) Mitsuba's `path` integrator and a second intersector.

## Limits

Frame cameras only (no pushbroom motion); triangle meshes are flattened for Embree (at most
20 million triangles; Mitsuba instances them); path tracing runs on the CPU in NumPy.
