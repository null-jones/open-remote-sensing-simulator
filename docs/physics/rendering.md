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

Paths are cut after `max_depth` (24) reflections; from the fifth, roulette lets one survive with
probability `roulette_survival` (0.8) and divides its weight by it. Two effects show only in
all-white test scenes and are harmless for real surfaces: a closed white scene loses 0.106 % at
depth 24, and a white furnace reads 0.07 to 0.14 % low at survival 0.8 because rare large weights
are seldom drawn (0.015 % at 0.95).

## Surfaces

| Material | BSDF | Notes |
|---|---|---|
| Lambertian | `ρ/π` | two-sided; a greyscale map multiplies it, with `scale·ρ ≤ 1` |
| BiLambertian (leaf) | `ρ/π` reflected, `τ/π` transmitted | `ρ + τ ≤ 1`; planes and meshes whose spectrum has a paired transmittance |
| Mixture | `((1−w) ρ_a + w ρ_b)/π` | `w` constant or a map; abundance truth is split by `w` |
| Gloss | Schlick GGX lobe over a coupled diffuse substrate | below |
| Specular | Exact Fresnel on GGX: bare metal, or a glass pane over a dark interior | below; Python only, no scene document yet |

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

| samples | radiance | sky-lit part |
|---|---|---|
| 64 | 2.0 % | 5.9 % |
| 256 | 1.1 % | 3.3 % |
| 4096 | 0.14 % | 0.9 % |

Production stratifies the position within the pixel. That leaves the mean unchanged but the
noise of a pixel cut by an edge is not then binomial, so the validation runs use independent
positions; `test_oracle_case_with_stratified_pixels` runs cases with stratification on.

### Noise estimate per pixel

`settings.noise_wavelength_nm` gives each tile `tile.noise`: the transfer at those wavelengths
from each of four groups of the pixel's samples. Nothing traced changes, so the image is the
same bytes with or without it. With a power of two of samples a group is a quarter of the
pixel-position net (the two leading bits of each sample's index in it), so itself a net over the
pixel; otherwise it is the sample number modulo four, random parts of the net.
`relative_standard_error(tile.noise, sun=, sky=, offset=)` turns the scatter of the groups into
the standard error of radiance relative to radiance. Below 4 samples per pixel `tile.noise` is
None. It is an **upper estimate**: parts of a stratified set do not show all that stratification
across them gains. One pixel's figure is uncertain by about 40 %; summarise over many.

How much it overstates, against 40 independent renders (car park demo scene, grey spectra,
clear sky, 128 x 128 pixels of 0.12 m, 64 samples; median estimate over median true error,
good to about 10 %):

| pixels | 560 nm | 840 nm |
|---|---|---|
| sunlit (true error 0.3 to 0.4 %) | 2.2 | 1.5 |
| part in shadow | 1.6 | 1.5 |
| full shadow (true error 0.9 and 3.3 %) | 1.5 | 1.4 |

So it is good to about 1.5 times, except in sunlit pixels at short wavelengths, where the noise
is smallest and comes from the sky and bounce directions, whose nets the groups do not follow.
Other sample counts were not calibrated; those that are not powers of two keep the older
grouping, which read about 4 times too high in pixels cut by a shadow edge.

`settings.noise_sub_nets` draws each group as its own net. The estimate is then unbiased, for a
render that is noisier (2.0 % becomes 3.2 % in the town above at 64 samples); it is for
calibration and the run does not use it.

### Glass and bare metal

```
f = D G F(o·h) / (4 cos_o cos_i) + g(cos_o) g(cos_i) F_ms / (π n) + T(cos_o) T(cos_i) ρ / π
F_ms = F̄² (1 − n) / (1 − F̄ n),   F̄ = 2 ∫₀¹ F μ dμ
```

`D`, `G`, `g` and `n` as for gloss, with `alpha` in [0.01, 1], or 0 for a mirror (below). `F` is the Fresnel reflectance of
the metal, or of the pane, from [optics](optics.md). The second term returns what single
scattering loses (Kulla and Conty, SIGGRAPH 2017 course); it is exact for `F = 1` and an
approximation otherwise. The third is the interior of a pane, `ρ`, seen through it twice; internal
bounces between the two are dropped, and an opaque surface has no third term. `T` and `F_ms` use
the surface normal, `F` the microfacet's.

`F` and `T` are read between 24 angle nodes, each a spectrum in the path histories, with weights
that do not depend on wavelength. So `f` is reciprocal and one trace still serves every
wavelength. The error against exact Fresnel is below 0.004 for the indices named in optics.md.

`g` is tabulated as for gloss but with points clustered at the ends: the 128 midpoints that gloss
uses overstate `E` by up to 0.0026 at `alpha` = 0.05 (safe for gloss, which then reflects a
little less; here it would show in a white furnace).

Albedo is at most 1 at every angle, roughness and wavelength (checked by quadrature, up to the
brightest interior). A white metal returns 0.999.

**Sampling.** One direction from a mixture of three densities: visible normals for the lobe,
`g(cos_i) cos_i` for the second term, `cos_i` for the interior. Sample weights are bounded.
**Sky light** is combined with this by multiple importance sampling (balance heuristic): when the
sky has more than one basis, each vertex also draws a direction from the sky's shape, and each of
the two estimates is weighted by its share of the summed densities. For a small `alpha` the lobe's
density is far above the sky's inside the lobe, so lobe sampling carries the reflection of a smooth
sky, and light sampling helps where a small bright part of the sky lies in the lobe's tail.
Relative noise of one pixel, a flat metal at `alpha` 0.05 whose only light is a bright disc of sky
in the mirror direction (16 seeds):

| Disc radius | Samples | Light and lobe | Lobe only | Matt surface, light and lobe |
|---|---|---|---|---|
| 2° | 64 | 7.4 % | 8.8 % | 18.6 % |
| 2° | 256 | 3.2 % | 4.6 % | 6.5 % |
| 5° | 64 | 2.8 % | 2.8 % | 8.8 % |
| 5° | 256 | 1.0 % | 1.2 % | 3.1 % |

No scene document can make these materials yet.

#### Sun glint

Glass and bare metal see the sun as a disc of angular radius `R = asin(R_sun / d)`, 0.266° at
1 AU, with `d` the run's Earth-Sun distance, and of uniform radiance `E / (π sin² R)`. **Limb
darkening is left out:** a mirrored sun is too dim at its centre and too bright at its edge, and
a glint's flux is unaffected. Other surfaces keep the point sun (the difference is of order
`R²`), so scenes without glass or metal give the same bytes as before.

* A rough surface takes one direction of the disc per sample, weighted as the point sun would be.
* A **smooth** one (`alpha` = 0) sees the disc if the mirror direction of the view falls inside
  it: the radiance is `F` times the sun's, about 15 000 `F` times the incoming irradiance per
  steradian. Values of `alpha` between 0 and 0.01 are refused: the lobe would be about as narrow
  as the disc, and neither way of sampling handles that without very bright noise.

The flux of a glint does not depend on the roughness: over a curved mirror it is
`F r² / 4` (times the integral of `D G`, 1 to within 0.1 % here) for `alpha` 0, 0.01 and 0.02
alike (`tests/render/test_glint.py`).

**Smooth surfaces are all or nothing.** Each sample either sees the disc or does not. A flat
mirror-smooth facade, roof or window glints only where the view direction, which turns by 0.53°
across the glint, matches the sun's: at 500 m altitude that is a patch a few metres across, or
nothing at all if the facade is a few tenths of a degree off. At coarse pixels such a scene has
rare, very bright pixels that depend on an exact angle. Real float glass is wavy by a few
milliradians, against the sun's 4.7; documents will therefore default to a small roughness, not
0 (WP-1.15d, with a source for the waviness).

**Caustic roughening.** A matt surface lit by the sun by way of a sharp mirror is found only by
chance, as rare samples of very large weight. After a path has bounced off anything that is not
a sharp mirror (matt, paint, leaf, a pane's interior or the energy lobe), glass and metal are
therefore traced no smoother than `alpha` = 0.1 (`RenderSettings.caustic_roughening`, on by
default). **This is biased:** patches of reflected sunlight on the ground or on walls are
blurred and their edges softened, by about twice the angle 0.1 rad, 20 cm per metre of
distance from the mirror, with faint tails further out; reflections of sharp surfaces seen in
matt ones are blurred alike. Mirrors seen directly or in other mirrors stay sharp. The energy is
nearly kept: CAUSTIC_NUMBERS. Turned off, the renderer is unbiased and such patches are very
noisy (at `alpha` = 0 practically never found).

**Glint and the surroundings' light.** A glint is not diffuse light, but the image mean that
stands for the surroundings treats every pixel as if it were: one windscreen could light
everything around it. In scenes with glass or metal, `K_dir` above `1/π` sr⁻¹ (a white matt
surface facing the sun) therefore enters that mean as `1/π`. The pixels themselves are
unchanged, and the run records the number of pixels above the limit and the share of the mean
that was left out (`summary.json`, `glint`). This is applied only to scenes with glass or metal,
so that others keep the same bytes; see ADR-0004 for the inconsistency this leaves.

**Noise of a glinting pixel.** NOISE_TEXT

**Cost.** The worn car park (192 × 256 pixels, 16 samples, one glazing material, 2 % of the
image) with its windscreens as Fresnel glass at `alpha` 0.02 takes the same CPU time as with matt
glazing (10.7 to 12.0 s either way, on a loaded machine, so differences under about 10 % would
not show). It records 7 % more path histories (2.59 against 2.42 million), 13 % more distinct
(pixel, history) pairs, and its largest tile's history table is 92 MB against 86 MB. A scene
with much glass, or several glass materials, would cost more: not measured.

**The `surface_reflectance` truth** of such a surface is its reflectance at normal incidence (a
pane: with its interior). For a matt surface the layer is the albedo, the same from every
direction; a smooth surface has no such number, and reflects more at grazing angles.

## Checks

`validation/l1` judges the renderer against closed forms; `tests/render` adds a leaf sheet
(`R = ρ + τ² r / (1 − ρ r)`), mixtures, gloss by quadrature and a white furnace, brute-force
ray casting, and (external) Mitsuba's `path` integrator and a second intersector.

## Limits

Frame cameras only (no pushbroom motion); triangle meshes are flattened for Embree (at most
20 million triangles; Mitsuba instances them); path tracing runs on the CPU in NumPy. The
cut-out texture of a mesh is a PNG or JPEG of at most 4096 pixels on a side, four such textures'
worth per file; the size is read from the header before anything is decoded.
