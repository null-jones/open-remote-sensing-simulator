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
| Specular | Exact Fresnel on GGX: bare metal, or a glass pane over a dark interior | below; scene documents: `glass` and `metal` ([Spec documents](../../guides/specs.md#glass-and-bare-metal)) |

A mesh slot with a map (`detail` in a scene, `orss.render.detail`) is a Mixture or a scaled
Lambertian looked up in the map with the mesh's texture coordinates. Direct sun and sky light take
both spectra by weight; later bounces pick one with probability `w`. A pixel is the mean over its
camera samples, and both uses are linear in the looked-up value, so it converges to the area mean
of the pattern with no filtered copies of the map; a map finer than the sample spacing adds noise
of at most `|R_mix - R_slot| 0.5 / sqrt(samples)`. Where the cap `1/max R` binds, the mean of a
brightness map is a little lower; a note says so when it binds on more than 1 % of a slot's
texels. Dirt on such a slot goes into the spectra, `(1-d) R + d R_dirt`, exactly for a mixture and
without the noise of picking.

Alpha-masked mesh cards are holes where the map is below the cut-off. The ground is the endless
plane `z = 0`, unless the render has terrain.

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

### Coated paint

A scene material with a `coat` is drawn as Gloss (`orss.render.coat`, CR-1). The spectrum `R`
is read, by default, as the whole reflectance of the coated paint, the coat's own reflection
included, under light 8° off the normal (the geometry of integrating spheres, CIE 15:2018).
With `E` the albedo of the lobe (GGX, Schlick's `F`, `f0`) and `g` the substrate factor above,
both at 8°, the clean paint under the coat has

```
ρ_p = max(R − E, 0) / g,          so that   E + ρ_p g = max(R, E)
ρ_p = min(R, 1 − E) / g           with in_spectrum: false (read without the reflection)
```

The coat is neutral and keeps `f0` at every wavelength, so where a paint is darker than `E`
(about 0.04) the surface is brighter than its spectrum, and the run says by how much. Dirt of
reflectance `D` on a share `a` lies on the coat: the lobe loses that share, and the dirt is
mixed in after the coat is taken out of the clean paint, so a dark paint keeps the dirt's colour:

```
ρ = (1 − a) ρ_p + a D / g,        lobe factor 1 − a
```

`surface_reflectance` is `(1 − a)·max(R, E) + a D`. A map over a coated slot scales what lies
under the lobe, not the lobe. At other angles the reflectance follows the model: more towards
grazing, and never more than 1. ECOSTRESS paint spectra include the reflection; for SLUM and
USGS painted metal it is not known.

`f0 = 0.04` is `((n − 1)/(n + 1))²` for `n` = 1.5; acrylic resins have `n` ≈ 1.49 (PMMA,
Beadie et al., Appl. Opt. 54, F139, 2015; 1.4905 at 589 nm as usually tabulated). The roughness
0.03 is chosen (the lower limit is 0.02: below it a sun taken as a point is wrong by more
than a few per cent): published models of car paint treat the clear coat as smooth (Rump et al., 2008),
and no fitted GGX roughness of a clear coat was found; orange peel and the curve of the body
inside a pixel widen the glint.

**Not modelled.** Metallic flakes: NIST measures 27 % directional-diffuse reflectance for a
metallic grey, which here is spread evenly, so metallic cars lack their brightness near the
mirror direction. Colour that changes with angle, and the narrowing of angles inside the coat.
A flat panel glints too dim and too wide against a real smooth coat, because of the roughness.

**Noise.** The sun is taken as a point at the lit hit and the sky is weighted against the
surface's own sampling, so the glint itself is computed without chance picking it up and without
bias. Sunlight that a coat throws onto other surfaces is found only by chance. So, as for glass
and metal, a path that has bounced off something matt meets a coat of roughness 0.1
(`RenderSettings.caustic_roughening`, on by default). **This is biased:** reflected patches are
blurred, and the independent review of CR-1 found about 0.23 % less light on the ground, with
about 13 times fewer samples needed for equal noise. On the car park at
0.1 m (128 × 96, 64 samples, 6 seeds from `SeedSequence(2028)`, sunlit pixels, 560 nm) the root
mean square of the difference between renders was 1.1 % of the mean on the ground (matt 0.68 %)
and 1.6 % on vehicles (matt 0.63 %). A narrow reflection in a coat counts as a
mirror's, so what a car mirrors is not blurred. Where a coat glints into a large pixel the noise
estimate is unreliable (at 0.5 m and 64 samples renders differed by 33 %). Glints on cars reach
several times a white car, so a sensor set for white can saturate. Nothing is clipped or clamped. In the surroundings'
mean a glint counts as at most a white surface facing the sun, as for glass.

## Terrain

`Renderer(..., terrain=TerrainSurface)` puts the mesh of `orss.geo` (two triangles a cell of
elevation posts) where the plane was, with the ground's material and class and instance id 0.
Facets are flat: cells larger than pixels give uniform facets, not smoothed relief. The sun and
sky are the same at every height (one atmosphere, ADR-0003, decision 5).

- **Camera.** `camera.on_terrain(terrain)` puts the target on the ground, so `altitude_m` is the
  height above it. The renderer refuses a target off the ground, a camera not above the
  ground beneath it, and a frame that sees past the mesh (naming how far).
- **Beyond the mesh** there is nothing: below the horizon it is dark, above it is sky. Rays to
  the sun or sky that hit nothing and cross the mesh's outline lower than its highest point are
  counted (`Renderer.edge_shares`, in the provenance); above 1% `issues` says so. The count is
  no bound either way: on open slopes much of it looks at lower ground, and ground beyond the
  mesh that is higher than anything in it could shade rays that are not counted. Camera rays
  that pass the edge leave their pixel missing, and `issues` counts them.
- **Memory.** The intersector is built from float32 posts and uint32 faces and nothing else is
  stored. Measured at 0.5, 2 and 4 million triangles (macOS arm64, 2026-12-22): peak of the
  build 140 to 145 bytes a triangle, nearly all Embree's, and 578 MB at 4 million, plus 50 MB
  for the surface itself. `estimate_render` counts 200; the terrain is shared by the workers.
- **Single precision.** The frame's origin is the camera's target, height included. Embree's
  error grows with the coordinates and with the size of the triangle, so a ray leaving a
  surface starts 2⁻²⁰ (1 m + its largest coordinate + the terrain's largest facet edge) off it:
  0.3 mm with 300 m cells at the target, 4 mm 4 km from it. Light can leak only past a wall or
  crest thinner than that. An object wins over the terrain if it is less than
  10⁻⁶ of the ray's length plus the same distance behind it, measured along the ray.
- **Layers.** `height_m` is above the terrain under each point, and `ground_elevation_m` is that
  terrain's elevation in its vertical datum.

- **Smoothed ground.** Where the pixel is smaller than half the post spacing, runs mesh a
  cubic surface through the posts (Keys, `a = -1/2`: continuous slope, exact for a quadratic),
  cells of two pixels or as fine as `max_triangles` allows. Along one axis it misses a smooth
  hill by at most `d³M3/24 + d⁴M4/384` and its curvature by `d M3 + d² M4/12` (posts `d` apart,
  `M3`, `M4` the third and fourth derivatives; up to twice that in the outermost cells). On the USGS 1 arc-second tile N40 W106 and the
  Copernicus GLO-30 tile of Skye (whole tiles, subdivided by 8): the surface goes past the four
  corner heights of its cell by more than 0.1 m on 0.4 % of it and by more than 1 m on 0.01 %
  and 0.02 %, by 6.4 m and 8.9 m at most (cliffs: beside a step between posts the cubic
  overshoots by 2/27 of it per axis inside, 12.5 % in the outermost cells, 15.4 % at an inside
  corner of a cliff); part of this is real shape, a crest between posts. It
  differs from flat or bilinear cells by up to 10 and 12 m. It adds no measured detail.
- **One atmosphere height.** Measured with the gas table on the Colorado site (1 km, ground
  1854 to 2198 m, atmosphere at the mean 1977 m; midlatitude summer, continental aerosol of
  optical depth 0.08, sun zenith 55, nadir, 10 nm bands). Percent of the radiance per 100 m of
  height, the larger of the lowest and highest ground, of reflectance 0.05 and 0.2, and of
  cameras 800 m, 2 km and 800 km up:

  | nm | 400 | 450 | 550 | 650 | 760 | 865 | 940 | 1130 | 1340 |
  |---|---|---|---|---|---|---|---|---|---|
  | % | 3.1 | 2.1 | 1.07 | 0.59 | 0.38 | 0.29 | 1.6 | 2.2 | 1.5 |

  | nm | 1400 | 1600 | 1850 | 1880 | 1940 | 2010 | 2060 | 2200 | 2450 |
  |---|---|---|---|---|---|---|---|---|---|
  | % | 9.0 | 0.1 | 16.5 | 12.5 | 5.5 | 3.2 | 0.99 | 0.24 | 1.8 |

  A low camera is the worst case: at 1400 nm it is 9.0 % at 800 m, 5.4 % at 2 km and about 1 %
  from orbit. Deep water bands carry very little radiance. A run names the bands this puts above
  1 %, scaling with the height difference; between measured bands it takes the larger. Another
  atmosphere, sun or view changes the figures, which are an indication and not a bound.

Tests (`tests/render/test_terrain_render.py`), for a ground of albedo ρ under a sun of unit
irradiance and a sky of unit radiance:

| Case | Closed form |
|---|---|
| Plane of slope a | `K_dir = ρ max(0, cos i)/π`, `K_sky = ρ (1 + cos a)/2` |
| Ridge of height H, sun zenith θ, δ from the crest's normal | shadow ends `H tan θ cos δ` from the crest |
| Floor of a valley, walls seen to elevation e | `K_sky = ρ cos e` (first bounce) |
| V valley, two bounces | 2-D view factors, integrated numerically in the test |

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

A tile's memory has two parts. The fixed part follows from the settings (`tile_bytes`,
`scene_water_bytes`). Its truth layers take 28 bytes a pixel for each material and class of
the scene. A tile is traced and shaded, and then turned into its block; the two are
never alive together, so the fixed part is the larger of them, not their sum. What a camera hit
of a layered surface is split into adds its share of each spectrum (a float32 a sample of a
batch); the histories of those spectra are histories like any other. `settings.memory_budget_bytes` (default: a third of the machine's memory,
at most 2.5 GiB) limits it, and with the processors it gives the tiles in flight
(`renderer.tiles_in_flight`). The path histories depend on the scene, so they are counted as they
grow: the bytes of the merged table, from the numbers of (pixel, history) pairs and histories,
and of the records waiting to be merged.

**One tile.** A table past `TABLE_LIMIT_BYTES` (288 MiB; from 256 samples a pixel, where the
working copies are larger, 123 MiB in the Python tracer and 216 MiB in the Rust loop) stops the block, which is traced as four
quarters under the same rule, down to one pixel; a pixel alone over the limit is traced whole and
`renderer.issues` says so. The limit is a constant (in the provenance, `table_limit_bytes`), so
which tiles are split depends on the scene, the view, the seed and the settings alone.

Records wait only while paths are traced, and the table is shaded only after the last merge,
so below 256 samples a pixel the most is `max(3 T, 2 T + W)` (T the table limit, W the waiting
records), not `3 T + W`. From 256 samples the two were only measured together and are added.

**Freed memory.** macOS keeps large blocks that a process has freed, so its memory can pass the
histories by up to 0.6 of them. A run is planned with that on top, and runs as it is if it fits
so. Only where it does not, and fits without, `orss run` and a job's process start themselves
again with `MallocLargeCache=0` ("less memory, up to a third slower" in processor time); library
use never does. A run that fits neither way is refused. Linux and Windows keep the plain figure.

**All tiles.** The histories of the tiles in flight share a budget B
(`settings.history_budget_bytes`, default a sixth of the machine's memory, 2 to 4 GiB; a quarter
on a machine of less than 8 GiB). Before a tile's histories grow it counts them
(`orss.render.ledger`). The tile longest in work may always take L, the most one tile may; any
other only while the sum stays at or below B - L, and waits otherwise, looking for cancellation
between bounces. So the sum stays at or below B (or L), one tile can always go on, and waiting
changes only the time. Histories that a caller keeps (`trace_tile` without wavelengths) are no
longer counted.

L is the limit's working copies, or less where the tile's rays cannot fill them: a way of a
sample (`shadow_splits` of them) begins at most one history for each term of a surface at each of
`max_depth + 1` vertices (`history_bytes`). The records waiting to be merged are counted for the
Python tracer only; the plan asks which loop will run (`ORSS_CORE`, the core present), and takes
the Python tracer where the scene's documents do not show what the core can trace. The planned
figure is the fixed parts and, at most, B; less for a small run, by its samples (`tile_figures`). `scripts/tile_memory.py` measures peaks against it, one tile or (`--workers`)
all of an image (macOS arm64; not checked on Linux).

**A limit** (`ORSS_MEMORY_BUDGET_GB`, else 80 % of the machine's memory). The run is planned as
above; where that is within the limit, nothing changes. Where it is not, the tiles in flight n go down from the plan's and
the histories get B bytes (`orss.services.run.estimate.in_memory_mode`):

    rest + n F + B (+ 0.6 B where freed blocks are kept) <= limit
    B <= min(B_plan, n L),   B >= min(B_plan, n L, (n + 1) L / 2)

with F the fixed part of a tile, L the most one tile may take, B_plan the budget above and rest
what does not depend on n. The largest such n is taken; the lower bound on B leaves room for the
further tiles' histories, so that they do not only wait. Where a program that keeps no freed
blocks can be had, such a run uses it. Samples, tile size and table limit do not change, so the
result is the same to the bit. No such n: the run is refused with the figure for n = 1, B = L,
which is the smallest limit that would do. The live preview does not refine under such a plan.
The check made before a run counts a spectrum for each material of the surface that has most
(`surface_spectra`), not two for every material of the scene, and the triangles of glTF meshes
from their headers, costed as below (another mesh file: 20 bytes a byte). A run that is not streamed
maps its arrays from scratch files, whose pages stay resident while memory allows (about
108 bytes a pixel for one band, measured 112): all of them count under a given limit; without one they
count only as far as the budget has room, and never refuse a run. What the run then holds to put its picture
together comes after its tiles, so the figure counts the larger of it and the tiles actually
planned, never their sum; the picture is made by strips of rows. The check decides which loop will trace from the materials that
are drawn, as the plan does from the compiled scene.

**Measured against planned** (WP-1.16k; the Rust loop where it can trace; macOS arm64,
`MallocLargeCache=0`, peak resident size of the whole process, GB; 2026-12-28). "Smallest" is
the plan of one tile at a time, the smallest limit the run is accepted under; "default" the plan
on a 24 GiB machine, under a limit of 4 GB where the plan would pass that (\*). Taken before the four
sky bases of the ground-lit sky were added, which raise the plans; not measured again.

| Run (picture width of the sensor) | default planned / peak | smallest planned / peak | ratio |
|---|---|---|---|
| car park studio (128) | 3.76* / 2.29 | 3.76 / 2.30 | 1.6 |
| car park studio (384) | 3.89* / 2.55 | 3.89 / 2.55 | 1.5 |
| car park example (128) | 3.50 / 1.08 | 2.28 / 1.08 | 2.1 |
| car park example (384) | 3.71* / 1.35 | 2.40 / 1.30 | 1.8 |
| orchard example (128) | 3.12 / 0.86 | 1.90 / 0.86 | 2.2 |
| orchard example (384) | 4.00* / 1.24 | 1.98 / 1.07 | 1.8 |
| pool example (128) | 3.88 / 0.99 | 2.41 / 0.99 | 2.4 |
| pool example (384) | 4.00* / 1.43 | 2.51 / 1.19 | 2.1 |
| lawn recipe (128) | 3.87 / 0.87 | 1.95 / 0.86 | 2.2 |
| lawn recipe (384) | 3.49* / 1.33 | 2.06 / 1.19 | 1.7 |
| container terminal recipe (128) | 3.91 / 0.89 | 1.96 / 0.88 | 2.2 |
| container terminal recipe (384) | 3.53* / 1.25 | 2.09 / 1.17 | 1.8 |
| car park recipe (128) | 3.90 / 0.85 | 1.96 / 0.85 | 2.3 |
| car park recipe (384) | 3.53* / 1.20 | 2.08 / 1.11 | 1.9 |
| pool recipe (128) | 3.87 / 1.09 | 2.40 / 1.09 | 2.2 |
| pool recipe (384) | 4.00* / 1.40 | 2.51 / 1.21 | 2.1 |
| osm box (128) | 3.14* / 1.76 | 3.14 / 1.76 | 1.8 |
| osm box (384) | 3.26* / 2.02 | 3.26 / 2.02 | 1.6 |

The car park studio at full quality needs a limit of 4.2 GB (128) and 4.4 GB (384); it was not
measured here. The measured peak is below the planned figure in every case. It is not within
1.5 times of it: the histories are bounded for the worst scene the table limit allows (about
1.1 GB for a tile), while these scenes hold under 0.1 GB, and no count from the documents says
which scene is the worst. Reserving less would need the run to warn where a tile holds more
than was planned.

Every random number belongs to its pixel and sample, so a split tile follows the same paths:
truth and surface reflectance to the bit, the transfer to a few units in the last place of float32
(1.2e-7 relative seen) and the noise estimate within 2e-5, since a history's spectra are
multiplied in the order of the first path that met them. The Python tracer and the Rust loop
count the same table, but each decides on its own tables.

`estimate_render` gives the peak and the tiles in flight; `orss run` and `orss check` add the
run's own arrays, and with the Rust loop its copy of the scene (`rust_loop.scene_copy_bytes`).
The figure counts 550 bytes for each triangle of an ordinary mesh, instances expanded: 526
measured as the peak of building the geometry and Embree's scene for 1 002 528 triangles (macOS
arm64, 2026-12-22).

## Noise

Every random number belongs to its pixel, sample and bounce ([below](#random-numbers-and-nets-specification)),
so results depend on the seed, not on the tiles, the batches, the threads or the memory budget
(the spectra of a history are multiplied in the order of their symbols). Three scrambled Sobol
nets per pixel (position in the pixel, first scattering direction, sky direction) each have their
own random permutation of the sample index and their own Owen scramble of the values. The sky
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
None. With a power of two of samples a group is also a quarter of the direction, sky and pick
nets ([linked groups](#random-numbers-and-nets-specification)). It is **no upper
bound**. Over a region quote its root mean square, which read 1.18 to 1.89 times the true noise in
every region of the calibration, never below it. One pixel's figure, or a median, can be far too
low where few paths carry the noise (0.28 to 0.39 of the truth for a sunlit building at 840 nm).

A noise group is a set of a pixel's camera samples, one of four. Everything traced from a camera
sample (its bounces and every record they make) belongs to its group. Which numbers the groups
draw is a separate matter: they share the pixel's nets, unless `settings.noise_sub_nets` gives
each group its own, which makes the groups independent (below).

Calibration: 24 independent renders, 128 x 128 pixels, 64 samples, `shadow_splits: 4`; median
estimate over median true error, at 560 and 840 nm:

| pixels | lawn | car park | building |
|---|---|---|---|
| sunlit | | 1.15 and 1.13 | 1.24 and **0.34** |
| part in shadow | | 1.33 and 1.39 | |
| full shadow | | 1.49 and 1.31 | |
| vegetation, sunlit | 1.23 and 1.00 | | 1.22 and 1.09 |
| vegetation, part in shadow | 1.22 and 1.09 | | 1.70 and 1.62 |
| vegetation, full shadow | 1.97 and 1.49 | | 1.80 and 1.23 |

The table is of medians. The bold 0.34 is where noise comes from rare paths (a sunlit wall or roof
at 840 nm, lit now and then off leaves): most pixels' four groups do not see one, and a few see a
large one. The root mean square of the estimate is 1.21 times the truth there.

On a surface with a regular pattern finer than a few sample spacings (the maps of a facade:
courses of brick, a grid of windows) the four groups can agree more closely than independent
renders would, and the estimate can then be **too low**; it is not calibrated on such surfaces.

Other sample counts were not calibrated; those that are not powers of two keep the older grouping,
which read about 4 times too high in pixels cut by a shadow edge. A checkerboard aligned with the
pixels reads low.

`settings.noise_sub_nets` draws each group as its own net. The estimate is then unbiased, for a
render that is noisier (2.0 % becomes 3.2 % in the town above at 64 samples); it is for
calibration and the run does not use it.

### Shadow split

A camera hit that gets no direct sun (it faces away from it, or something is in the way; a leaf lit
from behind counts as lit) is where the noise of an image is. With `shadow_splits` = M (default 4)
that first vertex is followed M times, each with 1/M of the weight: M draws of the sky, of the next
direction and, on layered ground, of the material. Sunlit samples are untouched: their sums agree to within rounding.
The decision looks at geometry and the sun alone, never at a random number of the sample, which
would bias it. Truth layers are counted once for each camera sample.

Measured before building it (three scenes, 128 x 128 pixels, 64 samples, 6 renders), median noise
in shadow at 560 and 840 nm: lawn 2.9 and 7.6 % without, 1.2 and 3.2 % with M = 4, 0.6 and 1.7 %
with 16. Most of it at 840 nm is the sun after one bounce, which only the split reaches.

### Random numbers and nets (specification)

For another implementation: the same numbers give the same expectation and the same
stratification. Integers are unsigned and wrap.

**Numbers.** `mix` is SplitMix64's output function: `x ^= x >> 30; x *= 0xBF58476D1CE4E5B9;
x ^= x >> 27; x *= 0x94D049BB133111EB; x ^= x >> 31`. `G = 0x9E3779B97F4A7C15`. The run's key is
the first 64-bit word of `numpy.random.SeedSequence(seed)`. The stream of sample `s` of pixel `p`
(row times image width plus column) is `mix(mix(key ^ mix(p + G)) + G (s + 1))`; replicate `r` of a
split sample adds `G * 65536 r` to it. The number for dimension `d` of bounce `b` is
`(mix(stream + G (1 + d + 64 b)) >> 40) * 2^-24`. Dimensions: 0, 1 position in the pixel (when not
stratified); 2 layer pick; 3, 4 sky; 5 mixture; 6, 7, 8 surface sample; 9 gloss term; 10, 11, 12
glass and metal; 13 roulette; 14, 15 the sun's disc at a glass or metal hit after the first.

**Nets.** Each pixel has a net for the position in the pixel (number 0; column then row), the
next direction from the first hit (1; the first two surface numbers), the sky (2; zenith row, then
azimuth), on layered ground the pick (3; first coordinate) and, where the scene has glass or metal,
the sun's disc at the first hit (4). A net holds `N` points, the sample
count rounded up to a power of two: the first two Sobol dimensions (bit-reversed index; direction
numbers `v1 = 2^31`, `v_{k+1} = v_k ^ (v_k >> 1)`), 32 bits, each with its own Owen scramble:
reverse the bits, add the seed, `y ^= y * c` for `c` in 0x6C50B47C, 0xB82F1E52, 0xC7AFE638,
0x8D22F6E6, reverse the bits; the value is `(bits >> 8) 2^-24`. With `base` the stream of sample
`2^32 + net` of the pixel, the seeds are the low and high halves of `mix(base + G)`, and sample `i`
takes point `order[i]`, where `order` lists `0..N-1` sorted by `(mix(base + G (i + 2)) with its low
16 bits replaced by i)`. Replicate `r` of a split sample takes point `r N + order[i]` of the same
scrambled sequence, so that all `M N` points are one net.

**Linked groups.** The noise estimate splits a pixel's samples into 4 groups: the quarters
(aligned index blocks, each a net itself) of the position net. When the sample count is a power of
two of at least 4, the other nets are reordered so that the same samples are also a quarter of
each of them: with `q = N / 4`, samples are ranked by (their position point divided by `q`, then
`mix(base + G (i + 2))`), where `base` is the stream of sample `2^33 + net`;
`pi` lists `0..3` sorted by `mix(base + G (N + 2 + k))` with its low bits replaced by `k`, as for
`order`; the sample of rank `r` takes point `pi[r div q] q + r mod q`. Each sample's points stay
uniform and independent between nets, so every estimate keeps its expectation; only the scatter of
the groups, which now shows what joint stratification gains, changes. It is done whether or not
the estimate is asked for.

**Bounces.** The camera ray's hit is bounce 0, the next surface bounce 1. The position in the
pixel uses the dimensions of bounce 0. A counter holds 1024 bounces to a replicate, so
`max_depth` must be below 1024 (refused otherwise).

**Independent groups** (`noise_independent`). Each pixel has four sets of nets, numbered as if
they were pixels: `4 p + g`, `p` the pixel's number. Sample `s` is in group `g = s mod 4` and
takes point `s // 4` of that set, whose `N` is `ceil(samples / 4)` rounded up to a power of two.
Nothing is linked. The sample's own stream still uses `p` and `s`.

**Numbers to choices.** `u_d` is the number of dimension `d` of the bounce. A frame about a unit
normal is that of Duff et al. (JCGT 6(1), 2017).

- Surface direction: `cos θ = sqrt(1 − u6)` about the shading normal, azimuth `2π u7`. From the
  camera hit, `u6, u7` are the direction net's point.
- A leaf scatters through, with its second spectrum, if `u8 < 0.5` (the direction mirrored in
  the surface). A two-spectrum material takes the second if `u5 < mix`.
- Gloss: half vector `cos θ_h = sqrt((1 − u6) / (1 + (alpha² − 1) u6))`, azimuth `2π u7`;
  mirrored about it if `u8 < 0.5`, else the cosine direction above from the same `u6, u7`. With
  `d` the diffuse and `v` the gloss weight of `f cos` and `s` the Schlick weight, `u9 (d + v)`
  picks diffuse below `d`, the second spectrum (F0) below `d + v (1 − s)`, else white.
- Glass and metal: `u8` below the interior's share takes the cosine direction; below that plus
  the multiple-scattering share, the table of the second term (`u6` zenith, `u7` azimuth);
  else a visible normal from `u6, u7` (Dupuy and Benyoub 2023). `u10` picks the term in
  proportion to its weight, `u11` the upper of two angle nodes (below the fraction between them;
  for a pane's interior the outgoing angle) and `u12` the node of the incoming angle there.
- The sun's disc: `cos a = 1 − u14 (1 − cos R)`, azimuth `2π u15` about the sun, `R` its radius;
  at the camera hit from the sun's net. The frame is `x = o × s`, `y = s × x` with `o` east if
  `|s_east| < 0.9`, else north.
- Sky direction from `(u3, u4)`, at the camera hit the sky net's point: the row is where `u3`
  falls in the cumulative row probabilities (rows of `cos θ` from `r/32` to `(r+1)/32`), and its
  place within the row gives `cos θ = (r + w) / 32`, at least 1e-6; the column is where `u4`
  falls in that row's cumulative azimuth probabilities, its place `w'` giving the azimuth
  `(c + w') 2π / 72`, clockwise from north.
- The layer pick is `u2`, at the camera hit the pick net's first coordinate.
- Russian roulette: from bounce 5 a path goes on if `u13 < 0.8`, its weight divided by 0.8.

**Shadow split.** Whether a camera hit is dark is decided before the layer pick, with the
material of the surface hit (not the layer picked), and for glass and metal against the point
sun, not the disc.

**Link order.** The linked groups' ranking compares the block, then the top 46 bits of the random
number, then the sample's index.

**Sky density.** Bins of 32 (cos zenith) by 72 (azimuth). The absolute value of each basis,
averaged over 3 x 3 points of a bin, is scaled to a mean of 1 (a basis of mean 0 is left out); their sum is multiplied by the bin-centre cos zenith; the
probability is 0.9 of that, normalised, plus 0.1 spread evenly. Next-event estimation keeps
multiple-importance sampling with the surface sample.

### Glass and bare metal

```
f = D G F(o·h) / (4 cos_o cos_i) + g(cos_o) g(cos_i) F_ms / (π n)
      + T(cos_o) T(cos_i) ρ / (π (1 − ρ F̄))
F_ms = F̄² (1 − n) / (1 − F̄ n),   F̄ = 2 ∫₀¹ F μ dμ
```

`D`, `G`, `g` and `n` as for gloss, with `alpha` in [0.01, 1], or 0 for a mirror (below). `F` is the Fresnel reflectance of
the metal, or of the pane, from [optics](optics.md). The second term returns what single
scattering loses (Kulla and Conty, SIGGRAPH 2017 course); it is exact for `F = 1` and an
approximation otherwise (below). The third is the interior of a pane, `ρ`, seen through it twice,
with the light that goes back and forth between it and the pane's inner face summed as
`1 / (1 − ρ F̄)`; an opaque surface has no third term. `T` and `F_ms` use the surface normal, `F`
the microfacet's.

**How far the second term is off** for coloured metals, against a random walk on the same surface
(Heitz et al., ACM TOG 35(4), 2016; gold-like and aluminium-like test indices, views of 0° and
60°): it is low by at most 0.01 of albedo at `alpha` = 0.3, 0.02 at 0.6 and 0.065 at 1.0 (about a
tenth of the value there). For a white metal it agrees to 0.001.

**Coarse smooth meshes.** With smooth vertex normals a sharp surface can reflect below its own
facet, and that light is lost: on a 320-face sphere at `alpha` = 0.01 the darkest pixel, at the
outline, is 0.73 of what it should be. Flat shading, 5120 faces, or a matt material show no such
loss. Box-shaped objects (the car park's cars) are flat shaded; a smooth-shaded mesh of a few
hundred faces given glass or metal would have dark rims.

`F` and `T` are read between 24 angle nodes, each a spectrum in the path histories, with weights
that do not depend on wavelength. So `f` is reciprocal and one trace still serves every
wavelength. The error against exact Fresnel is at most 0.0040 for every table of the package ([the optics notes](optics.md)).

`g` is tabulated as for gloss, by a quadrature with points clustered at the ends (equally spaced
points are off by up to 0.0035).

Albedo is at most 1 at every angle, roughness and wavelength (checked by quadrature, up to the
brightest interior). A white metal returns 0.999.

**Sampling.** One direction from a mixture of three densities: visible normals for the lobe,
`g(cos_i) cos_i` for the second term, `cos_i` for the interior. Sample weights are bounded.
**Sky light** is combined with this by multiple importance sampling (balance heuristic): when the
sky has more than one basis (the shapes of the ground's bounce are left out of the density, so
every other path is as it was), each vertex also draws a direction from the sky's shape, and each of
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

Scene documents make these materials as `{type: glass}` and `{type: metal}`.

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
alike, and a point sun gives the same flux for rough mirrors (`tests/render/test_glint.py`).

**Smooth surfaces are all or nothing.** Each sample either sees the disc or does not. A flat
mirror-smooth facade, roof or window glints only where the view direction, which turns by 0.53°
across the glint, matches the sun's: at 500 m altitude that is a patch a few metres across, or
nothing at all if the facade is a few tenths of a degree off. At coarse pixels such a scene has
rare, very bright pixels that depend on an exact angle. Real float glass is wavy by a few
milliradians, against the sun's 4.7; documents will therefore default to a small roughness, not
0 (WP-1.15d, with a source for the waviness).

**Caustic roughening.** A matt surface lit by the sun by way of a sharp mirror is found only by
chance, as rare samples of very large weight. After a path has bounced off anything that is not
a sharp mirror (matt, paint, leaf, a pane's interior, the energy lobe, or glass or metal whose own
`alpha` is 0.1 or more), glass and metal are
therefore traced no smoother than `alpha` = 0.1 (`RenderSettings.caustic_roughening`, on by
default). **This is biased:** patches of reflected sunlight on the ground or on walls are
blurred and their edges softened, by about twice the angle 0.1 rad, 20 cm per metre of
distance from the mirror, with faint tails further out; reflections of sharp surfaces seen in
matt ones are blurred alike. Mirrors seen directly or in other mirrors stay sharp. The energy is
nearly kept **under a high or middling sun only**. A 0.5 m steel mirror throwing sunlight on the floor before it, as a share of the
closed form:

| | inside a 6 m square | inside an 18 m square |
|---|---|---|
| Unroughened, `alpha` 0.05 (unbiased) | 99.0 ± 2.1 % | |
| Unroughened, `alpha` 0.02 | 95.9 ± 4.4 % | |
| Roughened, `alpha` 0.02 traced as 0.1 | 95.9 ± 0.7 % | 98.4 ± 2.0 % |

Those measurements are at a sun zenith of 45°. A blurred upright mirror also throws part of the
light above the horizon, where it never reaches the ground. The share still heading down at
`alpha` 0.1 (GGX quadrature of the single-scattering lobe; a smooth mirror gives 1):

| Sun zenith | 30° | 45° | 60° | 70° | 75° | 80° | 85° |
|---|---|---|---|---|---|---|---|
| Share | 0.955 | 0.964 | 0.953 | 0.922 | 0.886 | 0.819 | 0.692 |

So facades under a low sun lose 10 to 30 % of the sunlight they throw on the ground (at 80° the
renderer finds 79.9 ± 3.6 % of the closed form within 40 m). Turned off, the renderer is
unbiased and such patches are very noisy (at `alpha` = 0 practically never found).

**Glint and the surroundings' light.** A glint is not diffuse light, but the image mean that
stands for the surroundings treats every pixel as if it were: one windscreen could light
everything around it. In scenes with glass or metal, `K_dir` above `1/π` sr⁻¹ (a white matt
surface facing the sun) therefore enters that mean as `1/π`. The pixels themselves are
unchanged, and the run records the number of pixels above the limit and the share of the mean
that was left out (`summary.json`, `glint`). The mean is summed in fixed point and takes values
below 16 384 sr⁻¹: a brighter glint counts as that in the share left out (a lower bound then, and
the record says how many pixels). The pixels keep their value. This is applied only to scenes with glass or metal,
so that others keep the same bytes; see ADR-0004 for the inconsistency this leaves.

**Noise of a glinting pixel** is large when the glint is much smaller than the pixel: a few
samples carry all of it. A curved steel mirror (a 1 m sphere) seen in 16 cm pixels, the glint
inside one of them, 64 independent renders of each case:

| `alpha` | Samples | Standard deviation / mean | Renders with the pixel dark | Run's own estimate / value (median, where lit) |
|---|---|---|---|---|
| 0 | 16 | 800 % | 98 % | 100 % |
| 0 | 256 | 450 % | 95 % | 100 % |
| 0.01 | 16 | 220 % | 0 | 71 % |
| 0.01 | 256 | 27 % | 0 | 46 % |
| 0.02 | 16 | 106 % | 0 | 64 % |
| 0.02 | 256 | 5 % | 0 | 17 % |
| 0.05 | 16 | 17 % | 0 | 35 % |
| 0.05 | 256 | 1 % | 0 | 1 % |
| 0.1 | 16 | 4 % | 0 | 12 % |

At `alpha` = 0 and 16 samples a lit pixel reads up to 340 times its mean. The run's noise estimate
is not reliable for such pixels: here it is up to three times too low at few samples and, because
its groups are not independent, up to three times too high at many. To know the noise of a glint,
render with several seeds.

**Cost.** The worn car park (192 × 256 pixels, 16 samples, one glazing material, 2 % of the
image) with its windscreens as Fresnel glass at `alpha` 0.02 takes the same CPU time as with matt
glazing (10.7 to 12.0 s either way, on a loaded machine, so differences under about 10 % would
not show). It records 7 % more path histories (2.59 against 2.42 million), 13 % more distinct
(pixel, history) pairs, and its largest tile's history table is 92 MB against 86 MB. A scene
with much glass, or several glass materials, would cost more: not measured.

**The `surface_reflectance` truth** of such a surface is its reflectance at normal incidence, for
view and light both head-on (a pane: with its interior, `R₀ + T₀² ρ / (1 − ρ F̄)`). For a matt surface the layer is the albedo, the same from every
direction; a smooth surface has no such number, and reflects more at grazing angles.

## Repeated meshes: two levels

The Embree backend has two routes. Everything above them (the `Intersector` protocol: nearest
hit as distance, instance, face and barycentric `(u, v)`; any hit for shadows) is the same, and
positions, normals and texture coordinates of a hit come from ORSS's own tables of the mesh and
the instance's matrix (`Geometry.surface`), in the scene's frame.

**Which route.** It depends on the scene alone (`orss.render.intersect.plan_storage`), never on
the machine or its load:

1. At most 5 million triangles with every copy written out: all flattened into one mesh, as
   before (about 1 GB at the limit).
2. Otherwise a mesh is *shared* if it has two or more placements with an inverse and sharing it
   saves at least 100 000 triangles. Its other placements, the placements of other meshes, and
   placements that squash a mesh flat are flattened into one mesh. "With an inverse" means: no
   axis shorter than 1e-6, and the three axes, each scaled to length 1, spanning a volume of at
   least 0.1. Rotation and scaling, however uneven, give 1; only shear (from the Python API, a
   scene document cannot) lowers it, and below the limit the carried ray loses digits (at 0.01
   a sheared sphere already had missed hits against float64).
3. What is stored (flattened triangles, plus each shared mesh once, plus one per placement of
   a shared mesh) is at most 20 million.

If nothing is shared the route is the flattened one. `summary.json` of a run says
`"intersector": "embree-instanced"` when the second route was used, and the product's
provenance names the intersector either way.

**Traversal.** A *mesh scene* per shared mesh holds its triangles in float32 in the mesh's own
frame (moved to the centre of its bounding box if that is more than four half-sizes from the
mesh's origin, the move going into the placement). The *top scene* holds one instance per
placement (the mesh scene and a float32 3 by 4 matrix to the scene) and the one flattened mesh in
the scene's frame. Embree builds a bounding-volume hierarchy over each; the top one is over the
boxes of the placed meshes. A ray walks the top tree front to back, keeping the nearest hit so
far; a box farther than that hit is skipped. On entering a placement the ray's origin and
direction are multiplied by the inverse matrix and **the direction is not normalised**, so the
parameter `t` means the same distance on both levels and hits from different placements compare
directly; overlapping boxes need no special case. A hit carries the placement's number
(`instID`) and the face within its mesh (`primID`); for the flattened mesh a table gives
instance and face. Embree's own normal of a hit through an instance is in the mesh's frame and
is not used. Both levels are built in Embree's robust (watertight) mode, and neither culls back
faces. Alpha masks are handled above, by casting again past a transparent hit.

A rebuild elsewhere needs exactly this: per-mesh trees over triangles, a tree over placed boxes,
rays transformed without normalising, one running nearest `t`, and identity of placement and
face at a hit.

**How it is called.** `embreex` does not wrap instances, so `orss.render.embree_c` calls the
Embree library it bundles through `ctypes`, after checking the version (4.4) and tracing known
rays through a self-test; where that fails every copy is written out and the run says so. Rays
go in packets of 16 (`rtcIntersect16`), packed by NumPy. Guaranteed: the same bytes on one
machine for any number of threads and any order of tiles, and a ray's result does not depend on
the other rays of its packet. The second needs Embree to trace each lane alone: its 16-wide
AVX-512 kernels choose a ray's code path by how many of its neighbours are still active, so on
x86 the device is made with `max_isa=avx2`. Last bits may differ between machines.

**Trap (Embree 4.4 and earlier; seen with 4.4 on macOS arm64).** Without a 16-wide kernel (any
arm64 build, x86 without AVX-512), `rtcOccluded16` reads and writes back 576 bytes behind its `RTCRay16`:
give it room for an `RTCRayHit16` (Embree issue 648, fixed in 4.5.0; `tests/render/guard_probe.py` guards it).

**Agreement.** The two routes keep float32 numbers in different frames, so a ray within
rounding of an edge may meet the triangle on one side on one route and its neighbour on the
other. Over a million rays per test, every differing ray is checked against a float64
intersection: it passes within rounding of an edge or of its own start, grazes a surface, or
two surfaces coincide (`tests/render/test_instancing.py`). For rays that meet the same
triangle, both routes place the hit equally well against float64 (99.9 % within 0.07 mm, worst
0.5 mm, at 60 m on the library models); the error is Embree's barycentric coordinates.

## Checks

`validation/l1` judges the renderer against closed forms; `tests/render` adds a leaf sheet
(`R = ρ + τ² r / (1 − ρ r)`), mixtures, gloss by quadrature and a white furnace, brute-force
ray casting, and (external) Mitsuba's `path` integrator and a second intersector.

## Limits

Frame cameras only (no pushbroom motion); at most 20 million triangles are stored (see "Repeated
meshes"; Mitsuba instances meshes too); path tracing runs on the CPU in NumPy. The
cut-out texture of a mesh is a PNG or JPEG of at most 4096 pixels on a side, four such textures'
worth per file; the size is read from the header before anything is decoded.

**Large triangles in ordinary meshes can shade themselves.** A ray leaving a surface starts
2⁻²⁰ (1 m + its largest coordinate) off it, which does not grow with the triangle's size as
Embree's error does (terrain adds its facet edge; see above). Measured on a mesh of two triangles
L wide with the middle 5 m up at the frame's origin, 5 cm pixels and the sun at 40° from the
zenith: with L = 300 m, a 35° slope loses 7.1% of `K_dir` (worst pixel 23%) and a 60° slope 0.9%
(worst 7.8%); at 10° there is no loss, and none at any of these slopes for L up to 100 m. The same
applies to a large object standing in a scene with terrain.
