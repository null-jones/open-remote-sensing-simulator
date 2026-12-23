# ADR-0004: Glass and bare metal

**Status:** accepted (WP-1.15). **Date:** 2026-12-22.

Windows, windscreens and bare metal reflect by Fresnel's equations on a rough (GGX) surface. ADR-0001 Amendment 2 needs every path to be a wavelength-independent weight times a product of spectra, and Fresnel reflectance depends on wavelength and angle together. It refused exact conductor Fresnel for that reason; this record removes the refusal.

## 1. Fresnel in path histories: angle nodes

Tabulate `F(θ, λ)` at fixed angle nodes. Each node is an ordinary spectrum (one symbol). A hit at cosine `c` (towards the microfacet normal) lies between nodes `b` and `b+1` at fraction `t`:

- sun and sky records split into two, weights `1−t` and `t`;
- the continuing path picks `b+1` with probability `t`.

Both are wavelength-independent, so histories, expansion and noise estimate are unchanged, and the only error is linear interpolation in angle. Exact for every wavelength of any `n(λ), k(λ)`, and for a coated or thin-pane reflectance too.

**Nodes:** 24, `c_i = (i/23)^2.5`, the same for all materials. Fixed, so no optimiser and no platform dependence. A facet seen from one direction uses 2 of them.

Largest absolute error against exact unpolarised Fresnel, 400–2500 nm (zinc to 1650 nm), 0–90°:

| Approach | Glass | Aluminium | Stainless | Zinc |
|---|---|---|---|---|
| Reflectance at normal incidence, no angle | 0.96 | 0.13 | 0.43 | 0.18 |
| One angle curve, no dispersion (flat lobe, n = 1.52) | 0.0049 | n/a | n/a | n/a |
| Schlick (two spectra; what `Gloss` does) | 0.036 | 0.19 | 0.30 | 0.25 |
| Schlick with the F82 term (three spectra) | 0.029 | 0.087 | 0.12 | 0.12 |
| 8 nodes, placed per material | 0.010 | 0.009 | 0.014 | 0.011 |
| 16 nodes, one common set, optimised | 0.0065 | 0.0061 | 0.0065 | 0.0065 |
| **24 nodes, `(i/23)^2.5`** | **0.0021** | **0.0028** | **0.0039** | **0.0039** |
| Exact angle kept with each record | 0 | 0 | 0 | 0 |

- **Exact angle** breaks the multiset: no two records merge, and expansion costs records × wavelengths instead of histories × wavelengths. Rejected.
- **Flat specular plus coloured diffuse** cannot colour a metal's reflection. Rejected.
- **Schlick** is wrong by 0.10 to 0.16 for the three metals even below 75°. It stays for paint.

The metal indices were a few points each, read from web pages, interpolated linearly; the figures are for comparing methods, not a data release.

**Roughness** is one number per material (GGX `alpha`, 0.01–1), independent of wavelength. Sampling uses visible normals (Heitz 2018).

**Energy:** single-scattering GGX loses light on rough metal. Add the Kulla–Conty lobe: angle factor `(1−E(o))(1−E(i))/(π(1−E_avg))` (flat, from the existing `lobe_albedo`) times one spectrum `F̄²E_avg / (1 − F̄(1−E_avg))`. Reciprocal; exact when `F = 1`, approximate otherwise.

**Not covered:** refraction into a medium with direction depending on wavelength (water, prisms), and polarisation. Sunlight reflected once is right for unpolarised light. A window reflecting polarised blue sky near Brewster's angle (56°) can be wrong by tens of per cent of that reflection; we state it and do not fix it.

## 2. Sun glint

The sun has a radius of 0.266°. With `alpha ≥ 0.01` the lobe is much wider than the disc (half-vector radius 0.0023 rad), so next-event estimation alone is enough:

- At a glossy vertex, draw the sun direction uniformly in the disc (one per sample, stratified) and test visibility along it. The weight is the point-sun weight with the BSDF at that direction. Unbiased for the disc, bounded, no multiple importance sampling: BSDF-sampled rays never add the sun, since it is not in the sky bases.
- Diffuse surfaces keep the point sun, so existing scenes give the same bytes.
- A point sun would overstate the peak by 5% at `alpha` = 0.01 and 1.3% at 0.02.

**Limit:** real panes are sharper than `alpha` = 0.01, so their glint is smaller and brighter than ours. Flux is kept. Sharper surfaces would need the disc and the BSDF sampled together; not now.

**Fireflies** come only from diffuse → glossy → sun (a caustic). After a diffuse bounce, use `alpha' = max(alpha, 0.1)`. This is **biased**: it blurs caustics, nearly keeping their energy. "Diffuse" means any bounce but the lobe itself of a surface whose own `alpha` is below 0.1: matt, paint, leaf, a pane's interior, the energy lobe, and rougher glass or metal (a metal roof at 0.25 would otherwise leave a sharp mirror beside it unroughened, with fireflies). Mirror-to-mirror reflections stay sharp. It goes in the run's provenance and notes, and tests measure the flux on a diffuse floor beside a small mirror with and without it. The energy is nearly kept under a high or middling sun only: the share of the light an upright mirror throws that still goes downwards at `alpha` 0.1 is 0.955 at a sun zenith of 30°, 0.964 at 45°, 0.953 at 60°, 0.922 at 70°, 0.886 at 75°, 0.819 at 80° and 0.692 at 85°, so facades under a low sun lose 10 to 30 % of the sunlight they throw on the ground.

**Noise estimate:** correct for a glint that fills part of a flat facet. It cannot see a glint that every sample missed (curved bodywork, a thin edge): all four groups read 0 and so does the estimate. Say so in the run notes whenever a scene has `alpha < 0.1`.

**Surroundings:** a glint is not diffuse light, yet the adjacency mean treats every pixel as if it were. One pixel in 100 000 at `K_dir` = 800 sr⁻¹ adds about 0.008 sr⁻¹ to the mean, several per cent of it. Clip `K_dir` at 1/π (the most a Lambertian surface can give) in `EnvironmentAccumulator` only. Lambertian scenes are unaffected.

## 3. Scene document and truth

```yaml
materials:
  windscreen: {type: glass}
  greenhouse: {type: glass, thickness_mm: 4, roughness: 0.03, interior: 0.2}
  roof:       {type: metal, metal: aluminium, roughness: 0.25}
  ladder:     {type: metal, metal: aluminium}
```

| Field | Default |
|---|---|
| `glass.thickness_mm` | 4 |
| `glass.interior` (reflectance behind the pane, number or spectrum) | 0.05 |
| `glass.roughness` | 0.01 |
| `metal.metal` | required: `aluminium`, `stainless_steel`, `chromium`, `iron` |
| `metal.roughness` | 0.2 |

These work wherever a material id does, including as layers (dirt on glass): ADR-0002's choice of layer is already flat. Painted metal stays paint.

| Truth layer | Meaning on glass or metal |
|---|---|
| `surface_reflectance` | Reflectance at normal incidence (for glass: pane plus interior). Not apparent reflectance, and not the reflectance at the view angle; the layer note says so |
| `class`, `material_id`, abundance, instance | Unchanged |
| `shadow_fraction` | Unchanged: whether the sun reaches the surface. A shaded window still mirrors the sky |

## 4. Windows

**Recommend the thin pane over a dark interior, opaque to rays.**

- Reflectance: the incoherent slab `R = r + r(1−r)²τ²/(1−r²τ²)` for each polarisation, then averaged, `τ = exp(−4πkd/(λ cos θt))`. It is one `F(θ, λ)`, so it uses the nodes. For clear 4 mm glass it is 0.080 at 550 nm and 0.066 at 1000 nm at normal incidence, about 1.9 times as much at 60°.
- Interior: a diffuse term `T(θi) T(θo) ρ_int/π`, `T` also on the nodes. Internal bounces between pane and interior are dropped (under 1% of the term at `ρ_int` = 0.05, up to 60°).
- Both are reciprocal, and `R + T²ρ_int ≤ 1`.

Real transmission needs shadow rays that pass through surfaces and modelled interiors. From above it changes little for cars and buildings. Greenhouses and skylights would gain; leave for later.

## 5. Optical constants

The [refractiveindex.info database](https://refractiveindex.info/about) is **CC0 1.0** (M. N. Polyanskiy, Sci. Data 11, 94, 2024; [repository](https://github.com/polyanskiy/refractiveindex.info-database)). Entries under `database/data/`:

| Material | Entry | Source and range |
|---|---|---|
| Clear soda-lime glass | `glass/misc/soda-lime/nk/Rubin-clear.yml` | Rubin 1985; 0.31–4.6 µm; `n` = 1.5130 − 0.003169λ² + 0.003962λ⁻² (λ in µm), `k` tabulated |
| Aluminium | `main/Al/nk/Rakic.yml` | Rakić 1995; covers the range |
| Stainless steel | `other/alloys/stainless steel/nk/Karlsson-austenitic.yml` | Karlsson and Ribbing 1982, SS316-like, read from a figure; 0.2–2.5 µm |
| Chromium | `main/Cr/nk/Johnson.yml`, `Rakic-BB.yml` | ranges not checked |
| Iron (stand-in for bare steel) | `main/Fe/nk/Johnson.yml`, `Ordal.yml`, `Querry.yml` | 0.19–1.94 µm, 0.67–286 µm, 0.21–55.6 µm |

These are clean, smooth metals. Weathered metal or rusted steel are not metals optically; measured library spectra serve them better.

**Chosen** (the owner approved the download and the files in the repository, 2026-12-22; commit and checksums in `src/orss/render/optical_data/README.md`): the four Rubin glasses; aluminium Rakić; chromium Rakić-BB; iron Querry; stainless steel Karlsson-austenitic.

**No zinc.** The Querry table, chosen to reach 2500 nm, was taken out: at 560 nm it gives `n` = 13.9, `k` = 4.0, which is not metallic in the visible and contradicts Werner 2009 in the same database (0.93, 4.99). Zinc returns with a sound source. The zinc column of section 1 compares methods only.

## 6. Acceptance tests

`F` and the slab are written again in the test (complex arithmetic in `s`/`p` form), and checked at `n` = 1.5: `R0` = 0.04, Brewster's angle `R = Rs/2`. "Node bound" below is 0.004 absolute in `F`.

| Case | Expected | Tolerance and why |
|---|---|---|
| Flat mirror (aluminium, `alpha` = 0.01) under a uniform sky of radiance 1, view 0°, 30°, 60° | radiance = lobe quadrature of exact `F`, computed independently | node bound + 0.001 table error, and \|z\| < 5 |
| Glass interface and pane at 0°, 30°, 60°, 75°, 85°; 400, 1000, 2500 nm | exact Fresnel and slab | node bound; 85° with `alpha` = 0.01 also against the quadrature, as roughness then matters |
| Energy: `F = 1`, `alpha` 0.05, 0.2, 0.5, 1, uniform sky | radiance = 1 | 0.003 (albedo table margin 0.001 twice, plus interpolation), \|z\| < 5 |
| Energy: real materials, same roughnesses | radiance ≤ 1 | 0.001 |
| Reciprocity: the BSDF on random direction pairs; the renderer on two facing plates | `f(o,i) = f(i,o)` | 1e-6 relative (float32); \|z\| < 5 |
| Sun glint on a flat metal facet, `alpha` 0.02 and 0.1, on the mirror direction and 1°, 3° off | `K_dir = F D G / (4 cos θo)`, averaged over the disc by quadrature | node bound in `F` (under 1% relative for a metal) + 0.2% for disc sampling, \|z\| < 5 |
| Flux: glint pixels summed over a curved mirror (sphere) | `F × E × projected area` term by quadrature | 2%, \|z\| < 5: checks that nothing is missed on average |
| Diffuse-only scene before and after | same bytes | exact |

## 7. Packages

| Package | Content | Days |
|---|---|---|
| 1.15a Optics | Fresnel, slab, optical constants with licence record, node spectra, oracle tests | 1 |
| 1.15b Material | Specular material in the renderer: node records, visible-normal sampling, sky and sun, energy lobe; mirror, dielectric, energy, reciprocity tests | 2 |
| 1.15c Glint | Sun disc, caustic roughening, adjacency clip, run notes; glint and flux tests | 2 |
| 1.15d Documents | `glass` and `metal` materials, compiler, `surface_reflectance`, natural-colour preview, docs | 1 |
| 1.15e In use | Windows, windscreens and metal roofs on library objects; L1 cases; pictures for the owner | 2 |

## Consequences

- ADR-0001 A2 point 4 changes: Fresnel reflection from `n(λ), k(λ)` now fits. Dispersive refraction, wavelength-dependent roughness and volumes still do not.
- Histories grow where many glossy bounces combine (up to 24 symbols per material). 1.15b measures memory on the car park scene and adjusts `estimate` if needed.
- The existing `Gloss` (paint) is untouched.

## Decisions (2026-12-22)

- **Accepted:** caustic roughening to `alpha` 0.1 after a diffuse bounce, with the test, provenance and notes of section 2.
- **Accepted for now:** thin pane over a dark interior, no real transmission.
- **Accepted:** the CC0 tables of section 5 are in the package (2026-12-22).
- 1.15b starts when layered surfaces are on main, since both change the renderer's materials.

## Note, 2026-12-22 (WP-1.15b)

- Section 1 said the energy lobe uses the existing `lobe_albedo`. Its 128 midpoints overstate `E` by up to 0.0026 at `alpha` 0.05, so a white metal read 0.996. The specular material has its own finer quadrature. The same midpoints are up to 0.0035 low near `alpha` 0.063, so `Gloss` with `f0 = 1` over a white substrate reaches an albedo of 1.0025 (for paint, about 1e-4). `Gloss` took over the finer quadrature afterwards, which changes its bytes.
- Section 4's `R + T²ρ ≤ 1` also holds for rough panes: by quadrature the albedo stays below 1.001 with `ρ` = 1 and the bounces below (`n` 1.3–2.4). No change to the interior weighting is needed.
- Sampling needs a third density, for the energy lobe: it peaks near grazing, and visible normals and cosine alone give sample weights of several hundred on a nearly smooth surface.
- Section 4 dropped the bounces between pane and interior. They are now included as `ρ/(1 − ρ F̄)`, `F̄` the pane's cosine-weighted mean reflectance (about 3 % at `ρ` = 0.2, which greenhouses have).

## Note, 2026-12-22 (WP-1.15c)

- **`alpha` = 0 is allowed** besides [0.01, 1] (changes section 1; approved). Float glass is flatter than 0.01: slope errors of a few milliradians against the sun's 4.7 mrad. The mirror direction is followed exactly and tested against the disc; there is no energy lobe. Values between 0 and 0.01 stay refused.
- The adjacency clip applies **only to scenes with glass or metal**, so that other scenes keep the same bytes. **Known inconsistency:** light above 1/π also comes from interreflection between matt surfaces and from highlights on glossy paint, and it enters the adjacency mean unclipped or clipped depending on whether there is glass or metal somewhere in the scene. Measured in the worn car park (192 × 256 pixels, 64 samples, two sun directions): without glass or metal no pixel exceeds 1/π, the largest `K_dir` being 0.63/π with the sun mirrored into the view. With its windscreens as glass (`alpha` 0.02) and the sun mirrored, 1476 of 49 152 pixels glint and the clip removes up to 68 % of the image's mean `K_dir`, which would otherwise have entered the surroundings' light.
- The switch for caustic roughening is a renderer setting; a field in the run document can follow when documents can make these materials.

## Note, 2026-12-22 (WP-1.15d, documents)

- Scene documents have `glass` and `metal` materials (section 3), with `glass.glass` for the tint. **Departure:** `glass.interior` takes a number or a `tabulated` spectrum, not a library or class spectrum.
- Fresnel tables are made every 5 nm from 250 to 3000 nm, within the range of the constants.
- Walls of extruded buildings may be glass or metal; brightness variation on them is refused.
- Where only a reflectance is wanted (truth, 3D view, notes) the material stands as its reflectance at normal incidence.
- The glass roughness default stays 0.01. A specification for solar-mirror float glass allows about ±1 mrad of slope (Sandia CSP-1598, seen only in a search summary), so a fresh flat pane is nearer to `alpha` = 0; the default avoids all-or-nothing glints and is a choice, not a measurement.
- Recipes are matte unless `glossy: true` (the owner sees pictures before the default changes). Then: building windows 4 mm clear, windscreens 5 mm clear, car side windows 4 mm green (thicknesses and tint assumed). No recipe or model becomes a bare metal: galvanised and weathered metal scatter diffusely through an oxide layer and keep their measured spectra. Bare metals are for documents that ask for them (polished, unweathered); weathered metal is a known gap.
