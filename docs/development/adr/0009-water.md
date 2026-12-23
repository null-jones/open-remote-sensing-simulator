# ADR-0009: Water and bathymetry, 400 to 2500 nm

| | |
|---|---|
| Status | Proposed, 2026-12-23. Design only: no code yet |
| Affects | tracer, path histories, materials, scene documents, terrain, run service, truth layers, Studio, Rust core |
| Read against | `c4c0a31f` |
| Marks | **Measured**: a throwaway experiment for this record. **Memory**: stated without a source read; check it before use. **Summary**: seen only in a search summary or an abstract |

## Decision in short

1. **One trace still serves every wavelength.** The tracer handles the surface, the bent ray and the bottom. What happens inside the water comes from a **precomputed column**: spectra tabulated at depth and direction nodes, used in path histories like the angle nodes of ADR-0004.
2. A separate three-dimensional tracer of light in water is built **for validation only**.
3. Waves larger than about two pixels are a slope field evaluated at the hit point; smaller ones are a random slope for each sample. Together they always have the slope variance of Cox and Munk.
4. Water is one optional block, `water`, in the scene document. The bottom uses the layers of ADR-0002.
5. Python first. Rust gets water after WP-1.16d3.
6. Nearly all data needed exists under CC0 or CC BY. No dataset was saved; section 8 asks for approval.

## 1. The light path

### 1.1 Why the present method is not enough

Along a path in water the weight is `exp(−c(λ)·L)` times one factor `b(λ)·p(angle, λ)` for each scattering. The length `L` is continuous and nearly every path scatters a different way. No two paths share a history.

### 1.2 What was compared

Test waters, with stand-in optical properties: **clear coast** (chlorophyll 0.5 mg m⁻³, minerals 0.3 g m⁻³, 5 m deep), **turbid river** (5, 30, 2 m) and **bloom lake** (60, 8, phycocyanin 60 mg m⁻³, 2 m). Sun at 30°, nadir view, flat surface, sand bottom, 400 to 900 nm.

| Method | Bias | Noise of a pixel at 64 samples | Memory and cost |
|---|---|---|---|
| A. Reweighting, one reference wavelength | none found (\|z\| ≤ 2.4) | 19 to 101 % | 17 events a path; see 1.3 |
| A2. Reweighting, 4 references mixed by the balance heuristic | none found (\|z\| ≤ 0.9) | 21 to 92 % | the same |
| B. Wavelength groups | none expected | no better than A within a group, and noise differs between groups | the trace is repeated for each group |
| **C. Precomputed column** | 1.4 below | **none from the water** on a flat surface | see 1.3 |

Noise is **Measured**, over five wavelengths from 450 to 900 nm. B was not run: A2 already has the noise that groups could reach, and groups bring back the band-to-band jitter that ADR-0001 rejects. For 1 % noise, A needs the square of its noise in per cent times 64 samples: 23 000 to 650 000 samples a pixel. **A is rejected for images.**

A has a second trap. Particles scatter almost straight on. If every scattering also asks for the sun directly, rare paths get enormous weights: 120 to 280 % noise at 64 samples in three waters (**Measured**, one wavelength). Counting scattering below 10° as "not scattered" brought this to 13 to 39 % and moved the result by at most 1.5 %, within its noise. WP-8.4 needs this.

### 1.3 Cost in path histories

**Measured** with the present `Histories` class: 11 channels, 421 wavelengths, 64 samples, one busy Apple M2, scaled to a tile of 128 × 128 pixels.

| | Pairs a pixel | Distinct histories | Memory | Expansion |
|---|---|---|---|---|
| Column nodes: sloping bottom, waves, two bottom materials | 112 | 472, fixed | 206 MB | 3.4 s |
| Reweighting, only 8 events a path | 510 | 108 000 in 48 × 48 pixels, grows with samples | 973 MB | 15.6 s |

Building the column records took 28 s a tile, as each sample writes 48. They must be summed by pixel and node before they reach `Histories`, as `split.py` does.

### 1.4 Decision: the column

For each water body, a plane-parallel solver gives the radiance that leaves upwards. For a Lambertian bottom of reflectance `ρ` at depth `d` this form is exact (it agreed with the solver to rounding):

`L_u(d) = P(d) + B(d) · ρ / (1 − s(d)·ρ)`

`P`: light that never touched the bottom. `B`: light down to the bottom and back up. `s`: light the water and the underside of the surface return to the bottom (up to 0.47 in the test waters). `1/(1 − sρ)` is written as a series of bounces, so a history is `B·ρ·(s·ρ)^k`. Four terms leave 0.3 % at `ρ` = 0.5; the remainder goes into the last one.

**Depth nodes:** 30 from 0.05 to 40 m, a factor 2^(1/3) apart, plus zero depth. Interpolation is cubic in the logarithm of depth over 4 nodes. Its weights do not depend on wavelength; some are negative, which histories already accept. Below 0.05 m it is linear to the dry bottom.

**Measured**: 90 % of the errors are below 0.11 %, the worst is 0.00004 in reflectance. Linear interpolation gives 2.0 % and 0.0010; 21 nodes give 0.45 % and 0.00018; 40 nodes 0.03 % and 0.00004.

Direction in the water: a grid in the two horizontal direction cosines, not zenith and azimuth, which has no seam at nadir. Sources: the sun, and **one** table for the whole sky. Each sky basis enters through the irradiance it sends into the water, which does not depend on wavelength. **Measured**: light from a single sky angle between 0° and 75° differs from uniform sky by up to 10 %, and by up to 24 % in shallow clear water at 675 nm. Real sky is spread out and is the smaller part of the light. Only nodes that a run touches get a symbol; the limit of 65 535 stays.

**Solver.** Adding and doubling with a Fresnel surface on top, own code in NumPy, about 200 lines. `PythonicDISORT`, which we already use, has no change of refractive index. The depth factor 2^(1/3) needs only three doubling chains for all depths. **Measured**: about 0.5 s a wavelength with 32 streams and 8 azimuth terms on one thread. At 5 nm to 1000 nm that is about a minute, less on several threads. Tables are cached like today's.

**The solver must replace its own single scattering by the exact one** (Nakajima and Tanaka 1988, **Memory**). Cutting the forward peak spoils the backward direction, where a sensor looks. **Measured** near 900 nm (absorption 6.9 m⁻¹): without the correction 0.45, 1.18 and 1.72 × 10⁻⁵ with 16, 32 and 64 streams; with it 1.926 × 10⁻⁵ with all three. The closed form for one scattering is 1.898 × 10⁻⁵, and more scatterings add the rest. The independent Monte Carlo found this fault; with the correction the two agree (\|z\| ≤ 2.4, 0.2 to 1.5 %).

### 1.5 Where the column stops being valid

It assumes level layers without end. Tested against the three-dimensional tracer (**Measured**, standard error 0.3 to 2.6 %), with these additions:

- The refracted ray is traced to the real bottom, and the sun's cosine is taken on the tilted bottom.
- Light that scattered on its way up is seen from a displaced bottom point. The displacement is drawn from a table by scattering depth, scaled with depth. (In the test it came from the same three-dimensional tracer.)
- For shadows, `P(d)` is split along the view ray into differences between depth nodes, each tested for sun.

| Case | Column alone | With the additions | Limit |
|---|---|---|---|
| Sloping bottom, clear water, 5 m | 4 % at 5°, 8 % at 10°, 19 % at 20°, 32 % at 30° | about 1 % (the cosine ratio explains it) | documented to 30° |
| Sloping bottom, coastal and turbid | under 1.5 % at 5°, 7 % at 30° | cosine on the bottom's share only | the same |
| Edge between sand and seagrass, clear, 5 m | up to 32 % next to the edge, 12 % at 0.2 depths, 2 % or less from 1 depth on | kernel; not tested as an image | see below |
| Edge, coastal, 5 m | 11 % next to the edge; a fifth of the bottom light still comes from the other side at 0.2 depths | kernel; not tested as an image | see below |
| Shadow of a 10 m wide ship, clear, 5 m | up to 0.31 of the open-water signal | **0.011** | good |
| The same, coastal | up to 0.35 | **0.12** | approximate |
| The same, turbid, 1.5 m | up to 0.22 | 0.06 | approximate |

- **One kernel for all wavelengths is an approximation.** The share of light from the other side at 0.2 depths went from 0.14 to 0.26 when scattering changed from 0.6 to 1.6 times (coastal). The kernel is taken at the wavelength where the bottom is seen best. Expected error near an edge, from this range: about 0.06 of the bottom contrast.
- Not covered: the lit side of a ship, up to 17 % darker within 0.5 m of the hull (coastal), and light that a hull or a bank reflects into the water.
- Outside the validity: a shore closer than one depth, a steep harbour wall, an underwater object with sides. The run says so when the bottom is steeper than 30° in more than 1 % of the water.

## 2. The surface

**Every camera hit on water writes both parts**, reflected and from below, never one picked at random: reflection is 2 % at nadir, but nearly the only signal beyond 950 nm.

- **Reflection:** Fresnel by the 24 angle nodes of ADR-0004, with `n(λ), k(λ)` of water. The ray goes on to the sky or to an object. Air to water has no total reflection; the underside has, beyond 48.3°, inside the solver.
- **Refraction** follows one index, 1.34, for all wavelengths, so that one path serves all. Radiances use the true `n(λ)`. **Measured** with 1.350 at 400 nm to 1.324 at 900 nm: at 10 m depth the bottom point moves by −0.03 to +0.06 m at 30° view, and by −0.06 to +0.11 m at 45°. The run warns when this exceeds half a pixel. Alternative: a path for each wavelength group; rejected for the noise it brings.
- **The n² law:** `L_w = (1 − F)·L_u / n²`. Downwards, irradiance is scaled by `1 − F`. Both are inside the tables, so no other code may apply them again. For a tilted facet only the ratio of `1 − F` is applied.
- **Slope variance** (Cox and Munk 1954, as given by the Ocean Optics Web Book; `U` at 12.5 m height, m s⁻¹): along the wind `0.00316 U` (± 0.004), across `0.003 + 0.00192 U` (± 0.002). These hold for all waves together, for the open sea. For calm water both are 0. Wind at 10 m is converted, and the run records it.
- **Resolved waves:** the spectrum of Elfouhaily et al. (1997) as a sum of waves with random phases from the seed, evaluated at the hit point. No tile that repeats, no mesh. Swell is one more wave train. **Unresolved:** a Gaussian slope drawn for each sample, with the Cox and Munk variance **minus** what the resolved waves hold. If the resolved part alone is larger, it is scaled down and the run says so. GGX is not used: its tails are far too long for the sea.
- **Slope field, not a displaced mesh.** A point is weighted by how much of it the viewer sees, `(o·m)/(m_z·o_z)`. Mean Fresnel reflectance (**Measured**, one-dimensional sea):

| Wind, view zenith | True shape | Slope field, weighted | Not weighted | Flat sea |
|---|---|---|---|---|
| 10 m s⁻¹, 60° | 0.0673 | 0.0673 | 0.0844 | 0.0610 |
| 15 m s⁻¹, 60° | 0.0686 | 0.0687 | 0.0973 | 0.0610 |
| 15 m s⁻¹, 75° | 0.1519 | 0.1590 | 0.3326 | 0.2146 |

  Valid to 60° view zenith; a warning to 75°, where waves hide each other (8 % hidden); refused beyond.
- **Sun glint:** the density of the slope that mirrors the sun, as for rough glass; the sun's disc as in ADR-0004. After a diffuse bounce the slope variance is at least that of `alpha` 0.1 (no stray bright pixels). The limit on `K_dir` in the adjacency mean applies to scenes with water too.
- **Whitecaps:** cover `2.95e-6 U^3.52`, reflectance 0.22, less in the near infrared (NASA's use of Monahan and O'Muircheartaigh 1980 and Koepke 1984, **Summary**). They are a surface material, like scum.
- **Focusing on shallow bottoms:** a map of sunlight on the bottom, made once before the trace by sending rays down through the resolved waves. It has mean 1 and no wavelength. Unresolved waves and the sun's disc blur it. Rejected: finding the focused sun backwards from the bottom, which gives rare bright samples. **Measured**, one sine wave: light is focused at depth `n/((n−1)·a·k²)`, 3.1 m for a 0.5 m wave of slope 0.1, where the peak is 8 times the mean; at a quarter of that depth it is 1.3 times.

Not covered: polarisation (sky glint near 53° can be wrong by tens of per cent, as for glass), breaking waves, wakes, and rough-surface effects on the underside, which the solver treats as flat (error not measured; WP-8.4 measures it).

## 3. The water

Absorption, scattering and phase function add up over the constituents. Each constituent is a small function with a validity range; outside it the document is refused or the run warns.

| Constituent | Absorption | Scattering | Valid |
|---|---|---|---|
| Pure water | tables of section 8 | `0.00193·(550/λ)^4.32` m⁻¹, 1.3 times that for sea water (Morel 1974, **Memory**); Zhang et al. (2009) to replace it, within 2 % of measurements (**Summary**) | 0–30 °C; a temperature term later |
| Minerals, g m⁻³ | `0.041·exp(−0.0123(λ−443))` m² g⁻¹ | 0.5 m² g⁻¹ at 550 nm, weak slope | slope: Babin et al. (2003), 0.0123 ± 0.0013 nm⁻¹ (**Summary**); 0.041 and 0.5 are **Memory**. Warn above 100 g m⁻³, refuse above 1000 |
| Chlorophyll-a, mg m⁻³ | `A(λ)·C^E(λ)`, Bricaud et al. (1995) | `0.3·C^0.62·(550/λ)` (**Memory**) | fitted for 0.02 to 25 mg m⁻³ (**Summary**). Above that: absorption per mg of measured cultures |
| Phycocyanin, mg m⁻³ | peak near 620 nm, 0.007 m² mg⁻¹ (Simis et al. 2005) | with the algae | varies with season and is overestimated at low content (**Summary**); warn below 10 mg m⁻³ |
| Dissolved organic matter | `a(440)·exp(−S(λ−440))`, `S` = 0.0176 ± 0.0020 nm⁻¹ (Babin et al. 2003, **Summary**) | none | `S` from 0.010 to 0.025 |

- **Phase functions:** molecules `1 + 0.835 cos²θ`; particles Fournier and Forand, chosen by their backscattering fraction: 0.018 by default, near Petzold's average. The user may set 0.005 to 0.05.
- **Layers in depth:** up to 8 level layers, each with its own content. The solver adds them and needs a depth chain for each, so cost grows with the number. The first version has one layer.
- **Beyond about 920 nm** absorption stays above 11 m⁻¹ (Segelstein). Only the surface, foam, scum, very turbid water and the last decimetres of a shore are seen there.
- **Surface scum** is a material on the water, with a noise layer of ADR-0002 for patches and streaks. It is not part of the column: its cells float in air and reflect like leaves in the near infrared.
- **Left out, and said in the run's notes:** Raman scattering, which matters in clear water beyond about 500 nm (**Memory**), and fluorescence of chlorophyll (685 nm) and phycocyanin (about 650 nm). They move light between wavelengths, which a history cannot do; both can later be added to the column tables. Until then the 685 nm line height is wrong.

## 4. Bottom and depth

- **Level.** The water surface is level at `level_m + tide_m`, in the scene's height frame (ADR-0003). In a flat scene that is z = 0: ships stand on z = 0 as objects do today, and the bottom lies below.
- **Depth:** `constant`, `slope` (depth at a point, slope and direction) or `grid`, a GeoTIFF read like a DEM with the same checks. `positive: up | down` is required for grids: charts give depths, DEMs give heights.
- **Datum.** Charts use low water, DEMs a geoid or NAVD88; the difference may be metres. If the names differ, `datum_offset_m` is **required**. It is never guessed, and no tide model is included.
- **Shoreline:** where the ground meets the water level, found for each sample, so a pixel can be part land. With a land DEM and a separate depth grid, depth is taken inside the water outline. A step above 0.5 m along the outline is reported. Copernicus GLO-30 has flattened water and no depths: a scene with only that DEM must state a depth.
- **Benthic cover** is the layered surface of the bottom. Cover fractions, patches and edges come from ADR-0002. A dry bottom next to the water has the same material; wet darkening is not modelled (a known gap of ADR-0002).
- Bottoms are Lambertian. Seagrass blades and coral shapes are not geometry in this phase.

## 5. Scene format

One new optional field of the scene, marked `Added(NEW_FIELD, neutral=None)`, so existing documents and hashes do not change. Most users write four lines:

```yaml
water:
  preset: clear_coast
  bottom: {depth: 4}            # metres; short for {type: constant, depth_m: 4}
  waves: {wind_m_s: 5}
```

Everything can be stated:

```yaml
water:
  preset: bloom_lake            # clear_coast, clear_lake, coastal, turbid_river, bloom_lake
  outline: {areas: [...]}       # as the mask inside_areas; without it: everywhere
  level_m: 0
  tide_m: 0
  bottom:
    depth: {type: grid, path: bay.tif, sha256: ..., positive: down, datum: LAT, datum_offset_m: -1.9}
    material: sand              # any material or layered surface; default: the ground's
  waves: {wind_m_s: 5, wind_from_deg: 270, fetch_km: 20, swell: [{height_m: 0.5, period_s: 9, from_deg: 250}]}
  content: {chlorophyll_mg_m3: 60, phycocyanin_mg_m3: 80, minerals_g_m3: 8, dissolved_440_per_m: 1.0}
  scum: {cover: 0.1, patch_m: 3}
```

- **A preset only fills fields that are absent.** The resolved values go into the run's provenance, so a later change of a preset cannot hide. `orss` can write the full document out for editing.
- Presets are the author's choice until WP-8.5 finds cited typical values.
- Rejected: water as a material (it needs a depth, a level and an outline); water as a third kind of ground (no shoreline with terrain); one `turbidity` number in NTU (it depends on the instrument and the particles).
- First version: one water body, whose outline may have several parts.

## 6. Truth layers and labels

Averages are over the samples of a pixel that hit water; NaN where none does. Radiances are band averages without noise.

| Layer | Definition |
|---|---|
| `water_fraction` | Share of the pixel's samples whose first hit is water, scum and foam included |
| `water_depth` | Vertical distance, m, from the still water level to the bottom **where the refracted ray meets it**, before any displacement by scattering |
| `bottom_x`, `bottom_y` | Mean position of those points, scene metres. Not where a straight ray would land: at 30° view and 10 m depth the two are 1.75 m apart |
| `bottom_abundance` | Share of each bottom material at those points; adds up to 1 |
| `chlorophyll`, `phycocyanin`, `minerals`, `dissolved_440` | Mean over depth, in the units of the document |
| `glint_radiance` | Sunlight mirrored once by the water straight into the view, at the surface |
| `sky_reflection_radiance` | All other light reflected by the water, objects' mirror images included, at the surface |
| `water_leaving_radiance` | Light that came up through the surface, at the surface. The pixel's three parts and its light from land, foam and scum add up to its surface-leaving radiance |
| `bottom_share` | At the sensor: direct transmittance times the light that touched the bottom at least once, divided by the total noise-free radiance |

- **No second trace.** A history shows its part by its symbols: one with a `B` symbol touched the bottom, one with a `P` symbol did not, one with only a Fresnel symbol in the sun channel is glint. The parts are expansions of a subset.
- `bottom_share` below the noise does not say that depth is lost: what matters is its change with depth. The run therefore also reports the **depth limit**: the largest depth at which some band differs from endless depth by three times the noise of the sensor.
- `class_mask` is `water`; `height` is the water level; `ground_elevation` is the bottom. `surface_reflectance` has no meaning for water and is NaN there, with a note. `shadow_fraction` is for the surface.

## 7. Rust

**Everything here is built in Python first** (ADR-0006). The solver stays there: it is matrix algebra, runs once and is cached. A scene with water uses the Python tracer until these parts are ported, in this order, after WP-1.16d3:

1. Two records for one hit, and the sum of records by pixel and node before `Histories`.
2. The refracted ray to a flat, sloping or gridded bottom (the terrain code of d3).
3. Wave slopes and the visible-slope weight; then glint, which shares its code with glass.
4. Focus map, displacement table, shadow test at depth nodes.

The paused layer port is not needed: bottom materials come back from Python as in d2. **To keep in d1 to d3:** signed weights (already promised), more than one record for a hit, and the hit point at every vertex.

## 8. Data, for the owner's approval

No dataset has been saved. D1 was read online to check a few values; of the others only the descriptions were read. Licences are those shown by the DOI registry or the repository on 2026-12-23.

| | Table | Licence | Size | Address | Ship with ORSS? |
|---|---|---|---|---|---|
| D1 | Water `n`, `k`, whole range (Segelstein 1981) | CC0 | 57 kB | refractiveindex.info database, `main/H2O/nk/Segelstein.yml` | yes. **Not for absorption below 700 nm**: it gives 0.038 m⁻¹ at 420 nm, Pope and Fry (1997) 0.0044 at 418 nm |
| D2 | HydroLight results and inputs, 3320 waters, 350–750 nm (Loisel et al.) | CC0 | 1 to 3 of its 9 files of 18.3 MB; 6.7 GB in all | doi:10.6076/D1630T | the pure sea-water spectrum, if the files hold it apart (not checked); the rest for validation |
| D3 | Absorption of 22 algae species (Clementson and Wojtasiewicz 2019) | CC BY 4.0 | not found | doi:10.1016/j.dib.2019.104020 | yes. Whether cyanobacteria are among them was not confirmed |
| D4 | Measured water properties with reflectance (Casey et al. 2019) | CC BY 4.0 | 628 records | doi:10.1594/PANGAEA.902230 | validation |
| D5 | Bottoms: seagrass, algae, sand, **mud, cyanobacteria**, Moreton Bay, 400–1050 nm | CC BY 3.0 | 445 kB | doi:10.1594/PANGAEA.864310 | yes |
| D6 | Bottoms: **corals** and others, Aitutaki and Fiji | CC BY 3.0 | 3.8 and 9.8 MB | doi:10.1594/PANGAEA.872505, 872506 | yes, a selection |
| D7 | Baltic water plants and substrates, 350–900 nm; Hawaiian macroalgae | CC BY 4.0 | 13 241 values; 4.0 MB | doi:10.1594/PANGAEA.971518; doi:10.5281/zenodo.10826300 | yes, a selection |
| D8 | GLORIA: 7572 measured water spectra with chlorophyll, particles, dissolved matter, 350–900 nm | CC BY 4.0 | 56 MB | doi:10.1594/PANGAEA.948492 | validation |

**No openly licensed table found for:**

- pure-water absorption from 400 to 700 nm as a file of its own. Pope and Fry's is under the publisher's terms. If D2 does not hold it, we ask the owner whether to type the published values with the citation;
- absorption of phycocyanin by wavelength: a cited peak value and a bell shape are used, marked illustrative;
- reflectance of floating scum to 2500 nm: a vegetation spectrum mixed with water, marked illustrative;
- mineral absorption by particle type beyond the exponential law;
- wet mud beyond 1050 nm. This matters little: water hides the bottom beyond about 950 nm.

Not proposed: cyanobacteria under a microscope (USGS, CC0, doi:10.5066/P9SY4PSK), shapes only; the University of Queensland library of 2026 (2.8 GB, best in content), which has its own terms. Depth grids are the user's own files.

## 9. Validation

**Prototype against published values** (Mobley et al. 1993, mean of several codes, as tabulated in the AOMC documentation). `τ` is optical depth, sun 60°, 0.5 W m⁻² nm⁻¹ on the surface. `Ed` downward irradiance, `Eou` upward scalar irradiance, `Lu` nadir radiance.

| Case | Published `Ed`, `Eou`, `Lu` | Prototype |
|---|---|---|
| Problem 1, albedo 0.9, τ = 1 | 0.366, 0.372, 0.0485 | 0.366, 0.373, 0.0487 |
| τ = 10 | 0.00316, 0.00320, 0.000437 | 0.00314, 0.00315, 0.000418 |
| Problem 6: albedo 0.2, bottom 0.5 at τ = 5; at the bottom | 0.00228, 0.00228, 0.00036 | 0.00230, 0.00230, 0.000367 |

Problem 2 agreed to 8 % or better at albedo 0.9 with Fournier and Forand in place of Petzold's phase function; the test must use Petzold's own.

| Case | Oracle | Tolerance and reason |
|---|---|---|
| Flat surface | Fresnel and Snell, `F(0)` = 0.0211 at n = 1.34; total reflection from 48.3°; energy: reflected + transmitted = 1 | 0.004 absolute (node bound of ADR-0004); 1e-9 for energy |
| Absorbing water over a bottom | `L_w = (1−F₀)(1−F_v)·cosθ₀·E·ρ·exp(−a·d(1/μ₀+1/μ_v)) / (π n²)`, `ρ` small enough that `s·ρ` is a stated term | 0.5 %: interpolation in depth (0.11 % for 90 % of cases) and Fresnel nodes |
| One scattering | closed form of 1.4 at albedo below 0.01 | 2 %, as multiple scattering is 1.5 % there |
| Mobley problems 1, 2, 6 | published means | twice the published spread, at least 1 %: the codes differ among themselves by 0.1 to 11 % at albedo 0.9 |
| Column against our 3-D tracer | independent estimator | \|z\| < 5 and 1.5 % |
| HydroLight, deep water, 3 sun angles | D2 | 5 %, to be tightened once the sky and phase function are matched |
| Glint | Cox and Munk slope density `p` times Fresnel: radiance over the sun's irradiance on a plane facing it, `p·F/(4 cosθ_v cos⁴β)` | 1 %, \|z\| < 5; total slope variance the same at 0.05, 0.5, 5 and 30 m pixels within 2 % |
| Shallow water | Lee et al. (1998, 1999) formula | 10 %. The prototype differs by −3 to +8 %; the formula's own error is given as about 3 % (**Summary**) |
| Shallow water, two streams | Maritorena et al. (1994) `R = R∞ + (A − R∞)·exp(−2KH)` | shape only: correlation in depth above 0.99 |
| Focus | mean light on the bottom equals the flat-surface value; focal depth of a sine wave | 0.5 % and \|z\| < 5; 5 % |

**End to end.** Uniform sand, 1 to 30 m, noise given as water reflectance. **Measured** with the prototype, without air:

| Water | Noise | Depth limit | Ratio method, rms error at 5, 10, 15, 20 m |
|---|---|---|---|
| Clear coast | 0.0002 | 30 m or more | 0.3, 0.2, 0.4, 1.4 m |
| Clear coast | 0.001 | 22 m | 0.4, 0.9, 1.7, 2.8 m |
| Bloom lake | 0.001 | 2 m | 6.7, 5.5, 7.9, 12.2 m |
| Turbid river | 0.001 | 1 m | 7.0, 6.3, 9.0, 13.0 m |

The test (Stumpf et al. 2003 band ratio, and an inversion with Lee's formula, **not** our own column) runs on full simulated images with air, glint and the sensor. It passes if:

- clear coast: rms error below 1.5 m from 2 to 10 m at noise 0.001, calibrated on other pixels (0.9 m without air and glint);
- turbid river: beyond twice the depth limit, retrieved and true depth do not correlate (\|r\| < 0.2);
- the depth at which the error exceeds 2 m lies within a factor of 1.5 of the predicted depth limit;
- with seagrass patches, the ratio method's error is reported, not judged: it assumes one bottom.

## 10. Work packages

About a day each, in order. "Faults": planted errors that the package's tests must catch.

| Package | Content and acceptance | Needs | Faults |
|---|---|---|---|
| **8.1 Column** | Pure water, one mineral and one algae constituent; solver with `P`, `B`, `s` at the depth nodes; Mobley 1 and 6, single scattering and Beer–Lambert pass | D1, D2 | no exact single scattering; `n²` missing; Fresnel left out of the underside |
| **8.2 Flat water in the tracer** | Reflection and column records, refracted ray to a level bottom; Fresnel and absorption cases through the renderer; scenes without water give the same bytes | 8.1 | bottom at the straight ray's place; reflection counted twice; cubic weights not adding up to 1 |
| **8.3 Water in documents and Studio** | `water` with preset, depth and content; old hashes unchanged; a clear bay over sand **seen in the Studio** beside the same at 1, 5 and 15 m; end-to-end test and picture | 8.2 | field without its hash mark; preset overriding a stated value |
| 8.4 Reference tracer | The 3-D tracer in `validation/`, with waves on the underside; agrees with 8.1; measures the error of a flat underside | 8.1 | forward peak cut without reducing scattering |
| 8.5 Constituents | All of section 3, ranges and messages; every **Memory** value replaced by a cited one; presets with sources; comparison with D2, D8 | 8.3, D3, D4, D8 | mg and g confused; slope with the wrong sign |
| 8.6 Truth layers | Section 6; the parts add up to the total within 1e-6 | 8.3 | bottom share at the surface instead of the sensor |
| 8.7 Wind and glint | Slope statistics, glint, whitecaps; glint case; adjacency limit | 8.2 | visible-slope weight missing; along and across the wind swapped; 10 m wind used as 12.5 m |
| 8.8 Waves | Wave spectrum, swell, resolved and unresolved parts; variance independent of pixel size | 8.7 | resolved variance not subtracted |
| 8.9 Depth grids and shore | Slope, grid, datum, tide, outline, shoreline; cosine on the bottom | 8.3 | depth sign; offset ignored; half a cell shift |
| 8.10 Benthic cover | Layered bottoms, spectra from D5 to D7, displacement kernel; edge case against 8.4 within 0.06 of the contrast | 8.4, 8.9 | displacement in the wrong unit; cover read at the surface point |
| 8.11 Shadows in water | Ships and banks; the clear case within 0.03, coastal within 0.15 of 8.4 | 8.4, 8.10 | shadow at the surface point only |
| 8.12 Focus | Focus map, energy and focal depth; seen at 0.05 m pixels | 8.8, 8.9 | map mean not 1 |
| 8.13 Algae, cyanobacteria, scum | Phycocyanin, layers in depth, scum patches; dip at 620 nm appears and grows with content | 8.5 | layers in reverse order |
| 8.14 Studio and guide | Water panel, presets, depth and bottom-share views; limits in plain words: a simulated lake is plausible, not a copy of a real one | 8.6, 8.10 | – |
| 8.15 Validation report | All cases of section 9 in the L1 to L3 report | 8.5, 8.8 | – |
| 8.16 Bathymetry study | The end-to-end test, with figures and stated limits | 8.6, 8.10, 8.15 | depth limit computed with the wrong band's noise |
| 8.17 Rust | Section 7, with the equality proofs of ADR-0006 | 1.16d3, 8.12 | as ADR-0006 |

8.4, 8.6 and 8.7 can run side by side after 8.3. If time is short, 8.11 to 8.13 can follow 8.16.

## Sources

Read on 2026-12-23: [Cox and Munk in the Ocean Optics Web Book](https://oceanopticsbook.info/view/surfaces/cox-munk-sea-surface-slope-statistics); [AOMC comparison with Mobley et al.](https://mgimond.github.io/aomc/input_docs/comparison.html) (values of Appl. Opt. 32, 7484, 1993; the paper itself was not read); [Lee's formula, restated](https://ar5iv.labs.arxiv.org/html/2002.02298) (Appl. Opt. 37, 6329, 1998; 38, 3831, 1999). Abstracts or summaries only: [NASA whitecaps](https://oceancolor.gsfc.nasa.gov/data/reprocessing/r2009/whitecap); Stumpf et al. and Mobley and Sundman, Limnol. Oceanogr. 48, 547 and 329 (2003; the latter: errors below 10 % for level-bottom models up to 20° slope); Maritorena et al., ibid. 39, 1689 (1994); Simis et al., ibid. 50, 237 (2005); Babin et al., doi:10.1029/2001JC000882; Bricaud et al., J. Geophys. Res. (1995); Zhang et al., Opt. Express 17, 5698 (2009); Elfouhaily et al., J. Geophys. Res. 102, 15781 (1997). Data: the DOI records of section 8.
