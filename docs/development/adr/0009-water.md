# ADR-0009: Water and bathymetry, 400 to 2500 nm

| | |
|---|---|
| Status | Proposed, 2026-12-23, revised the same day after a scientific review. Partly built: flat clear water that only absorbs, over level zones, in the tracer (WP-8.2) and in scene documents (WP-8.3a, [what it does](../../guides/water.md)), dry insides of floating hulls (WP-8.9c, [how](../../science/physics/water.md#floating-hulls-wp-89c)), walls and sloping bottoms (WP-8.9a; its light on walls and under the sky in [water.md](../../science/physics/water.md#walls-and-sloping-bottoms-wp-89a)); the rest is design |
| Affects | tracer, path histories, materials, scene documents, terrain, run service, truth layers, Studio, Rust core |
| Read against | `c4c0a31f` |
| Marks | **Measured**: a throwaway experiment for this record or its review. **Illustrative**: a plausible value without a source we have read. **Summary**: seen only in an abstract, a search summary or by the reviewer |
| Details | Equations and constants: [water.md](../../science/physics/water.md) |

## Decision in short

1. **One trace still serves every wavelength.** The tracer handles the surface, the bent ray and the bottom. What happens inside the water comes from a **precomputed column**: spectra tabulated at depth and direction nodes, used in path histories like the angle nodes of ADR-0004.
2. A separate three-dimensional tracer of light in water makes the table of sideways spread and checks the column. It never makes images.
3. Waves larger than about two pixels are a slope field evaluated at the hit point; smaller ones are a random slope for each sample. Together they always have the slope variance of Cox and Munk.
4. Water is one optional block, `water`, in the scene document. The bottom uses the layers of ADR-0002.
5. Python first. Rust gets water after WP-1.16d3.
6. Nearly all data needed exists under CC0 or CC BY. No dataset was saved; section 8 asks for approval.

## 1. The light path

Along a path in water the weight is `exp(−c(λ)·L)` times one factor `b(λ)·p(angle, λ)` for each scattering. The length `L` is continuous and nearly every path scatters a different way. No two paths share a history.

### 1.1 What was compared

Test waters, with stand-in optical properties: **clear coast** (chlorophyll 0.5 mg m⁻³, minerals 0.3 g m⁻³, 5 m deep), **turbid river** (5, 30, 2 m) and **bloom lake** (60, 8, phycocyanin 60 mg m⁻³, 2 m). Sun at 30°, nadir view, flat surface, 400 to 900 nm. All numbers **Measured**.

| Method | Noise at 64 samples, clear, 450–650 nm | Turbid and bloom, 450–900 nm | Clear, 750–900 nm | Bias |
|---|---|---|---|---|
| A. Path reweighting as first tried | 19 to 48 % | 33 to 101 % | 58 to 89 % | none found |
| A′. The same, tuned: bottom term in closed form, forced first scattering, forward cone of 25° cut | **3 to 4 %** | 13 to 32 % | 38 to 64 % | up to +4 % clear, −12 % turbid, from the cut |
| B. Wavelength groups | not run; at best the noise of A′ at its own wavelength: 3 % | 9 to 17 % | 8 % | as A′ |
| **C. Precomputed column** | **none from the water** on a flat surface | none | none | 1.3 and 1.4 |

**The fair comparison is A′.** In clear water and visible light it needs only 700 to 1000 samples for 1 %, so path tracing is not hopeless there. We reject it for images for three other reasons: turbid water still needs 11 600 to 66 000 samples; the noise beyond 700 nm is far larger, which a band ratio would show as false colour; and its histories grow with every sample (1.2). B repeats the trace for each group and brings back the band-to-band jitter that ADR-0001 rejects. A′ is the estimator of the reference tracer (WP-8.4a), with a cone of 10° or less, where the bias is below 5 %.

### 1.2 Cost in path histories

**Measured** with the present `Histories` class: 11 channels, 421 wavelengths, 64 samples, a busy Apple M2, scaled to 128 × 128 pixels.

| | Pairs a pixel | Distinct histories | Memory | Expansion |
|---|---|---|---|---|
| Column, flat sea, sloping bottom, two bottom materials | 171 | 488 | 314 MB | 3.6 s |
| Column, the same with waves at 5 m s⁻¹ | 342 | 1322 | 628 MB | 5.4 s |
| Reweighting, only 8 events a path (17 are typical) | 510 | 108 000 in 48 × 48 pixels, and growing | 973 MB | 15.6 s |

The column's number is bounded by the nodes a pixel sees. Records are summed by pixel and node before they reach `Histories`, as in `split.py`.

### 1.3 Decision: the column

A plane-parallel solver gives the upward radiance **just below the surface**, `L`, for each direction in the water. For a Lambertian bottom of reflectance `ρ` at depth `d` this form is exact (it agreed with the solver to rounding, and the reviewer's Monte Carlo confirmed it bounce by bounce):

`L(d) = P(d) + B(d) · ρ / (1 − s(d)·ρ)` and, above the surface, `L_w = (1 − F) · L / n²`

`P`: light that never touched the bottom. `B`: light down to the bottom and back up. `s`: light that the water and the underside of the surface return to the bottom, up to 0.47 in the test waters.

- **Why below the surface.** Seen through a tilted facet, light can arrive from beyond 48.3° in the water, where a level surface lets nothing out. A table of leaving radiance has no value there. **Measured**: 0.6, 5 and 11 % of the transmitted light at 60° view and wind 5, 10 and 15 m s⁻¹.
- **Direction** is stored as `n·sin θ` in two components, along and across the sun's plane. This has no seam at nadir and, above water, equals the sine of the view angle. Node spacing is 0.1 (WP-8.1b): 29 nodes along and 15 across for the path light under the sun, which alone depends on azimuth; 15 nodes of its length for the rest.
- **The transmission needs no symbol of its own.** `(1 − F(θ, λ))/n²` is its nadir spectrum, kept in the table, times a weight taken at `n` = 1.34. **Measured** error for `n` from 1.324 to 1.350: 0.15 % at 60°, 0.5 % at 75°. A second symbol with two angle nodes would double the records.
- **Bounces.** `ρ/(1 − sρ)` is a row of its own for each depth node and bottom spectrum, so a history holds the symbol of `B` and that one. (The design first expanded it about the mean bottom; the review found that the mean depended on the camera's frame.)
- **`B` has two parts, by the direction in which light reaches the bottom:** `B_z` for a level bottom and `B_x` for one tilted towards the sun; see 1.4.

**Depth nodes:** 59 from 0.49 mm to 325 m, a factor 2^(1/3) apart, plus zero depth. Interpolation is cubic in the logarithm of depth over 4 nodes. Its weights do not depend on wavelength; some are negative, which histories already accept. Below the first node it is linear to the dry bottom. A deeper bottom is not there, and the run says so.

**Measured** with the first design's nodes (0.05 to 40 m): 90 % of the errors are below 0.11 %, the worst is 0.00004 in reflectance. Linear interpolation gives 2.0 % and 0.0010; 21 nodes give 0.45 % and 0.00018; 40 nodes 0.03 % and 0.00004. The errors with the present nodes are in [water.md](../../science/physics/water.md).

**Sources:** the sun at the scene's zenith angle, and uniform sky. The part of the sky that is brighter around the sun uses the sun's table. Each part enters with the irradiance it sends into the water, a weight without wavelength. **Measured** with a clear-sky model, sun at 60°, two waters, 450 and 650 nm, 0° and 40° view, error of the sky's part: one uniform table −19 to +12 %; three bands of elevation −15 to +13 %; six bands −14 to +15 %; **the glow as sunlight and the rest uniform −2 to +2 %**. Bands of elevation do not help because the error lies in azimuth. The rule that separates the glow in our tabulated skies was not fixed in WP-8.1b and is open.

**Solver.** Adding and doubling with a Fresnel surface on top, own code in NumPy, about 200 lines. `PythonicDISORT`, which we already use, has no change of refractive index. The depth factor 2^(1/3) needs only three doubling chains for all depths. **Measured**: about 0.5 s a wavelength with 32 streams and 8 azimuth terms on one thread. At 5 nm to 1000 nm that is about a minute, less on several threads. Tables are cached like today's.

**The solver must replace its own single scattering by the exact one** (the method of Nakajima and Tanaka 1988; paper not read). Cutting the forward peak spoils the backward direction, where a sensor looks. **Measured** near 900 nm (absorption 6.9 m⁻¹): without the correction 0.45, 1.18 and 1.72 × 10⁻⁵ with 16, 32 and 64 streams; with it 1.926 × 10⁻⁵ with all three. The closed form for one scattering is 1.898 × 10⁻⁵, and more scatterings add the rest. The independent Monte Carlo found this fault; with the correction the two agree (\|z\| ≤ 2.4, 0.2 to 1.5 %).

### 1.4 Where the column stops being valid

It assumes level layers without end. These additions need no further solver runs:

- **Tilted bottom.** The refracted ray is traced to the real bottom. Light on a bottom with normal `m` is `m_z·B_z + m_x·B_x`, exact for all light that comes from above the tilted plane. Splitting `B` into unscattered and scattered light and tilting only the first does **not** work: in the clear water 80 % of the light on the bottom has been scattered, yet still comes from the sun's side.

| Clear water 5 m, error (**Measured**, standard error 1 %) | Column alone | Cosine on unscattered light only | Cosine on all light | **`B_z` and `B_x`** |
|---|---|---|---|---|
| Sun 30°, slope 20° / 30° away from the sun | +22 / +45 % | +17 / +35 % | −1 / −1 % | **−1 / −1 %** |
| Sun 60°, slope 20° / 30° | +46 / +91 % | +39 / +76 % | −1 / −6 % | **0 / −5 %** |

  In coastal water (2 and 5 m) the last column stays within 2.4 % up to 20° and 7 % at 30°.
- **Upright walls, and surfaces that are not level (as built, WP-8.9a; reviewed).** `m·B` alone is not enough: the sky's `B_x` is 0, and a wall is also lit by the bed in front of it. Under level water the sky fills a cone of 48° only, so a wall gets `w` = 0.19 of what a level bed gets from above, not the half it would get in air. The rule built, `ρ` the surface's own reflectance, `ρb` that of the bed in front, `d` the surface's depth, `D` the bed's:
  - sky, on a wall: `[w·B_z(d) / (1 − s(d)·ρb) + (1 − w)·(q(D)·ρb·B_z(D) / (1 − s(D)·ρb) + P(D) − P(d))]·ρ`
  - sun, on a wall: `m_x·B_x(d)·ρ / (1 − s(d)·ρb)`, nothing where the sun in the water is behind the wall, plus `(1 − w)·q(D)·ρb·g·B_z(D)·ρ / (1 − s(D)·ρb)`
  - on a slope: sun `(m_z·B_z + m_x·B_x)(d)·ρ / (1 − s(d)·ρ)`; sky `[m_z + (1 − m_z)(q(d)·ρ)^8]·B_z(d)·ρ / (1 − s(d)·ρ)`
  - `d`, `D`: depth of the point and of the bed in front. `q = min(s(d)/s(0), 1)`: what the water takes on the way; 1 without absorption. `P`: the path light of the sky, so that `P(D) − P(d)` is what the water between the point and the floor sends it; 0 without scattering. `g`: the share of the floor the wall sees that the sun reaches, `h / √(h² + L²)` for `h` the height above the floor and `L` the wall's own shadow on it, times the sun test at one place `√(h² + L²)` in front. `ρb` is read at that place: of a bed of two materials the one there counts.
  - The bed's part takes `B_z` at the **bed's** depth, because that light has gone down to the bed; at the wall's depth a shaded wall in red light was up to nine times too bright, and an overcast one three times. The path light term is what keeps a white box of water that scatters at 1.
  - The power 8 has no physics in it: it makes a slope `m_z·B_z` but where a white bed in water that takes nothing must give all of `B_z`.

  **Measured** against `validation/reference_wall.py` (three wavelengths; wall and bed 0.1 to 0.8, sun 0° to 75°, wall facing to turned away; 286 cases with walls to 5 m, 357 to 20 m), mean / 9 in 10 within / most too bright / most too dark, in %:

  | Light on a wall | walls to 5 m | walls to 20 m |
  |---|---|---|
  | sky (so also an overcast day) | 11 / 25 / +30 / −46 | 11 / 25 / +34 / −79 |
  | sun | 19 / 52 / +111 / −100 | 21 / 58 / +111 / −100 |
  | both, clear sky | 15 / 36 / +38 / −73 | 15 / 36 / +69 / −97 |

  The darkest are a turned or unlit wall, and light so deep that next to none is left. A second wall 1 to 6 m opposite (2 m deep, 9 cases): sky −16 to +51 %, sun −97 to +77 %, both −64 to +67 %. A slope, straight down, by the bed's reflectance: at 20° within 5 % over 0.4, 7 % over 0.6 and 11 % over 0.8 (clear water, 3 m); at 30° 8 % over 0.4 and 16 % over 0.7; at 45° 22 % over 0.7 and 31 % over 0.9. The agreement of `reference_wall.py` with the reviewer's own walk is weak evidence, both being built alike; independent of them are the white furnace and the closed form without scattering. **Left out:** walls hiding the sky from the bed and the bed from walls; light mirrored or scattered sideways off walls; other walls' bed; the bed's light is one place's.
- **Sideways spread.** Light that scattered on its way up is seen from a displaced bottom point, drawn from a table that WP-8.4a makes. It depends on scattering depth **and on the view direction**. **Measured**, coastal, 0.2 depths from an edge: 0.27 of the bottom light comes from the other side at nadir; at 60° view it is 0.53 towards the viewer and 0.13 away from them.
- **Shadows.** The sun is tested at the depth nodes along the refracted view ray, not only at the surface. **Measured**, beyond the shadow edge of a 2 m quay wall: mean error 9 to 14 % instead of 27 to 86 %, at worst −38 % close to the edge.
- **Walls, ships and trees.** One ray a water hit goes up into the half-space, chosen by the light it could send into the water. It only corrects the open-sky table: minus the sky it finds hidden, plus the light of the object it hits. On open water it changes nothing and adds no noise.

| Case | Error that remains (**Measured**) |
|---|---|
| Edge between sand and seagrass | about 0.06 of the contrast, as one spread table serves all wavelengths (clear water, 0.2 depths, nadir: 0.10 of the bottom light at 450 nm comes from the other side, 0.05 at 650 nm) |
| Shadow of a 10 m wide ship, 5 m deep | clear 0.01, coastal 0.12, turbid 0.06 of the open-water signal |
| Within the shadow of a 2 m quay wall | mean 24 % coastal, 19 % harbour, 12 % turbid; at worst −42 % |
| Sunny side of a wall or ship | up to 23 % within 1 m, up to 9 % beyond |

**The upward ray is right, but not a cure.** In the wall's shadow it lowers the mean error from 44 to 12 % in turbid water and from 28 to 19 % in a harbour, but raises it from 16 to 24 % in coastal water. Without it, too much sky happened to stand in for sunlight that scatters into the shadow from the side, which the column lacks. Shadows and shores stay approximate; this is an accepted, documented limit. Outside the validity: a shore closer than one depth, and underwater objects with sides.

## 2. The surface

**Every camera hit on water writes both parts**, reflected and from below: reflection is 2 % at nadir, but nearly the only signal beyond 950 nm. After a bounce on land or a hull, a path that meets water takes one node and one part at random, with the matching weight.

- **Reflection:** Fresnel by the 24 angle nodes of ADR-0004, with `n(λ), k(λ)` of water. The ray goes on to the sky or to an object. **A ray mirrored below the horizon** (**Measured**: 3, 12 and 19 % of the reflection at 60° view for 5, 10 and 15 m s⁻¹) meets the water a second time and writes both parts there; after a second such hit it is turned upwards. Air to water has no total reflection; the underside has, beyond 48.3°, inside the solver.
- **Refraction** follows one index, 1.34, for all wavelengths, so that one path serves all. Radiances use the true `n(λ)`. **Measured** with 1.350 at 400 nm to 1.324 at 900 nm: at 10 m depth the bottom point moves by −0.03 to +0.06 m at 30° view, and by −0.06 to +0.11 m at 45°. The run warns when this exceeds half a pixel. Alternative: a path for each wavelength group; rejected for the noise it brings.
- **The n² law** and the transmission downwards are inside the table, so no other code may apply them again. The facet's own `1 − F` is the weight of 1.3.
- **Slope variance** (Cox and Munk 1954, as given by the Ocean Optics Web Book; `U` at 12.5 m height, m s⁻¹): along the wind `0.00316 U` (± 0.004), across `0.003 + 0.00192 U` (± 0.002). These hold for all waves together, for the open sea. For calm water both are 0. Wind at 10 m is converted, and the run records it.
- **Resolved waves:** the spectrum of Elfouhaily et al. (1997) as a sum of waves with random phases from the seed, evaluated at the hit point. No tile that repeats, no mesh. Swell is one more wave train. **Unresolved:** a Gaussian slope drawn for each sample, with the Cox and Munk variance **minus** what the resolved waves hold. If the resolved part alone is larger, it is scaled down and the run says so. GGX is not used: its tails are far too long for the sea.
- **Slope field, not a displaced mesh.** A point is weighted by how much of it the viewer sees, `(o·m)/(m_z·o_z)`. Mean Fresnel reflectance at 15 m s⁻¹ (**Measured**, one-dimensional sea): true shape 0.0686 at 60° view and 0.1519 at 75°; slope field 0.0687 and 0.1590; without the weight 0.0973 and 0.3326. At 75° waves hide 8 % of each other, which this leaves out.
- **Sun glint:** the density of the slope that mirrors the sun, as for rough glass; the sun's disc as in ADR-0004. After a diffuse bounce the slope variance is at least that of `alpha` 0.1 (no stray bright pixels). The limit on `K_dir` in the adjacency mean applies to scenes with water too.
- **Whitecaps:** cover from the wind (Monahan and O'Muircheartaigh 1980), reflectance 0.22 (Koepke 1984), less in the near infrared. NASA's use of them adds a factor of 0.4 (**Summary**); the user may set it, default 1. They are a surface material, like scum.
- **Focusing on shallow bottoms:** a map of sunlight on the bottom, made once before the trace by sending rays down through the resolved waves. It has mean 1 and no wavelength, and applies to all sunlight on the bottom, blurred by the sideways spread. Unresolved waves and the sun's disc blur it. Rejected: finding the focused sun backwards from the bottom, which gives rare bright samples. **Measured**, one sine wave: light is focused at depth `n/((n−1)·a·k²)`, 3.1 m for a 0.5 m wave of slope 0.1, where the peak is 8 times the mean; at a quarter of that depth it is 1.3 times.

Not covered: polarisation (sky glint near 53° can be wrong by tens of per cent, as for glass), breaking waves, wakes, and rough-surface effects on the underside, which the solver treats as flat (error not measured; WP-8.4b measures it).

### Scenes that warn or are refused

| Situation | Warn | Refuse | Reason |
|---|---|---|---|
| View zenith on water, with waves | above 60° | above 75° | hidden waves; 5 % error in reflection at 75° |
| Sun zenith, with waves | above 70° | – | waves shade each other; not modelled |
| Bottom slope, over 1 % of the water | above 20° | – | 1.4; errors to 7 % at 30°, not tested beyond |
| Water within one depth of a shore, wall or hull | always, with the share of pixels | – | 1.4 |
| Pixel smaller than the spread of refraction | above half a pixel | – | one index for the direction |
| Chlorophyll above 25 mg m⁻³; minerals above 100 g m⁻³ | yes | minerals above 1000 | outside the fits |
| Depth above 325 m | yes | – | treated as endless |
| Depth, level or datum missing or contradictory | – | yes | never guessed |
| A band at 640–700 nm with chlorophyll present | yes | – | no fluorescence |

## 3. The water

Absorption, scattering and phase function add up over the constituents. Formulas, constants, sources and ranges are in [water.md](../../science/physics/water.md#constants); each value there is cited or marked illustrative.

| Constituent | Setting | Absorbs | Scatters |
|---|---|---|---|
| Pure water | `salinity: fresh` or `sea` | tables of section 8 | fresh 0.00148 m⁻¹, sea 0.00193 m⁻¹ at 550 nm (Morel 1974); sea water already holds the salt |
| Minerals | g m⁻³ | exponential, strongest in the blue | 0.5 m² g⁻¹ at 555 nm |
| Algae | chlorophyll-a, mg m⁻³ | `A(λ)·C^E(λ)` (Bricaud et al. 1998) | `0.416·C^0.766` at 550 nm (Morel et al. 2002) |
| **Cyanobacteria with gas vacuoles** | phycocyanin and their own chlorophyll-a, mg m⁻³ | both pigments; phycocyanin 0.007 m² mg⁻¹ at 625 nm (Yacobi et al. 2015) | **backward scattering 0.0039 to 0.0072 m² mg⁻¹ at 510 nm** (Matthews and Bernard 2013) |
| Dissolved organic matter | absorption at 440 nm, m⁻¹ | exponential, slope 0.0176 nm⁻¹ | no |

- **Why cyanobacteria are separate:** gas vacuoles scatter light strongly backwards. The first draft gave 0.074 m⁻¹ of backscattering at 60 mg m⁻³ of chlorophyll; the published range gives 0.23 to 0.43 m⁻¹. Blooms would have been 3 to 6 times too dark where scattering rules the signal.
- **Turbidity in familiar terms.** The run reports the **Secchi depth** and **`Kd(490)`**, the rate at which light fades with depth at 490 nm. `Kd` comes from the column itself; the Secchi formula is Lee et al. (2015). A user may give `secchi_m` instead of minerals, and the run solves for the minerals and shows them. Setting both is refused.
- **Phase functions:** molecules `1 + 0.925 cos²θ` with Zhang et al. (2009), whose depolarisation of 0.039 goes with it, or `1 + 0.835 cos²θ` with Morel; never mixed. Particles: Fournier and Forand, chosen by the backscattering fraction, 0.018 for minerals (near Petzold's average), settable from 0.002 to 0.05.
- **Layers in depth:** up to 8 level layers, each with its own content. The solver adds them and needs a depth chain for each, so cost grows with the number. The first version has one layer; several layers come last.
- **Beyond about 920 nm** absorption stays above 11 m⁻¹ (Segelstein). Only the surface, foam, scum, very turbid water and the last decimetres of a shore are seen there.
- **Surface scum** is a material on the water, with a noise layer of ADR-0002 for patches and streaks. It is not part of the column: its cells float in air and reflect like leaves in the near infrared.
- **Left out, and said in the run's notes:** Raman scattering, which matters in clear water beyond about 500 nm, and fluorescence of chlorophyll (685 nm) and phycocyanin (about 650 nm). They move light between wavelengths, which a history cannot do; both can later be added to the column tables. Until then the 685 nm line height is wrong.

## 4. Bottom and depth

- **Level.** The water surface is level at `level_m + tide_m`, in the scene's height frame (ADR-0003). In a flat scene that is z = 0: ships stand on z = 0 as objects do today, and the bottom lies below.
- **Depth:** `constant`, `slope` (depth at a point, slope and direction) or `grid`, a GeoTIFF read like a DEM with the same checks. `positive: up | down` is required for grids: charts give depths, DEMs give heights.
- **Datum.** Charts use low water, DEMs a geoid or NAVD88; the difference may be metres. If the names differ, `datum_offset_m` is **required**. It is never guessed, and no tide model is included.
- **Shoreline:** where the ground meets the water level, found for each sample, so a pixel can be part land. With a land DEM and a separate depth grid, depth is taken inside the water outline. A step above 0.5 m along the outline is reported. Copernicus GLO-30 has flattened water and no depths: a scene with only that DEM must state a depth.
- **Benthic cover** is the layered surface of the bottom. Cover fractions, patches and edges come from ADR-0002. A dry bottom next to the water has the same material; wet darkening is not modelled (a known gap of ADR-0002).
- Bottoms are Lambertian; seagrass blades and coral shapes are not geometry in this phase.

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
  salinity: fresh               # or sea
  bottom:
    depth: {type: grid, path: bay.tif, sha256: ..., positive: down, datum: LAT, datum_offset_m: -1.9}
    material: sand              # any material or layered surface; default: the ground's
  waves: {wind_m_s: 5, wind_from_deg: 270, fetch_km: 20, swell: [{height_m: 0.5, period_s: 9, from_deg: 250}]}
  content:                      # secchi_m may stand in for minerals_g_m3
    {chlorophyll_mg_m3: 5, minerals_g_m3: 8, dissolved_440_per_m: 1.0, cyanobacteria: {chlorophyll_mg_m3: 55, phycocyanin_mg_m3: 80}}
  scum: {cover: 0.1, patch_m: 3}
```

- **A preset only fills fields that are absent.** The resolved values go into the run's provenance, so a later change of a preset cannot hide. `orss` can write the full document out for editing. Preset values are the author's choice until WP-8.5 finds cited ones.
- Rejected: water as a material (it needs a depth, a level and an outline); water as a third kind of ground (no shoreline with terrain); one `turbidity` number in NTU (it depends on the instrument and the particles).
- First version: one water body, whose outline may have several parts.

## 6. Truth layers and labels

Averages are over the samples of a pixel that hit water; NaN where none does. Radiances are band averages without noise.

| Layer | Definition |
|---|---|
| `water_fraction` | Share of the pixel's samples whose first hit is water, scum and foam included |
| `water_depth` | Vertical distance, m, from the still water level to the bottom **where the refracted ray meets it**, before any displacement by scattering: the depth that the pixel shows |
| `water_depth_below` | Vertical distance, m, from the still water level to the bottom **straight below the point where the view ray meets the surface**: the depth at the pixel's place on a map. On a slope the two differ |
| `bottom_elevation` | Height, m, of the bottom at the refracted point, in the scene's vertical datum. The layer's metadata name the datum, the water level and the tide used |
| `bottom_x`, `bottom_y` | Mean position of those points, scene metres. Not where a straight ray would land: at 30° view and 10 m depth the two are 1.75 m apart |
| `bottom_abundance` | Share of each bottom material at those points; adds up to 1 |
| `chlorophyll` (all algae), `phycocyanin`, `minerals`, `dissolved_440` | Mean over depth, in the units of the document |
| `glint_radiance` | Sunlight mirrored once by the water straight into the view, at the surface |
| `sky_reflection_radiance` | All other light reflected by the water, objects' mirror images included, at the surface |
| `water_leaving_radiance` | Light that came up through the surface, at the surface. The pixel's three parts and its light from land, foam and scum add up to its surface-leaving radiance |
| `bottom_share` | At the sensor: direct transmittance times the light that touched the bottom at least once, divided by the total noise-free radiance |

- **No second trace.** A history shows its part by its symbols: one with a `B` symbol touched the bottom, one with a `P` symbol did not, one with only a Fresnel symbol in the sun channel is glint. The parts are expansions of a subset.
- `bottom_share` below the noise does not say that depth is lost: what matters is its change with depth. The run therefore also reports the **depth limit**: the largest depth at which some band differs from endless depth by three times the noise of the sensor.
- `class_mask` is `water`; `height` is the water level; `ground_elevation` equals `bottom_elevation`. `surface_reflectance` has no meaning for water and is NaN there, with a note. `shadow_fraction` is for the surface.

## 7. Rust

**Everything here is built in Python first** (ADR-0006). The solver stays there: it is matrix algebra, runs once and is cached. A scene with water uses the Python tracer until these parts are ported, in this order, after WP-1.16d3: (1) several records for one hit, summed by pixel and node; (2) the refracted ray to a flat, sloping or gridded bottom, with the terrain code of d3; (3) wave slopes, their weight, and glint, which shares its code with glass; (4) focus map, displacement table, shadow test at depth nodes, the upward ray. The paused layer port is not needed: bottom materials come back from Python as in d2.

**To keep in d1 to d3:** signed weights (already promised), more than one record for a hit, and the hit point at every vertex.

## 8. Data, for the owner's approval

**The owner approved D1 and D3 to D8 on 2026-12-23, for download and, where marked, for shipping with credit; they are in the ignored folder `data/water` with a `SOURCES.md`.** D2 is dropped: it needs a login. D4 turned out to be 406 MB, so only the seven tables of Stramski and Reynolds (1 MB) were taken. D3 does hold a cyanobacterium: *Synechococcus* CS-94, with the phycocyanin peak at 624 nm, so phycocyanin need not stay illustrative. Licences are those shown by the DOI registry or the repository on 2026-12-23.

| | Table | Licence | Size | Address | Ship with ORSS? |
|---|---|---|---|---|---|
| D1 | Water `n`, `k`, whole range (Segelstein 1981) | CC0 | 57 kB | refractiveindex.info database, `main/H2O/nk/Segelstein.yml` | yes. **Not for absorption below 700 nm**: it gives 0.038 m⁻¹ at 420 nm, Pope and Fry (1997) 0.0044 at 418 nm |
| D2 | HydroLight results and inputs, 3320 waters, 350–750 nm (Loisel et al.) | CC0 in the DOI registry; the page names none, and needs a login | files `Hydrolight1YY.nc`, 18.3 MB for each of 3 sun angles; 6.7 GB in all | doi:10.6076/D1630T | validation. **Only the files with 1: they are without Raman scattering, like ours.** Pure sea water, if held apart (not checked) |
| D3 | Absorption of 22 algae species (Clementson and Wojtasiewicz 2019) | CC BY 4.0 | not found | doi:10.1016/j.dib.2019.104020 | yes. Whether cyanobacteria are among them was not confirmed |
| D4 | Measured water properties with reflectance (Casey et al. 2019) | CC BY 4.0 | 628 records | doi:10.1594/PANGAEA.902230 | validation |
| D5 | Bottoms: seagrass, algae, sand, **mud, cyanobacteria**, Moreton Bay, 400–1050 nm | CC BY 3.0 | 445 kB | doi:10.1594/PANGAEA.864310 | yes |
| D6 | Bottoms: **corals** and others, Aitutaki and Fiji | CC BY 3.0 | 3.8 and 9.8 MB | doi:10.1594/PANGAEA.872505, 872506 | yes, a selection |
| D7 | Baltic water plants and substrates, 350–900 nm; Hawaiian macroalgae | CC BY 4.0 | 13 241 values; 4.0 MB | doi:10.1594/PANGAEA.971518; doi:10.5281/zenodo.10826300 | yes, a selection |
| D8 | GLORIA: 7572 measured water spectra with chlorophyll, particles, dissolved matter, 350–900 nm | CC BY 4.0 | 56 MB | doi:10.1594/PANGAEA.948492 | validation |

**Pure-water absorption, 400 to 700 nm: proposals.** No page showed a file under a clearly open licence. We recommend the first that proves usable, in this order.

| | Source | Terms | Size | Address |
|---|---|---|---|---|
| W1 | Consensus table in the IOCCG absorption protocol (2018) | not read | not stated; the protocol is 4.6 MB | doi:10.25607/obp-119 |
| W2 | NASA ocean colour: water table of the processing code, and band averages in PACE products (Smith and Baker, Pope and Fry, Kou) | NASA's data policy; not confirmed for the table | not stated | OCSSW source code, `water_spectra` |
| W3 | Pope and Fry (1997), 380–700 nm, as retyped | site: none, only a copyright notice; copy `raphidoc/aw` on GitHub: MIT, but its right to the numbers is unclear | not stated; 81 kB | omlc.org/spectra/water/abs |
| W4 | WOPP, 300–4000 nm, with temperature and salt (Röttgers et al.) | not found | not stated | technical note; terms to be asked of the authors |
| W5 | Synthetic data built on WOPP (Pitarch and Brando 2025) | CC BY 4.0 | 809 MB and 28.2 GB | doi:10.5281/zenodo.11637178; no separate water file described |

If none can be shipped, we ask the owner whether to type published values with their citation. Until then the packages use a few values marked illustrative.

**No openly licensed table found for:** absorption of phycocyanin by wavelength (a cited peak and an illustrative bell shape); reflectance of floating scum to 2500 nm (vegetation mixed with water, illustrative); mineral absorption by particle type; wet mud beyond 1050 nm, which matters little.

Not proposed: cyanobacteria under a microscope (USGS, CC0, doi:10.5066/P9SY4PSK), shapes only; the University of Queensland library of 2026 (2.8 GB, best in content), which has its own terms. Depth grids are the user's own files.

## 9. Validation

**Prototype against published values** ([table](../../science/physics/water.md#comparison-with-published-values)): problems 1 and 6 of Mobley et al. (1993) agree within 5 % at albedo 0.9 and on the bottom of problem 6; at albedo 0.2 the nadir radiance is up to 9 % off. The reviewer's independent Monte Carlo agrees with the prototype. Problem 2 agreed to 8 % or better at albedo 0.9 with another phase function; the test must use Petzold's own.

| Case | Oracle | Tolerance and reason |
|---|---|---|
| **Furnace:** uniform sky 1, no absorption, bottom `ρ` = 1 | every pixel is exactly 1, reflection included, for any scattering and wind, to 60° view | 0.5 % flat, 1 % with waves: node bounds (**Measured** weight of the slope field: 1.000 to 60°, but 1.04 at 75° and 15 m s⁻¹); catches any lost or doubled `n²`, `1 − F` or `s` |
| **Bounce order:** light by number of bottom hits | ratio of successive orders is `s·ρ`, the same for all orders | 1 % for the column; \|z\| < 5 against the tracer |
| Flat surface | Fresnel and Snell, `F(0)` = 0.0211 at n = 1.34; energy: reflected + transmitted = 1 | 0.004 absolute (node bound of ADR-0004); 1e-9 for energy |
| Absorbing water over a bottom | `L_w = (1−F₀)(1−F_v)·cosθ₀·E·ρ·exp(−a·d(1/μ₀+1/μ_v)) / (π n²)`; `θ₀` in air, `μ₀` and `μ_v` in water; `s·ρ` small and stated | 0.5 %: interpolation in depth (0.11 % for 90 % of cases) and Fresnel nodes |
| One scattering | closed form of 1.3 at albedo below 0.01 | 2 %, as multiple scattering is 1.5 % there |
| Mobley problems 1, 2, 6 | published means | twice the published spread, at least 1 %: the codes differ among themselves by 0.1 to 11 % at albedo 0.9 |
| Column against our 3-D tracer, sun 30° **and 60°**, view 0°, 30°, 60° | independent estimator | \|z\| < 5 and 1.5 % |
| **Sideways spread table** | closed form for narrow scattering, variance `b·σ²·d³/3` for each axis (**Measured**: within 0.5 %), and edge images from the tracer with other seeds and directions | 2 % and \|z\| < 5; 0.06 of the contrast |
| Tilted bottom | the tracer, sun 30° and 60°, slopes to 30° | over a bed of 0.4, 5 % to 20° and 8 % at 30°; more over brighter beds (section 1.4) |
| HydroLight, deep water, 3 sun angles | D2, files without Raman | 5 %, to be tightened once the sky and phase function are matched |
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

About a day each, **in this order**. "Faults": planted errors that the package's tests must catch. Short rows are in [WORK_PACKAGES.md](../WORK_PACKAGES.md).

| Package | Content and acceptance | Needs | Faults |
|---|---|---|---|
| **8.1a Closed-form column** | `P`, `B_z`, `B_x`, `s` for water that only absorbs, behind the final interface; Beer–Lambert case | – | `n²` missing; angle in air used in water |
| **8.2 Flat water in the tracer** | Reflection and column records, refracted ray to a level bottom; Fresnel, absorption and furnace cases through the renderer; other scenes give the same bytes | 8.1a | bottom at the straight ray's place; reflection counted twice; node weights not adding up to 1 |
| **8.3 Water in documents and Studio** | `water` with preset, depth and content; old hashes unchanged; a pool over sand **seen in the Studio** at 1, 3 and 10 m; end-to-end test and picture. Says that scattering is not in yet | 8.2 | field without its hash mark; preset overriding a stated value |
| 8.1b Solver | Adding and doubling behind the same interface; Mobley 1 and 6, furnace, bounce order, single scattering; sky glow rule; node spacing | 8.1a | no exact single scattering; Fresnel left out of the underside; `B_x` sign |
| 8.4a Reference tracer, flat | Estimator A′; agrees with 8.1b at sun 30° and 60°; spread table and its own test | 8.1b | forward peak cut without reducing scattering; spread table for nadir used at 60° |
| 8.5 Constituents | All of section 3 **with cyanobacteria**, fresh and sea water, Secchi depth and `Kd(490)`; illustrative values replaced or kept with the mark; comparison with D2, D8 | 8.3, 8.1b, D2–D4, D8 | salt counted twice; mg and g confused; vacuoles left out |
| 8.6 Truth layers | Section 6; the parts add up to the total within 1e-6 | 8.3, 8.1b | bottom share at the surface instead of the sensor; the two depths swapped |
| 8.7 Wind and glint | Slope statistics, glint, second water hit, whitecaps; warnings of section 2; glint and furnace with waves | 8.2 | visible-slope weight missing; along and across the wind swapped; 10 m wind used as 12.5 m |
| 8.8 Waves | Wave spectrum, swell, resolved and unresolved parts; variance independent of pixel size | 8.7 | resolved variance not subtracted |
| 8.9 Depth grids and shore | Slope, grid, datum, tide, outline, shoreline; tilted bottom | 8.3, 8.1b | depth sign; offset ignored; half a cell shift; tilt on unscattered light only |
| 8.10 Benthic cover | Layered bottoms, spectra from D5 to D7, spread by view direction | 8.4a, 8.9 | displacement in the wrong unit; cover read at the surface point |
| 8.4b Reference tracer, waves and walls | Rough underside and its error; ships, walls and edges as reference images | 8.4a, 8.8 | shadow side swapped |
| 8.11 Shadows and walls | Sun at depth nodes, upward ray; ship 0.03 clear, 0.15 coastal; wall as in 1.4; open water unchanged to the byte | 8.4b, 8.10 | shadow at the surface point only; hidden sky not subtracted |
| 8.13 Scum | Patches and streaks as a surface material; dip at 620 nm grows with phycocyanin below it | 8.5 | scum mixed into the column |
| 8.14 Studio and guide | Water panel, presets, depth and bottom-share views, warnings; limits in plain words: a simulated lake is plausible, not a copy of a real one | 8.6, 8.10 | – |
| 8.15 Validation report | All cases of section 9 in the L1 to L3 report | 8.5, 8.8 | – |
| 8.16 Bathymetry study | The end-to-end test, with figures and stated limits | 8.6, 8.10, 8.15 | depth limit computed with the wrong band's noise |
| 8.12 Focus | Focus map, energy and focal depth; seen at 0.05 m pixels | 8.8, 8.9 | map mean not 1 |
| 8.18 Layers in depth | Up to 8 layers in the solver and the document | 8.5 | layers in reverse order |
| 8.17 Rust | Section 7, with the equality proofs of ADR-0006 | 1.16d3, 8.16 | as ADR-0006 |

8.1b can run beside 8.2 and 8.3; 8.6 and 8.7 beside 8.4a and 8.5.

## Sources

Read on 2026-12-23: [Cox and Munk](https://oceanopticsbook.info/view/surfaces/cox-munk-sea-surface-slope-statistics) and [optical models](https://oceanopticsbook.info/view/optical-constituents-of-the-ocean/level-2/new-iop-model-case-1-water) in the Ocean Optics Web Book; [AOMC comparison with Mobley et al.](https://mgimond.github.io/aomc/input_docs/comparison.html) (values of Appl. Opt. 32, 7484, 1993; the paper itself was not read); [Lee's shallow-water formula, restated](https://ar5iv.labs.arxiv.org/html/2002.02298) (Appl. Opt. 37, 6329, 1998; 38, 3831, 1999); abstract page of [Matthews and Bernard 2013](https://bg.copernicus.org/articles/10/8139/2013/).

Abstracts or summaries only: Stumpf et al. and Mobley and Sundman, Limnol. Oceanogr. 48, 547 and 329 (2003; the latter: errors below 10 % for level-bottom models up to 20° slope); Maritorena et al., ibid. 39, 1689 (1994); Elfouhaily et al., J. Geophys. Res. 102, 15781 (1997). Sources of the constants are in [water.md](../../science/physics/water.md). Data: the DOI records of section 8.
