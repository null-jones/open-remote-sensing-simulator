# The look of open ground (WP-1.13p)

Proposal, 2026-12-23. Lawns, meadows, verges, fields and hillsides that vary as real ones do, at pixels of 0.05 to 10 m and from
400 to 2500 nm, with fewer layers than today.

## What is wrong today

- Wide grass has no patches larger than a few metres. Its semivariogram is flat beyond 2.6 to 5 m; in photographs it still rises
  at 40 m.
- Most of the variation is one grey factor for all wavelengths. In a lawn, red and near infrared (NIR) rise and fall together
  (correlation +0.43); in airborne spectra they go opposite ways (-0.72). NIR contrast at 8 cm is 0.14 to 0.15 whatever the lawn,
  against 0.045 on a kept pitch.
- Cover on terrain does not depend on slope, height or wetness.
- The container terminal's fields show the same: one even mottle of pasture, rows of equal width, strength and spacing, and yards
  that are plain slabs with hard edges.

## What real ground looks like

| What | Number | Source |
|---|---|---|
| Lawns, airborne spectra (434) | relative spread: green 0.13, red 0.36, NIR 0.10, 1650 nm 0.09; NDVI 0.83 ± 0.08 | [1], own statistics |
| Lawns in aerial photographs, contrast at 8 cm / 2.9 m | NIR 0.045 to 0.137 / 0.010 to 0.077; green 0.106 to 0.168 / 0.043 to 0.063 | own measurement [2] |
| The same, rms difference at 0.6 / 41 m | green 0.07 to 0.09 / 0.17 to 0.34; red 0.09 to 0.10 / 0.28 to 0.56; NIR 0.03 to 0.07 / 0.07 to 0.26 | own measurement [2] |
| Ryegrass pasture, 18 x 10 m plots | NDVI 0.73 to 0.75 ± 0.07 to 0.08 before grazing, 0.52 to 0.66 ± 0.10 to 0.16 after; range of its semivariogram 3 to 5 m, then 4 to 7 m | [3] |
| Golf fairways, moisture and NDVI | shortest range of spatial dependence 11.7 m | [4], abstract |
| Wheat field of 24 ha, May to July | NDVI 0.91 ± 0.014, 0.88 ± 0.025, 0.44 ± 0.063 (ripening), 0.27 ± 0.011; power falls with spatial frequency to the power -2 to -2.4 | [5] |
| NDVI over 18 landscapes | length scales 216 to 1060 m, cropland the most varied | [16], search summary |
| Soil moisture explained by wetness and radiation indices | up to 61 % when wet, up to 22 % when dry | [6], abstract |
| Best wetness index for plants | the one that spreads flow over several directions | [7], abstract |
| Bare ground, grassland in good condition | target of at most 10 % in 2 x 2 m | [8], search summary |
| Cereal rows; tramlines | 12.5 or 15 cm; one pair per sprayer width: mostly 24 or 36 m in the UK, 6 to 45 m offered | [9]; [10], search summary; [11] |
| Wheel spacing of tramlines | 1.8 m, one farm | [12] |

Three facts follow. **Red varies more than NIR** in lawns, 3.6 times in the airborne spectra and 1.3 to 3.2 times in the
photographs at 0.6 m: pigments and dead matter govern red, canopy structure governs NIR. **There is no single patch size**: variation grows from centimetres to at least 40 m. **Farmland varies
most over hundreds of metres**, the size of fields, and a standing crop is even inside.

The photographs are uncalibrated 8-bit pictures of three lawns, good for relative contrast only. The airborne spread mixes
several lawns, and its pixel size is not stated. No source was found for a typical share of bare soil, only the target above.

## Decision 1: a ramp of measured materials

One new cover, `ramp`, usable as the base of a layered surface or as a layer:

```yaml
base:
  type: ramp
  stops:                       # in order, from the greenest to the barest; 2 to 8
    - {material: lush, share: 0.55, semantic_class: vegetation}
    - {material: thin, share: 0.33, semantic_class: vegetation}
    - {material: dry,  share: 0.11, semantic_class: vegetation}
    - {material: soil, share: 0.01, semantic_class: soil}
  scales_m: [48, 16, 5, 1.6, 0.5]
  mix: 0.35                    # 0.02: patches with sharp edges; 1: the same mixture everywhere
  stretch: 2.0                 # patches are longer along direction_deg (mowing, slope, wind)
  direction_deg: 25
  follow: {type: terrain, quantity: wetness, strength: 0.45}   # optional, decision 3
  areas: []                    # optional: outlines, each with its own part of the ramp, decision 4
```

One noise value `u` per point, uniform on 0 to 1, says where the point lies between green and bare. With `c` the summed share up
to a stop and `t = 1/mix²`, the weight of all stops up to it is

    W(u, c) = ½ [1 - (s - 2ct) / √(s² - 4uct(t - 1))],   s = 1 + (t - 1)(u + c),   W = c for t = 1

and a stop's own weight is the difference of two neighbours. This is the conditional distribution of the Plackett copula [15].
Its mean over `u` is exactly `c` for every `mix`. A window sliding along the ramp was tried first and rejected: it has flat
ends, and grass showed two flat tones.

Why this and not today's `blend` with a grey factor: the **spectral shape comes from measurements** (lush to dry grass changes
red by a factor of 6 and NIR by a fifth); **patches are ordered**, with soil inside dry grass and dry inside thin, where `blend`
puts any material beside any other; and it needs **one noise** instead of one per material and one per brightness.

Fine grain needs no new format: a `noise` layer with `spread` of measured single leaves (share 0.2, scales 0.6 to 0.1 m) changes
green and red but hardly NIR. The grey factor stays for shade between tufts, at a variation of 0.02 to 0.08 instead of 0.35.

Stops are **named spectra chosen to fit together**, not random draws from classes. Classes overlap: a random "thin" can be
greener than the "lush" beside it, and some draws are reddish. Three or four sets, one picked by the seed, keep runs diverse.
WP-2.13f already names its spectra.

### Energy, labels and abundances

- Weights are at least 0 and sum to 1, so a mixture of reflectances up to 1 stays up to 1. A strong grey factor does not have
  this property, which is why bright grass was refused in WP-1.13j.
- The renderer still picks one material per hit with a probability that does not depend on wavelength. Each stop is an ordinary
  row, so abundances and class labels work as in ADR-0002.

Mean shares need no calibration table. Checked in a prototype for `mix` from 0.02 to 1: mean shares within 3e-13, sums within
2e-16 of 1, no negative weight. The mean over one part of the ramp is also closed-form, which gives each field's shares.

The mixture is linear. Grass over soil mixes intimately in the field, with light scattered between neighbouring plants that
makes the near infrared nonlinear (Chen and Vierling 2006, doi:10.1016/j.rse.2005.05.023; seen only as a search summary).
The model leaves that out.

### How close it comes

Typical factor between modelled and photographed rms difference, over seven distances (0.6 to 41 m) and three bands; 1.0 is
perfect. The proposal's settings were fitted to each photograph, today's recipes were not.

| Photograph | Today, best of three recipes | Ramp, fitted | Ramp by band: green / red / NIR |
|---|---|---|---|
| Sports pitch | 1.90 | 1.39 | 1.47 / 1.27 / 1.40 |
| Rough lawn | 1.34 | 1.27 | 1.24 / 1.17 / 1.37 |
| Worn lawn | 1.72 | 1.30 | 1.24 / 1.20 / 1.44 |

The example above, which is not fitted, gives at 3.8 m pixels a relative spread of 0.08 / 0.32 / 0.05 (green / red / NIR), NDVI
0.67 ± 0.10 and a red to NIR correlation of -0.74. Red and the correlation are close to the airborne lawns; the spread of green
and NIR is about half of theirs, which mix several lawns, and NDVI is lower. Against the photographs it scores 1.46, 1.58 and 1.68, so **one default does not fit every lawn**: the gain comes with `condition` set to
match. Two weak points: the rough lawn gains little over today, and the best fits have an NDVI of only 0.54, so the sets need
greener and more varied spectra.

## Decision 2: five settings a user understands

One function, `open_ground(...)`, writes the ramp, the grain and the layers above it. Lawns, meadows, verges, terrain,
OpenStreetMap ground and crop fields all call it.

| Setting | Values | Default | What it moves |
|---|---|---|---|
| `kind` | lawn, meadow, verge, rough, crop | from the place | set of spectra, scales, defaults of the rest |
| `condition` | 0 (kept) to 1 (neglected), as in the recipes | 0.3 | shares of thin, dry and soil; `mix` falls, so patches get sharper |
| `wetness` | 0 to 1 | 0.5 | shares towards lush or dry; how strongly cover follows terrain |
| `mowing` | none, meadow, lawn | from `kind` | `stretch` and direction, stripes, leaf share |
| `season` | spring, summer, drought, autumn | summer | set of spectra, share of dry matter |

The seed picks the pattern. Anyone who needs more edits the written document.

## Decision 3: cover follows terrain

`follow` mixes the noise with a rank from 0 to 1 taken from the scene's own elevation model:

- `wetness`: the topographic wetness index ln(a / tan β) [13], with flow shared between all lower neighbours in proportion to
  slope [14]; wet ground is lush. `slope`: steep is bare. `height`: high is bare.
- `strength` is the correlation wanted between the pattern and the rank. The default is 0.45, about what [6] found in dry
  periods (22 % explained); the limit is 0.8, about the wet periods (61 %).
- The result is mapped back to a uniform value in closed form, so **shares stay as asked** over the whole ground. Terrain says
  where the dry grass is, not how much.

The grid is computed once when the scene is compiled and looked up bilinearly. It also serves as a mask, `{type: terrain, quantity:
slope, from_deg: 30, to_deg: 40}`, for scree on steep ground. A flat scene has no grid; asking for one is an error that names the field.

Checked: the index is exact on a tilted plane. On a cone it is 10 to 16 % high, falling with distance from the top. A 2.6 km
hillside of real elevations gave a correlation of 0.40 between NDVI and the index at strength 0.45, and 0.00 today. A closed
hollow has no lower neighbour and counts as wettest.

### Mapped things win over invented ones

- The ramp is always the lowest layer; mapped roads, paths, yards, water and areas are painted above it. Invented paths, worn
  patches and shrubs keep off them by the masks that exist (`inside_areas`, `of_layer`).
- A mapped meadow, scrub or bare area sets `kind` and the part of the ramp. Terrain moves cover only within it.
- Mapped edges may change the ground beside them: a worn, dirty band along yards and tracks, taller grass along fences and hedges
  (`near_polyline`).
- Shrubs and tussocks are scattered objects `on` the grass (see [large scenes](large-scenes.md)), not paint: they need shadows.

## Decision 4: fields share these parts

WP-2.13f has fields, crops, tramlines, furrows and straw rows. The common parts, by name:

| Part | Used by | Replaces in the terminal's surroundings |
|---|---|---|
| `ramp` with `areas`: each outline has a part of the ramp, `from` to `to` | fields, OpenStreetMap areas | `far_pasture`, `far_lush`, `far_stubble`, `far_ploughed` |
| matched sets of spectra | all grass and crops | `SPECTRA` in the recipe |
| `rows`: parallel strips in outlines | tramlines, furrows, straw rows, mowing stripes, crop rows | `far_ruts`, `far_straw` (1,248 separate lines) |
| worn edge: one `noise` layer with a `near_polyline` mask | yards, tracks, verges | nothing, it is missing today |

With `areas`, one layer paints all fields, and each field of a crop gets a slightly different part of the ramp.
`rows` is the second new layer kind. Each outline has `direction_deg`, `spacing_m`, `width_m` and, for wheel tracks, `gauge_m`.
For the whole layer, `bend_m`, `jitter` (of spacing and width from line to line) and `patchiness` (strength along a line) keep
rows from looking ruled. It is a formula of the distance across the field, so cost does not grow with the number of rows, and
rows of 12.5 cm are possible.

Tried on the surroundings' own plan of 79 fields at 700 m, where the cost check gives 29.2 of 30 s for 43 layers:

| Field layers only | Layers | Cost check | Measured |
|---|---|---|---|
| Today: four crops; ruts and wood floor; straw and tracks | 6 | 4.3 | 0.70 µs per point |
| Proposal: ramp, rows, with one shared lookup of the field | 2 | 2.5 | 0.57 to 0.64 µs per point |
| The same with wood floor and tracks (one `markings` layer) and worn edges | 4 | 3.7 | not measured |

The lookup of the field takes 0.32 to 0.39 µs of that. **Ramp and rows must share it**: with one lookup each they would be
slower than today. The whole ground takes only 2.5 µs per point (mean over 1.8 km), so it is the check, not the time, that is
nearly full.

## Cost

CPU time on one core of a busy laptop, with a NumPy prototype of the ramp and noise in the Rust core. The pattern of the proposed
grass (ramp, leaves, grey) takes **0.23 µs per point**, which is seconds per million; the base of today's lawn takes 0.59 and the
whole lawn of 17 layers 4.8. A lookup of `follow` adds 0.02.

In the renderer (256 x 256 pixels, 8 samples, 5 bands, no atmosphere, mean of two runs) one plain material takes 2.3 s. The
proposed grass, 5 materials in 10 rows, adds 2.6 s, today's grass beside a car park 2.4 s and today's lawn 6.3 s. So the proposal
costs what the car park's grass costs today and well under half of what the lawn adds. Only about 0.1 s of it is the pattern; the
rest is handling several materials per hit.

Limits to hold, for ramp, grain, rows and edges together. The first two are measured time, beside the check of 30 s per million:

- 200 m scene, pixels of 0.05 to 0.5 m: at most 6 layers and 1 µs per point.
- 10 km scene, pixels of 2 to 10 m: at most 4 layers and 0.5 µs per point, or 1 µs with outlines of fields. A frame of a million
  10 m pixels at 16 samples then needs about 4 s of CPU for the pattern and, scaled from the render above, about 80 s for the
  handling of its materials.
- Wetness grid: at most 4 million posts, larger models are averaged first. Measured: 0.06 s for 0.11 million, 1.3 s for 2 million.

The cost check counts the ramp as 0.15 per scale plus 0.1, `rows` as 0.5, and areas by edge tests as today. For the terminal the
check asks 11 times what was measured. Calibrating it is a separate matter.

## What the Rust core needs

The layers stay in Python until WP-1.16c moves them (ADR-0006), so nothing here waits for them. Each new kind is one fixed-size
record plus tables, evaluated in blocks. None draws random numbers per hit, keeps state or calls exp or the inverse normal.
Python and Rust must agree within 1e-12.
`ramp` holds seed, scales, at most 8 summed shares, mix, stretch, direction and a table of areas, and needs the existing noise and
area index and a square root. `follow` and the terrain mask need a grid (origin, spacing, size, values) and a bilinear lookup. `rows`
holds direction, spacing, width and gauge per outline, and needs the existing noise and floor.

## Work packages, in order

Each is about a day. Bounds from release spectra are `external` tests; the closed-form ones run in CI.

**1.13p-1 Ramp in the format.** Depends on 1.13j. `ramp` as base and layer, with `areas`, `stretch` and `direction_deg`; cost
check; note in ADR-0002; old documents keep their hashes.
- Shares over 1 km² for three seeds and `mix` 0.02, 0.35 and 1: |z| < 5 against the standard error from 20 seeds; weights at least
  0 with sum 1 within 1e-12.
- Pixel equals its abundance-weighted mixture in a render, |z| < 5; labels follow the stops.
- With `areas`, each outline's mean shares equal the closed-form integral over its part, |z| < 5.
- No flat ends: at `mix` 0.35 the greenest stop's weight differs by more than 0.02 between `u` 0 and 0.1, and 0.9 and 1 (0.029
  and 0.047 in the prototype, 0 with the rejected window).
- Faults to catch: the rejected window in place of the copula; shares used uncumulated; `stretch` applied across the direction;
  soil labelled as vegetation.

**1.13p-2 `open_ground` for lawns, meadows and verges.** Depends on p-1. The five settings, matched sets, leaves and grey; the
lawn and car park use it, and the streak, swathe and dry-area layers go.
- At 4 m pixels, `condition` 0.5, median of five seeds: red spread at least twice NIR (airborne 3.6; example above 6; today 1.2 in the lawn); NIR
  spread 0.03 to 0.10 (airborne 0.10); red to NIR correlation -0.9 to -0.3 (airborne -0.72; today +0.43); NDVI spread 0.04 to
  0.16 (pasture 0.07 to 0.16).
- Semivariance of red at 40 m at least 1.5 times that at 5 m (photographs 2.6 to 5.9; fitted ramps 3.1 to 3.4; today about 1).
- NIR contrast at 8 cm at most 0.12, and at most 0.08 for `condition` 0.1 (today 0.14).
- Whole lawn at most a third of today's time per point (4.8 to 5.3 µs), measured in the same run.
- Faults: grey factor back at 0.35; largest scale cut to 4 m; two stops swapped; a reddish spectrum in a set.

As built: the pasture bounds above (red against NIR, NDVI, correlation, semivariance) hold for a meadow and a verge at
`condition` 0.5. A photographed lawn does not vary as pasture does, so a lawn has its own, smaller shares of dry and bare
ground, and its bound is measured on aerial photographs of lawns: red, green, NIR and red over green at 1 m and 4 m within
a factor of 1.5 of the nearest one (`validation/turf_contrast.py` also reads blue, 8 cm and 25 cm). For a lawn `condition`
up to 0.3 is kept, 0.5 (the recipe's default) tired, 0.8 and more damaged.

As built (1.13p-2b): meadow and verge lay noise layers of structure over the ramp (noise layers
gained `stretch`, `direction_deg`, `offset_m` and `factor`, ramps a `warp`; old documents hash
as before), and a used lawn a worn area. The semivariance is measured on 1 m pixels that average
the ground, as a picture does, not on points 0.5 m apart, which count the finest texture whole.
A lawn's time per point may be up to half of the lawn before 1.13p-2. The Rust tracing loop
still leaves any scene with a ramp to Python, and layer shares are asked of Python in any case,
so both give the same picture. A later round moved the fine texture of rough grass into the
ramp's `brightness` (one factor for all stops), so that red and near infrared correlate at 0.2 to
0.8 m as in the photographs; the red spread between 4 m pixels is then 1.3 to 1.5 times the near
infrared one (the photographs show 1.3 to 1.7), below the 2 asked before.

**1.13p-3 Cover follows terrain.** Depends on p-1. Wetness, slope and height grids, `follow`, the terrain mask; the elevation
model reaches the surface compiler.
- The index equals ln(a / tan β) on a plane, relative 1e-9; on a cone within 20 % of the closed form for `a`.
- Shares with and without `follow` agree, |z| < 5; the correlation with the rank is within 0.05 of `strength` for 0.2, 0.45 and
  0.8.
- Faults: wet and dry reversed; rows and columns of the grid swapped (use a model that is not square); flow to the single
  steepest neighbour (fails on the cone); rank not mapped back, so shares drift.

As built: flow is shared in proportion to slope alone, without contour-length weights. A closed
hollow counts as wettest; level ground has the floor on the slope. The grid comes from the file's
posts (4 million cells at most) and a `terrain` wetness mask takes ranks, not index values. Wetness
on 4 million cells takes about 4 s (the estimate above was 1.3 s on 2 million), a lookup 0.5 to
0.7 µs per point (estimate 0.02). See [cover that follows terrain](../../science/physics/terrain-cover.md).

**1.13p-4 Rows, fields and the terminal's surroundings.** Depends on p-1 and p-2, and on WP-2.13f being merged. **This package
brings the container terminal's surroundings over to the common parts.** The `rows` layer; six field layers replaced by one ramp
and one or two `rows` layers with a shared field lookup; worn, dirty edges and tyre marks on yards, paid for by the layers
removed.
- Mean cover of rows equals width / spacing without `patchiness`, |z| < 5; spacing 24 m and gauge 1.8 m are found again in a
  cross profile within 1 %; widths and strengths of lines differ by at least 10 % (today 0).
- NDVI spread within one standing crop field 0.01 to 0.06 (wheat [5]); fields of the same crop differ in mean by more than the
  spread within them in at least half of the pairs.
- The terminal at 700 m costs at most 29.0 by the cost check with the worn edges (29.2 today), no more measured time than today
  in the same run (|difference| within the spread of 10 repeats), and fewer than its 43 layers.
- Faults: direction in radians; equal rows (`jitter` ignored); tracks across a field edge; one `from` and `to` for all fields.

**1.13p-5 Maps, terrain scenes and large scenes.** Depends on p-2 to p-4. The OpenStreetMap builder and the terrain examples use
`open_ground`; worn edges, invented paths, shrubs by scatter.
- No invented path, patch or shrub on a mapped road, building or water (tested on every sample of a fixture extract).
- NDVI and wetness index correlate at 0.25 to 0.6 on a hilly test model at the default strength (today 0).
- The limits above hold on a 200 m and a 10 km scene; pictures at 0.3, 2 and 10 m reviewed beside today's.
- Faults: ramp painted above a mapped path; mapped scrub painted as lawn; shrubs without the `on` mask.

p-3 and p-4 can run side by side.

## Sources

1. Heiden et al., German image spectral library of urban surface materials, 2024, [doi:10.5281/zenodo.12192460](https://doi.org/10.5281/zenodo.12192460), CC BY 4.0.
2. Aerial photographs of the Netherlands, PDOK, CC BY 4.0; three lawns, numbers only.
3. Kokah et al., European Grassland Federation, 2026, [hdl:2268/344280](https://orbi.uliege.be/bitstream/2268/344280/2/Full_Paper_EGF_2026_Urbain%20Kokah.pdf).
4. Krum, Carrow and Karnok, Crop Science 50, 301-315, 2010.
5. Stoy et al., PLoS ONE 17(3), e0265243, 2022, [doi:10.1371/journal.pone.0265243](https://doi.org/10.1371/journal.pone.0265243).
6. Western et al., Water Resources Research 35, 1999 (Tarrawarra catchment).
7. Raduła et al., Ecological Indicators 85, 172-179, 2018.
8. Natural England, condition assessment of lowland calcareous grassland.
9. Amazone, [variable tramline control](https://amazone.net/en/products-digital-solutions/agricultural-technology/seeding/pneumatic-seed-drills/variable-tramline-control-1313890).
10. CPM magazine, September 2021.
11. Horsch, [tramline guide, standard rhythms](https://tramline.horsch.com/Home/AllDefaultRhythms).
12. Farmers Weekly, 2012, on controlled traffic at a farm in Cambridgeshire.
13. Beven and Kirkby, Hydrological Sciences Bulletin 24, 43-69, 1979; not read for this note.
14. Quinn, Beven, Chevallier and Planchon, Hydrological Processes 5, 59-79, 1991; method taken from later reviews.
15. Plackett, A class of bivariate distributions, J. Am. Stat. Assoc. 60, 516-522, 1965; not read for this note, the formula was checked numerically.
16. Garrigues et al., Remote Sensing of Environment 103, 81-96, 2006.
