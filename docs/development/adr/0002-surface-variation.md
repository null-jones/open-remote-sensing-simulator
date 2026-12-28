# ADR-0002: Surface variation, wear and markings

**Status:** accepted 2026-12-21 (orchestrator), on the owner's request: the scene of the first `orss run` image was far simpler than real life, with no parking lines, no variation in the quality, dirt and age of asphalt and concrete, and none in the health, texture or damage of the grass.

## Problem

One spectrum per surface gives perfectly flat ground. That looks wrong, and it is worse than cosmetic for training data: a detector learns that background has no variance, every pixel of a class is identical, and mixed pixels occur only at object edges.

## Decision

A surface is a **base** plus an ordered list of **layers**. Each layer has a material and a *coverage field* `c(x, y)` between 0 and 1, computed at the point a ray hits. Layers cover what is beneath them:

    w_top = c_n,   w_k = c_k * prod_{j>k} (1 - c_j),   w_base = prod_j (1 - c_j)

The weights add up to 1, so the reflectance at a point is `sum_k w_k rho_k(lambda)`. The renderer picks one material per hit with probability `w_k`, independent of wavelength. This keeps surfaces linear in their spectra (ADR-0001, Amendment 2), conserves energy, and gives exact sub-pixel abundances as a label at no extra cost.

**Fields are functions, not images.** They are evaluated in world coordinates at the hit point, so they have no resolution limit, do not repeat, cost no memory for a large scene, and are anti-aliased by the pixel's own samples. They use hash-based noise from an explicit seed: the same seed gives the same ground in any tile order.

| Layer type | Gives | Main parameters |
|---|---|---|
| `blend` | Slow change among several measured spectra of one class (age, mix, wear) | number of spectra, scales in m |
| `noise` | Dirt, moss, dry or thin grass, bare soil | coverage, scales, contrast, bias towards edges or low traffic |
| `patches` | Repairs, resurfaced areas, slabs with their own tone | coverage or density, size range, shape |
| `cracks` | Cracks and sealed joints | spacing, width, how broken |
| `markings` | Bay lines, lanes, arrows, crossings, text-free symbols | shapes in m, line width, wear |
| `paths` | Worn tracks, tyre wear, desire lines | polylines, width, softness, strength |
| `spots` | Oil and rust stains, litter | places or density, size range |

A layer may be limited by a mask: near an edge, inside a polygon, along a polyline, or relative to objects such as under parked cars.

**Per-object variation** uses the same idea: each instance may draw its own spectrum within its class, and its own dirt level.

**Recipes** are plain functions that write ordinary scene documents: `car_park(...)` lays out bays, lines, aisles, islands, wear, stains where engines stand, kerbs and lamp posts. A person or a language model writes a few lines and can then edit the result. Recipes add nothing the scene format cannot express.

## Rules

1. Materials come from measured spectra. Where none exists (road paint, oil film), the layer uses a spectrum marked illustrative, and the run says so.
2. Default amounts cite a source, or are marked as the author's choice.
3. Class and condition labels follow the layers: a marking can be its own class; abundance covers every material.
4. Everything has an amount, so a scene can go from new to neglected with one number. That is also what domain randomisation varies.

## Limits

- This is an **areal** mixture. Thin dust films, wet surfaces and intimate mixtures are not linear; wetness needs its own published model later.
- Fields change reflectance, not shape. Potholes, kerbs, grass blades and leaf litter need geometry: assets and scatter, chosen by ground sample distance.
- Fine texture without shadows is too smooth at a few centimetres per pixel.

## Verification

- Mean coverage equals the requested coverage (|z| < 5 over independent seeds); marking areas and distances match closed forms; weights sum to 1.
- A rendered pixel equals its abundance-weighted sum of material signals on flat ground; labels agree with the spectra.
- Results are identical for any tile order, and unchanged when the scene grows around them.
- Realism: within-class spread per band and the semivariogram (how fast similarity falls with distance) compared with open airborne imagery of car parks and lawns. Data choice and download need the owner's approval.
- The effect on training is measured by an ablation with variation on and off (plan, fidelity ablation).

## Cost

A worn surface renders at most 6 times as slowly as the same scene with plain materials
(128 x 128 pixels, 32 samples, one thread, warm). The limit first set for WP-1.13f was 3.5
times, a guess made before any measurement. Measured after it: about 4.8 times for both worn
examples, about half of the extra evaluation being the layers' noise and half the sharing of
each layer's weight among its spectra and brightness copies. No CI test depends on seconds.

## Alternatives rejected

- **Photographic textures** as brightness maps only: RGB, limited resolution, visible repeats and baked-in light. Still useful as detail on assets.
- **Random noise per band:** unphysical; it invents spectra no material has.
- **More geometry everywhere:** right for near-ground views, far too heavy at airborne scale.

## Amendment 1: one mask for many areas and lines (WP-2.10b-2)

**Why.** A mask holds one polygon of at most 100 corners without holes, and masks multiply. A
mapped scene has outlines of 250 corners with holes, and 105 road stretches of differing widths.

**Mask `inside_areas`:** `areas: [{outer_m, holes_m}]` and `lines: [{points_m, width_m}]`,
together at least one. It is 1 where the point is in any area (inside the outline and in none
of its holes, each ring by the even-odd rule) or within half a width of any line, else 0; `invert` as for other masks. Hard edges:
the pixel's samples anti-alias them. It multiplies with the other masks as before.

A point on a side that two areas of an `inside_areas` mask share (the same two corners) is in
exactly one of them: each edge is taken from its lower end, so both compute the same numbers
(half-open rule). Other masks make no such promise. Lines have round ends and joins.
Ragged natural borders will need more than a hard edge: a later optional field of the mask can
add it without breaking documents.

**Evaluation and index.** A uniform grid over the areas' boxes gives the candidates at a hit; each
area keeps its edges in horizontal slabs, cut at quantiles of the corners so that each holds about
8 edges, and a ray is cast through one slab
with the rule of `InsidePolygon`. Lines use the segment grid of `near_polyline`, comparing
distance less half width. Built once per compiled surface.

**Layers.** One layer per material and class (grass, wood floor, water, asphalt, paving), not per
feature, so abundance, labels and order need nothing new: a layer's weight and `semantic_class`
work as now. Wear layers take one mask holding all paved areas and roads. Worn car parks use 27
layers already, so MAX_LAYERS goes from 32 to 64 (the cost check still bounds the time).

**Views.** The 3D view bakes its ground texture from these weights (2048 texels over 1 km are
0.5 m, so markings blur). The plan view fills the areas and lines in their class colours,
drawn from the document, not by evaluating the field, for the ground's layers that have a
`semantic_class`.

**Limits** (per mask; refused naming the field): 20 000 corners and line points in all, 5 000
areas, 5 000 lines, 1 000 holes in an area, width 0.05 to 200 m. The corner limit comes from the
document, which is read, checked and saved as text on every edit (processor time, 8-core Mac at
a load average of about 260, so high):

| Corners | Check | Save | Read | Resave | Patch |
|---|---|---|---|---|---|
| 3 000 | 0.08 s | 0.4 s | 0.07 s | 0.1 s | 0.5 s |
| 20 000 | 0.5 s | 1.3 s | 0.7 s | 0.8 s | 4.1 s |
| 60 000 | 1.5 s | 3.0 s | 2.2 s | 2.7 s | refused (document limits) |
| 200 000 (limits lifted) | 5.6 s | 7.6 s | 6.0 s | 7.6 s | refused |

The Studio editor's own display time was not measured. Larger places should, later, keep their
outlines in a file beside the scene, checked by hash like meshes, which several layers can name.

The flat sum adds 0.03 s per million points (measured 0.01 to 0.05 on a busy machine; the charge of amendment 2 adds 0.01) for each edge or line piece that a point may be
tested against where the mask is busiest, and refuses over 2 000 (this replaces the count of
overlapping boxes first proposed, which did not see ragged outlines).

**Measured** on the finished code (processor time, one core, 1 M points, load average about 100):

| Case | Time per point |
|---|---|
| Utrecht: 95 areas, 2 858 corners, over 600 m square | 1.1 us |
| the same, one `InsidePolygon` per area, no index or holes | 10 us |
| Utrecht: 105 road stretches; the same with widths of 1 to 20 m | 0.03 us; 0.07 us |
| one ring of 10 000 corners, smooth; ragged by 2 % of its radius | 0.4 us; 1.9 us |
| 2 000 areas of 8 corners; 80 of 250 corners with holes of 250; 5 000 of 4 | 0.8, 0.1, 0.4 us |
| all the Utrecht layers together (7: six area classes and roads), as weights | 1.3 us |

Rendering the Utrecht ground, 256 x 256 pixels, 16 samples, took 3.3 s against 1.4 s for a plain
ground (processor time, best of three, load about 100): 2.4 times, within the factor of 6.

## Amendment 2: what ground is charged (WP-1.13q)

**Why.** The check added every layer up as if each were everywhere: the ground of the container
terminal was charged 29 s per million points of the 30 allowed and takes about 3 s.

**The charge** (`orss.scene.spec.surface_cost`, seconds per million points, one core):

1. Every layer costs a little for being there, and the base what its spectra cost.
2. A layer costs its work (by kind, and its masks) only where its masks and listed shapes can be.
3. Where they can be is read from the boxes of their outlines and lines, never by evaluating.
4. The charge is that of the dearest place: the cell of a grid where the work adds up most.
5. A surface is refused only if this **and** the older flat sum are both above 30 s.

Rule 5 keeps every document accepted before accepted: the charge is higher than the flat sum for
dense cracks, patches and spots, which the flat sum undercharged up to tenfold. The corners of
`inside_polygon` and `near_edge` masks are charged everywhere, because they are tried at every
point. The flat sum still steers recipes, the 3D view's textures and the run estimate, so scenes
and pictures are unchanged. `scripts/ground_cost.py` measures 34 grounds beside both figures.

**A ramp's areas** (amended with WP-2.10o): the higher charge per edge test applies only where
many areas' boxes lie over one place (fully from ten); areas side by side, such as mapped fields,
are charged as a mask over the same edges, which is what was measured. This only lowers charges.

**Known slack.** A layer under others that cover half or more is evaluated at few points, and the
charge does not know it. The dearest place can be several times dearer than the mean over a large
ground, and it is the dearest place that is charged.

**A new layer kind** needs one entry each in `LAYER_WORK` and `ADVICE` and a run of the script.

## Amendment 3: the layer kind `ramp` (WP-1.13p-1)

**Why.** Grass, fields and worn ground are a few materials that lie in an order: soil inside dry
grass, dry inside thin. `blend` puts any material beside any other and needs one noise for each.
The design and its evidence are in [open ground](../design/open-ground.md).

**Format.** `type: ramp` as the `base` of a layered surface or as a layer (with `coverage`,
`masks` and `name` like any layer): `stops` (2 to 8: a material or class, `share`, optionally
`brightness` and `semantic_class`), `scales_m`, `mix` (0.02 to 1), `stretch` (1 to 20),
`direction_deg` and `areas` (outlines with holes, each with `from` and `to`, its part of the
ramp; the last of overlapping areas counts, and outside all of them the whole ramp is used).

**Weights.** One uniform noise `u` per point. The weight of all stops up to the summed share `c`
is the conditional distribution of the Plackett copula with odds ratio `1 / mix^2`
(`orss.scene.surface.ramp`), so weights are at least 0 and sum to 1, and the mean share of each
stop is its `share` for every `mix`, or a closed-form integral inside an area. Shares over the
ground are as good as the noise's measured distribution function, about 0.002, **over ground
several times the largest scale**. On less, one seed differs from the next: with 48 m as the
largest scale a 20 m lawn asked for 55 % lush can get 23 %. `open_ground` therefore takes its
largest scale from the size of the place (WP-1.13p-2). Neither `brightness` nor a label of a
stop moves the pattern of an unnamed layer.

**Mixing is linear.** The abundances mix linearly. Real grass over soil mixes intimately: light
scattered between neighbouring plants makes the near infrared nonlinear (Chen and Vierling 2006,
doi:10.1016/j.rse.2005.05.023, seen only as a search summary). ORSS does not model it.

**Cost.** The check of the flat sum counts 0.15 per scale plus 0.1, and areas by edge tests; the
ground charge (amendment 2) counts 0.13 per scale, 0.1 per stop, the brightness of stops, and areas by
edge tests, dearer above 24 of them. The Rust tracing
loop does not trace ramps yet (`ramp covers` in its list of what it does not do).

## Amendment 4: cover follows terrain (WP-1.13p-3)

**Format.** `follow: {type: terrain, quantity: wetness | slope | height, strength: 0 to 0.8}` on a
ramp (base or layer), and the mask `{type: terrain, quantity, from_*, to_*}` (`from_deg`/`to_deg`
for slope, `from_m`/`to_m` for height, `from_rank`/`to_rank` for wetness, ranks being the only
form of the index that does not depend on the cell size). Both need `ground.type: terrain` and a
surface only the ground wears.

**The grid** comes from the elevation file's posts, not from the mesh, so it does not depend on
the camera or the pixel (`orss.geo.heights`); it is attached to the loaded terrain. Details,
formulas and limits: [cover that follows terrain](../../science/physics/terrain-cover.md).

`follow` is not part of a layer's identity: adding it keeps the layer's noise, so that the two
pictures of one slope differ by the terrain alone.

