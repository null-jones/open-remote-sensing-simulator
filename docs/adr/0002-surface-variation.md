# ADR-0002: Surface variation, wear and markings

**Status:** accepted 2026-12-21 (orchestrator), on the owner's request after the first `orss run` image: "The scene does not capture the complexity of real life. No parking lot lines, changes in quality/dirt/age of asphalt and concrete. No changes in grass health/texture/damage."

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

## Amendment 1 (proposed): one mask for many areas and lines (WP-2.10b-2)

**Why.** A mask holds one polygon of at most 100 corners without holes, and masks multiply. A
mapped scene has outlines of 250 corners with holes, and 105 road stretches of differing widths.

**Mask `inside_areas`:** `areas: [{outer_m, holes_m}]` and `lines: [{points_m, width_m}]`,
together at least one. It is 1 where the point is in any area (even-odd within one area, so holes
are holes) or within half a width of any line, else 0; `invert` as for other masks. Hard edges:
the pixel's samples anti-alias them. It multiplies with the other masks as before.

**Evaluation and index.** A uniform grid over the areas' boxes gives the candidates at a hit; each
area keeps its edges in horizontal slabs (about 8 edges each) and a ray is cast through one slab
with the rule of `InsidePolygon`. Lines use the segment grid of `near_polyline`, comparing
distance less half width. Built once per compiled surface.

**Layers.** One layer per material and class (grass, wood floor, water, asphalt, paving), not per
feature, so abundance, labels and order need nothing new: a layer's weight and `semantic_class`
work as now. Wear layers take one mask holding all paved areas and roads. Worn car parks use 27
layers already, so MAX_LAYERS goes from 32 to 64 (the cost check still bounds the time).

**Views.** The 3D view bakes its ground texture from these weights (2048 texels over 1 km are
0.5 m, so markings blur). The plan view paints the ground one colour today: it will fill the areas and lines in their class colours,
drawn from the document, not by evaluating the field.

**Limits** (per mask; refused naming the field): 10 000 areas, 10 000 corners per ring, 200 000
corners in all, 10 000 lines, 200 000 line points, width 0.05 to 200 m. The cost check charges a
fixed amount plus the most area boxes over one point, and refuses over 64.
**Measured** (prototype outside the library; one core; 1 M points; Apple laptop with load
average 100 to 300 on 8 cores, so times are high and to be repeated on a quiet machine):
| Case | Time per point |
|---|---|
| Utrecht: 6 area classes, 95 areas, 2 900 corners, over 840 x 600 m | 1.1 us together |
| the same, one `InsidePolygon` per area, no index or holes | 11 us |
| Utrecht: 105 stretches, 673 segments, as two `near_polyline` | 0.06 us together |
| For scale: the `car_park` pavement, 27 layers | 16 us |
| 2 000 areas of 250 corners with a hole; 20 000 of 8 | 2.2 us (30 MiB); 0.8 us (built in 5 s) |
| 200 overlapping areas of 500 corners | 20 us |
| one ragged area of 100 000 corners | 170 us: hence 10 000 per ring |

It agreed with `InsidePolygon`, holes removed, at 20 000 points in each class. Not measured: lines with widths of their own, the 10 000-corner ring, and rendering with it.
