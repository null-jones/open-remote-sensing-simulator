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
