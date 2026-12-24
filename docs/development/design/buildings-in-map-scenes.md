# Realistic buildings in map scenes (WP-2.9d)

Proposed, 2026-12-24. How a building raised from an OpenStreetMap outline gets a believable roof, windows and parts. Builds on [extruded polygons](extruded-polygons.md) and [scenes from OpenStreetMap](scenes-from-openstreetmap.md).

## In short

- **Most of it is geometry, in one object.** `extruded_polygon` gains two optional fields, `roof` and `facade`. A pure function turns them into triangles with named slots: glass, frames, doors, trim. A house becomes one object; today a gabled one is four.
- **Surface layers stay on roofs**, where they work today. Layers on walls come last: they add least.
- **Library houses replace few outlines.** In a real extract of a town, 6 of 109 fit one of the 24 models within 10 % a side. Models help more as roof parts.
- **The first package** adds hipped roofs, eaves, chimneys, windows, doors and several wall colours. A prototype of it and part of the second was rendered over the documentation's made-up village at 17 cm. At 30 degrees windows, doors and wall colours change the picture most; straight down it is hips, chimneys and solar arrays.

Two faults found on the way: a roof mapped as `hipped` is built flat (15 of that village's 53 houses), and `roof:material=slate` is not known, so an assumed material replaces it (18 of 53).

## 1. What a sensor sees

Change of one pixel's signal in percent: share of the pixel times contrast, at nadir / 45 degrees off. The house is 9 x 7 m with two storeys; at 10 m the pixel holds all of it, and repeated things are counted together. Contrasts are assumed from typical reflectances, shadow included. Below 2 % (twice the noise at a signal-to-noise ratio of 100) a detail does not show.

| Detail | 5 cm | 30 cm | 3 m | 10 m |
|---|---|---|---|---|
| Roof form against flat | 40 / 40 | 40 / 40 | 40 / 33 | 13 / 9 |
| Solar array of 10 | 75 / 75 | 75 / 75 | 75 / 60 | 13 / 9 |
| Rooftop unit | 60 / 60 | 60 / 60 | 30 / 21 | 3 / 2 |
| Dormer | 50 / 50 | 50 / 50 | 17 / 12 | 1 / 1 |
| Parapet | 50 / 50 | 50 / 47 | 7 / 5 | 4 / 3 |
| Chimney; roof window | 60 / 60 | 60 / 60 | 5 / 4 | 0 / 0 |
| Moss or stain, 2 x 1 m | 30 / 30 | 30 / 30 | 7 / 5 | 2 / 2 |
| Gutter | 100 / 100 | 40 / 28 | 4 / 3 | 2 / 2 |
| Ridge tiles | 20 / 20 | 17 / 12 | 2 / 1 | 0 / 0 |
| Membrane seam | 20 / 17 | 4 / 3 | even | even |
| Tile course | 18 / 13 | 3 / 2 | even | even |
| Window | 0 / 70 | 0 / 70 | 0 / 9 | 0 / 4 |
| Eave's shadow on the wall | 0 / 65 | 0 / 61 | 0 / 6 | 0 / 2 |
| Door; garage door | 0 / 67 | 0 / 67 | 0 / 11 to 27 | 0 / 1 to 2 |
| Balcony | 0 / 60 | 0 / 60 | 0 / 17 | 0 / 2 |
| Window frame | 0 / 99 | 0 / 17 | 0 / 2 | 0 / 1 |
| Plinth | 0 / 33 | 0 / 31 | 0 / 3 | 0 / 1 |

"Even": the pattern is finer than the pixel, and its mean is already in the roof's colour. So:

- **10 m:** roof form and material, solar arrays, units, parapets; at a slant also windows.
- **3 m:** add dormers, chimneys, stains, doors, balconies.
- **30 cm:** add frames, plinths, ridges.
- **Under 10 cm only:** tile courses, brick joints.

The builder's option `pixel_m` (0.2 m by default) leaves out what cannot show. The choice is made when the scene is written, never at run time.

## 2. Roofs

| Thing | Made as |
|---|---|
| Gable, hip, half-hip, shed, pyramid; overhang and eaves board | Geometry: `roof` |
| Parapet | Geometry: `roof`, for flat roofs |
| Chimney, dormer, roof window, solar array, rooftop unit | Geometry: `roof.parts`, listed with places; later a library model may stand in |
| Seams, roll ends, ponding, repairs, gravel | Layers: `roof_surface`, which recipes use today |
| Patchy ageing, streaks down the slope, moss | Layers in ground coordinates, masked to one slope: the builder knows which faces north (south below the equator) |

```yaml
geometry:
  type: extruded_polygon
  outer_m: [...]
  top_m: 5.6                      # the eaves
  roof: {form: hipped, ridge_deg: 12.5, rise_m: 3.1, eave_m: 0.4, verge_m: 0.2}
  facade: {storeys: 2, window_m: [1.2, 1.3], sill_m: 0.9, spacing_m: 2.8,
           doors: [[0, 3.1]], blank: [2], recess_m: 0.1, frame_m: 0.07}
slots: {roof: tiles, walls: render, windows: glass, frames: white, doors: dark, trim: white}
```

Nothing is random in the generator: the builder draws, and writes numbers ([large scenes](large-scenes.md): new code must not change old scenes). Edges are numbered as in `outer_m`. `blank` names party walls, which get no openings and no overhang.

**Outlines that are not rectangles.** The fitted rectangle of today serves outlines that fill 95 % of it (101 of those 109). L and T shapes are covered by two or three rectangles, each with its own ridge; the roofs run into each other, which is harmless for opaque solids. Anything else stays flat with a parapet.

### Shares where the map says nothing

| What | Shares | Basis |
|---|---|---|
| Roof material, North America, houses | asphalt shingle 75 %, metal 10 %, wood 6 %, clay tile 5 %, concrete tile 2 %, slate 1 %, other 1 % | [EIA survey 2015, table HC2.1](https://www.eia.gov/consumption/residential/data/2015/hc/php/hc2.1.php): 97 million homes in buildings of under five homes |
| Roof form, a German city | hipped 23 %, gabled 22 %, flat 17 %, half-hipped 17 %, shed 7 %, pyramid 4 %, other 10 % | 2,610 buildings of all kinds sampled over Witten: [Castagno and Atkins 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6264004), table 4; the city's true shares may differ |
| Homes with solar panels | about 1 in 3, Netherlands 2024 | [Netherlands Bureau for Economic Policy Analysis, as reported](https://nltimes.nl/2026/06/06/solar-panel-ownership-netherlands-heavily-skewed-toward-higher-income-households) |
| Houses, Europe, form | gabled 60 %, hipped 25 %, half-hipped 10 %, flat 5 % | guess |
| Houses, Europe, material | clay tile 50 %, concrete tile 30 %, slate 15 %, metal 5 % | guess |
| Apartments and offices | flat 80 %: bitumen 60 %, gravel 30 %, light membrane 10 % | guess |
| Halls and shops | metal 60 %, bitumen or membrane 40 % | guess |
| House walls, Europe | brick 50 % (three colours), painted render 45 %, timber 5 % | guess |
| House walls, North America | timber 60 %, brick 25 %, render 15 % | guess |
| Chimney; dormer; roof window; solar array | 50; 15; 35; 10 % of houses | guess |

A row of joined houses draws once for form, tile and pitch, as today. Solar arrays go on the slope nearest the equator.

### Materials

The pack has clay, concrete and shingle tiles, bitumen, brick, painted metal, concrete and timber; glass is a physical model. Missing:

- **Slate:** one measured roofing slate covers the range (`slum:L001u_sw`). Name it by its id in the next pack; until then use the slate-grey concrete tile.
- **Painted render, solar modules:** no measured spectrum found in the library: hand-drawn, named `illustrative_`, and the run says so.

## 3. Walls

**Why layers are refused on walls.** A layer is evaluated at the ground position (x, y) of the hit. On a wall that does not change with height, so every pattern becomes vertical streaks. The mesh already carries wall coordinates (u along the ring, v up).

**What allowing them costs:** a flag on the surface's table entry, one choice of coordinates in the Python tracer and one in the answer to the Rust core, the validation of masks given in ground coordinates, and the baking of walls in the 3D view.

| | Geometry | Layer in (u, v) |
|---|---|---|
| Glass | A pane with its Fresnel reflection | The same, picked at each hit |
| Recess, shadow of eaves and balconies | True | None |
| Corners, party walls, doors | Exact | A periodic pattern cuts windows at corners, or each building needs its own surface |
| Cost | Memory | A field evaluation at every wall hit; small |
| Works today | Yes | No |

**Decision: windows, doors, balconies and plinths are geometry.** Wall layers serve only grime, stains and brick courses, in the last package.

A grid by storey: `floor((length - 0.8) / spacing)` bays, equally spread; the door in the wall nearest a mapped road; none on party walls, sheds and garages, which get one garage door. Panes and wall share their corners, so there are no T-junctions.

**Spectra.** A pane is a mirror of a few percent over a dark interior (5 %): dark at every wavelength where brick and render brighten into the infrared, and bright where it mirrors the sun. It also throws sunlight on the ground: at 16 samples the prototype showed a few bright specks on lawns ([ADR-0004](../adr/0004-glossy-surfaces.md) blurs such caustics).

**Measured**, 5,000 two-storey houses, half gabled, half hipped, prototype generator, one run, processor seconds on a busy laptop:

| | Plain walls | Openings | With recess and frames |
|---|---|---|---|
| Triangles a house | 27 | 157 | 457 |
| Memory of the renderer's tables | 0.10 GB | 0.57 GB | 1.45 GB |
| Peak memory of the process | 0.36 GB | 1.0 GB | 2.1 GB |
| Preparing the ray tree | 0.2 s | 1.8 s | 2.4 s |
| Million rays: camera; sun; bounce | 0.24; 0.22; 0.29 s | 0.52; 0.24; 0.46 s | 0.96; 0.23; 0.42 s |

The village (77 buildings; 560 x 420 pixels of 17 cm, 8 samples, 30 degrees off; whole command, one run each) took 53 s of processor time with today's buildings and 60 s with the detailed ones, panes and frames included. One noise layer on every wall of the detailed ones made no difference that the measurement could show (59 s), so cost does not decide between the two; shape does.

A house takes about 40 values of the document against 70 today, and one object against four, so the object limit of 5,000 is reached much later. When a scene is over a limit, the builder gives up frames and recesses, then parts, then openings, and reports it, as it does for the ground.

## 4. Library houses in place of outlines

A model may stand in only if all of this holds:

1. The kind agrees (house for house, hall for hall), and no stated tag is contradicted: height within 10 %, roof form, roof and wall material.
2. The outline fills 95 % of its rectangle, shares no wall, has no parts or courtyard.
3. Each side is within 10 % after one common scale of 0.95 to 1.05; nothing is stretched.
4. Nothing but eaves reaches more than 0.5 m past the outline, and nothing touches a mapped road, path, water or another building.

Then the seed draws whether it does (share 0.5) and which model.

What stays true: the object id, `instance_id` and class `building`; the map element in the provenance, with `model` among the assumed properties and the author credited; the mapped outline as the obstacle for trees and cars. The draw uses the published list of models, not the files present, so one map, seed and options give one scene. A stated outline never moves.

With today's models, mostly American in style, this touches about one building in twenty. It is worth building only with more European ones (question 1).

## 5. Labels

- **Instance:** one id for the whole building with all its parts, as now.
- **Class mask:** `building` everywhere by default, so existing detectors see no holes. With the builder option `label_parts`, parts are `window`, `door`, `solar_panel`, `chimney`, and roofs `roof_tile`, `roof_slate`, `roof_metal`, `roof_bitumen`, `roof_gravel`. This needs one new optional field, `semantic_class` on the base of a layered surface; layers have it today.
- **Abundance:** each material already has its own band, so window, panel and roof fractions come with any run that asks for them.
- **Boxes and outlines** come from the instance, never from the parts.

Gains for training: roof material and solar mapping; walls that no longer give a building away by one colour; roof form with its height; and an ablation, `plain` against `detailed`, that measures what the detail is worth.

## 6. What the user sees

| Where | Control | Default |
|---|---|---|
| Builder, command line, place job, Studio | `buildings`: `detailed`, `plain` | `detailed` |
| The same, under more options | `building_style`: `auto`, `european`, `north_american` | `auto`: by the origin, else European |
| Python only | `label_parts`, `solar_share` | off, 0.1 |

No sliders for windows or pitch: people edit the object's numbers. The report counts what was assumed.

**Existing documents** keep bytes, hashes and pictures: both fields are optional, marked as added later, and left out of hashes when unset. `plain` writes what the builder writes today, byte for byte. A map built again without options becomes a new scene; the change log says so.

## 7. Work packages

In order. Each is under a day for one developer, with one review. None may change: documents without the new fields (hashes, meshes and pictures), the ground, trees and cars of a map scene, or the output of `plain`.

| Package | Content | Files | Tests |
|---|---|---|---|
| **WP-2.10e** Walls and roofs that look real | `roof` (flat, gabled, hipped; overhang; chimney and roof window as the first `parts`) and `facade` (flush windows, doors, blank walls); the builder writes them, honours mapped `hipped`, reads `slate`, draws among five wall materials; `buildings` option. Not: other parts, regions, L shapes, Studio | new `scene/building.py`; `spec/models.py`, `render/scene.py`, `placement.py`, `services/geometry/instances.py`, `services/scene3d/meshes.py`, `factory/labels.py`, `osm_scene/{buildings,gables,options,assumptions}.py`, guide | Closed mesh, faces outward; roof volume and glass area equal closed forms; panes inside their wall for 200 random outlines; `plain` byte-identical; same seed, same bytes; the village at 0, 15 and 30 degrees, before and after, looked at: hips where mapped, at least four wall colours, no blank house wall over 3.6 m except party walls; at most 1.3 times the time of `plain` |
| **WP-2.10f** More parts | Solar array, dormer, unit, parapet; recessed panes and frames where `pixel_m` shows them | `building.py`, `models.py`, `buildings.py` | Parts lie on the roof plane within 1 cm and inside it for 200 seeds; array area as asked, facing the equator; shares as asked (z below 5); depth of the recess's shadow equals the closed form |
| **WP-2.10g** Roof surfaces | Streaks, moss on the shaded slope, ageing; the existing bitumen and metal patterns on flat roofs; slate by id | `osm_scene/buildings.py`, `recipes/_roofs.py`, `materials.py` | Moss share on the shaded slope at least three times the sunny one; mean cover as asked; within the ground cost check for 80 buildings; pictures at 10 and 30 cm looked at |
| **WP-2.10h** Shares by kind and region | The table of section 2 in one file with its basis; `building_style` | `assumptions.py`, `options.py`, `buildings.py` | Drawn shares equal the table (z below 5); a stated tag always wins; every guess is marked |
| **WP-2.10i** Roofs of L and T outlines; terraces | Cover by up to three rectangles; half-hip, shed and pyramid; mapped `roof:direction`, `roof:height`, `roof:levels` | `gables.py`, `building.py` | Cover at least 98 % of the outline, none outside but eaves; one ridge line along a row; mapped shapes no longer counted as built flat |
| **WP-2.10j** Labels of parts | `semantic_class` on a base; `label_parts` | `spec/surfaces.py`, `scene/layered.py`, `buildings.py`, `factory/labels.py` | Class area of panels equals their projected area within a pixel's edge; boxes unchanged; default masks identical |
| **WP-2.10k** Larger buildings | Balconies, shopfronts, garage and loading doors, window bands for offices, by kind | `building.py`, `buildings.py` | As for e, on apartments, offices and halls; 5,000 mixed buildings under 2.5 GB |
| **WP-2.10l** Studio | The two choices on the place page, short, details under the info icon | `studio/`, place job | Browser journey against the real backend, with screenshots. Needs the place page |
| **WP-2.10m** Library houses | The rule of section 4 | new `osm_scene/models_for.py`, `buildings.py` | Each condition has a case that fails it; scene the same with and without the files. Only after question 1 |
| **WP-2.10n** Layers on walls | (u, v) for `walls`; amendment to ADR-0002; grime under sills, brick courses below 10 cm | `render/{tracer,rust_loop,scene}.py`, `surface_checks.py`, `scene3d` | A wall and a lying plate with the same layer have the same cover; ground-coordinate masks refused by name; other pictures identical |

If WP-2.10e runs over, drop roof windows, then doors. Hips, chimneys, windows and wall colours make the picture.

## 8. Risks, questions and what was decided against

**Risks**

- Glass keeps a scene off the Rust tracing loop, which does not do glass yet and is chosen by hand today. Map scenes with detail would gain nothing from it until it does.
- Glints from panes need more samples at slant views. Test at 16 and 64 before the picture is replaced.
- Regular windows can become a clue of their own for a detector: vary spacing and size per building by about 15 %.
- The shares for Europe are guesses, in one file.

**Questions for the owner**

1. May we look for, and then ask to download, about 15 open European house models and a set of roof parts (chimneys, dormers, units)? Without them WP-2.10m is not worth building.
2. Are hand-drawn spectra for painted render and solar modules acceptable in showcase pictures, or should measured ones be found first?

**Decided against**

| Idea | Why |
|---|---|
| One mesh file per building | Thousands of files beside a scene; the numbers could no longer be edited |
| A new geometry type `building` | Footprints, seating, plinths, scatter and checks already serve `extruded_polygon` |
| Windows as layers | No recess or shadow, cut at corners, needs renderer work first |
| Photographs on facades | Colours, not spectra |
| Stretching library houses to fit | Doors and pitches turn wrong; the labels would no longer be true to the model |
| Roofs over any outline by straight skeleton | Much code for the 7 % of outlines that are no rectangle; rectangles cover most of them |
| Detail chosen at run time from the pixel | One document would give several scenes |
