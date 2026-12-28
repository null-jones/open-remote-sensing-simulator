# Scenes from OpenStreetMap (WP-2.10b)

Accepted plan, 2026-12-22. `scene_from_extract(extract, bbox, seed, options)` in `orss.services`
returns an ordinary, editable scene document and a report. Command line, MCP and Studio are
WP-2.10c. The same input and seed give the same scene.

## Work packages, in order

| Package | Content |
|---|---|
| 2.10b-1 | Features: hedges, walls and fences as typed lines; standing points |
| 2.10b-2 | Scene format: an `inside_areas` mask (many polygons with holes, indexed); note to ADR-0002 first |
| 2.10b-3 | Geometry: extruded polygons with own triangulation (ADR-0003, section 7) |
| 2.10b | The builder: ground, roads and buildings; then vegetation and points; then car parks |

## Frame, rectangle and terrain

- Origin at the centre of the bbox. Every feature that touches the rectangle is kept, buildings
  whole. Buildings cut by the end of the extract are named.
- No polygon cutting: the ground is painted by (x, y), and area layers carry a rectangle mask.
- Flat ground (z = 0) for now. Seating goes through one function, for ADR-0003's `lowest` rule.

## Ground

- Layers of ADR-0002, bottom first: soil or grass; land use; parks, gardens and other large
  leisure land; sand and wetland; grass; wood floor; paved; parking; pitches, playgrounds and
  tracks; water; paths; roads (each with its wear directly above it); bridges; markings. Within
  one of these, larger areas lie below. `layer` and `bridge` order the roads. Tunnels and
  underground parking are not drawn, and are reported.
- Materials from measured spectra (grass and soil as in `lawn`, asphalt and concrete as in
  `car_park`, `surface=` picks paving or gravel). Water and roof choices are assumed; a missing
  spectrum is marked illustrative. Roads are worn like car parks, at a moderate condition, with
  the values WP-1.13j tunes.

## Sizes where the map gives none

Every assumed size is drawn per object, seeded, from a stated range around the value below, and
marked. Terraced houses that share a wall get the same height. The ranges are fixed with the
builder; a starting point is 15 % either side.

| Thing | Rule | Source |
|---|---|---|
| Road | `width`; else `lanes` x 3.0 m | Europe's minimum lane is 2.5 to 3.25 m ([Lane](https://en.wikipedia.org/wiki/Lane)) |
| Road without both | primary, secondary 7 m; residential 5.5 m; service 4 m | assumed |
| Parking aisle | 6 m | docs/science/research/surface-variation.md, section 3 |
| Cycleway; footway, path; steps | 2.5 m; 2 m; 2 m | assumed |
| River; canal; stream; ditch, drain | 10; 8; 2; 1.5 m | assumed |
| Building height | `height`; else `building:levels` x 3 m | [Key:building:levels](https://wiki.openstreetmap.org/wiki/Key:building:levels) |
| Without both | house 6 m; shed, garage 3 m; industrial, retail 8 m; apartments 12 m; other 6 m | assumed |

Houses whose roof shape is not mapped get a gable (`pitched_roofs`, on by default): a house
value, or a plain `yes` of 40 to 1000 m² outside commercial land, over an outline that fills
95 % of its smallest rectangle and is 4.5 to 14 m deep. The ridge crosses the party walls, else
runs along the long side; pitch (35 to 45 degrees) and tile colour (five measured tiles) are
drawn once for a row of houses that share walls. The gable is two planes and two brick
triangles in one group with the walls. A stated `height` is the ridge's, an assumed one the
eave's. Other roofs are flat: light metal only for industrial, warehouse, retail and supermarket
buildings or in commercial or industrial land use; a plain `yes` elsewhere is bitumen or gravel.
No unmeasured roof is bright. Other mapped shapes are built flat and counted. Windows wait for
WP-1.13h.

## Edges

- Assumed ground (gaps, yards, gardens) is drawn as smoothed outlines, not raster cells: the
  edge against anything mapped is that thing's own.
- Kerbs 0.12 m wide lie round ponds and where mapped grass or park meets mapped paving; a pond
  has a darker rim 0.6 m wide. Over the surface's cost limit the order of giving up is: coarser
  outlines, built land use under the assumed ground, road patches, kerbs by grass, road wear.

## Vegetation and standing things

- Mapped trees and tree rows use `broadleaf_tree_small`, `broadleaf_tree_island` and
  `conifer_fir_young` (by `leaf_type`). Woods, scrub, heath, orchards and gardens are planted
  at a density set by the cover wanted ([urban greenery](../../science/research/urban-greenery.md),
  WP-2.10p), as objects placed by the builder, at most 5,000 and 200,000 values a document.
  Room is given to woods, then street trees, gardens, whole front hedges and last the shrubs
  under woods, each thinned evenly; woods alone too many for objects are scatter entries `on`
  their ground layer, or thinned objects where that costs too much. Street trees and front
  hedges are placed row by row. More than five sorts of wood are drawn as at most four mixed ones, so ground layers stay
  few.
- Hedges are solid clipped volumes of the mapped or a 0.8 m width and the mapped or a 1.2 m
  height, in pieces of up to 2 m with ragged sides and a slowly varying top, leaves with dry
  twigs showing. A hedge mapped as an area is its outline. Walls are to be extruded boxes, fences
  `fence_chainlink_panel`, `_gate` and `_corner`.
- What takes up room is one list (`footprints.py`): buildings, water, roads, paths and pavements
  at their drawn widths, hedges at their mapped widths, cars once placed. What is mapped wins
  over what is invented: bays, cars and assumed trees keep off all of it. Hedges stop at
  buildings, water, roads and paths, and lie over the mostly assumed pavements; the length left
  out is reported. Mapped trees and lamps may stand on a pavement.
- The same box and seed give the same scene; neighbouring or larger boxes do not agree about
  the invented plants.
- Models for points: `radio_tower_lattice`, `water_tower_steel`, `electricity_pylon_hv`,
  `utility_pole_wood_transformer` (the only pole), `street_lamp_two_arm`, `road_sign_*` (only
  where the sign agrees), `litter_bin_galvanised`, `wheelie_bin`, `bench_street`,
  `fire_hydrant_pillar`, `bicycle_rack_floor`.
- No model for traffic signals or Dutch give-way signs: reported, not replaced.

## Car parks

- `car_park` lays out its own rectangle, so its bay, line, stain and car placement is factored
  to work along an aisle inside an outline.
- Aisles are `highway=service` stretches inside the parking outline (one road-to-area index).
  Bays go on both sides where they fit. Where a mapped hedge or wall, a kerb round grass or water,
  or the car park's edge runs along a mapped aisle, the row's head stands 0.3 m short of it and the
  lane takes what is left (`aisles.py`): at least 5.0 m, 3.5 m if one-way or angled, with bays no
  shorter than 4.5 m, else that row is dropped. The mapped line is the lane's middle unless both
  sides are flanked. `barrier=kerb` ways are not read. Without a mapped aisle, rows follow the longest axis,
  marked assumed. Occupancy is a parameter; hedges between rows are an option, off by default.
- Buildings give an outline only: no yards, canopies or roof plant are invented.

## Record, limits and checks

- The scene's metadata lists, by object or layer id, the OSM element and the assumed
  properties. The report counts them.
- Metadata and product provenance carry "© OpenStreetMap contributors", ODbL 1.0 with its URL,
  the extract time and the origin, beside the asset authors. No legal conclusion is drawn.
- Over 5 000 objects, the document's limits or the mask's limits the request is refused,
  saying to shrink the bbox. A scene of plain houses reaches the document's limit of values at
  about 3 500, before the object limit.
- Checks: 50 seeds validate; painted class areas match polygon areas (|z| < 5); one test with a
  rectangle that cuts roads, a lake with an island and a building; renders compared with an
  aerial photograph.

## Notes for the builder from the reader's review

- Where `building:part`s lie in a building's outline, build the parts and drop the outline.
- A hole may touch its outer ring at several nodes. The solid shapes (WP-2.10b-3) refuse rings
  that touch: split the ring there or move it in by a centimetre, and say so in the report.
