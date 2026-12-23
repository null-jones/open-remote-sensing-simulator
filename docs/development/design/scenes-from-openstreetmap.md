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

Roofs are flat. A later option `assumed_roof: flat | gabled` is for regions of pitched roofs;
it is not part of 2.10b. Windows wait for WP-1.13h.

## Vegetation and standing things

- Mapped trees and tree rows use `broadleaf_tree_small`, `broadleaf_tree_island` and
  `conifer_fir_young` (by `leaf_type`); wood areas are scattered at an assumed density.
- Hedges are rows of `shrub_willowleaf` and `shrub_searsia` (there is no hedge model), walls
  extruded boxes, fences `fence_chainlink_panel`, `_gate` and `_corner`.
- Models for points: `radio_tower_lattice`, `water_tower_steel`, `electricity_pylon_hv`,
  `utility_pole_wood_transformer` (the only pole), `street_lamp_two_arm`, `road_sign_*` (only
  where the sign agrees), `litter_bin_galvanised`, `wheelie_bin`, `bench_street`,
  `fire_hydrant_pillar`, `bicycle_rack_floor`.
- No model for traffic signals or Dutch give-way signs: reported, not replaced.

## Car parks

- `car_park` lays out its own rectangle, so its bay, line, stain and car placement is factored
  to work along an aisle inside an outline.
- Aisles are `highway=service` stretches inside the parking outline (one road-to-area index).
  Bays go on both sides where they fit. Without a mapped aisle, rows follow the longest axis,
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
