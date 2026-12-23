# Reading OpenStreetMap extracts

`orss.osm` reads an extract that is already saved on disk. It downloads nothing and projects
nothing; turning elements into buildings and roads is a later step.

```python
from orss.osm import read_osm

extract = read_osm("area.osm")  # or .osm.pbf, or an Overpass JSON file
print(len(extract.ways), extract.timestamp, extract.attribution, extract.licence)
print(extract.report())  # what is missing; empty for a complete extract
```

## What is read

| Format | Accepted |
|---|---|
| OSM XML (`.osm`) | `<osm>` from the OSM API, editors such as JOSM, and Overpass `[out:xml]` |
| Overpass JSON | `[out:json]` with `out body`, `out geom` or `out center` |
| PBF (`.osm.pbf`) | raw and zlib blocks, plain and dense nodes, `LocationsOnWays` |

`LocationsOnWays` is used: its locations become node positions, as with `out geom`. A PBF file
that requires any feature other than `OsmSchema-V0.6` and `DenseNodes` is refused by name,
history files (`HistoricalInformation`) included, as are blocks compressed with lzma, bzip2, lz4
or zstd. A way location written as undefined (2147483647, as libosmium does for a node it does
not have) is a missing node. Packed columns given in several pieces are joined. A PBF file cut
exactly between two blocks cannot be told from a whole one. The reader is built from the
published format and is **not yet checked on a real file**.

The formats are described on the OSM wiki pages
[PBF Format](https://wiki.openstreetmap.org/wiki/PBF_Format),
[OSM XML](https://wiki.openstreetmap.org/wiki/OSM_XML),
[Overpass QL](https://wiki.openstreetmap.org/wiki/Overpass_API/Overpass_QL) and
[Elements](https://wiki.openstreetmap.org/wiki/Elements), and in the Overpass
[output formats](https://dev.overpass-api.de/output_formats.html).

The result (`OsmExtract`) holds nodes, ways and relations by id, with tags, members, the bounds
the file declares, the time the data was current, the generator and the file's copyright note.
Ids may be negative. Version, changeset and user of an element are not kept; a version is used
only to refuse two copies of one element that state different ones. A declared box whose `min_lon_deg` is above its `max_lon_deg` crosses the antimeridian; `bounds()`, computed
from the positions held, does not wrap. Extracts can be pickled. Their mappings are safe against
ids chosen to collide; a `dict` or `set` that you build from an untrusted file's ids is not.

Tag values and other text come from the file and can hold control and bidirectional
characters. Escape them before showing them, and never use them raw in file names or paths.

- **Missing data is normal.** Ways with absent nodes and relations with absent members are kept
  as written and counted (`report()`); nothing is filled in.
- Elements marked deleted (`visible="false"`, or `action="delete"`), nodes without a position,
  and ways or relations with no references, tags, centre or points are left out and counted.
- With `out ids geom` and `out tags geom` a way has points but no node ids
  (`OsmWay.geometry`). `OsmExtract.member_positions` finds a member's points wherever they are.
- With `out geom`, node positions given inside ways and node members become nodes (without tags,
  unless the node is also listed). Points of a way member whose way is not listed stay on the
  member (`OsmMember.geometry`); a member with no point at all has none. Two different
  positions for one node are refused.
- An element may be printed more than once, as in the common Overpass query
  `out body; >; out skel qt;`. Copies are merged and counted: what one leaves out (position,
  references, members, tags, centre, geometry) is taken from the other. Copies that state
  different values, or of which only one is deleted, are refused, naming the id and what differs.
- An Overpass reply with a `remark` or `error` (for example a timeout) is refused, because data
  may be missing.

## Features of a scene

`features_from_extract(extract, LocalFrame(lat, lon))` gives buildings (and `building:part`),
roads and paths, areas (parking, paved, grass, wood, leisure, other land use), water areas and
water lines, trees and tree rows, barriers (hedge, wall, fence) and standing things mapped as
nodes (towers, masts, power poles and pylons, street lamps, traffic signals, signs, bins,
benches, bicycle stands, hydrants, gates, bollards), in metres east and north of the frame's origin. Each keeps
its element's kind, id and tags, and `layer`, `level`, `tunnel`, `bridge`, `covered` and
`underground`. Only what a tag states is set; anything else is `None`.

- **Ground.** Also swimming pools (water), sand, beach, wetland and `landcover`; a canal with
  `area=yes` is water. An element can be several things, listed ground first: `landuse=residential`
  with `natural=wood` is both. `building` and `building:part` on one element are one building.
- **Not there.** `highway` or `building` values such as `proposed`, `construction`, `razed` or
  `disused` build nothing. Closed `highway=services`, `rest_area` and `platform` are paved areas.
- **Positions** more than 50 km from the origin are left out and named; the extract is refused
  only if nothing is nearer. Extracts that cross the antimeridian work.
- **Selection.** `select_m=(min_x, min_y, max_x, max_y)` keeps the features that touch the
  rectangle, leaves their shapes alone, and reports only what reaches it. Cutting areas to the
  scene is the scene builder's job.
- **Outlines** are closed ways and `type=multipolygon` relations (a multipolygon is an area, so
  its `highway` is paved). Member ways are joined by shared node ids (by position where the file
  gives no ids); nodes at one position are one. Rings that touch at a node are split there; a
  side that two member ways share is counted even-odd, so that two adjoining holes are one.
  Which ring is a hole follows from nesting, and roles that contradict it are reported. Member
  relations are not read.
- **Tags of a multipolygon.** What only an outer way says (height, levels, layer, name...)
  belongs to the outer ring the way is on, if it says the same thing as the relation or nothing;
  the relation's own tags come first. If the outer rings differ in what they are or in such tags,
  each makes a feature of its own (`Source.index` numbers them); else they make one. Where the
  relation's tags are on the ways (the old style), each ring says what it is. An outer way is not
  drawn again as the same thing with the same value; anything else on it makes its own features.
- **Repaired or contradictory**, in `Features.notes`: joined nodes, shared sides, rings under
  0.01 m² dropped, outer ways that differ, `min_height` not below `height`.
- **Left out and named** in `Features.skipped`: outlines that are not closed, cross themselves,
  run along an edge twice within one way, touch without a shared node, enclose nothing, or have
  missing members or nodes. A road or water line with missing nodes keeps its unbroken
  stretches. For complete multipolygons, query with `out geom;` or recurse down the relation
  (`(._;>;); out body;`). `Features.unused` counts the other elements with a tag for something
  physical, by tag, so that `report()` says what is not in the scene.
- A closed `highway` is a line (a roundabout), and an area only with `area=yes` or
  `place=square`.
- **Lengths** are read from `3.5`, `3.5 m`, `3,5`, `1.5 km`, `10 ft`, `12'6"`, `yd`, `mi` and
  `nmi`. Zero, values beyond reason (buildings above 1 000 m, more than 200 levels, roads wider
  than 200 m) and other text are counted once per element, with examples, and left `None`.
  `building:levels` is not turned into a height.
- **Heights.** `height` is to the top, roof included; `min_height` is counted from the ground,
  not from the building's foot or floor.
- `parking=multi-storey` and `rooftop` are marked on parking areas.
- `type=building` relations are not read; the outline way carries the building.

## Checked against real files

OSM XML has been read from one real Overpass extract (`tests/osm/test_external.py`, run with
`ORSS_OSM_EXTRACT` set). PBF has **not been read from a file that other software wrote**; the
same extract written by the tests' own encoder reads back equal to the XML. Overpass JSON is
**not yet checked on a real reply**: it is tested only on hand-written fixtures that follow the
public documentation.

## Limits

A file is untrusted. Any document type declaration is refused, so no entity can be declared.
Text files must be UTF-8 and uncompressed. The limits are constants in `orss.osm.limits`, each
with its reason: file size 256 MiB, 2 million elements, 8 million references, 4 million tags,
1 000 tags per element, 1 024 characters per text, 10 000 nodes per way, 50 000 members per
relation, 33 million characters of distinct text, bounds on the size and nesting of one XML tag
or JSON element, and for PBF 64 KiB per block header, 32 MiB per block, 512 MiB inflated in all
and a budget of decoding work (`MAX_PBF_FIELDS`), which bounds the time a small crafted file
can take to about a minute.

A PBF file is compact: about 35 MB of real data already reaches the limit of 2 million elements.
Features have their own limits: 2 million positions, 1 million edges of areas and a budget of
crossing tests, so that the worst case takes about a minute or two and about 1 GB.

For a larger area, cut it down first, to a smaller box or to the kinds of thing you need, with
a tool that reads PBF (for example `osmium extract` or `osmium tags-filter`).

Reading OSM XML holds the elements only. Reading Overpass JSON also holds the file itself once.

## Building a scene

`orss.services.osm_scene.scene_from_extract(extract, bbox, seed, options)` returns an editable
scene document and a report; command line and Studio come later. The same input and seed give
the same scene. Ground, roads, buildings and car parks are built; vegetation comes next.

```python
from orss.osm import read_osm
from orss.services.osm_scene import scene_from_extract

extract = read_osm("extract.xml")  # a saved extract of the place
built = scene_from_extract(extract, (52.1158, 5.1303, 52.1199, 5.1370), seed=7)
pathlib.Path("scene.json").write_text(json.dumps(built.document))  # then: orss check scene.json
```

(With `import json, pathlib`; the box is south, west, north, east in degrees, and `built.report`
lists what was assumed and what was left out.)

- The origin is the centre of the bbox. Every feature that touches it is kept, buildings whole.
  Tunnels and underground parts are not drawn, and are reported.
- The ground is flat and painted in layers: land use, what is assumed around buildings, parks
  and gardens, green and paved areas, pitches and playgrounds, water (dark green-brown, drawn),
  pavements, paths and roads with their wear (cracks only for ground pixels up to 0.1 m).
  A playground with no mapped surface is tiles, grass and a little sand.
- Where the map says nothing (`unmapped_ground="auto"`): a gap up to 15 m between paving and a
  building, or enclosed by paving, takes the paving beside it; ground within 15 m of a
  commercial building is a yard; within 12 m of another building, garden; the rest rough grass
  with bare soil. Its edges are smoothed outlines. All of it is named as assumed.
- A kerb 0.12 m wide lies round water areas and where mapped grass meets mapped paving; water
  areas have a darker rim.
- Hedges are solid clipped volumes, 0.8 m wide and 1.2 m high where the map gives neither; they
  stop at buildings, water and cars.
- Mapped trees, tree rows, hedges and street lamps stand at their places (lamps mapped on a
  road's centre line are counted and left out). Assumed: trees in woods and gardens and, with
  `assume_planting`, a strip between rows of bays that touch back to back. No car or stem
  stands on another, in water or in a building. Walls, fences and other standing things are
  not built yet, and are counted. Trees are the finer model level at every pixel size; a
  repeated model is stored once. Where there are more objects than a scene holds, the assumed
  trees are thinned, and the report says by how much.
- Buildings are solids. A house with no mapped roof shape gets a gable with tiles of one colour
  per row (`pitched_roofs`); other roofs are flat. Where the map gives no height, level count or material,
  one is assumed (`services/osm_scene/assumptions.py` holds every value with its basis; widths
  and heights can be changed in `BuilderOptions`) and the report counts it. Metal roofs have
  sheet joints 1 m apart (assumed) and a weak grime along their edges; the roof of an
  industrial or shop building, or of one in commercial or industrial land, is light metal, 65 % paint and 35 % dust (granite, as a stand-in).
  Rooflights and roof plant are not mapped, and none are drawn.
- Asphalt is worn: the bitumen surface `slum:A008`, the most neutral aged-asphalt spectrum of
  the pack, with 40 % of its area exposed stone (a neutral granite). Both are measured; the
  share is assumed.
- Parking areas on the ground get bays along the mapped service roads inside them (else
  assumed rows along the longest side), Dutch bay sizes, limited by `capacity` and turned by
  `orientation`, and cars (`BuilderOptions.occupancy`, default 0.5; rows nearer the door
  fuller). The bays, lines, drips and cars are invented, not mapped, and the report, the provenance and the scene's description say so. Vehicle
  models come from the asset library given to the builder, else boxes.
- `provenance` in the scene names the source, licence and extract time, and for each object and
  ground layer its element ids and assumed properties. It changes neither the image nor the
  input hash, and is credited in the products. Heights the map does not give are counted in the
  run's key warnings.
- A scene beyond the limits gives up detail and says so, else it is refused: use a smaller
  bbox. Too costly to evaluate: outlines and lines simplified (shared corners kept), then the
  land use under the assumed ground, the roads' patches, kerbs by grass and the rest of the
  wear. Too large: the assumed trees, the pitched roofs, the element ids, then the outlines. About 3 500
  plain houses fit one scene (without their gardens' trees). Any other failed check is an
  error naming the element.

## Attribution and licence

OpenStreetMap data is © OpenStreetMap contributors and available under the
[Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Every
`OsmExtract` carries `attribution`, `licence` and `licence_url` so that they can travel with
what is made from it. What the licence asks of a particular product is for its user to decide
(see [ADR-0003](adr/0003-georeferencing-and-terrain.md), section 7).
