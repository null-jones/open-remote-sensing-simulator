# Large scenes (WP-2.11a)

Accepted, 2026-12-22 (orchestrator). The document and service side of scenes with up to 200,000 objects. Ray
tracing and memory of the renderer are WP-1.16, tile-wise assembly is WP-1.17. Measurements:
[spikes/large-scenes/RESULT.md](../../../spikes/large-scenes/RESULT.md) (processor seconds, busy M2).

## In short

A scene document stays short. It holds what people decide: rules, kinds of object, materials,
exceptions. Many similar objects come from a **rule** (`scatter`, which exists) or from a **table**
beside the document (new, CSV, named with its hash). Both become the same arrays in memory. The
document's own limits (4 MiB, 200,000 values, 5,000 listed objects) **stay**.

## Where today's limits come from

| Limit | Reason | What it costs |
|---|---|---|
| 4 MiB, 200,000 values | Safety: small texts become large objects | 50,000 boxes: 11.5 MB of YAML, 12 s to read, 0.7 GB |
| 5,000 objects | A stand-in until instancing | One small edit at 5,000: 10 s (boxes), 18 s (houses), as it validates the scene 4 times |
| 60,000 outline corners | Each outline is checked for crossings | 0.36 ms an outline of 9 corners |
| Scatter work | Every try is compared with every obstacle | 2,000 trees among 2,900 houses: 7 s, at every validation |
| 20,000 corners in a ground mask | They are text in the document | A 2 km town needs more, scaling from 600 m of Utrecht (a guess: about 30,000) |
| 20 million triangles | The renderer copies every instance | For repeated models WP-1.18, then WP-1.16c; not here |
| Studio 3D view | A description per object | 0.35 kB each: 70 MB at 200,000 |

Hashing, provenance hashes and the overlap search are not the problem: 200,000 rows hash in 6 ms,
and their overlap search takes 0.25 to 2.4 s.

## How to describe a large scene

| Choice | For | Against | Verdict |
|---|---|---|---|
| Documents that include others | Splits the text | Same cost in total; revisions, patches, ids and hashes over several files; two grounds cannot be merged (64 layers, a worn car park uses 27) | No |
| Tables | 200,000 rows read and checked in 0.1 s; stable ids; from any GIS | One more file to keep | **Yes**, for mapped or measured places |
| Rules | A few lines people and models can edit; repeatable from a seed | Single objects are hard to address | **Yes**, extend `scatter` |
| Recipes or map builders run at run time | Shortest text | New ORSS code would change old scenes | No: they write documents and tables |
| Blocks reused in several places | Terraces, piers | Needs two-level instancing and ids; a mesh or rows do most of it | Not now |

**CSV, not Parquet.** People, models, spreadsheets and QGIS open it, and differences can be read. It
is not compressed, so the size on disk limits memory: no decompression bombs. It reads as fast and
is twice as large (8.4 MB for 200,000).

### The document: rules, tables and changes

```yaml
scatter:
  park_trees:                       # a rule
    density_per_ha: 60
    region: {type: rectangle, center_m: [0, 0], size_m: [2000, 2000]}
    on: [wood_floor, grass]         # new: only where these ground layers show
    not_on: [roads, water]          # new
    min_spacing_m: 5
    choices: [{geometry: {type: mesh, path: assets/tree/oak.glb}, material: leaves, semantic_class: tree}]
    changes:                        # new: exceptions
      - {id: "0042", at_m: [112.4, -38.1], remove: true}
  vehicles:                         # a table of places
    layout: {type: table, path: tables/vehicles.3f9a21c07b5e4d18.csv, sha256: 3f9a21c0…}
    choices:
      - {name: van, geometry: {type: mesh, path: assets/van.glb}, material: white, semantic_class: vehicle}
  buildings:                        # a table of outlines
    layout: {type: table, path: tables/buildings.b07c55e19a2d4f60.csv, sha256: b07c55e1…}
    choices:
      - {name: house, geometry: {type: outline}, slots: {walls: brick, roof: tiles}, semantic_class: building}
    changes:
      - {id: w20114, top_m: 24}
```

`tables/vehicles.….csv`, and `tables/buildings.….csv`:

```
id,choice,x_m,y_m,heading_deg
a1,van,12.31,-4.2,87.5
```
```
id,choice,outline,top_m,assumed
w20114,house,"POLYGON ((1.2 3.4, 11.2 3.4, 11.2 9.9, 1.2 9.9))",6.1,height
```

A ground mask names a table the same way: `{type: inside_areas, table: {path, sha256}, kinds:
[road]}`, with rows of `POLYGON` or `LINESTRING` and `width_m`. This is the file ADR-0002,
Amendment 1 asks for.

- **`on` with a density** thins: places are drawn over the whole region and dropped off the layer,
  so the density holds without working out areas. A soft-edged layer bounds where it covers at least
  half; what of a copy stands on the ground (its lowest 0.5 m) is judged.
- **Tables are never changed in place.** The file name holds the first 16 digits of its hash. An
  edit writes a new file and changes the document, so every old revision still finds its table, as
  with assets today. No change to the project store.
- **Names** stay `<entry>-<id>`; instance ids are given as today.

### Hand edits

- **A rule expanded again** gives the same copies. `changes` are applied afterwards and move no
  other copy. A change to a rule's copy holds `at_m`, where the copy stood. If the rule was edited
  and copy 42 is now more than 0.5 m from there, the change is **not** applied and a warning names
  it: it never hits the wrong tree.
- **A map built again** replaces its tables and ground, and keeps `changes`, `objects`, `materials`
  and `sun`. Table ids are OpenStreetMap ids, so changes still find their building; one that is gone
  is reported.
- **More than a few dozen changes:** `freeze` turns a rule into a table with the same names, ids and
  picture. There is no way back except an earlier revision.

A language model edits rules, kinds and changes, and never needs to read a table: it asks for a
summary or for objects in a box (below).

## Checks at 200,000 objects

The arithmetic is ready; loops over names are not. The report keeps its form (each problem counted,
a few named) and gains:

- **a summary by entry**: count, class, in view, problems, height range;
- **`query_objects`**: by entry, class, box or problem, at most 50 an answer with a cursor. MCP and
  HTTP adapt it. No answer ever lists all objects;
- a table counts as one entry for "outside the picture", which is reported, as for scatter today,
  only when most of the entry is outside;
- pairs of plants skipped before they are compared, as they are never reported (they took 540 MB);
- height conflicts use the seating of WP-2.9b on arrays. An outline is checked once per table hash.

## Truth labels

- Masks hold 32-bit ids: enough. Dataset PNG masks hold 16: number the instances **seen in the
  chip** from 1, with `instances.csv` beside them (number, id, name, class, pixels, box).
- The names of all instances are written into every product (5.3 MB at 200,000). Write
  `entry, first id, count` for rules, and names only for what is seen.
- COCO annotation ids are `image * 65536 + number`, the number being the chip's own (WP-2.11h):
  below 65536 they cannot collide, and they stay when a set grows, which counting up over a set
  would not give. `scene_instance_id` keeps the scene's.
- Labelling costs 11 ms a visible vehicle, as it scans the whole mask and all objects for each. One
  pass over the mask gives all boxes and areas.
- GeoJSON: outlines of what is in the image, in latitude and longitude, only when asked for.

## Studio: services only

1. The summary by entry replaces the list of objects; `query_objects` serves clicks and search.
2. Plan picture by box: far away a map of density by class, near the outlines.
3. 3D view: every object as an instanced box (about 25 MB at 200,000), real shapes inside a box round
   the point looked at, asked for again when it moves. No tile pyramid until this proves too slow.

## Safety

Tables come from strangers. In this order: path rule of meshes (no links), at most 32 MB, hash, exact
known columns, at most 250,000 rows and 1,000,000 corners a scene, no empty or non-finite numbers,
ranges as in the document, unique ids. WKT is read by a small strict grammar of our own, linear in
its length. Work on placing stays limited per scene. A refusal names file, row and column. Fuzzed.

## Compatibility

All fields are new and optional, so documents stay at version 0 and keep their content hash. **The
input hash of runs is at risk**: it is taken over all fields with their defaults, so every new field
changes it. Three fields on two open branches are already taken out by hand. The first step makes
this one rule and holds the hashes of all examples in a test.

## Needed from the renderer

- **WP-1.16:** instances as arrays (mesh number, position, heading, scale, instance id, material row),
  one copy of each mesh, 250,000 instances. A fixed number of dirt levels: today each dirty copy has
  a spectrum of its own.
- **WP-1.17:** tiles ask for "copies that touch this box", names and ids stay the scene's, and the
  labels of tiles merge by instance id.

On main today a scene stays within 20 million triangles, every copy counted: about 8,000 buildings
are no problem, 20,000 detailed trees are. WP-1.18 (instancing through Embree, under way) stores a
repeated model once and lifts this before the Rust core; its measured limits belong here when known.

## Satellite scenes: less detail, said openly

When a map scene is **built** for a pixel size, the builder simplifies outlines by up to a tenth of a
pixel and leaves out paths narrower than about a third of a pixel. The choice is made then and only
then: the pixel size is recorded with the scene, and the same scene is the same ground for every
sensor. A run names it: the pixel size the map was simplified for, beside its own, and that small
paths are missing.

## Use cases

| Case | Described by | Works after |
|---|---|---|
| 2 x 2 km town | Building and ground tables, vehicle table or rows, trees by rule | e; detailed trees also 1.18 |
| Forest, 200,000 trees | One rule | f, and 1.18 or 1.16c |
| Harbour, 10,000 containers | Rows; stacks as one kind with a height | f |
| Base or airport | Rules, tables, listed objects; car parks laid out by the builder | d, e |
| 10 x 10 km from space | As the town, simplified for the pixel (above) | f, 1.17; size is a guess |
| Hundreds of varied scenes | One site, many cameras, suns and seeds | k |
| Large car parks in generated datasets | Recipe layout `large`, made to the image (`car_park.fill_image`) | l |

## Steps

| Step | Content | Size |
|---|---|---|
| b | Read once, hashes held | small |
| c | Trees by ground layer and among buildings | small |
| k | Dataset chips from one site | medium |
| d | Tables of places | medium |
| e | Tables of outlines; the map builder writes them | medium |
| g | Changes and `freeze` | medium |
| f | Copies as arrays; 250,000 | large: split by consumer |
| i | Summary by entry and `query_objects` | small |
| h | Labels at size | medium |
| j | Plan and 3D view by box | medium |

In this order; k needs only b and WP-2.7, and can run beside c. **Soonest for the map builder:** c
(woods and street trees at a tenth of the time), then e (from about 3,500 to 20,000 buildings).
**Soonest for datasets:** k. After d and e, 20,000 objects in all are allowed; f raises that to
250,000.

## Do not build

Includes; blocks; recipes at run time; Parquet as a second format; a database; an editor for tables in
the Studio; a tile pyramid; higher limits on the document itself; merging hand edits into tables.

## A later step, not built: fewer live objects during an edit

In a warm patch of 5,000 boxes (WP-2.11b2), about half of the 1.6 to 2.1 CPU seconds is two full
passes of Python's garbage collector. The cache itself holds bytes, which the collector does not
follow; what it follows is the copies alive during the patch: the model, the filled-in document,
the patched data, the parsed data, and a second and third model unpickled from the cache. The
collector is left as it is (it is shared by the whole process). Fewer copies would help: keep a
scene's parsed data and line numbers apart from its model in the cache, so that the fast edit
unpickles no model, and let the "did anything change" test reuse the model the patch was
applied to. Not measured.
