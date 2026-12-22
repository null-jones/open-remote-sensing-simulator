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
history files (`HistoricalInformation`) included, as are blocks compressed with lzma, bzip2,
lz4 or zstd. A PBF file cut exactly between two blocks cannot be told from a whole one.
The reader is built from the published format and is **not yet checked on a real file**.

The formats are described on the OSM wiki pages
[PBF Format](https://wiki.openstreetmap.org/wiki/PBF_Format),
[OSM XML](https://wiki.openstreetmap.org/wiki/OSM_XML),
[Overpass QL](https://wiki.openstreetmap.org/wiki/Overpass_API/Overpass_QL) and
[Elements](https://wiki.openstreetmap.org/wiki/Elements), and in the Overpass
[output formats](https://dev.overpass-api.de/output_formats.html).

The result (`OsmExtract`) holds nodes, ways and relations by id, with tags, members, the bounds
the file declares, the time the data was current, the generator and the file's copyright note.
Ids may be negative. Version, changeset and user of an element are not kept.

- **Missing data is normal.** Ways with absent nodes and relations with absent members are kept
  as written and counted (`report()`); nothing is filled in.
- Elements marked deleted (`visible="false"`, or `action="delete"`), nodes without a position,
  and ways or relations with neither references nor tags are left out and counted.
- With `out geom`, node positions given inside ways and node members become nodes (without tags,
  unless the node is also listed). Points of a way member whose way is not listed stay on the
  member (`OsmMember.geometry`). Two different positions for one node are refused.
- An element may be printed more than once, as in the common Overpass query
  `out body; >; out skel qt;`. Copies that agree are merged and counted: same position (node) or
  same references or members (way, relation), and tags (and centre, member geometry) equal or
  absent on one side. Copies that contradict each other are refused, naming the id and what
  differs.
- An Overpass reply with a `remark` or `error` (for example a timeout) is refused, because data
  may be missing.

## Checked against real files

OSM XML has been read from one real Overpass extract (`tests/osm/test_external.py`, run with
`ORSS_OSM_EXTRACT` set). PBF has **not been read from a file that other software wrote**; the
same extract written by the tests' own encoder reads back equal to the XML. Overpass JSON is **not yet checked on a real reply**: it is tested only
on hand-written fixtures that follow the public documentation.

## Limits

A file is untrusted. Any document type declaration is refused, so no entity can be declared.
Text files must be UTF-8 and uncompressed. The limits are constants in `orss.osm.limits`, each
with its reason: file size 256 MiB, 2 million elements, 8 million references, 4 million tags,
1 000 tags per element, 1 024 characters per text, 10 000 nodes per way, 50 000 members per
relation, bounds on the size and nesting of one XML tag or JSON element, and for PBF 64 KiB per
block header, 32 MiB per block and 2 GiB inflated in all.

Reading OSM XML holds the elements only. Reading Overpass JSON also holds the file itself once.

## Attribution and licence

OpenStreetMap data is © OpenStreetMap contributors and available under the
[Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Every
`OsmExtract` carries `attribution`, `licence` and `licence_url` so that they can travel with
what is made from it. What the licence asks of a particular product is for its user to decide
(see [ADR-0003](adr/0003-georeferencing-and-terrain.md), section 7).
