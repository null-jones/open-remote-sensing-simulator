# Large scenes: what today's code costs, and what tables would (WP-2.11a)

Measured 2026-12-22 on main at 3e5207f. Apple M2, 8 cores, 24 GB, shared: load average about 30,
so **processor seconds** are given (one thread); waiting time was about 2 to 3 times as long.
Each figure is one run, not a mean: read them as "about". The design that uses them is
[docs/development/design/large-scenes.md](../../docs/development/design/large-scenes.md).

```bash
spikes/large-scenes/run_all.sh /some/new/scratch/directory   # about ten minutes, 1.3 GB at most
```

`lift_limits.py` copies `src/orss` to the scratch directory and lifts the limits there; the library
is not changed. Scenes are made up: vehicle-sized boxes, or four-corner extruded polygons
("houses"), on a jittered grid, seeded, without meshes, layered ground or measured spectra.

## A document that lists every object

| Processor seconds | 1,000 boxes | 5,000 boxes | 50,000 boxes | 1,000 houses | 5,000 houses | 50,000 houses |
|---|---|---|---|---|---|---|
| YAML text, MB | 0.23 | 1.14 | 11.5 | 0.29 | 1.45 | 14.8 |
| Values (limit 200,000) | 19,021 | 95,021 | 950,021 | 22,021 | 110,021 | 1,100,021 |
| Read YAML | 0.19 | 1.2 | 11.8 | 0.20 | 1.2 | 15.1 |
| Read the same as JSON | 0.04 | 0.24 | 2.3 | 0.04 | 0.20 | 2.1 |
| Validate | 0.03 | 0.15 | 2.1 | 0.24 | 1.2 | 12.8 |
| Content hash (canonical text) | 0.13 | 0.59 | 7.0 | 0.13 | 0.68 | 9.0 |
| Input hash of a run | 0.01 | 0.05 | 0.7 | 0.01 | 0.08 | 0.8 |
| Geometry checks, no camera | 0.01 | 0.02 | 0.5 | 0.21 | 1.0 | 11.3 |
| Compile for today's renderer | 0.02 | 0.11 | 1.1 | 0.39 | 1.8 | 18.9 |
| 3D view | 0.06 | 0.48 | 4.5 | 0.98 | 5.7 | not run |
| 3D view: description, MB | 0.35 | 1.7 | 17.4 | 0.38 | 1.9 | |
| 3D view: GLB, MB | 0.12 | 0.62 | 6.2 | 0.92 | 4.6 | |
| Highest memory after validating, MB (about 160 to 190 before reading) | 169 | 231 | 893 | 171 | 239 | 964 |

## The same in a project, today's limits, 5,000 objects

| Processor seconds | Boxes | Houses | Scene validated |
|---|---|---|---|
| Save | 2.1 | 3.6 | 1 time |
| Open (`get_document`) | 1.7 | 2.8 | 1 |
| Change the material of **one** object | 10.3 | 17.9 | 4 |
| Check a run | 4.3 | 9.8 | 3 |
| Plan picture | 0.9 | 7.6 | |
| Labels of 20 vehicles in a 2048 x 2048 mask | 0.23 | | |

## Scatter: a rule instead of a list

| Processor seconds | 5,000 | 50,000 | 200,000 |
|---|---|---|---|
| Random, 6 m apart: validate (places everything) | 0.16 | 1.9 | 8.4 |
| Random: place again for use | 0.12 | 2.0 | 8.0 |
| Rows: validate | 0.16 | 1.4 | 6.0 |
| Rows: place again | 0.12 | 1.6 | 6.5 |
| Geometry checks of the copies, random | 0.02 | 0.2 | 0.9 |
| Highest memory, random, MB (92 before) | 107 | 243 | 683 |

**Trees among houses are the slow case**, because every try is compared with every obstacle:

| Trees | Houses | Today | With a 20 m grid (`try_obstacle_index.py`) |
|---|---|---|---|
| 2,000 | 2,900 (today's limits) | 7.1 (8.3 with the rest of validation) | |
| 2,000 | 5,000 | 13.8 | 1.4, the same trees |
| 20,000 | 8,000 | not run; about 220 by proportion, and over `MAX_CHECKS` | 6.7 |

## The same objects as a table

One row an object: kind, x, y, z, heading, scale, id.

| | 5,000 rows | 50,000 | 200,000 |
|---|---|---|---|
| CSV, MB | 0.19 | 2.0 | 8.4 |
| Parquet (zstd), MB | 0.10 | 1.1 | 3.9 |
| Read CSV, s | 0.001 | 0.015 | 0.04 |
| Read Parquet, s | 0.04 | 0.06 | 0.07 |
| Check every column, s | under 0.001 | 0.006 | 0.04 |
| SHA-256, s | under 0.001 | 0.001 | 0.006 |
| Overlap search on arrays, 9 m apart, s | 0.004 | 0.06 | 0.25 |
| The same 3 m apart (675,000 near pairs), s | | | 2.4; 540 MB more memory |

Outlines as a CSV with a WKT column, nine corners each:

| | 8,000 outlines | 50,000 |
|---|---|---|
| CSV, MB | 1.3 | 8.7 |
| Read and parse, s | 0.04 | 0.26 |
| Check that rings are valid (`make_polygon`, as today), s | 2.9 | 19.2 |

## What follows

1. The cost is the text and the model per object, not the number of objects: 200,000 rows read and
   check in about 0.1 s, 50,000 listed objects in 14 s.
2. One edit reads and validates the scene four times.
3. The overlap search is already good enough for 200,000 objects.
4. Trees among houses need an index before any limit is raised.
5. CSV reads as fast as Parquet at these sizes and is twice as large.

## Not measured

Meshes, layered ground and terrain in large scenes; the Studio's editor and 3D view in a browser;
rendering; hostile tables. The 200,000-object rows are regular scenes, not real places.
