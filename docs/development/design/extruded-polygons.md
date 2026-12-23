# Extruded polygons (WP-2.10b-3)

**1. Document form.** A new `geometry` of an object, `extra="forbid"`, coordinates in metres in the object's own frame:
```yaml
geometry: {type: extruded_polygon, outer_m: [[x, y], ...], holes_m: [[[x, y], ...]], base_m: 0.0, top_m: 6.2}
material: brick             # every face not named below
slots: {roof: clay_tiles}   # optional; names are exactly `roof` and `walls`; each may be a layered surface
```
- `holes_m` defaults to none, `base_m` to 0; `top_m` is required and at least 1 cm above `base_m`. `slots` is reused (today mesh-only): no new field, and material references, labels and per-slot surfaces already follow it.
- Transforms as for every shape: scale, rotate about the object origin, translate. No special case for tilts. Seating on terrain (2.9b-5) computes `base_m`/`top_m` or the translation; nothing here.
- Either winding; a repeated closing point is dropped. Limits per object: 2,000 points (outline + holes), 100 holes, 10 km wide, neighbouring points ≥ 1 mm apart; per scene 60,000 points (section 8: a point is three of the 200,000 values a document may have). The field is `outer_m`, as in the `inside_areas` mask; that mask ignores a hole outside its outline, a polygon refuses it. Checks spend at most a fixed amount of work on pairs of outlines and say how many pairs they left; pairs of convex four-corner shapes are computed together.
- Errors name the path and the remedy: `/objects/h3/geometry/holes_m/0/2: edge 2 of hole 0 (from point 2 at east 4, north 4) crosses or touches edge 1 of hole 1; rings may not cross or touch`.
- Objects only, not `scatter` choices (an outline is one place): `ScatterChoice` keeps today's union, so the schema says so.

**2. Triangulation** (`orss.scene.polygon`): own ear clipping, holes joined to the outline by a double edge; no dependency (`mapbox-earcut`, ISC, would add a C extension and tolerates invalid input silently).
- Predicates are exact int64 on a 0.1 mm grid of the absolute coordinates: same answer on every platform and for two neighbours. Vertices keep the given floats.
- Collinear points are kept (every point is a corner of a wall and of a cap triangle: no T-junctions). Duplicates, crossings, spikes and any contact between rings, a point included, are refused with ring, edge and position. 1 cm slivers work.
- No added points, so output is `n + 2h - 2` triangles, deterministic. Measured CPU: 4 points 0.4 ms; 100 points 6 ms; 2,000 points 0.3 s (check 0.2, clip 0.1), for a zigzag strip as for a circle: only the two neighbours of a cut ear are tested again. Rings that touch in one point are refused: OpenStreetMap multipolygons have such rings, so the map builder must repair or skip them.

**3. Closed and outward.** Outline is put counter-clockwise and holes clockwise, so one wall formula faces out of both; bottom and top vertices are shared. Tested: every edge used once each way; signed volume = area × height (positive only if outward).
- Terraced houses: coincident walls have identical corners; where heights match they are inside the union and unseen, where they differ only the taller wall's exposed part shows. Overlapping footprints with equal roof heights would z-fight in labels; the geometry check reports overlap.
- On the ground: the underside is kept (as a box has) and lies at z = 0 under the walls, where no ray from outside reaches it. Offsets are unchanged: a spawned ray starts 2⁻²⁰ × (1 + largest coordinate) off along the face normal (1 mm at 1 km); an object wins a tie with the ground within 1e-6 relative + 1 µm. Faces are flat-shaded (shading normal = face normal), so there is no smooth-normal terminator to shadow itself falsely. Re-run the shadow test after 2.9b-4 changes the tracer's offsets.

**4. Roofs.** Flat at `top_m`. A later optional `roof: {type: gabled, ridge_direction_deg, ridge_height_m}` is additive (absent = flat), `top_m` being the eaves. Not declared now.

**5. Figures and coordinates.** Footprint area = shoelace(outline) − holes; volume = area × height; wall area = perimeter × height; scale applies. Roof surface coordinates are (x, y), as on a box top. Wall coordinates are metres: u along the ring from its first point, v above the base (both offset by the first outline point, so neighbours differ); later facade detail maps use the same.
- Layers on the roof: evaluated at world (x, y), as today. Layers on walls: at (u, v), by a per-face flag (a three-line change at the tracer's `xy =`). Noise, patches, cracks and blend mean something there; markings, paths, located spots, `area` and masks are given in ground coordinates, so a surface using them on `walls` is refused.
- Plan view: the true outline with its holes, shadow = the outline swept along the sun. 3D view: the same triangles the renderer traces, walls and roof in their own colours; a layered roof is baked like a box top (layers on walls are refused for now). Geometry checks judge any pair with a polygon by ground covered (`scene/footprints.py`): boxes first, then outlines. Overlap = shared height > 5 cm and shared area > 0.5 m² (or, if less, 10% of the smaller footprint; 25% for a mesh); a shared wall covers none. Scatter keeps copies out of the outline, not its box.

**6. Files** (additive; one branch per concern where others are working):
- New: `scene/polygon.py`, its tests. `scene/spec/models.py`: `ExtrudedPolygon`, the object union, the `slots` rule, the corner total. `surface_checks.py`: roof footprint as a surface's area; the wall refusals.
- `render/scene.py`: one branch making a `TriangleMesh` per object. `render/geometry.py` + `tracer.py`: the wall flag (after 1.13h and 2.9b-4, which edit the same lines).
- `services/geometry/{instances,pairs,checks,plan}.py`, `scene/scatter.py`; `services/scene3d/{view,meshes}.py` (after 2.3e); `scene/layered.py` `_footprint`; `docs/guides/specs.md`, `docs/guides/projects.md`, `docs/openapi.json`. Nothing knows about OpenStreetMap.

**7. Checks.** (a) Box vs the same polygon: truth layers equal, radiance within 1e-6 relative (same seeds; triangles may split differently), same plan view, checks and 3D bounds. (b) Area and volume vs shoelace (done). (c) L-shaped building, sun at a chosen angle: ground pixels in shadow vs the swept outline computed in the test, edges within one pixel. (d) Furnace: all reflectances 1, no sun, uniform sky, roof, walls, courtyard and ground return the sky's radiance, |z| < 5 over `SeedSequence` seeds with enough bounces; and a grey case against the box.

**8. Measured.** At the 60,000-point limit, CPU seconds (validate / check / compile; peak 0.15 GB; a loaded machine): 3,000 × 20 points 2.6 / 2.4 / 4.4; 300 × 200 2.6 / 2.6 / 4.1; 30 × 2,000 6.0 / 6.0 / 8.4. A document holds 200,000 values, so with many small buildings that limit comes first: about 2,400 buildings of 20 corners (48,000 points). Two outlines of 1,992 corners touching all along: 0.4 s, 0.12 GB.
- No leak or speck at 0.1 m or 1 m pixels, coincident walls and ground contact included, with scene and aim at 0 or 5 km. When the *ray origin* (the image's centre) is 5 km away, the renderer's offset (5 mm there) partly shadows about 10 of 160,000 pixels of 0.1 m where faces meet; plain boxes do so in the same pixels, and the count follows `RAY_OFFSET`.
