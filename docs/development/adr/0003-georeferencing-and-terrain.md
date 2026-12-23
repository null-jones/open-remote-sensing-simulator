# ADR-0003: Georeferencing and terrain

| | |
|---|---|
| Status | Accepted, 2026-12-21 (WP-2.9a) |
| Affects | WP-2.9b, 2.9c, 2.10a, 2.10b; scene spec, renderer, run service, geometry checks, views |

A scene without terrain keeps today's code path and results.

## 1. Place and frame

**Decision.** `scene.origin` (WGS 84 latitude and longitude) ties the scene to Earth. x and y are **transverse Mercator coordinates centred on the origin, scale factor 1**: x east, y north, metres. z is **height in the DEM's vertical datum minus the elevation at the origin** (the *reference level*, recorded). Level ground stays level and +z is the vertical everywhere, so upright objects and the plane-parallel atmosphere stay consistent. Without `origin` the frame is today's abstract one; terrain requires `origin`.

With R = 6371 km and d the distance from the origin:

| d | Scale error, at most d²/2R² | Grid north against true north, d·tan φ/R at 45° | Curvature drop d²/2R | Tilt of the true vertical d/R |
|---|---|---|---|---|
| 1 km | 0.01 ppm | 0.009° | 0.08 m | 0.009° |
| 10 km | 1.2 ppm | 0.09° (0.16° at 60°) | 7.8 m | 0.09° |
| 50 km | 31 ppm | 0.45° | 196 m | 0.45° |

The scale error grows with the easting distance from the central meridian and convergence with it too, so both columns are upper bounds for a point d away. The drop is not applied: it affects only long lines of sight (terrain shadows and occlusion). Sun angles are those at the origin. **Limits:** silent to 10 km half-width; warning from 10 to 50 km stating drop and tilt; refused beyond 50 km. A scene at |latitude| > 85° is refused: grid north departs quickly from true north there (1° at 10 km) and terrain there is untested.

**Rejected.** (a) UTM: scale error −400 to about +1000 ppm, grid north off by up to about 3°·sin φ, and a zone to choose. (b) Exact east-north-up through Earth-centred coordinates: correct curvature, but level ground falls away, the vertical varies across the scene, and z is no longer height; worth it only with a spherical atmosphere.

## 2. Heights

| Product | Horizontal | Vertical | Kind |
|---|---|---|---|
| Copernicus GLO-30 (DGED) | WGS 84 (G1150), geographic | EGM2008 orthometric (EPSG:3855) | surface model: **includes buildings and trees** [1] |
| USGS 3DEP 1 m (CONUS) | NAD83, UTM | NAVD88 | bare earth [2] |
| USGS 3DEP 1/3″ (CONUS) | NAD83, geographic | NAVD88 | bare earth [3] |

**Decision.** Keep DEM heights as given (orthometric) and record the datum; do not convert to ellipsoidal and ship no geoid model. The atmosphere wants height above sea level, which these are. Geoid and ellipsoid differ by up to about 100 m; this matters only when combining with ellipsoidal heights (GNSS tracks, SAR products), which is refused until a geoid grid is supported. With terrain, `origin.height_m` (ellipsoidal, `scene/spec/models.py:159`) must be absent; the reference level comes from the DEM. NAD83 and ETRS89 are treated as WGS 84 (offsets of about 1 to 2 m), and the run says so.

**Sensor altitude.** `platform.altitude_m` is the height **above the ground at the camera's target point**. The target moves to (x, y, T(x, y)), so nominal GSD holds there and flat scenes are unchanged. The run reports the range of height above ground and of GSD over the footprint (a 500 m sensor over 50 m of relief varies by 10%), and refuses a camera that is not above the highest terrain. (Amended in WP-2.9b-4: no margin is added. Nothing in the mesh rises above its highest post, so being above it is all the renderer needs; any margin would be an arbitrary number that refuses valid low flights. A frame that would see under the ground or past the mesh is refused separately.)

**Atmosphere.** Its surface is the **mean ground elevation over the image footprint**, and its sensor height is the camera's height above that mean. An explicit `surface_elevation_m` still wins, with the existing 200 m check.

**Rejected.** Altitude above the reference level: raising the origin's hill would silently change GSD and framing. Ellipsoidal heights throughout: needs a geoid model and then converting back for the pressure.

## 3. From grid to ground

**Geometry: a triangle mesh whose vertices are the DEM posts themselves**, transformed to the local frame (no resampling), two triangles per cell, fixed diagonal. Embree and Mitsuba trace it like any mesh. `TerrainSurface.height(x, y)` and `.normal(x, y)` use the same triangles, so what is placed on the ground meets the rendered ground exactly. Rejected: a height-field ray marcher (less memory, but a second intersector to prove); resampling to a regular local grid (smooths UTM and geographic data).

- **Registration.** Read `GTRasterTypeGeoKey`: PixelIsPoint puts the sample at the tie point, PixelIsArea (the default) at the cell centre. A half-cell error is 15 m at 30 m; test both.
- **Missing cells** (the nodata tag, or NaN) are never zero. Refused inside the needed area, unless the scene sets `fill_holes_m` (holes up to that width are filled from the surrounding posts by solving Laplace's equation, which is linear interpolation across a one-post gap and exact for a plane; recorded).
- **Units.** Metres only; another vertical unit in the GeoKeys is refused, and `elevation_unit` must be stated when the file names none.
- **File.** A local path plus SHA-256, checked before use. A cloud-optimised GeoTIFF is read locally; no HTTP range reads.
- **Crop** to the footprint and objects, plus a margin of min(relief / tan(sun elevation), 5 km) for shadows. Warn if terrain beyond the margin could still shade the image.
- **Thin** when over `max_triangles` (default 4 million: about 0.8 GB at the renderer's 200 bytes per triangle, `estimate_render`; measured in WP-2.9b-4 at 0.63 GB with the surface, and about 1,400 posts square): keep every k-th post and the last row and column at their true positions, each with the mean height of a window around it, shrunk symmetrically at the edges so planes and the outline stay. A `max_error_m`, if given, lets k grow while the error measured at every original post stays within it, and refuses a k that the triangle limit needs but that breaks it. Refuse a crop over 1 GiB decoded or 25 million posts. All reported. (Amended in WP-2.9b-3: block means would have put vertices at block centres, losing half a block on every side.)
- **Amendment (WP-2.9b-6): smooth ground.** Where the pixel is smaller than half the post
  spacing, the mesh follows a cubic surface through the posts (Keys, `a = -1/2`), with cells of
  two pixels or as fine as `max_triangles` allows; `elevation.surface: facets` keeps the flat
  triangles. This replaces the rejection above of upsampling: the facets of a 30 m grid are
  plain at 1 m pixels and are no truer. Overshoot is measured in
  [rendering.md](../../science/physics/rendering.md#terrain).
- **Amendment (WP-2.9b-6): the camera and the shadow margin.** The camera has only to be above
  the ground beneath it: a low camera in a valley is valid, and what a hill hides is traced. The
  margin is found post by post: ground within 5 km towards the sun is read, and the margin is the
  farthest post that stands at least its distance times tan(sun elevation) above the lowest ground
  in view. Where the sun is below atan(relief / distance read), ground farther off could still
  shade the image, and the run says below which elevation.
- **Beyond the mesh** there is nothing. A frame that reaches past it is refused with the distance. A ray to the sun or sky that leaves at the sides below the highest terrain is counted, and a note says so above 1%. (Amended in WP-2.9b-3 and 2.9b-4: the planned skirt, the edge heights carried outwards, cast false shadows, on up to 16% of points at 3 to 5 degrees of sun, and as ground it would have shaded and reflected light with heights and a material that nobody measured. It is not needed to hide the sky, which is already dark below the horizon. It has been removed.)
- **Pixels smaller than cells.** Facets stay flat: no smoothing, no invented relief. Above 4 pixels a cell the run says, for example: "elevation cells are 30 m, pixels 0.3 m (100 per cell): slopes and shadows are uniform over each facet; kerbs, ditches and banks narrower than 60 m are not in the ground". Rejected: bicubic upsampling, which overshoots, multiplies triangles and looks like detail that was not measured.

## 4. What assumes z = 0 today

Lines marked † are on `wp/1.13f-natural-fields` (a44c51f); the others on main (317d23b). Paths are under `src/orss/`.

| Where | Assumption | Becomes |
|---|---|---|
| `render/tracer.py:176,186,195`† | endless plane z = 0 with normal +z | terrain mesh when present, instance id 0, ground material and class, `uv` = world (x, y); the plane stays otherwise |
| `render/tracer.py:413,427,512-513`† | a ray starting at z < 0 is blocked | **dropped** with terrain; else all ground below the reference level is in shadow |
| `render/tracer.py:349`†, `render/renderer.py:209,222`† | scene top and local origin from objects | include terrain bounds |
| `render/camera.py:59`†, `services/geometry/camera.py:101` | target at z = 0 | target on the terrain |
| `services/geometry/camera.py:125-138` | pixel-to-ground by plane intersection | intersect `TerrainSurface`; footprint, pixel size and summary follow |
| `render/renderer.py:113`†, `tracer.py:795`†, `services/run/pipeline.py:234`† | `height` layer is z | height above local ground; add `ground_elevation_m` |
| `services/run/plan.py:89`† | image extent from nadir GSD | from the terrain footprint |
| `instrument/params.py:263` | GSD/H from one altitude | unchanged: nominal at the target |
| `scene/spec/models.py:461,588,797` | `translation_m` z and `z_m` are heights above the plane | heights above local ground; `FlatGround` gains a sibling `TerrainGround` |
| `scene/scatter.py:93,449` | rest height over z = 0 | the same, over the terrain, applied after expansion |
| `scene/recipes/car_park.py:882,900,955,994` | absolute z | unchanged, now read as above ground; long kerbs are split so they follow it |
| `scene/layered.py:389`, `scene/spec/surface_checks.py:165`, `render/layered.py:69`† | footprints and fields in (x, y) | unchanged, see below |
| `services/geometry/checks.py:141,191,358` | below ground, floating, camera height against 0 | against T under the footprint |
| `services/geometry/plan.py:133,303` | ground is one colour | hill shade, contour lines, elevation range |
| `scene/recipes/preview.py:124,141` | preview over a plane | hill shade underneath |
| `services/geometry/sun.py:19`, `services/atmosphere.py:170,196-204` | origin height is ellipsoidal and stands for sea level | DEM elevation |
| `services/specs/acquisition.py:98,313` | "above the ground plane"; one elevation check | wording; checked against the footprint mean |
| `render/assembly.py:260`† | surroundings flat, open, Lambertian | kept, and reported as such with terrain; the image-mean environment already includes terrain |
| `wp/2.3b`: `services/scene3d/view.py:915-950`, `studio/src/scene3d/stage.ts:282` | ground and surround are flat quads | the same mesh, thinned for display; surround at edge height |

- **Surfaces, markings, paths** stay functions of horizontal (x, y): the same seed gives the same pattern with or without terrain, and abundances are plan-view shares. Along a slope θ they stretch by 1/cos θ (0.4% at 5°, 3.5% at 15°, 15% at 30°). Warn above 30°. Rejected: unwrapping along the surface, which has no distortion-free solution on a hill.
- **Placement.** New `seat`: `lowest` (upright, base at the lowest ground under the footprint; default for boxes and cylinders, so buildings cut into a hill and never float), `centre` (upright at the ground under the origin; default for meshes and spheres, as trees need) and `tilt` (rotated to the least-squares ground plane; vehicles, set by recipes). A group is seated as one rigid thing. Flat painted objects are draped: subdivided to the terrain posts. Rejected: tilt everything, which leans buildings and trees.
- **Amendment (WP-2.9b-5): a fourth value, `drape`** (built in 5b). The base and the top of an upright box or extruded polygon (kerb, wall, hedge) are cut at the mesh edges and follow the ground: an ordinary triangle mesh, about 10 triangles a metre of kerb on a 1.5 to 2 m mesh. Reason: `lowest` buries the uphill end of a long wall (6 m of fall over 100 m at 3.4°), and splitting it into level pieces leaves steps and gaps; "long kerbs are split" above is this. **Flat planes are not draped** (changed in 5b): flat paint is a layer of the ground's material, which needs no geometry and cannot fight the ground; a flat plane with `drape` is refused with that advice.
- **Amendment (WP-2.9b-5b): graded areas.** `ground.graded` levels the mesh under car parks and the like: a least-squares plane with its slope limited (default 5 %), banks to the natural ground (default 1 in 2). Reason: draped paint follows a 14 % hillside, which no car park does. It moves mesh posts only, so no tracer needs to know. Rejected: a slab object on the slope (its edges hang or sink, and the ground pokes through), and grading inferred from paint (not every painted area is built level).
- **Amendment (WP-2.9b-5b): `plinth`.** A building may instead stand with its floor at the median ground under it, on a plinth (walls only) down to the lowest ground; the ground rises against the uphill walls and heights count from the floor, unlike `lowest`. Reason: on a 13 % slope `lowest` leaves a tall blank wall downhill and no building is built so. The banks of graded areas have rounded shoulders and toes and a slightly irregular reach.
- **Amendment (WP-2.9b-5): the level of a building.** `lowest` is the exact minimum of the terrain under the footprint, for every shape, and heights are measured from it: OpenStreetMap's `height` is "the distance between the top edge of the building and the lowest point at the bottom where the building meets the terrain" [12]. `level_with` gives the parts of one building one such level.
- **Labels.** Instance, class and abundance come from the same paths and need no change.

## 5. Light on slopes, and one atmosphere height

**The decomposition stays valid.** `K_dir` is per unit irradiance on a plane normal to the beam, so incidence angle, self-shadow and cast shadow come from the traced geometry. `K_sky,j` integrates each sky basis over the directions actually visible, and light between slopes is in the paths. ADR-0001's corrected coupling closure does not assume a horizontal surface. A slope that faces the sun receives more than flat ground, so `K_dir` is **not** bounded by the flat-ground value ρ·cos θs/π (only by ρ/π at first bounce, plus what neighbouring slopes reflect): no check, clamp or test may assume it. Conditions: the anisotropic sky bases must be on (an isotropic sky is badly wrong on slopes), and terrain beyond the crop neither shades nor reflects.

**One surface height costs accuracy in path radiance and the two-way terms.** At-sensor radiance error when the atmosphere is computed for 500 m and the ground is at 0 or 1000 m, from the repository's discrete-ordinates backend (sun 30°, nadir, AOD 0.1 at the mean, aerosol scale height 2 km, no gases; sign positive for the lower ground):

| Sensor, reflectance | 400 nm | 550 nm | 870 nm | 1600 nm |
|---|---|---|---|---|
| Satellite, 0.05 | ±5% | ±3.5% | ±1.3% | ±0.4% |
| Satellite, 0.3 | ±0.6% | ±0.1% | ±0.2% | ±0.1% |
| 3 km airborne, 0.05 | ±10% | ±4.7% | ±1.3% | ±0.4% |

At AOD 0.3 the satellite dark-target case reaches 7%. **Gas bands are worse and were not computed.** If water vapour follows a 2 km scale height, ±500 m changes the column by −22% / +28%, several per cent in the 940 nm band; oxygen A depends on pressure (about ±6%). **Decision:** one height, and warn when footprint relief (1st to 99th percentile) exceeds 300 m, quoting this table. Later, assembly can interpolate two or three table sets by pixel elevation without re-rendering. Rejected: doing that now, before 2.9b measures the gas-band error.

## 6. Libraries

"Checked" says how; nothing was downloaded or installed.

| Candidate | Licence; what wheels carry | In `uv.lock` | Use |
|---|---|---|---|
| tifffile | BSD-3; needs only NumPy; without `imagecodecs` it has zlib, delta and PackBits, no LZW [4] | no | **adopt** for IFDs, GeoKeys, tile offsets |
| Pillow | MIT-CMU; the local macOS arm64 13.0.0 wheel has libtiff, liblzma, zlib-ng, libjpeg and others, no GEOS. Its LICENSE text mentions LGPL for xz's build helpers, not liblzma (my reading) | yes | **adopt** as the tile codec |
| imagecodecs | BSD-3; bundles many codec libraries, licences not listed on PyPI: **not confirmed** [5] | no | no |
| rasterio / GDAL wheels | GDAL bundled; GEOS (LGPL) inside, per the work package: **not inspected** | no | refused |
| pyproj | MIT; wheel contents **not confirmed** [6] | no | not needed |
| Own transverse Mercator (Krüger series; Karney 2011) | ours | — | **adopt**: WGS 84 and UTM, both directions |
| `json`, `xml.etree` (expat) | Python | — | **adopt**: Overpass JSON, OSM XML |
| Own PBF reader (protobuf wire format and `zlib`) [7] | ours | — | **adopt** |
| pyosmium (`osmium`) | BSD-2; source bundles libosmium and protozero, needs expat, zlib, bz2; wheel contents **not confirmed** [8] | no | fallback |
| lxml | BSD; static wheels, libiconv (LGPL) listed for Windows (search summary only) [9] | no | no |

- **GeoTIFF** (as built in WP-2.9b-2): tifffile reads the tags; deflate uses `zlib` and LZW uses Pillow's libtiff on the bytes alone, with byte order and predictors undone in NumPy. Wrapping typed tiles for Pillow, as first proposed, gives wrong values for big-endian compressed data and cannot read float64. Wheel contents: [geodesy note](../../science/physics/geodesy.md#libraries-for-elevation-files). Rejected: rasterio (licence); decoding whole files (a 10,812-square float tile is 470 MB).
- **Coordinates:** only geographic WGS 84/NAD83/ETRS89 and UTM input; other systems are refused with the advice to reproject. Rejected: pyproj until a user needs another system.
- **OSM XML:** refuse any DTD (entity expansion) and cap file size and element count; the PBF reader caps blob sizes as the format specifies.
- **Existing matter, outside this package:** the installed macOS SciPy wheel bundles `libquadmath`, which is LGPL. SciPy is already a dependency; the owner approved it as the one exception to the licence rule on 2026-12-21.

## 7. What OpenStreetMap scenes need (WP-2.10)

Interfaces only:

- `orss.geo`: `to_local(lat, lon)` and `from_local(x, y)`, vectorised, usable without any DEM.
- Polygons with holes in local metres. Reading (2.10a) keeps shapes whole and can only select those that touch a rectangle; the scene builder (2.10b) cuts areas to the scene when it paints them on the ground, and keeps a building whole or leaves it out (cutting one would make a false wall). Area surfaces (parking, lawns, water) and **roads are surface layers on the ground, evaluated in (x, y)**, so they follow any terrain with no geometry of their own (rejected: draped ribbon meshes, which fight the ground and complicate labels).
- Buildings: a new extruded-polygon geometry (own triangulation, no Shapely), seated `lowest`: walls reach the lowest ground under the outline, and the roof is the tagged height above it [12]. (Amended in WP-2.9b-5: the roof was to sit at the median ground height, which is not what the tag means; one rule holds for every polygon, mapped or written by hand.)
- `TerrainSurface.height`, `.normal` and footprint minimum and median.
- A warning when buildings or trees are placed on a surface model such as GLO-30, which already contains them; bare earth is preferred.
- **ODbL, stated neutrally.** OSM data is under the ODbL, which requires attribution and has share-alike terms for derivative databases [10]. The OSM Foundation's guideline treats rendered images as usually being produced works [11]. A generated scene document holds OSM geometry and tags; label layers and datasets can reproduce outlines. Whether any of these is a derivative database is for the owner, with legal advice if wanted. The design carries source, extract date, attribution and licence in the scene's metadata and each product's provenance.

## 8. Tests and packages

Renders use independent seeds (`SeedSequence`) and assert |z| < 5 **and** the stated tolerance.

| Test | Oracle | Tolerance and why |
|---|---|---|
| Tilted plane DEM, slopes 10° and 35°, several sun and slope azimuths | K_dir = ρ·max(0, cos i)/π, cos i = cos θ cos θs + sin θ sin θs cos Δφ; first bounce, isotropic sky: K_sky = ρ(1 + cos θ)/2 | 0.1% sun (exact on a plane; float32), 0.5% sky (Monte Carlo); one bounce, so the plane does not light itself |
| Triangular ridge of height H on flat ground | with δ the angle between the sun's azimuth and the ridge normal, the lee side is shaded only if the flank's slope α has tan α > cot θs / cos δ (steeper than the sun's elevation projected onto the plane across the ridge); the shadow then ends H·tan θs·cos δ from the point under the crest, measured across the ridge (H·tan θs along the sun's azimuth). Test δ = 0° and 50°, and one case with no shadow | each edge within one pixel: pixel coverage |
| Long straight valley, flat floor of width w, walls rising at β to height H | floor centre sky share = cos e, e = atan(H/(w/2 + H/tan β)); length ≫ H (2-D view factor) | 0.5% absolute; first bounce |
| Slopes of an analytic Gaussian hill sampled to a DEM | analytic gradient, and Horn's 3 × 3 differences computed in the test | error within cell × largest curvature, and falls at least as fast as the cell when halved |
| Projection | the EPSG 9807 worked example and PROJ's printed UTM output; distances against Vincenty written in the test | 5 mm (printed to 1 cm); 1.5 ppm below 10 km (the scale error is 1.2 ppm) |
| Registration, nodata, predictor | TIFF bytes built in the test, both raster types | exact values and positions |
| Flat DEM | the existing flat ground | radiance |z| < 5, labels equal away from edges |
| Atmosphere elevation | hand-computed footprint mean | 0.1 m |

Split by interface, so that readers and geodesy can be built beside the renderer (rejected: one package each for 2.9b and 2.10a, too large to review).

| Package | Testable outcome | Needs | Tier |
|---|---|---|---|
| 2.9b-1 Geodesy | `orss.geo`: transverse Mercator and UTM; projection test | — | A |
| 2.9b-2 Elevation reader | file to `ElevationGrid`: registration, nodata, units, datum, hash, limits; hostile files refused | — | B |
| 2.9b-3 Terrain surface | mesh, height and normal, crop, thin, fill; slope test | b-1, b-2 | A |
| 2.9b-4 Renderer on terrain | tracer, camera, height layers; plate, ridge, valley, flat tests | b-3, 1.10a | A |
| 2.9b-5 Scene and placement | `TerrainGround`, `seat`, drape, scatter, checks against T | b-3, 1.13c | A |
| 2.9b-6 Run | atmosphere and sensor heights, notes, provenance; measured gas-band error against relief | b-4, b-5 | A |
| 2.9c-1 Command line, HTTP, MCP | import, check and report a DEM | b-6 | B |
| 2.9c-2 Plan view | hill shade, contours, footprint on terrain; screenshot and Playwright | b-5 | C |
| 2.9c-3 3D view | terrain mesh and objects seated as simulated; screenshot and Playwright | b-5, 2.3b | B |
| 2.10a-1 OSM XML and JSON | elements from both, equal on one fixture; hostile files refused | — | B |
| 2.10a-2 PBF | equal to the XML of one synthetic fixture built from the specification | a-1 | B |
| 2.10a-3 Features | typed buildings, roads, areas, water, trees in local metres; multipolygons; attribution carried | a-1, b-1 | B |

## Sources

Read 2026-12-21. [1] dataspace.copernicus.eu, Copernicus DEM collection page. [2] catalog.data.gov, "1 meter DEMs, 3DEP". [3] catalog.data.gov, "1/3rd arc-second DEMs, 3DEP"; NAD83 from an archived NED page (search summary). [4] pypi.org/project/tifffile; `tifffile/_imagecodecs.py` on GitHub. [5] pypi.org/project/imagecodecs. [6] pypi.org/project/pyproj. [7] wiki.openstreetmap.org/wiki/PBF_Format. [8] pypi.org/project/osmium. [9] lxml.de and PyPI, via search. [10] opendatacommons.org/licenses/odbl/summary. [11] osmfoundation.org, "Produced Work – Guideline". [12] wiki.openstreetmap.org/wiki/Key:height and /Simple_3D_Buildings, read 2026-12-22.

Not verified: registration of the cloud-optimised GLO-30 distribution (reported half-cell confusion); compression of 3DEP files; the standard behind "1 to 2 m" datum offsets and "about 100 m" geoid height.
