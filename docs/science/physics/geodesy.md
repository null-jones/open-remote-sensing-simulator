# Geodesy: map projection, local frame, elevation files and terrain

Code: `orss.geo`. Design: [ADR-0003](../../development/adr/0003-georeferencing-and-terrain.md).

## Transverse Mercator

Krüger's series to sixth order in the third flattening `n = f / (2 - f)`, as given by
C. F. F. Karney, *Transverse Mercator with an accuracy of a few nanometers*, J. Geodesy 85,
475-485 (2011), [arXiv:1002.1417](https://arxiv.org/abs/1002.1417).

With latitude `phi`, longitude `lambda` from the central meridian and eccentricity `e`:

    tau    = tan(phi)
    sigma  = sinh(e atanh(e tau / sqrt(1 + tau^2)))
    tau'   = tau sqrt(1 + sigma^2) - sigma sqrt(1 + tau^2)          conformal latitude
    xi'    = atan2(tau', cos(lambda))
    eta'   = asinh(sin(lambda) / sqrt(tau'^2 + cos^2(lambda)))
    xi     = xi'  + sum_j alpha_j sin(2j xi') cosh(2j eta')          j = 1..6
    eta    = eta' + sum_j alpha_j cos(2j xi') sinh(2j eta')
    A      = a / (1 + n) * (1 + n^2/4 + n^4/64 + n^6/256)
    E      = FE + k0 A eta
    N      = FN + k0 A (xi - xi_0)                                   xi_0: xi at (phi_0, 0)

The inverse subtracts the same form with coefficients `beta_j` and recovers `tau` from `tau'`
by Newton's method. Grid convergence (bearing of grid north, clockwise from true north) and
point scale follow from the derivatives of the series (equations 23-26 of the paper).

**Validity.** Errors below 5 nm within 3900 km of the central meridian (Karney); points
further off are refused. The coefficients are for ellipsoids like the Earth's.

## Frames

| Frame | Central meridian | Latitude of origin | k0 | False easting, northing (m) |
|---|---|---|---|---|
| `LocalFrame` | the origin's | the origin's | 1 | 0, 0 |
| UTM zone z | 6z - 183 | 0 | 0.9996 | 500 000, 0 (north) or 10 000 000 (south) |

The local frame refuses origins beyond 85 degrees of latitude. UTM is defined from 80 S to
84 N; the Norway and Svalbard zone exceptions of the military grid are not applied.

In the local frame the grid exceeds true distance by at most `d^2 / (2 R^2)` of itself at
`d` from the origin: 1.2 parts in a million at 10 km. Grid north differs from true north by
about `x tan(phi) / R` at `x` east of the origin.

NAD83 and ETRS89 coordinates are used as WGS 84; the difference, of the order of a metre,
is not corrected.

## An image on a map

Code: `orss.geo.mapgrid`, `orss.services.run.georeference`. A run of a scene with an origin writes
a transverse Mercator coordinate system and a six-number pixel transform, pixel (0, 0) being the
outer corner of the upper-left pixel.

- **Scene frame.** A camera straight down on the plane it looks at maps image positions to the
  local frame by a similarity, so the transform is exact.
- **UTM grid.** The camera is put on the grid's centre `(E, N)` taken to the local frame, turned by
  the bearing there of UTM north, and its pixel divided by the ratio of the point scales
  (differences over one grid pixel). Turn and scale vary across
  the grid almost alike in the two projections (both are transverse Mercators), so what remains is
  small and of second order in the distance from the centre.
- **Tilted or over terrain.** With `dz` the relief, `z` the view zenith, `r` the half diagonal
  and `H` the height above the target, relief moves a pixel's ground by at most
  `dz (tan z + r / (H - dz))`. Added to the camera's own departure from the grid, above half a
  pixel no transform is written.
- **Tilted view on a map grid.** A plane square to the boresight cannot do it: a pixel's ground
  sides differ by `cos z`, so no one pixel size fits (at 10 degrees a 420 m image of 10 m pixels
  was 0.23 pixel off at its corners). The camera's image plane is instead level: with `u_g`, `v_g`
  the grid's directions and `s` the slant range, the ray of image point `(u, v)` passes through
  `target + (u - W/2) p u_g + (H/2 - v) p v_g`, `p` the grid's pixel, `W` by `H` the image. So
  each pixel's ground cell at the target's height is its grid cell, and is what the pixel
  averages; the transform is exact. It is the same pinhole in the same place, so raised things
  lean, and view angles and ranges are those of the tilted view. Terrain above or below the
  target's height moves ground as said above.

Error of a UTM grid centred on the origin at 52.1 N 5.1 E, farthest point of the image, computed
with PROJ (`tests/services/run/test_map_grid.py`):

| Side of the image | Error |
|---|---|
| 0.5 km | 0.2 mm |
| 2.5 km | 5.5 mm |
| 10 km | 9 cm |

## Checks

| Oracle | Test |
|---|---|
| EPSG 9807 worked example ([epsg.io/9807-method](https://epsg.io/9807-method)) | British National Grid point to 5 mm |
| PROJ's printed output ([utm](https://proj.org/en/stable/operations/projections/utm.html)) | two UTM points, north and south, to 5 mm |
| Closed forms on a sphere | position, scale, convergence |
| Meridian arc by numerical integration | northing on the central meridian, pole included |
| Finite differences of the projection with the meridian radius | scale, convergence |
| Vincenty's inverse geodesic (1975), written in the test | local-frame distance and bearing |
| PROJ (pyproj) | written transforms, corners and a plate at a known place, at three places |

## Elevation files (`read_elevation`)

A single-band GeoTIFF or BigTIFF, cloud-optimised included, on the local disk.

| Item | Accepted |
|---|---|
| Samples | int16, float32, float64 |
| Compression | none, LZW, deflate; predictor 1, 2, or 3 (floating point) |
| Layout | strips or tiles, either byte order; absent tiles of sparse files are missing |
| Coordinates | geographic WGS 84, NAD83, ETRS89; UTM on those datums |
| Elevation unit | metres; `elevation_unit="m"` must be given if the file names none (feet are not read) |
| Missing samples | NaN, the `GDAL_NODATA` value or the caller's `nodata`; absent tiles of a sparse file become missing |
| Vertical datum | as the file names it (GeoKeys 4096, 4097), else as the caller states, else unknown |

USGS 3DEP is metres above NAVD88 and Copernicus GLO-30 metres above EGM2008; neither file
says so, and the reader does not guess which a file is. A sample of exactly -9999 that is not
declared as nodata is refused, unless `allow_minus_9999` says it is a real height or depth. A
Predictor tag on uncompressed data is ignored, as libtiff does. In GLO-30 the sea is stored as
0 (with a few values just below): that is data, not missing, and tiles that are all ocean do not
exist. GLO-30 is a surface model (buildings and trees are in it).

Sample positions follow OGC 19-008r4: the tie point is the sample itself for PixelIsPoint and
the cell's corner for PixelIsArea (the default), so area samples sit half a cell in. Missing
samples (NaN, the `GDAL_NODATA` value, absent tiles) are NaN, never zero. A crop returns the
samples covering a latitude and longitude box with one beyond each side.

**Refused:** ellipsoidal heights, other units, depths (positive down), a scale or offset on the values, rotated grids,
transparency masks, several bands, and elevations outside -12 000 to 10 000 m (usually an
undeclared nodata value).

**Safety.** Every directory and offset is checked against the file before parsing; sizes are
checked before decoding (`ElevationLimits`: file 4 GiB, strip or tile 64 MiB, result 1 GiB,
all the strips or tiles decoded 4 GiB);
no strip or tile is inflated past its declared size. The file is read once whole for its
SHA-256, then only the blocks the crop touches. Not detected: a changed sample in an
uncompressed file, except through the hash.

**Memory.** For a 102 by 102 crop of a 10 000 by 10 000 float32 file (330 to 400 MB), the
traced peak was 3 MB with 512-pixel deflate tiles or 16-row strips and 8 MB with uncompressed
1024-pixel tiles, in 0.4 to 0.6 s including the hash (macOS arm64, 2026-12-21). Reading that
whole file peaked at 388 MB, little more than the 381 MiB grid itself.

**Decoding.** `tifffile` reads the tags. Deflate uses `zlib`. LZW uses Pillow's libtiff, which
is given the bytes as an 8-bit image: given the real sample type, Pillow 13.0.0 cannot read
float64, and returns wrong values without an error for big-endian compressed int16 and
float32. Byte order and predictors are undone with NumPy.

## Terrain surface (`build_terrain`)

The mesh has the grid's posts as vertices, transformed to the local frame without resampling,
two triangles a cell (diagonal from north-west to south-east). `height`, `normal`,
`slope_aspect` and `is_filled` are those of the triangles; outside the mesh they refuse.
`z` is the elevation less the *reference level*, the height at the origin of the unthinned mesh
(after thinning `height(0, 0)` is not zero: -23 m in one mountain case, so read it, do not
assume it). Aspect is measured from grid north (+y). No post or requested area may be more than
50 km from the origin in x or y; `half_width_m` tells a run when to warn (above 10 km).

- **Area.** `extent_m` keeps the cells that cover a rectangle of the local frame. The caller adds
  the margin for shadows, `shadow_margin_m` = min(relief / tan(sun elevation), 5 km), with the
  relief from the highest ground within the margin to the lowest in the image; it also gives
  the uncapped distance. The file is read with `geographic_box`.
- **Missing posts** are refused with their number and share; infinite heights always. With
  `fill_holes_m`, holes no wider than that are filled by solving Laplace's equation from the
  posts around them (exact for a plane), and marked, at most 250 000 posts. A hole's width is
  twice the greatest distance from one of its posts to a known one, less a post spacing (its
  width to within about one spacing); holes reaching the edge of the grid are not filled.
- **Thinning** keeps every k-th post, and the last row and column, at their true positions. The
  height of a kept post is the mean of a window around it, shrunk symmetrically at the edges,
  so planes and the outline stay. k is the smallest that meets `max_triangles` (default
  4 million), or larger while `max_error_m` still holds. The error is the largest vertical
  distance between the two meshes, and is reported; if the two limits conflict the call
  refuses. On rough mountains even k = 2 is metres off. **Thin only away from coasts and sharp
  summits:** on the Skye tile with every 6th post the highest 1% of the ground is 33 m too low
  and 12% of sea points are raised by more than 0.5 m.
- **Limits.** 25 million posts before thinning. For 2000 x 2000 posts: 2 s and a traced peak of
  241 MB (macOS arm64, 2026-12-21), thinned to every second post by the default limit, 0.03 m
  off on a smooth surface.

Terrain runs measure how much sky outside the mesh hides from the image only on the ground
read for the shadow search (the view plus 200 m, and up to 5 km towards the sun), so high
ground farther off on other sides goes unreported.

## Libraries for elevation files

Inspected in the installed macOS arm64 wheels on 2026-12-21; Linux wheels were not inspected.

| Wheel | Licence | Bundled |
|---|---|---|
| tifffile 2026.12.12 | BSD-3-Clause | nothing: pure Python (`py3-none-any`), needs only NumPy |
| Pillow 13.0.0 | MIT-CMU | libtiff, libjpeg-turbo, zlib-ng, liblzma, libwebp, OpenJPEG, libavif, FreeType (FTL), HarfBuzz, Little CMS, libxcb, brotli; its SBOM and `.dylibs` |

Pillow's SBOM also lists FriBiDi (LGPL-2.1+) and libimagequant (GPL-3.0+) as *optional*.
Neither is in the wheel. libimagequant support is not built. FriBiDi is not linked, but
Pillow's text layout would load it at run time if the system had one.
