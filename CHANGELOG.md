# Changelog

What changed for users of ORSS. ORSS is pre-alpha. It agreed with a satellite at one flat desert site on one day, and failed the comparison over a town.

## Unreleased

No version has been released yet. This is what ORSS does so far.

- Simulates spectral images, 400 to 2500 nm, of a 3D scene as a camera would record it: radiance, digital numbers and reflectance, with labels for class, instance, material abundance, shadow and height.
- A scattering atmosphere with gas absorption and measured sunlight. Sensors with their own bands, optical blur and noise, with presets such as Sentinel-2, Landsat 8, Dragonette, WorldView Legion and SEEING.
- Scenes of shapes and models with worn and patched surfaces, glass and metal, on flat ground or real terrain; car park and lawn recipes; scenes from OpenStreetMap extracts.
- A boat on water can be said to be `floating`: the water then stays out of its hull, so an open dinghy no longer shows water inside. A run warns when a hull lets water in.
- On terrain, ground cover can follow wetness, slope or height from the elevation file: lusher hollows, barer ridges, scree on steep faces, and scattered trees can keep to such layers. Level water is left out of the ranking.
- Scattered copies can be kept to named layers of the ground, such as trees on grass and not on paths (judged by what stands on the ground, so a crown may reach over a path; soft-edged layers show where they cover at least half); placing them among thousands of buildings is much faster.
- A first comparison with a satellite: at one flat desert site on one day, ORSS was 0 to 4 % brighter than Sentinel-2B in the ten bands that were judged ([how, and what it does not show](docs/science/trust.md#one-real-place-seen-by-a-satellite)).
- A second comparison, over the edge of a town, failed: six of seven limits set beforehand were missed and one could not be computed; in red light the simulated picture was 56 % too bright ([pictures, limits and causes](docs/science/validation/sentinel2.md)).
- Scenes with up to 250,000 scattered copies (20,000 before); checking them takes less than half the time and memory.
- The memory a run needs is counted, not guessed: the estimate before the run and the plan of the run agree, and a run that fits stays within its plan. On a Mac with little memory, a run that would not fit otherwise uses less memory and is up to a third slower; it says so.
- A memory limit you set (`ORSS_MEMORY_BUDGET_GB`) is now planned for: ORSS works on fewer tiles at once, more slowly, and gives the same result; it refuses only when one tile at a time does not fit, and names the limit that would do.
- A Rust core built from older sources is no longer loaded: ORSS uses its Python version and says to run `python scripts/rust.py build` (in a download: to get the current version).
- A browser Studio (`orss studio`), a command line, an HTTP API and an MCP server for language models.
- A language model can read numbers from a picture (`get_spectrum`): a pixel's spectrum, or the mean, spread and count of a region, a class or materials, with units, wavelengths and noise.
- A finished run no longer warns that spectrum ids "cannot be checked without a material pack" when it had one, and a model's answer about a run is shorter.
- Datasets of labelled image chips from one command, or from the Studio: choose a scene, preview four images, watch the set being made, pause it, resume it or finish early.
- Many chips of one scene you saved (`recipe: site`): the camera's place, the sun, the air (as in the other recipes; `vary_air: false` keeps one) and the scatter seeds are drawn, and splits share no ground and are kept `buffer_m` apart.
- **Export** in the Studio (and `orss export`, and `export_run` for language models) writes a run as GeoTIFF or ENVI, with labels and picture if wanted; files are placed when the scene has a place, and never overwrite. A finished dataset has a **Check** button, and the guides start with what the download can do.
- A download brings the material spectra, the measured sun and the gas table that a run needs; more spectra can be fetched on request.
- A new user meets fewer stumbling blocks: one button for what a scene lacks, one short line about data from `run` and `check` (`--verbose` adds the folders), and a new example opens without warnings about data still to be fetched, and the first three spectra shown are of three kinds of thing where the scene has them.

- Downloads carry the licence texts and notices they need, the libraries inside their Python included, and a release offers the source of the one LGPL library (libquadmath) beside them. The Windows build puts Microsoft's own file back where a package had changed it. Python's `dbm` module uses its plain fallback in a download.

Not yet: pushbroom cameras, thermal, LiDAR, SAR and GPU rendering.

### Results change

- The Sentinel-2A, 2B, 2C and Landsat 8 presets now have noise, from published signal-to-noise ratios, and give digital numbers as their data products do (Level-1C, Level-1; before, a run could not ask them for `dn`). Radiance, reflectance and labels of runs you could make before are the same; the input hash of a run with one of these presets changes, because the preset's document does, so cached results are not reused. A sensor document may state its noise the same way (`noise`, instead of an aperture).

- A scene built from a map again is a new scene: each road, pavement and area now draws its surface from measured spectra of the age the surface is likely to have (no white granite for setts, darker soil), and water is a darker, model-based spectrum. Asphalt is about a quarter darker in red light. Scene documents you already have do not change ([why](docs/science/paving-survey.md)).
- Radiance and the noise estimate may differ from before in the last bit (about 1e-7): the spectra a light path met are now multiplied in a fixed order. With it, the size of the tiles, how a tile is split to keep its memory, and the number of workers give the same bytes.
- A scene built from a map again, without options, is a new scene: houses now have gabled or hipped roofs, eaves, chimneys, roof windows, windows (dark matt panes; `glass_windows` makes them glass), doors and several wall colours. `buildings: plain` (`--buildings plain`) builds what was built before. Scene documents you already have keep their hashes and pictures.
- Water has walls: at its outline and at every step between bottom zones. A slanted view stops on them where before it passed under a step to the deepest bottom, or under the bank, so pixels near steps and edges, their `water_depth` and their radiance, and the shadows on the bottom beside steps, differ. A level pool away from its edges and steps gives the same bytes; a scene document's hash is unchanged. The light on walls is approximate: against Monte Carlo, walls to 20 m, the mean error is 15 % under a clear sky (from 97 % too dark to 69 % too bright) and 11 % under an overcast one (79 % too dark to 34 % too bright).
- `acquisition.map_grid` with a tilted view now puts each pixel's ground exactly on its grid square. Before, pixels were off by an amount that grew with the tilt and the image (at 10 degrees off nadir, 0.23 pixel at the corners of a 420 m image of 10 m pixels and 1.4 pixels for 2.5 km). Those runs give other images, have new input hashes, so old cached results are not reused, and now get a map transform whatever the tilt. Runs at nadir, and runs without `map_grid`, are unchanged bit for bit.
- Water scatters light: `pure_water` has its own molecular scattering as well as absorption. Every scene with water gives other values than before; deep water now has a faint blue glow.
- A run now applies `prnu_relative_std`, `drnu_relative_std` and `offset_nonuniformity_electrons` to its digital numbers. They were accepted and ignored. A sensor document with any of them above 0 gives other digital numbers than before. No shipped sensor preset sets one.
- An atmosphere's `profile` now takes effect in a run with a gas table. Before, every profile used the US Standard 1976 atmosphere, and, where the document gave no column, 1.42 cm of water vapour and 344 DU of ozone. `tropical`, `midlatitude_summer`, `midlatitude_winter`, `subarctic_summer` and `subarctic_winter` now use the temperature, pressure and the height distribution of water vapour and ozone of the AFGL atmospheres, and their own columns where the document gives none. Images with these profiles change, most in the water bands (720, 820, 940, 1140, 1400 and 1900 nm), and their input hashes change.
- The surface pressure follows the atmosphere's `profile` where the document gives no `surface_pressure_hpa`: the sea-level pressure of its AFGL table, or its pressure at the ground's height (before: always US Standard 1976). It applies with and without a gas table, and the input hash of every run with another profile than `us_standard_1976` and no stated pressure changes. At sea level the change against the previous version is small: on Sentinel-2A over a plate of reflectance 0.3 at most about 0.2 % (B09, 0.028102 to 0.028150); over high ground it is larger.
- `us_standard_1976` takes the height distribution of water vapour and ozone of AFGL table 1f in place of ORSS's own shapes (which put the water too low: half the column below about 1170 m, not 1560 m), and loses column over high ground like the other profiles where the document gives none (before: 1.42 cm and 344 DU at any height). Every `us_standard_1976` run with a gas table has a new input hash. On Sentinel-2A over a plate of reflectance 0.3, against the version before: at sea level B09 +2.1 %, other bands within 0.1 %; at 1000 m B05 +1.6 %, B09 +28 %, B03 (ozone) +0.2 %; at 2000 m B05 +2.7 %, B09 +52 %, B03 +0.3 %. The column at 1000 m is now 0.92 cm, at 2000 m 0.57 cm.
- Two temperatures of the AFGL tables are corrected: subarctic winter at 8 km 220.6 K (was 220.9), subarctic summer at 27.5 km 231.0 K (was 231.1).
- A water vapour column above what the profile's air can hold (relative humidity over 100 %) is used as before and now warned about, with the largest column below saturation.
- Datasets made by `orss.factory` draw less water vapour: at most 3.8 cm from April (was 4.0) and 1.1 cm from October (was 1.4), inside saturation.
- Mirrors see a smooth sky (water, and glass or metal with a `roughness` below 0.1; a glass pane is 0.01 unless said otherwise, a metal 0.2). The reflected sky used to be constant within 10 degree rings and azimuth sectors, which showed as arcs and wedges in pictures of calm water. Old values against new, pure water 3 m deep over a dark bed, sun 35 degrees from overhead, aerosol optical depth 0.1, views to 60 degrees:

  | Old, minus new (%) | 450 nm | 560 | 670 | 865 | 1640 | 2200 |
  |---|---|---|---|---|---|---|
  | Water | −7 to +9 | −8 to +10 | −18 to +29 | −27 to +49 | −30 to +55 | −31 to +56 |
  | Water, straight down | −2 to +3 | −2 to +4 | −11 to +19 | −27 to +49 | −30 to +55 | −31 to +56 |
  | Aluminium, roughness 0.01 | −5 to +11 | −6 to +15 | −7 to +17 | −8 to +18 | −8 to +17 | −8 to +16 |
  | Glass pane, roughness 0.01 | −1.3 to +3.7 | −1.1 to +3.3 | −0.9 to +3.0 | −0.7 to +2.5 | −0.3 to +1.0 | −0.2 to +0.7 |

  Straight down, a mirror also no longer depends on which azimuth sector the sun is in. Matt surfaces, and glass and metal rougher than that, give the same values as before. Atmosphere tables are computed again once.

  At roughness 0.1, where glass and metal change from one lookup to the other, the reflected sky steps by -3.4 to +1.9 %.

- The reflected sky is much nearer the solved sky (discrete-ordinates tables, gas table or not). Its shapes are now a fixed list, fitted to the relative radiance and to the light on walls; before, a reflected sky was typically off by 13 % inside the gases' absorption bands and by as much as 150 % there and 250 % outside them, and shaded walls inside those bands by up to 130 % of their light. Now, to 60 degrees from the zenith, aerosol asymmetry 0.60 to 0.76: outside the absorption bands mostly within 3 %, up to 12 % at 2200 nm and 14 % at 2400 nm with a low sun, where the sky is faint (before, at 2200 nm: up to 140 %). Inside the water vapour bands near 940, 1130, 1400 and 1900 nm the reflected sky can be off by 60 % (more where it is all but black), worst with a low sun. **The trade:** the fit now also looks at walls, so walls are much nearer and the mirrored sky slightly less near than without them; both are much nearer than before. The order of the sky's shapes no longer depends on the wavelengths asked for. The diffuse irradiance is unchanged. With a gas table a scene with water renders about 12 % slower, and a car park about 7 %.

  Results change, matt scenes too, in default runs. Sun 35 degrees, AOD 0.1 and sun 60, AOD 0.6, old values against new: a car park as the sensor sees it changes by at most 11 % (20 % in the second case), in half of its pixels by at most 0.2 % (1.3 %); shaded surfaces, lit by the sky alone, by up to 51 % (187 %) at the worst pixels, 3 % (6 %) at the median. The new values are mostly the nearer ones. Over many states and wavelengths, the worst upright wall is off by at most 16 % of its light in the absorption bands and 12 % outside them (before, 130 %); a wall facing the sun is at worst 8.5 % off, as before. Atmosphere tables are computed again once. Light the ground throws back is still added as a level sky: over ground of reflectance 0.25 the reflected sky is off by up to 32 % (WP-1.4p).

### Small things that stopped a new user

- A scene whose 3D models are fetched but not copied beside it is said to be that (it was "0.0 MB to download"), with the command that copies them. Only scenes a recipe or `scene new osm` wrote are told to be written again without a network.
- In the Studio a button that fetches is named for what it fetches: **Get data**, **Get data and models**, **Get spectra**. **Car park example** is first.
- `orss studio` says at most one line about data at start; `orss data list` and `orss doctor` have the details.
- `car_park_demo` (cars as boxes, for the release smoke test) is no longer listed as an example.
- With a material pack to hand, saving a run on a server and `orss check` no longer say that a scene's spectrum ids "cannot be checked without" one.
- Roofs that a recipe laid on building models no longer warn that they streak on steep faces.
- `orss serve` on a taken port says so and names `--port`.
- The `air:` line of `orss check` is short; `--verbose` adds what the profile does.
- `orss check` refuses a run whose scene names models that are not there, as `orss run` does.
- A run with a seed above 2⁵³ - 1 (the run's, a scene's build seed) is written. It failed after rendering. Such a number is a string in the product's `extra`, so that nothing is lost.
- Cached dataset images are made again once: the cache now notices a corrected data table inside ORSS, which it did not before.

### Added

- `extruded_polygon` takes an optional `roof` (flat, gabled or hipped, with overhangs, chimneys and roof windows) and `facade` (flush windows, doors and blank walls, `glass` panes); a scene is limited to 200 000 windows and doors.
- Scenes from a map honour a mapped `roof:shape=hipped` (it was built flat) and `roof:material=slate` (it was replaced by an assumed one).
- A sloping bottom of water: `bottom.depth: {type: slope, depth_m, at_m, slope_deg, down_toward_deg}`, and `bottom.wall_material` for the walls.
- Labels at size: boxes, areas and masks of all objects come from one pass over the image (20,000 objects in 2000 x 2000 pixels: 0.3 s instead of 150). A chip's masks number only the objects seen, and `instances.csv` names them (chip format 2; older chips can still be checked). COCO ids stay the same when a set grows. `orss outlines` writes the objects' outlines of a nadir run as GeoJSON.
- The Studio's 3D view shows terrain: the ground's relief, objects seated on it as a run seats them, and the sensor's footprint and pixels along the slope. Very large elevation files are thinned for the view to at most 500,000 triangles, and the view says so.
- Terrain from an elevation file you have: `orss scene new terrain` (also `import_terrain` over MCP and `POST /api/v1/projects/{slug}/terrain`) cuts the area out and writes a scene on it, or adds it to one. A check and a run say which elevation was used and its resolution against the pixel, and warn of objects that float over or sink into a slope. New OpenStreetMap imports give buildings `seat: plinth`, and the parts of one building one level, so they stand level on a slope; scenes on flat ground look as before. The plan view shades the relief and draws contour lines. An object with `level_with` may now be in a `group`.
- A reference tracer of flat water (`validation/reference_water.py`), an independent Monte Carlo that checks the water column, and a stored table of how far light spreads sideways over a patchy bottom ([note](docs/science/physics/water-reference.md)). For developers; runs do not use it.
- A run of a scene with an `origin` knows where it is on the map: the product and `summary.json` hold the coordinate system and pixel transform, `quicklook.tif` is a GeoTIFF of the picture, `orss geotiff OUTPUT LAYER` writes any layer as one, ENVI bundles carry `map info`, and the summary prints the place. A tilted view or strong terrain gives corners and the reason instead ([open it in QGIS](docs/guides/products.md#open-the-image-in-qgis)).
- `acquisition.map_grid` in a run puts the image exactly on a UTM grid, so its pixels coincide with an existing raster's.
- What is in the water: `water.content` (suspended minerals, algae, cyanobacteria with their phycocyanin, dissolved matter), `water.salinity` and six presets beside `pure_water` (`clear_sea`, `coastal`, `river_mouth`, `green_lake`, `cyanobacteria_bloom`, `bog_lake`). The pool recipe takes `water`. A run, `orss check` and the 3D view say the Secchi depth and `Kd(490)`. Parts of the optics are illustrative, and the run says which. The cyanobacteria are a bright surface bloom of vacuolate ones, with the absorption of a species without vacuoles standing in.
- The scene of a place from a map file in a project, as a job (`scene.from_map`): a box of 100 to 600 m, a scene and a drone run, the same bytes for the same input, and nothing left behind if it fails, is cancelled or is killed ([guide](docs/guides/osm.md#the-scene-of-a-place-in-a-project)). In the Studio, a new project can start from your own OpenStreetMap file: look at the map, move the box, make the scene. Very large or very dense files are refused before they fill the memory.
- The OpenStreetMap readers refuse more files that ask too much work: PBF fields that carry nothing and very many primitive groups, areas with very many rings or corners.
- `orss check` and the check of a saved run warn when the run's place is not the scene's origin.
- An atmosphere document may give measured aerosol optics, as a sun photometer reports them: `aod_measured` at one or several wavelengths, `angstrom_exponent`, `single_scattering_albedo` and `asymmetry_parameter` (`examples/atmospheres/measured_aerosol.yaml`, with invented numbers). The albedo and the asymmetry may each be one number or a list of values per wavelength.
- In the Studio, Set up chooses what is in the water: the seven kinds with a colour each, the Secchi depth of the choice, and sediment, algae, cyanobacteria and brown matter to adjust ([in the Studio](docs/guides/water.md#in-the-studio)).
- `detector.pattern_seed` in a sensor document: which specimen of the sensor, so which fixed pattern.
