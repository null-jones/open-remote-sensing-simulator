# Changelog

What changed for users of ORSS. ORSS is pre-alpha: no image has been compared with field or satellite measurements.

## Unreleased

No version has been released yet. This is what ORSS does so far.

- Simulates spectral images, 400 to 2500 nm, of a 3D scene as a camera would record it: radiance, digital numbers and reflectance, with labels for class, instance, material abundance, shadow and height.
- A scattering atmosphere with gas absorption and measured sunlight. Sensors with their own bands, optical blur and noise, with presets such as Sentinel-2, Landsat 8, Dragonette, WorldView Legion and SEEING.
- Scenes of shapes and models with worn and patched surfaces, glass and metal, on flat ground or real terrain; car park and lawn recipes; scenes from OpenStreetMap extracts.
- A browser Studio (`orss studio`), a command line, an HTTP API and an MCP server for language models.
- Datasets of labelled image chips from one command.
- A download brings the material spectra, the measured sun and the gas table that a run needs; more spectra can be fetched on request.

Not yet: pushbroom cameras, thermal, LiDAR, SAR and GPU rendering.

### Results change

- Water scatters light: `pure_water` has its own molecular scattering as well as absorption. Every scene with water gives other values than before; deep water now has a faint blue glow.
- A run now applies `prnu_relative_std`, `drnu_relative_std` and `offset_nonuniformity_electrons` to its digital numbers. They were accepted and ignored. A sensor document with any of them above 0 gives other digital numbers than before. No shipped sensor preset sets one.
- An atmosphere's `profile` now takes effect in a run with a gas table. Before, every profile used the US Standard 1976 atmosphere with 1.42 cm of water vapour and 344 DU of ozone. `tropical`, `midlatitude_summer`, `midlatitude_winter`, `subarctic_summer` and `subarctic_winter` now use the temperature, pressure and the height distribution of water vapour and ozone of the AFGL atmospheres, and their own columns where the document gives none. Images with these profiles change, most in the water bands (720, 820, 940, 1140, 1400 and 1900 nm), and their input hashes change. `us_standard_1976`, runs without a gas table and the surface pressure are unchanged.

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

### Added

- Terrain from an elevation file you have: `orss scene new terrain` (also `import_terrain` over MCP and `POST /api/v1/projects/{slug}/terrain`) cuts the area out and writes a scene on it, or adds it to one. A check and a run say which elevation was used and its resolution against the pixel, and warn of objects that float over or sink into a slope. New OpenStreetMap imports give buildings `seat: plinth`, and the parts of one building one level, so they stand level on a slope; scenes on flat ground look as before. The plan view shades the relief and draws contour lines. An object with `level_with` may now be in a `group`.
- A run of a scene with an `origin` knows where it is on the map: the product and `summary.json` hold the coordinate system and pixel transform, `quicklook.tif` is a GeoTIFF of the picture, `orss geotiff OUTPUT LAYER` writes any layer as one, ENVI bundles carry `map info`, and the summary prints the place. A tilted view or strong terrain gives corners and the reason instead ([open it in QGIS](docs/guides/products.md#open-the-image-in-qgis)).
- `acquisition.map_grid` in a run puts the image exactly on a UTM grid, so its pixels coincide with an existing raster's.
- What is in the water: `water.content` (suspended minerals, algae, cyanobacteria with their phycocyanin, dissolved matter), `water.salinity` and six presets beside `pure_water` (`clear_sea`, `coastal`, `river_mouth`, `green_lake`, `cyanobacteria_bloom`, `bog_lake`). The pool recipe takes `water`. A run, `orss check` and the 3D view say the Secchi depth and `Kd(490)`. Parts of the optics are illustrative, and the run says which. The cyanobacteria are a bright surface bloom of vacuolate ones, with the absorption of a species without vacuoles standing in.
- `detector.pattern_seed` in a sensor document: which specimen of the sensor, so which fixed pattern.
