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
- An atmosphere's `profile` now takes effect in a run with a gas table. Before, every profile used the US Standard 1976 atmosphere with 1.42 cm of water vapour and 344 DU of ozone. `tropical`, `midlatitude_summer`, `midlatitude_winter`, `subarctic_summer` and `subarctic_winter` now use the temperature, pressure and the height distribution of water vapour and ozone of the AFGL atmospheres, and their own columns where the document gives none. Images with these profiles change, most in the water bands (720, 820, 940, 1140, 1400 and 1900 nm), and their input hashes change.
- The surface pressure follows the atmosphere's `profile` where the document gives no `surface_pressure_hpa`: the sea-level pressure of its AFGL table, or its pressure at the ground's height (before: always US Standard 1976). It applies with and without a gas table, and the input hash of every run with another profile than `us_standard_1976` and no stated pressure changes. At sea level the change is small: on Sentinel-2A over a plate of reflectance 0.3 at most 1.1 % (B09, `subarctic_summer`); over high ground it is larger. `us_standard_1976` is unchanged.
- `us_standard_1976` loses water vapour and ozone over high ground, like the other profiles, where the document gives no column (before: 1.42 cm and 344 DU at any height). With a gas table, on the same scene: at 1000 m B05 +2.0 %, B09 +37 %, B03 (ozone) +0.2 %; at 2000 m B05 +3.2 %, B09 +66 %, B03 +0.3 %. Sea level is unchanged; the input hash changes only for runs whose result does.

### Added

- An atmosphere document may give measured aerosol optics, as a sun photometer reports them: `aod_measured` at one or several wavelengths, `angstrom_exponent`, `single_scattering_albedo` and `asymmetry_parameter` (`examples/atmospheres/measured_aerosol.yaml`, with invented numbers).

- `detector.pattern_seed` in a sensor document: which specimen of the sensor, so which fixed pattern.
