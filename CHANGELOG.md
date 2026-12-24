# Changelog

What changed for users of ORSS. ORSS is pre-alpha: no image has been compared with field or satellite measurements.

## Unreleased

No version has been released yet. This is what ORSS does so far.

- Simulates spectral images, 400 to 2500 nm, of a 3D scene as a camera would record it: radiance, digital numbers and reflectance, with labels for class, instance, material abundance, shadow and height.
- A scattering atmosphere with gas absorption and measured sunlight. Sensors with their own bands, optical blur and noise, with presets such as Sentinel-2, Landsat 8, Dragonette, WorldView Legion and SEEING.
- Scenes of shapes and models with worn and patched surfaces, glass and metal, on flat ground or real terrain; car park and lawn recipes; scenes from OpenStreetMap extracts.
- Scattered copies can be kept to named layers of the ground, such as trees on grass and not on paths (judged by what stands on the ground, so a crown may reach over a path; soft-edged layers show where they cover at least half); placing them among thousands of buildings is much faster.
- A browser Studio (`orss studio`), a command line, an HTTP API and an MCP server for language models.
- Datasets of labelled image chips from one command.
- A download brings the material spectra, the measured sun and the gas table that a run needs; more spectra can be fetched on request.

Not yet: pushbroom cameras, thermal, LiDAR, SAR and GPU rendering.

### Results change

- A run now applies `prnu_relative_std`, `drnu_relative_std` and `offset_nonuniformity_electrons` to its digital numbers. They were accepted and ignored. A sensor document with any of them above 0 gives other digital numbers than before. No shipped sensor preset sets one.

### Added

- `detector.pattern_seed` in a sensor document: which specimen of the sensor, so which fixed pattern.
