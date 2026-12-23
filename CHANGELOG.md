# Changelog

## Unreleased

### Results change

- A run now applies `prnu_relative_std`, `drnu_relative_std` and `offset_nonuniformity_electrons` to its digital numbers. They were accepted and ignored. A sensor document with any of them above 0 gives other digital numbers than before. No shipped sensor preset sets one.

### Added

- `detector.pattern_seed` in a sensor document: which specimen of the sensor, so which fixed pattern.
