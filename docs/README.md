# Documentation

New here? Read [getting-started.md](getting-started.md).

## Use it

| Page | For whom |
|---|---|
| [Getting started](getting-started.md) | Anyone: from clone to a picture with a spectrum |
| [Web Studio](studio.md) | Working in the browser |
| [Running a simulation](running.md) | Running from the command line or as a job: options, outputs, limits |
| [Products](products.md) | Reading the output files in your own code |
| [Datasets](datasets.md) | Machine learning: varied scenes and image chips with labels |
| [Validation report](validation/l1-report.md) | Judging how far to trust the renderer; [how it is made](../validation/README.md) |

## Describe scenes and sensors

| Page | For whom |
|---|---|
| [Spec documents](specs.md) | Writing scene, sensor, atmosphere and run files |
| [Sensor presets](sensors.md) | The sensors that ship, and what in each is published or assumed |
| [Examples](../examples/README.md) | Copying a working file |
| [Recipes](recipes.md) | A car park or a lawn from a few numbers |
| [OpenStreetMap](osm.md) | A scene from a saved map extract (Python only) |

## Language models and APIs

| Page | For whom |
|---|---|
| [MCP server](mcp.md) | Connecting a language model |
| [HTTP API](http-api.md) | Writing a client; the contract is [openapi.json](openapi.json) |
| [Projects](projects.md) | How projects, revisions and hand edits are stored; error codes |
| [Jobs](jobs.md) | Background runs, progress, cancelling |

## How it works

| Page | For whom |
|---|---|
| [Rendering](physics/rendering.md) | The path tracer and its noise |
| [Radiance assembly](physics/assembly.md) | How light from sun, sky and surroundings is combined |
| [Atmosphere](physics/atmosphere.md) | Sun position, scattering, sky |
| [Gas absorption](physics/gas-absorption.md) and [building the gas table](physics/gas-table-build.md) | Absorption lines, and adding them to your runs |
| [Instrument](physics/instrument.md) and [optics](physics/optics.md) | Bands, blur, detector and noise |
| [Spectral core](physics/spectral.md) | Wavelength grids and resampling |
| [Materials](physics/materials.md) and [gap filling](physics/gap-filling.md) | Which spectra are used, their licences, and estimates for short gaps |
| [Geodesy](physics/geodesy.md) | Map projections |
| [Decision records](adr/) | Why the large choices were made |
| [Development plan](DEVELOPMENT_PLAN.md) | The design and roadmap as planned; parts differ from what was built |

## Contribute

| Page | For whom |
|---|---|
| [Contributing](../CONTRIBUTING.md) | Setup, tasks, tests, branches and commits |
| [CLAUDE.md](../CLAUDE.md) | Conventions that bind all code: units, determinism, tests, licences |
| [Status](STATUS.md) | What is built, in review or unverified |
| [Work packages](WORK_PACKAGES.md) and [orchestration](ORCHESTRATION.md) | The backlog and how work is reviewed |
| [Rust core](rust.md) | The optional compiled part of the renderer |
| [Studio design](design/README.md) and [other designs](design/) | Designs written before building |
| [Asset library](ASSET_LIBRARY.md) | The separate repository of 3D models |
| [Research](research/) and [reviews](reviews/) | Background notes and project reviews |
