# Documentation

New here? Read [getting-started.md](guides/getting-started.md).

## Use it

| Page | For whom |
|---|---|
| [Getting started](guides/getting-started.md) | Anyone: from clone to a picture with a spectrum |
| [Web Studio](guides/studio.md) | Working in the browser |
| [Running a simulation](guides/running.md) | Running from the command line or as a job: options, outputs, limits |
| [Products](guides/products.md) | Reading the output files in your own code |
| [Datasets](guides/datasets.md) | Machine learning: varied scenes and image chips with labels |
| [Validation report](science/validation/l1-report.md) | Judging how far to trust the renderer; [how it is made](../validation/README.md) |

## Describe scenes and sensors

| Page | For whom |
|---|---|
| [Spec documents](guides/specs.md) | Writing scene, sensor, atmosphere and run files |
| [Examples](../examples/README.md) | Copying a working file |
| [Recipes](guides/recipes.md) | A car park or a lawn from a few numbers |
| [OpenStreetMap](guides/osm.md) | A scene from a saved map extract (Python only) |

## Language models and APIs

| Page | For whom |
|---|---|
| [MCP server](guides/mcp.md) | Connecting a language model |
| [HTTP API](guides/http-api.md) | Writing a client; the contract is [openapi.json](openapi.json) |
| [Projects](guides/projects.md) | How projects, revisions and hand edits are stored; error codes |
| [Jobs](guides/jobs.md) | Background runs, progress, cancelling |

## How it works

| Page | For whom |
|---|---|
| [Rendering](science/physics/rendering.md) | The path tracer and its noise |
| [Radiance assembly](science/physics/assembly.md) | How light from sun, sky and surroundings is combined |
| [Atmosphere](science/physics/atmosphere.md) | Sun position, scattering, sky |
| [Gas absorption](science/physics/gas-absorption.md) and [building the gas table](science/physics/gas-table-build.md) | Absorption lines, and adding them to your runs |
| [Instrument](science/physics/instrument.md) and [optics](science/physics/optics.md) | Bands, blur, detector and noise |
| [Spectral core](science/physics/spectral.md) | Wavelength grids and resampling |
| [Materials](science/physics/materials.md) and [gap filling](science/physics/gap-filling.md) | Which spectra are used, their licences, and estimates for short gaps |
| [Geodesy](science/physics/geodesy.md) | Map projections |
| [Decision records](development/adr/) | Why the large choices were made |
| [Development plan](development/DEVELOPMENT_PLAN.md) | The design and roadmap as planned; parts differ from what was built |

## Contribute

| Page | For whom |
|---|---|
| [Contributing](../CONTRIBUTING.md) | Setup, tasks, tests, branches and commits |
| [CLAUDE.md](../CLAUDE.md) | Conventions that bind all code: units, determinism, tests, licences |
| [Status](development/STATUS.md) | What is built, in review or unverified |
| [Work packages](development/WORK_PACKAGES.md) and [orchestration](development/ORCHESTRATION.md) | The backlog and how work is reviewed |
| [Rust core](development/rust.md) | The optional compiled part of the renderer |
| [Studio design](development/design/README.md) and [other designs](development/design/) | Designs written before building |
| [Asset library](development/ASSET_LIBRARY.md) | The separate repository of 3D models |
| [Research](science/research/) and [reviews](development/reviews/) | Background notes and project reviews |
