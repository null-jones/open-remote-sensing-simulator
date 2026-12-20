# Open Remote Sensing Simulator (ORSS)

A physically based simulator that turns a 3D scene, an atmosphere and a sensor definition into labelled spectral imagery: hyperspectral and multispectral radiance cubes with per-pixel truth, for sensor design studies and machine-learning training data.

> **Status: pre-alpha.** The design is settled and development has started. Nothing here simulates an image yet. See [docs/STATUS.md](docs/STATUS.md) for what works today.

## What it will do

- **Simulate passive optical sensors** from 400 to 2500 nm: framing and pushbroom, multispectral and hyperspectral, satellite and airborne. Thermal, LiDAR and SAR are later phases.
- **Treat a sensor as a data file**, so one scene can be imaged by many designs: band sets, ground sample distance, MTF, noise, orbit.
- **Build scenes** from real-world geodata, procedurally, or interactively.
- **Use measured spectra.** Materials come from [OpenSpecLib](https://github.com/null-jones/openspeclib), and every output records which spectra it used and under which licence.
- **Emit ML-ready datasets** with truth layers that real imagery cannot give you: sub-pixel material abundances, instance masks, shadow fraction, atmospheric terms.
- **Work for LLMs as well as people.** One service layer is exposed as a CLI, an HTTP API, an MCP server and a browser-based Studio, so an assistant can build and manage scenes with the same validated operations a person uses.
- **Show its working.** Every release carries a validation report: closed-form radiometry, cross-renderer agreement, community benchmarks, instrument tests and comparison with real measurements.

## How it is put together

```mermaid
flowchart LR
  subgraph Interfaces
    CLI[CLI]
    MCP[MCP server]
    API[HTTP API]
    ST[Web Studio]
  end
  CLI --> SVC[Service layer]
  MCP --> SVC
  API --> SVC
  ST --> API
  SVC --> SPEC[Scene, sensor, atmosphere specs]
  LIB[(OpenSpecLib spectra)] --> MAT[Material packs]
  SPEC --> R[Spectral renderer]
  MAT --> R
  ATM[Atmosphere model] --> R
  R --> RAD[At-aperture spectral radiance]
  RAD --> INST[Instrument model<br/>SRF, PSF, noise, ADC]
  INST --> OUT[(Products + truth layers)]
```

No game engine renders spectrally, so the radiometric core is independent of any engine. The reference renderer is [Mitsuba 3](https://github.com/mitsuba-renderer/mitsuba3) in spectral mode. The reasoning, the survey of existing simulators and the full design are in the [development plan](docs/DEVELOPMENT_PLAN.md).

## Getting started

<!-- getting-started:begin -->
Setup instructions arrive with the repository scaffold (work package WP-0.1).
<!-- getting-started:end -->

## Documentation

| Document | What it covers |
|---|---|
| [Development plan](docs/DEVELOPMENT_PLAN.md) | Goals, prior art, architecture, technology choices, data sources, verification and validation, roadmap, risks |
| [Work packages](docs/WORK_PACKAGES.md) | The backlog, with testable acceptance criteria for each package |
| [Status](docs/STATUS.md) | What is built, in review, queued or unverified |
| [Orchestration](docs/ORCHESTRATION.md) | How work is assigned, built and reviewed |
| [CLAUDE.md](CLAUDE.md) | Conventions for agents and contributors: units, determinism, tests, licences |

## How this project is developed

ORSS is built by AI development agents working on tightly scoped work packages. Each package is reviewed independently for scientific accuracy, code quality and robustness before it merges, and the project owner verifies each milestone. The process is described in [docs/ORCHESTRATION.md](docs/ORCHESTRATION.md).

## Licence

Code is licensed under [Apache-2.0](LICENSE). Spectral data, geodata and 3D assets keep their sources' licences; ORSS records them in every output and does not redistribute restricted data.
