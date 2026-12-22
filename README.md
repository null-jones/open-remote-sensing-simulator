# Open Remote Sensing Simulator (ORSS)

A physically based simulator that turns a 3D scene, an atmosphere and a sensor definition into labelled spectral imagery: hyperspectral and multispectral radiance cubes with per-pixel truth, for sensor design studies and machine-learning training data.

> **Status: pre-alpha.** The design is settled and development has started. `orss run` simulates images from example scenes ([docs/running.md](docs/running.md)); they are not yet validated against measurements, the atmosphere has no gas absorption and surfaces are uniform and Lambertian. See [docs/STATUS.md](docs/STATUS.md) for what works today.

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
You need [mise](https://mise.jdx.dev) and git. mise installs the pinned Python, [uv](https://docs.astral.sh/uv/) and [ruff](https://docs.astral.sh/ruff/) for you; no system Python is needed.

```bash
git clone https://github.com/null-jones/open-remote-sensing-simulator.git
cd open-remote-sensing-simulator
mise trust          # allow this repository's mise.toml (once per clone)
mise run setup      # install pinned tools and the locked environment into .venv
mise run check      # lint, format check, type check and tests
mise run doctor     # Python, platform and optional components
```

`orss doctor` exits 0 when everything required is present. Mitsuba 3, libRadtran (`uvspec`) and an NVIDIA CUDA device are optional: they are reported when found and never cause a failure when absent.

Tool versions (Python, uv, ruff) are pinned by mise, so run ad hoc commands through it:

```bash
mise exec -- uv run orss --version
mise exec -- uv run orss doctor --json   # the doctor report for scripts
```

or [activate mise](https://mise.jdx.dev/getting-started.html#activate-mise) in your shell once, after which plain `uv run ...` uses the pinned versions.

Day-to-day tasks are `mise run fmt`, `lint`, `typecheck`, `test`, `check`, `doctor` and `clean`; `mise tasks` lists them. Tests run in parallel. Those marked `slow`, `gpu`, `network`, `external` or `exhaustive` are skipped by default; run them with, for example, `mise exec -- uv run pytest -m slow`. Run `mise run test-release` before merging a change to `orss.materials`. See [CONTRIBUTING.md](CONTRIBUTING.md) for the full workflow.
<!-- getting-started:end -->

### Check the renderer

```bash
mise run validate   # a few minutes; writes out/validation/report.html
```

It renders scenes whose answers are known and reports how far the renderer is from each, what it could not have seen, and what it does not test. A committed copy is in [docs/validation/l1-report.md](docs/validation/l1-report.md); see [validation/README.md](validation/README.md).

### Open the Web Studio

In the checkout, after `mise run setup`:

```bash
mise run studio-setup
mise run studio-build
mise exec -- uv run orss serve --workspace ~/orss-workspace
```

That one command is enough: in a checkout, `orss serve` finds material spectra in
`data/openspeclib/` and, if its repository is checked out beside this one, the asset library, and
says what it found ([details](docs/running.md#data-orss-serve-finds-by-itself)).

Then open <http://127.0.0.1:8000/>. More in [docs/studio.md](docs/studio.md).

## Documentation

| Document | What it covers |
|---|---|
| [Development plan](docs/DEVELOPMENT_PLAN.md) | Goals, prior art, architecture, technology choices, data sources, verification and validation, roadmap, risks |
| [Work packages](docs/WORK_PACKAGES.md) | The backlog, with testable acceptance criteria for each package |
| [Asset library](docs/ASSET_LIBRARY.md) | Summary of the asset library, which lives in its own repository, [open-remote-sensing-assets](https://github.com/null-jones/open-remote-sensing-assets) |
| [Running a simulation](docs/running.md) | `orss run`: options, outputs, the `render.run` job and limits |
| [Status](docs/STATUS.md) | What is built, in review, queued or unverified |
| [Orchestration](docs/ORCHESTRATION.md) | How work is assigned, built and reviewed |
| [CLAUDE.md](CLAUDE.md) | Conventions for agents and contributors: units, determinism, tests, licences |

## How this project is developed

ORSS is built by AI development agents working on tightly scoped work packages. Each package is reviewed independently for scientific accuracy, code quality and robustness before it merges, and the project owner verifies each milestone. The process is described in [docs/ORCHESTRATION.md](docs/ORCHESTRATION.md).

## Licence

Code is licensed under [Apache-2.0](LICENSE). Spectral data, geodata and 3D assets keep their sources' licences; ORSS records them in every output and does not redistribute restricted data.
