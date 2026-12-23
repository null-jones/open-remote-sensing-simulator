# ORSS: conventions for agents and contributors

Open Remote Sensing Simulator: a physically based simulator that turns a 3D scene, an atmosphere and a sensor definition into labelled spectral imagery. Read [docs/development/DEVELOPMENT_PLAN.md](docs/development/DEVELOPMENT_PLAN.md) for the design and [docs/development/ORCHESTRATION.md](docs/development/ORCHESTRATION.md) for how work is assigned and reviewed.

## Commands

```bash
mise run setup     # install tools and dependencies
mise run check     # lint + format check + types + tests; must pass before you report done
mise run test      # tests only, in parallel (4 workers at most)
mise run test-release  # materials tests on the real OpenSpecLib release; run before merging any change to orss.materials
mise run test-render   # renderer tests; needs the `render` extra (Mitsuba)
mise run rust-check    # Rust format, lint, licences and tests; run before merging any change under rust/
mise run test-all      # everything except gpu, network and external; over half an hour, only when needed
mise run fmt       # apply formatting
mise run doctor    # report which optional components (Mitsuba, libRadtran, CUDA) are available
```

Tool versions (Python, uv, ruff) are pinned by mise. For anything that has no task, use `mise exec -- uv run <cmd>`, which works whether or not your shell has mise activated; a bare `uv` or `ruff` may be a different version. Never `pip install`. Add dependencies with `mise exec -- uv add` and list every new one in your report.

## Layout

- `src/orss/<subpackage>/`: library code. Subpackages are listed in the plan, section 10.
- `tests/<subpackage>/`: tests mirror the source tree.
- `validation/`: physics validation cases (levels L1–L6 in the plan), separate from unit tests.
- `studio/`: Web Studio (React + TypeScript).
- `docs/`: plan, decision records (`docs/development/adr/`), physics notes (`docs/science/physics/`).
- `spikes/`: time-boxed experiments with a written `RESULT.md`. Not imported by library code.

## Rules that are easy to get wrong

**Units.** No runtime units library. Every numeric name carries its unit: `wavelength_nm`, `solar_zenith_deg`, `altitude_m`, `integration_time_s`. Internal conventions:

| Quantity | Unit |
|---|---|
| Wavelength | nm, float64, strictly increasing |
| Spectral radiance | W m⁻² sr⁻¹ nm⁻¹ |
| Spectral irradiance | W m⁻² nm⁻¹ |
| Reflectance, transmittance, emissivity | fraction, 0–1 |
| Angles | degrees in configs and public APIs; radians only inside a function, named `_rad` |
| Missing spectral values | NaN, never a sentinel |

**Determinism.** All randomness comes from a `numpy.random.Generator` passed in explicitly. No global seeds, no `np.random.*` module functions, no time- or PID-derived seeds. Same inputs and seed give the same output.

**Tests.**
- Unit tests use no network, no GPU and no files outside the repo or `tmp_path`.
- Markers: `slow`, `gpu`, `network`, `external` (needs data or a tool that is not in the repo, such as the OpenSpecLib release or Mitsuba) and `exhaustive` (expensive guards against rare regressions: memory bombs, long fuzzing, heavy concurrency; keep one fast test of the same kind in the default run). The default run excludes all five. Physics and numerical tests are never `exhaustive`.
- Tests run in parallel: no shared mutable data, fixed ports or fixed paths, and test ids must be the same in every process (no memory addresses or set order).
- CI has no release data, so `test-release` is the only guard for tests that use it.
- Nothing runs on a schedule: CI runs on pull requests and when started by hand, never on a push to `main` (the owner's Actions minutes are limited), and the full suite is started by hand.
- Physics is tested against an independent oracle (a closed-form result, a published number with its citation, or another code), never against the implementation's own earlier output alone.
- State the tolerance and why. A fixed percentage alone is not a Monte Carlo test: assert a z-score bound (|z| < 5) against a standard error estimated from independent renders, alongside any absolute acceptance tolerance. Derive the seeds of independent renders with `numpy.random.SeedSequence`, not consecutive integers, and record them.
- Compare relative quantities with `pytest.approx(..., rel=..., abs=0)`; the default absolute tolerance silently passes small expected values.
- No assertion may turn on rounding. Tests are developed on macOS and run in CI on Ubuntu, where the last bit can differ: compare with an explicit tolerance, and when asserting that one quantity exceeds another, leave a margin you can justify. Check that a test input does not make the property trivially true (for example a spectrum antisymmetric about a band centre gives every symmetric response the same average).
- New code needs at least 90% line coverage.

**Configs and schemas.** Pydantic v2 models with `extra="forbid"` and a `schema_version`. Validation errors must name the field path and say what would be valid; LLMs read them.

**Service layer.** Behaviour lives in `orss.services`. The CLI, HTTP API, MCP server and Studio only adapt it. No logic in an adapter.

**User interfaces.** A UI change is verified by running the app and using it, not by reading code. Each acceptance criterion needs a Playwright end-to-end test against the real backend and a screenshot in your report. See "User-interface work is verified by using the app" in `docs/development/ORCHESTRATION.md`.

**Licences.** Project code is Apache-2.0. Do not import, vendor or link GPL or LGPL code. One exception, approved by the owner: SciPy, whose macOS wheels bundle the unmodified LGPL runtime library `libquadmath`; ORSS does not redistribute it. Any other needs the owner's approval. GPL tools (libRadtran) are run as external processes behind an optional backend. Do not commit third-party data unless its licence allows redistribution and you record it.

**Physics code.** Each public function's docstring gives the equation, the units of every argument and return value, the validity range and a reference. Longer derivations go in `docs/science/physics/`.

**Style.** Python 3.12, full type hints, ruff for lint and format, mypy strict on `src/`. Prefer small pure functions and frozen dataclasses or pydantic models over mutable state. Raise specific exceptions from `orss.errors`.

## Working on a work package

1. Your brief names one work package from [docs/development/WORK_PACKAGES.md](docs/development/WORK_PACKAGES.md). Stay inside its scope and its listed paths. If something outside is broken or missing, report it; do not fix it.
2. Work on the branch you were given. Commit in small steps with Conventional Commit messages (`feat(core): ...`, `test(core): ...`).
3. Before reporting: `mise run check` passes, every acceptance criterion has a test that names it, and docs are updated.
4. Do not download files (archives, PDFs, datasets, binaries) from the internet unless your brief says so. Reading web pages with the web tools is fine, including PDFs, but never save a copy of a document to disk (neither the file nor its extracted text); keep only short notes and the citation. Spectral-library data is already in `data/openspeclib/` (not in git).
5. Keep scratch files (mutation scripts, probes, hostile inputs) in a directory of your own named after your branch, never loose in a shared scratch directory: several agents work at once and one agent's script has already been run by another by mistake.
6. Report: what you built, each acceptance criterion with the test that proves it, anything you could not do or verify, new dependencies, and open questions. Say plainly if something is unverified.
