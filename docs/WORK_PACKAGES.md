# Work packages

The backlog. Each package is one development agent's scope. Tags: `science` (gets scientific review), `code`, `ui`. Status lives in [STATUS.md](STATUS.md). Packages beyond the current and next wave are outlines and are specified in full before launch.

## Dependency order

```
WP-0.1 scaffold
  ├─ WP-0.2 spike: Mitsuba 400–2500 nm
  ├─ WP-1.1 spectral core
  │    ├─ WP-1.3 material packs
  │    ├─ WP-1.4 atmosphere interface + analytic backend ── WP-1.9 libRadtran backend
  │    ├─ WP-1.6 instrument model v0
  │    └─ WP-1.7 product I/O
  └─ WP-1.2 config schemas ── WP-1.8 services + jobs
WP-1.5 Mitsuba render backend   (needs 0.2, 1.1, 1.2, 1.3, 1.4)
WP-1.10 end-to-end pipeline     (needs 1.5–1.8)  → M1
WP-2.x interfaces               (need 1.8)       → M2
```

---

## Phase 0: foundations

### WP-0.1 Repository scaffold · `code`

**Scope.** Tooling, packaging, CI and the empty package tree. No domain logic.

**Paths.** Repository root config files, `src/orss/`, `tests/`, `.github/`, `CONTRIBUTING.md`. Do not edit `docs/*.md`, `README.md`, `CLAUDE.md` or `LICENSE` except to add a "Getting started" section to `README.md` under the marked placeholder.

**Acceptance criteria.**
1. `mise.toml` pins Python 3.12, uv and ruff, and defines tasks `setup`, `fmt`, `lint`, `typecheck`, `test`, `check` (lint + format check + typecheck + test) and `clean`.
2. From a fresh clone, `mise run setup` then `mise run check` exit 0.
3. `pyproject.toml`: project `orss`, src layout, Python ≥ 3.12, Apache-2.0, version single-sourced, console script `orss`; ruff (lint + format), mypy strict on `src/`, pytest with markers `slow`, `gpu`, `network`, `external` excluded by default, coverage configured with a 90% threshold. `uv.lock` committed.
4. Package tree with an importable, documented `__init__.py` for each subpackage in the plan (core, materials, atmosphere, scene, render, platform, instrument, truth, io, factory, services, cli, api, mcp), plus `orss.errors` with a base `OrssError`.
5. CLI (`typer`): `orss --version` prints the version; `orss doctor` reports Python version, platform, and whether optional components (Mitsuba, libRadtran `uvspec`, a CUDA device) are available, as a table and as `--json`. Exit code 0 when required components are present.
6. Tests cover the CLI and package import; a test asserts that the default pytest run deselects the four markers.
7. GitHub Actions workflow: on push and pull request, Ubuntu, runs the same `check` task. macOS job only on manual dispatch (private-repo minutes).
8. `.gitignore`, `.editorconfig`, `CONTRIBUTING.md` (setup, tasks, branch and commit conventions, how to run markers).

### WP-0.2 Spike S1: Mitsuba 3 across 400–2500 nm · `science`

**Scope.** Establish whether stock Mitsuba 3 from PyPI can render spectrally correct radiance from 400 to 2500 nm on CPU, and how. Time-boxed experiment with a written result.

**Paths.** `spikes/s1_mitsuba_swir/` only, plus a `spike` optional dependency group.

**Acceptance criteria.**
1. `RESULT.md` answers: which variant works on Apple Silicon CPU; how wavelengths outside 360–830 nm are sampled (does `specfilm` with out-of-range response functions work, or is another approach needed); what must be avoided (RGB-upsampled spectra, default illuminants); any need for a custom build. Each answer cites the script and output that shows it.
2. A script renders a Lambertian plate of spectrally varying reflectance (a known non-flat test spectrum) under a directional emitter of known spectral irradiance at a non-zero incidence angle, for at least 20 bands spanning 400–2500 nm, and compares each band with L = ρ·E·cos θ / π.
3. Reported agreement per band, with the Monte Carlo standard error; the result states plainly whether agreement within 1% was reached for every band, including bands beyond 830 nm.
4. Noise versus samples-per-pixel measured for a 30-band and a 300-band sensor; cost per band estimated.
5. A second case with an inter-reflection (two facing plates or a grey furnace) to confirm multi-bounce transport is spectral, compared with the closed-form result.
6. Recommendation for WP-1.5: the exact mechanism to use, with a minimal code sample.
7. One pytest test (marked `slow`) reproduces criterion 2 at low sample count.

### WP-0.3 Spike S1b: spectral sky and spatially varying spectral materials · `science`

**Scope.** Added after S1, which showed stock Mitsuba has no direction-dependent spectral sky emitter (`envmap` is RGB) and no spectral textures. Find the mechanisms the render backend should use for both. Self-contained experiment.

**Paths.** `spikes/s1b_spectral_sky_texture/` only.

**Acceptance criteria.**
1. Sky: at least three candidate mechanisms compared (uniform `constant` emitter, a dome of area emitters or a quadrature of directional emitters, a Python-registered emitter), each with correctness, variance, cost and limits.
2. Closed-form sky checks per band, at least 12 bands spanning 400–2500 nm: uniform sky on a Lambertian plate (L = ρ·L_sky); a zenith- and wavelength-dependent sky with an analytic irradiance; an occluded sky with a known view factor; sun plus sky without double counting.
3. Materials: at least three candidate mechanisms for per-point spectra compared (blended BSDFs with weight textures, geometry split by material, a Python-registered BSDF or texture reading an index map).
4. Material checks per band: K ≥ 4 distinct tabulated spectra each matching ρ_k·E·cos θ / π; pixels straddling regions give the area-weighted mean (linear sub-pixel mixing); a scalar brightness texture combined with a material index; time and memory against K.
5. A recommendation for WP-1.5 with a working code sample of each chosen mechanism, the guard rails needed, and what stock Mitsuba cannot do.
6. One or two `slow` pytest tests reproducing the varying-sky and sub-pixel-mixing checks.

---

## Phase 1: radiometric core

### WP-1.1 Spectral core · `science`

**Scope.** `orss.core`: spectral grids, spectra, resampling, spectral response functions, radiometric constants and conversions.

**Paths.** `src/orss/core/`, `tests/core/`, `docs/physics/spectral.md`.

**Acceptance criteria.**
1. `SpectralGrid`: immutable; float64 nm; strictly increasing and finite, else a specific error; `regular(start_nm, stop_nm, step_nm)` and from-array constructors; bin edges and widths; equality and hashing by value.
2. `Spectrum`: values of shape `(..., n)` on a grid with a `quantity` enum (reflectance, transmittance, emissivity, radiance, irradiance, response); NaN marks missing; arithmetic only between matching grids.
3. Two documented resampling methods: `interpolate` (linear, for point-sampled smooth quantities) and `rebin` (integral-conserving bin average, for moving to a coarser grid). Out-of-range targets yield NaN, never extrapolation. NaN handling documented and tested.
4. Property tests: a constant spectrum is unchanged by both methods; `interpolate` is exact for a linear function; `rebin` conserves the integral to 1e-10 relative on nested grids.
5. `SpectralResponse`: Gaussian from centre and FWHM, and tabulated; normalised band average `∫L·R dλ / ∫R dλ`; effective centre and FWHM.
6. `BandSet`: many responses as a weight matrix applied to a `(..., n)` array in one operation; rows sum to 1; supports a per-band centre shift (for smile).
7. Tests against closed forms: a symmetric response on a linear spectrum returns the value at the centre; a Gaussian response applied to a Gaussian line matches the analytic convolution within 1e-6 relative on a 0.1 nm grid; a tabulated copy of a Gaussian matches the analytic one.
8. Conversions with CODATA constants: Planck spectral radiance (per nm), radiance to photon radiance, wavenumber and micrometre to nm. Tests: Wien displacement peak and Stefan–Boltzmann integral for 300 K and 5772 K within 0.1%.
9. `docs/physics/spectral.md` states each equation, when to use which resampling method, and references.

### WP-1.2 Config schemas · `code`

**Scope.** The versioned, declarative documents users and LLMs edit: scene spec, sensor spec, atmosphere spec, run spec. Models, validation, serialisation, JSON Schema export. No rendering.

**Paths.** `src/orss/scene/spec/`, `src/orss/instrument/spec/`, `src/orss/atmosphere/spec/`, `src/orss/services/specs/` (run spec), `schemas/` (generated JSON Schema), `examples/`, matching tests.

**Acceptance criteria.**
1. Pydantic v2 models, `extra="forbid"`, each with `schema_version`. Field names carry units.
2. **Scene spec v0:** metadata; geodetic origin and UTC time, or explicit sun angles; a ground plane with a material; objects as primitives (box, plane, sphere, cylinder) or mesh file references, each with a transform, a material reference, and a semantic class and instance id; materials as a named table mapping to either a spectral-library id or an inline constant or tabulated reflectance, with a BRDF model name (`lambertian` only in v0, enum extensible).
3. **Sensor spec v0:** bands as centre and FWHM, or tabulated response references; framing camera geometry (focal length, pixel pitch, array size) or direct GSD and swath; platform altitude and view angles; detector block (QE, full well, read noise, dark current, bit depth, gain) and optics block (aperture diameter, transmission); all optional blocks have documented defaults.
4. **Atmosphere spec v0:** model name, aerosol optical depth at 550 nm, water vapour, ozone, surface pressure or elevation, plus named presets.
5. **Run spec v0:** references to scene, sensor and atmosphere; spectral grid; samples per pixel; seed; outputs requested.
6. Cross-field validation with errors that give the field path, the offending value and what is valid (for example a material reference that is not in the table, an object with zero scale, bands outside the run's spectral grid).
7. YAML and JSON load and dump; round trip is lossless (property test).
8. `orss schema export` writes JSON Schema for every spec to `schemas/`; a test fails if the committed schemas are stale.
9. At least three valid example documents per spec in `examples/`, each loaded by a test; at least ten invalid fixtures, each asserting the exact error path.
10. Sensor presets as data files: Sentinel-2 MSI, Landsat 8/9 OLI and a generic 10 nm VNIR–SWIR spectrometer, built only from publicly documented band centres and widths, each with its source cited in the file.

### WP-1.3 Material packs · `science`

**Scope.** `orss.materials`: build a material pack from OpenSpecLib Format v1 collection files, filtered by quantity, geometry, coverage and licence, resampled to a spectral grid, with provenance.

**Outline criteria.** Reads plain Parquet with pyarrow (no dependency on the `openspeclib` package); unit conversion of the wavelength axis; licence allowlist on the per-row SPDX field with a default commercial-safe list; NaN-gap policy (fill short gaps, reject long ones, record what was done); physical-range checks; many spectra per material class; pack format with full provenance and citations; tests on small synthetic collection files plus an optional integration test against a real release.

### WP-1.4 Atmosphere interface, solar model, analytic backend · `science`

**Scope.** `orss.atmosphere`: the backend protocol and the table data model; solar position; extraterrestrial solar irradiance; an analytic clear-sky backend for tests and previews; the table cache.

**Outline criteria.** Solar position checked against an independent ephemeris; Earth–Sun distance correction; a blackbody solar model by default and a pluggable measured spectrum; Rayleigh optical depth from a published formula; Beer–Lambert direct transmittance; a simple documented aerosol term; sky irradiance from a documented approximation with its validity limits; cache keyed by a content hash of the atmosphere state and geometry.

### WP-1.5 Render interface and Mitsuba backend · `science`

**Outline.** The backend protocol; scene spec to Mitsuba scene; sun and sky emitters from atmosphere tables; framing camera; radiance cube as an xarray dataset; the L1 analytic validation cases from the plan (plate, furnaces, facing plates, shadow edge, mixed pixel).

### WP-1.6 Instrument model v0 · `science`

**Outline.** Band integration with the sensor's responses; radiance to electrons; shot, read and dark noise; PRNU and DSNU; saturation; gain and quantisation; analytic SNR; photon-transfer and SNR tests. Spatial effects (PSF, smile, keystone, pushbroom) are WP-3.x.

### WP-1.7 Product I/O · `code`

**Outline.** Zarr and ENVI writers and readers for cubes; quick-look PNG composites; provenance block (config hash, seed, versions, spectrum ids and licences); round-trip tests.

### WP-1.8 Services, project store, jobs · `code`

**Outline.** `orss.services`: project directory layout; scene, sensor and atmosphere documents with revisions, diff and restore; edit operations; a local job runner with submit, status, cancel and progress; cost estimate; path-safety guarantees.

### WP-1.9 libRadtran backend · `science`

**Outline.** Optional external-process backend producing the atmosphere tables; skipped when `uvspec` is absent; cross-checked against the analytic backend in its valid regime and against published values.

### WP-1.10 End-to-end pipeline and L1 suite · `science`

**Outline.** `orss run`; the flat-site example; the L1 validation suite and report generator. **Milestone M1.**

---

## Phase 2: interfaces (LLM-first and interactive)

| ID | Package | Tag |
|---|---|---|
| WP-2.1 | MCP server over the service layer: tools, resources (schemas, examples, presets), images in results, stdio and HTTP transports, tool-contract tests | `code` |
| WP-2.2 | HTTP API (FastAPI) with OpenAPI, server-sent progress events, static hosting of the Studio | `code` |
| WP-2.3 | Web Studio shell: projects, scene editor (form and document views), sensor designer with band plots, run queue | `ui` |
| WP-2.4 | Web Studio results viewer: band selection, click-for-spectrum, truth overlays, comparison | `ui` |
| WP-2.5 | Web Studio 3D viewport: scene preview, selection, placement, sun and view gizmos | `ui` |
| WP-2.6 | User documentation: tutorials, LLM usage guide, tool reference, `llms.txt` | `code` |

**Milestone M2.**

## Later phases (outline)

| Phase | Content | Milestone |
|---|---|---|
| 3 | Instrument spatial and geometric model: PSF and MTF, smile, keystone, pushbroom with per-line pose, orbits and flight lines, RPC output; L4 suite | M3 |
| 4 | Scenes and truth: OpenUSD contract and schema, mesh import, geodata scene builder, target library, BRDF models, vegetation, truth layers; L3 (RAMI/ROMC) | M4 |
| 5 | Dataset factory: randomisation, batch runs, ML dataset writers, STAC; L5 real-data comparison; L6 train-on-synthetic pilot | M5 (optical v1.0) |
| 6 | Fast GPU renderer, gated on measured need and GPU access | M6 |
| 7 | Thermal infrared | M7 |
| 8 | LiDAR, then SAR scoping | M8 |
