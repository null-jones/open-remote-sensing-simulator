# Open Remote Sensing Simulator (ORSS): Development Plan

| | |
|---|---|
| Version | 0.2 (approved; in execution) |
| Date | 2026-12-20 |
| Scope | Optical (VNIR–SWIR) first; thermal, LiDAR and SAR as later phases |
| Working name | ORSS (placeholder) |

**Changes in 0.2** (decided 2026-12-20): the plan is approved. Added LLM-first operation through an MCP server ([section 4.4](#44-interfaces-llm-first-and-interactive)); the primary interactive interface is a browser-based Web Studio, with Godot demoted to an optional later add-on; tooling is mise, uv and ruff; production rendering may assume NVIDIA GPUs, but development and tests are CPU-only until a GPU is available. Execution is tracked in [WORK_PACKAGES.md](WORK_PACKAGES.md) and [STATUS.md](STATUS.md), under the process in [ORCHESTRATION.md](ORCHESTRATION.md). Where the work-package order differs from the roadmap in section 9, the work packages win.

Facts about third-party projects come from a web survey run on 2026-12-20. Anything the survey could not confirm from a primary source is listed in [section 13](#13-claims-to-confirm-in-phase-0) and should be checked before we depend on it.

---

## 1. Summary

**What we are building.** An open-source, physically based simulator that turns a 3D scene, an atmosphere and a sensor definition into labelled at-sensor imagery: hyperspectral or multispectral radiance cubes with per-pixel truth (materials, sub-pixel abundances, instances, geometry). Its main product is ML training data whose radiometry we can defend.

**The central design decision.** No game engine can be the radiometric core. In the engines we surveyed (Unreal, Godot, Bevy, Omniverse RTX) we found only RGB materials, and no open-source spectral renderer for any of them. So the plan splits the system in two:

- A **radiometric core** that is engine-agnostic: scene contract in OpenUSD, spectral materials from openspeclib, a spectral path tracer, an atmosphere model and an instrument model.
- A **game engine as the interactive front end**: scene authoring, procedural placement, dynamics, and real-time preview. It reads and writes the scene contract and never owns the physics.

**Recommended stack.**

*The renderer rows were brought up to date on 2026-12-22. Later sections were written when Mitsuba
3 was planned as the reference renderer and have not all been rewritten.*

| Layer | Choice | Why |
|---|---|---|
| Renderer | ORSS's own path tracer, which records path histories; rays are cast by Intel Embree | Each path is traced once and serves every band ([ADR-0001, Amendment 2](adr/0001-render-decomposition.md)). An optional Rust core computes the same ([ADR-0006](adr/0006-rust-rendering-core.md)). |
| Mitsuba 3 | Optional ray caster, and its own integrator as a cross-check | Not the reference renderer. |
| Scene contract | OpenUSD plus a custom spectral-material schema | Neither MaterialX nor OpenPBR can carry tabulated spectra. USD is the only interchange every tool reads. |
| Spectra | openspeclib (Parquet, per-row quantity, geometry and SPDX licence) | Already exists, and its licence metadata lets us build commercial-safe material packs automatically. |
| Atmosphere | libRadtran as the default backend behind a plug-in interface; Eradiate as oracle | Open, covers UV to thermal. GPL, so it runs as an external process and is never linked or bundled. |
| Instrument model | Our own optics/SRF/geometry chain; Pyxel for detector effects | No open tool models smile, keystone, MTF and noise together on a 3D scene. |
| Interfaces | One service layer exposed four ways: CLI, HTTP API, MCP server, Web Studio | People and LLMs use the same validated operations. See [section 4.4](#44-interfaces-llm-first-and-interactive). |
| Primary UI | Web Studio (React + TypeScript) with a 3D viewport | Decided 2026-12-20. No install beyond the package; shares the backend with the MCP server. |
| Engine front end | Optional later add-on: Godot 4 (recommended), Unreal 5 as the alternative | See [section 5.2](#52-engine-front-end). Only needed for heavy 3D authoring and dynamics. |
| Tooling | mise (tool versions and tasks), uv (packaging), ruff (lint and format), pytest, mypy | One command to set up, one to check. |
| Orchestration | Python 3.12 package, containerised, batch-runner friendly | Matches the ML tooling that consumes the output. |

**How we know it is right.** A six-level verification ladder ([section 8](#8-verification-and-validation)): unit tests, closed-form radiometry, cross-renderer agreement, community benchmarks (RAMI/ROMC), instrument-model tests, comparison against real measurements (RadCalNet, NEON), and finally whether models trained on the output work on real imagery.

**Rough schedule.** A usable optical v1.0 (Phases 0–4) is about five to seven months for one to two engineers. This is a planning estimate, not a commitment.

---

## 2. Goals and non-goals

### Goals

1. Simulate passive optical sensors from 400 to 2500 nm: framing and pushbroom, multispectral and hyperspectral, satellite and airborne.
2. Make sensor configuration a data file, so one scene can be imaged by many sensor designs (band sets, GSD, MTF, noise, orbit).
3. Generate scenes three ways: from real-world geodata, procedurally, and by hand in an editor.
4. Emit ML-ready datasets with complete truth layers and provenance.
5. Carry a published validation report with every release.
6. Keep interfaces wavelength-agnostic and time-aware so thermal, LiDAR and SAR can be added without redesign.

### Non-goals for v1

- Thermal emission and heat transfer (Phase 6).
- Active sensors (Phase 7).
- 3D clouds and broken-cloud radiative transfer. V1 scenes are cloud-free, or use 2D cloud layers as labelled occluders.
- Polarisation.
- Photoreal RGB rendering for human viewing. The engine preview is a convenience.
- Replacing DIRSIG feature-for-feature.

### Primary use cases

| Use case | What it needs most |
|---|---|
| Training data for detection and segmentation | Throughput, label quality, scene diversity |
| Spectral unmixing and target detection research | Sub-pixel abundance truth, spectral variability within a class |
| Sensor trade studies (band selection, GSD, SNR, MTF) | Instrument model fidelity, fast re-imaging of a fixed scene |
| Algorithm testing (atmospheric correction, geolocation, cloud/shadow) | Known truth for every intermediate quantity |

---

## 3. Prior art: what exists and what we reuse

### 3.1 Why a new project is justified

No surveyed project combines GPU spectral scene rendering, a coupled atmosphere, an instrument chain and ML labels under a permissive licence. What each says about itself, on its maker's pages as read on 2026-12-22, and why it did not fit:

| Project | What its makers say | Why it is not the answer |
|---|---|---|
| DIRSIG (RIT) | Visible to thermal infrared, multispectral and hyperspectral imagery and LiDAR. Under an end-user licence agreement; new users take a three-day course with a training fee; a free edition and paid membership tiers ([RIT](https://www.rit.edu/dirs/dirsig/)) | Not open source, and training comes first. |
| DART (CESBIO) | Imaging radiometers and LiDAR, visible to thermal infrared, urban and natural landscapes; licences free for research and teaching ([CESBIO](https://www.cesbio.cnrs.fr/dart/)) | The licence terms stated are for research and teaching. |
| LESS 3.x | GPU ray tracing (OptiX, Vulkan ray query, Embree) with pushbroom geometry, spectral response, PSF/MTF and detector noise ([lessrt.org](http://lessrt.org/), [PyPI](https://pypi.org/project/less3d/)) | Free for academic teaching and qualifying non-commercial research; commercial use needs a separate written licence. |
| Eradiate | Radiative transfer with Mitsuba as its kernel, about 280 to 2500 nm, LGPL-3.0 ([repository](https://github.com/eradiate/eradiate)) | Aimed at radiative-transfer accuracy; we found no instrument chain or ML labels in it. An excellent reference to validate against. |
| Helios (Plant Simulation Lab) | Plants, canopies and landscapes; GPU radiation with auto-annotated camera and LiDAR imagery; LGPL-2.1-or-later ([repository](https://github.com/PlantSimulationLab/Helios)) | Built around plants, not overhead imaging with a sensor model; LGPL. |
| Isaac Sim (NVIDIA Omniverse) | USD-native synthetic data with RTX sensors; lidar and radar see "non-visual materials" named by tokens ([documentation](https://docs.isaacsim.omniverse.nvidia.com/latest/sensors/isaacsim_sensors_rtx_materials.html)) | We found no spectral rendering described. |
| JRM EO/IR plug-in for Unreal | Radiometric sensor imagery from 0.2 to 25 µm inside Unreal Engine, listed on Fab ([listing](https://www.fab.com/listings/7e781305-8e5e-4131-8af3-cc9b7e7a998f)) | A product for Unreal Engine, not a stand-alone open project. |

### 3.2 Reuse decisions

**Build on (dependencies)**

| Project | Role | Licence |
|---|---|---|
| Mitsuba 3 / Dr.Jit | Reference spectral path tracer | BSD-3-Clause (to confirm) |
| openspeclib | Spectral library and format | MIT (code); per-row data licences |
| OpenUSD | Scene contract | Modified Apache-2.0 |
| Pyxel (ESA) | Detector effects chain (CCD/CMOS) | MIT |
| pyBSM | GIQE / NIIRS image-quality reference | Apache-2.0 |
| Infinigen | Procedural terrain and vegetation geometry, exports USD | BSD-3 |
| Prague Sky Model (wide-range dataset) | Real-time spectral sky, 280–2480 nm in 55 channels | Apache-2.0 |
| libRadtran | Default atmospheric RT backend, run as an external process | GPL (not linked, not bundled) |

**Validate against (references)**

| Project | Used for |
|---|---|
| Eradiate | Oracle for coupled surface–atmosphere cases and RAMI scenes |
| RAMI / ROMC | Canopy radiative-transfer benchmark |
| 6SV (via Py6S) | Second opinion on atmospheric quantities |
| DIRSIG, LESS 3, DART | Cross-comparison on shared scenes, if licences can be obtained |
| HELIOS++ | LiDAR reference in Phase 7 |

**Learn from (design input, no dependency)**

| Project | Lesson |
|---|---|
| OGAIS (2025 paper) | Trace path geometry once, shade per band: 600 bands at about 2.4 times the cost of RGB. No code released. |
| Spectrify (2026 preprint) | Assign spectra by material identity, not colour. A synthetic-only network matched or beat real-trained ones on most of its test sets. |
| ISET3d / ISETCam | Scene radiance to optics to sensor pipeline structure |
| EnMAP EeteS, HySIMU | End-to-end instrument simulator structure |
| BlenderProc, Project AirSim, CARLA | Synthetic-data pipeline and engine-plugin ergonomics |
| EMIT methane work (2026) | Hybrid data, with a simulated signal injected into real backgrounds, transfers well |

### 3.3 Gaps this project fills

1. A permissively licensed GPU spectral scene renderer for remote sensing.
2. Engine tooling with per-material spectra across VNIR–SWIR.
3. An open chain from 3D scene through atmosphere to a pushbroom instrument with SRF, smile, keystone, MTF, noise and ADC.
4. ML-scale labelled hyperspectral output. The survey found no public, labelled, ML-scale synthetic hyperspectral overhead benchmark.
5. A published fidelity-ablation study for overhead spectral sim-to-real. The survey found none from 2023–2026.

---

## 4. Architecture

### 4.1 Overview

```mermaid
flowchart LR
  subgraph Authoring
    GEO[Geodata builder<br/>DEM, buildings, land cover]
    PROC[Procedural builder<br/>Infinigen, scatter rules]
    ENG[Game engine front end<br/>edit, place, preview]
  end
  LIB[(openspeclib<br/>spectra + licences)] --> MAT[Material packs]
  GEO --> USD
  PROC --> USD
  ENG <--> USD[(OpenUSD scene<br/>+ spectral material schema)]
  MAT --> USD
  ATM[Atmosphere backend<br/>libRadtran / 6S / Eradiate] --> LUT[(Atmosphere LUT cache)]
  USD --> R{Render backend}
  LUT --> R
  PLAT[Platform + pointing<br/>orbit or flight line] --> R
  R -->|reference| MI[Mitsuba 3]
  R -->|fast, later| FAST[Custom GPU tracer]
  MI --> RAD[At-aperture spectral radiance<br/>oversampled, fine spectral grid]
  FAST --> RAD
  RAD --> INST[Instrument model<br/>PSF, SRF, smile/keystone, noise, ADC]
  INST --> OUT[Products: DN, radiance, reflectance]
  R --> TRUTH[Truth layers<br/>materials, abundances, instances, geometry]
  OUT --> DS[(Dataset: Zarr / COG / ENVI + STAC)]
  TRUTH --> DS
```

### 4.2 Fidelity tiers

One scene contract, three ways to render it. Each tier is validated against the one above.

| Tier | Renderer | Use | Radiometric status |
|---|---|---|---|
| 2: Reference | Mitsuba 3, and Eradiate for coupled-atmosphere cases | Ground truth for validation; small production runs | Trusted, slow |
| 1: Production | Custom GPU spectral tracer (Phase 5), or Mitsuba on CUDA until then | Bulk dataset generation | Must match Tier 2 within stated tolerance |
| 0: Preview | The engine's own renderer, fed band-integrated albedos three bands at a time | Interactive authoring; quick looks | Indicative only, never used for training data without a waiver |

Tier 0 works because an RGB renderer is a three-band spectral renderer if you give it band-integrated reflectances and illumination and disable tone mapping. It is how the engine earns its place without owning the physics.

### 4.3 Components

**Scene contract (OpenUSD).** Meshes with instancing; a local east-north-up frame with a geodetic origin stored in stage metadata; UTC time for sun position and dynamics; semantic class and instance IDs as primvars. A custom applied schema carries what USD lacks:

- `orss:spectrum:ids`: one or more openspeclib spectrum ids (a set, so within-class variability can be sampled)
- `orss:brdf:model` and parameters (Lambertian, RPV, Ross-Li, Hapke, microfacet, Cox-Munk)
- `orss:transmittance:ids` for thin scatterers such as leaves
- `orss:variability`: how a texture or per-instance seed selects or scales among the spectra
- `orss:label:class`: the entry in the label taxonomy

glTF assets are converted into this form on import.

**Material system.** This is the largest realism risk in the project, because nearly all available 3D assets are RGB-textured and RGB does not determine NIR or SWIR reflectance. Rules:

1. Spectra are assigned by material identity, never derived from colour.
2. RGB or albedo textures only modulate spatially among a family of measured spectra for that material (the DIRSIG material-map approach).
3. A *material pack* is built from openspeclib by filter: `quantity = reflectance`, wavelength coverage, acceptable `geometry`, and a licence allowlist on the per-row SPDX `license`. The pack records every source id and citation, and that provenance travels into every output dataset.
4. Each class keeps many spectra, not one mean, so the generated data has realistic within-class variability.
5. Gaps (NaN bands, such as water-vapour regions in field spectra) are filled by documented rules and flagged.
6. The library `geometry` field matters: directional-hemispherical spectra are used as albedo; biconical and field spectra are accepted with a recorded caveat.

No open measured spectral BRDF database covers the SWIR, so angular behaviour comes from parametric models with spectral albedo from the library.

**Atmosphere.** A backend interface with a cache of look-up tables keyed by atmosphere state and geometry. Each backend returns, on the simulation spectral grid: direct solar irradiance at the surface, sky radiance distribution, path radiance for the view geometry, upward direct and diffuse transmittance, and spherical albedo.

- The surface scene is path traced under a sun and sky-dome emitter built from those tables.
- Path radiance and upward transmittance are applied per pixel; adjacency is modelled through the diffuse-transmittance and spherical-albedo terms with an environment-reflectance kernel.
- In gas absorption bands, two-way transmittance is computed by the RT code for the actual sun–view geometry, not as a product of band-averaged one-way terms, which is wrong where lines are saturated.
- Backends: libRadtran (default), 6S via Py6S, Eradiate (oracle), MODTRAN (if the user supplies a licence), and a simple analytic model for tests. The Prague wide-range sky model drives the real-time preview.

**Render backend interface.** Input: USD stage, atmosphere tables, camera rays or per-line poses, spectral grid. Output: spectral radiance per sub-pixel sample and truth AOVs. Mitsuba implements it first. Hundreds of narrow bands are expensive with hero-wavelength sampling (a few wavelengths per path), which is the motivation for the fast renderer's trace-once, shade-per-band design.

**Platform and geometry.** Orbit propagation (SGP4 from TLEs) or airborne trajectories; attitude with jitter; framing and pushbroom camera models with a pose per frame or per line; rigorous sensor model plus RPCs written to the product so outputs geolocate like real data.

**Instrument model.** Applied to radiance rendered finer than the sensor in both space and wavelength:

1. Spectral: band integration with per-band SRFs (Gaussian from centre and FWHM, or tabulated), with smile as a cross-track shift of band centres.
2. Spatial: system PSF as the product of optics (diffraction plus aberrations), detector footprint, motion smear and jitter; keystone as a wavelength-dependent spatial shift; then sampling to the detector grid.
3. Radiometric: radiance to electrons using aperture, focal length, optical transmission, QE and integration time; shot noise, dark current, read noise, PRNU, DSNU, striping, saturation; gain and quantisation to DN.
4. Calibration: optional inverse path to produce L1B radiance and TOA reflectance the way a ground segment would.

Sensors are YAML files validated by a schema. Initial presets: Sentinel-2 MSI, Landsat 8/9 OLI, Wyvern Dragonette, EMIT, EnMAP, AVIRIS-3, Tanager, and a generic template.

**Truth and outputs.**

| Product | Content |
|---|---|
| Sensor products | DN (L0-like), at-sensor radiance (L1B-like), TOA reflectance |
| Scene truth | Surface reflectance cube, material id, per-pixel material abundance fractions, class and instance masks, bounding boxes |
| Geometry truth | Height, depth, surface normal, per-pixel lat/lon, sun and view angles |
| Radiometric truth | Shadow fraction, direct and diffuse irradiance, path radiance, transmittance |
| Provenance | Scene seed, config hash, software versions, spectrum ids with licences and citations |

Formats: Zarr for cubes, COG for rasters, ENVI on request, STAC metadata, and loaders for common ML frameworks.

**Dataset factory.** Declarative randomisation over sun geometry, atmosphere state, view geometry, sensor parameters, material draws and object placement; deterministic seeding so any chip can be regenerated; a containerised batch runner that any workflow scheduler can fan out.

### 4.4 Interfaces: LLM-first and interactive

**One service layer, four surfaces.** All behaviour lives in `orss.services`: typed operations on projects, scenes, sensors, atmospheres, runs and results. The CLI, the HTTP API, the MCP server and the Web Studio are thin adapters over it. Nothing a person can do in the Studio is unavailable to an LLM, and the reverse.

**Scene spec.** The authoring document is a declarative, versioned scene specification (YAML or JSON, validated by pydantic models with published JSON Schemas). It names materials by library id or class, places objects, and sets time, sun and atmosphere. It compiles to the OpenUSD scene contract. A text document that validates with precise, path-addressed error messages is what makes scenes editable by an LLM and reviewable in a diff.

**Design rules for LLM use.**

1. Every operation is validated before it mutates anything, and returns structured errors that say what to change.
2. Edits are small, explicit operations (add object, set material, move, set sun) plus whole-document replace. Every edit creates a revision; any revision can be diffed and restored.
3. Long work (renders, dataset runs) is a job: submit, poll, cancel. Tools never block for minutes.
4. Tools return compact structured data and, where it helps, images: quick-look composites, truth overlays and spectral plots, so a multimodal model can look at what it made.
5. Discovery is built in: search spectra, list assets and sensor presets, fetch schemas and examples as MCP resources.
6. Operations are deterministic and idempotent where possible; the seed is always explicit.
7. A dry-run mode estimates cost (pixels, bands, samples, expected time) before a run is submitted.

**MCP server (`orss mcp`).** Built on the official Python MCP SDK, stdio and streamable HTTP. Tool groups:

| Group | Examples |
|---|---|
| Projects | create, open, list, summarise |
| Scenes | create, get, apply edits, validate, diff, restore revision, preview |
| Materials | search spectra, get spectrum, list material classes, build pack |
| Sensors | list presets, create or edit, validate, summarise (bands, GSD, SNR) |
| Atmosphere | set state, list presets |
| Runs | estimate, submit, status, cancel, list |
| Results | quick-look image, spectrum at pixel, statistics, truth layers, export |
| Validation | run a named validation case, fetch the report |

**Web Studio (`orss studio`).** A responsive single-page app: project browser; scene editor with a 3D viewport, object tree and material assignment; spectral library browser; sensor designer with band and SRF plots and a live SNR estimate; run queue with progress; results viewer with band selection, click-for-spectrum, truth overlays and side-by-side comparison. It talks only to the HTTP API. Scene edits made by an LLM through MCP appear live.

**CLI (`orss`).** The same operations for scripts and CI, plus `orss doctor` for environment checks.

---

## 5. Technology choices

### 5.1 Decisions and rejected alternatives

| Area | Choice | Rejected | Reason |
|---|---|---|---|
| Reference renderer | Mitsuba 3 | PBRT-v4 | PBRT's GPU path is OptiX only and it has no Python plugin system. Mitsuba's `specfilm` stores arbitrary bands with response functions, and custom sensors, emitters and BSDFs can be written in Python. |
| | | Eradiate as the main renderer | It is the right oracle but is not built for imagery throughput or instrument modelling. |
| Fast renderer (Phase 5) | Rust + wgpu, wavefront design, ray queries in compute shaders | OptiX | NVIDIA only. Kept as the fallback now that NVIDIA-only production is acceptable. |
| | | Vulkan RT pipelines via slang-rhi | Full pipelines are Vulkan/D3D12 only; no Metal pipeline. Ray queries are the portable subset. |
| | | An engine's built-in tracer | RGB materials and G-buffers; custom hit shaders in Unreal appear to need an engine fork. |
| Scene format | OpenUSD + custom schema | glTF only | No instancing at scale, weak layering, no schema mechanism for spectral data. |
| Atmosphere | libRadtran behind an interface | MODTRAN | Commercial; cannot ship. Supported as a user-supplied backend. |
| | | Writing our own RT solver | Decades of validation we would have to repeat. |
| Language | Python for orchestration and models; Rust for the fast renderer | C++ throughout | Python matches the users; Rust gives memory safety and the wgpu ecosystem for the one performance-critical part. |
| Configs | pydantic v2 models serialised as YAML | Ad hoc dicts | Sensor and scene configs are the public API and need validation and versioning. |
| Units | pint at API boundaries, plain arrays inside | None | Radiometric unit errors are the most common silent bug in this domain. |

Production rendering targets NVIDIA GPUs on Linux. The Mac is for authoring, unit tests and small scenes (Mitsuba LLVM; its newer Metal backend if it proves stable).

### 5.2 Engine front end

> **Decision (2026-12-20):** the primary interface is the Web Studio (section 4.4). A game-engine plugin is an optional later add-on for heavy 3D authoring and dynamics. The comparison below still applies to that add-on.

What the engine is for: flying around a scene, placing and moving objects, setting time and viewpoint, previewing band composites, and exporting the scene contract. At satellite GSDs, correct spectra, mixing, BRDF, atmosphere and sensor effects dominate realism; film-quality geometry does not. That weakens the usual case for the heaviest engine.

| | Godot | Unreal | Bevy | Omniverse Kit | Blender |
|---|---|---|---|---|---|
| Licence, from the maker (read 2026-12-22) | [MIT](https://godotengine.org/license/) | Epic's own licence agreement (its pages could not be read) | [MIT or Apache-2.0](https://github.com/bevyengine/bevy) | [NVIDIA licence agreements](https://docs.omniverse.nvidia.com/dev-guide/latest/common/NVIDIA_Omniverse_License_Agreement.html) | [GPL](https://github.com/blender/blender) |
| Our main concern, a judgement | We write more plumbing | Licence cost and terms, heavy builds | Young editing tools, changing API | Licence terms, hardware demands | Not a real-time engine |

**Recommendation: Godot**, integrated as an editor plugin (GDExtension) that reads and writes the scene contract and shows Tier 0 previews. It keeps the whole project open and light, and the plumbing cost is bounded.

**The honest counter-argument for Unreal:** in our judgement its world-building tools are the better ones. If hand-built, high-detail airborne or UAV scenes become central, Unreal is the better front end.

Because the engine only touches the scene contract, switching later costs a plugin rewrite, not a redesign. Phase 0 includes a one-week spike that builds the same small scene in both and scores them against the criteria above.

A Hydra render delegate for the fast renderer (Phase 5 stretch) would additionally make it appear as a viewport renderer in Blender, usdview and Omniverse.

---

## 6. Physics scope

### 6.1 Signal model

At-sensor spectral radiance for a line of sight:

```
L_sensor(λ) = L_path(λ) + T_up(λ) · L_surface(λ) + L_adjacency(λ)
```

`L_surface` is the path-traced solution of the rendering equation under direct sun and sky illumination, including inter-reflection, shadowing and transmission through thin scatterers. Detector signal in electrons for band *b*:

```
S_b = (A_det · Ω · t_int / hc) · ∫ L_sensor(λ) · τ_optics(λ) · QE(λ) · SRF_b(λ) · λ dλ
```

followed by the noise and quantisation chain in section 4.3.

### 6.2 What is modelled, by phase

| Effect | Phase 1 | Phase 2–3 | Later |
|---|---|---|---|
| Surface reflectance | Lambertian, measured spectra | RPV, Ross-Li, Hapke, microfacet, Cox-Munk water | Measured BRDFs if data appears |
| Vegetation | Opaque leaves | Leaf reflectance and transmittance, instanced canopies, PROSPECT-style leaf model | Fluorescence |
| Illumination | Sun + sky from 1D atmosphere | Terrain-aware sky occlusion, time-varying sun | 3D clouds |
| Atmosphere | Path radiance, transmittance | Adjacency, aerosol and water-vapour variation, terrain elevation dependence | Spherical-shell geometry for limb or twilight |
| Sensor geometry | Framing camera | Pushbroom with per-line pose, jitter, TDI | Whiskbroom |
| Sensor radiometry | Band integration | PSF, smile, keystone, full noise chain | Stray light, ghosting |
| Dynamics | Static | Moving objects sampled at line time | Platform vibration spectra |
| Thermal | n/a | n/a | Phase 6 |
| Water | Opaque surface with a measured spectrum | Cox-Munk glint on an opaque surface | Phase 8: waves, light inside the water, seabed |

### 6.3 Spectral sampling

- Simulation grid: nominally 1 nm from 400 to 2500 nm, finer than any target sensor so SRFs can be applied afterwards.
- Atmosphere tables use a band parametrisation (such as libRadtran's REPTRAN) resampled to that grid.
- Mitsuba path: wavelength importance sampling driven by the sensor's SRFs.
- Fast path: path geometry traced once with wavelength-independent sampling, radiance evaluated across the whole grid as a vector.

---

## 7. Data sources and licence policy

### 7.1 Spectra

openspeclib 0.3.0 provides 47,552 spectra across USGS splib07, ECOSTRESS, curated EcoSIS, DLR German urban, MADLib, SLUM and GHISA. Simulator-specific needs to raise against openspeclib:

- A query helper for "reflectance, covers 400–2500 nm, licence in allowlist, geometry in set".
- A material taxonomy mapping `material_category` and names to the simulator's label classes.
- Loaders for thermal emissivity collections already reserved (ASU TES) ahead of Phase 6.

### 7.2 Atmosphere, sun and sky

| Item | Use | Licence note |
|---|---|---|
| libRadtran 2.0.6 | Default RT backend | GPL; invoked as a process. Its numerical output is not covered by the GPL, so precomputed tables can be shipped. |
| Py6S / 6SV | Cross-check | Py6S is LGPL-3.0; 6S itself has no clear licence statement |
| Eradiate 1.3 | Oracle | LGPL-3.0; optional test dependency |
| TSIS-1 HSRS | Solar irradiance spectrum | Licence not stated in sources found; confirm |
| Prague Sky Model, wide range | Real-time sky | Apache-2.0, ground-level observer only |
| MERRA-2 / CAMS | Realistic aerosol and water-vapour distributions for randomisation | Confirm terms |

### 7.3 Geodata for real-world scenes

| Layer | Source | Licence note |
|---|---|---|
| Terrain | Copernicus DEM GLO-30; USGS 3DEP lidar where available | Free with attribution; public domain |
| Buildings, roads, land use, trees | OpenStreetMap extracts, turned into scenes by WP-2.10 | ODbL; attribution on images, share-alike on derived databases |
| Buildings | Overture (height, floors, roof shape); Microsoft Global ML Building Footprints | ODbL; CDLA-Permissive-2.0 |
| Land cover | ESA WorldCover, Dynamic World | CC BY 4.0 |
| Open 3D city models | 3DBAG (Netherlands), swissBUILDINGS3D, PLATEAU (Japan) | CC BY 4.0 or similar |
| Tree and canopy structure | NEON lidar, RAMI actual-canopy scenes, Wytham Woods TLS | Open; RAMI scene licence not stated |

### 7.4 3D assets

| Source | Use | Licence note |
|---|---|---|
| Poly Haven, ambientCG | Surface detail textures as spatial modulation | CC0 |
| Infinigen | Procedural terrain, plants, rocks | BSD-3 |
| Objaverse / Objaverse-XL | Objects (vehicles, aircraft, ships, structures) | Per object; filter to CC0 and CC-BY |
| Fab / Megascans | Optional, Unreal-centric | No redistribution; AI use is per listing |

The survey did not verify a permissively licensed source of vehicle, aircraft and ship models. Building a small curated, spectrally tagged target library is a Phase 3 task.

### 7.5 Licence policy

1. **Project code:** Apache-2.0 (recommended; patent grant, and compatible with Unreal's plugin rules should we need them).
2. **Copyleft tools** (libRadtran, `prosail`, HELIOS++): optional, process-isolated, never bundled or linked.
3. **Default material pack:** only rows whose licence permits commercial use and redistribution. Non-commercial, share-alike and unstated rows are opt-in packs with a visible flag in dataset provenance.
4. **Do not use:** Google Photorealistic 3D Tiles (terms prohibit offline use, caching and machine analysis); bulk download from Cesium ion; ShapeNet and non-commercial Objaverse subsets for commercial ML.
5. **Needs a legal read:** ODbL share-alike on scene databases derived from OSM or Overture buildings (rendered imagery is likely a "produced work", distributed scene files may not be); EnMAP and PRISMA redistribution limits when publishing validation data.

---

## 8. Verification and validation

Verification asks whether we solved the equations correctly. Validation asks whether the equations describe the real world well enough for the purpose. Each level below has an oracle that does not depend on our own code.

### 8.1 The ladder

| Level | Question | Oracle | Runs |
|---|---|---|---|
| L0 | Are the building blocks numerically right? | Mathematics | Every commit |
| L1 | Does the renderer reproduce closed-form radiometry? | Analytic solutions | Every commit |
| L2 | Do our renderers agree with each other? | Mitsuba 3 as reference | Every commit (small), on demand (GPU) |
| L3 | Do we agree with the community's benchmarks? | RAMI/ROMC, Eradiate, 6SV, libRadtran | Every release |
| L4 | Does the instrument model impose exactly what was configured? | Measurement standards applied to our own output | Every release |
| L5 | Do simulations match real measurements? | RadCalNet, NEON, real satellite imagery | Per milestone |
| L6 | Is the data useful for ML? | Performance on real imagery | Per milestone |

### 8.2 Test content and acceptance criteria

Tolerances are starting targets, to be tightened or justified as the uncertainty budget is built.

**L0: numerical building blocks**
- Spectral resampling and SRF convolution conserve band integrals; compared against analytic Gaussians.
- Solar position against an independent ephemeris: under 0.01°.
- Sampling routines pass chi-square tests (the approach Mitsuba's own test suite uses).
- Unit round-trips; same seed gives bit-identical output on the same backend.

**L1: closed-form radiometry**

| Case | Expected | Tolerance |
|---|---|---|
| Lambertian plate under collimated sun | L = ρ(λ)·E(λ)·cos θ / π in every band | 0.1% plus Monte Carlo standard error |
| White furnace (closed, ρ = 1) | Uniform radiance; no energy gained or lost | 0.1% |
| Grey furnace (ρ < 1) | Geometric series L = Lₑ / (1 − ρ) | 0.1% |
| Two facing plates | Inter-reflection from form factors | 0.5% |
| Shadow edge and penumbra | Geometric position and width for a finite sun disc | 0.1 pixel |
| Flat mixed pixel | Pixel spectrum equals abundance-weighted endmember sum | 0.1% |
| Direct beam through atmosphere | Beer–Lambert with the table's optical depth | 0.1% |
| Rayleigh-only sky | Published Rayleigh optical depth formula and single-scattering solution | 1% |

**L2: cross-renderer agreement**
- Scene suite: spectral Cornell box, urban canyon, instanced canopy, water with glint, terrain with cast shadows.
- Per band: bias under 0.5%, relative RMSE under 1% after convergence, judged with a statistical test against the estimated Monte Carlo variance so noise is not mistaken for error.
- Truth layers (abundances, ids, depth) must match exactly or to a stated sub-pixel tolerance.

**L3: community benchmarks**
- RAMI-3 homogeneous and heterogeneous canopies through ROMC in validate mode: BRF inside the reference envelope.
- RAMI-IV/V actual canopies (Järvselja, Wytham Woods, savanna) against published results and Eradiate.
- RAMI4ATM coupled surface–atmosphere cases against Eradiate.
- Atmospheric quantities (path radiance, transmittance, sky irradiance) for standard atmospheres against 6SV and libRadtran: within 1–2% in window bands, with absorption bands reported separately.

**L4: instrument model**

| Property | Method | Target |
|---|---|---|
| MTF | Slanted-edge analysis (ISO 12233) on a rendered edge target; compare with the configured system MTF | Within 3% at Nyquist |
| Noise and gain | Photon transfer curve from flat fields (EMVA 1288 method) recovers configured gain, read noise, full well | Within 2% |
| SNR | Against the analytic radiometric budget | Within 2% |
| SRF and smile | Narrow-line source scene recovers band centres and widths across track | Within 0.1 nm or 2% of FWHM |
| Keystone | Point-source grid | Within 0.05 pixel |
| Geolocation | Reproject rendered ground control points through the written sensor model or RPCs | Under 0.5 pixel |
| Image quality | GIQE / NIIRS from pyBSM consistent with measured MTF and SNR | Reported |

**L5: real-world comparison**
1. **RadCalNet sites** (for example Railroad Valley, Gobabeb, La Crau): simulate top-of-atmosphere reflectance from site surface reflectance and measured atmosphere; compare with the RadCalNet TOA product and a coincident real acquisition (Sentinel-2, Landsat, EMIT, Dragonette). Target: within the combined uncertainty, roughly 3–5%.
2. **NEON digital twin.** NEON sites publish airborne 426-band imagery (380–2510 nm), lidar and field data together. Build one site from its lidar and field spectra, simulate the NEON spectrometer, and compare radiance statistics, per-class spectra, shadow fractions and cross-track BRDF trends against the real flight lines. This is the main end-to-end test.
3. **Järvselja** RAMI stand against HYPERNETS multi-angle reflectance.
4. **Sensor-specific look-alike tests** using open imagery (Wyvern Open Data, Planet Tanager, EMIT, AVIRIS-3): do noise, sharpness and spectral statistics of simulated chips fall inside the distribution of real chips over similar land cover?
5. **DIRSIG cross-comparison** on a shared scene, if access is available.

**L6: ML utility**
- Train on synthetic, test on real, for two or three tasks chosen with the first users (for example land-cover or material segmentation, vehicle or vessel detection, sub-pixel target detection).
- Mixed-data curves at 1%, 10% and 100% of the real training set. The literature's consistent finding is that synthetic data helps most with little real data and in unseen geographies, so that is where we measure.
- Distribution checks: per-class spectral mean and covariance, spectral angle distributions, spectral precision and recall. FID with ImageNet features is avoided; it transfers poorly to this domain.
- **Fidelity ablation:** switch off atmosphere variation, PSF, noise, BRDF, adjacency and spectral variability one at a time and measure the effect on real-data performance. This tells us where to spend rendering cost, and nobody appears to have published it.

### 8.3 Process

- Reference data is versioned and fetched by manifest with checksums; nothing licence-restricted is committed.
- Golden outputs have per-case tolerances stored next to them; a tolerance change needs review like code.
- Every release publishes a validation report (machine-readable plus a rendered summary) listing each case, result, tolerance and software versions.
- An uncertainty budget document tracks each contribution (spectral library measurement error, atmosphere model, Monte Carlo noise, instrument parameters).
- Known limitations are documented per release, so nobody mistakes an unmodelled effect for a validated one.

---

## 9. Roadmap

Durations assume one to two engineers and are estimates.

### Phase 0: Foundations and spikes (2–3 weeks)

- Repository, licence, CI, coding standards, architecture decision records.
- Spikes, each ending in a short written result:
  - **S1** Mitsuba 3 across 400–2500 nm with `specfilm` on CUDA and on the Mac. Its default 360–830 nm range is a compile-time setting, so confirm whether tabulated spectra plus SRF-driven sampling suffice or a custom build is needed. Measure noise against samples for 30 and 300 bands.
  - **S2** openspeclib to material pack, with licence filtering and gap handling.
  - **S3** libRadtran table generation and cache format.
  - **S4** Engine comparison: the same small scene in Godot and Unreal, scored against section 5.2.
  - **S5** Draft USD schema and a round trip through usdview.
- Resolve the items in section 13.

**Gate G0:** engine choice, scene schema v0 and spectral-range approach are decided.

### Phase 1: Radiometric core MVP (6–8 weeks)

- Spectral grid, units, resampling; material packs; Lambertian materials.
- Atmosphere backend interface with libRadtran; sun and sky emitters; path radiance and transmittance.
- Mitsuba render backend; framing camera; at-aperture radiance cube in Zarr.
- L0 and L1 suites in CI.

**Exit:** all L1 cases pass; a flat, uniform site reproduces libRadtran's top-of-atmosphere radiance within 2% across 400–2500 nm.

### Phase 2: Instrument model (4–6 weeks)

- SRF, PSF, smile, keystone, noise chain, ADC; sensor YAML schema and presets.
- Orbit and flight-line geometry; pushbroom rendering; RPC and sensor-model output.
- L4 suite.

**Exit:** L4 targets met; a Sentinel-2 preset reproduces published SNR at reference radiance within 10%.

### Phase 3: Scenes and truth (6–8 weeks)

- USD schema v1; glTF import; geodata scene builder; procedural scatter; curated target library.
- BRDF models; leaf transmittance; instanced vegetation.
- Truth layers including sub-pixel abundances; label taxonomy.
- Engine plugin v0: open, edit, place, preview, export.
- L3 suite (ROMC, RAMI actual canopies).

**Exit:** ROMC validate mode passed; one real-world area of about 5 km square is built from geodata and rendered with full truth.

### Phase 4: Dataset factory and first validation campaign (4–6 weeks)

- Randomisation, seeding, batch runner, dataset writers, STAC, provenance.
- L5: RadCalNet comparison and the NEON digital twin.
- L6 pilot: first train-on-synthetic, test-on-real experiment.

**Exit: v1.0 optical.** A published validation report, a first public dataset, and throughput measured in chips per GPU-hour.

**Gate G1:** is Mitsuba on CUDA fast enough for the datasets we want? If yes, Phase 5 is deferred and effort goes to scene diversity. If no, proceed.

### Phase 5: Fast renderer (8–12 weeks, conditional)

- Wavefront spectral path tracer with trace-once, shade-per-band reuse; band output to storage buffers (render-target limits rule out hundreds of attachments).
- L2 equivalence suite against Mitsuba as a merge requirement.
- Live spectral preview in the engine; optional Hydra delegate.

**Exit:** L2 tolerances met on the full suite; at least a tenfold throughput gain at 200+ bands.

### Phase 8: Water and bathymetry (before thermal)

Owner's request of 2026-12-21, moved ahead of thermal and the active sensors on 2026-12-23 because it serves optical remote sensing. Phase numbers are names, not an order: this phase comes before Phases 6 and 7. The aim is water realistic enough to develop and test bathymetry methods: the depth is known exactly, and the light travels through the surface, down, off the bottom and back.

**What the user can set**

| Setting | Meaning | Notes |
|---|---|---|
| Waves | Wind speed, direction and fetch, or a given wave spectrum; swell; calm water | Resolved waves as geometry, smaller ones as a slope distribution, so that total slope variance does not depend on pixel size |
| Turbidity | Suspended mineral particles, g m⁻³ | Absorption and scattering per unit mass, by particle type |
| Algae and cyanobacteria | Chlorophyll-a and phycocyanin, mg m⁻³; mixed through the water, in a layer, or as surface scum | Cyanobacteria are told apart by phycocyanin absorption near 620 nm; scum is a surface material with patches |
| Dissolved organic matter | Absorption at 440 nm, m⁻¹, and spectral slope | Needed for lakes and coasts: it darkens the blue |
| Depth | A constant, a slope, or a bathymetry grid read like a DEM | Vertical datum and water level stated; tide as an offset |
| Benthic cover | Materials and fractions on the bottom: sand, mud, rock, seagrass, macroalgae, coral | Uses the layered surfaces of ADR-0002 |

**The light path**

- Refraction and Fresnel reflection at the wavy surface in both directions, total internal reflection, and the n² change of radiance across it. The bottom appears shallower and displaced off nadir; truth layers use the real position.
- Absorption and multiple scattering in the water, from the inherent optical properties (absorption, scattering, phase function) of water and its constituents. Sun and sky glint, whitecaps, and light focused by waves on a shallow bottom.
- Scattering depends on wavelength inside the medium, so the trace-once method of ADR-0001 does not carry over unchanged. A design record decides between path reweighting, wavelength groups and a precomputed water column before any code is written.
- Later options: Raman scattering, chlorophyll and phycocyanin fluorescence, polarisation.

**Truth layers:** water depth, bottom position, bottom cover fractions, constituent concentrations, glint radiance, water-leaving radiance, and the share of the signal that came from the bottom.

**Validation**

| Case | Reference |
|---|---|
| Flat surface | Fresnel equations and Snell's law, closed form |
| Absorbing water without scattering over a known bottom | Beer–Lambert along the refracted path, closed form |
| Sun glint against wind speed | Cox and Munk (1954) slope statistics |
| Light field in deep and shallow water | Canonical problems of Mobley et al. (1993), published values |
| Shallow-water reflectance against depth | Maritorena et al. (1994) and Lee et al. (1998, 1999), inside their stated validity |
| Bathymetry end to end | Band-ratio (Stumpf et al., 2003) and model-inversion retrievals on simulated images recover the known depth in clear water, and fail in turbid water beyond the depth where the bottom signal drops below the noise |

**Steps:** design record and data survey; flat clear water over a bottom; constituents; waves and glint; algae, cyanobacteria and scum; bathymetry grids and benthic cover; end-to-end bathymetry study.

**Needs first:** refracting and glossy surfaces, terrain grids (WP-2.9), layered surfaces (WP-1.13), the instrument noise model. Green lidar bathymetry follows once both this phase and lidar (Phase 7) exist.

**Known gaps:** OpenSpecLib has very few cyanobacteria, coral and mud spectra, and no optical properties of water or its constituents were found in it by name. Openly licensed sources must be found, and each download approved. HydroLight, the usual reference code, is commercial: published results are used instead.

**Exit:** all validation cases pass, and simulated depth retrieval is documented with its limits.

---

### Phase 6: Thermal (MWIR/LWIR)

Design: [ADR-0007](adr/0007-thermal.md), 3 to 14 µm, packages WP-6.1 to 6.17. Built after optical v1.0; until then bands beyond 2600 nm are refused (WP-6.0b).

- **Radiation first:** emission joins the path histories of the one trace; temperatures given by the user, sunlit and shaded; night runs. Needs no new data.
- **Then the air:** a second gas table (HITRAN 689–3930 cm⁻¹, continuum from the user's own copy), path emission and downwelling; reflected sun in the MWIR; scattering last.
- **Then a one-dimensional heat balance** with weather, shadow history and sky view from the renderer. Coupled three-dimensional heat transfer is out of scope.
- **Instrument and labels:** NEdT, warm optics, two-point calibration, brightness temperature; surface temperature and emissivity truth.
- Validation: closed forms (isothermal cavity, two plates), then a lake at night, ECOSTRESS, Landsat TIRS, SURFRAD and HyTES, subject to the owner's approval of the data.

### Phase 7: Active sensors

- LiDAR first (time-of-flight on the existing ray tracer, waveform and discrete returns), validated against HELIOS++.
- SAR last: coherent simulation is a different rendering problem (phase history, speckle, layover) and should be scoped as its own project.

## 10. Repository layout and engineering practice

```
orss/
  core/         spectral grids, units, resampling
  geo/          places on Earth: map projections and local frames
  osm/          reading saved OpenStreetMap extracts
  specs/        shared base for config documents: model base, id and path rules, issue types (no numerical dependencies)
  materials/    openspeclib packs, BRDF models, USD schema
  atmosphere/   backend interface, libRadtran / 6S / Eradiate adapters, LUT cache, sky
  scene/        USD I/O, geodata and procedural builders, canonical test scenes
  render/       backend interface; mitsuba/; fast/ (Rust crate, Phase 5)
  platform/     orbits, trajectories, pointing, camera geometry
  instrument/   optics, SRF, detector, noise; presets/
  truth/        truth-layer and label writers
  io/           Zarr, COG, ENVI, STAC
  factory/      randomisation, batch runner
  services/     the one service layer: projects, scenes, sensors, runs, results
  cli/          `orss` command
  api/          HTTP API (FastAPI)
  mcp/          MCP server
studio/         Web Studio (React + TypeScript + Vite)
validation/     L1–L6 cases, reference-data manifests, report generator
docs/           this plan, decision records, physics notes
```

- Python 3.12; mise pins tool versions and defines project tasks (`mise run setup`, `check`, `test`, `studio`); uv manages dependencies and the lockfile; ruff lints and formats; mypy; pytest with property-based tests where they fit.
- CI on every PR: lint, types, L0–L1, small L2 on CPU. A GPU job on a self-hosted NVIDIA runner for full L2, started on demand. Release job for L3–L4 and the validation report.
- Architecture decision records for every choice in sections 5 and 12.
- Physics notes for each model: equations, assumptions, validity range, references.

---

## 11. Risks

| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| 1 | RGB assets cannot be given credible spectra, so scenes look right in RGB and wrong in SWIR | High | High | Material-identity mapping, curated spectrally tagged asset library, material packs with many spectra per class |
| 2 | Synthetic-to-real gap persists despite physical accuracy | Medium | High | L6 pilot as early as Phase 4; hybrid data (simulated targets on real backgrounds); fidelity ablation to direct effort |
| 3 | Mitsuba's visible-range defaults complicate SWIR work | Medium | Medium | Spike S1 before anything depends on it; Eradiate has already solved this on a Mitsuba fork |
| 4 | Hundreds of bands make Mitsuba too slow for production | Medium | Medium | Measured at S1 and G1; Phase 5 is the planned response |
| 5 | Two renderers drift apart | Medium | High | L2 equivalence as a merge gate; shared scene contract and material evaluation; fast renderer deferred until the reference is stable |
| 6 | Atmosphere backend licensing limits distribution | Low | Medium | Process isolation; ship precomputed tables; pluggable backends |
| 7 | Engine or graphics API churn (UE6, experimental RT in Godot and wgpu) | High | Low | Engine isolated behind the scene contract; OptiX fallback for the fast renderer |
| 8 | Data licences contaminate datasets meant for commercial ML | Medium | High | Per-spectrum licence allowlists, provenance in every output, legal read on ODbL |
| 9 | Scope creep into thermal and active sensing | Medium | Medium | Interfaces prepared now, implementation gated behind v1.0 |
| 10 | Validation data or reference codes are inaccessible | Low | Medium | Primary oracles (analytic, Mitsuba, Eradiate, ROMC, NEON) are all open; DIRSIG and LESS are optional extras |

---

## 12. Decisions needed

| # | Decision | Status |
|---|---|---|
| D1 | Primary UI and engine front end | **Decided:** Web Studio is primary; Godot is an optional later add-on |
| D2 | Project licence | **Decided:** Apache-2.0 |
| D3 | First target sensors | **Decided (default):** Dragonette, Sentinel-2 MSI, and one full-range imaging spectrometer (EMIT or Tanager) |
| D4 | First ML task for L6 | Open; needed before Phase 5 |
| D5 | Access to DIRSIG or MODTRAN for cross-comparison | Open; useful, not required |
| D6 | Staffing | **Decided:** agent-driven development under an orchestrator, see ORCHESTRATION.md |
| D7 | GPU for tests | **Decided:** CPU-only for now; GPU paths are written but marked unverified until a GPU is available |
| D8 | Units library | **Decided:** explicit unit suffixes in names and schemas (`_nm`, `_deg`); no runtime units library in v0 |

---

## 13. Claims to confirm in Phase 0

The survey could not verify these from a primary source.

- Mitsuba 3: licence (believed BSD-3-Clause), exact 3.9.x release dates, and whether Metal variants ship in the PyPI wheels.
- Eradiate: whether it can execute on GPU.
- Unreal 5.9 EULA wording, including whether headless render nodes count as seats. Epic's pages could not be read directly.
- Fab / Megascans terms on AI use after November 2026 (press reports only).
- LESS 3.x (`less3d`) and Pyxel version numbers: the survey returned the same version and date for both, which suggests an error.
- Licences for 6S, TSIS-1 HSRS, HITRAN data, RAMI scene files, HYPERNETS data, and RadCalNet terms of use.
- Wyvern Open Data and NEON AOP licences from their primary pages (reported as CC BY 4.0 and CC0).
- Spectrify (arXiv 2611.33042): repository location and licence.
- Whether 3D MYSTIC remains outside the public libRadtran distribution.
- A permissively licensed source of vehicle, aircraft and ship models.

---

## Appendix: key links

| Topic | Link |
|---|---|
| Mitsuba 3 docs (variants, films, custom plugins) | https://mitsuba.readthedocs.io |
| Eradiate | https://github.com/eradiate/eradiate |
| openspeclib | https://github.com/null-jones/openspeclib |
| OpenUSD | https://github.com/PixarAnimationStudios/OpenUSD |
| libRadtran | https://www.libradtran.org |
| Prague Sky Model | https://github.com/PetrVevoda/pragueskymodel |
| Pyxel | https://pypi.org/project/pyxel-sim |
| pyBSM | https://pypi.org/project/pybsm |
| Infinigen | https://github.com/princeton-vl/infinigen |
| RAMI | https://rami-benchmark.jrc.ec.europa.eu |
| ROMC | https://romc.jrc.ec.europa.eu |
| RadCalNet | https://www.radcalnet.org |
| NEON AOP | https://www.neonscience.org/data-collection/airborne-remote-sensing |
| DIRSIG | https://dirsig.cis.rit.edu |
| LESS | https://github.com/jianboqi/lessrt |
| Helios (Plant Simulation Lab) | https://github.com/PlantSimulationLab/Helios |
| HELIOS++ | https://github.com/3dgeo-heidelberg/helios |
| OGAIS paper | https://www.mdpi.com/2072-4292/17/11/1841 |
| Hero-wavelength sampling | https://cgg.mff.cuni.cz/publications/hero-wavelength-spectral-sampling/ |
| Godot RenderingDevice | https://docs.godotengine.org/en/stable/classes/class_renderingdevice.html |
| wgpu | https://github.com/gfx-rs/wgpu |
| Overture buildings | https://docs.overturemaps.org/guides/buildings |
| Copernicus DEM | https://dataspace.copernicus.eu |
