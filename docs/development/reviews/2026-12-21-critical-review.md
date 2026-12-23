# Critical review of the project, 2026-12-21

An independent reviewer assessed the approach, plan, functionality and structure at the owner's request. This page records what it recommended and what was decided. The owner asked for the improvements to be implemented autonomously.

**Verdict.** The architecture is right: transfer rendered separately from atmosphere and sensor (ADR-0001) is the best decision in the project. The order of work was not. After about 26 hours there were 28,000 lines of source, no renderer and no image, because effort went into hardening file formats and the job runner. And one render per wavelength could not produce an ML dataset on this hardware: 10,000 chips would take weeks.

| # | Recommendation | Decision |
|---|---|---|
| R1 | Trace each light path once, record which materials it touched, and apply all spectra afterwards, instead of one render per wavelength | **Adopted**, subject to a formal spike (WP-1.5a). S1c stays as the independent check |
| R2 | Build a thin end-to-end chain now; rendering was never blocked by materials or atmosphere | **Adopted** (WP-1.12, 1.10a) |
| R3 | Review in proportion to risk; stop hardening local files against attackers | **Adopted** (ORCHESTRATION.md) |
| R4 | A multiple-scattering atmosphere before the interfaces; then gases; then a measured solar spectrum | **Adopted**. Installing libRadtran and downloading a solar spectrum need the owner's approval |
| R5 | Bind scenes to material classes, with the taxonomy in the simulator and a small hand-checked starter pack | **Adopted** (WP-2.0) |
| R6 | One acquisition block for sun, view and altitude; abundance, shadow and height as truth outputs | **Adopted** (WP-2.0, 1.5b) |
| R7 | Tests for orientation, label alignment, shadow colour, sloped receivers; a real Sentinel-2 comparison at M2 | **Adopted** (WP-1.10a, 1.10b, 2.8). The download needs approval |
| R8 | Ten assets proved through the renderer before breadth | **Adopted** |
| R9 | Parallel tests, no tests for documentation-only pushes, a render extra | **Adopted** (WP-0.5) |
| R10 | Split `errors.py`, a real public API, a newcomer page, prune worktrees | **Adopted**, after the open branches merge |

## The evidence for R1

The reviewer's prototype was throwaway code and is not in the repository; spike WP-1.5a rebuilds it with tests. The orchestrator repeated both measurements, the first on a different scene, sun and seeds.

| Measurement (Metal, Apple M2) | Reviewer | Orchestrator |
|---|---|---|
| Pixel z-score RMS against Mitsuba's `path` | 1.04 | 1.02 (46,507 values, largest 5.3) |
| Image mean, relative difference | within 0.04% | within 0.023% |
| Noise of one render, histories against reference | 5.1% and 5.2% | 3.15% and 3.15% |
| 512x512, 64 samples, 421 wavelengths, 3 vertices: one render per wavelength | 223 s | 220 s |
| The same with histories (trace and shading) | 1.5 to 2 s | 1.5 s |

One of the orchestrator's three image means differed by 3.2 standard errors (0.023%); the spike should establish whether that is chance. Tested for Lambertian surfaces and direct sun only. Untested: vegetation, thousands of materials, glossy surfaces, and the sky term's accuracy.

## What could be badly wrong and still pass the planned tests

Mirrored or rotated images; labels offset from the radiance; shadows too dark or the wrong colour; wrong depth of gas absorption bands; wrong reflectance level of materials; surfaces with no texture; airborne altitude ignored. Each now has a named test or package above.
