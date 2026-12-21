# Status

Live state of the work packages in [WORK_PACKAGES.md](WORK_PACKAGES.md). Updated by the orchestrator at every merge.

**Current milestone:** M1 (first end-to-end radiance cube and L1 validation suite)
**Last updated:** 2026-12-21

**Milestones reached:** M0 on 2026-12-20. A fresh clone passes `mise run setup` and `mise run check` locally (macOS arm64) and in GitHub Actions (Ubuntu, run 50667863892).

## Work packages

| ID | Title | State | Branch | Reviews | Notes |
|---|---|---|---|---|---|
| WP-0.1 | Repository scaffold | **Merged** 2026-12-20 | `wp/0.1-scaffold` | Code: approve with fixes (1 major, 6 minor). Adversarial: no blockers (4 major, 10 minor; 77 mutations tried, suite repeatable in 20+ configurations) | 17 fixes applied and verified by the orchestrator (167 tests, 100% coverage). Follow-ups not done: stricter `.editorconfig`/`.gitignore`/docs tests; killing orphaned probe grandchildren on timeout; progress feedback during the 60 s Mitsuba probe |
| WP-0.2 | Spike S1: Mitsuba 400–2500 nm | **Merged** 2026-12-20 (16 fixes verified: root check and 8 spike slow tests pass) | `wp/0.2-mitsuba-swir-spike` | Scientific: central claim supported with qualifications (3 major, 6 minor). Code: approve with fixes. Adversarial: physics holds, test too loose (2 major, 9 minor) | Confirmed independently: stock Mitsuba 3.9.1 is correct to 2500 nm via `specfilm` (plate within 2e-5, furnace within 3e-4 on CPU). The spike's cost projection and channel-design advice were overturned; see [ADR-0001](adr/0001-render-decomposition.md) |
| WP-0.3 | Spike S1b: spectral sky and textures | **Merged** (`1d4b0ef`), with the corrections from scientific review (WP-0.3b) | merged | Scientific: no blocker, 5 major, all corrected in the write-up and tests | 49 slow rendering tests pass in the orchestrator's own run. Open design decisions for WP-1.5: how the solar aureole is represented; what defines the isotropic sky basis for 3D scenes; normalisation of sky basis shapes |
| WP-0.4 | Spike S1c: common random numbers across wavelengths | **Merged** 2026-12-21, with the corrections from scientific review (WP-0.4b) | merged | Scientific: safe to adopt with conditions (1 blocker, 4 major; the write-up and tests corrected) | 33 slow tests pass. Justified by consistency across bands (mixed-pixel residual about 1e-8 against 4 to 18% for a spectral render) and sensor independence, not by cost. Conditions for WP-1.5: wavefront variant or a keep-alive channel (a material that is exactly zero breaks path sharing on `scalar_rgb`); path depth from the highest albedo (40 to 60 for dense canopies); transfer wavelengths chosen from the material spectra (uniform 5 nm is 2 to 6% wrong on the red edge); a restricted list of materials. Nine requirements in `spikes/s1c_common_random_numbers/RESULT.md` |
| WP-1.1 | Spectral core | **Merged** 2026-12-20; follow-ups 1.1b and 1.1c merged the same day | `wp/1.1-spectral-core`, `wp/1.1b-response-guard`, `wp/1.1c-spectrum-arrays` | Three first-round reviews, then a scientific and an adversarial re-review of the fix round (1 blocker, 9 major) | The re-review blocker (lowering `min_coverage` switched off the undersampling guard) is closed: the orchestrator re-ran the reproduction and the band is refused at 20 of 20 grid offsets. Also closed: phase-dependent acceptance, tables default to the projected rule, `BandSet` pickles, explicit-result spectrum arithmetic, output-size limit. 670 tests, 100% coverage |
| WP-1.2 | Config schemas | **Merged** (`dc8a95d`) | merged | Three reviews, two fix rounds. Both adversarial blockers closed and re-checked by the orchestrator (a 300 KB document that produced 865 MB of issues now produces 0.3 MB in 0.02 s) | 1,654 tests on merged main, 98.8%. Known: default test run now takes about 3 minutes; a 2.3 MB YAML document with 45,000 bad objects takes about 2 s in the YAML parser |
| WP-1.3 | Material packs | **Merged** (`ed54381`); CI green on `main` (`725dcbd`) | merged | Three reviews, then two fix rounds (1.3d–h, 1.3i–j) with full re-review between; all blockers closed and re-checked by the orchestrator on the real release | 5,389 tests on merged main. Default pack 24,956 spectra. Follow-up: finish the `_nm` rename of two record fields and make `Selection.from_dict` raise the package's error (small clean-up package) | Pack policy WP-1.3k merged 2026-12-21: 27,518 spectra; attributions verified on load; a review found and removed 150 field spectra admitted as laboratory ones |
| WP-1.4 | Atmosphere interface + analytic backend | **Merged** 2026-12-21 | merged | Three first reviews, fix round 1.4e to 1.4h, scientific re-review (no blocker), corrections 1.4i | Checked against the reviewer's independent multiple-scattering solver. For preview only: path radiance is about 20% low in clear air and up to 64% low at the limit it accepts; every result now carries an accuracy note. A multiple-scattering backend (WP-1.4j) is in development |
| WP-1.5 | Render interface + Mitsuba backend | Spike 1.5a done: path histories adopted with limits; backend (1.5b) in development | `wp/1.5a-path-histories`, `wp/1.5b-render-backend` | Tier A review with 1.5b | Unbiased against Mitsuba, S1c, a radiosity solution and closed forms. About 6 s for a 256 by 256 image at 421 wavelengths (simple scene), 25 to 36 s for a dense canopy |
| WP-1.6 | Instrument model v0 | **Merged** (`8562bbd`); CI green on `main` (`725dcbd`) | merged | Three reviews, two fix rounds (1.6a physics, 1.6b streaming, 1.6c final), three re-reviews approving subject to 1.6c | 4,015 tests on merged main. Reproduces HYPSO-1's published design SNR (133.1 against 133). Orchestrator verified signal electrons from first principles (2e-9), block-size independence, no-data handling and seed domain separation |
| WP-1.7 | Product I/O | **Merged** (`a294c81`); CI green on `main` (`725dcbd`) | merged | Three reviews; fix round of eight packages (1.7e–i and a race fix); adversarial re-review confirmed both blockers and all seven majors closed (55 hostile metadata variants, 160,504 fuzzed compressed frames) and found two new majors, fixed in 1.7i and reproduced by the orchestrator | 3,265 tests on merged main. Known limits, documented: chunks swapped by someone with write access to a store are not detected; ENVI headers are not authenticated |
| WP-1.8 | Services, project store, jobs | **Merged** 2026-12-21, with the job runner's API fixes (1.8g) | merged | Two code reviews and two adversarial reviews; all blockers and data-loss findings closed | Orchestrator raced 150 deletes against saves: no acknowledged save was lost. Workspaces address projects by name; every error has a stable code |
| WP-1.11 | Clean-up: unit names, loader errors, build-request schema | **Merged** 2026-12-21 | `wp/1.11-cleanup` | Orchestrator review only (no physics; small scope): old names gone, bad loader input raises the package's errors, schemas current | 5,588 tests on merged main. Pack format 2.1.0 to 2.1.1 (patch: file columns unchanged, old packs still load) |
| WP-1.9 | Gas absorption | Runtime (1.9a) **merged** 2026-12-21, tested on synthetic lines; table builder (1.9b) in development | | Tier A review with 1.9b | Own table from HITRAN lines instead of libRadtran: [research](research/gas-absorption-and-solar.md). Standard AFGL gas profiles are not included yet |
| WP-1.10 | End-to-end pipeline + L1 suite | Oracles (1.10c) merged; `orss run` (1.10a) in development; render backend (1.5b) in development | | | Ten groups of cases, each oracle checked by a second method. No real renderer has been run against them yet |
| WP-1.12 | Radiance assembly | **Merged** 2026-12-21 | merged | One combined scientific, code and robustness review (no error in the equation; 5 fixes) | Orchestrator checked it against light bounced step by step: agreement to 4e-16. A small image's surroundings can now be described, and a warning says when they matter: a dark chip in bright surroundings would otherwise be 19 to 39% too dark |
| WP-2.0a | Scene authoring | **Merged** 2026-12-21 | merged | Orchestrator use and review; exercised further by the MCP sessions | Materials by class, `reflectance: 0.08`, mesh slots, scatter at random or in rows, one acquisition block, truth outputs |

## Asset library ([open-remote-sensing-assets](https://github.com/null-jones/open-remote-sensing-assets))

| ID | Title | State | Reviews | Notes |
|---|---|---|---|---|
| WP-A1 | Manifest, GLB reader, validator | **Merged** to the asset repository's `main` (`509d5fd`) on 2026-12-21 | Code review; three adversarial rounds (5 blockers, then 1, then 1 major; all closed and re-checked by the orchestrator) | 930 tests. Reader memory and time bounded within its limits (worst seen about 1 s); single-open file access; content scan is a lint (brands, services and insignia are errors; types and ambiguous words warn; place names such as Toyota City need a recorded exemption) |

## Unverified or deferred

- **Document copies kept by agents, found 2026-12-21:** agents working on the atmosphere (2026-12-20) and the instrument review (2026-12-21) had saved copies of nine published documents in the session's scratch area, outside the repository: the NREL solar position algorithm report, Bodhaine et al. 1999 (two copies), part 2 of the 6S manual (two copies), a 1974 solar spectrum paper, an IAU document and one other paper, with extracted text and page images; also the EMVA 1288 standard and the HYPSO-1 paper. None reached the repository. All were deleted on discovery; a search of the scratch area now finds none. The agent conventions now forbid keeping any copy of a document.
- **Second interruption, 2026-12-20:** the usage limit stopped all agents again at about 20:00; resumed at 22:35 with fewer agents running at once (at most four on the larger models).
- **Interruption, 2026-12-20:** the account usage limit stopped all agents at about 15:18. Work in progress was saved in each worktree and resumed at 17:35: the WP-1.2 fix round, WP-0.3, WP-1.3, WP-1.4, WP-1.7 and the two delta re-reviews of WP-1.1.
- **CI failure on `main`, 2026-12-20:** the WP-1.1 merge passed on macOS but failed on Ubuntu. One test (`test_super_gaussian_is_flat_topped_and_close_to_a_boxcar`) used a spectrum antisymmetric about the band centre, so every symmetric response averaged to exactly 0.5 and the final comparison turned on rounding. The test was vacuous as well as fragile; it now uses an off-centre edge with wide margins (order 8 within 0.23% of a boxcar, Gaussian 9.2% off). Process change: a merge is not complete until CI on `main` is green.

- **GPU rendering paths:** no NVIDIA GPU is available yet. All rendering is developed and tested on CPU. GPU variants are untested until a GPU is provided.
- **Third-party facts** listed in section 13 of the development plan are still to be confirmed.

## Open questions for the owner

- None blocking. D4 (first ML task) is needed before Phase 5.


## Decision log

| Date | Decision |
|---|---|
| 2026-12-20 | Plan v0.2 approved. Web Studio is the primary UI; Godot optional later. |
| 2026-12-20 | Repository is private under `null-jones`. Licence Apache-2.0. |
| 2026-12-20 | CPU-only development until a GPU is available. |
| 2026-12-20 | Tooling: mise, uv, ruff. No runtime units library; unit suffixes in names. |
| 2026-12-20 | Owner requirement: user-interface work (Web Studio and any advanced interface) must be verified by using the running app; see ORCHESTRATION.md. |
| 2026-12-20 | Owner requirement: plan and build an asset library binding 3D objects to spectral materials; plan and initial list in ASSET_LIBRARY.md. |
| 2026-12-20 | Owner decisions on the asset library: airborne and satellite scale; a separate repository (`null-jones/open-remote-sensing-assets`, created); military assets included. |
| 2026-12-20 | Owner decision: project-built assets are licensed CC BY 4.0. |
| 2026-12-20 | Owner instructions: use the public OpenSpecLib release from GitHub (v0.3.0 downloaded to `data/openspeclib/v0.3.0/`, checksums verified); be flexible on wavelength coverage, keeping spectra with good overall coverage (see WP-1.3 in WORK_PACKAGES.md). |
| 2026-12-20 | Development agents changed from Opus 5.5 High to Sonnet, with smaller scopes (owner's instruction after the usage limit was reached). Review stays at package level. In-flight Opus work on WP-1.2 and WP-0.3 finishes as started. |
| 2026-12-21 | Owner decisions on the default material pack (from the WP-A2 coverage analysis): admit the ECOSTRESS library's terms of use and MPL-2.0 (SLUM), recording terms, citation and notice in every pack; admit laboratory spectra of unknown measurement geometry as reflectance factors with a per-spectrum caveat a run can exclude; close the paint gap by finding openly licensed measured sources and adding them to OpenSpecLib, not with stand-ins. |
| 2026-12-21 | Owner decision on paint sources: use the openly licensed datasets as they are, without contacting their owners. Being added to OpenSpecLib as new sources on local branches: two CC BY 4.0 coating sets (Mendeley Data 10.17632/gnhjwsf6jf.2 and 10.17632/pvg4x2p624.2) and paints from the CC0 RGL-EPFL material database (360–1000 nm). |
| 2026-12-21 | Critical review of the whole project ([record](reviews/2026-12-21-critical-review.md)), at the owner's request, with improvements implemented autonomously: trace light paths once and apply spectra afterwards (pending spike WP-1.5a); shortest path to a first image; review depth by risk; quantitative atmosphere before interfaces; ten assets before breadth. Development agents and reviewers now run on Sonnet 5.6 and Opus 5.6. |
