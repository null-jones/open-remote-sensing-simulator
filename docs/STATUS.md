# Status

Live state of the work packages in [WORK_PACKAGES.md](WORK_PACKAGES.md). Updated by the orchestrator at every merge.

**Current milestone:** M1 (first end-to-end radiance cube and L1 validation suite)
**Last updated:** 2026-12-20

**Milestones reached:** M0 on 2026-12-20. A fresh clone passes `mise run setup` and `mise run check` locally (macOS arm64) and in GitHub Actions (Ubuntu, run 50667863892).

## Work packages

| ID | Title | State | Branch | Reviews | Notes |
|---|---|---|---|---|---|
| WP-0.1 | Repository scaffold | **Merged** 2026-12-20 | `wp/0.1-scaffold` | Code: approve with fixes (1 major, 6 minor). Adversarial: no blockers (4 major, 10 minor; 77 mutations tried, suite repeatable in 20+ configurations) | 17 fixes applied and verified by the orchestrator (167 tests, 100% coverage). Follow-ups not done: stricter `.editorconfig`/`.gitignore`/docs tests; killing orphaned probe grandchildren on timeout; progress feedback during the 60 s Mitsuba probe |
| WP-0.2 | Spike S1: Mitsuba 400–2500 nm | **Merged** 2026-12-20 (16 fixes verified: root check and 8 spike slow tests pass) | `wp/0.2-mitsuba-swir-spike` | Scientific: central claim supported with qualifications (3 major, 6 minor). Code: approve with fixes. Adversarial: physics holds, test too loose (2 major, 9 minor) | Confirmed independently: stock Mitsuba 3.9.1 is correct to 2500 nm via `specfilm` (plate within 2e-5, furnace within 3e-4 on CPU). The spike's cost projection and channel-design advice were overturned; see [ADR-0001](adr/0001-render-decomposition.md) |
| WP-0.3 | Spike S1b: spectral sky and textures | Reviewed; corrections in progress (WP-0.3b, Sonnet) | `wp/0.3-spectral-sky-texture-spike` | Scientific: no blocker, 5 major (noise finding misinterpreted: one render per channel with a shared seed does share noise; dome parallax unquantified; the dome's texture map fails for suns near the zenith and for a real aureole; `constant` lights from below the horizon unlike the dome; geometry-split scale limits understated) | Open design decisions for WP-1.5: how the solar aureole is represented (folded into the direct term inside a stated radius, or a sun-centred sky parameterisation); what defines the isotropic sky basis for 3D scenes; dome radius fixed at 1e7 m |
| WP-0.4 | Spike S1c: common random numbers across wavelengths | In development (Sonnet) | `wp/0.4-common-random-numbers-spike` | pending | Tests the hypothesis that transfer cubes need no spectral rendering: one monochrome render per transfer wavelength with the same seed. On the critical path to WP-1.5 |
| WP-1.1 | Spectral core | **Merged** 2026-12-20; follow-ups 1.1b and 1.1c merged the same day | `wp/1.1-spectral-core`, `wp/1.1b-response-guard`, `wp/1.1c-spectrum-arrays` | Three first-round reviews, then a scientific and an adversarial re-review of the fix round (1 blocker, 9 major) | The re-review blocker (lowering `min_coverage` switched off the undersampling guard) is closed: the orchestrator re-ran the reproduction and the band is refused at 20 of 20 grid offsets. Also closed: phase-dependent acceptance, tables default to the projected rule, `BandSet` pickles, explicit-result spectrum arithmetic, output-size limit. 670 tests, 100% coverage |
| WP-1.2 | Config schemas | **Merged** (`dc8a95d`) | merged | Three reviews, two fix rounds. Both adversarial blockers closed and re-checked by the orchestrator (a 300 KB document that produced 865 MB of issues now produces 0.3 MB in 0.02 s) | 1,654 tests on merged main, 98.8%. Known: default test run now takes about 3 minutes; a 2.3 MB YAML document with 45,000 bad objects takes about 2 s in the YAML parser |
| WP-1.3 | Material packs | All three reviews in; fix round started (1.3d reader and licence, 1.3e missing data and coverage; then 1.3f resampling, 1.3g pack) | `wp/1.3-material-packs` | Code: approve with fixes (5 major). Scientific: **2 blockers** (axis holes interpolated across silently; noisy water-band samples and zero fills enter the pack), 5 major. Adversarial: confirmed the axis-hole blocker on real data; **1 blocker** (a `LicenseRef-` licence is trusted on its name alone), 7 major (pack hash overstated as tamper protection, load and reader memory, raw `RecursionError`, implausible spectra pass, test gaps). Row-by-row licence audit of a real default pack: 0 problems | Fix round implements the revised flexible-coverage rule (floor 0.6, holes counted) |
| WP-1.4 | Atmosphere interface + analytic backend | Assembled (1.4a–d); all three reviews in; fix round started (WP-1.4e data model, then 1.4f backend, 1.4g cache) | `wp/1.4-atmosphere` | Code: approve with fixes (7 major). Scientific: sound with corrections (5 major; led to ADR-0001 Amendment 1). Adversarial: no blocker, 4 major (wrong spherical albedo for strongly negative asymmetry; tables mutable after pickle or copy; sky-basis name collision gives a wrong cache hit; solar resampling depends on the rest of the grid) | Full check passes (1,190 tests, 100%). Solar position verified against pvlib, astropy and JPL Horizons |
| WP-1.5 | Render interface + Mitsuba backend | Blocked on 0.2, 1.1–1.4 | | | |
| WP-1.6 | Instrument model v0 | Blocked on 1.1, 1.2 | | | |
| WP-1.7 | Product I/O | All reviews in; fix round started (1.7e Zarr reader, 1.7f ENVI and writers; then 1.7g quick-look and provenance) | `wp/1.7-product-io` | Code: approve with fixes (3 major). Adversarial: **2 blockers** (consolidated metadata bypasses every read check; decompression bomb in a chunk declared tiny), 7 major (lazy layer returns wrong data after the store changes; `overwrite=True` deletes any directory; mmap read can kill the process; quick-look memory; quadratic header parse; slow open with many chunks; loose default limits) | Full check passes (1,521 tests, 98.6%) |
| WP-1.8 | Services, project store, jobs | Blocked on 1.2 | | | |
| WP-1.9 | libRadtran backend | Blocked on 1.4 | | | |
| WP-1.10 | End-to-end pipeline + L1 suite | Blocked on 1.5–1.8 | | | |

## Unverified or deferred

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
