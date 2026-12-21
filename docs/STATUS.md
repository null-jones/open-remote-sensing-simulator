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
| WP-0.3 | Spike S1b: spectral sky and textures | In development | `wp/0.3-spectral-sky-texture-spike` | pending | Added after S1 found no spectral sky emitter or spectral textures in stock Mitsuba |
| WP-1.1 | Spectral core | **Merged** 2026-12-20; follow-ups 1.1b and 1.1c merged the same day | `wp/1.1-spectral-core`, `wp/1.1b-response-guard`, `wp/1.1c-spectrum-arrays` | Three first-round reviews, then a scientific and an adversarial re-review of the fix round (1 blocker, 9 major) | The re-review blocker (lowering `min_coverage` switched off the undersampling guard) is closed: the orchestrator re-ran the reproduction and the band is refused at 20 of 20 grid offsets. Also closed: phase-dependent acceptance, tables default to the projected rule, `BandSet` pickles, explicit-result spectrum arithmetic, output-size limit. 670 tests, 100% coverage |
| WP-1.2 | Config schemas | Fix round after review (26 items, 1 blocker) | `wp/1.2-config-schemas` | Scientific (presets and bounds): no blocker, 7 major. Code: approve with fixes (6 major). Adversarial: **1 blocker** (quadratic regex hangs the JSON loader), 5 major | All 39 Sentinel-2 bands match ESA's table. Document shape changes before v0: objects keyed by id, spectrum id sets, band shape, issue severity, optional auto spectral grid. Re-review of the blocker and the new shape to follow |
| WP-1.3 | Material packs | Split into sub-packages 1.3a–c (Sonnet) | `wp/1.3-material-packs` (integration) | pending | Implementation saved from the first agent (about 3,000 lines, untested). 1.3a and 1.3b in development |
| WP-1.4 | Atmosphere interface + analytic backend | Split into sub-packages 1.4a–d (Sonnet) | `wp/1.4-atmosphere` (integration) | pending | Restarted from scratch; nothing was saved. 1.4a in development |
| WP-1.5 | Render interface + Mitsuba backend | Blocked on 0.2, 1.1–1.4 | | | |
| WP-1.6 | Instrument model v0 | Blocked on 1.1, 1.2 | | | |
| WP-1.7 | Product I/O | Split into sub-packages 1.7a–d (Sonnet) | `wp/1.7-product-io` (integration) | pending | 1.7c (ENVI) merged into the integration branch: 261 tests, 4 bugs fixed. 1.7a, 1.7b, 1.7d in development |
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
