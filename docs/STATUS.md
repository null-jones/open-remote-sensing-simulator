# Status

Live state of the work packages in [WORK_PACKAGES.md](WORK_PACKAGES.md). Updated by the orchestrator at every merge.

**Current milestone:** M0 (repository and scaffold)
**Last updated:** 2026-12-20

## Work packages

| ID | Title | State | Branch | Reviews | Notes |
|---|---|---|---|---|---|
| WP-0.1 | Repository scaffold | **Merged** 2026-12-20 | `wp/0.1-scaffold` | Code: approve with fixes (1 major, 6 minor). Adversarial: no blockers (4 major, 10 minor; 77 mutations tried, suite repeatable in 20+ configurations) | 17 fixes applied and verified by the orchestrator (167 tests, 100% coverage). Follow-ups not done: stricter `.editorconfig`/`.gitignore`/docs tests; killing orphaned probe grandchildren on timeout; progress feedback during the 60 s Mitsuba probe |
| WP-0.2 | Spike S1: Mitsuba 400–2500 nm | In review | `wp/0.2-mitsuba-swir-spike` | Scientific, code, adversarial running | Developer reports stock Mitsuba 3.9.1 correct to 2500 nm via `specfilm`, within 0.1% of closed forms; not yet confirmed by review |
| WP-0.3 | Spike S1b: spectral sky and textures | In development | `wp/0.3-spectral-sky-texture-spike` | pending | Added after S1 found no spectral sky emitter or spectral textures in stock Mitsuba |
| WP-1.1 | Spectral core | In development | `wp/1.1-spectral-core` | pending | |
| WP-1.2 | Config schemas | In development | `wp/1.2-config-schemas` | pending | |
| WP-1.3 | Material packs | Blocked on 1.1 | | | |
| WP-1.4 | Atmosphere interface + analytic backend | Blocked on 1.1 | | | |
| WP-1.5 | Render interface + Mitsuba backend | Blocked on 0.2, 1.1–1.4 | | | |
| WP-1.6 | Instrument model v0 | Blocked on 1.1, 1.2 | | | |
| WP-1.7 | Product I/O | Blocked on 1.1 | | | |
| WP-1.8 | Services, project store, jobs | Blocked on 1.2 | | | |
| WP-1.9 | libRadtran backend | Blocked on 1.4 | | | |
| WP-1.10 | End-to-end pipeline + L1 suite | Blocked on 1.5–1.8 | | | |

## Unverified or deferred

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
