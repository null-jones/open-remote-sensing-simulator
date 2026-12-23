# Orchestration: how work is assigned, built and reviewed

ORSS is developed by AI agents under an orchestrator, with the project owner verifying at milestones. This page is the process. The backlog is [WORK_PACKAGES.md](WORK_PACKAGES.md); the live state is [STATUS.md](STATUS.md).

## Roles

| Role | Responsibility |
|---|---|
| Owner | Sets goals, answers feature questions, verifies each milestone |
| Orchestrator | Owns scope. Breaks the plan into work packages, briefs agents, triages review findings, merges, keeps status and docs current, tells the owner when to verify |
| Development agent | Builds exactly one work package, or one sub-package of it, on its own branch and reports against its acceptance criteria. From 2026-12-20 development agents are Sonnet with deliberately small scopes: typically one module or one group of related acceptance criteria |
| Scientific reviewer | Checks physics, mathematics and numerical method against published sources |
| Code reviewer | Checks structure, clarity, conventions, tests and coverage |
| Adversarial reviewer | Tries to break the code and the tests |
| Usability reviewer | For user-interface packages only: uses the running app to complete user tasks without reading the code, and reports what failed or confused |

## Life of a work package

1. **Brief.** The orchestrator writes a scope, the paths the agent may touch, numbered acceptance criteria that can each be tested, and what is out of scope.
2. **Build.** One development agent works in an isolated git worktree on branch `wp/<id>-<slug>`.
3. **Self-check.** `mise run check` passes; each acceptance criterion maps to a named test.
4. **Review.** Reviewers run in parallel on the branch diff and do not see each other's findings. Where a package is built as sub-packages, the orchestrator checks each sub-package (full check, spot checks) as it merges into the package's integration branch, and the reviewers review the assembled package once. Scientific review applies to work packages tagged `science`; code and adversarial review apply to all.
5. **Triage.** The orchestrator classifies every finding and decides what blocks the merge.
6. **Fix.** Blocking findings go back to the development agent. The reviewer who raised a blocker re-checks the fix.
7. **Merge.** The orchestrator merges to `main`, pushes, and updates STATUS.md. CI is not started for each merge, because the owner's Actions minutes are limited: the orchestrator starts it by hand for a batch of merges, at most once a day, and before a release. Until it is green the batch counts as checked on macOS only: development and review run on macOS, CI runs on Ubuntu, and results can differ in the last bit.

## Review depth follows risk (from 2026-12-21)

Review capacity is the bottleneck, and until now most of it went to plumbing. All three reviewer types stay; how much each package gets depends on what a mistake would cost.

| Tier | Packages | Review |
|---|---|---|
| **A**: numbers in the image | Renderer, assembly, atmosphere, instrument, truth, geometry, material selection | Scientific, plus one combined code and adversarial review. Only blockers are re-reviewed |
| **B**: interfaces and untrusted input | MCP, HTTP, Studio, scene authoring, asset import | One combined code and adversarial review, plus a session using the real app or tools |
| **C**: plumbing | Product files, packs, projects, jobs, CLI, tooling | One code review |

Every package gets one fix round and a check of its blockers. Remaining minor findings are logged, not fixed on the spot. The orchestrator re-runs the reproduction of every blocker before merging.

### Trust model

- **Trusted:** files ORSS itself wrote, the user's own projects, and the local machine. Damage by accident (a crash, a full disk, a cut-off file) must give a clear error. Deliberate forgery by someone with write access to the user's files is out of scope.
- **Untrusted:** everything a client sends through MCP or HTTP, third-party assets, and downloaded data.
- No new hardening without naming the user-visible failure it prevents.

## Severity

| Level | Meaning | Effect |
|---|---|---|
| Blocker | Wrong physics or results, data loss, a failing or meaningless acceptance test, non-determinism, a licence violation | Must be fixed before merge |
| Major | Likely bug, missing edge case, weak test, unclear public API | Fixed before merge unless the orchestrator records why not |
| Minor | Style, naming, small simplification | Fixed if cheap, otherwise logged as follow-up |

## Definition of done

- Every acceptance criterion has a passing test that names it.
- `mise run check` passes on a clean checkout.
- No open blocker or unexplained major finding.
- Public behaviour is documented; physics has its equation and reference.
- Anything unverified (for example GPU paths) is stated in STATUS.md, not hidden.

## User-interface work is verified by using the app

Required by the owner (2026-12-20) for the Web Studio and for any more advanced interface that follows it. Reading code and passing unit tests is not evidence that an interface works.

- **Development.** A UI work package is not done until its developer has started the real application, carried out each acceptance criterion as a user would in a browser, and attached evidence: a screenshot or recording per criterion, and an automated end-to-end test (Playwright) that repeats the same steps against the running app with its real backend. Mocked-backend component tests do not count towards this.
- **Review.** UI packages get a fourth reviewer, the **usability reviewer**, who does not read the code first. They receive only the user-facing task ("create a scene with three objects, assign materials, run a preview, read a spectrum from a pixel"), drive the running app, and report where they got stuck, what broke, what was slow, and what was confusing, with screenshots. They test at desktop and narrow widths, by keyboard alone, with an empty project and with a large one, and with the backend slow or failing.
- **Adversarial review** of UI packages is also done through the app: invalid input in every field, rapid repeated actions, navigation mid-operation, reload during a running job, two tabs on one project.
- **Orchestrator.** Before a UI milestone is announced, the orchestrator walks the milestone's user journeys in the app and includes the screenshots in the milestone notice.
- **Owner.** Milestone verification for UI work is a list of journeys to try in the app, not a list of commands.

The same rule applies to the MCP server: its packages are verified by a real model session using the tools to complete a task end to end, not only by tool-contract tests.

## Reviewer charters

Every reviewer reads the work package, the diff and the tests, runs the test suite, and reports findings as: severity, file and line, what is wrong, evidence (a failing input, a derivation, a citation), and a suggested fix. A reviewer who finds nothing says what they checked.

### Scientific reviewer

- Re-derive key equations independently and compare with the implementation. Check units and dimensional consistency at every boundary.
- Compare numerical results with published values or an independent code, citing the source.
- Check validity ranges, limiting cases (zero, one, grazing angles, band edges) and conservation laws (energy, reciprocity, normalisation).
- Check that each test's oracle is truly independent of the code under test and that tolerances are justified, neither loose enough to hide a bug nor tight enough to be luck.
- Flag approximations that are undocumented or wrong for the intended spectral range (400–2500 nm).

### Code reviewer

- Conformance with CLAUDE.md: layout, typing, naming with units, service-layer rule, error handling.
- API design: is it the smallest clear interface? Will the next work package be able to use it?
- Tests: coverage of new code, meaningful assertions, no tests that cannot fail.
- Dependencies: necessary, permissively licensed, pinned through the lockfile.
- Documentation matches behaviour.

### Adversarial reviewer

- Attack inputs: empty, NaN, infinite, negative, unsorted, duplicated, huge, wrong shape, wrong dtype, wrong units, malformed files.
- Attack tests: mutate the implementation (flip a sign, drop a factor of π, swap arguments, off-by-one on a band edge) and report every mutation the tests fail to catch.
- Attack repeatability: run tests repeatedly, in random order, in parallel, with a different working directory and locale; look for hidden state, ordering dependence, time dependence and float-comparison flakiness.
- Attack determinism: same seed twice must be bit-identical; different seeds must differ.
- Attack the interfaces: can an LLM or user reach an invalid state, a path traversal, an unbounded job or a silent wrong answer?

## Milestones and owner verification

The orchestrator notifies the owner at each milestone with what to run and what to expect.

| Milestone | What the owner can verify |
|---|---|
| M0 | Repository exists; `mise run setup && mise run check` passes on a fresh clone |
| M1 | `orss run` produces an at-sensor radiance cube for a flat site, and the L1 analytic validation suite passes |
| M2 | An LLM can build a scene, define a sensor and run a simulation through the MCP server; the Web Studio shows the same project and results |
| M3 | Instrument model complete (PSF, smile, keystone, noise, pushbroom geometry); L4 suite passes |
| M4 | 3D scenes from geodata with truth layers; RAMI/ROMC benchmark results |
| M5 | Dataset factory; first real-data comparison (RadCalNet, NEON) and first train-on-synthetic experiment. Optical v1.0 |
| M6+ | Fast renderer, thermal, active sensors |

## Standing rules

- A development agent that needs to leave its scope stops and reports; the orchestrator re-scopes.
- New dependencies, new data sources and anything with a non-permissive licence need the orchestrator's approval.
- Feature questions the plan does not answer go to the owner.
- No agent pushes, merges, or changes repository settings. Only the orchestrator does.
