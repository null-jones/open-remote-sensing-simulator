# Contributing to ORSS

Thank you for helping. This page covers setup, the project tasks, branch and commit conventions, and how to run the optional test groups. The binding conventions for code (units, determinism, tests, licences) are in [CLAUDE.md](CLAUDE.md); the design is in [docs/DEVELOPMENT_PLAN.md](docs/DEVELOPMENT_PLAN.md).

## Setup

You need [mise](https://mise.jdx.dev) and git. mise installs everything else at the versions pinned in `mise.toml`: Python, [uv](https://docs.astral.sh/uv/) and [ruff](https://docs.astral.sh/ruff/). You do not need a system Python.

```bash
git clone https://github.com/null-jones/open-remote-sensing-simulator.git
cd open-remote-sensing-simulator
mise trust          # allow this repository's mise.toml (once per clone)
mise run setup      # install pinned tools and the locked environment into .venv
mise run check      # lint, format check, type check and tests
mise run doctor     # Python, platform and optional components
```

`mise run setup` runs `mise install` and syncs the environment to `uv.lock` with the `render` extra (so `orss serve` can simulate) and the `solar` extra (the measured sun); where a Rust toolchain is there it then builds the optional [Rust core](docs/rust.md). An extra you added yourself (`uv sync --inexact --extra gas-table`) is kept and brought to the locked version; anything else that is not locked is removed. Where the lock file has no wheel of a renderer package for your platform, setup leaves it out, says so and goes on: Embree has none for Linux on ARM or Windows on ARM, and Mitsuba none for Intel Macs.

`mise run setup-slim` installs no extra, and removes those you have. CI runs `setup-slim` and `mise run check`, which keeps ORSS working without the optional packages; only the [render job](#renderer-tests) sets up a renderer. A few tests are skipped there that run for you, so a change to them shows in that job or on your machine.

### Running ad hoc commands

Tool versions are pinned by mise, not by whatever `uv` or `python` happens to be on your PATH. Run anything outside the tasks through mise:

```bash
mise exec -- uv run orss doctor
mise exec -- uv run python
```

Alternatively, [activate mise](https://mise.jdx.dev/getting-started.html#activate-mise) in your shell (`eval "$(mise activate zsh)"` or the bash equivalent); plain `uv run ...` then uses the pinned versions. The examples below assume an activated shell; otherwise prefix them with `mise exec --`.

## Tasks

| Task | What it does |
|---|---|
| `mise run setup` | Install pinned tools and the locked Python environment, with a renderer |
| `mise run setup-slim` | The same without any extra (what CI checks) |
| `mise run fmt` | Apply ruff formatting and autofixable lint fixes |
| `mise run lint` | Lint with ruff |
| `mise run fmt-check` | Check formatting without changing files |
| `mise run typecheck` | mypy in strict mode on `src/` |
| `mise run test` | The default test suite, in parallel, with coverage (fails under 90%) |
| `mise run test-all` | Everything except `gpu`, `network` and `external` tests |
| `mise run test-release` | The tests that need the OpenSpecLib release |
| `mise run test-render` | Install the `render` extra and run the Mitsuba smoke test |
| `mise run check-docs` | `lint`, `fmt-check` and the tests that read documentation |
| `mise run check` | `lint`, `fmt-check`, `typecheck`, `test` and `rust-check`, in that order. Must pass before you open a pull request |
| `mise run rust-check` | rustfmt, clippy and `cargo test` of the Rust core; skipped, and said so, without its toolchain |
| `mise run rust-wheel` | Build, check, install and test the `orss-core` wheel ([docs/rust.md](docs/rust.md)) |
| `mise run doctor` | `orss doctor`: Python, platform and optional components (Mitsuba, libRadtran, CUDA) |
| `mise run clean` | Remove caches, coverage and build outputs (keeps `.venv`) |

`mise tasks` lists them with descriptions.

## Dependencies

Dependencies are managed by uv and locked in `uv.lock`, which is committed. Never `pip install` into the project environment.

```bash
uv add <package>            # runtime dependency
uv add --dev <package>      # development-only dependency
```

Keep runtime dependencies minimal and permissively licensed; ORSS must not import, vendor or link GPL or LGPL code (SciPy is the one approved exception, see `CLAUDE.md`). Mention every new dependency, and why, in your pull request.

## Tests

Tests live in `tests/`, mirroring `src/orss/`. Unit tests use no network, no GPU and no files outside the repository or pytest's `tmp_path`, and must not depend on the working directory, on test order or on what optional software is installed.

Five markers label tests that the default run leaves out. The default run (`mise run test`, or plain `uv run pytest`) **deselects all five**:

| Marker | Needs |
|---|---|
| `slow` | More than a few seconds |
| `gpu` | An NVIDIA GPU |
| `network` | Network access |
| `external` | A non-Python tool or external data, such as libRadtran's `uvspec` |
| `exhaustive` | Nothing extra; it catches rare regressions (memory bombs, long fuzzing, heavy concurrency) |

To run them, pass your own `-m` expression; it replaces the default one:

```bash
uv run pytest -m slow                     # only slow tests
uv run pytest -m "slow or external"       # slow and external tests
uv run pytest -m ""                       # every test, whatever its markers
uv run pytest -m "not gpu"                # everything except GPU tests
```

`mise run test` and `check` run the tests in parallel: one worker per core, at most four. Use `mise run test -- -n 0` to run serially (for example under a debugger); plain `uv run pytest` is serial.

### Exhaustive tests

Mark a test `exhaustive` only if it guards against a rare regression and is expensive; keep at least one fast test of the same kind in the default run. Tests of physics or numerical correctness stay in the default run. The [full-tests workflow](.github/workflows/full-tests.yml), started by hand, runs `mise run test-all` (the `slow` and `exhaustive` tests included).

### Release-data tests

CI does not have the OpenSpecLib release, so these tests can break unnoticed. **Run `mise run test-release` before merging any change to `orss.materials`.** It looks for the v0.3.0 release in `data/openspeclib/v0.3.0` (in a git worktree, also in the main checkout), or in `ORSS_OPENSPECLIB_DIR` if set, and fails if there is none. It uses three workers.

### Renderer tests

The renderer (Embree, Mitsuba) is an optional extra: `mise run setup` installs it, `mise run setup-slim` removes it. `mise run test-render` needs an LLVM shared library; if Dr.Jit does not find it, set `DRJIT_LIBLLVM_PATH`. CI runs this in the `render (ubuntu)` job.

Markers are strict: a typo in a marker name is an error. Coverage is measured on every run; when you run a subset, add `--no-cov` to skip the 90% threshold. Under mise, `COVERAGE_RCFILE` points coverage at the root `pyproject.toml`, so its settings apply even when you run pytest from a subdirectory.

## Branches and commits

- Branch from `main`. Work-package branches are named `wp/<id>-<slug>`, for example `wp/1.1-spectral-core`; other branches use `fix/<slug>`, `docs/<slug>` or `chore/<slug>`.
- Write [Conventional Commits](https://www.conventionalcommits.org/): `<type>(<scope>): <summary>`, where type is one of `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `build`, `ci` or `chore`, and scope is usually a subpackage (`core`, `cli`, `services`, ...). Example: `feat(core): add spectral grid resampling`.
- Keep commits small and focused. Each should leave `mise run check` passing.
- Pull requests target `main`. CI runs `mise run check` on Ubuntu for every pull request (`mise run check-docs` if only documentation changed: Markdown at the root, or Markdown and images under `docs/` and `spikes/`); a macOS run is available on manual dispatch from the Actions tab.

## How work is organised

ORSS is developed in work packages with testable acceptance criteria ([docs/WORK_PACKAGES.md](docs/WORK_PACKAGES.md)) and reviewed for scientific accuracy, code quality and robustness ([docs/ORCHESTRATION.md](docs/ORCHESTRATION.md)). Each acceptance criterion has a test whose docstring names it, for example `"""WP-0.1 AC5: ..."""`.
