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

`mise run setup` runs `mise install` and `uv sync --locked`, so your environment matches `uv.lock` exactly. If `mise run check` passes on your machine it should pass in CI, which runs the same two commands.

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
| `mise run setup` | Install pinned tools and the locked Python environment |
| `mise run fmt` | Apply ruff formatting and autofixable lint fixes |
| `mise run lint` | Lint with ruff |
| `mise run fmt-check` | Check formatting without changing files |
| `mise run typecheck` | mypy in strict mode on `src/` |
| `mise run test` | The default test suite with coverage (fails under 90%) |
| `mise run check` | `lint`, `fmt-check`, `typecheck` and `test`, in that order. Must pass before you open a pull request |
| `mise run doctor` | `orss doctor`: Python, platform and optional components (Mitsuba, libRadtran, CUDA) |
| `mise run clean` | Remove caches, coverage and build outputs (keeps `.venv`) |

`mise tasks` lists them with descriptions.

## Dependencies

Dependencies are managed by uv and locked in `uv.lock`, which is committed. Never `pip install` into the project environment.

```bash
uv add <package>            # runtime dependency
uv add --dev <package>      # development-only dependency
```

Keep runtime dependencies minimal and permissively licensed; ORSS must not import, vendor or link GPL or LGPL code. Mention every new dependency, and why, in your pull request.

## Tests

Tests live in `tests/`, mirroring `src/orss/`. Unit tests use no network, no GPU and no files outside the repository or pytest's `tmp_path`, and must not depend on the working directory, on test order or on what optional software is installed.

Four markers label tests that need something the default run does not have. The default run (`mise run test`, or plain `uv run pytest`) **deselects all four**:

| Marker | Needs |
|---|---|
| `slow` | More than a few seconds |
| `gpu` | An NVIDIA GPU |
| `network` | Network access |
| `external` | A non-Python tool, such as libRadtran's `uvspec` |

To run them, pass your own `-m` expression; it replaces the default one:

```bash
uv run pytest -m slow                     # only slow tests
uv run pytest -m "slow or external"       # slow and external tests
uv run pytest -m ""                       # every test, whatever its markers
uv run pytest -m "not gpu"                # everything except GPU tests
```

Markers are strict: a typo in a marker name is an error. Coverage is measured on every run; when you run a subset, add `--no-cov` to skip the 90% threshold. Under mise, `COVERAGE_RCFILE` points coverage at the root `pyproject.toml`, so its settings apply even when you run pytest from a subdirectory.

## Branches and commits

- Branch from `main`. Work-package branches are named `wp/<id>-<slug>`, for example `wp/1.1-spectral-core`; other branches use `fix/<slug>`, `docs/<slug>` or `chore/<slug>`.
- Write [Conventional Commits](https://www.conventionalcommits.org/): `<type>(<scope>): <summary>`, where type is one of `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `build`, `ci` or `chore`, and scope is usually a subpackage (`core`, `cli`, `services`, ...). Example: `feat(core): add spectral grid resampling`.
- Keep commits small and focused. Each should leave `mise run check` passing.
- Pull requests target `main`. CI runs `mise run check` on Ubuntu for every pull request; a macOS run is available on manual dispatch from the Actions tab.

## How work is organised

ORSS is developed in work packages with testable acceptance criteria ([docs/WORK_PACKAGES.md](docs/WORK_PACKAGES.md)) and reviewed for scientific accuracy, code quality and robustness ([docs/ORCHESTRATION.md](docs/ORCHESTRATION.md)). Each acceptance criterion has a test whose docstring names it, for example `"""WP-0.1 AC5: ..."""`.
