"""Repository tooling: mise tasks, pyproject, pytest markers, CI and housekeeping files.

These tests parse the configuration files so that an accidental edit or deletion fails the suite.
"""

import importlib.metadata
import os
import re
import shlex
import shutil
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

DEFAULT_DESELECTED_MARKERS = ("slow", "gpu", "network", "external")
REQUIRED_TASKS = ("setup", "fmt", "lint", "typecheck", "test", "check", "clean")
EXACT_VERSION = re.compile(r"^\d+\.\d+\.\d+$")
# Characters that would let a task command chain, background, redirect or mask another command.
SHELL_METACHARACTERS = re.compile(r"[|;&<>`$()\n]")


def _toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _run_lines(task: dict[str, Any]) -> list[Any]:
    run = task["run"]
    return run if isinstance(run, list) else [run]


def _single_command(task: dict[str, Any]) -> list[str]:
    """The task's only command, split into words; fails on shell chaining or fallbacks."""
    lines = _run_lines(task)
    assert len(lines) == 1, f"expected one command, got {lines!r}"
    (line,) = lines
    assert isinstance(line, str)
    assert not SHELL_METACHARACTERS.search(line), f"shell operators are not allowed: {line!r}"
    return shlex.split(line)


@pytest.fixture(scope="module")
def mise(repo_root: Path) -> dict[str, Any]:
    return _toml(repo_root / "mise.toml")


@pytest.fixture(scope="module")
def pyproject(repo_root: Path) -> dict[str, Any]:
    return _toml(repo_root / "pyproject.toml")


@pytest.fixture(scope="module")
def workflow(repo_root: Path) -> dict[Any, Any]:
    data = yaml.safe_load((repo_root / ".github" / "workflows" / "ci.yml").read_text("utf-8"))
    assert isinstance(data, dict)
    return data


# --------------------------------------------------------------------------- AC1 mise


def test_mise_pins_python_uv_and_ruff_exactly(mise: dict[str, Any], repo_root: Path) -> None:
    """WP-0.1 AC1: mise.toml pins Python 3.12, uv and ruff to exact versions."""
    tools = mise["tools"]
    assert re.fullmatch(r"3\.12\.\d+", tools["python"]), tools["python"]
    for tool in ("uv", "ruff"):
        assert EXACT_VERSION.fullmatch(tools[tool]), f"{tool} must be pinned exactly"
    python_version_file = (repo_root / ".python-version").read_text(encoding="utf-8").strip()
    assert tools["python"].startswith(python_version_file + ".")


def test_mise_defines_required_tasks(mise: dict[str, Any]) -> None:
    """WP-0.1 AC1: mise.toml defines setup, fmt, lint, typecheck, test, check and clean."""
    tasks = mise["tasks"]
    for name in REQUIRED_TASKS:
        assert name in tasks, f"missing mise task {name!r}"
        assert tasks[name].get("description"), f"task {name!r} needs a description"
        assert tasks[name].get("run"), f"task {name!r} runs nothing"


def test_check_task_runs_lint_format_check_typecheck_and_test(mise: dict[str, Any]) -> None:
    """WP-0.1 AC1: `check` is lint + format check + typecheck + test, in that order."""
    tasks = mise["tasks"]
    steps = _run_lines(tasks["check"])
    assert all(isinstance(step, dict) and set(step) == {"task"} for step in steps), steps
    assert [step["task"] for step in steps] == ["lint", "fmt-check", "typecheck", "test"]
    lint = _single_command(tasks["lint"])
    assert lint[:2] == ["ruff", "check"]
    assert "--fix" not in lint
    fmt_check = _single_command(tasks["fmt-check"])
    assert fmt_check[:3] == ["ruff", "format", "--check"]


def test_typecheck_task_runs_strict_mypy_on_configured_files(mise: dict[str, Any]) -> None:
    """WP-0.1 AC1: `typecheck` is exactly mypy under the lockfile, on the configured files.

    Rejects shell fallbacks such as `|| true` and a positional target such as `mypy tests`,
    which would bypass `files = ["src"]` in pyproject.toml.
    """
    words = _single_command(mise["tasks"]["typecheck"])
    assert words[:4] == ["uv", "run", "--locked", "mypy"]
    extra = words[4:]
    assert all(word.startswith("-") for word in extra), f"no positional targets: {extra}"
    assert not {"--no-strict", "--ignore-errors", "--follow-imports=skip"} & set(extra)


def test_test_task_runs_pytest_with_configured_defaults(mise: dict[str, Any]) -> None:
    """WP-0.1 AC1: `test` is exactly pytest under the lockfile, with no target or marker override.

    Rejects shell fallbacks, narrower targets, `-m` overrides and disabling coverage.
    """
    words = _single_command(mise["tasks"]["test"])
    assert words[:4] == ["uv", "run", "--locked", "pytest"]
    extra = words[4:]
    assert all(word.startswith("-") for word in extra), f"no positional targets: {extra}"
    assert not {"-m", "--no-cov", "-k", "--lf", "-x"} & set(extra)


def test_fmt_task_fixes_before_formatting(mise: dict[str, Any]) -> None:
    """WP-0.1 AC1: `fmt` runs `ruff check --fix` before `ruff format` (ruff's documented order)."""
    lines = [shlex.split(line) for line in _run_lines(mise["tasks"]["fmt"])]
    assert [words[:2] for words in lines] == [["ruff", "check"], ["ruff", "format"]]
    assert "--fix" in lines[0]
    assert "--check" not in lines[1]


def test_doctor_task(mise: dict[str, Any]) -> None:
    """WP-0.1 AC5: `mise run doctor` runs `orss doctor` in the locked environment."""
    assert _single_command(mise["tasks"]["doctor"]) == ["uv", "run", "--locked", "orss", "doctor"]


def test_setup_installs_tools_and_locked_environment(mise: dict[str, Any]) -> None:
    """WP-0.1 AC1/AC2: `setup` installs mise tools and syncs exactly what uv.lock records."""
    lines = _run_lines(mise["tasks"]["setup"])
    assert "mise install" in lines
    assert "uv sync --locked" in lines


def test_tasks_use_the_lockfile(mise: dict[str, Any]) -> None:
    """WP-0.1 AC2: typecheck and test refuse to run against a stale uv.lock."""
    for name in ("typecheck", "test"):
        assert "uv run --locked" in _run_lines(mise["tasks"][name])[0]


def test_uv_uses_the_mise_python(mise: dict[str, Any]) -> None:
    """WP-0.1 AC1: uv is told to use the mise-pinned interpreter, never to download its own."""
    assert mise["env"]["UV_PYTHON_DOWNLOADS"] == "never"
    assert mise["env"]["UV_PYTHON_PREFERENCE"] == "only-system"


def test_coverage_config_found_from_any_directory(mise: dict[str, Any]) -> None:
    """WP-0.1 AC3: under mise, coverage reads the root pyproject.toml from any subdirectory."""
    assert mise["env"]["COVERAGE_RCFILE"] == "{{config_root}}/pyproject.toml"


def test_uv_version_is_not_forced_beyond_the_lockfile(pyproject: dict[str, Any]) -> None:
    """WP-0.1 AC2: pyproject does not demand a uv newer than the lockfile needs.

    A `required-version` makes every `uv run` fail for anyone whose PATH uv is older than the
    mise pin, even though the lockfile itself is readable; the pin belongs in mise.toml.
    """
    assert "required-version" not in pyproject.get("tool", {}).get("uv", {})


def test_clean_task_keeps_the_virtualenv(mise: dict[str, Any]) -> None:
    """WP-0.1 AC1: `clean` removes caches and build outputs but not .venv or sources."""
    command = " ".join(_run_lines(mise["tasks"]["clean"]))
    words = shlex.split(command)
    assert words[:2] == ["rm", "-rf"]
    targets = set(words[2:])
    assert {".mypy_cache", ".ruff_cache", ".pytest_cache", ".coverage", "dist"} <= targets
    assert not targets & {".venv", ".", "/", "src", "tests", "*", "~", ".git"}


# --------------------------------------------------------------------------- AC3 pyproject


def test_project_metadata(pyproject: dict[str, Any]) -> None:
    """WP-0.1 AC3: project orss, Python >= 3.12, Apache-2.0, hatchling, src layout."""
    project = pyproject["project"]
    assert project["name"] == "orss"
    assert project["requires-python"] == ">=3.12"
    assert project["license"] == "Apache-2.0"
    assert pyproject["build-system"]["build-backend"] == "hatchling.build"
    # PEP 639 `license` / `license-files` need hatchling 1.27 or newer.
    assert pyproject["build-system"]["requires"] == ["hatchling>=1.27"]
    assert pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["src/orss"]


def test_console_script_is_registered(pyproject: dict[str, Any]) -> None:
    """WP-0.1 AC3: the console script `orss` points at the CLI and is installed."""
    assert pyproject["project"]["scripts"] == {"orss": "orss.cli.main:main"}
    (entry_point,) = importlib.metadata.entry_points(group="console_scripts", name="orss")
    from orss.cli.main import main

    assert entry_point.load() is main


def test_heavy_libraries_are_not_runtime_dependencies(pyproject: dict[str, Any]) -> None:
    """WP-0.1 AC3: renderers and ML frameworks stay optional, never core runtime dependencies."""
    names = {
        re.split(r"[<>=!~;\[ ]", dep, maxsplit=1)[0].lower()
        for dep in pyproject["project"]["dependencies"]
    }
    assert {"typer", "rich"} <= names
    assert not names & {"mitsuba", "drjit", "torch", "tensorflow"}


def test_ruff_configuration(pyproject: dict[str, Any]) -> None:
    """WP-0.1 AC3: ruff lints and formats with a 100-character line length."""
    ruff = pyproject["tool"]["ruff"]
    assert ruff["line-length"] == 100
    assert ruff["target-version"] == "py312"
    assert {"E", "F", "I", "B", "UP"} <= set(ruff["lint"]["select"])


def test_mypy_is_strict_on_src(pyproject: dict[str, Any]) -> None:
    """WP-0.1 AC3: mypy runs in strict mode on src/."""
    mypy = pyproject["tool"]["mypy"]
    assert mypy["strict"] is True
    assert mypy["files"] == ["src"]
    assert mypy["python_version"] == "3.12"
    assert mypy.get("ignore_errors") is not True
    for override in mypy.get("overrides", []):
        assert override.get("ignore_errors") is not True, f"override silences mypy: {override}"


def test_coverage_threshold_is_at_least_90(pyproject: dict[str, Any]) -> None:
    """WP-0.1 AC3: coverage measures orss with branches and fails under 90%."""
    coverage = pyproject["tool"]["coverage"]
    assert coverage["run"]["source"] == ["orss"]
    assert coverage["run"]["branch"] is True
    assert coverage["report"]["fail_under"] >= 90
    addopts = pyproject["tool"]["pytest"]["ini_options"]["addopts"]
    assert "--cov" in addopts
    # The threshold has one home; a --cov-fail-under in addopts would override it.
    assert not any(str(opt).startswith("--cov-fail-under") for opt in addopts)


def test_pytest_is_strict_about_warnings_and_xfail(pyproject: dict[str, Any]) -> None:
    """WP-0.1 AC3: warnings are errors unless filtered later, and an xfail that passes fails."""
    ini = pyproject["tool"]["pytest"]["ini_options"]
    assert ini["filterwarnings"][0] == "error"
    assert ini["xfail_strict"] is True


def test_lockfile_is_committed_and_covers_the_project(repo_root: Path) -> None:
    """WP-0.1 AC3: uv.lock exists and locks the orss project and its dependencies."""
    lock = _toml(repo_root / "uv.lock")
    names = {package["name"] for package in lock["package"]}
    assert {"orss", "typer", "rich", "pytest", "pytest-cov", "mypy"} <= names
    git = shutil.which("git")
    if git is None or not (repo_root / ".git").exists():
        pytest.skip("not inside a git checkout")
    tracked = subprocess.run(
        [git, "ls-files", "--error-unmatch", "uv.lock"],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    assert tracked.returncode == 0, "uv.lock must be committed"


# --------------------------------------------------------------------------- AC6 markers


def test_four_markers_are_registered(pyproject: dict[str, Any]) -> None:
    """WP-0.1 AC6: slow, gpu, network and external are registered and markers are strict."""
    ini = pyproject["tool"]["pytest"]["ini_options"]
    registered = {line.split(":", 1)[0].strip() for line in ini["markers"]}
    assert set(DEFAULT_DESELECTED_MARKERS) <= registered
    assert "--strict-markers" in ini["addopts"]


def _collect(
    repo_root: Path, tmp_path: Path, env: dict[str, str], *extra: str
) -> tuple[set[str], str]:
    """Collect tmp_path/test_markers.py with the repository's own pytest configuration."""
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(repo_root / "pyproject.toml"),
            "--rootdir",
            str(tmp_path),
            "--no-cov",
            "-p",
            "no:cacheprovider",
            "--collect-only",
            "-q",
            *extra,
            "test_markers.py",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode in (0, 5), completed.stdout + completed.stderr
    selected = {line.split("::", 1)[1] for line in completed.stdout.splitlines() if "::" in line}
    return selected, completed.stdout


MARKED_TESTS = textwrap.dedent(
    """
    import pytest

    def test_plain():
        pass

    @pytest.mark.slow
    def test_slow():
        pass

    @pytest.mark.gpu
    def test_gpu():
        pass

    @pytest.mark.network
    def test_network():
        pass

    @pytest.mark.external
    def test_external():
        pass

    @pytest.mark.slow
    @pytest.mark.external
    def test_slow_external():
        pass
    """
)
ALL_MARKED = {
    "test_plain",
    "test_slow",
    "test_gpu",
    "test_network",
    "test_external",
    "test_slow_external",
}


def test_default_run_deselects_the_four_markers(
    repo_root: Path, tmp_path: Path, clean_subprocess_env: dict[str, str]
) -> None:
    """WP-0.1 AC6: the default pytest run deselects slow, gpu, network and external tests."""
    (tmp_path / "test_markers.py").write_text(MARKED_TESTS, encoding="utf-8")
    selected, output = _collect(repo_root, tmp_path, clean_subprocess_env)
    assert selected == {"test_plain"}, output
    assert "5 deselected" in output


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("slow", {"test_slow", "test_slow_external"}),
        ("external", {"test_external", "test_slow_external"}),
        ("slow or gpu", {"test_slow", "test_gpu", "test_slow_external"}),
        ("", ALL_MARKED),
    ],
)
def test_explicit_marker_expression_overrides_default(
    repo_root: Path,
    tmp_path: Path,
    clean_subprocess_env: dict[str, str],
    expression: str,
    expected: set[str],
) -> None:
    """WP-0.1 AC6/AC8: `-m <expr>`, as documented in CONTRIBUTING.md, replaces the default."""
    (tmp_path / "test_markers.py").write_text(MARKED_TESTS, encoding="utf-8")
    selected, output = _collect(repo_root, tmp_path, clean_subprocess_env, "-m", expression)
    assert selected == expected, output


def test_default_marker_expression_is_configured(pyproject: dict[str, Any]) -> None:
    """WP-0.1 AC6: addopts carries the expression that excludes exactly the four markers."""
    addopts = pyproject["tool"]["pytest"]["ini_options"]["addopts"]
    assert addopts.count("-m") == 1
    expression = addopts[addopts.index("-m") + 1]
    assert expression == "not slow and not gpu and not network and not external"


# --------------------------------------------------------------------------- AC7 CI


def _triggers(workflow: dict[Any, Any]) -> dict[str, Any]:
    # YAML 1.1 reads a bare `on` key as boolean True.
    triggers = workflow.get("on", workflow.get(True))
    assert isinstance(triggers, dict)
    return triggers


def _commands(job: dict[str, Any]) -> list[str]:
    return [step["run"] for step in job["steps"] if "run" in step]


def _walk(node: Any, path: str = "") -> list[tuple[str, Any, Any]]:
    """Every (path, key, value) in a parsed YAML tree."""
    found: list[tuple[str, Any, Any]] = []
    if isinstance(node, dict):
        for key, value in node.items():
            found.append((path, key, value))
            found.extend(_walk(value, f"{path}/{key}"))
    elif isinstance(node, list):
        for index, item in enumerate(node):
            found.extend(_walk(item, f"{path}[{index}]"))
    return found


def _jobs_on(workflow: dict[Any, Any], runner_prefix: str) -> list[dict[str, Any]]:
    return [
        job for job in workflow["jobs"].values() if str(job["runs-on"]).startswith(runner_prefix)
    ]


MACOS_CONDITION = "github.event_name == 'workflow_dispatch'"


def test_ci_runs_on_push_to_main_and_every_pull_request(workflow: dict[Any, Any]) -> None:
    """WP-0.1 AC7: CI triggers on push to main, on every pull request, and on manual dispatch."""
    triggers = _triggers(workflow)
    assert triggers["push"] == {"branches": ["main"]}
    pull_request = triggers["pull_request"]
    filters = {"types", "branches", "branches-ignore", "paths", "paths-ignore"}
    assert pull_request is None or not filters & set(pull_request), pull_request
    assert "workflow_dispatch" in triggers


def test_ci_ubuntu_job_runs_check_on_every_event(workflow: dict[Any, Any]) -> None:
    """WP-0.1 AC7: an unconditional Ubuntu job runs `mise run check` after `mise run setup`."""
    ubuntu = _jobs_on(workflow, "ubuntu")
    assert len(ubuntu) == 1
    assert "if" not in ubuntu[0]
    commands = _commands(ubuntu[0])
    assert "mise run setup" in commands
    assert "mise run check" in commands
    assert commands.index("mise run check") > commands.index("mise run setup")


def test_ci_macos_job_is_manual_only(workflow: dict[Any, Any]) -> None:
    """WP-0.1 AC7: the macOS job runs only on workflow_dispatch, with the same steps as Ubuntu."""
    macos = _jobs_on(workflow, "macos")
    assert len(macos) == 1
    assert macos[0]["if"].replace(" ", "") == MACOS_CONDITION.replace(" ", "")
    (ubuntu,) = _jobs_on(workflow, "ubuntu")
    assert macos[0]["steps"] == ubuntu["steps"]


def test_ci_cannot_be_silently_disabled(workflow: dict[Any, Any]) -> None:
    """WP-0.1 AC7: no continue-on-error, and no `if:` except the macOS dispatch condition."""
    entries = _walk(workflow)
    assert not [path for path, key, _ in entries if key == "continue-on-error"]
    conditions = [(path, value) for path, key, value in entries if key == "if"]
    assert len(conditions) == 1, conditions
    path, value = conditions[0]
    (macos,) = _jobs_on(workflow, "macos")
    macos_id = next(name for name, job in workflow["jobs"].items() if job is macos)
    assert path == f"/jobs/{macos_id}"
    assert value.replace(" ", "") == MACOS_CONDITION.replace(" ", "")


def test_ci_uses_the_official_mise_action_with_install(workflow: dict[Any, Any]) -> None:
    """WP-0.1 AC7: every job installs tools through jdx/mise-action, so CI matches mise.toml."""
    for job in workflow["jobs"].values():
        steps = [s for s in job["steps"] if s.get("uses", "").startswith("jdx/mise-action@")]
        assert len(steps) == 1
        assert steps[0].get("with", {}).get("install", True) is not False


def test_ci_pins_mise_to_the_project_minimum(
    workflow: dict[Any, Any], mise: dict[str, Any]
) -> None:
    """WP-0.1 AC7: CI uses the same mise version that mise.toml requires."""
    for job in workflow["jobs"].values():
        step = next(s for s in job["steps"] if s.get("uses", "").startswith("jdx/mise-action@"))
        assert str(step["with"]["version"]) == mise["min_version"]


def test_ci_actions_are_pinned_to_commit_shas(workflow: dict[Any, Any]) -> None:
    """WP-0.1 AC7: every action is pinned to a full 40-hex commit SHA, not a movable tag."""
    uses = [value for _, key, value in _walk(workflow) if key == "uses"]
    assert uses
    for value in uses:
        assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", value), value


def test_ci_checkout_does_not_persist_credentials(workflow: dict[Any, Any]) -> None:
    """WP-0.1 AC7: actions/checkout never leaves the token in the git config."""
    for job in workflow["jobs"].values():
        checkouts = [s for s in job["steps"] if s.get("uses", "").startswith("actions/checkout@")]
        assert len(checkouts) == 1
        assert checkouts[0]["with"]["persist-credentials"] is False


def test_ci_has_read_only_token(workflow: dict[Any, Any]) -> None:
    """WP-0.1 AC7: the token is read-only and no job widens it."""
    assert workflow["permissions"] == {"contents": "read"}
    for job in workflow["jobs"].values():
        permissions = job.get("permissions")
        if permissions is None:
            continue
        assert isinstance(permissions, dict), permissions
        assert set(permissions.values()) <= {"read", "none"}, permissions


def test_ci_cancels_superseded_runs_only_on_pull_requests(workflow: dict[Any, Any]) -> None:
    """WP-0.1 AC7: pushes to main always finish; only superseded PR runs are cancelled."""
    cancel = workflow["concurrency"]["cancel-in-progress"]
    assert str(cancel).replace(" ", "") == "${{github.event_name=='pull_request'}}"


# --------------------------------------------------------------------------- AC8 housekeeping


def test_gitignore_covers_generated_files(repo_root: Path) -> None:
    """WP-0.1 AC8: .gitignore excludes the virtualenv, caches, coverage and build outputs."""
    entries = set((repo_root / ".gitignore").read_text(encoding="utf-8").split())
    required = {
        ".venv/",
        "__pycache__/",
        ".mypy_cache/",
        ".ruff_cache/",
        ".pytest_cache/",
        ".coverage",
        "htmlcov/",
        "dist/",
        "node_modules/",
        ".env",
    }
    assert required <= entries, f"missing: {sorted(required - entries)}"
    assert "uv.lock" not in entries


def test_editorconfig(repo_root: Path) -> None:
    """WP-0.1 AC8: .editorconfig is the root config and matches the ruff line length."""
    text = (repo_root / ".editorconfig").read_text(encoding="utf-8")
    assert "root = true" in text
    python = text.split("[*.py]", 1)[1].split("\n[", 1)[0]
    assert "indent_size = 4" in python
    assert "max_line_length = 100" in python


@pytest.mark.parametrize(
    "needle",
    [
        "mise trust",
        *[f"mise run {task}" for task in (*REQUIRED_TASKS, "doctor")],
        "mise exec --",
        "wp/",
        "conventionalcommits.org",
        *DEFAULT_DESELECTED_MARKERS,
        "pytest -m",
        "COVERAGE_RCFILE",
    ],
)
def test_contributing_covers_required_topics(repo_root: Path, needle: str) -> None:
    """WP-0.1 AC8: CONTRIBUTING.md names the setup and task commands, branches, commits, markers."""
    text = (repo_root / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert needle in text


def test_readme_getting_started_is_filled_in(repo_root: Path) -> None:
    """WP-0.1 AC2/AC8: README's getting-started block gives the setup and check commands."""
    text = (repo_root / "README.md").read_text(encoding="utf-8")
    block = text.split("<!-- getting-started:begin -->", 1)[1].split(
        "<!-- getting-started:end -->", 1
    )[0]
    for needle in ("mise trust", "mise run setup", "mise run check", "mise run doctor"):
        assert needle in block
    assert "mise exec -- uv run" in block, "ad hoc commands must go through the mise-pinned uv"


# --------------------------------------------------------------------------- packaging


def test_sdist_ships_source_but_not_tests(repo_root: Path, tmp_path: Path) -> None:
    """WP-0.1 AC3: the sdist carries the package, licence and metadata, and no test suite.

    The tests need repository files (mise.toml, the CI workflow, README markers) that an sdist
    does not carry, so tests/ is left out rather than shipped broken. Built in-process with
    hatchling, so no network is needed.
    """
    import tarfile

    from hatchling.builders.sdist import SdistBuilder

    (artifact,) = SdistBuilder(str(repo_root)).build(directory=str(tmp_path), versions=["standard"])
    with tarfile.open(artifact) as archive:
        members = {name.split("/", 1)[1] for name in archive.getnames() if "/" in name}
    assert {
        "pyproject.toml",
        "LICENSE",
        "README.md",
        "src/orss/__init__.py",
        "src/orss/py.typed",
        "src/orss/cli/main.py",
    } <= members
    assert not [name for name in members if name.startswith("tests")]


# --------------------------------------------------------------------------- AC2 clean clone


@pytest.mark.slow
@pytest.mark.network
@pytest.mark.external
def test_fresh_clone_setup_and_check_pass(repo_root: Path, tmp_path: Path) -> None:
    """WP-0.1 AC2: from a fresh clone of HEAD, `mise run setup` then `mise run check` exit 0.

    Needs git, mise and network access (tools and packages are downloaded). Run with
    `uv run pytest -m slow --no-cov tests/test_tooling.py`. Only committed files are tested.
    """
    git, mise_exe = shutil.which("git"), shutil.which("mise")
    if git is None or mise_exe is None:
        pytest.skip("needs git and mise on PATH")
    head = subprocess.run(
        [git, "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, check=True
    ).stdout.strip()
    clone = tmp_path / "clone"
    subprocess.run([git, "clone", "--quiet", "--no-local", str(repo_root), str(clone)], check=True)
    subprocess.run([git, "checkout", "--quiet", head], cwd=clone, check=True)
    blocked = ("PYTEST_", "COV_CORE_", "COVERAGE_", "VIRTUAL_ENV", "UV_PROJECT", "PYTHONPATH")
    env = {k: v for k, v in os.environ.items() if not k.startswith(blocked)}
    env["MISE_TRUSTED_CONFIG_PATHS"] = str(clone)
    for task in ("setup", "check"):
        completed = subprocess.run(
            [mise_exe, "run", task],
            cwd=clone,
            env=env,
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
        )
        assert completed.returncode == 0, (
            f"mise run {task}:\n{completed.stdout}\n{completed.stderr}"
        )
