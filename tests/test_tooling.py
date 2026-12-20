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


def _toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _run_lines(task: dict[str, Any]) -> list[Any]:
    run = task["run"]
    return run if isinstance(run, list) else [run]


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
    steps = [step["task"] for step in _run_lines(tasks["check"])]
    assert steps == ["lint", "fmt-check", "typecheck", "test"]
    assert _run_lines(tasks["lint"]) == ["ruff check ."]
    assert _run_lines(tasks["fmt-check"]) == ["ruff format --check ."]
    assert "mypy" in _run_lines(tasks["typecheck"])[0]
    assert "pytest" in _run_lines(tasks["test"])[0]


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
    assert pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["src/orss"]


def test_console_script_is_registered(pyproject: dict[str, Any]) -> None:
    """WP-0.1 AC3: the console script `orss` points at the CLI and is installed."""
    assert pyproject["project"]["scripts"] == {"orss": "orss.cli.main:main"}
    (entry_point,) = importlib.metadata.entry_points(group="console_scripts", name="orss")
    from orss.cli.main import main

    assert entry_point.load() is main


def test_runtime_dependencies_stay_minimal(pyproject: dict[str, Any]) -> None:
    """WP-0.1 AC3: the scaffold's runtime dependencies are only typer and rich."""
    names = {
        re.split(r"[<>=!~;\[ ]", dep, maxsplit=1)[0].lower()
        for dep in pyproject["project"]["dependencies"]
    }
    assert names == {"typer", "rich"}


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


def test_coverage_threshold_is_at_least_90(pyproject: dict[str, Any]) -> None:
    """WP-0.1 AC3: coverage measures orss with branches and fails under 90%."""
    coverage = pyproject["tool"]["coverage"]
    assert coverage["run"]["source"] == ["orss"]
    assert coverage["run"]["branch"] is True
    assert coverage["report"]["fail_under"] >= 90
    addopts = pyproject["tool"]["pytest"]["ini_options"]["addopts"]
    assert "--cov" in addopts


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


def test_ci_runs_on_push_and_pull_request(workflow: dict[Any, Any]) -> None:
    """WP-0.1 AC7: CI triggers on push, pull request and manual dispatch."""
    triggers = _triggers(workflow)
    assert "push" in triggers
    assert "pull_request" in triggers
    assert "workflow_dispatch" in triggers


def test_ci_ubuntu_job_runs_check_on_every_event(workflow: dict[Any, Any]) -> None:
    """WP-0.1 AC7: an unconditional Ubuntu job runs the same `mise run check` as local."""
    ubuntu = [
        job
        for job in workflow["jobs"].values()
        if str(job["runs-on"]).startswith("ubuntu") and "if" not in job
    ]
    assert len(ubuntu) == 1
    assert _commands(ubuntu[0]) == ["mise run setup", "mise run check"]
    uses = [step.get("uses", "") for step in ubuntu[0]["steps"]]
    assert any(u.startswith("jdx/mise-action@") for u in uses), "use the official mise action"


def test_ci_macos_job_is_manual_only(workflow: dict[Any, Any]) -> None:
    """WP-0.1 AC7: the macOS job runs only on workflow_dispatch, with the same steps as Ubuntu."""
    jobs = workflow["jobs"]
    macos = [job for job in jobs.values() if str(job["runs-on"]).startswith("macos")]
    assert len(macos) == 1
    assert macos[0]["if"].replace(" ", "") == "github.event_name=='workflow_dispatch'"
    ubuntu = next(job for job in jobs.values() if str(job["runs-on"]).startswith("ubuntu"))
    assert macos[0]["steps"] == ubuntu["steps"]


def test_ci_pins_mise_to_the_project_minimum(
    workflow: dict[Any, Any], mise: dict[str, Any]
) -> None:
    """WP-0.1 AC7: CI uses the same mise version that mise.toml requires."""
    for job in workflow["jobs"].values():
        step = next(s for s in job["steps"] if s.get("uses", "").startswith("jdx/mise-action@"))
        assert str(step["with"]["version"]) == mise["min_version"]


def test_ci_has_read_only_token(workflow: dict[Any, Any]) -> None:
    """WP-0.1 AC7: the workflow token is read-only."""
    assert workflow["permissions"] == {"contents": "read"}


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
        "mise run setup",
        *[f"mise run {task}" for task in REQUIRED_TASKS],
        "mise trust",
        "wp/<id>-<slug>",
        "Conventional Commits",
        *[f"`{marker}`" for marker in DEFAULT_DESELECTED_MARKERS],
        "uv run pytest -m slow",
    ],
)
def test_contributing_covers_required_topics(repo_root: Path, needle: str) -> None:
    """WP-0.1 AC8: CONTRIBUTING.md covers setup, tasks, branches, commits and markers."""
    text = (repo_root / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert needle in text


def test_readme_getting_started_is_filled_in(repo_root: Path) -> None:
    """WP-0.1 AC2/AC8: README's getting-started block gives the setup and check commands."""
    text = (repo_root / "README.md").read_text(encoding="utf-8")
    block = text.split("<!-- getting-started:begin -->", 1)[1].split(
        "<!-- getting-started:end -->", 1
    )[0]
    for needle in ("mise trust", "mise run setup", "mise run check", "orss doctor"):
        assert needle in block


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
    blocked = ("PYTEST_", "COV_CORE_", "VIRTUAL_ENV", "UV_PROJECT", "PYTHONPATH")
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
