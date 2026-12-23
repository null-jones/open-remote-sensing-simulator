"""WP-2.14f: the release workflow (.github/workflows/release.yml), read as YAML."""

import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[1]


def _script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(f"wf_{name}", _ROOT / "scripts" / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_TEXT = (_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
_WORKFLOW = yaml.safe_load(_TEXT)
_JOBS: dict[str, dict[str, Any]] = _WORKFLOW["jobs"]
#: GitHub's standard runners: no larger (paid) ones.
_RUNNERS = {"ubuntu-22.04", "ubuntu-24.04", "macos-15", "windows-2025"}
_SYSTEMS = {"macos": "macos-arm64", "linux": "linux-x64", "windows": "windows-x64"}


def _strings(node: Any, key: str) -> list[str]:
    """Every value of ``key`` anywhere in ``node``."""
    found: list[str] = []
    if isinstance(node, dict):
        for name, value in node.items():
            if name == key:
                found.append(value)
            found += _strings(value, key)
    elif isinstance(node, list):
        for value in node:
            found += _strings(value, key)
    return found


def _runs(dry_run: bool, windows: bool, ref: str, failed: str = "") -> dict[str, str]:
    """What becomes of each job, by GitHub's rules: a job without a status function in its
    condition runs only if nothing before it failed or was skipped. ``failed`` names the one
    job that fails when it runs. The conditions are the workflow's own, read as Python."""
    results: dict[str, str] = {}
    before: dict[str, set[str]] = {}
    for name, job in _JOBS.items():  # the file lists a job after those it needs
        needed = job.get("needs", [])
        needed = [needed] if isinstance(needed, str) else needed
        before[name] = set(needed).union(*(before[n] for n in needed))
        condition = job.get("if", "")
        ran = all(results[n] == "success" for n in before[name])
        if condition:
            expression = condition.strip().removeprefix("${{").removesuffix("}}")
            expression = expression.replace("&&", " and ").replace("||", " or ")
            expression = re.sub(r"!(?!=)", " not ", expression)
            expression = re.sub(
                r"needs\.([\w-]+)\.result", lambda m: repr(results[m[1]]), expression
            )
            names = {
                "inputs_dry_run": dry_run,
                "inputs_windows": windows,
                "ref": ref,
                "cancelled": lambda: False,
            }
            expression = expression.replace("inputs.", "inputs_").replace("github.ref", "ref")
            met = bool(eval(" ".join(expression.split()), {"__builtins__": {}}, names))  # noqa: S307
            ran = met if "cancelled()" in condition else ran and met
        results[name] = ("failure" if name == failed else "success") if ran else "skipped"
    return results


_MAIN = "refs/heads/main"


@pytest.mark.parametrize("windows", [True, False])
def test_the_switch_skips_windows_and_the_draft_still_happens(windows: bool) -> None:
    results = _runs(False, windows, _MAIN)
    for name in ("build-windows", "smoke-windows"):
        assert results[name] == ("success" if windows else "skipped")
    assert results["assemble"] == results["draft"] == "success"


@pytest.mark.parametrize("job", ["build-windows", "smoke-windows"])
def test_with_windows_on_a_failure_there_blocks_the_draft(job: str) -> None:
    results = _runs(False, True, _MAIN, failed=job)
    assert results["assemble"] == results["draft"] == "skipped"


@pytest.mark.parametrize("windows", [True, False])
@pytest.mark.parametrize(
    "job", ["version", "check", "build-macos", "smoke-macos", "build-linux", "smoke-linux"]
)
def test_any_other_failure_blocks_the_draft(job: str, windows: bool) -> None:
    assert _runs(False, windows, _MAIN, failed=job)["draft"] == "skipped"


@pytest.mark.parametrize("windows", [True, False])
def test_a_rehearsal_and_another_branch_draft_nothing(windows: bool) -> None:
    for results in (_runs(True, windows, _MAIN), _runs(False, windows, "refs/heads/other")):
        assert results["assemble"] == "success"
        assert results["draft"] == "skipped"


def test_it_is_started_by_hand_only_and_is_a_dry_run_unless_told() -> None:
    triggers = _WORKFLOW.get("on", _WORKFLOW.get(True))
    assert set(triggers) == {"workflow_dispatch"}
    inputs = triggers["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"version", "dry_run", "windows"}
    assert (inputs["version"]["type"], inputs["version"]["required"]) == ("string", True)
    assert (inputs["dry_run"]["type"], inputs["dry_run"]["default"]) == ("boolean", True)
    assert (inputs["windows"]["type"], inputs["windows"]["default"]) == ("boolean", True)


def test_only_the_job_that_drafts_may_write() -> None:
    assert _WORKFLOW["permissions"] == {"contents": "read"}
    with_permissions = {name for name, job in _JOBS.items() if "permissions" in job}
    assert with_permissions == {"draft"}
    assert _JOBS["draft"]["permissions"] == {
        "contents": "write",
        "id-token": "write",
        "attestations": "write",
    }


def test_the_draft_job_runs_nothing_of_the_repository_and_only_drafts() -> None:
    draft = _JOBS["draft"]
    assert draft["needs"] == ["check", "assemble"]
    used = [step["uses"].partition("@")[0] for step in draft["steps"] if "uses" in step]
    assert used == ["actions/download-artifact", "actions/attest-build-provenance"]
    create = draft["steps"][-1]["run"]
    assert "gh release create" in create
    assert "--draft" in create
    # publishing is the owner's click, and nothing else creates releases
    assert create.count("gh release") == 1
    assert _TEXT.count("gh release create") == 1


def test_no_secret_and_no_cache() -> None:
    assert "secrets." not in _TEXT
    assert not [use for use in _strings(_JOBS, "uses") if use.startswith("actions/cache")]
    mise = [
        step
        for job in _JOBS.values()
        for step in job["steps"]
        if step.get("uses", "").startswith("jdx/mise-action@")
    ]
    assert mise
    assert all(step["with"]["cache"] is False for step in mise)


def test_no_value_is_put_into_a_shell_line() -> None:
    """Inputs (and every other expression) reach a script only through the environment."""
    runs = _strings(_JOBS, "run")
    assert runs
    assert not [run for run in runs if "${{" in run]
    for run in runs:  # used only between double quotes
        assert "$VERSION" not in re.sub(r'"[^"]*"', "", run), run


def test_every_job_has_a_time_limit_and_a_standard_runner() -> None:
    for name, job in _JOBS.items():
        assert job["runs-on"] in _RUNNERS, name
        assert 0 < job["timeout-minutes"] <= 45, name


def test_the_downloads_and_the_interpreter_images_are_pinned() -> None:
    container = _JOBS["build-linux"]["container"]
    assert re.fullmatch(r"quay\.io/pypa/manylinux_2_28_x86_64@sha256:[0-9a-f]{64}", container)
    (step,) = [s for s in _JOBS["build-linux"]["steps"] if s.get("name") == "Rustup"]
    assert re.fullmatch(r"[0-9a-f]{64}", step["env"]["RUSTUP_INIT_SHA256"])
    assert "sha256sum -c" in step["run"]
    assert re.search(r"/rustup/archive/\d+\.\d+\.\d+/", step["run"])


@pytest.mark.parametrize("system", sorted(_SYSTEMS))
def test_each_system_is_built_uploaded_and_smoke_tested_on_another_machine(system: str) -> None:
    release = _script("build_release")
    archive = release.TARGETS[_SYSTEMS[system]].archive_name
    build, smoke = _JOBS[f"build-{system}"], _JOBS[f"smoke-{system}"]
    assert build["needs"] == "version"
    assert smoke["needs"] == f"build-{system}"
    runs = [step["run"] for step in build["steps"] if "run" in step]
    assert runs[-1] == "mise run release-folder"
    (upload,) = [s for s in build["steps"] if "upload-artifact" in s.get("uses", "")]
    assert upload["with"]["path"] == f"build/release/{archive}*"  # with its .sha256
    (test,) = [s["run"] for s in smoke["steps"] if "run" in s]
    assert f"scripts/smoke_release.py download/{archive} --expect-version" in test
    assert "--isolate" not in test  # the network is cut


def test_the_release_takes_exactly_the_three_downloads() -> None:
    release = _script("build_release")
    checks = _script("release")
    assert sorted(t.archive_name for t in release.TARGETS.values()) == sorted(checks.ARCHIVES)
    assert set(_JOBS["assemble"]["needs"]) == {f"smoke-{system}" for system in _SYSTEMS}
