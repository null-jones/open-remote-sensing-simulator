"""WP-2.14f: the release workflow (.github/workflows/release.yml), read as YAML."""

import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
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


def _runs(
    dry_run: bool, windows: bool, ref: str, failed: str = "", outcome: str = "failure"
) -> dict[str, str]:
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
        results[name] = (outcome if name == failed else "success") if ran else "skipped"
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


@pytest.mark.parametrize("outcome", ["failure", "cancelled"])
@pytest.mark.parametrize("windows", [True, False])
@pytest.mark.parametrize(
    "job",
    [
        "version",
        "check",
        "source",
        "build-macos",
        "smoke-macos",
        "build-linux",
        "smoke-linux",
        "assemble",
    ],
)
def test_any_other_failure_blocks_the_draft(job: str, windows: bool, outcome: str) -> None:
    results = _runs(False, windows, _MAIN, failed=job, outcome=outcome)
    assert results["draft"] == "skipped"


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
    assert draft["needs"] == [
        "check",
        "source",
        "build-macos",
        "build-linux",
        "build-windows",
        "assemble",
    ]
    assert draft["environment"] == "release"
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
        assert 0 < job["timeout-minutes"] <= (90 if name == "check" else 45), name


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
    (upload,) = [s for s in build["steps"] if "upload-artifact" in s.get("uses", "")]
    assert upload["with"] == {
        "name": f"download-{_SYSTEMS[system]}",
        "path": f"build/release/{archive}*",  # with its .sha256
        "if-no-files-found": "error",
        "retention-days": 1,
        "compression-level": 0,
    }
    (test,) = [s["run"] for s in smoke["steps"] if "run" in s]
    assert f"scripts/smoke_release.py download/{archive} --expect-version" in test
    assert "--isolate" not in test  # the network is cut


def test_the_release_takes_exactly_the_three_downloads() -> None:
    release = _script("build_release")
    checks = _script("release")
    assert sorted(t.archive_name for t in release.TARGETS.values()) == sorted(checks.ARCHIVES)
    assert set(_JOBS["assemble"]["needs"]) == {
        "source",
        *(f"{job}-{system}" for job in ("build", "smoke") for system in _SYSTEMS),
    }


def test_the_source_of_libquadmath_is_made_summed_and_uploaded() -> None:
    steps = _JOBS["source"]["steps"]
    assert steps[0] == {"uses": _ACTIONS["checkout"], "with": {"persist-credentials": False}}
    assert steps[1] == {"uses": _ACTIONS["mise"], "with": _MISE}
    name = _script("release").SOURCE_ARCHIVE
    assert [s["run"] for s in steps if "run" in s] == [
        "python scripts/libquadmath_source.py --out build/release",
        f'echo "sha256=$(cut -d \' \' -f 1 build/release/{name}.sha256)" >> "$GITHUB_OUTPUT"',
    ]
    assert steps[-1]["with"]["name"] == "download-source"
    assert steps[-1]["with"]["path"] == f"build/release/{name}*"
    assert _JOBS["source"]["outputs"] == {"sha256": "${{ steps.archive.outputs.sha256 }}"}


# --------------------------------------------------------------------------- exact steps
# The workflow can publish and cannot be tried here: a step added, removed or changed is
# changed here too, on purpose (security review of WP-2.14f).

_ACTIONS = {
    "checkout": "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1",
    "mise": "jdx/mise-action@409a78585f16b1cb5a75497118d8054c35839b01",
    "upload": "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9",
    "download": "actions/download-artifact@9000827ccba6bdab643e8b6fd33ac0654aef8333",
    "attest": "actions/attest-build-provenance@4d101475d8b20a2381f78447822ac1eab6504dd8",
}
_MISE = {"version": "2026.12.4", "install": True, "cache": False}
_VERSION = {"VERSION": "${{ inputs.version }}"}
_SUMS = {
    name: f"${{{{ needs.build-{system}.outputs.sha256 }}}}"
    for name, system in (("SHA_MACOS", "macos"), ("SHA_LINUX", "linux"), ("SHA_WINDOWS", "windows"))
}
_SUMS["SHA_SOURCE"] = "${{ needs.source.outputs.sha256 }}"
_WINDOWS = {"WINDOWS": "${{ inputs.windows }}"}
_TAKEN = """\
tags=$(gh api --paginate "repos/$GITHUB_REPOSITORY/git/matching-refs/tags/v$VERSION" --jq '.[].ref')
releases=$(gh api --paginate "repos/$GITHUB_REPOSITORY/releases" --jq '.[].tag_name')
if grep -qxF "refs/tags/v$VERSION" <<<"$tags" || grep -qxF "v$VERSION" <<<"$releases"; then
  echo "v$VERSION exists already, as a tag, a release or a draft"
  exit 1
fi
"""


def _step(name: str) -> dict[str, Any]:
    (step,) = [s for job in _JOBS.values() for s in job["steps"] if s.get("name") == name][:1]
    return step


def test_no_condition_ends_in_a_newline() -> None:
    """``if: >`` keeps one, and GitHub then reads text, which is true: the draft job would
    run from any branch and in a dry run."""
    conditions = _strings(_WORKFLOW, "if")
    assert conditions
    assert not [c for c in conditions if c != c.strip()]


def test_the_steps_of_the_draft_are_exactly_these() -> None:
    steps = _JOBS["draft"]["steps"]
    assert steps == [
        {"uses": _ACTIONS["download"], "with": {"name": "release-files", "path": "files"}},
        {
            "name": "Sums again",
            "working-directory": "files/release",
            "env": {**_WINDOWS, **_SUMS},
            "run": """\
sha256sum -c SHA256SUMS
built() { grep -qxF "$2  $1" SHA256SUMS || { echo "$1 is not what its build made"; exit 1; }; }
built ORSS-macos-arm64.dmg "$SHA_MACOS"
built ORSS-linux-x64.tar.gz "$SHA_LINUX"
built ORSS-libquadmath-source.tar.xz "$SHA_SOURCE"
if [ "$WINDOWS" = true ]; then
  built ORSS-windows-x64.zip "$SHA_WINDOWS"
elif grep -q windows SHA256SUMS; then
  echo "there is a Windows file that was not wanted"
  exit 1
fi
""",
        },
        {
            "name": "Version still not taken",
            "env": {"GH_TOKEN": "${{ github.token }}", **_VERSION},
            "run": _TAKEN,
        },
        {"uses": _ACTIONS["attest"], "with": {"subject-checksums": "files/release/SHA256SUMS"}},
        {
            "name": "Draft",
            "env": {"GH_TOKEN": "${{ github.token }}", **_VERSION},
            "run": """\
gh release create "v$VERSION" --repo "$GITHUB_REPOSITORY" --target "$GITHUB_SHA" \\
  --draft --title "ORSS $VERSION (pre-alpha)" --notes-file files/notes.md \\
  files/release/*
""",
        },
    ]


def test_the_version_job_is_exactly_this() -> None:
    checkout, mise, check, taken = _JOBS["version"]["steps"]
    assert checkout == {"uses": _ACTIONS["checkout"], "with": {"persist-credentials": False}}
    assert mise == {"uses": _ACTIONS["mise"], "with": _MISE}
    publish = {"PUBLISH": "${{ !inputs.dry_run }}"}
    assert check["env"] == {**_VERSION, **publish, "REF": "${{ github.ref }}"}
    assert check["run"] == (
        "flags=\n"
        'if [ "$PUBLISH" = true ]; then flags=--publish; fi\n'
        'python scripts/release.py version --expect "$VERSION" --ref "$REF" $flags\n'
    )
    assert taken["env"] == {"GH_TOKEN": "${{ github.token }}", **_VERSION, **publish}
    assert taken["run"] == 'if [ "$PUBLISH" != true ]; then exit 0; fi\n' + _TAKEN


@pytest.mark.parametrize("system", sorted(_SYSTEMS))
def test_a_build_takes_the_commit_of_the_run_and_states_its_sum(system: str) -> None:
    job = _JOBS[f"build-{system}"]
    archive = _script("build_release").TARGETS[_SYSTEMS[system]].archive_name
    steps = job["steps"]
    # no other ref, repository or path: what is built is the commit the run is of
    assert steps[0] == {"uses": _ACTIONS["checkout"], "with": {"persist-credentials": False}}
    assert [s for s in steps if s.get("uses", "").startswith("actions/checkout@")] == steps[:1]
    runs = [s["run"] for s in steps if "run" in s and s.get("name") != "Rustup"]
    assert runs == [
        "mise run rust-install",
        "mise run setup",
        "mise run studio-setup",
        "mise run release-folder",
        f'echo "sha256=$(cut -d \' \' -f 1 build/release/{archive}.sha256)" >> "$GITHUB_OUTPUT"',
    ]
    assert job["outputs"] == {"sha256": "${{ steps.archive.outputs.sha256 }}"}
    assert [s.get("id") for s in steps if "id" in s] == ["archive"]


@pytest.mark.parametrize("system", sorted(_SYSTEMS))
def test_a_smoke_test_is_these_steps_and_nothing_after_it(system: str) -> None:
    archive = _script("build_release").TARGETS[_SYSTEMS[system]].archive_name
    python = "python" if system == "windows" else "python3"
    checkout, download, test = _JOBS[f"smoke-{system}"]["steps"]
    assert checkout == {"uses": _ACTIONS["checkout"], "with": {"persist-credentials": False}}
    assert download["with"] == {"name": f"download-{_SYSTEMS[system]}", "path": "download"}
    assert test["env"] == {
        **_VERSION,
        "EXPECTED_SHA256": f"${{{{ needs.build-{system}.outputs.sha256 }}}}",
    }
    assert test["run"] == (
        f'{python} scripts/smoke_release.py download/{archive} --expect-version "$VERSION" '
        '--expect-sha256 "$EXPECTED_SHA256"'
    )
    assert set(test) <= {"name", "shell", "env", "run"}


def test_the_assembling_is_exactly_this() -> None:
    step = _step("Sums, notes and list of packages")
    assert step["env"] == {**_VERSION, **_WINDOWS, **_SUMS}
    assert (
        step["run"]
        == """\
uv export --locked --no-dev --extra solar --format cyclonedx1.5 \\
  --output-file "release/ORSS-$VERSION.cdx.json"
flags=(--expect "ORSS-macos-arm64.dmg=$SHA_MACOS" --expect "ORSS-linux-x64.tar.gz=$SHA_LINUX")
flags+=(--expect "ORSS-libquadmath-source.tar.xz=$SHA_SOURCE")
if [ "$WINDOWS" = true ]; then
  flags+=(--expect "ORSS-windows-x64.zip=$SHA_WINDOWS")
else
  flags+=(--no-windows)
fi
python scripts/release.py assemble release --notes notes.md \\
  --repository "$GITHUB_REPOSITORY" --also "ORSS-$VERSION.cdx.json" "${flags[@]}"
cat release/SHA256SUMS
"""
    )


# --------------------------------------------------------------------------- the scripts run


def _bash(
    script: str, cwd: Path, env: dict[str, str], gh: str = ""
) -> "subprocess.CompletedProcess[str]":
    """A step's script as GitHub runs it (``bash -e``), with a stand-in for ``gh``."""
    bin_ = cwd / "bin"
    bin_.mkdir(exist_ok=True)
    (bin_ / "gh").write_text(f"#!/bin/sh\n{gh}\n")
    (bin_ / "gh").chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_}{os.pathsep}{os.environ['PATH']}", **env}
    return subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


posix = pytest.mark.skipif(os.name != "posix", reason="the step runs in bash on Linux")


@posix
@pytest.mark.parametrize(
    ("gh", "taken"),
    [
        ("exit 0", False),
        ('case "$3" in *matching-refs*) echo refs/tags/v0.1.0;; esac', True),
        ('case "$3" in */releases) echo v0.1.0;; esac', True),
        ('case "$3" in */releases) echo v0.1.0.post1; echo data-v1;; esac', False),
        ('case "$3" in *matching-refs*) echo refs/tags/v0.1.0rc1;; esac', False),
        ("exit 1", True),  # no answer is not "free"
    ],
)
@pytest.mark.parametrize("job", ["version", "draft"])
def test_a_version_that_is_taken_is_not_drafted(
    tmp_path: Path, job: str, gh: str, taken: bool
) -> None:
    name = "Version not taken" if job == "version" else "Version still not taken"
    env = {"VERSION": "0.1.0", "PUBLISH": "true", "GITHUB_REPOSITORY": "o/r"}
    done = _bash(_step(name)["run"], tmp_path, env, gh)
    assert (done.returncode != 0) is taken, done.stdout + done.stderr


@posix
def test_a_rehearsal_does_not_ask_whether_the_version_is_taken(tmp_path: Path) -> None:
    env = {"VERSION": "0.1.0", "PUBLISH": "false", "GITHUB_REPOSITORY": "o/r"}
    done = _bash(_step("Version not taken")["run"], tmp_path, env, "exit 1")
    assert done.returncode == 0


@posix
@pytest.mark.skipif(shutil.which("sha256sum") is None, reason="needs sha256sum")
@pytest.mark.parametrize(
    ("windows", "change", "passes"),
    [
        ("true", "", True),
        ("false", "", True),
        ("true", "SHA_LINUX", False),
        ("true", "SHA_WINDOWS", False),
        ("true", "SHA_SOURCE", False),
        ("false", "extra-windows", False),
        ("true", "file", False),
    ],
)
def test_the_draft_compares_the_files_with_what_the_builds_stated(
    tmp_path: Path, windows: str, change: str, passes: bool
) -> None:
    names = {
        "SHA_MACOS": "ORSS-macos-arm64.dmg",
        "SHA_LINUX": "ORSS-linux-x64.tar.gz",
        "SHA_WINDOWS": "ORSS-windows-x64.zip",
        "SHA_SOURCE": "ORSS-libquadmath-source.tar.xz",
    }
    env = {"WINDOWS": windows}
    lines = []
    for variable, name in names.items():
        env[variable] = ""
        if variable == "SHA_WINDOWS" and windows == "false" and change != "extra-windows":
            continue
        (tmp_path / name).write_text(name)
        digest = hashlib.sha256(name.encode()).hexdigest()
        lines.append(f"{digest}  {name}\n")
        if windows == "true" or variable != "SHA_WINDOWS":
            env[variable] = digest
    (tmp_path / "SHA256SUMS").write_text("".join(lines))
    if change.startswith("SHA_"):
        env[change] = "0" * 64
    if change == "file":
        (tmp_path / names["SHA_MACOS"]).write_text("other")
    done = _bash(_step("Sums again")["run"], tmp_path, env)
    assert (done.returncode == 0) is passes, done.stdout + done.stderr
