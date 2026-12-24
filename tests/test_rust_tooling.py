"""WP-1.16b: how the mise tasks find the Rust toolchain, and how CI uses it.

The toolchain here is a pair of shell scripts that write down how they were called, so that no
test needs Rust.
"""

import importlib.util
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the pretended toolchain is shell scripts"
)

_IDENTITY = (
    "-c",
    "user.name=t",
    "-c",
    "user.email=t@example.invalid",
    "-c",
    "commit.gpgsign=false",
)


@pytest.fixture(scope="module")
def script(repo_root: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("orss_rust_script", repo_root / "scripts/rust.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _program(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(0o755)


def _toolchain(folder: Path, version: str, log: Path) -> Path:
    """``folder/cargo/bin`` with a compiler of ``version`` that logs what cargo is asked."""
    bin_dir = folder / "cargo" / "bin"
    _program(bin_dir / "rustc", f'echo "rustc {version} (abc 2026-01-01)"')
    _program(bin_dir / "cargo", f'echo "cargo $*" >> "{log}"')
    _program(bin_dir / "rustup", f'echo "rustup $*" >> "{log}"')
    return bin_dir


def _environ(tmp_path: Path, shared: Path, path: str = "/usr/bin:/bin") -> dict[str, str]:
    return {"PATH": path, "ORSS_RUST_TOOLCHAINS": str(shared), "HOME": str(tmp_path)}


def test_the_pin_is_in_one_place(script: ModuleType, repo_root: Path) -> None:
    """WP-1.16b AC2: the version is pinned in mise.toml, and nowhere else."""
    pin = script.pinned_version()
    mise = tomllib.loads((repo_root / "mise.toml").read_text(encoding="utf-8"))
    assert pin == mise["env"]["ORSS_RUST_VERSION"] == "1.100.1"
    assert "rust" not in mise["tools"], "`mise install` would download Rust"
    assert not list(repo_root.glob("**/rust-toolchain*.toml"))
    for name in ("scripts/rust.py", ".github/workflows/ci.yml", "rust/Cargo.toml"):
        assert pin not in (repo_root / name).read_text(encoding="utf-8"), name


def test_the_shared_folder_is_the_main_checkouts(script: ModuleType, tmp_path: Path) -> None:
    """WP-1.16b AC2: a worktree uses the toolchain folder of the main checkout."""
    git = shutil.which("git")
    if git is None:
        pytest.skip("needs git")
    main, tree = tmp_path / "main", tmp_path / "tree"
    main.mkdir()
    for arguments in (
        ["init", "--quiet"],
        [*_IDENTITY, "commit", "--quiet", "--allow-empty", "-m", "base"],
        ["worktree", "add", "--quiet", str(tree)],
    ):
        subprocess.run([git, *arguments], cwd=main, check=True, capture_output=True)
    environ = {"PATH": str(Path(git).parent)}
    for root in (main, tree):
        assert script.shared_folder(root, environ) == main.resolve() / "data" / "toolchains"


def test_a_toolchain_of_the_pinned_version_is_found(
    script: ModuleType, repo_root: Path, tmp_path: Path
) -> None:
    """WP-1.16b AC2: the shared folder first, its homes set, and no download allowed."""
    shared = tmp_path / "shared"
    bin_dir = _toolchain(shared, script.pinned_version(), tmp_path / "log")
    env = script.find_toolchain(repo_root, _environ(tmp_path, shared))
    assert env is not None
    assert env["RUSTUP_HOME"] == str(shared / "rustup")
    assert env["CARGO_HOME"] == str(shared / "cargo")
    assert env["PATH"].startswith(str(bin_dir))
    assert env["RUSTUP_AUTO_INSTALL"] == "0"


def test_a_toolchain_on_path_is_found_and_another_version_is_not(
    script: ModuleType, repo_root: Path, tmp_path: Path
) -> None:
    """WP-1.16b AC2: PATH is the second place; any other version counts as none."""
    bin_dir = _toolchain(tmp_path / "own", script.pinned_version(), tmp_path / "log")
    environ = _environ(tmp_path, tmp_path / "absent", f"{bin_dir}:/usr/bin:/bin")
    env = script.find_toolchain(repo_root, environ)
    assert env is not None
    assert "CARGO_HOME" not in env
    old = _toolchain(tmp_path / "old", "1.2.3", tmp_path / "log")
    assert script.find_toolchain(repo_root, environ | {"PATH": f"{old}:/usr/bin:/bin"}) is None


@pytest.mark.parametrize("command", ["build", "check", "wheel"])
def test_without_a_toolchain_one_line_and_success(
    script: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    """WP-1.16b AC2/AC3: setup and check say so in one line and go on."""
    getattr(script, command)(_environ(tmp_path, tmp_path / "absent", str(tmp_path)))
    (line,) = capsys.readouterr().out.splitlines()
    assert line.startswith(f"rust: no Rust {script.pinned_version()} toolchain")


@pytest.mark.parametrize("command", ["build", "check", "wheel"])
def test_ci_does_not_accept_a_skip(script: ModuleType, tmp_path: Path, command: str) -> None:
    """WP-1.16b AC3: with ORSS_REQUIRE_RUST=1 a missing toolchain is a failure."""
    environ = _environ(tmp_path, tmp_path / "absent", str(tmp_path))
    with pytest.raises(SystemExit, match="ORSS_REQUIRE_RUST"):
        getattr(script, command)(environ | {"ORSS_REQUIRE_RUST": "1"})


def test_check_runs_rustfmt_clippy_and_cargo_test(script: ModuleType, tmp_path: Path) -> None:
    """WP-1.16b AC3: all three, clippy with warnings as errors, under the lockfile."""
    log = tmp_path / "log"
    _toolchain(tmp_path / "shared", script.pinned_version(), log)
    script.check(_environ(tmp_path, tmp_path / "shared"))
    fmt, clippy, test = log.read_text(encoding="utf-8").splitlines()
    assert fmt.startswith("cargo fmt ")
    assert "--check" in fmt
    assert clippy.startswith("cargo clippy ")
    assert clippy.endswith("-- -D warnings")
    assert {"--all-targets", "--workspace", "--locked"} <= set(clippy.split())
    assert test.startswith("cargo test ")
    assert {"--locked", "orss-kernel"} <= set(test.split())


def test_a_failing_step_fails_the_task(script: ModuleType, tmp_path: Path) -> None:
    """WP-1.16b AC3: a failure of cargo is the task's."""
    bin_dir = _toolchain(tmp_path / "shared", script.pinned_version(), tmp_path / "log")
    _program(bin_dir / "cargo", "exit 7")
    with pytest.raises(SystemExit) as caught:
        script.check(_environ(tmp_path, tmp_path / "shared"))
    assert caught.value.code == 7


def test_build_syncs_the_core_extra_with_the_toolchain(script: ModuleType, tmp_path: Path) -> None:
    """WP-1.16b AC2: with a toolchain, setup installs orss-core through uv."""
    log = tmp_path / "log"
    bin_dir = _toolchain(tmp_path / "shared", script.pinned_version(), log)
    _program(bin_dir / "uv", f'echo "uv $* home=$CARGO_HOME" >> "{log}"')
    script.build(_environ(tmp_path, tmp_path / "shared"))
    assert log.read_text(encoding="utf-8").splitlines() == [
        f"uv sync --locked --inexact --extra core home={tmp_path / 'shared' / 'cargo'}"
    ]


def test_install_asks_rustup_for_the_pin(script: ModuleType, tmp_path: Path) -> None:
    """WP-1.16b AC4: CI's toolchain is the pinned one, with rustfmt and clippy."""
    log = tmp_path / "log"
    _toolchain(tmp_path / "shared", "1.2.3", log)
    script.install(_environ(tmp_path, tmp_path / "shared"))
    assert log.read_text(encoding="utf-8").splitlines() == [
        f"rustup toolchain install {script.pinned_version()} --profile minimal "
        "--component rustfmt,clippy"
    ]


def test_a_wheel_without_its_notices_is_found_out(script: ModuleType, tmp_path: Path) -> None:
    """WP-1.16b AC8: the wheel task refuses a wheel that lacks a licence file."""
    wheel = tmp_path / "x.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("orss_core-1.dist-info/licenses/LICENSE", "x")
    assert script.missing_notices(wheel) == ["THIRD-PARTY-NOTICES.md"]


def test_uv_rebuilds_the_core_only_when_its_sources_change(repo_root: Path) -> None:
    """WP-1.16b AC2: every Rust source and manifest is a cache key of the wheel."""
    settings = tomllib.loads((repo_root / "rust/python/pyproject.toml").read_text("utf-8"))
    package = repo_root / "rust" / "python"
    keyed = {
        path.resolve()
        for key in settings["tool"]["uv"]["cache-keys"]
        for path in package.glob(key["file"])
    }
    rust = repo_root / "rust"
    sources = [
        path
        for path in rust.rglob("*")
        if (path.suffix == ".rs" or path.name in ("Cargo.toml", "Cargo.lock"))
        and not {"target", "tests"} & set(path.relative_to(rust).parts)
    ]
    assert sources
    assert {path.resolve() for path in sources} <= keyed


# --------------------------------------------------------------------------------- CI


def _ci(repo_root: Path) -> dict[Any, Any]:
    data = yaml.safe_load((repo_root / ".github/workflows/ci.yml").read_text("utf-8"))
    assert isinstance(data, dict)
    return data


def test_ci_builds_and_tests_wheels_for_both_platforms(repo_root: Path) -> None:
    """WP-1.16b AC4: Linux in the check job on every run, macOS arm64 when the core changed."""
    jobs = _ci(repo_root)["jobs"]
    for name, runner in (("check-ubuntu", "ubuntu"), ("wheel-macos", "macos-15")):
        job = jobs[name]
        assert job["runs-on"].startswith(runner)
        assert job["env"]["ORSS_REQUIRE_RUST"] == "1"
        commands = [step.get("run", "") for step in job["steps"]]
        assert commands.index("mise run rust-install") < commands.index("mise run setup")
        assert "mise run rust-wheel" in commands
        (cache,) = [s for s in job["steps"] if s.get("uses", "").startswith("actions/cache@")]
        assert {"~/.cargo/registry", "rust/target"} <= set(cache["with"]["path"].split())
    assert "if" not in jobs["check-ubuntu"]
    assert jobs["wheel-macos"]["needs"] == "rust-changes"


@pytest.mark.parametrize(
    ("changed", "old_pin", "expected"),
    [
        ("src/orss/x.py", None, "false"),
        ("rust/core/src/lib.rs", None, "true"),
        ("scripts/rust.py", None, "true"),
        (".github/workflows/ci.yml", None, "true"),
        ("mise.toml", None, "false"),
        ("mise.toml", "1.0.0", "true"),
    ],
)
def test_the_macos_wheel_is_built_only_when_the_core_changed(
    repo_root: Path,
    tmp_path: Path,
    clean_subprocess_env: dict[str, str],
    changed: str,
    old_pin: str | None,
    expected: str,
) -> None:
    """WP-1.16b AC4: rust/, the pin or the workflow; an unknown base counts as changed."""
    script = tomllib.loads((repo_root / "mise.toml").read_text("utf-8"))["tasks"]["rust-changes"]

    def git(*arguments: str) -> str:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        quiet = ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
        return subprocess.run(
            ["git", *identity, *quiet, *arguments],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    def asked(base: str) -> str:
        return subprocess.run(
            ["bash", "-c", script["run"]],
            cwd=tmp_path,
            env=clean_subprocess_env | {"BASE_SHA": base},
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        ).stdout.strip()

    git("init", "--quiet")
    pin = tmp_path / "mise.toml"
    pin.write_text(f'ORSS_RUST_VERSION = "{old_pin or "2.0.0"}"\n', encoding="utf-8")
    git("add", "-A")
    git("commit", "--quiet", "-m", "base")
    base = git("rev-parse", "HEAD")
    path = tmp_path / changed
    path.parent.mkdir(parents=True, exist_ok=True)
    text = 'ORSS_RUST_VERSION = "2.0.0"\n# edited\n' if changed == "mise.toml" else "x"
    path.write_text(text, encoding="utf-8")
    git("add", "-A")
    git("commit", "--quiet", "-m", "change")
    assert asked(base) == expected
    assert asked("0" * 40) == "true"
    assert asked("") == "true"


def test_no_task_but_setup_can_remove_the_core(repo_root: Path) -> None:
    """WP-1.16b AC2: `uv sync` is exact and drops an extra it was not asked for; `uv run` is
    not. Only `setup` syncs, and it puts the core back straight after."""
    tasks = tomllib.loads((repo_root / "mise.toml").read_text("utf-8"))["tasks"]
    syncing = {name for name, task in tasks.items() if "uv sync" in str(task.get("run"))}
    assert syncing == {"setup"}
    steps = tasks["setup"]["run"]
    assert steps.index("uv sync --locked --inexact") < steps.index("python scripts/rust.py build")


def test_the_wheel_is_installed_into_the_project_environment(
    script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.16b AC4: `uv pip` is told the environment; it must not take an active conda one."""
    commands: list[list[str]] = []
    monkeypatch.setattr(script, "ROOT", tmp_path)
    monkeypatch.setattr(script, "find_toolchain", lambda root, environ: dict(environ))
    monkeypatch.setattr(script, "missing_notices", lambda wheel: [])

    def run(command: list[str], env: dict[str, str]) -> None:
        commands.append(command)
        if "maturin" in command:
            out = Path(command[command.index("--out") + 1])
            out.mkdir(parents=True)
            (out / "orss_core-0-py3-none-any.whl").touch()

    monkeypatch.setattr(script, "_run", run)
    script.wheel({"CONDA_PREFIX": "/somewhere/else"})
    (install,) = [c for c in commands if c[:3] == ["uv", "pip", "install"]]
    assert install[install.index("--python") + 1] == str(tmp_path / ".venv")


def test_a_missing_component_says_which_command_adds_it(script: ModuleType, tmp_path: Path) -> None:
    """WP-1.16c1: a toolchain without rustfmt names the command, rather than failing bare."""
    bin_dir = _toolchain(tmp_path / "shared", script.pinned_version(), tmp_path / "log")
    _program(bin_dir / "cargo", "echo \"error: 'cargo-$1' is not installed\" >&2; exit 1")
    with pytest.raises(SystemExit, match=r"rustup component add --toolchain .* rustfmt"):
        script.check(_environ(tmp_path, tmp_path / "shared"))


def test_mise_stops_rustup_from_downloading_a_toolchain(repo_root: Path) -> None:
    config = tomllib.loads((repo_root / "mise.toml").read_text(encoding="utf-8"))
    assert config["env"]["RUSTUP_AUTO_INSTALL"] == "0"
