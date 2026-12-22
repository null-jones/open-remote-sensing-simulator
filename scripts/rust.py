"""The Rust part of the mise tasks: find the pinned toolchain, build and check the core.

    python scripts/rust.py build     # `mise run setup`: install orss-core into .venv
    python scripts/rust.py check     # `mise run check`: rustfmt, clippy, cargo test
    python scripts/rust.py install   # add the pinned toolchain with an existing rustup (CI)
    python scripts/rust.py wheel     # build the wheel and test it (CI)

Only the standard library. The pin is ``ORSS_RUST_VERSION`` in mise.toml. A toolchain is looked
for in the main checkout's ``data/toolchains``, which every git worktree shares (or in the folder
``ORSS_RUST_TOOLCHAINS`` names), then on PATH; it is used only if its compiler is the pinned
version. Nothing but ``install`` downloads a toolchain. Without one, ``build`` and ``check`` say
so in one line and succeed, unless ``ORSS_REQUIRE_RUST`` is 1 (as in CI). docs/rust.md.
"""

import os
import shutil
import subprocess
import sys
import tomllib
import zipfile
from collections.abc import Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRATES = ROOT / "rust"
NOTICES = ("LICENSE", "THIRD-PARTY-NOTICES.md")


def pinned_version(root: Path = ROOT) -> str:
    settings = tomllib.loads((root / "mise.toml").read_text(encoding="utf-8"))
    return str(settings["env"]["ORSS_RUST_VERSION"])


def shared_folder(root: Path, environ: Mapping[str, str]) -> Path:
    """``data/toolchains`` of the main checkout (a worktree has no data/ of its own)."""
    named = environ.get("ORSS_RUST_TOOLCHAINS")
    if named:
        return Path(named)
    git = shutil.which("git", path=environ.get("PATH"))
    if git is not None:
        common = subprocess.run(  # noqa: S603
            [git, "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if common.returncode == 0:
            return Path(common.stdout.strip()).parent / "data" / "toolchains"
    return root / "data" / "toolchains"


def _environments(root: Path, environ: Mapping[str, str]) -> list[dict[str, str]]:
    """The environments to try, the shared folder first."""
    found = []
    shared = shared_folder(root, environ)
    if (shared / "cargo" / "bin").is_dir():
        env = dict(environ)
        env["RUSTUP_HOME"] = str(shared / "rustup")
        env["CARGO_HOME"] = str(shared / "cargo")
        env["PATH"] = os.pathsep.join([str(shared / "cargo" / "bin"), environ.get("PATH", "")])
        env.pop("RUSTUP_TOOLCHAIN", None)
        found.append(env)
    found.append(dict(environ))
    return found


def _version_of(env: dict[str, str]) -> str:
    rustc = shutil.which("rustc", path=env.get("PATH"))
    if rustc is None or shutil.which("cargo", path=env.get("PATH")) is None:
        return ""
    answer = subprocess.run(  # noqa: S603
        [rustc, "--version"], env=env, capture_output=True, text=True, check=False, timeout=60
    )
    words = answer.stdout.split()
    return words[1] if answer.returncode == 0 and len(words) > 1 else ""


def find_toolchain(root: Path, environ: Mapping[str, str]) -> dict[str, str] | None:
    """An environment in which ``cargo`` and ``rustc`` are the pinned version, or ``None``."""
    pin = pinned_version(root)
    for base in _environments(root, environ):
        # rustup: the toolchain of that name, else whatever the default is (the same version
        # installed as `stable` counts). It must never download one here.
        base["RUSTUP_AUTO_INSTALL"] = "0"
        for env in ({**base, "RUSTUP_TOOLCHAIN": pin}, base):
            if _version_of(env) == pin:
                return env
    return None


def _run(command: list[str], env: dict[str, str]) -> None:
    program = shutil.which(command[0], path=env.get("PATH"))
    if program is None:
        raise SystemExit(f"rust: {command[0]} is not on PATH")
    done = subprocess.run([program, *command[1:]], cwd=ROOT, env=env, check=False)  # noqa: S603
    if done.returncode:
        raise SystemExit(done.returncode)


def _say(text: str) -> None:
    sys.stdout.write(f"rust: {text}\n")
    sys.stdout.flush()


def _toolchain_or_skip(what: str, environ: Mapping[str, str]) -> dict[str, str] | None:
    env = find_toolchain(ROOT, environ)
    if env is None:
        message = f"no Rust {pinned_version()} toolchain, {what} (docs/rust.md)"
        if environ.get("ORSS_REQUIRE_RUST") == "1":
            raise SystemExit(f"rust: {message}; ORSS_REQUIRE_RUST is 1")
        _say(message)
        return None
    env.setdefault("PYO3_PYTHON", sys.executable)
    return env


def build(environ: Mapping[str, str]) -> None:
    env = _toolchain_or_skip("orss-core not built; orss uses its Python version", environ)
    if env is None:
        return
    # uv builds the wheel again only when the sources changed (rust/python/pyproject.toml).
    # --inexact: the exact sync before this one chose the extras; keep them
    _run(["uv", "sync", "--locked", "--inexact", "--extra", "core"], env)
    _say("orss-core is installed")


def _missing_component(name: str, env: dict[str, str]) -> str | None:
    """How to add the component behind ``cargo <name>``, if that is what is missing."""
    cargo = shutil.which("cargo", path=env.get("PATH"))
    assert cargo is not None  # noqa: S101 - the toolchain was found
    probe = subprocess.run(  # noqa: S603
        [cargo, name, "--version"], env=env, capture_output=True, text=True, check=False
    )
    if probe.returncode == 0 or "not installed" not in probe.stderr:
        return None
    home = f"RUSTUP_HOME={env['RUSTUP_HOME']} " if "RUSTUP_HOME" in env else ""
    toolchain = env.get("RUSTUP_TOOLCHAIN", pinned_version())
    component = {"fmt": "rustfmt", "clippy": "clippy"}[name]
    return f"{home}rustup component add --toolchain {toolchain} {component}"


def _run_component(name: str, arguments: list[str], env: dict[str, str]) -> None:
    try:
        _run(["cargo", name, *arguments], env)
    except SystemExit:
        if command := _missing_component(name, env):
            raise SystemExit(
                f"rust: cargo {name} is not installed; add it with: {command}"
            ) from None
        raise


def check(environ: Mapping[str, str]) -> None:
    env = _toolchain_or_skip("rustfmt, clippy and cargo test SKIPPED; CI runs them", environ)
    if env is None:
        return
    manifest = ["--manifest-path", str(CRATES / "Cargo.toml")]
    _run_component("fmt", [*manifest, "--all", "--check"], env)
    flags = ["--locked", "--workspace", "--all-targets", "--", "-D", "warnings"]
    _run_component("clippy", [*manifest, *flags], env)
    # The boundary crate is tested from Python: it links to no interpreter here.
    _run(["cargo", "test", *manifest, "--locked", "--package", "orss-kernel"], env)


def install(environ: Mapping[str, str]) -> None:
    for env in _environments(ROOT, environ):
        if shutil.which("rustup", path=env.get("PATH")) is None:
            continue
        env.pop("RUSTUP_TOOLCHAIN", None)
        options = ["--profile", "minimal", "--component", "rustfmt,clippy"]
        _run(["rustup", "toolchain", "install", pinned_version(), *options], env)
        return
    raise SystemExit("rust: no rustup found; see docs/rust.md")


def missing_notices(wheel: Path) -> list[str]:
    """The licence files a wheel must carry and does not."""
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
    return [n for n in NOTICES if not any(name.endswith(f"/licenses/{n}") for name in names)]


def wheel(environ: Mapping[str, str]) -> None:
    env = _toolchain_or_skip("no wheel built", environ)
    if env is None:
        return
    out = ROOT / "dist" / "orss-core"
    shutil.rmtree(out, ignore_errors=True)
    manifest = str(CRATES / "python" / "Cargo.toml")
    maturin = ["uv", "run", "--locked", "maturin", "build", "--release", "--locked"]
    _run([*maturin, "--manifest-path", manifest, "--out", str(out)], env)
    (built,) = out.glob("orss_core-*.whl")
    if missing := missing_notices(built):
        raise SystemExit(f"rust: {built.name} lacks {', '.join(missing)}")
    # Name the environment: `uv pip` would otherwise take an active conda environment.
    target = ["--python", str(ROOT / ".venv")]
    _run(["uv", "pip", "install", *target, "--reinstall", "--no-deps", str(built)], env)
    env["ORSS_REQUIRE_RUST"] = "1"
    _run(
        [
            "uv",
            "run",
            "--no-sync",
            "pytest",
            "--no-cov",
            "tests/test_rust_core.py",
            "tests/services/run/test_core_choice.py",
        ],
        env,
    )


def main(arguments: list[str]) -> None:
    commands = {"build": build, "check": check, "install": install, "wheel": wheel}
    if len(arguments) != 1 or arguments[0] not in commands:
        raise SystemExit(f"usage: rust.py {'|'.join(commands)}")
    commands[arguments[0]](os.environ)


if __name__ == "__main__":
    main(sys.argv[1:])
