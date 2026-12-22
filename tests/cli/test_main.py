"""The ``orss`` command line (WP-0.1 AC5 and AC6).

In-process tests drive the Typer app with a fake report collector. The end-to-end tests run the
real command in a child interpreter with a controlled PATH and PYTHONPATH that hold fake Mitsuba,
uvspec and nvidia-smi, so they do not depend on what this machine has installed.
"""

import io
import json
import re
import runpy
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner, Result

import orss
from orss.cli.main import app, build_app, main, render_report
from orss.services import environment
from orss.services.environment import ComponentStatus, EnvironmentReport, HostInfo

HOST = HostInfo(
    python_version=(3, 12, 7),
    python_implementation="CPython",
    python_executable="/fake/bin/python",
    platform="FakeOS-1.0",
    machine="arm64",
)

# Fixed terminal for rich: wide, no colour, regardless of the environment running the tests.
RICH_ENV: dict[str, str | None] = {
    "COLUMNS": "200",
    "LINES": "50",
    "NO_COLOR": "1",
    "FORCE_COLOR": None,
    "TERM": "dumb",
}

# Optional or domain libraries the CLI must not load. pydantic is absent on purpose: typer itself
# depends on it and imports it while parsing arguments.
HEAVY_MODULES = frozenset({"mitsuba", "drjit", "numpy", "torch", "xarray", "zarr"})


def make_report(
    *, python_ok: bool = True, detail: str = "'uvspec' not found on PATH"
) -> Callable[[], EnvironmentReport]:
    components = (
        ComponentStatus("Python", True, python_ok, "Python 3.12.7", "3.12.7"),
        ComponentStatus("Mitsuba 3", False, True, "variants: scalar_spectral", "3.7.1"),
        ComponentStatus("libRadtran (uvspec)", False, False, detail),
        ComponentStatus("CUDA device", False, False, "'nvidia-smi' not found on PATH"),
    )
    report = EnvironmentReport(orss_version=orss.__version__, host=HOST, components=components)
    return lambda: report


def invoke(args: list[str], collect: Callable[[], EnvironmentReport] | None = None) -> Result:
    application = build_app(collect) if collect is not None else app
    return CliRunner().invoke(application, args, env=RICH_ENV)


# --------------------------------------------------------------------------- --version and help


def test_version_flag_prints_version() -> None:
    """WP-0.1 AC5: `orss --version` prints the package version and exits 0."""
    result = invoke(["--version"])
    assert result.exit_code == 0
    assert result.output == f"orss {orss.__version__}\n"


def test_no_arguments_shows_help_listing_doctor() -> None:
    """WP-0.1 AC6: running `orss` alone shows usage (click exits 2 for a missing command)."""
    result = invoke([])
    assert result.exit_code == 2
    assert "Usage" in result.output
    assert "doctor" in result.output


def test_doctor_help() -> None:
    """WP-0.1 AC5: `orss doctor --help` documents the --json option."""
    result = invoke(["doctor", "--help"])
    assert result.exit_code == 0
    assert "--json" in result.output


def test_unknown_command_is_a_usage_error() -> None:
    """WP-0.1 AC6: an unknown command exits non-zero with a usage error."""
    result = invoke(["no-such-command"])
    assert result.exit_code == 2


# --------------------------------------------------------------------------- doctor


def test_doctor_table_lists_every_component_and_exits_zero() -> None:
    """WP-0.1 AC5: the doctor table shows Python, platform and the three optional components."""
    result = invoke(["doctor"], make_report())
    assert result.exit_code == 0, result.output
    out = result.output
    for text in (
        f"orss {orss.__version__}",
        "FakeOS-1.0 (arm64)",
        "/fake/bin/python",
        "Python",
        "3.12.7",
        "Mitsuba 3",
        "3.7.1",
        "libRadtran (uvspec)",
        "CUDA device",
        "available",
        "not found",
        "All required components are present.",
    ):
        assert text in out, f"{text!r} missing from:\n{out}"
    assert "MISSING" not in out


def test_doctor_json_matches_report_and_exits_zero() -> None:
    """WP-0.1 AC5: `orss doctor --json` prints exactly the report dictionary as JSON."""
    collect = make_report()
    result = invoke(["doctor", "--json"], collect)
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == collect().to_dict()


@pytest.mark.parametrize("args", [["doctor"], ["doctor", "--json"]])
def test_doctor_exits_one_when_required_component_missing(args: list[str]) -> None:
    """WP-0.1 AC5: a missing required component makes `orss doctor` exit 1, in both formats."""
    result = invoke(args, make_report(python_ok=False))
    assert result.exit_code == 1
    if "--json" in args:
        assert json.loads(result.output)["ok"] is False
    else:
        assert "MISSING" in result.output
        assert "Missing required components: Python" in result.output


def test_doctor_table_prints_details_literally() -> None:
    """WP-0.1 AC5: text from the host (paths, error messages) is never parsed as rich markup."""
    result = invoke(["doctor"], make_report(detail="[bold]C:\\[x][/bold] not found"))
    assert result.exit_code == 0
    assert "[bold]C:\\[x][/bold] not found" in result.output


def test_render_report_writes_to_given_console() -> None:
    """WP-0.1 AC5: the table renderer writes to the console it is given."""
    console = Console(record=True, width=200, color_system=None, force_terminal=False)
    render_report(make_report()(), console)
    text = console.export_text()
    assert "Components" in text
    assert "All required components are present." in text


def _table_row(text: str, component: str) -> list[str]:
    """The cells of the table row whose first cell is ``component``."""
    for line in text.splitlines():
        cells = [cell.strip() for cell in re.split(r"[│|]", line)[1:-1]]
        if cells and cells[0] == component:
            return cells
    raise AssertionError(f"no row for {component!r} in:\n{text}")


def test_required_column_reflects_each_component() -> None:
    """WP-0.1 AC5: the Required column says yes only for required components."""
    console = Console(record=True, width=200, color_system=None, force_terminal=False)
    report = make_report()()
    render_report(report, console)
    text = console.export_text()
    for component in report.components:
        row = _table_row(text, component.name)
        assert row[1] == ("yes" if component.required else "no"), row
    assert _table_row(text, "Python")[1] == "yes"
    assert _table_row(text, "Mitsuba 3")[1] == "no"


def test_table_survives_a_console_that_cannot_encode_the_detail() -> None:
    """WP-0.1 AC5: on an ASCII-only stream, non-ASCII details are replaced, not raised."""
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding="ascii", errors="strict")
    console = Console(file=stream, width=200, color_system=None, force_terminal=False)
    render_report(make_report(detail="GPU \u00fc \u2603")(), console)
    stream.flush()
    text = buffer.getvalue().decode("ascii")
    assert "GPU ? ?" in text
    assert "All required components are present." in text


class _UnknownEncodingStream(io.StringIO):
    """A text stream reporting an encoding Python does not know."""

    @property
    def encoding(self) -> str:  # type: ignore[override]
        return "x-no-such-codec"


def test_table_falls_back_to_ascii_for_an_unknown_encoding() -> None:
    """WP-0.1 AC5: a stream with an unknown encoding name gets ASCII-safe text, not a crash."""
    stream = _UnknownEncodingStream()
    console = Console(file=stream, width=200, color_system=None, force_terminal=False)
    render_report(make_report(detail="GPU \u00fc")(), console)
    assert "GPU ?" in stream.getvalue()


def test_default_app_doctor_uses_the_default_collector(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-0.1 AC5: the default `orss doctor` is wired to collect_report and its probes.

    The module-level probes are replaced by fakes that find nothing, so the result does not
    depend on, or wait for, software installed on this host.
    """
    monkeypatch.setattr(environment, "module_is_findable", lambda name: False)
    monkeypatch.setattr(environment.shutil, "which", lambda name: None)
    result = invoke(["doctor", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["ok"] is True
    assert [c["name"] for c in data["components"]] == [
        "Python",
        "Mitsuba 3",
        "libRadtran (uvspec)",
        "CUDA device",
        "h5py (measured sun)",
        "Renderer",
        # what `orss serve` would find; here the variables turn that off
        "Material spectra",
        "Asset library",
        "Measured sun",
        "Gas table",
    ]
    assert [c["available"] for c in data["components"]] == [True] + [False] * 9


# --------------------------------------------------------------------------- entry points


def test_main_entry_point(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """WP-0.1 AC5: the console-script function runs the app."""
    monkeypatch.setattr(sys, "argv", ["orss", "--version"])
    with pytest.raises(SystemExit) as excinfo:
        main()
    assert excinfo.value.code == 0
    assert capsys.readouterr().out == f"orss {orss.__version__}\n"


def test_python_dash_m_orss(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """WP-0.1 AC5: `python -m orss` is the same command."""
    monkeypatch.setattr(sys, "argv", ["orss", "--version"])
    with pytest.raises(SystemExit) as excinfo:
        runpy.run_module("orss", run_name="__main__")
    assert excinfo.value.code == 0
    assert capsys.readouterr().out == f"orss {orss.__version__}\n"


def test_installed_console_script(tmp_path: Path, clean_subprocess_env: dict[str, str]) -> None:
    """WP-0.1 AC3/AC5: the installed `orss` console script prints the version."""
    script = shutil.which("orss", path=str(Path(sys.executable).parent))
    assert script is not None, "console script 'orss' is not installed next to the interpreter"
    completed = subprocess.run(
        [script, "--version"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=clean_subprocess_env,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == f"orss {orss.__version__}\n"


# --------------------------------------------------------------------------- end to end

_HEAVY_CHECK = f"sorted(m for m in sys.modules if m.split('.')[0] in {sorted(HEAVY_MODULES)!r})"
_RUN_DOCTOR = f"""
import sys
from orss.cli.main import main
code = 0
try:
    main()
except SystemExit as exc:
    code = exc.code
print('HEAVY=' + ','.join({_HEAVY_CHECK}), file=sys.stderr)
sys.exit(code)
"""


def _write_executable(path: Path, body: str) -> None:
    path.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
    path.chmod(0o755)


def _run_doctor(tmp_path: Path, env: dict[str, str]) -> tuple[int, dict[str, object], str]:
    completed = subprocess.run(
        [sys.executable, "-c", _RUN_DOCTOR, "doctor", "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=tmp_path,
        env=env,
        timeout=120,
        check=False,
    )
    return completed.returncode, json.loads(completed.stdout), completed.stderr


def _by_name(data: dict[str, object]) -> dict[str, dict[str, object]]:
    components = data["components"]
    assert isinstance(components, list)
    return {c["name"]: c for c in components}


@pytest.mark.skipif(sys.platform == "win32", reason="fake executables are POSIX shell scripts")
def test_doctor_end_to_end_detects_fake_components(
    tmp_path: Path, clean_subprocess_env: dict[str, str]
) -> None:
    """WP-0.1 AC5: the real `orss doctor` finds Mitsuba, uvspec and a GPU when present.

    Mitsuba is imported only by the child probe, never by the CLI process itself.
    """
    site = tmp_path / "site"
    (site / "mitsuba").mkdir(parents=True)
    (site / "mitsuba" / "__init__.py").write_text(
        "__version__ = '9.9.9'\n"
        "def variants():\n"
        "    return ['scalar_spectral', 'llvm_ad_spectral']\n",
        encoding="utf-8",
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(bin_dir / "uvspec", "exit 0")
    _write_executable(bin_dir / "nvidia-smi", "echo 'Fake GPU 9000, 999.1'")

    env = {**clean_subprocess_env, "PATH": str(bin_dir), "PYTHONPATH": str(site)}
    code, data, stderr = _run_doctor(tmp_path, env)

    assert code == 0, stderr
    components = _by_name(data)
    assert components["Mitsuba 3"]["available"] is True
    assert components["Mitsuba 3"]["version"] == "9.9.9"
    assert components["Mitsuba 3"]["detail"] == "variants: scalar_spectral, llvm_ad_spectral"
    assert components["libRadtran (uvspec)"]["available"] is True
    assert components["libRadtran (uvspec)"]["detail"] == str(bin_dir / "uvspec")
    assert components["CUDA device"]["available"] is True
    assert components["CUDA device"]["detail"] == "Fake GPU 9000"
    assert "HEAVY=\n" in stderr, "the CLI process imported a heavy library"


@pytest.mark.skipif(sys.platform == "win32", reason="fake executables are POSIX shell scripts")
def test_doctor_end_to_end_without_optional_components_exits_zero(
    tmp_path: Path, clean_subprocess_env: dict[str, str]
) -> None:
    """WP-0.1 AC5: absent uvspec and nvidia-smi are reported and the exit code stays 0."""
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    env = {**clean_subprocess_env, "PATH": str(empty_bin)}
    code, data, stderr = _run_doctor(tmp_path, env)

    assert code == 0, stderr
    assert data["ok"] is True
    components = _by_name(data)
    assert components["Python"]["available"] is True
    assert components["libRadtran (uvspec)"]["available"] is False
    assert components["CUDA device"]["available"] is False


@pytest.mark.skipif(sys.platform == "win32", reason="fake executables are POSIX shell scripts")
def test_doctor_end_to_end_broken_nvidia_smi(
    tmp_path: Path, clean_subprocess_env: dict[str, str]
) -> None:
    """WP-0.1 AC5: an nvidia-smi that fails (no driver) is reported, and doctor still exits 0."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(bin_dir / "nvidia-smi", "echo 'NVIDIA-SMI has failed' >&2\nexit 9")
    env = {**clean_subprocess_env, "PATH": str(bin_dir)}
    code, data, stderr = _run_doctor(tmp_path, env)

    assert code == 0, stderr
    cuda = _by_name(data)["CUDA device"]
    assert cuda["available"] is False
    assert cuda["detail"] == "nvidia-smi failed (exit code 9: NVIDIA-SMI has failed)"


def _console_script() -> str:
    script = shutil.which("orss", path=str(Path(sys.executable).parent))
    assert script is not None, "console script 'orss' is not installed next to the interpreter"
    return script


@pytest.mark.skipif(sys.platform == "win32", reason="fake executables are POSIX shell scripts")
def test_doctor_ignores_modules_planted_in_the_working_directory(
    tmp_path: Path, clean_subprocess_env: dict[str, str]
) -> None:
    """WP-0.1 AC5: a json.py or mitsuba/ in the cwd is neither executed nor used by the probe.

    The installed command is used (as a user would run it); the real fake Mitsuba is on
    PYTHONPATH and must win over the planted one.
    """
    site = tmp_path / "site"
    (site / "mitsuba").mkdir(parents=True)
    (site / "mitsuba" / "__init__.py").write_text(
        "__version__ = '9.9.9'\ndef variants():\n    return ['scalar_spectral']\n",
        encoding="utf-8",
    )
    work = tmp_path / "work"
    (work / "mitsuba").mkdir(parents=True)
    markers = tmp_path / "markers"
    markers.mkdir()
    (work / "json.py").write_text(
        f"open({str(markers / 'json-used')!r}, 'w').close()\nraise SystemExit(97)\n",
        encoding="utf-8",
    )
    (work / "mitsuba" / "__init__.py").write_text(
        f"open({str(markers / 'mitsuba-used')!r}, 'w').close()\n"
        "__version__ = 'planted'\ndef variants():\n    return ['planted']\n",
        encoding="utf-8",
    )
    empty_bin = tmp_path / "bin"
    empty_bin.mkdir()
    env = {**clean_subprocess_env, "PATH": str(empty_bin), "PYTHONPATH": str(site)}
    completed = subprocess.run(
        [_console_script(), "doctor", "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=work,
        env=env,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    mitsuba = _by_name(json.loads(completed.stdout))["Mitsuba 3"]
    assert mitsuba["available"] is True
    assert mitsuba["version"] == "9.9.9"
    assert sorted(p.name for p in markers.iterdir()) == []


@pytest.mark.skipif(sys.platform == "win32", reason="fake executables are POSIX shell scripts")
def test_doctor_table_on_ascii_stdout_goes_to_stdout(
    tmp_path: Path, clean_subprocess_env: dict[str, str]
) -> None:
    """WP-0.1 AC5: with ASCII-only stdout, a non-ASCII GPU name prints as '?' on stdout."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(bin_dir / "nvidia-smi", "printf 'GPU \\303\\274, 550.54.14\\n'")
    env = {
        **clean_subprocess_env,
        "PATH": str(bin_dir),
        "PYTHONIOENCODING": "ascii",
        "COLUMNS": "200",
    }
    completed = subprocess.run(
        [_console_script(), "doctor"],
        capture_output=True,
        cwd=tmp_path,
        env=env,
        timeout=120,
        check=False,
    )
    stderr = completed.stderr.decode("utf-8", "replace")
    assert completed.returncode == 0, stderr
    stdout = completed.stdout.decode("ascii")
    row = _table_row(stdout, "CUDA device")
    assert row[2] == "available"
    assert row[4] == "GPU ?"
    assert "All required components are present." in stdout
    assert "Components" not in stderr


def test_cli_start_up_imports_no_heavy_library(clean_subprocess_env: dict[str, str]) -> None:
    """WP-0.1 AC5: importing the CLI does not import heavy optional libraries."""
    code = f"import sys, orss.cli.main; print(','.join({_HEAVY_CHECK}))"
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=clean_subprocess_env,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == ""
