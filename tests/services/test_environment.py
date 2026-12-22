"""Environment checks behind ``orss doctor`` (WP-0.1 AC5).

Every check is driven through injected probes, so results never depend on what this machine has
installed. Only the ``run_command`` and ``module_is_findable`` tests touch the real system, and
they use only the running interpreter and the standard library.
"""

import json
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest

import orss
from orss.services import environment as env
from orss.services.environment import (
    CommandResult,
    ComponentStatus,
    EnvironmentReport,
    HostInfo,
    Probes,
    check_cuda,
    check_libradtran,
    check_mitsuba,
    check_python,
    collect_report,
    module_is_findable,
    run_command,
)

FAKE_HOST = HostInfo(
    python_version=(3, 12, 7),
    python_implementation="CPython",
    python_executable="/fake/bin/python",
    platform="FakeOS-1.0-x86_64",
    machine="x86_64",
)


@dataclass
class FakeRunner:
    """Records each command and returns a canned result."""

    result: CommandResult
    calls: list[tuple[list[str], float]] = field(default_factory=list)

    def __call__(self, args: Sequence[str], timeout_s: float) -> CommandResult:
        self.calls.append((list(args), timeout_s))
        return self.result


def _never_run(args: Sequence[str], timeout_s: float) -> CommandResult:
    raise AssertionError(f"no command should run, got {list(args)}")


def make_probes(
    *,
    modules: frozenset[str] = frozenset(),
    executables: dict[str, str] | None = None,
    run: FakeRunner | None = None,
) -> Probes:
    exe = executables or {}
    return Probes(
        find_module=lambda name: name in modules,
        which=exe.get,
        run=run if run is not None else _never_run,
    )


def ok(stdout: str) -> CommandResult:
    return CommandResult(0, stdout, "")


def probe_line(payload: object) -> str:
    """One line as the Mitsuba child prints it."""
    return env.PROBE_SENTINEL + json.dumps(payload) + "\n"


# --------------------------------------------------------------------------- Python


@pytest.mark.parametrize(
    ("version", "available"),
    [
        ((3, 12, 0), True),
        ((3, 12, 16), True),
        ((3, 13, 1), True),
        ((4, 0, 0), True),
        ((3, 11, 9), False),
        ((2, 7, 18), False),
    ],
)
def test_check_python_compares_against_minimum(
    version: tuple[int, int, int], available: bool
) -> None:
    """WP-0.1 AC5: Python is a required component and must be >= 3.12."""
    status = check_python(version)
    assert status.required is True
    assert status.available is available
    assert status.version == ".".join(map(str, version))
    if not available:
        assert "too old" in status.detail
        assert ">= 3.12" in status.detail


# --------------------------------------------------------------------------- Mitsuba


def test_mitsuba_absent_is_reported_without_running_anything() -> None:
    """WP-0.1 AC5: a missing Mitsuba is reported as unavailable, optional, and no probe runs."""
    status = check_mitsuba(make_probes(), "/fake/python")
    assert status.name == "Mitsuba 3"
    assert status.required is False
    assert status.available is False
    assert status.version is None
    assert "not installed" in status.detail


def test_mitsuba_present_runs_import_probe_in_child_interpreter() -> None:
    """WP-0.1 AC5: Mitsuba's import is tried in a child interpreter, never in this process."""
    runner = FakeRunner(
        ok(
            probe_line(
                {
                    "installed": True,
                    "version": "3.7.1",
                    "variants": ["scalar_rgb", "scalar_spectral"],
                }
            )
        )
    )
    status = check_mitsuba(make_probes(modules=frozenset({"mitsuba"}), run=runner), "/py")
    assert status.available is True
    assert status.required is False
    assert status.version == "3.7.1"
    assert status.detail == "variants: scalar_rgb, scalar_spectral"
    assert len(runner.calls) == 1
    args, timeout_s = runner.calls[0]
    # -P keeps the working directory off sys.path, so a local json.py or mitsuba/ is not used.
    assert args[:3] == ["/py", "-P", "-c"]
    assert "import mitsuba" in args[3]
    assert env.PROBE_SENTINEL in args[3]
    assert timeout_s == env.MITSUBA_PROBE_TIMEOUT_S
    assert "mitsuba" not in sys.modules


def test_mitsuba_probe_reads_the_sentinel_line_among_other_output() -> None:
    """WP-0.1 AC5: output before and after the sentinel line (e.g. atexit prints) is ignored."""
    stdout = (
        'warning: {"version": "0.0.0", "variants": []}\n'
        + probe_line({"installed": True, "version": "3.6.0", "variants": []})
        + "goodbye from an atexit hook\n"
    )
    probes = make_probes(modules=frozenset({"mitsuba"}), run=FakeRunner(ok(stdout)))
    status = check_mitsuba(probes, "/py")
    assert status.available is True
    assert status.version == "3.6.0"
    assert status.detail == "no variants reported"


def test_mitsuba_found_here_but_not_by_the_child_is_not_installed() -> None:
    """WP-0.1 AC5: a `mitsuba` visible only via this process's cwd counts as not installed."""
    runner = FakeRunner(ok(probe_line({"installed": False})))
    status = check_mitsuba(make_probes(modules=frozenset({"mitsuba"}), run=runner), "/py")
    assert status.available is False
    assert status.detail == "Python package 'mitsuba' is not installed"


@pytest.mark.parametrize(
    ("result", "expected_fragment"),
    [
        (
            CommandResult(1, "", "Traceback...\nImportError: libLLVM.so: cannot open\n"),
            "exit code 1: ImportError: libLLVM.so: cannot open",
        ),
        (CommandResult(-11, "", ""), "exit code -11"),
        (CommandResult(None, "", "timed out after 60 s"), "timed out after 60 s"),
        (CommandResult(None, "", ""), "could not run"),
    ],
)
def test_mitsuba_broken_install_is_unavailable_with_reason(
    result: CommandResult, expected_fragment: str
) -> None:
    """WP-0.1 AC5: a Mitsuba that is installed but fails to import is reported, not raised."""
    probes = make_probes(modules=frozenset({"mitsuba"}), run=FakeRunner(result))
    status = check_mitsuba(probes, "/py")
    assert status.available is False
    assert "import failed" in status.detail
    assert expected_fragment in status.detail


@pytest.mark.parametrize(
    "stdout",
    [
        "",
        "not json",
        '{"installed": true, "version": "3.7.1", "variants": []}',  # no sentinel
        env.PROBE_SENTINEL + "not json",
        env.PROBE_SENTINEL,
        probe_line({"variants": []}),
        probe_line({"version": "3"}),
        probe_line(["a"]),
        probe_line({"version": "3", "variants": 5}),
        probe_line({"version": None, "variants": []}),
    ],
)
def test_mitsuba_unparseable_probe_output_is_unavailable(stdout: str) -> None:
    """WP-0.1 AC5: malformed probe output gives 'unavailable', never an exception."""
    probes = make_probes(modules=frozenset({"mitsuba"}), run=FakeRunner(ok(stdout)))
    status = check_mitsuba(probes, "/py")
    assert status.available is False
    assert "no version" in status.detail


# --------------------------------------------------------------------------- libRadtran


def test_libradtran_found_on_path() -> None:
    """WP-0.1 AC5: libRadtran is available when 'uvspec' is on PATH; the detail is its path."""
    status = check_libradtran(make_probes(executables={"uvspec": "/opt/libRadtran/bin/uvspec"}))
    assert status.available is True
    assert status.required is False
    assert status.detail == "/opt/libRadtran/bin/uvspec"


def test_libradtran_absent() -> None:
    """WP-0.1 AC5: a missing 'uvspec' is reported as unavailable and optional."""
    status = check_libradtran(make_probes())
    assert status.available is False
    assert status.required is False
    assert "uvspec" in status.detail


# --------------------------------------------------------------------------- CUDA


def test_cuda_absent_without_nvidia_smi() -> None:
    """WP-0.1 AC5: no 'nvidia-smi' on PATH means no CUDA device, and nothing is run."""
    status = check_cuda(make_probes())
    assert status.available is False
    assert status.required is False
    assert "nvidia-smi" in status.detail


def test_cuda_lists_every_gpu_and_the_first_driver() -> None:
    """WP-0.1 AC5: a working nvidia-smi listing GPUs means a CUDA device is available.

    The reported driver is the first GPU's (the drivers differ here to tell first from last).
    """
    runner = FakeRunner(
        ok("NVIDIA GeForce RTX 4090, 550.54.14\nNVIDIA A100-SXM4-80GB, 535.104.05\n")
    )
    probes = make_probes(executables={"nvidia-smi": "/usr/bin/nvidia-smi"}, run=runner)
    status = check_cuda(probes)
    assert status.available is True
    assert status.detail == "NVIDIA GeForce RTX 4090; NVIDIA A100-SXM4-80GB"
    assert status.version == "550.54.14"
    args, timeout_s = runner.calls[0]
    assert args[0] == "/usr/bin/nvidia-smi"
    assert "--query-gpu=name,driver_version" in args
    assert timeout_s == env.NVIDIA_SMI_TIMEOUT_S


@pytest.mark.parametrize(
    "stdout",
    [
        "name, driver_version\n",  # a CSV header
        "Failed to initialize NVML: Driver/library version mismatch\n",
        "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\n",
        "No devices were found\n",
        "Tesla T4\n",  # no driver field
        "Tesla T4, \n",  # empty driver
        ", 550.54.14\n",  # empty name
        "Tesla T4, 550\n",  # driver without a dotted version
        "Tesla T4, 550.54.14, extra\n",  # three fields
        "Error: something, went wrong\n",
    ],
)
def test_cuda_ignores_lines_that_are_not_gpus(stdout: str) -> None:
    """WP-0.1 AC5: only `name, <dotted numeric driver>` lines are GPUs, even with exit 0."""
    probes = make_probes(executables={"nvidia-smi": "/x/nvidia-smi"}, run=FakeRunner(ok(stdout)))
    status = check_cuda(probes)
    assert status.available is False
    assert status.detail == "nvidia-smi listed no GPUs"


def test_cuda_skips_a_header_and_keeps_real_gpus() -> None:
    """WP-0.1 AC5: a header line before real GPU lines is not counted as a GPU."""
    runner = FakeRunner(ok("name, driver_version\nTesla T4, 535.104.05\n"))
    status = check_cuda(make_probes(executables={"nvidia-smi": "/x/nvidia-smi"}, run=runner))
    assert status.available is True
    assert status.detail == "Tesla T4"
    assert status.version == "535.104.05"


def test_cuda_huge_output_gives_a_bounded_detail() -> None:
    """WP-0.1 AC5: thousands of GPU lines do not produce an unbounded detail."""
    stdout = "".join(f"GPU {i}, 550.54.14\n" for i in range(100_000))
    probes = make_probes(executables={"nvidia-smi": "/x/nvidia-smi"}, run=FakeRunner(ok(stdout)))
    status = check_cuda(probes)
    assert status.available is True
    assert len(status.detail) == env.MAX_DETAIL_CHARS
    assert status.detail.startswith("GPU 0; GPU 1; ")
    assert status.detail.endswith("\u2026")


@pytest.mark.parametrize(
    ("result", "expected_fragment"),
    [
        (
            CommandResult(
                9,
                "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\n",
                "",
            ),
            "exit code 9: NVIDIA-SMI has failed",
        ),
        (CommandResult(None, "", "timed out after 15 s"), "timed out after 15 s"),
        (CommandResult(0, "", ""), "listed no GPUs"),
        (CommandResult(0, "\n  \n", ""), "listed no GPUs"),
    ],
)
def test_cuda_failing_nvidia_smi_is_unavailable(
    result: CommandResult, expected_fragment: str
) -> None:
    """WP-0.1 AC5: nvidia-smi that fails, hangs or lists nothing means no CUDA device."""
    probes = make_probes(executables={"nvidia-smi": "/x/nvidia-smi"}, run=FakeRunner(result))
    status = check_cuda(probes)
    assert status.available is False
    assert expected_fragment in status.detail


# --------------------------------------------------------------------------- report


def test_collect_report_with_nothing_optional_installed_is_ok() -> None:
    """WP-0.1 AC5: absent optional components do not make the report fail."""
    report = collect_report(make_probes(), FAKE_HOST)
    assert [c.name for c in report.components] == [
        "Python",
        "Mitsuba 3",
        "libRadtran (uvspec)",
        "CUDA device",
        "h5py (measured sun)",
    ]
    assert [c.available for c in report.components] == [True, False, False, False, False]
    assert report.ok is True
    assert report.missing_required == ()
    assert report.orss_version == orss.__version__


def test_collect_report_with_everything_installed() -> None:
    """WP-0.1 AC5: all optional components are detected when their probes succeed."""

    def run(args: Sequence[str], timeout_s: float) -> CommandResult:
        if args[0] == "/py":
            return ok(
                probe_line(
                    {"installed": True, "version": "3.7.1", "variants": ["cuda_ad_spectral"]}
                )
            )
        return ok("NVIDIA L4, 560.1\n")

    probes = Probes(
        find_module=lambda name: name in ("mitsuba", "h5py"),
        which={"uvspec": "/bin/uvspec", "nvidia-smi": "/bin/nvidia-smi"}.get,
        run=run,
    )
    host = HostInfo((3, 12, 1), "CPython", "/py", "Linux", "x86_64")
    report = collect_report(probes, host)
    assert all(c.available for c in report.components)
    assert report.ok is True


def test_report_fails_when_required_component_missing() -> None:
    """WP-0.1 AC5: a missing required component makes the report not ok and names it."""
    old_host = HostInfo((3, 11, 2), "CPython", "/py", "Linux", "x86_64")
    report = collect_report(make_probes(), old_host)
    assert report.ok is False
    assert report.missing_required == ("Python",)


def test_report_to_dict_layout_is_stable_and_json_serialisable() -> None:
    """WP-0.1 AC5: the machine-readable report has a fixed, versioned layout."""
    report = collect_report(make_probes(), FAKE_HOST)
    data = report.to_dict()
    assert json.loads(json.dumps(data)) == data
    assert data == {
        "schema_version": 1,
        "ok": True,
        "orss_version": orss.__version__,
        "python": {
            "version": "3.12.7",
            "implementation": "CPython",
            "executable": "/fake/bin/python",
        },
        "platform": {"platform": "FakeOS-1.0-x86_64", "machine": "x86_64"},
        "components": [
            {
                "name": c.name,
                "required": c.required,
                "available": c.available,
                "version": c.version,
                "detail": c.detail,
            }
            for c in report.components
        ],
    }


def test_component_status_bounds_detail_and_version() -> None:
    """WP-0.1 AC5: details and versions from tools are truncated, never unbounded."""
    status = ComponentStatus("x", False, True, "d" * 10_000, version="v" * 10_000)
    assert len(status.detail) == env.MAX_DETAIL_CHARS
    assert status.detail.endswith("\u2026")
    assert status.version is not None
    assert len(status.version) == env.MAX_VERSION_CHARS
    short = ComponentStatus("x", False, True, "d" * env.MAX_DETAIL_CHARS, version="1.2")
    assert short.detail == "d" * env.MAX_DETAIL_CHARS
    assert short.version == "1.2"


def test_empty_report_is_ok() -> None:
    """WP-0.1 AC5: with no components at all, nothing required is missing."""
    report = EnvironmentReport(orss_version="0", host=FAKE_HOST)
    assert report.ok is True
    assert report.components == ()


def test_host_info_current_describes_this_interpreter() -> None:
    """WP-0.1 AC5: the doctor reports the interpreter that is actually running."""
    host = HostInfo.current()
    assert host.python_version == tuple(sys.version_info[:3])
    assert host.python_executable == sys.executable
    assert host.platform
    assert host.machine


def test_default_probes_are_the_real_implementations() -> None:
    """WP-0.1 AC5: without injection the checks use the real finder, PATH lookup and runner."""
    probes = Probes()
    assert probes.find_module is module_is_findable
    assert probes.which is shutil.which
    assert probes.run is run_command


def test_collect_report_defaults_are_wired_to_the_module_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WP-0.1 AC5: `collect_report()` with no arguments uses the module's real probes.

    The probes are replaced by host-neutral fakes at their module-level names, so the default
    wiring is proven without running anything installed on this machine.
    """
    looked_up: list[str] = []

    def find_nothing(name: str) -> bool:
        looked_up.append(f"module:{name}")
        return False

    def which_nothing(name: str) -> None:
        looked_up.append(f"exe:{name}")

    monkeypatch.setattr(env, "module_is_findable", find_nothing)
    monkeypatch.setattr(env.shutil, "which", which_nothing)
    monkeypatch.setattr(env, "run_command", _never_run)
    report = collect_report()
    assert looked_up == ["module:mitsuba", "exe:uvspec", "exe:nvidia-smi", "module:h5py"]
    assert [c.name for c in report.components] == [
        "Python",
        "Mitsuba 3",
        "libRadtran (uvspec)",
        "CUDA device",
        "h5py (measured sun)",
    ]
    assert report.ok is True
    assert "mitsuba" not in sys.modules


# --------------------------------------------------------------------------- real probes


def test_run_command_captures_output_and_exit_code() -> None:
    """WP-0.1 AC5: run_command returns exit code and decoded output."""
    result = run_command(
        [
            sys.executable,
            "-c",
            "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)",
        ],
        30.0,
    )
    assert result.returncode == 3
    assert result.stdout.strip() == "out"
    assert result.stderr.strip() == "err"


def test_run_command_tolerates_undecodable_output() -> None:
    """WP-0.1 AC5: bytes that are not UTF-8 are replaced, not raised."""
    result = run_command(
        [sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'\\xff\\xfeok')"], 30.0
    )
    assert result.returncode == 0
    assert result.stdout.endswith("ok")
    assert "\ufffd" in result.stdout


def test_run_command_missing_executable_does_not_raise(tmp_path: Path) -> None:
    """WP-0.1 AC5: a command that cannot start gives returncode None and a reason."""
    result = run_command([f"{tmp_path}/definitely-not-a-program"], 5.0)
    assert result.returncode is None
    assert result.stderr


def test_run_command_non_executable_file_does_not_raise(tmp_path: Path) -> None:
    """WP-0.1 AC5: a file without execute permission (PermissionError) is reported, not raised."""
    script = tmp_path / "not-executable"
    script.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    script.chmod(0o644)
    result = run_command([str(script)], 5.0)
    assert result.returncode is None
    assert result.stderr


def test_run_command_path_through_a_file_does_not_raise(tmp_path: Path) -> None:
    """WP-0.1 AC5: a path whose parent is a file (NotADirectoryError) is reported, not raised."""
    regular = tmp_path / "regular-file"
    regular.write_text("", encoding="utf-8")
    result = run_command([str(regular / "child")], 5.0)
    assert result.returncode is None
    assert result.stderr


def test_run_command_bounds_captured_output() -> None:
    """WP-0.1 AC5: 20 MB of output is cut to its head and tail, not kept whole."""
    result = run_command(
        [sys.executable, "-c", "import sys; sys.stdout.write('H' + 'x' * 20_000_000 + 'T')"], 60.0
    )
    assert result.returncode == 0
    assert len(result.stdout) < env.MAX_CAPTURED_CHARS + 100
    assert result.stdout.startswith("Hxxx")
    assert result.stdout.endswith("xxxT")
    assert "characters omitted" in result.stdout


def test_run_command_empty_argument_list_does_not_raise() -> None:
    """WP-0.1 AC5: an empty command is reported, not raised."""
    result = run_command([], 5.0)
    assert result.returncode is None
    assert result.stderr


def test_run_command_times_out() -> None:
    """WP-0.1 AC5: a hanging command is stopped after the timeout."""
    result = run_command([sys.executable, "-c", "import time; time.sleep(30)"], 0.5)
    assert result.returncode is None
    assert "timed out after 0.5 s" in result.stderr


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("json", True),
        ("orss", True),
        ("orss_no_such_module_4f1c", False),
        ("", False),
        (".relative", False),
    ],
)
def test_module_is_findable(name: str, expected: bool) -> None:
    """WP-0.1 AC5: module lookup never raises and never imports the module."""
    assert module_is_findable(name) is expected
