"""Environment checks: which required and optional components this machine has.

This is the behaviour behind ``orss doctor``. Each check is a small function
that receives its side-effecting operations (finding a module, finding an
executable, running a command) as arguments, so tests can substitute them and
do not depend on what the host has installed.

Heavy optional libraries are never imported into this process. Mitsuba is
located with :func:`importlib.util.find_spec`, which does not execute the
package, and its import is then tried in a child interpreter so that a broken
installation cannot crash or slow down the caller beyond the probe timeout. The
child runs with ``-P`` so modules in the working directory are never imported.

Output from external commands is bounded: at most :data:`MAX_CAPTURED_CHARS`
characters of each stream are kept, and every detail and version string is
truncated, so a misbehaving tool cannot flood the report.
"""

import importlib.util
import json
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from orss import __version__

__all__ = [
    "MAX_CAPTURED_CHARS",
    "MAX_DETAIL_CHARS",
    "MAX_VERSION_CHARS",
    "MINIMUM_PYTHON",
    "PROBE_SENTINEL",
    "REPORT_SCHEMA_VERSION",
    "CommandResult",
    "ComponentStatus",
    "EnvironmentReport",
    "HostInfo",
    "Probes",
    "check_cuda",
    "check_h5py",
    "check_libradtran",
    "check_mitsuba",
    "check_python",
    "collect_report",
    "module_is_findable",
    "run_command",
]

MINIMUM_PYTHON: tuple[int, int] = (3, 12)
"""Oldest Python (major, minor) that ORSS supports."""

REPORT_SCHEMA_VERSION = 1
"""Version of the dictionary layout returned by :meth:`EnvironmentReport.to_dict`."""

MITSUBA_PROBE_TIMEOUT_S = 60.0
NVIDIA_SMI_TIMEOUT_S = 15.0

MAX_CAPTURED_CHARS = 64_000
"""Characters kept from each captured stream: the first and last halves."""

MAX_DETAIL_CHARS = 200
"""Longest ``ComponentStatus.detail`` kept; longer text is truncated with an ellipsis."""

MAX_VERSION_CHARS = 64
"""Longest ``ComponentStatus.version`` kept."""

PROBE_SENTINEL = "ORSS_PROBE:"
"""Prefix of the one stdout line the Mitsuba probe's result is read from."""

# Run in a child interpreter (with -P, so the working directory is not on sys.path). Prints one
# sentinel-prefixed JSON line, so other output from Mitsuba's import or atexit hooks is ignored.
_MITSUBA_PROBE = f"""\
import importlib.util, json
if importlib.util.find_spec('mitsuba') is None:
    result = {{'installed': False}}
else:
    import mitsuba
    result = {{
        'installed': True,
        'version': str(mitsuba.__version__),
        'variants': [str(v) for v in mitsuba.variants()],
    }}
print({PROBE_SENTINEL!r} + json.dumps(result), flush=True)
"""

_DRIVER_VERSION = re.compile(r"\d+(\.\d+)+")


@dataclass(frozen=True, slots=True)
class CommandResult:
    """Outcome of running an external command.

    ``returncode`` is ``None`` when the command could not be started or timed
    out; ``stderr`` then holds the reason.
    """

    returncode: int | None
    stdout: str
    stderr: str


def _bound_stream(text: str, limit: int = MAX_CAPTURED_CHARS) -> str:
    """Keep the first and last ``limit // 2`` characters of ``text``."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half} characters omitted ...]\n{text[-half:]}"


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "\u2026"


type ModuleFinder = Callable[[str], bool]
type ExecutableFinder = Callable[[str], str | None]
type CommandRunner = Callable[[Sequence[str], float], CommandResult]


def run_command(args: Sequence[str], timeout_s: float) -> CommandResult:
    """Run ``args`` without a shell and capture its output as UTF-8 text.

    Never raises for a missing executable, a non-zero exit or a timeout; those
    are reported in the returned :class:`CommandResult`.
    """
    if not args:
        return CommandResult(None, "", "empty command")
    try:
        completed = subprocess.run(  # noqa: S603 - fixed argument lists, no shell
            list(args),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return CommandResult(None, "", f"timed out after {timeout_s:g} s")
    except (OSError, ValueError) as exc:
        return CommandResult(None, "", str(exc) or type(exc).__name__)
    return CommandResult(
        completed.returncode, _bound_stream(completed.stdout), _bound_stream(completed.stderr)
    )


def module_is_findable(name: str) -> bool:
    """Return whether a top-level module can be found, without importing it."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


@dataclass(frozen=True, slots=True)
class Probes:
    """The side-effecting operations the checks use; replace them in tests."""

    # Factories look the defaults up when a Probes is created, so tests can patch the module.
    find_module: ModuleFinder = field(default_factory=lambda: module_is_findable)
    which: ExecutableFinder = field(default_factory=lambda: shutil.which)
    run: CommandRunner = field(default_factory=lambda: run_command)


@dataclass(frozen=True, slots=True)
class HostInfo:
    """Facts about the running interpreter and operating system."""

    python_version: tuple[int, int, int]
    python_implementation: str
    python_executable: str
    platform: str
    machine: str

    @classmethod
    def current(cls) -> "HostInfo":
        """Describe the interpreter running this code."""
        major, minor, micro = sys.version_info[:3]
        return cls(
            python_version=(major, minor, micro),
            python_implementation=platform.python_implementation(),
            python_executable=sys.executable,
            platform=platform.platform(),
            machine=platform.machine(),
        )


@dataclass(frozen=True, slots=True)
class ComponentStatus:
    """Whether one component is available, and a one-line human-readable detail.

    ``detail`` and ``version`` are truncated to :data:`MAX_DETAIL_CHARS` and
    :data:`MAX_VERSION_CHARS` on construction.
    """

    name: str
    required: bool
    available: bool
    detail: str
    version: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "detail", _truncate(self.detail, MAX_DETAIL_CHARS))
        if self.version is not None:
            object.__setattr__(self, "version", _truncate(self.version, MAX_VERSION_CHARS))


@dataclass(frozen=True, slots=True)
class EnvironmentReport:
    """Everything ``orss doctor`` reports."""

    orss_version: str
    host: HostInfo
    components: tuple[ComponentStatus, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        """True when every required component is available."""
        return all(c.available for c in self.components if c.required)

    @property
    def missing_required(self) -> tuple[str, ...]:
        """Names of required components that are not available."""
        return tuple(c.name for c in self.components if c.required and not c.available)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable dictionary (layout version ``schema_version``)."""
        return {
            "schema_version": REPORT_SCHEMA_VERSION,
            "ok": self.ok,
            "orss_version": self.orss_version,
            "python": {
                "version": _format_version(self.host.python_version),
                "implementation": self.host.python_implementation,
                "executable": self.host.python_executable,
            },
            "platform": {"platform": self.host.platform, "machine": self.host.machine},
            "components": [
                {
                    "name": c.name,
                    "required": c.required,
                    "available": c.available,
                    "version": c.version,
                    "detail": c.detail,
                }
                for c in self.components
            ],
        }


def _format_version(version: Sequence[int]) -> str:
    return ".".join(str(part) for part in version)


def _last_line(text: str) -> str:
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    return lines[-1] if lines else ""


def _failure_reason(result: CommandResult) -> str:
    reason = _last_line(result.stderr) or _last_line(result.stdout)
    if result.returncode is None:
        return reason or "could not run"
    return f"exit code {result.returncode}" + (f": {reason}" if reason else "")


def check_python(
    version: tuple[int, int, int], minimum: tuple[int, int] = MINIMUM_PYTHON
) -> ComponentStatus:
    """Check that the interpreter is at least ``minimum`` (required component)."""
    text = _format_version(version)
    available = version[:2] >= minimum
    detail = (
        f"Python {text}"
        if available
        else f"Python {text} is too old; ORSS needs >= {_format_version(minimum)}"
    )
    return ComponentStatus(
        "Python", required=True, available=available, detail=detail, version=text
    )


def _probe_payload(stdout: str) -> object:
    """Decode the last sentinel-prefixed line of ``stdout``; ``None`` if there is none."""
    for line in reversed(stdout.splitlines()):
        if line.startswith(PROBE_SENTINEL):
            try:
                return json.loads(line.removeprefix(PROBE_SENTINEL))
            except ValueError:
                return None
    return None


def check_mitsuba(probes: Probes, python_executable: str) -> ComponentStatus:
    """Check that Mitsuba 3 is installed and importable (optional component).

    The import is attempted in a child interpreter (``python_executable -P``) so
    this process never loads Mitsuba and modules in the working directory are
    never used in its place.
    """
    name = "Mitsuba 3"
    not_installed = ComponentStatus(name, False, False, "Python package 'mitsuba' is not installed")
    if not probes.find_module("mitsuba"):
        return not_installed
    result = probes.run([python_executable, "-P", "-c", _MITSUBA_PROBE], MITSUBA_PROBE_TIMEOUT_S)
    if result.returncode != 0:
        return ComponentStatus(
            name, False, False, f"installed but import failed ({_failure_reason(result)})"
        )
    payload = _probe_payload(result.stdout)
    if not isinstance(payload, dict):
        return ComponentStatus(name, False, False, "installed but the import probe gave no version")
    if payload.get("installed") is False:
        return not_installed
    version, variants = payload.get("version"), payload.get("variants")
    if version is None or not isinstance(variants, list):
        return ComponentStatus(name, False, False, "installed but the import probe gave no version")
    variants = [str(v) for v in variants]
    detail = f"variants: {', '.join(variants)}" if variants else "no variants reported"
    return ComponentStatus(name, False, True, detail, version=str(version))


def check_libradtran(probes: Probes) -> ComponentStatus:
    """Check that libRadtran's ``uvspec`` executable is on PATH (optional component)."""
    path = probes.which("uvspec")
    if path is None:
        return ComponentStatus("libRadtran (uvspec)", False, False, "'uvspec' not found on PATH")
    return ComponentStatus("libRadtran (uvspec)", False, True, path)


def _parse_gpu_line(line: str) -> tuple[str, str] | None:
    """Return ``(name, driver)`` for a ``name, driver_version`` CSV line, else ``None``.

    Headers, error messages and anything without a numeric dotted driver version
    are not GPUs.
    """
    fields = [part.strip() for part in line.split(",")]
    if len(fields) != 2:
        return None
    gpu_name, driver = fields
    if not gpu_name or _DRIVER_VERSION.fullmatch(driver) is None:
        return None
    return gpu_name, driver


def check_cuda(probes: Probes) -> ComponentStatus:
    """Check for an NVIDIA CUDA device via ``nvidia-smi`` (optional component).

    Available means ``nvidia-smi`` is on PATH, exits 0 and prints at least one
    ``name, driver_version`` line with a numeric driver version. The reported
    version is the first GPU's driver.
    """
    name = "CUDA device"
    path = probes.which("nvidia-smi")
    if path is None:
        return ComponentStatus(name, False, False, "'nvidia-smi' not found on PATH")
    result = probes.run(
        [path, "--query-gpu=name,driver_version", "--format=csv,noheader"], NVIDIA_SMI_TIMEOUT_S
    )
    if result.returncode != 0:
        return ComponentStatus(name, False, False, f"nvidia-smi failed ({_failure_reason(result)})")
    gpus = [gpu for gpu in map(_parse_gpu_line, result.stdout.splitlines()) if gpu is not None]
    if not gpus:
        return ComponentStatus(name, False, False, "nvidia-smi listed no GPUs")
    names = "; ".join(gpu_name for gpu_name, _ in gpus)
    return ComponentStatus(name, False, True, names, version=gpus[0][1])


def check_h5py(probes: Probes) -> ComponentStatus:
    """Whether NetCDF-4 files (a measured solar spectrum) can be read (optional component)."""
    name = "h5py (measured sun)"
    if probes.find_module("h5py"):
        return ComponentStatus(name, False, True, "the 'solar' extra is installed")
    return ComponentStatus(name, False, False, "not installed: the 'solar' extra")


def collect_report(probes: Probes | None = None, host: HostInfo | None = None) -> EnvironmentReport:
    """Run every check and return the report. Arguments default to the real machine."""
    probes = probes or Probes()
    host = host or HostInfo.current()
    components = (
        check_python(host.python_version),
        check_mitsuba(probes, host.python_executable),
        check_libradtran(probes),
        check_cuda(probes),
        check_h5py(probes),
    )
    return EnvironmentReport(orss_version=__version__, host=host, components=components)
