"""Smoke test of a finished download, on macOS, Linux and Windows (WP-2.14f, ADR-0008, 6.2).

``python scripts/smoke_release.py ARCHIVE --expect-version V [--expect-sha256 HEX]``
``[--isolate none] [--work DIR]``

It compares the archive with ``ARCHIVE.sha256`` (and ``HEX``, the sum the build stated), unpacks
it into a path with spaces, refuses links that leave the folder, cuts the network, and uses what
is inside with an empty home: the notices name every installed package, ``orss --version``, a
preview of the car park with the compiled core (``ORSS_CORE=rust``, which refuses to run without
it) against ``smoke_reference.json``, and ``orss-studio`` answers, serves its page and quits.
Nothing may be written into the folder.

A ``.dmg`` (macOS) is mounted and ``ORSS.app`` copied out of it, as a user does; the checks above
Before anything runs, the application is started inside the image, where it must answer within
a minute (:func:`check_image_start`). Then the checks above run on the folder inside the copy, and
the application is checked itself (:func:`check_app`): its signature, a start by its executable, a
second start, a quit after which nothing runs, and what it says when it is broken.

Only the standard library, and nothing newer than Python 3.10 (the system Python of a build
machine runs it); what needs NumPy runs in the folder's own Python.

The network is cut, not merely pointed at a dead proxy: on macOS by ``sandbox-exec``, on Linux
by a network namespace with only loopback (``sudo -n unshare``), on Windows by a firewall rule
that blocks the folder's ``python.exe`` (needs an administrator). A probe first reaches an
address outside without the isolation (else the test could prove nothing and fails), then must
fail to reach it inside. ``--isolate none`` says that the network is left as it is.

``--write-reference`` writes the reference from this run instead of comparing with it.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import plistlib
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

REFERENCE = Path(__file__).resolve().parent / "smoke_reference.json"
EXAMPLE = "car_park_demo.run.yaml"
#: The folder the archive is unpacked into: spaces and letters outside ASCII (ADR-0008, 6.2).
PLACE = "smoke tést folder"
#: Credits that the run must write (the data that came with the download).
CREDITS = (
    "TSIS-1 Hybrid Solar Reference Spectrum",
    "Gas absorption table calculated by ORSS (data-v1)",
    "USGS Spectral Library",
)
NOTICE_FILES = ("LICENSE", "NOTICE", "THIRD-PARTY-NOTICES.txt", "COMMIT.txt")
NOTICE_WORDS = ("CPython", "numpy", "Data that comes with ORSS")
#: Where a probe tries to connect, which must fail: a public DNS resolver, by number.
OUTSIDE = ("1.1.1.1", 443)
_PROXIES = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy")
_RULE = "orss-smoke-test-no-network"
_DEVELOPER_TOOLS = (
    "/usr/bin/python3",
    "/usr/bin/git",
    "/usr/bin/clang",
    "/usr/bin/cc",
    "/usr/bin/xcrun",
    "/usr/bin/xcode-select",
    "/usr/bin/make",
)
#: The longest a command of the folder may take; then it and what it started are ended.
RUN_LIMIT_S = 300.0
#: The first start from the disk image must answer within this (187 s with an LZMA image).
IMAGE_START_LIMIT_S = 60.0
#: Packages the notices do not list: ORSS itself.
_OURS = ("orss", "orss-core")
_MEANS = """
import json, sys
import numpy as np
from orss.io import read_zarr

layer = read_zarr(sys.argv[1])["radiance"]
values = np.asarray(layer[...], dtype=np.float64)
print(json.dumps({"centre_nm": [float(w) for w in layer.bands.centre_nm],
                  "shape": list(values.shape),
                  "mean": [float(m) for m in values.mean(axis=(0, 1))]}))
"""


class SmokeError(Exception):
    """The download does not work."""


class SmokeTimeoutError(SmokeError):
    """A program was not done in time."""


def say(text: str) -> None:
    sys.stdout.write(f"smoke: {text}\n")
    sys.stdout.flush()


# ------------------------------------------------------------------ pure checks


def verify_archive(archive: Path, expected: str = "") -> None:
    """``archive`` against the ``.sha256`` beside it, and against ``expected`` if given."""
    stated = archive.with_name(archive.name + ".sha256")
    if not stated.is_file():
        raise SmokeError(f"{stated.name} is missing beside the archive")
    digest = hashlib.sha256()
    with archive.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    if stated.read_text(encoding="utf-8").split() != [digest.hexdigest(), archive.name]:
        raise SmokeError(f"{archive.name} does not have the SHA-256 of {stated.name}")
    if expected and digest.hexdigest() != expected:
        raise SmokeError(f"{archive.name} is not the file the build made: {digest.hexdigest()}")


def unpack(archive: Path, target: Path) -> Path:
    """The folder ``orss`` of ``archive``, unpacked below ``target``."""
    target.mkdir(parents=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as packed:
            for name in packed.namelist():
                if name.startswith("/") or ".." in name.split("/") or ":" in name:
                    raise SmokeError(f"{archive.name}: unsafe name {name!r}")
            packed.extractall(target)  # noqa: S202 - names checked above
    else:
        with tarfile.open(archive) as packed:
            if hasattr(tarfile, "tar_filter"):
                packed.extractall(target, filter="tar")
            else:  # an old Python: the archive is our own and its checksum was compared
                packed.extractall(target)  # noqa: S202
    folder = target / "orss"
    if not folder.is_dir() or [p.name for p in target.iterdir()] != ["orss"]:
        raise SmokeError(f"{archive.name} does not hold one folder 'orss'")
    check_links(folder)
    return folder


def unpack_image(image: Path, target: Path, mount: Path) -> Path:
    """Mount ``image`` at ``mount`` (left mounted) and copy ``ORSS.app`` to ``target``, as a
    drag in Finder does. Returns the copy."""
    target.mkdir(parents=True)
    mount.mkdir()
    run(
        "mount the disk image",
        [
            "hdiutil",
            "attach",
            "-readonly",
            "-nobrowse",
            "-noautoopen",
            "-mountpoint",
            str(mount),
            str(image),
        ],
        dict(os.environ),
        target,
    )
    link = mount / "Applications"
    if not link.is_symlink() or str(link.readlink()) != "/Applications":
        raise SmokeError("the image has no link to Applications")
    if missing := [n for n in NOTICE_FILES if n != "COMMIT.txt" and not _licence(mount, n)]:
        raise SmokeError(f"the image does not show {missing}")
    if unsigned(mount / "ORSS.app") and not (mount / "Read me first.txt").is_file():
        raise SmokeError("the image of an unsigned application says nothing about it")
    app = target / "ORSS.app"
    run(
        "copy the application",
        ["ditto", str(mount / "ORSS.app"), str(app)],
        dict(os.environ),
        target,
    )
    check_links(app)
    return app


def _licence(mount: Path, name: str) -> bool:
    return (mount / "Licences" / name).is_file()


def unsigned(app: Path) -> bool:
    """Whether nobody's identity signed ``app``: not at all, or ad hoc."""
    done = subprocess.run(  # noqa: S603
        ["codesign", "--display", "--verbose=2", str(app)],  # noqa: S607
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return done.returncode != 0 or "Signature=adhoc" in done.stderr


def detach(mount: Path) -> None:
    subprocess.run(  # noqa: S603
        ["hdiutil", "detach", "-force", str(mount)],  # noqa: S607
        capture_output=True,
        check=False,
    )


def check_links(folder: Path) -> None:
    """Refuse a symbolic link that is absolute or points out of the folder."""
    inside = folder.resolve()
    for directory, subfolders, files in os.walk(folder):
        for name in (*subfolders, *files):
            path = Path(directory, name)
            if not path.is_symlink():
                continue
            goal = path.readlink()
            if goal.is_absolute() or not path.resolve().is_relative_to(inside):
                relative = path.relative_to(folder).as_posix()
                raise SmokeError(f"the link {relative} leaves the folder: {goal}")


def check_notices(folder: Path) -> None:
    for name in NOTICE_FILES:
        if not (folder / name).is_file():
            raise SmokeError(f"{name} is not in the folder")
    text = (folder / "THIRD-PARTY-NOTICES.txt").read_text(encoding="utf-8", errors="replace")
    if missing := [word for word in NOTICE_WORDS if word not in text]:
        raise SmokeError(f"THIRD-PARTY-NOTICES.txt does not name {missing}")
    installed = installed_packages(folder)
    if absent := [name for name in _OURS if name not in installed]:
        raise SmokeError(f"not installed in the folder: {absent}")
    lines = text.splitlines()
    unnamed = [
        f"{name} {version}"
        for name, version in sorted(installed.items())
        if name not in _OURS
        and not any(line.startswith(f"  {name} {version}  [") for line in lines)
    ]
    if unnamed:
        raise SmokeError(f"THIRD-PARTY-NOTICES.txt does not list {unnamed}")


def installed_packages(folder: Path) -> dict[str, str]:
    """Name and version of every package installed in the folder, from its ``*.dist-info``."""
    found = {}
    for pattern in ("python/lib/python*/site-packages", "python/Lib/site-packages"):
        for site in folder.glob(pattern):
            for package in metadata.distributions(path=[str(site)]):
                found[package.metadata["Name"]] = package.version
    return found


def offsets(found: dict[str, object], reference: dict[str, object]) -> list[float]:
    """How far each band's mean is from the reference, relative to the reference."""
    means, expected = found["mean"], reference["mean"]
    assert isinstance(means, list)  # noqa: S101
    assert isinstance(expected, list)  # noqa: S101
    return [abs(a - b) / abs(b) for a, b in zip(means, expected, strict=False)]


def compare(found: dict[str, object], reference: dict[str, object]) -> list[str]:
    """What differs from the reference, as sentences; empty if nothing does."""
    problems = []
    for key in ("centre_nm", "shape"):
        if found[key] != reference[key]:
            problems.append(f"{key} is {found[key]}, expected {reference[key]}")
    tolerance = reference["relative_tolerance"]
    assert isinstance(tolerance, float)  # noqa: S101 - our own file
    means, expected = found["mean"], reference["mean"]
    assert isinstance(means, list)  # noqa: S101
    assert isinstance(expected, list)  # noqa: S101
    if len(means) != len(expected):
        return [*problems, f"{len(means)} bands, expected {len(expected)}"]
    for band, off in enumerate(offsets(found, reference)):
        value, wanted = means[band], expected[band]
        if not off <= tolerance:  # NaN fails too
            problems.append(f"band {band}: mean {value!r}, expected {wanted!r} ({off:.2%} off)")
    return problems


def snapshot(folder: Path) -> dict[str, tuple[int, int]]:
    found = {}
    for directory, subfolders, files in os.walk(folder):
        for name in (*subfolders, *files):
            path = Path(directory, name)
            info = path.lstat()
            found[path.relative_to(folder).as_posix()] = (info.st_size, info.st_mtime_ns)
    return found


def set_writable(folder: Path, writable: bool) -> None:
    if os.name != "posix":
        return
    for directory, _, files in os.walk(folder):
        for path in (Path(directory), *(Path(directory, name) for name in files)):
            if not path.is_symlink():
                mode = stat.S_IMODE(path.stat().st_mode)
                path.chmod(mode | 0o200 if writable else mode & ~0o222)


def empty_environment(home: Path, temp: Path, system: str = sys.platform) -> dict[str, str]:
    """What ORSS is run with: a home of its own, dead proxies and nothing of the machine's."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        closed = f"http://127.0.0.1:{probe.getsockname()[1]}"
    env = dict.fromkeys(_PROXIES, closed)
    env["HOME"] = str(home)
    env["ORSS_CORE"] = "rust"  # a folder without a working core fails, not falls back
    if system == "win32":
        root = os.environ.get("SystemRoot", r"C:\Windows")  # noqa: SIM112 - Windows' own
        env.update(
            SystemRoot=root,
            windir=root,
            SystemDrive=os.environ.get("SystemDrive", "C:"),  # noqa: SIM112
            ComSpec=os.environ.get("ComSpec", rf"{root}\System32\cmd.exe"),  # noqa: SIM112
            PATH=rf"{root}\System32",
            PATHEXT=".COM;.EXE;.BAT;.CMD",
            USERPROFILE=str(home),
            APPDATA=str(home / "AppData" / "Roaming"),
            LOCALAPPDATA=str(home / "AppData" / "Local"),
            TEMP=str(temp),
            TMP=str(temp),
        )
    return env


def command_line(
    folder: Path, *words: str, system: str = sys.platform, launcher: str = "orss"
) -> list[str] | str:
    """How a launcher of the folder (``orss`` or ``orss-studio``) is started with ``words``."""
    if system != "win32":
        return [str(folder / launcher), *words]
    inner = subprocess.list2cmdline([str(folder / f"{launcher}.cmd"), *words])
    # /s: cmd takes off the outer quotes only, whatever is inside
    return f'cmd.exe /d /s /c "{inner}"'


def interpreter(folder: Path, system: str = sys.platform) -> Path:
    if system == "win32":
        return folder / "python" / "python.exe"
    (found,) = folder.glob("python/bin/python3.[0-9]*")
    return found


# ------------------------------------------------------------------ the network


def isolation_prefix(system: str, uid: int = 0, gid: int = 0) -> list[str]:
    """The words put before this script's own command line to cut its network."""
    if system == "darwin":
        # outbound only: listening on loopback stays as it is. A rule on the local address
        # would let every connection out.
        profile = (
            "(version 1)(allow default)(deny network-outbound)"
            '(allow network-outbound (remote ip "localhost:*"))'
            "(allow network-outbound (remote unix-socket))"
            # a user without developer tools: what starts one of these fails
            "(deny process-exec "
            + " ".join(f'(literal "{path}")' for path in _DEVELOPER_TOOLS)
            + ' (subpath "/Library/Developer") (subpath "/Applications/Xcode.app"))'
        )
        return ["sandbox-exec", "-p", profile]
    if system == "linux":
        # A network namespace with only loopback; then back to the user who started.
        inner = (
            "ip link set lo up && u=$1 && g=$2 && shift 2 && "
            'exec setpriv --reuid="$u" --regid="$g" --clear-groups -- "$@"'
        )
        return ["sudo", "-n", "unshare", "--net", "--", "sh", "-c", inner, "sh", str(uid), str(gid)]
    return []


def reaches_outside(python: Path, env: dict[str, str]) -> bool:
    """Whether ``python`` can connect to :data:`OUTSIDE` now."""
    code = (
        "import socket, sys\n"
        f"try:\n    socket.create_connection({OUTSIDE!r}, timeout=10)\n"
        "except OSError:\n    sys.exit(0)\n"
        "sys.exit(3)\n"
    )
    done = subprocess.run(  # noqa: S603
        [str(python), "-I", "-B", "-c", code], env=env, timeout=60, check=False
    )
    if done.returncode not in (0, 3):
        raise SmokeError(f"the probe of the network failed with status {done.returncode}")
    return done.returncode == 3


def require_outside(python: Path, env: dict[str, str]) -> None:
    """The control of the probe: without isolation the address must be reached."""
    if not reaches_outside(python, env):
        raise SmokeError(
            f"{OUTSIDE[0]}:{OUTSIDE[1]} is not reached even without isolation, so the test "
            "cannot show that the network is cut"
        )


def probe_network(python: Path, env: dict[str, str]) -> None:
    """Fail if the folder's Python can still reach something outside this computer."""
    if reaches_outside(python, env):
        raise SmokeError("the network is not cut: an address outside was reached")


def _netsh(*words: str) -> None:
    command = ["netsh", "advfirewall", "firewall", *words]
    done = subprocess.run(  # noqa: S603
        command, capture_output=True, text=True, timeout=60, check=False
    )
    if done.returncode:
        raise SmokeError(f"netsh {' '.join(words[:2])} failed: {done.stdout}{done.stderr}")


# ------------------------------------------------------------------ using it


def start(command: list[str] | str, env: dict[str, str], cwd: Path, **more: object) -> Any:
    """``Popen`` in a process group of its own, so that the whole tree can be ended."""
    if sys.platform == "win32":
        more["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        more["start_new_session"] = True
    return subprocess.Popen(  # noqa: S603
        command,
        env=env,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        **more,  # type: ignore[call-overload]
    )


def end_tree(process: Any) -> None:
    """End ``process`` and everything it started."""
    if sys.platform == "win32":
        subprocess.run(  # noqa: S603
            ["taskkill", "/T", "/F", "/PID", str(process.pid)],  # noqa: S607
            capture_output=True,
            check=False,
        )
    else:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=30)


def run(
    what: str,
    command: list[str] | str,
    env: dict[str, str],
    cwd: Path,
    timeout: float = RUN_LIMIT_S,
) -> str:
    started = time.monotonic()
    process = start(
        command,
        env,
        cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
    )
    try:
        out, err = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        end_tree(process)
        process.communicate(timeout=30)  # the pipes, now that nothing holds them
        raise SmokeTimeoutError(f"{what}: not done after {timeout:.0f} s; ended") from None
    except BaseException:
        end_tree(process)
        raise
    say(f"{what}: {time.monotonic() - started:.1f} s")
    if process.returncode:
        raise SmokeError(f"{what}: status {process.returncode}\n{out}{err}")
    return out + err


def simulate(folder: Path, env: dict[str, str], cwd: Path) -> dict[str, object]:
    """A preview of the car park; the mean radiance of each band."""
    (example,) = folder.glob(f"**/orss/examples/{EXAMPLE}")
    out = cwd / "car park"
    # --verbose names where each kind of data came from; without it one short line does not.
    words = ["run", str(example), "--preview", "--verbose", "-o", str(out)]
    said = run("orss run (car park preview)", command_line(folder, *words), env, cwd)
    if said.count("included with the application") < 3:
        raise SmokeError(f"the run did not use the data of the folder:\n{said}")
    (attribution,) = out.rglob("ATTRIBUTION.md")
    credits = attribution.read_text(encoding="utf-8")
    if missing := [word for word in CREDITS if word not in credits]:
        raise SmokeError(f"ATTRIBUTION.md does not credit {missing}")
    (document,) = out.rglob("product.zarr/zarr.json")
    command = [str(interpreter(folder)), "-I", "-B", "-c", _MEANS, str(document.parent)]
    quiet = {**env, "PYTHONDONTWRITEBYTECODE": "1"}
    answer = run("reading the product", command, quiet, cwd, 300)
    found = json.loads(answer.strip().splitlines()[-1])
    assert isinstance(found, dict)  # noqa: S101
    return found


class _Server:
    def __init__(self, command: list[str] | str, env: dict[str, str], cwd: Path, log: Path) -> None:
        self.log = log
        with log.open("w", encoding="utf-8") as sink:
            self.process = start(command, env, cwd, stdout=sink, stderr=sink)

    def text(self) -> str:
        return self.log.read_text(encoding="utf-8", errors="replace")

    def address(self, limit_s: float = 180) -> str:
        end = time.monotonic() + limit_s
        while True:
            found = re.search(r"http://127\.0\.0\.1:\d+/\?token=\S+", self.text())
            if found:
                return found.group()
            if self.process.poll() is not None or time.monotonic() > end:
                raise SmokeError(f"orss studio printed no address:\n{self.text()}")
            time.sleep(0.2)

    def stop(self) -> None:
        """End what is left of the Studio and what it started."""
        end_tree(self.process)


def visit(address: str) -> tuple[str, dict[str, str]]:
    """Open the Studio's one-time address; the server's base and the headers of the session."""
    # our requests must not go to the dead proxies of the children
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(address, timeout=60) as answer:
        cookie = str(answer.headers["Set-Cookie"]).partition(";")[0]
    base = address.partition("/?")[0]
    headers = {"Cookie": cookie, "Content-Type": "application/json"}
    front = urllib.request.Request(f"{base}/", headers=headers)  # noqa: S310 - our own
    with opener.open(front, timeout=60) as page:
        if b'<div id="root">' not in page.read():
            raise SmokeError("the page of the web app is not the Studio")
    return base, headers


def quit_studio(base: str, headers: dict[str, str]) -> None:
    """What "Quit ORSS" in the Studio does."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    quit_ = urllib.request.Request(  # noqa: S310 - our own server
        f"{base}/api/v1/studio/quit", data=b"{}", method="POST", headers=headers
    )
    with opener.open(quit_, timeout=60) as answer:
        said = json.loads(answer.read())
    if said.get("quit") is not True:
        raise SmokeError(f"the Studio did not agree to quit: {said}")


def use_studio(folder: Path, env: dict[str, str], cwd: Path) -> None:
    """``orss-studio``: an address, the page behind it, one call of the API, a quit."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    words = ["--no-browser", "--port", str(port)]
    started = time.monotonic()
    command = command_line(folder, *words, launcher="orss-studio")
    server = _Server(command, env, cwd, cwd / "studio.log")
    try:
        address = server.address()
        say(f"studio answered after {time.monotonic() - started:.1f} s")
        quit_studio(*visit(address))
        if server.process.wait(timeout=60) != 0:
            raise SmokeError(f"the Studio ended with an error:\n{server.text()}")
    except (urllib.error.URLError, OSError, subprocess.TimeoutExpired) as error:
        raise SmokeError(f"the Studio does not answer: {error}\n{server.text()}") from None
    finally:
        server.stop()


# ------------------------------------------------------------------ the application


def processes_of(path: Path) -> list[str]:
    """The process id and command line of running processes that name ``path``. With
    ``pgrep``: ``ps`` is setuid, which the sandbox that cuts the network does not start."""
    pattern = re.sub(r"([.^$*+?()\[\]{}|\\])", r"\\\1", str(path))
    done = subprocess.run(  # noqa: S603
        ["pgrep", "-lf", pattern],  # noqa: S607
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if done.returncode not in (0, 1):  # 1: none
        raise SmokeError(f"pgrep failed with status {done.returncode}: {done.stderr}")
    return done.stdout.splitlines()


def wait_until_gone(path: Path, limit_s: float = 60) -> None:
    end = time.monotonic() + limit_s
    while left := processes_of(path):
        if time.monotonic() > end:
            for line in left:  # ours: they name the folder of this test
                with contextlib.suppress(ProcessLookupError):
                    os.kill(int(line.split()[0]), signal.SIGKILL)
            raise SmokeError("still running after Quit:\n" + "\n".join(left))
        time.sleep(0.5)


def app_command(app: Path) -> list[str]:
    return [str(app / "Contents" / "MacOS" / "ORSS")]


def app_environment(env: dict[str, str], work: Path, name: str) -> dict[str, str]:
    return {
        **env,
        "ORSS_APP_NO_BROWSER": "1",
        "ORSS_APP_DIALOG_FILE": str(work / f"{name}.dialog"),
        "ORSS_WORKSPACE": str(work / "workspace"),
    }


def dialog(env: dict[str, str]) -> str:
    file = Path(env["ORSS_APP_DIALOG_FILE"])
    return file.read_text(encoding="utf-8") if file.is_file() else ""


def last_address(logs: Path) -> str:
    """The address in the log of the latest start below ``logs`` that names one."""
    for log in sorted(logs.glob("app-*.log"), reverse=True):
        found = re.findall(r"http://127\.0\.0\.1:\d+/\?token=\S+", log.read_text("utf-8"))
        if found:
            return str(found[-1])
    said = "".join(log.read_text("utf-8") for log in sorted(logs.glob("app-*.log")))
    raise SmokeError(f"no address in the logs of {logs}:\n{said}")


def verify_signature(app: Path) -> None:
    run(
        "codesign --verify --deep --strict",
        ["codesign", "--verify", "--deep", "--strict", "--verbose=1", str(app)],
        dict(os.environ),
        app.parent,
    )


def check_app(app: Path, env: dict[str, str], work: Path, version: str) -> None:
    """The application itself: its signature and description, a double-click's program twice,
    Quit, and starts of broken copies."""
    with (app / "Contents" / "Info.plist").open("rb") as stream:
        info = plistlib.load(stream)
    if info["CFBundleShortVersionString"] != version or not info.get("LSUIElement"):
        raise SmokeError(f"Info.plist is not as it should be: {info}")
    say(f"Info.plist: version {version}, macOS {info['LSMinimumSystemVersion']} or later")
    verify_signature(app)
    gatekeeper = subprocess.run(  # noqa: S603
        ["spctl", "--assess", "--type", "execute", "-vv", str(app)],  # noqa: S607
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    say(f"spctl: status {gatekeeper.returncode}: {gatekeeper.stderr.strip()}")

    home = Path(env["HOME"])
    logs = home / "Library" / "Logs" / "ORSS"
    mine = app_environment(env, work, "first")
    started = time.monotonic()
    run("first start of the application", app_command(app), mine, work)
    say(f"the application had the Studio open after {time.monotonic() - started:.1f} s")
    base, headers = visit(last_address(logs))
    if not processes_of(app):
        raise SmokeError("no Studio runs after the start")
    again = app_environment(env, work, "second")
    run("second start of the application", app_command(app), again, work)
    second, _ = visit(last_address(logs))
    if second != base:
        raise SmokeError(f"the second start did not open the running Studio: {base}, {second}")
    if said := dialog(mine) + dialog(again):
        raise SmokeError(f"the application showed a dialog: {said}")
    quit_studio(base, headers)
    wait_until_gone(app)
    say("quit: nothing is left running")

    for name, broken, sentence in (
        ("no launch script", "Contents/Resources/launch.py", "missing or damaged"),
        ("no Python", "Contents/Resources/orss/python/bin/python3", "missing or damaged"),
        ("workspace is a file", "", "could not start"),
    ):
        copy = work / f"broken {name.replace(' ', '-')}" / "ORSS.app"
        copy_to_break(app, copy)
        told = app_environment(env, copy.parent, "broken")
        if broken:
            (copy / broken).unlink()
        else:
            (copy.parent / "workspace").write_text("a file")
        start_application(copy, told, work)
        if sentence not in dialog(told):
            raise SmokeError(f"{name}: no sentence for the user, but {dialog(told)!r}")
        if not broken and "Library/Logs/ORSS/app-" not in dialog(told):
            raise SmokeError(f"{name}: the dialog does not say where the log is")
        wait_until_gone(copy)
        set_writable(copy.parent, True)
        shutil.rmtree(copy.parent)
        say(f"{name}: the user is told")


def copy_to_break(app: Path, copy: Path) -> None:
    """A clone of ``app`` at ``copy`` that can be changed: the checked one is read-only, and a
    clone keeps that."""
    copy.parent.mkdir()
    run("copy to break", ["cp", "-Rc", str(app), str(copy)], dict(os.environ), copy.parent)
    set_writable(copy, True)


def start_application(
    app: Path, env: dict[str, str], cwd: Path, timeout: float = RUN_LIMIT_S
) -> None:
    """Start an application that is expected to fail."""
    try:
        run("start of the application", app_command(app), env, cwd, timeout)
    except SmokeTimeoutError:
        raise
    except SmokeError:
        return
    raise SmokeError(f"{app}: expected the start to fail")


def check_image_start(mount: Path, env: dict[str, str], work: Path) -> None:
    """A double-click inside the disk image, before anything else of the application ran: macOS
    checks a program it has not seen before it starts it, which must not take minutes."""
    image = app_environment(env, work, "image")
    started = time.monotonic()
    start_application(mount / "ORSS.app", image, work, IMAGE_START_LIMIT_S)
    if "Move ORSS to your Applications folder" not in dialog(image):
        raise SmokeError(f"from the disk image it did not say to move it: {dialog(image)!r}")
    wait_until_gone(mount)
    say(
        f"from the read-only image, after {time.monotonic() - started:.1f} s: it says to move it "
        "to Applications, and starts nothing"
    )


def smoke(
    archive: Path,
    work: Path,
    *,
    expect_version: str,
    block: bool,
    reference: Path = REFERENCE,
    write_reference: bool = False,
    expect_sha256: str = "",
) -> None:
    verify_archive(archive, expect_sha256)
    mount = work / "image"
    app = None
    try:
        if archive.suffix == ".dmg":
            app = unpack_image(archive, work / PLACE, mount)
            folder = app / "Contents" / "Resources" / "orss"
        else:
            folder = unpack(archive, work / PLACE)
        check_notices(folder)
        _use(folder, app, mount, work, expect_version, block, reference, write_reference)
    finally:
        if os.path.ismount(mount):
            detach(mount)


def _use(
    folder: Path,
    app: Path | None,
    mount: Path,
    work: Path,
    expect_version: str,
    block: bool,
    reference: Path,
    write_reference: bool,
) -> None:
    """The checks that run what was unpacked."""
    top = app or folder
    home, temp, cwd = work / "home", work / "temp", work / "run here"
    for path in (home, temp, cwd):
        path.mkdir()
    env = empty_environment(home, temp)
    python = interpreter(folder)
    ruled = False
    if app:
        check_image_start(mount, env, work)
    if block and sys.platform == "win32":
        require_outside(python, env)
        _netsh("add", "rule", f"name={_RULE}", "dir=out", "action=block", f"program={python}")
        ruled = True
    try:
        if block:
            probe_network(python, env)
            say("the network is cut")
        else:
            say("the network is NOT cut (--isolate none)")
        set_writable(top, False)
        before = snapshot(top)
        commit = (folder / "COMMIT.txt").read_text(encoding="utf-8", errors="replace")
        say(f"built from {commit.strip()}")
        said = run("orss --version", command_line(folder, "--version"), env, cwd).strip()
        if said != f"orss {expect_version}":
            raise SmokeError(f"orss --version says {said!r}, expected 'orss {expect_version}'")
        found = simulate(folder, env, cwd)
        expected = json.loads(reference.read_text(encoding="utf-8"))
        if not write_reference:
            largest = ", ".join(f"{off:.4%}" for off in offsets(found, expected))
            say(f"largest offset from the reference, by band: {largest}")
        if write_reference:
            old = json.loads(reference.read_text(encoding="utf-8"))
            reference.write_text(
                json.dumps({**old, **found}, indent=2) + "\n", encoding="utf-8", newline="\n"
            )
            say(f"wrote {reference.name}")
        elif problems := compare(found, expected):
            raise SmokeError("the car park differs from the reference:\n" + "\n".join(problems))
        else:
            say("the car park is within the tolerance of the reference")
        use_studio(folder, env, cwd)
        if app:
            check_app(app, env, work, expect_version)
            verify_signature(app)
        after = snapshot(top)
        if after != before:
            changed = sorted(set(before) ^ set(after)) or sorted(
                name for name in before if before[name] != after[name]
            )
            raise SmokeError(f"ORSS wrote into its own folder: {changed[:10]}")
        say("nothing was written into the folder")
    finally:
        set_writable(top, True)
        if ruled:
            _netsh("delete", "rule", f"name={_RULE}")


def main(argv: Sequence[str] | None = None) -> int:
    # said at once, not after a minute of work (the script runs on any system Python)
    if sys.version_info < (3, 10):  # noqa: UP036
        print("smoke: FAILED\nneeds Python 3.10 or later", file=sys.stderr)  # noqa: T201
        return 1
    for stream in (sys.stdout, sys.stderr):
        if reconfigure := getattr(stream, "reconfigure", None):
            reconfigure(encoding="utf-8", errors="replace")
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("archive", type=Path)
    parser.add_argument("--expect-version", required=True)
    parser.add_argument("--expect-sha256", default="", help="the sum the build stated")
    parser.add_argument("--isolate", choices=("auto", "none"), default="auto")
    parser.add_argument("--isolated", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--work", type=Path, help="unpack below this folder and keep it")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--write-reference", action="store_true")
    options = parser.parse_args(arguments)
    block = options.isolate == "auto"
    if block and not options.isolated and sys.platform in ("darwin", "linux"):
        try:
            require_outside(Path(sys.executable), dict(os.environ))
        except SmokeError as error:
            print(f"smoke: FAILED\n{error}", file=sys.stderr)  # noqa: T201
            return 1
        uid, gid = os.getuid(), os.getgid()
        prefix = isolation_prefix(sys.platform, uid, gid)
        script = [sys.executable, str(Path(__file__).resolve()), *arguments, "--isolated"]
        return subprocess.run([*prefix, *script], check=False).returncode  # noqa: S603
    started = time.monotonic()
    work = Path(options.work) if options.work else Path(tempfile.mkdtemp(prefix="orss-smoke-"))
    work.mkdir(parents=True, exist_ok=True)
    try:
        smoke(
            options.archive.resolve(),
            work.resolve(),
            expect_version=options.expect_version,
            block=block,
            reference=options.reference.resolve(),
            write_reference=options.write_reference,
            expect_sha256=options.expect_sha256,
        )
    except SmokeError as error:
        print(f"smoke: FAILED\n{error}", file=sys.stderr)  # noqa: T201
        return 1
    finally:
        if not options.work:
            set_writable(work, True)
            shutil.rmtree(work, ignore_errors=True)
    say(f"passed in {time.monotonic() - started:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
