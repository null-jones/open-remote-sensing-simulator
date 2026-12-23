"""Smoke test of a finished download, on macOS, Linux and Windows (WP-2.14f, ADR-0008, 6.2).

``python scripts/smoke_release.py ARCHIVE --expect-version V [--isolate none] [--work DIR]``

It compares the archive with ``ARCHIVE.sha256``, unpacks it into a path with spaces, cuts the
network, and uses what is inside with an empty home: the notices are there, ``orss --version``,
a preview of the car park against ``smoke_reference.json``, the web app answers, serves its
page and quits. Nothing may be written into the folder.

Only the standard library, and nothing newer than Python 3.10 (the system Python of a build
machine runs it); what needs NumPy runs in the folder's own Python.

The network is cut, not merely pointed at a dead proxy: on macOS by ``sandbox-exec``, on Linux
by a network namespace with only loopback (``sudo -n unshare``), on Windows by a firewall rule
that blocks the folder's ``python.exe`` (needs an administrator). A probe then tries to reach
an address outside and fails the run if it succeeds. ``--isolate none`` says that the network
is left as it is.

``--write-reference`` writes the reference from this run instead of comparing with it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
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
from pathlib import Path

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
NOTICE_FILES = ("LICENSE", "NOTICE", "THIRD-PARTY-NOTICES.txt")
NOTICE_WORDS = ("CPython", "numpy", "Data that comes with ORSS")
#: Where a probe tries to connect, which must fail: a public DNS resolver, by number.
OUTSIDE = ("1.1.1.1", 443)
_PROXIES = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy")
_RULE = "orss-smoke-test-no-network"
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


def say(text: str) -> None:
    sys.stdout.write(f"smoke: {text}\n")
    sys.stdout.flush()


# ------------------------------------------------------------------ pure checks


def verify_archive(archive: Path) -> None:
    """``archive`` against the ``.sha256`` beside it."""
    stated = archive.with_name(archive.name + ".sha256")
    if not stated.is_file():
        raise SmokeError(f"{stated.name} is missing beside the archive")
    digest = hashlib.sha256()
    with archive.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    if stated.read_text(encoding="utf-8").split() != [digest.hexdigest(), archive.name]:
        raise SmokeError(f"{archive.name} does not have the SHA-256 of {stated.name}")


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
    return folder


def check_notices(folder: Path) -> None:
    for name in NOTICE_FILES:
        if not (folder / name).is_file():
            raise SmokeError(f"{name} is not in the folder")
    text = (folder / "THIRD-PARTY-NOTICES.txt").read_text(encoding="utf-8")
    if missing := [word for word in NOTICE_WORDS if word not in text]:
        raise SmokeError(f"THIRD-PARTY-NOTICES.txt does not name {missing}")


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
    for band, (value, wanted) in enumerate(zip(means, expected, strict=True)):
        off = abs(value - wanted) / abs(wanted)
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


def command_line(folder: Path, *words: str, system: str = sys.platform) -> list[str] | str:
    """How ``orss`` of the folder is started with ``words``."""
    if system != "win32":
        return [str(folder / "orss"), *words]
    inner = subprocess.list2cmdline([str(folder / "orss.cmd"), *words])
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


def probe_network(python: Path, env: dict[str, str]) -> None:
    """Fail if the folder's Python can still reach something outside this computer."""
    code = (
        "import socket, sys\n"
        f"try:\n    socket.create_connection({OUTSIDE!r}, timeout=5)\n"
        "except OSError:\n    sys.exit(0)\n"
        "sys.exit(3)\n"
    )
    done = subprocess.run(  # noqa: S603
        [str(python), "-I", "-B", "-c", code], env=env, timeout=60, check=False
    )
    if done.returncode == 3:
        raise SmokeError("the network is not cut: an address outside was reached")
    if done.returncode:
        raise SmokeError(f"the probe of the network failed with status {done.returncode}")


def _netsh(*words: str) -> None:
    command = ["netsh", "advfirewall", "firewall", *words]
    done = subprocess.run(  # noqa: S603
        command, capture_output=True, text=True, timeout=60, check=False
    )
    if done.returncode:
        raise SmokeError(f"netsh {' '.join(words[:2])} failed: {done.stdout}{done.stderr}")


# ------------------------------------------------------------------ using it


def run(
    what: str, command: list[str] | str, env: dict[str, str], cwd: Path, timeout: float = 900
) -> str:
    started = time.monotonic()
    done = subprocess.run(  # noqa: S603
        command,
        env=env,
        cwd=cwd,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    say(f"{what}: {time.monotonic() - started:.1f} s")
    if done.returncode:
        raise SmokeError(f"{what}: status {done.returncode}\n{done.stdout}{done.stderr}")
    return done.stdout + done.stderr


def simulate(folder: Path, env: dict[str, str], cwd: Path) -> dict[str, object]:
    """A preview of the car park; the mean radiance of each band."""
    (example,) = folder.glob(f"**/orss/examples/{EXAMPLE}")
    out = cwd / "car park"
    words = ["run", str(example), "--preview", "-o", str(out)]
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
            self.process = subprocess.Popen(  # noqa: S603
                command, env=env, cwd=cwd, stdout=sink, stderr=sink
            )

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
        if self.process.poll() is not None:
            return
        if sys.platform == "win32":  # the batch file's process has children: end all of them
            subprocess.run(  # noqa: S603
                ["taskkill", "/T", "/F", "/PID", str(self.process.pid)],  # noqa: S607
                capture_output=True,
                check=False,
            )
        else:
            self.process.terminate()
        self.process.wait(timeout=30)


def use_studio(folder: Path, env: dict[str, str], cwd: Path) -> None:
    """``orss studio``: an address, the page behind it, one call of the API, a quit."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    words = ["studio", "--no-browser", "--port", str(port)]
    started = time.monotonic()
    server = _Server(command_line(folder, *words), env, cwd, cwd / "studio.log")
    # our requests must not go to the dead proxies of the children
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        address = server.address()
        say(f"studio answered after {time.monotonic() - started:.1f} s")
        with opener.open(address, timeout=60) as answer:
            cookie = str(answer.headers["Set-Cookie"]).partition(";")[0]
        base = address.partition("/?")[0]
        headers = {"Cookie": cookie, "Content-Type": "application/json"}
        front = urllib.request.Request(f"{base}/", headers=headers)  # noqa: S310 - our own
        with opener.open(front, timeout=60) as page:
            if b'<div id="root">' not in page.read():
                raise SmokeError("the page of the web app is not the Studio")
        quit_ = urllib.request.Request(  # noqa: S310 - our own server
            f"{base}/api/v1/studio/quit", data=b"{}", method="POST", headers=headers
        )
        with opener.open(quit_, timeout=60) as answer:
            said = json.loads(answer.read())
        if said.get("quit") is not True:
            raise SmokeError(f"the Studio did not agree to quit: {said}")
        if server.process.wait(timeout=60) != 0:
            raise SmokeError(f"the Studio ended with an error:\n{server.text()}")
    except (urllib.error.URLError, OSError, subprocess.TimeoutExpired) as error:
        raise SmokeError(f"the Studio does not answer: {error}\n{server.text()}") from None
    finally:
        server.stop()


def smoke(
    archive: Path,
    work: Path,
    *,
    expect_version: str,
    block: bool,
    reference: Path = REFERENCE,
    write_reference: bool = False,
) -> None:
    verify_archive(archive)
    folder = unpack(archive, work / PLACE)
    check_notices(folder)
    home, temp, cwd = work / "home", work / "temp", work / "run here"
    for path in (home, temp, cwd):
        path.mkdir()
    env = empty_environment(home, temp)
    python = interpreter(folder)
    ruled = False
    if block and sys.platform == "win32":
        _netsh("add", "rule", f"name={_RULE}", "dir=out", "action=block", f"program={python}")
        ruled = True
    try:
        if block:
            probe_network(python, env)
            say("the network is cut")
        else:
            say("the network is NOT cut (--isolate none)")
        set_writable(folder, False)
        before = snapshot(folder)
        said = run("orss --version", command_line(folder, "--version"), env, cwd).strip()
        if said != f"orss {expect_version}":
            raise SmokeError(f"orss --version says {said!r}, expected 'orss {expect_version}'")
        found = simulate(folder, env, cwd)
        if write_reference:
            old = json.loads(reference.read_text(encoding="utf-8"))
            reference.write_text(
                json.dumps({**old, **found}, indent=2) + "\n", encoding="utf-8", newline="\n"
            )
            say(f"wrote {reference.name}")
        elif problems := compare(found, json.loads(reference.read_text(encoding="utf-8"))):
            raise SmokeError("the car park differs from the reference:\n" + "\n".join(problems))
        else:
            say("the car park is within the tolerance of the reference")
        use_studio(folder, env, cwd)
        after = snapshot(folder)
        if after != before:
            changed = sorted(set(before) ^ set(after)) or sorted(
                name for name in before if before[name] != after[name]
            )
            raise SmokeError(f"ORSS wrote into its own folder: {changed[:10]}")
        say("nothing was written into the folder")
    finally:
        set_writable(folder, True)
        if ruled:
            _netsh("delete", "rule", f"name={_RULE}")


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("archive", type=Path)
    parser.add_argument("--expect-version", required=True)
    parser.add_argument("--isolate", choices=("auto", "none"), default="auto")
    parser.add_argument("--isolated", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--work", type=Path, help="unpack below this folder and keep it")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--write-reference", action="store_true")
    options = parser.parse_args(arguments)
    block = options.isolate == "auto"
    if block and not options.isolated and sys.platform in ("darwin", "linux"):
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
