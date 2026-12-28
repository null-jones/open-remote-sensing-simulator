"""WP-2.14f: the checks of a release (scripts/release.py) and the parts of the smoke test
(scripts/smoke_release.py) that need no built download."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(f"rc_{name}", _ROOT / "scripts" / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


release = _script("release")
smoke = _script("smoke_release")


# --------------------------------------------------------------------------- version


def _project(tmp_path: Path, version: str, changelog: str | None = None) -> Path:
    (tmp_path / "src" / "orss").mkdir(parents=True)
    (tmp_path / "src" / "orss" / "__init__.py").write_text(f'__version__ = "{version}"\n')
    if changelog is not None:
        (tmp_path / "CHANGELOG.md").write_text(changelog)
    return tmp_path


def test_the_version_is_that_of_the_code(tmp_path: Path) -> None:
    root = _project(tmp_path, "0.1.0.dev0")
    release.check_version("0.1.0.dev0", publish=False, root=root)
    with pytest.raises(release.ReleaseError, match=r"the code is version 0\.1\.0\.dev0"):
        release.check_version("0.1.0", publish=False, root=root)


@pytest.mark.parametrize("text", ["v0.1.0", "0.1", "0.1.0; rm -rf /", "0.1.0\n", "$(x)", ""])
def test_what_is_no_version_is_refused(tmp_path: Path, text: str) -> None:
    root = _project(tmp_path, "0.1.0")
    with pytest.raises(release.ReleaseError, match="is not a version"):
        release.check_version(text, publish=False, root=root)


@pytest.mark.parametrize(
    ("version", "ref", "changelog", "problem"),
    [
        ("0.1.0", "refs/heads/feature", "## 0.1.0\n\nx\n", "from main only"),
        ("0.1.0.dev0", "refs/heads/main", "## 0.1.0.dev0\n\nx\n", "development version"),
        ("0.1.0", "refs/heads/main", None, r"CHANGELOG\.md is missing"),
        ("0.1.0", "refs/heads/main", "## 0.1.0\n\n## 0.0.1\n\nold\n", "no entry"),
        ("0.1.0", "refs/heads/main", "## 0.1.01\n\nx\n", "no entry"),
    ],
)
def test_a_release_that_is_drafted_wants_more(
    tmp_path: Path, version: str, ref: str, changelog: str | None, problem: str
) -> None:
    root = _project(tmp_path, version, changelog)
    release.check_version(version, publish=False, ref=ref, root=root)
    with pytest.raises(release.ReleaseError, match=problem):
        release.check_version(version, publish=True, ref=ref, root=root)


@pytest.mark.parametrize("heading", ["## 0.1.0", "## [0.1.0] - 2027-01-04", "## v0.1.0"])
def test_the_changelog_entry_is_the_text_of_the_page(
    tmp_path: Path, heading: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(release, "open_licence_gaps", dict)
    root = _project(tmp_path, "0.1.0", f"# Changes\n\n{heading}\n\n- first\n\n## 0.0.1\n\n- old\n")
    release.check_version("0.1.0", publish=True, ref="refs/heads/main", root=root)
    assert release.changelog_entry("0.1.0", root) == "- first"
    page = release.notes("0.1.0", root)
    assert page.startswith("Pre-alpha.")
    assert page.endswith("- first\n")


def test_the_version_of_this_checkout_is_accepted_for_a_rehearsal() -> None:
    assert release.main(["version", "--expect", release.code_version()]) == 0
    assert release.main(["version", "--expect", "99.0.0"]) == 1


# --------------------------------------------------------------------------- assemble


def _downloads(folder: Path) -> Path:
    folder.mkdir()
    for name in (*release.ARCHIVES, release.SOURCE_ARCHIVE):
        (folder / name).write_bytes(name.encode())
        digest = hashlib.sha256(name.encode()).hexdigest()
        (folder / f"{name}.sha256").write_text(f"{digest}  {name}\n")
    return folder


def test_assemble_writes_the_sums_of_the_three_downloads(tmp_path: Path) -> None:
    folder = _downloads(tmp_path / "r")
    sums = release.assemble(folder)
    released = (*release.ARCHIVES, release.SOURCE_ARCHIVE)
    assert sums.read_text().splitlines() == [
        f"{hashlib.sha256(name.encode()).hexdigest()}  {name}" for name in released
    ]
    assert sorted(p.name for p in folder.iterdir()) == sorted((*released, "SHA256SUMS"))


@pytest.mark.parametrize("fault", ["changed", "missing", "extra", "no_sum"])
def test_assemble_refuses_what_is_not_the_three_downloads(tmp_path: Path, fault: str) -> None:
    folder = _downloads(tmp_path / "r")
    name = release.ARCHIVES[1]
    if fault == "changed":
        (folder / name).write_bytes(b"other")
    elif fault == "missing":
        (folder / name).unlink()
    elif fault == "extra":
        (folder / "ORSS-other.zip").write_bytes(b"")
    else:
        (folder / f"{name}.sha256").unlink()
    with pytest.raises(release.ReleaseError):
        release.assemble(folder)
    assert not (folder / "SHA256SUMS").exists()


def test_without_windows_there_is_no_windows_file_and_the_page_says_so(tmp_path: Path) -> None:
    folder = _downloads(tmp_path / "r")
    with pytest.raises(release.ReleaseError, match=r"not expected \['ORSS-windows"):
        release.assemble(folder, windows=False)
    (folder / release.WINDOWS_ARCHIVE).unlink()
    (folder / f"{release.WINDOWS_ARCHIVE}.sha256").unlink()
    with pytest.raises(release.ReleaseError, match="missing"):
        release.assemble(folder)
    sums = release.assemble(folder, windows=False).read_text()
    assert "windows" not in sums
    assert len(sums.splitlines()) == 3  # two downloads and the source
    root = _project(tmp_path / "p", "0.1.0", "## 0.1.0\n\n- first\n")
    assert release.NO_WINDOWS in release.notes("0.1.0", root, windows=False)
    assert release.NO_WINDOWS not in release.notes("0.1.0", root)


@pytest.mark.parametrize("lost", ["ORSS-libquadmath-source.tar.xz", ".sha256", "changed"])
def test_no_release_without_the_source_of_libquadmath(tmp_path: Path, lost: str) -> None:
    """WP-2.14q: the LGPL's source goes beside the downloads, or there is no release."""
    folder = _downloads(tmp_path / "r")
    source = folder / release.SOURCE_ARCHIVE
    if lost == "changed":
        source.write_bytes(b"other")
    elif lost == ".sha256":
        (folder / f"{source.name}.sha256").unlink()
    else:
        source.unlink()
    for windows in (True, False):
        with pytest.raises(release.ReleaseError):
            release.assemble(folder, windows=windows)
    assert not (folder / "SHA256SUMS").exists()


def test_the_source_is_the_one_the_notices_name_and_the_page_mentions_it(tmp_path: Path) -> None:
    assert release.SOURCE_ARCHIVE == _script("notices").SOURCE_ARCHIVE
    assert release.SOURCE_ARCHIVE == _script("build_release").SOURCE_ARCHIVE
    root = _project(tmp_path, "0.1.0", "## 0.1.0\n\n- first\n")
    assert release.SOURCE_ARCHIVE in release.notes("0.1.0", root)


def test_the_changelog_of_this_checkout_has_an_unreleased_part() -> None:
    assert release.changelog_entry("Unreleased")


# --------------------------------------------------------------------------- the smoke test


def test_an_archive_is_compared_with_its_checksum(tmp_path: Path) -> None:
    archive = tmp_path / "a.tar.gz"
    archive.write_bytes(b"abc")
    with pytest.raises(smoke.SmokeError, match="is missing"):
        smoke.verify_archive(archive)
    build = _script("build_release")
    build.write_checksum(archive)  # what the build writes is what the test reads
    smoke.verify_archive(archive)
    archive.write_bytes(b"abd")
    with pytest.raises(smoke.SmokeError, match="does not have"):
        smoke.verify_archive(archive)


def _packed(tmp_path: Path, kind: str, names: list[str]) -> Path:
    source = tmp_path / "file"
    source.write_text("x")
    if kind == "zip":
        archive = tmp_path / "a.zip"
        with zipfile.ZipFile(archive, "w") as packed:
            for name in names:
                packed.writestr(name, "x")
    else:
        archive = tmp_path / "a.tar.gz"
        with tarfile.open(archive, "w:gz") as packed:
            for name in names:
                packed.add(source, arcname=name)
    return archive


@pytest.mark.parametrize("kind", ["zip", "tar"])
def test_one_folder_orss_is_unpacked_into_a_path_with_spaces(tmp_path: Path, kind: str) -> None:
    archive = _packed(tmp_path, kind, ["orss/LICENSE"])
    folder = smoke.unpack(archive, tmp_path / "work" / smoke.PLACE)
    assert " " in str(folder)
    assert not str(folder).isascii()
    assert (folder / "LICENSE").read_text() == "x"


@pytest.mark.parametrize("kind", ["zip", "tar"])
def test_an_archive_with_more_than_the_folder_is_refused(tmp_path: Path, kind: str) -> None:
    archive = _packed(tmp_path, kind, ["orss/a", "other"])
    with pytest.raises(smoke.SmokeError, match="one folder"):
        smoke.unpack(archive, tmp_path / "work")


@pytest.mark.parametrize("name", ["../x", "/etc/x", "orss/../../x", "C:/x"])
def test_an_unsafe_name_in_a_zip_is_refused(tmp_path: Path, name: str) -> None:
    archive = _packed(tmp_path, "zip", [name])
    with pytest.raises(smoke.SmokeError, match="unsafe"):
        smoke.unpack(archive, tmp_path / "work")


def _install(folder: Path, *names: str) -> None:
    for name in names:
        info = folder / "python" / "lib" / "python3.12" / "site-packages" / f"{name}-1.0.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Name: {name}\nVersion: 1.0\n\nName: not-this\n")


def test_the_notices_must_be_there_and_name_what_is_inside(tmp_path: Path) -> None:
    for name in smoke.NOTICE_FILES:
        (tmp_path / name).write_text(" ".join(smoke.NOTICE_WORDS))
    _install(tmp_path, "orss", "orss-core")
    smoke.check_notices(tmp_path)
    _install(tmp_path, "made-up")
    with pytest.raises(smoke.SmokeError, match=r"does not list \['made-up 1\.0'\]"):
        smoke.check_notices(tmp_path)
    notices = tmp_path / "THIRD-PARTY-NOTICES.txt"
    notices.write_text(notices.read_text() + "\n  made-up 1.0  [MIT]\n")
    smoke.check_notices(tmp_path)
    (tmp_path / "THIRD-PARTY-NOTICES.txt").write_text("CPython numpy")
    with pytest.raises(smoke.SmokeError, match="Data that comes with ORSS"):
        smoke.check_notices(tmp_path)
    (tmp_path / "NOTICE").unlink()
    with pytest.raises(smoke.SmokeError, match="NOTICE is not"):
        smoke.check_notices(tmp_path)


_REFERENCE = {"centre_nm": [500.0], "shape": [2, 2, 1], "mean": [0.1], "relative_tolerance": 0.01}


@pytest.mark.parametrize(
    ("mean", "good"), [(0.1, True), (0.1009, True), (0.1011, False), (float("nan"), False)]
)
def test_the_means_are_compared_with_a_relative_tolerance(mean: float, good: bool) -> None:
    found = {"centre_nm": [500.0], "shape": [2, 2, 1], "mean": [mean]}
    assert (smoke.compare(found, _REFERENCE) == []) is good


@pytest.mark.parametrize(
    "found",
    [
        {"centre_nm": [501.0], "shape": [2, 2, 1], "mean": [0.1]},
        {"centre_nm": [500.0], "shape": [2, 3, 1], "mean": [0.1]},
        {"centre_nm": [500.0], "shape": [2, 2, 1], "mean": []},
    ],
)
def test_another_product_differs(found: dict[str, Any]) -> None:
    assert smoke.compare(found, _REFERENCE)


def test_the_reference_is_of_the_example_the_test_runs() -> None:
    reference = json.loads(smoke.REFERENCE.read_text("utf-8"))
    assert (_ROOT / "examples" / smoke.EXAMPLE).is_file()
    assert reference["relative_tolerance"] > 0
    bands = len(reference["centre_nm"])
    assert bands > 0
    assert len(reference["mean"]) == bands
    assert reference["shape"][-1] == bands


def test_windows_starts_the_batch_file_through_cmd_with_its_quotes() -> None:
    folder = Path("some folder") / "orss"
    line = smoke.command_line(folder, "run", "a b.yaml", system="win32")
    assert line == f'cmd.exe /d /s /c ""{folder / "orss.cmd"}" run "a b.yaml""'
    assert smoke.command_line(folder, "run", system="linux") == [str(folder / "orss"), "run"]


@pytest.mark.parametrize("system", ["linux", "darwin", "win32"])
def test_the_run_gets_an_empty_home_and_dead_proxies(tmp_path: Path, system: str) -> None:
    env = smoke.empty_environment(tmp_path / "home", tmp_path / "temp", system)
    assert env["HOME"] == str(tmp_path / "home")
    assert env["http_proxy"].startswith("http://127.0.0.1:")
    assert env["HTTPS_PROXY"] == env["http_proxy"]
    assert env["ORSS_CORE"] == "rust"  # without a working core the run fails
    others = [n for n in env if n.startswith(("ORSS_", "PYTHON", "UV_", "CARGO"))]
    assert others == ["ORSS_CORE"]
    if system == "win32":
        assert env["USERPROFILE"] == env["HOME"]
        assert env["TEMP"] == str(tmp_path / "temp")


def test_the_network_is_cut_by_the_system() -> None:
    mac = smoke.isolation_prefix("darwin")
    assert mac[:2] == ["sandbox-exec", "-p"]
    assert "(deny network-outbound)" in mac[2]
    assert "local ip" not in mac[2]  # that rule lets every connection out
    linux = smoke.isolation_prefix("linux", 1001, 121)
    assert linux[:4] == ["sudo", "-n", "unshare", "--net"]
    assert linux[-2:] == ["1001", "121"]
    assert smoke.isolation_prefix("win32") == []  # a firewall rule instead


@pytest.mark.skipif(sys.platform != "darwin", reason="sandbox-exec is of macOS")
def test_on_macos_nothing_outside_is_reached_but_this_computer_is(tmp_path: Path) -> None:
    code = (
        "import socket, sys\n"
        "s = socket.socket(); s.bind(('127.0.0.1', 0)); s.listen()\n"
        "socket.create_connection(s.getsockname(), timeout=5).close()\n"
        "try:\n    socket.create_connection(('1.1.1.1', 443), timeout=5)\n"
        "except PermissionError:\n    sys.exit(0)\n"
        "sys.exit(3)\n"
    )
    command = [*smoke.isolation_prefix("darwin"), sys.executable, "-I", "-c", code]
    done = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stderr


def test_a_snapshot_shows_a_changed_and_a_new_file(tmp_path: Path) -> None:
    (tmp_path / "a").write_text("1")
    before = smoke.snapshot(tmp_path)
    (tmp_path / "a").write_text("12")
    (tmp_path / "b").write_text("1")
    after = smoke.snapshot(tmp_path)
    assert set(after) - set(before) == {"b"}
    assert after["a"] != before["a"]


# --------------------------------------------------------------------------- WP-2.14f review
# The whole of smoke() on a made-up folder, so that what it must notice is tried without a
# build. The made-up programs do what smoke() asks of the real ones, and nothing more.

_ORSS = """#!{python}
import sys, time
from pathlib import Path

args = sys.argv[1:]
if args == ["--version"]:
    print("orss 1.0")
elif args[0] == "run":
    time.sleep({sleep})
    out = Path(args[args.index("-o") + 1])
    (out / "one" / "product.zarr").mkdir(parents=True)
    (out / "one" / "product.zarr" / "zarr.json").write_text("x")
    # As the real one: the places are named only with --verbose.
    print("included with the application\\n" * 3 if "--verbose" in args else "Data: spectra")
    (out / "one" / "ATTRIBUTION.md").write_text(" ".join({credits!r}))
"""

_STUDIO = """#!{python}
import json, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port = int(sys.argv[sys.argv.index("--port") + 1])
token = "t0ken"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, text):
        self.send_response(200)
        self.send_header("Set-Cookie", "t=" + token)
        self.send_header("Content-Length", str(len(text)))
        self.end_headers()
        self.wfile.write(text.encode())

    def do_GET(self):
        self._send('<div id="root"></div>')

    def do_POST(self):
        assert self.headers["Cookie"] == "t=" + token
        self._send('{{"quit": true}}')
        threading.Thread(target=server.shutdown).start()


server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
print(f"ORSS Studio: http://127.0.0.1:{{port}}/?token={{token}}", flush=True)
server.serve_forever()
"""


def _made_up_download(
    tmp_path: Path, *, mean: float = 0.1, sleep: float = 0.0, without: str = ""
) -> tuple[Path, Path]:
    """An archive with its ``.sha256``, and a reference that fits it."""
    folder = tmp_path / "made" / "orss"
    folder.mkdir(parents=True)
    for name in smoke.NOTICE_FILES:
        (folder / name).write_text(" ".join(smoke.NOTICE_WORDS))
    _install(folder, "orss", "orss-core")
    examples = folder / "python" / "lib" / "orss" / "examples"
    examples.mkdir(parents=True)
    (examples / smoke.EXAMPLE).write_text("run")
    python = folder / "python" / "bin" / "python3.12"
    python.parent.mkdir(parents=True)
    product = json.dumps({"centre_nm": [500.0], "shape": [2, 2, 1], "mean": [mean]})
    python.write_text(f"#!/bin/sh\necho '{product}'\n")
    for name, text in (("orss", _ORSS), ("orss-studio", _STUDIO)):
        credits = list(smoke.CREDITS)
        program = text.format(python=sys.executable, sleep=sleep, credits=credits)
        (folder / name).write_text(program)
    for path in (python, folder / "orss", folder / "orss-studio"):
        path.chmod(0o755)
    if without:
        (folder / without).unlink()
    archive = tmp_path / "ORSS-made-up.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(folder, "orss")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_name(f"{archive.name}.sha256").write_text(f"{digest}  {archive.name}\n")
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps(_REFERENCE))
    return archive, reference


def _smoke(tmp_path: Path, archive: Path, reference: Path, **more: Any) -> None:
    more.setdefault("block", False)
    smoke.smoke(archive, tmp_path / "work", expect_version="1.0", reference=reference, **more)


posix_only = pytest.mark.skipif(sys.platform == "win32", reason="the made-up programs are sh")


@posix_only
def test_smoke_passes_on_a_good_folder_and_prints_how_far_each_band_is(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    archive, reference = _made_up_download(tmp_path, mean=0.1001)
    _smoke(tmp_path, archive, reference)
    printed = capsys.readouterr().out
    assert "largest offset from the reference, by band: 0.1000%" in printed


@posix_only
@pytest.mark.parametrize(
    ("fault", "match"),
    [
        ({"mean": 0.2}, "differs from"),
        ({"without": "orss-studio"}, "orss-studio|did not say|ended"),
    ],
)
def test_smoke_fails_on_a_wrong_result_and_on_a_missing_launcher(
    tmp_path: Path, fault: dict[str, Any], match: str
) -> None:
    archive, reference = _made_up_download(tmp_path, **fault)
    with pytest.raises((smoke.SmokeError, OSError), match=match):
        _smoke(tmp_path, archive, reference)


@posix_only
def test_smoke_compares_the_checksum_and_the_sum_of_the_build(tmp_path: Path) -> None:
    archive, reference = _made_up_download(tmp_path)
    with pytest.raises(smoke.SmokeError, match="not the file the build made"):
        _smoke(tmp_path, archive, reference, expect_sha256="0" * 64)
    archive.write_bytes(archive.read_bytes() + b"x")
    with pytest.raises(smoke.SmokeError, match="does not have the SHA-256"):
        _smoke(tmp_path / "b", archive, reference)


@posix_only
def test_smoke_probes_the_network_when_it_was_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(smoke.sys, "platform", "linux")
    asked: list[Path] = []

    def probe(python: Path, env: dict[str, str]) -> None:
        asked.append(python)
        raise smoke.SmokeError("probed")

    monkeypatch.setattr(smoke, "probe_network", probe)
    archive, reference = _made_up_download(tmp_path)
    with pytest.raises(smoke.SmokeError, match="probed"):
        _smoke(tmp_path, archive, reference, block=True)
    assert [p.name for p in asked] == ["python3.12"]


@posix_only
def test_smoke_ends_a_run_that_takes_too_long_with_its_children(tmp_path: Path) -> None:
    pid = tmp_path / "pid"
    code = f"sleep 60 & echo $! > '{pid}'; wait"
    with pytest.raises(smoke.SmokeError, match="not done after 2 s; ended"):
        smoke.run("made up", ["/bin/sh", "-c", code], dict(os.environ), tmp_path, timeout=2)
    child = int(pid.read_text())
    for _ in range(100):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        pytest.fail("the child of the run is still there")


def test_the_longest_a_run_may_take_is_below_the_time_limit_of_its_job() -> None:
    assert smoke.RUN_LIMIT_S == 300


@posix_only
def test_a_link_out_of_the_folder_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "orss"
    (folder / "python").mkdir(parents=True)
    (folder / "python" / "a").write_text("a")
    (folder / "python" / "b").symlink_to("a")
    smoke.check_links(folder)
    for goal in ("/etc/hosts", "../../outside"):
        (folder / "python" / "c").symlink_to(goal)
        with pytest.raises(smoke.SmokeError, match="leaves the folder"):
            smoke.check_links(folder)
        (folder / "python" / "c").unlink()


@posix_only
def test_smoke_refuses_an_archive_with_a_link_out(tmp_path: Path) -> None:
    archive, reference = _made_up_download(tmp_path)
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(tmp_path / "made" / "orss", "orss")
        link = tarfile.TarInfo("orss/python/leak")
        link.type, link.linkname = tarfile.SYMTYPE, "/etc/hosts"
        tar.addfile(link)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_name(f"{archive.name}.sha256").write_text(f"{digest}  {archive.name}\n")
    with pytest.raises((smoke.SmokeError, tarfile.TarError)):
        _smoke(tmp_path, archive, reference)


@pytest.mark.parametrize(("status", "match"), [(3, "network is not cut"), (1, "probe")])
def test_the_probe_fails_the_test_when_it_reaches_outside(
    monkeypatch: pytest.MonkeyPatch, status: int, match: str
) -> None:
    answer = subprocess.CompletedProcess([], status)
    monkeypatch.setattr(smoke.subprocess, "run", lambda *_, **__: answer)
    with pytest.raises(smoke.SmokeError, match=match):
        smoke.probe_network(Path("python"), {})


def test_the_probe_needs_the_address_to_be_reachable_without_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The control: a probe that never reaches anything proves nothing."""
    codes = iter([3, 0])
    monkeypatch.setattr(
        smoke.subprocess, "run", lambda *_, **__: subprocess.CompletedProcess([], next(codes))
    )
    smoke.require_outside(Path("python"), {})
    with pytest.raises(smoke.SmokeError, match="even without isolation"):
        smoke.require_outside(Path("python"), {})


def test_main_asks_outside_before_it_isolates(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(smoke.sys, "platform", "linux")

    def unreachable(*_: object) -> None:
        raise smoke.SmokeError("not reached even without isolation")

    monkeypatch.setattr(smoke, "require_outside", unreachable)
    monkeypatch.setattr(smoke.subprocess, "call", lambda *_: pytest.fail("isolated anyway"))
    monkeypatch.setattr(smoke.os, "getuid", lambda: 1, raising=False)
    monkeypatch.setattr(smoke.os, "getgid", lambda: 1, raising=False)
    assert smoke.main(["x.tar.gz", "--expect-version", "1"]) == 1
    assert "without isolation" in capsys.readouterr().err


def test_main_says_failed_and_returns_one(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(*_: object, **__: object) -> None:
        raise smoke.SmokeError("broken")

    monkeypatch.setattr(smoke, "smoke", fail)
    assert smoke.main(["x.tar.gz", "--expect-version", "1", "--isolate", "none"]) == 1
    assert "smoke: FAILED\nbroken" in capsys.readouterr().err


def test_an_old_python_is_said_at_once(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(smoke.sys, "version_info", (3, 9, 6))
    assert smoke.main([]) == 1
    assert "needs Python 3.10" in capsys.readouterr().err


def test_the_tolerance_of_the_reference_is_one_percent() -> None:
    reference = json.loads(smoke.REFERENCE.read_text("utf-8"))
    assert reference["relative_tolerance"] == 0.01


# ------------------------------------------------------------------- the sums of the release


def _sums(folder: Path, windows: bool = True) -> dict[str, str]:
    return {
        name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
        for name in (*release.ARCHIVES, release.SOURCE_ARCHIVE)
        if windows or name != release.WINDOWS_ARCHIVE
    }


@pytest.mark.parametrize("windows", [True, False])
def test_assemble_compares_with_the_sums_of_the_builds(tmp_path: Path, windows: bool) -> None:
    folder = _downloads(tmp_path / "files")
    if not windows:
        for name in (release.WINDOWS_ARCHIVE, f"{release.WINDOWS_ARCHIVE}.sha256"):
            (folder / name).unlink()
    expected = _sums(folder, windows)
    wrong = {**expected, release.ARCHIVES[0]: "0" * 64}
    with pytest.raises(release.ReleaseError, match="not the file that its build made"):
        release.assemble(folder, windows=windows, expected=wrong)
    with pytest.raises(release.ReleaseError, match="wanted for each"):
        release.assemble(folder, windows=windows, expected={})
    release.assemble(folder, windows=windows, expected=expected)


def test_the_list_of_packages_is_in_the_sums(tmp_path: Path) -> None:
    folder = _downloads(tmp_path / "files")
    (folder / "ORSS-1.cdx.json").write_text("{}")
    with pytest.raises(release.ReleaseError, match="not expected"):
        release.assemble(folder)
    sums = release.assemble(folder, also=["ORSS-1.cdx.json"])
    digest = hashlib.sha256(b"{}").hexdigest()
    assert f"{digest}  ORSS-1.cdx.json\n" in sums.read_text("utf-8")


def test_the_command_line_passes_the_sums_and_the_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _downloads(tmp_path / "files")
    (folder / "list.json").write_text("{}")
    notes = tmp_path / "notes.md"
    argv = ["assemble", str(folder), "--notes", str(notes), "--repository", "o/r"]
    argv += ["--also", "list.json"]
    for name, digest in _sums(folder).items():
        argv += ["--expect", f"{name}={digest}"]
    assert release.main(argv) == 0
    text = notes.read_text("utf-8")
    assert "gh attestation verify ORSS-... --repo o/r" in text
    assert "--signer-workflow o/r/.github/workflows/release.yml" in text
    assert "--source-ref refs/heads/main" in text


def test_the_command_line_refuses_a_wrong_sum(tmp_path: Path) -> None:
    folder = _downloads(tmp_path / "files")
    argv = ["assemble", str(folder), "--expect", f"{release.ARCHIVES[0]}={'0' * 64}"]
    assert release.main(argv) != 0


def test_no_release_is_drafted_while_licence_points_are_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path, "0.1.0", "## 0.1.0\n\nFirst.\n")
    # Open until a Windows build has shown that it replaces Microsoft's changed file.
    assert set(release.open_licence_gaps()) == {("pyarrow", "msvcp140_atomic_wait")}
    with pytest.raises(release.ReleaseError, match="msvcp140_atomic_wait"):
        release.check_version("0.1.0", publish=True, ref="refs/heads/main", root=root)
    gap = {("made-up", "foo"): "needs the owner's decision"}
    monkeypatch.setattr(release, "open_licence_gaps", lambda: gap)
    with pytest.raises(release.ReleaseError, match="licence points are open") as raised:
        release.check_version("0.1.0", publish=True, ref="refs/heads/main", root=root)
    assert "made-up, foo: needs the owner's decision" in str(raised.value)
    release.check_version("0.1.0", publish=False, root=root)  # a rehearsal is not refused
    monkeypatch.setattr(release, "open_licence_gaps", dict)
    release.check_version("0.1.0", publish=True, ref="refs/heads/main", root=root)
