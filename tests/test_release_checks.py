"""WP-2.14f: the checks of a release (scripts/release.py) and the parts of the smoke test
(scripts/smoke_release.py) that need no built download."""

import hashlib
import importlib.util
import json
import subprocess
import sys
import tarfile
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
def test_the_changelog_entry_is_the_text_of_the_page(tmp_path: Path, heading: str) -> None:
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
    for name in release.ARCHIVES:
        (folder / name).write_bytes(name.encode())
        digest = hashlib.sha256(name.encode()).hexdigest()
        (folder / f"{name}.sha256").write_text(f"{digest}  {name}\n")
    return folder


def test_assemble_writes_the_sums_of_the_three_downloads(tmp_path: Path) -> None:
    folder = _downloads(tmp_path / "r")
    sums = release.assemble(folder)
    assert sums.read_text().splitlines() == [
        f"{hashlib.sha256(name.encode()).hexdigest()}  {name}" for name in release.ARCHIVES
    ]
    assert sorted(p.name for p in folder.iterdir()) == sorted((*release.ARCHIVES, "SHA256SUMS"))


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
    assert len(sums.splitlines()) == 2
    root = _project(tmp_path / "p", "0.1.0", "## 0.1.0\n\n- first\n")
    assert release.NO_WINDOWS in release.notes("0.1.0", root, windows=False)
    assert release.NO_WINDOWS not in release.notes("0.1.0", root)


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


def test_the_notices_must_be_there_and_name_what_is_inside(tmp_path: Path) -> None:
    for name in smoke.NOTICE_FILES:
        (tmp_path / name).write_text(" ".join(smoke.NOTICE_WORDS))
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
    assert not [name for name in env if name.startswith(("ORSS_", "PYTHON", "UV_", "CARGO"))]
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
