"""WP-2.14c: the release folder. The pieces of scripts/build_release.py; no network.

The build itself is tested in tests/test_release_folder.py (external).
"""

import base64
import hashlib
import importlib.util
import io
import os
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _load() -> ModuleType:
    path = _ROOT / "scripts/build_release.py"
    spec = importlib.util.spec_from_file_location("orss_build_release", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


release = _load()


# --------------------------------------------------------------------------- selection


@pytest.mark.parametrize(
    ("system", "machine", "name"),
    [
        ("Darwin", "arm64", "macos-arm64"),
        ("Linux", "x86_64", "linux-x64"),
        ("Windows", "AMD64", "windows-x64"),
    ],
)
def test_the_target_is_that_of_the_system(system: str, machine: str, name: str) -> None:
    assert release.target_for(system, machine).name == name


@pytest.mark.parametrize(
    ("system", "machine"),
    [("Windows", "ARM64"), ("Darwin", "x86_64"), ("Linux", "aarch64")],
)
def test_another_system_is_refused_by_name(system: str, machine: str) -> None:
    with pytest.raises(release.ReleaseError, match=f"{system} {machine}.*macos-arm64, linux-x64"):
        release.target_for(system, machine)


@pytest.mark.parametrize("name", ["macos-arm64", "linux-x64", "windows-x64"])
def test_the_interpreter_is_pinned_exactly(name: str) -> None:
    target = release.TARGETS[name]
    assert target.name == name
    assert len(target.sha256) == 64
    assert int(target.sha256, 16)
    assert f"+{release.PYTHON_RELEASE}-{target.triple}-" in target.interpreter
    assert target.url.startswith("https://github.com/astral-sh/python-build-standalone/releases/")
    assert f"/{release.PYTHON_RELEASE}/cpython-{release.PYTHON_VERSION}%2B" in target.url
    # the interpreter of development and of a download are the same
    assert f'python = "{release.PYTHON_VERSION}"' in (_ROOT / "mise.toml").read_text("utf-8")


_STDLIB = "python/lib/python3.12"
_SITE = f"{_STDLIB}/site-packages"


@pytest.mark.parametrize(
    "path",
    [
        f"{_STDLIB}/test",
        f"{_STDLIB}/tkinter",
        f"{_STDLIB}/ensurepip",
        f"{_STDLIB}/lib-dynload/_tkinter.cpython-312-darwin.so",
        "python/lib/libtcl9tk9.0.dylib",
        "python/lib/libtcl9.0.dylib",
        "python/lib/tk9.0",
        "python/lib/thread3.0.7",
        "python/include",
        "python/bin/pip3",
        "python/bin/orss",
        "python/bin/python3.12-config",
        f"{_SITE}/pip",
        f"{_SITE}/pip-26.3.1.dist-info",
        f"{_SITE}/orss-0.1.0.dist-info/direct_url.json",
        f"{_SITE}/numpy/__pycache__",
        f"{_SITE}/pyarrow/libarrow_flight.2600.dylib",
        f"{_SITE}/pyarrow/libarrow_python_flight.so.2600",
        f"{_SITE}/pyarrow/libarrow_s3.2600.dylib",
        f"{_SITE}/pyarrow/libarrow_s3.so.2600",
        f"{_SITE}/pyarrow/_flight.cpython-312-darwin.so",
        f"{_SITE}/pyarrow/_s3fs.cpython-312-darwin.so",
        f"{_SITE}/pyarrow/flight.py",
        f"{_SITE}/pyarrow/tests",
        f"{_SITE}/pyarrow/include",
        f"{_SITE}/pyarrow/_parquet.pyx",
    ],
)
def test_what_is_left_out(path: str) -> None:
    assert release.unwanted(path)


@pytest.mark.parametrize(
    "path",
    [
        "python/bin/python3.12",
        "python/bin/python3",
        "python/lib/libpython3.12.dylib",
        f"{_STDLIB}/LICENSE.txt",
        f"{_STDLIB}/threading.py",
        f"{_STDLIB}/lib-dynload/_sqlite3.cpython-312-darwin.so",
        f"{_SITE}/numpy/testing",
        f"{_SITE}/scipy/linalg/tests",
        f"{_SITE}/orss-0.1.0.dist-info/METADATA",
        f"{_SITE}/pyarrow/libarrow.2600.dylib",
        # linked by pyarrow's core: without it no import of pyarrow works
        f"{_SITE}/pyarrow/libarrow_substrait.2600.dylib",
        f"{_SITE}/pyarrow/libarrow_substrait.so.2600",
        f"{_SITE}/pyarrow/libarrow_dataset.2600.dylib",
        f"{_SITE}/pyarrow/libparquet.2600.dylib",
        f"{_SITE}/pyarrow/_parquet.cpython-312-darwin.so",
        f"{_SITE}/pyarrow/fs.py",
        f"{_SITE}/pyarrow/_fs.cpython-312-darwin.so",
    ],
)
def test_what_stays(path: str) -> None:
    assert not release.unwanted(path)


def _tree(root: Path, *files: str) -> Path:
    for name in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")
    return root


def test_trimming_removes_whole_folders_and_files_and_lists_them(tmp_path: Path) -> None:
    folder = _tree(
        tmp_path,
        "python/bin/python3.12",
        "python/bin/pip",
        "python/include/a.h",
        f"{_STDLIB}/os.py",
        f"{_STDLIB}/__pycache__/os.pyc",
    )
    removed = release.trim(folder)
    assert removed == sorted(["python/bin/pip", "python/include", f"{_STDLIB}/__pycache__"])
    assert (folder / "python/bin/python3.12").is_file()
    assert (folder / _STDLIB / "os.py").is_file()
    assert not (folder / "python/include").exists()


# --------------------------------------------------------------------------- launcher


@pytest.mark.skipif(os.name != "posix", reason="a POSIX shell script")
@pytest.mark.parametrize("name", ["orss", "orss-studio"])
def test_the_launcher_finds_its_folder_and_cleans_the_environment(
    name: str, tmp_path: Path
) -> None:
    """Moved, through a link, from another directory: a stand-in interpreter says what it got."""
    folder = tmp_path / "a folder né" / "orss"
    (folder / "python" / "bin").mkdir(parents=True)
    stand_in = folder / "python" / "bin" / "python3.12"
    stand_in.write_text('#!/bin/sh\nfor a in "$@"; do echo "arg:$a"; done\nenv\n', "utf-8")
    stand_in.chmod(0o755)
    launcher = folder / name
    launcher.write_text(release.launcher_text(release.LAUNCHERS[name]), encoding="utf-8")
    launcher.chmod(0o755)
    links = tmp_path / "bin"
    links.mkdir()
    (links / "first").symlink_to(launcher)
    (links / "second").symlink_to("first")
    hostile = dict.fromkeys(("PYTHONPATH", "PYTHONHOME", "PYTHONPYCACHEPREFIX"), "/nowhere")
    done = subprocess.run(
        [str(links / "second"), "run", "two words"],
        cwd=tmp_path,
        env={"PATH": os.defpath, **hostile},
        capture_output=True,
        text=True,
        check=True,
    )
    lines = done.stdout.splitlines()
    assert [line for line in lines if line.startswith("arg:")][:3] == ["arg:-I", "arg:-B", "arg:-c"]
    first = ["arg:studio"] if name == "orss-studio" else []
    arguments = [line for line in lines if line.startswith("arg:")][4:]
    assert arguments == [*first, "arg:run", "arg:two words"]
    assert "PYTHONNOUSERSITE=1" in lines
    assert "PYTHONDONTWRITEBYTECODE=1" in lines
    assert not [line for line in lines if line.split("=")[0] in hostile]


# --------------------------------------------------------------------------- checksum


def test_a_wrong_checksum_is_refused_and_the_file_deleted(tmp_path: Path) -> None:
    path = tmp_path / "python.tar.gz"
    path.write_bytes(b"not the interpreter")
    with pytest.raises(release.ReleaseError, match=r"python\.tar\.gz: SHA-256 is .*expected 0000"):
        release.verify_checksum(path, "0" * 64)
    assert not path.exists()


def test_the_right_checksum_passes(tmp_path: Path) -> None:
    path = tmp_path / "python.tar.gz"
    path.write_bytes(b"the interpreter")
    release.verify_checksum(path, hashlib.sha256(b"the interpreter").hexdigest())
    assert path.is_file()


@pytest.mark.parametrize("cached", [True, False])
def test_an_interpreter_that_is_not_the_pinned_one_is_never_unpacked(
    cached: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = release.TARGETS["linux-x64"]
    if cached:
        (tmp_path / target.interpreter).write_bytes(b"tampered")

    def download(url: str, **kwargs: Any) -> io.BytesIO:
        assert url == target.url
        assert not cached
        return io.BytesIO(b"tampered")

    monkeypatch.setattr(release.urllib.request, "urlopen", download)
    with pytest.raises(release.ReleaseError, match="expected 482ab7e3"):
        release.fetch_interpreter(target, tmp_path)
    assert not list(tmp_path.iterdir())


# --------------------------------------------------------------------------- archive


def _folder(root: Path) -> Path:
    folder = _tree(root, "b.txt", "a/z.txt", "a-b", "a/c/d")
    (folder / "run").write_text("#!/bin/sh\n", "utf-8")
    (folder / "run").chmod(0o700)
    (folder / "link").symlink_to("b.txt")
    return folder


def test_the_archive_order_is_by_path_parts_with_folders_first(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    order = [p.relative_to(folder).as_posix() for p in release.archive_order(folder)]
    assert order == ["a", "a/c", "a/c/d", "a/z.txt", "a-b", "b.txt", "link", "run"]


@pytest.mark.skipif(sys.platform == "win32", reason="made on Linux; Windows has no modes")
def test_the_archive_does_not_depend_on_times_owners_or_modes(tmp_path: Path) -> None:
    first, second = _folder(tmp_path / "1"), _folder(tmp_path / "2")
    os.utime(second / "b.txt", (1, 1))
    (second / "b.txt").chmod(0o600)
    release.write_archive(first, tmp_path / "1.tar.gz", mtime=1_700_000_000)
    release.write_archive(second, tmp_path / "2.tar.gz", mtime=1_700_000_000)
    assert (tmp_path / "1.tar.gz").read_bytes() == (tmp_path / "2.tar.gz").read_bytes()
    with tarfile.open(tmp_path / "1.tar.gz") as tar:
        members = {m.name: m for m in tar.getmembers()}
    assert list(members)[:3] == ["orss", "orss/a", "orss/a/c"]
    assert {(m.uid, m.gid, m.uname, m.gname, m.mtime) for m in members.values()} == {
        (0, 0, "", "", 1_700_000_000)
    }
    assert members["orss/b.txt"].mode == 0o644
    assert members["orss/run"].mode == 0o755
    assert members["orss/link"].linkname == "b.txt"


# --------------------------------------------------------------------------- limits and checks


def test_the_size_limit_fails_the_build() -> None:
    release.check_size("the archive", 150_000_000, 150)
    with pytest.raises(release.ReleaseError, match=r"the archive is 150\.0 MB, over.*150 MB"):
        release.check_size("the archive", 150_000_001, 150)


def test_sizes_are_counted_by_package(tmp_path: Path) -> None:
    site = tmp_path / _SITE
    info = site / "made_up-1.0.dist-info"
    _tree(site, "made_up/a.py", "made_up-1.0.dist-info/METADATA")
    (site / "made_up" / "a.py").write_bytes(b"x" * 1000)
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: made-up\nVersion: 1.0\n")
    record = "made_up/a.py,,\nmade_up-1.0.dist-info/METADATA,,\n../../../bin/made-up,,\n"
    (info / "RECORD").write_text(record)
    (tmp_path / "python" / "other").write_bytes(b"y" * 10)
    sizes = dict(release.package_sizes(tmp_path))
    assert sizes["made-up"] > 1000
    assert sizes["Python"] == 10


def test_a_file_that_names_a_build_path_is_found(tmp_path: Path) -> None:
    built_in = tmp_path / "home" / "somebody" / "checkout"
    folder = _tree(tmp_path / "out", "clean", "nested/dirty")
    (folder / "nested" / "dirty").write_bytes(b"\0\1" + os.fsencode(built_in) + b"\0")
    assert release.find_build_paths(folder, [built_in]) == ["nested/dirty"]


def test_the_sbom_of_the_core_names_no_checkout(tmp_path: Path) -> None:
    root = tmp_path / "my checkout"
    name = f"{_SITE}/orss_core-1.0.dist-info/sboms/orss-core.cyclonedx.json"
    folder = _tree(tmp_path / "out", name)
    reference = f"path+{root.as_uri()}/rust/python#orss-core@1.0"
    (folder / name).write_text(f'{{"bom-ref": "{reference}"}}', encoding="utf-8")
    release.scrub_sboms(folder, root)
    scrubbed = (folder / name).read_text("utf-8")
    assert scrubbed == '{"bom-ref": "path+file:///orss/rust/python#orss-core@1.0"}'


def test_the_records_list_only_what_is_there(tmp_path: Path) -> None:
    info = f"{_SITE}/made_up-1.0.dist-info"
    folder = _tree(tmp_path, f"{_SITE}/made_up/a.py", f"{info}/sboms/x.json", f"{info}/RECORD")
    rows = [
        "made_up/a.py,sha256=keep,1",
        "made_up-1.0.dist-info/sboms/x.json,sha256=before,2",
        "made_up-1.0.dist-info/direct_url.json,sha256=a-path,3",
        "../../../bin/made-up,sha256=a-shebang,4",
        "made_up-1.0.dist-info/RECORD,,",
    ]
    (folder / info / "RECORD").write_text("\r\n".join(rows), encoding="utf-8")
    release.rewrite_records(folder)
    content = (folder / info / "sboms/x.json").read_bytes()
    digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).decode().rstrip("=")
    assert (folder / info / "RECORD").read_text("utf-8").splitlines() == [
        "made_up/a.py,sha256=keep,1",
        f"made_up-1.0.dist-info/sboms/x.json,sha256={digest},{len(content)}",
        "made_up-1.0.dist-info/RECORD,,",
    ]


def test_notices_are_read_from_the_folders_packages(tmp_path: Path) -> None:
    info = tmp_path / "made_up-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: made-up\nVersion: 1.0\nLicense-Expression: MIT\n")
    (info / "LICENSE").write_text("Copyright (c) Nobody")
    (info / "RECORD").write_text("made_up-1.0.dist-info/LICENSE,,\n")
    notices = release._script("notices")
    found = notices.installed_package("made-up", [str(tmp_path)])
    assert (found.name, found.licence) == ("made-up", "MIT")
    assert found.texts == (("made_up-1.0.dist-info/LICENSE", "Copyright (c) Nobody"),)
    with pytest.raises(notices.NoticesError, match="not installed"):
        notices.installed_package("pytest", [str(tmp_path)])


def test_the_build_machines_paths_are_the_checkout_the_output_and_a_real_home() -> None:
    root, out = Path("/work/checkout"), Path("/work/out")
    mine = release.private_paths(root, out, {"HOME": "/home/me"})
    assert mine == ([root, out, Path("/home/me")], [])
    assert release.private_paths(root, out, {"HOME": "/root"}) == ([root, out], [])
    assert release.private_paths(root, out, {}) == ([root, out], [])
    theirs = {"HOME": "/Users/runner", "GITHUB_ACTIONS": "true"}
    assert release.private_paths(root, out, theirs) == ([root, out], [Path("/Users/runner")])


def _with_path(tmp_path: Path, relative: str, path: str) -> Path:
    folder = tmp_path / "orss"
    file = folder / relative
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(b"built in " + path.encode() + b"/thing")
    return folder


_HOMES = ["/Users/runner", "C:\\Users\\runneradmin", "/github/home"]
_THEIRS = [
    "python/lib/python3.12/site-packages/numpy/core.so",
    "python/Lib/site-packages/numpy/core.pyd",
    "python/lib/libthing.dylib",
]
_OURS = [
    "python/lib/python3.12/site-packages/orss/a.py",
    "python/lib/python3.12/site-packages/orss_core/orss_core.abi3.so",
    "python/Lib/site-packages/orss-0.1.0.dist-info/sboms/a.json",
    "orss.cmd",
]


@pytest.mark.parametrize("home", _HOMES)
@pytest.mark.parametrize("relative", _THEIRS)
def test_on_github_others_may_name_the_runners_home(
    tmp_path: Path, home: str, relative: str
) -> None:
    """Review B1: wheels from PyPI were built on the same kind of machine."""
    folder = _with_path(tmp_path, relative, home)
    env = {"HOME": home, "GITHUB_ACTIONS": "true"}
    root, out = Path("/work/checkout"), Path("/work/out")
    release.check_private_paths(folder, root, out, env)
    if Path(home).is_absolute():  # elsewhere it is nobody else's home
        with pytest.raises(release.ReleaseError, match="name a path"):
            release.check_private_paths(folder, root, out, {"HOME": home})


@pytest.mark.parametrize("relative", _OURS)
def test_on_github_our_own_files_may_not_name_the_home(tmp_path: Path, relative: str) -> None:
    folder = _with_path(tmp_path, relative, "/Users/runner")
    env = {"HOME": "/Users/runner", "GITHUB_ACTIONS": "true"}
    with pytest.raises(release.ReleaseError, match="name a path"):
        release.check_private_paths(folder, Path("/work/c"), Path("/work/o"), env)


@pytest.mark.parametrize("relative", [*_OURS, *_THEIRS])
def test_no_file_may_name_the_checkout_or_the_output(tmp_path: Path, relative: str) -> None:
    folder = _with_path(tmp_path, relative, "/work/checkout")
    env = {"HOME": "/Users/runner", "GITHUB_ACTIONS": "true"}
    with pytest.raises(release.ReleaseError, match="name a path"):
        release.check_private_paths(folder, Path("/work/checkout"), Path("/work/o"), env)


def test_a_build_fails_when_a_file_names_the_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check is part of ``build``, not only a function of its own."""
    interpreter = tmp_path / "python.tar.gz"
    with tarfile.open(interpreter, "w:gz") as tar:
        info = tarfile.TarInfo("python/readme")
        tar.addfile(info, io.BytesIO(b""))

    def install(folder: Path, *_: object) -> None:
        (folder / "python" / "leak").write_text(f"built in {release.ROOT}")

    for name, stand_in in (
        ("target_for", lambda *_: release.TARGETS["linux-x64"]),
        ("gather_data", lambda *_: {}),
        ("fetch_interpreter", lambda *_: interpreter),
        ("build_wheels", lambda target, wheels, env: wheels.mkdir() or []),
        ("install", install),
        ("add_data", lambda *_: None),
        ("write_notices", lambda *_: None),
        ("record_commit", lambda *_: None),
        ("compile_bytecode", lambda *_: None),
    ):
        monkeypatch.setattr(release, name, stand_in)
    with pytest.raises(release.ReleaseError, match="python/leak"):
        release.build(
            tmp_path / "out", tmp_path / "cache", archive=False, environ={"SOURCE_DATE_EPOCH": "0"}
        )


def test_the_locked_packages_are_installed_with_their_hashes_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []

    def run(command: list[Any], *_: object) -> str:
        commands.append([str(word) for word in command])
        return ""

    monkeypatch.setattr(release, "_run", run)
    (tmp_path / "orss").mkdir()
    release.install(tmp_path / "orss", release.TARGETS["linux-x64"], [Path("a.whl")], {})
    export, locked, ours = commands
    assert "--locked" in export
    assert "--require-hashes" in locked
    assert "--requirements" in locked
    assert ours[-1] == "a.whl"


def test_pywin32_is_cut_to_what_orss_imports(tmp_path: Path) -> None:
    """Review H1: adodbapi is LGPL-2.1."""
    folder = _windows_folder(tmp_path)
    site = folder / "python" / "Lib" / "site-packages"
    gone = [
        "adodbapi/adodbapi.py",
        "adodbapi/license.txt",
        "pythonwin/scintilla.dll",
        "isapi/PyISAPI_loader.dll",
        "win32comext/shell/a.pyd",
        "win32/pythonservice.exe",
        "PyWin32.chm",
        "pywin32-312.dist-info/licenses/adodbapi/license.txt",
        "pywin32-312.dist-info/licenses/isapi/License.txt",
    ]
    stays = [
        "win32/win32api.pyd",
        "win32/lib/win32con.py",
        "win32com/__init__.py",
        "pywin32_system32/pywintypes312.dll",
        "pywin32-312.dist-info/licenses/win32/License.txt",
    ]
    for name in (*gone, *stays):
        (site / name).parent.mkdir(parents=True, exist_ok=True)
        (site / name).write_text("x")
    with pytest.raises(release.ReleaseError, match=r"adodbapi \(LGPL-2\.1\)"):
        release.check_forbidden(folder)
    release.trim(folder)
    release.check_forbidden(folder)
    assert not [name for name in gone if (site / name).exists()]
    assert [name for name in stays if (site / name).exists()] == stays


def test_the_folder_says_which_commit_it_was_built_from(tmp_path: Path) -> None:
    env = {**os.environ, "GIT_AUTHOR_NAME": "a", "GIT_AUTHOR_EMAIL": "a@example.invalid"}
    env.update(GIT_COMMITTER_NAME="a", GIT_COMMITTER_EMAIL="a@example.invalid")
    folder = tmp_path / "folder"
    folder.mkdir()
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    changed = subprocess.run(
        ["git", "status", "--porcelain"], cwd=_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    release.record_commit(folder, env)
    said = (folder / "COMMIT.txt").read_text("utf-8").strip()
    assert said == head + (" with uncommitted changes" if changed else "")


@pytest.mark.parametrize(
    ("status", "ending"), [("", ""), (" M mise.toml", " with uncommitted changes")]
)
def test_a_dirty_checkout_is_noticed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str, ending: str
) -> None:
    answers = {"rev-parse": "abc123\n", "status": status}
    monkeypatch.setattr(release, "_run", lambda command, *_: answers[command[1]])
    release.record_commit(tmp_path, {})
    assert (tmp_path / "COMMIT.txt").read_text("utf-8") == f"abc123{ending}\n"


def test_the_limits_of_linux_leave_room_over_the_estimate() -> None:
    linux = release.TARGETS["linux-x64"]
    assert (linux.archive_limit_mb, linux.folder_limit_mb) == (230, 650)


@pytest.mark.parametrize("name", ["orss", "wheels"])
def test_a_folder_the_script_did_not_make_is_never_emptied(tmp_path: Path, name: str) -> None:
    """``--out src`` would otherwise delete ``src/orss``."""
    kept = tmp_path / name / "mine.py"
    kept.parent.mkdir()
    kept.write_text("mine")
    with pytest.raises(release.ReleaseError, match="--out"):
        release.claim_output(tmp_path)
    assert kept.read_text() == "mine"
    assert [path.name for path in tmp_path.iterdir()] == [name]


def test_a_second_build_empties_what_the_first_one_left(tmp_path: Path) -> None:
    out = tmp_path / "release"
    release.claim_output(out)
    for name in ("orss", "wheels", "beside"):
        (out / name).mkdir()
    release.claim_output(out)
    assert not (out / "orss").exists()
    assert not (out / "wheels").exists()
    assert (out / "beside").is_dir()


def test_the_mise_task_builds_the_studio_first() -> None:
    import tomllib

    task = tomllib.loads((_ROOT / "mise.toml").read_text("utf-8"))["tasks"]["release-folder"]
    assert task["depends"] == ["studio-build"]
    assert task["run"] == "uv run --locked python scripts/build_release.py"


# --------------------------------------------------------------------------- data


def _data_catalogue(source: Path, names: tuple[str, ...], **changes: object) -> dict[str, Any]:
    listed = []
    for name in names:
        content = f"made-up {name}".encode()
        (source / name).write_bytes(content)
        entry = {
            "file": name,
            "url": (source / name).as_uri(),
            "bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
        listed.append(entry | changes)
    sets = [
        {"name": "made", "folder": "data-v1/made", "files": listed},
        {"name": "other", "folder": "openspeclib/v9", "files": [{"file": "x.parquet"}]},
    ]
    return {"datasets": sets}


_DATA = ("a.parquet", "a.NOTICE.txt", "s.nc", "solar.NOTICE.txt")


def test_the_data_sets_of_data_v1_come_with_the_application(tmp_path: Path) -> None:
    """WP-2.14n2 AC3."""
    found = release.included_files(_data_catalogue(tmp_path, _DATA))
    assert [file.name for file in found] == list(_DATA)
    with pytest.raises(release.ReleaseError, match="no data"):
        release.included_files({"datasets": []})


@pytest.mark.parametrize(
    ("names", "said"),
    [(("a.parquet",), "a.NOTICE.txt"), (("s.nc",), "solar.NOTICE.txt")],
)
def test_a_data_file_without_a_notice_fails_the_build(
    tmp_path: Path, names: tuple[str, ...], said: str
) -> None:
    """WP-2.14n2 AC3."""
    with pytest.raises(release.ReleaseError, match=said):
        release.included_files(_data_catalogue(tmp_path, names))


def test_the_shipped_catalogue_has_a_notice_for_every_data_file() -> None:
    """WP-2.14n2 AC3."""
    yaml = pytest.importorskip("yaml")
    found = release.included_files(yaml.safe_load(release.CATALOGUE.read_text("utf-8")))
    assert {f.folder for f in found} == {"data-v1/packs", "data-v1/solar", "data-v1/hitran"}


def test_data_from_a_folder_is_compared_with_the_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14n2 AC3: every file that is missing or differs is named; none is deleted."""
    yaml = pytest.importorskip("yaml")
    source = tmp_path / "source"
    source.mkdir()
    catalogue = tmp_path / "catalogue.yaml"
    catalogue.write_text(yaml.safe_dump(_data_catalogue(source, _DATA)))
    monkeypatch.setattr(release, "CATALOGUE", catalogue)
    found = release.gather_data(source, tmp_path / "cache")
    assert [path.name for path in found.values()] == list(_DATA)
    release.add_data(tmp_path / "folder", found)
    site = tmp_path / "folder" / release._SITE / "orss" / "data" / "data-v1" / "made"
    assert sorted(p.name for p in site.iterdir()) == sorted(_DATA)
    (source / "a.parquet").write_bytes(b"made-up A.parquet")  # same size, other bytes
    (source / "s.nc").write_bytes(b"short")
    (source / "solar.NOTICE.txt").unlink()
    with pytest.raises(release.ReleaseError) as raised:
        release.gather_data(source, tmp_path / "cache")
    said = str(raised.value)
    assert "a.parquet has SHA-256" in said
    assert "s.nc has 5 bytes" in said
    assert "solar.NOTICE.txt is missing" in said
    assert (source / "s.nc").is_file()


def test_data_from_the_release_is_downloaded_once_and_compared(tmp_path: Path) -> None:
    """WP-2.14n2 AC3: a fallback address serves; a wrong file stops the build."""
    content = b"made-up"
    (tmp_path / "good").write_bytes(content)
    (tmp_path / "wrong").write_bytes(b"other!!")
    addresses = tuple((tmp_path / name).as_uri() for name in ("absent", "wrong", "good"))
    digest = hashlib.sha256(content).hexdigest()
    file = release.DataFile("data-v1/x", "f.bin", addresses, len(content), digest)
    path = release.fetch_data_file(file, tmp_path / "cache")
    assert path.read_bytes() == content
    (tmp_path / "good").unlink()
    assert release.fetch_data_file(file, tmp_path / "cache") == path
    path.unlink()
    with pytest.raises(release.ReleaseError, match=r"f\.bin cannot be had"):
        release.fetch_data_file(file, tmp_path / "cache")
    assert not path.exists()


def test_the_notices_give_the_terms_of_every_data_file(tmp_path: Path) -> None:
    """WP-2.14n2 AC3."""
    notices = release._script("notices")
    text = notices.data_appendix(_ROOT)
    for path in (_ROOT / notices.DATA_NOTICES).glob("*.NOTICE.txt"):
        assert path.read_text("utf-8").strip() in text
    assert "courtesy of the Jet Propulsion Laboratory" in text
    with pytest.raises(notices.NoticesError, match="no data notices"):
        notices.data_appendix(tmp_path)


# --------------------------------------------------------------------------- Windows (WP-2.14f)


def _windows_folder(tmp_path: Path) -> Path:
    for path in (
        "python/python.exe",
        "python/LICENSE.txt",
        "python/DLLs/_tkinter.pyd",
        "python/DLLs/tk86t.dll",
        "python/DLLs/tcl86t.dll",
        "python/DLLs/_sqlite3.pyd",
        "python/DLLs/sqlite3.dll",
        "python/Scripts/pip.exe",
        "python/include/Python.h",
        "python/tcl/tk8.6/a.tcl",
        "python/Lib/os.py",
        "python/Lib/test/a.py",
        "python/Lib/tkinter/__init__.py",
        "python/Lib/site-packages/pip/a.py",
        "python/Lib/site-packages/pyarrow/arrow.dll",
        "python/Lib/site-packages/pyarrow/arrow_flight.dll",
        "python/Lib/site-packages/pyarrow/_flight.cp312-win_amd64.pyd",
    ):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("x")
    return tmp_path


def test_the_windows_layout_is_seen_and_trimmed(tmp_path: Path) -> None:
    folder = _windows_folder(tmp_path)
    assert release.site_folder(folder) == folder / "python" / "Lib" / "site-packages"
    assert release.interpreter_path(folder) == folder / "python" / "python.exe"
    release.trim(folder)
    left = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    assert left == [
        "python/DLLs/_sqlite3.pyd",
        "python/DLLs/sqlite3.dll",
        "python/LICENSE.txt",
        "python/Lib/os.py",
        "python/Lib/site-packages/pyarrow/arrow.dll",
        "python/python.exe",
    ]


def test_the_licence_of_the_interpreter_is_found_on_windows(tmp_path: Path) -> None:
    folder = _windows_folder(tmp_path)
    notices = release._script("notices")
    found = notices.interpreter_package(release.stdlib_folder(folder), "3.12.16")
    assert found.texts[0] == ("LICENSE.txt", "x")


def test_the_windows_launchers_clean_the_environment_and_pass_the_arguments_on(
    tmp_path: Path,
) -> None:
    release.write_launchers(tmp_path, release.TARGETS["windows-x64"])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["orss-studio.cmd", "orss.cmd"]
    text = (tmp_path / "orss-studio.cmd").read_bytes()
    assert b"\r\n" in text
    assert b"\n" not in text.replace(b"\r\n", b"")
    lines = text.decode("ascii").splitlines()
    assert lines[0] == "@echo off"
    assert "setlocal DisableDelayedExpansion" in lines
    assert 'set "PYTHONPATH="' in lines
    assert 'set "PYTHONHOME="' in lines
    # %~dp0 is read in a subroutine, and the program is started from what it read
    assert lines[lines.index(":here") + 1] == 'set "ORSS_HERE=%~dp0"'
    (start,) = [line for line in lines if "python.exe" in line]
    assert start.startswith('"%ORSS_HERE%python\\python.exe" -I -B -c "')
    assert start.endswith(" studio %*")
    assert lines.index("call :here") < lines.index(start) < lines.index("exit /b %ORSS_STATUS%")
    # the window of a double click stays open after a failure; a command line's does not wait
    assert 'if not "%ORSS_STATUS%"=="0" pause' in lines
    assert b"pause" not in (tmp_path / "orss.cmd").read_bytes()


def test_the_zip_has_one_folder_fixed_times_and_the_same_bytes(tmp_path: Path) -> None:
    folder = _windows_folder(tmp_path / "orss")
    first, second = tmp_path / "a.zip", tmp_path / "b.zip"
    release.write_zip(folder, first, 1_700_000_000)
    os.utime(folder / "python" / "python.exe", (1, 1))
    release.write_zip(folder, second, 1_700_000_000)
    assert first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(first) as packed:
        names = packed.namelist()
        assert all(name.startswith("orss/") for name in names)
        assert packed.read("orss/python/python.exe") == b"x"
        assert {info.date_time for info in packed.infolist()} == {(2023, 11, 14, 22, 13, 20)}
    assert release.TARGETS["windows-x64"].archive_name == "ORSS-windows-x64.zip"


def test_the_checksum_file_is_that_of_the_archive(tmp_path: Path) -> None:
    archive = tmp_path / "ORSS-linux-x64.tar.gz"
    archive.write_bytes(b"abc")
    sums = release.write_checksum(archive)
    digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert sums.read_bytes() == f"{digest}  {archive.name}\n".encode()


def test_pythons_dbm_module_with_berkeley_db_is_left_out(tmp_path: Path) -> None:
    """WP-2.14q: on Linux ``_dbm`` holds Berkeley DB, which is copyleft."""
    stdlib = f"python/lib/python{release.PYTHON_SERIES}/lib-dynload"
    dbm = f"{stdlib}/_dbm.cpython-312-x86_64-linux-gnu.so"
    assert release.unwanted(dbm)
    assert not release.unwanted(f"{stdlib}/_bz2.cpython-312-x86_64-linux-gnu.so")
    (tmp_path / stdlib).mkdir(parents=True)
    release.check_forbidden(tmp_path)
    (tmp_path / dbm).write_bytes(b"")
    with pytest.raises(release.ReleaseError, match="Berkeley DB"):
        release.check_forbidden(tmp_path)


def test_a_build_says_when_the_source_of_libquadmath_is_missing(tmp_path: Path) -> None:
    said = release.source_note(tmp_path)
    assert said is not None
    assert "mise run libquadmath-source" in said
    (tmp_path / "ORSS-libquadmath-source.tar.xz").write_bytes(b"x")
    assert release.source_note(tmp_path) is None


# --------------------------------------------------- Microsoft's runtime files (WP-2.14q)

_WAIT = "msvcp140_atomic_wait-0123abcd.dll"


def _pe(signed: bool, extra: bytes = b"") -> bytes:
    """A made-up Windows library, with or without a certificate table."""
    head = bytearray(512)
    head[:2] = b"MZ"
    head[0x3C:0x40] = (64).to_bytes(4, "little")
    head[88:90] = (0x20B).to_bytes(2, "little")
    if signed:
        head[88 + 112 + 36 : 88 + 112 + 40] = (8).to_bytes(4, "little")
    return bytes(head) + extra


def _pyarrow(tmp_path: Path) -> tuple[Path, Path]:
    folder = tmp_path / "ORSS"
    site = folder / "python/Lib/site-packages"
    (site / "pyarrow.libs").mkdir(parents=True)
    (folder / "python/python.exe").write_bytes(b"")
    (site / "pyarrow.libs" / _WAIT).write_bytes(_pe(False))
    info = site / "pyarrow-1.0.dist-info"
    info.mkdir()
    (info / "RECORD").write_text(f"pyarrow.libs/{_WAIT},sha256=old,1\n", encoding="utf-8")
    return folder, site


def _visual_studio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *versions: str) -> dict:
    programs = tmp_path / "Program Files (x86)"
    vswhere = programs / "Microsoft Visual Studio/Installer/vswhere.exe"
    vswhere.parent.mkdir(parents=True)
    vswhere.write_bytes(b"")
    studio = tmp_path / "Studio"
    for version in versions:
        crt = studio / f"VC/Redist/MSVC/{version}/x64/Microsoft.VC143.CRT"
        crt.mkdir(parents=True)
        for name in ("msvcp140.dll", "msvcp140_atomic_wait.dll"):
            (crt / name).write_bytes(_pe(True, f"{version} {name}".encode()))
    monkeypatch.setattr(release, "_run", lambda command, env, cwd=None: f"{studio}\n")
    return {"ProgramFiles(x86)": str(programs)}


def test_the_original_microsoft_file_takes_the_changed_ones_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder, site = _pyarrow(tmp_path)
    env = _visual_studio(tmp_path, monkeypatch, "14.9.1", "14.44.2", "v143")
    assert release.replace_microsoft_runtime(folder, env) == []
    libraries = site / "pyarrow.libs"
    # The original bytes, under the name that pyarrow's libraries ask for; newest version.
    assert (libraries / _WAIT).read_bytes().endswith(b"14.44.2 msvcp140_atomic_wait.dll")
    assert (libraries / "msvcp140.dll").read_bytes().endswith(b"14.44.2 msvcp140.dll")
    record = (site / "pyarrow-1.0.dist-info/RECORD").read_text(encoding="utf-8")
    assert "sha256=old" not in record
    for name in (_WAIT, "msvcp140.dll"):
        content = (libraries / name).read_bytes()
        digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).decode()
        assert f"pyarrow.libs/{name},sha256={digest.rstrip('=')},{len(content)}" in record
    assert release.replace_microsoft_runtime(folder, env) == []  # nothing left to change


def test_without_visual_studio_the_file_stays_and_it_is_said(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder, site = _pyarrow(tmp_path)
    assert release.replace_microsoft_runtime(folder, {}) == [_WAIT]
    assert "may not be passed on (licence gap)" in capsys.readouterr().out
    assert (site / "pyarrow.libs" / _WAIT).read_bytes() == _pe(False)
    with pytest.raises(release.ReleaseError, match="licence gap"):
        release.replace_microsoft_runtime(folder, {release.REQUIRE_REDIST: "1"})


@pytest.mark.parametrize(
    ("status", "signer", "good"),
    [
        ("Valid", "CN=Microsoft Corporation, O=Microsoft Corporation, C=US", True),
        ("NotSigned", "", False),
        ("HashMismatch", "O=Microsoft Corporation", False),
        ("Valid", "CN=Someone, O=Someone Else", False),
    ],
)
def test_every_microsoft_file_needs_a_valid_microsoft_signature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str, signer: str, good: bool
) -> None:
    for name in ("python/vcruntime140.dll", "python/x.libs/msvcp140-0a.dll", "python/y.dll"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"")
    seen = {}

    def run(command: Any, env: Any, cwd: Any = None) -> str:
        seen.update(env)
        return f"{status}\r\n{signer}\r\n"

    monkeypatch.setattr(release, "_run", run)
    env = {"PSModulePath": "of PowerShell 7"}
    if good:
        checked = release.check_microsoft_signatures(tmp_path, env)
        assert sorted(checked) == ["python/vcruntime140.dll", "python/x.libs/msvcp140-0a.dll"]
    else:
        with pytest.raises(release.ReleaseError, match="no valid Microsoft signature"):
            release.check_microsoft_signatures(tmp_path, env)
    assert "PSModulePath" not in seen


def test_the_release_build_on_windows_must_replace_the_file() -> None:
    workflow = (_ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    windows = workflow.split("\n  build-windows:")[1].split("\n    steps:")[0]
    assert f'{release.REQUIRE_REDIST}: "1"' in windows
