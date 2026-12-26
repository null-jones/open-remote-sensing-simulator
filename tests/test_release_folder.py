"""WP-2.14c: the built release folder works on its own, also ``orss studio`` and a job.

Builds the folder for this system, unpacks the archive at another path (with a space and a
non-ASCII letter), removes the build, and uses what is left with an empty environment: no uv
or Python on PATH, a home of its own, the folder read-only. Needs uv, the Rust toolchain, a
built Studio (mise run studio-build), and uv's cache or a network. Some minutes. The data comes
from the data release, or from the folder ``ORSS_RELEASE_DATA`` names.
"""

import json
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
#: Imports everything ORSS imports, also inside functions, then uses Parquet. Run by the
#: folder's own interpreter.
_EVERY_IMPORT = """
import ast, importlib, pathlib, pkgutil, sys, tempfile
import orss

# the extras a download does not hold
absent = {"mitsuba", "drjit", "hapi", "sasktran2"}
# standard modules of the other system, imported behind a platform guard
absent |= {"fcntl"} if sys.platform == "win32" else {"msvcrt", "winreg", "_winapi"}
package = pathlib.Path(orss.__path__[0])
names = {m.name for m in pkgutil.walk_packages([str(package)], "orss.")} - {"orss.__main__"}
for source in package.rglob("*.py"):
    for node in ast.walk(ast.parse(source.read_text("utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
failed = []
for name in sorted(names):
    if name.split(".")[0] in absent or name.startswith("orss.render.mitsuba"):
        continue
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as error:
        # "from x import y" where y is not a module
        parent = name.rpartition(".")[0]
        if error.name == name and hasattr(sys.modules.get(parent), name.rpartition(".")[2]):
            continue
        failed.append(f"{name}: {error}")
    except Exception as error:
        failed.append(f"{name}: {type(error).__name__}: {error}")
assert not failed, failed

import orss_core
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset
import pyarrow.parquet as pq

with tempfile.TemporaryDirectory() as folder:
    path = pathlib.Path(folder) / "t.parquet"
    table = pa.table({"name": ["a", "b"], "values": [[1.0, 2.0], [3.0, None]]})
    pq.write_table(table, path, compression="zstd")
    assert pq.ParquetFile(path).read().equals(table)
    assert pyarrow.dataset.dataset(path).to_table().equals(table)
    assert pc.sum(pc.list_flatten(table["values"])).as_py() == 6.0
print("imports and parquet ok", len(names))
"""


def _snapshot(folder: Path) -> dict[str, tuple[int, int]]:
    found = {}
    for directory, subfolders, files in folder.walk():
        for name in (*subfolders, *files):
            info = (directory / name).lstat()
            found[(directory / name).relative_to(folder).as_posix()] = (
                info.st_size,
                info.st_mtime_ns,
            )
    return found


def _set_writable(folder: Path, writable: bool) -> None:
    for directory, _, files in folder.walk():
        for path in (directory, *(directory / name for name in files)):
            if not path.is_symlink():
                mode = stat.S_IMODE(path.stat().st_mode)
                path.chmod(mode | 0o200 if writable else mode & ~0o222)


#: An archive that is already built, to test that very file instead of building one.
_ARCHIVE = "ORSS_RELEASE_ARCHIVE"
#: A folder with the files of the data release, to build without downloading them.
_DATA = "ORSS_RELEASE_DATA"


def _build(out: Path) -> Path:
    if shutil.which("uv") is None:
        pytest.skip("needs uv on PATH")
    if not (_ROOT / "studio" / "dist" / "index.html").is_file():
        pytest.skip("needs a built Studio (mise run studio-build)")
    command = [sys.executable, str(_ROOT / "scripts/build_release.py"), "--out", str(out)]
    if given := os.environ.get(_DATA):
        command += ["--data", given]
    done = subprocess.run(command, capture_output=True, text=True, timeout=1800, check=False)
    sys.stdout.write(done.stdout)
    assert done.returncode == 0, done.stderr
    (archive,) = out.glob("ORSS-*.dmg" if sys.platform == "darwin" else "ORSS-*.tar.gz")
    return archive


def _unpack(archive: Path, target: Path) -> Path:
    """The folder ``orss``: out of the archive, or out of ``ORSS.app`` in the disk image."""
    if archive.suffix != ".dmg":
        with tarfile.open(archive) as tar:
            tar.extractall(target, filter="tar")
        return target / "orss"
    mount = target / "image"
    mount.mkdir(parents=True)
    attach = ["hdiutil", "attach", "-readonly", "-nobrowse", "-noautoopen", "-mountpoint"]
    subprocess.run([*attach, str(mount), str(archive)], check=True, capture_output=True)
    try:
        app = target / "ORSS.app"
        subprocess.run(["ditto", str(mount / "ORSS.app"), str(app)], check=True)
    finally:
        subprocess.run(["hdiutil", "detach", "-force", str(mount)], check=False)
    mount.rmdir()
    return app / "Contents" / "Resources" / "orss"


@pytest.fixture(scope="module")
def moved(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """The folder, built, archived, unpacked elsewhere and made read-only; the build removed."""
    if os.name != "posix":
        pytest.skip("on macOS or Linux")
    base = tmp_path_factory.mktemp("release")
    out = base / "out"
    given = os.environ.get(_ARCHIVE)
    archive = Path(given) if given else _build(out)
    target = base / "moved hêre"
    folder = _unpack(archive, target)
    shutil.rmtree(out, ignore_errors=True)
    _set_writable(folder, False)
    try:
        yield folder
    finally:
        _set_writable(folder, True)
        shutil.rmtree(base)


@pytest.fixture
def empty(tmp_path: Path) -> dict[str, str]:
    """The environment of ``env -i`` with a home of its own."""
    home = tmp_path / "home"
    home.mkdir()
    return {"HOME": str(home)}


def _run(
    command: list[str], env: dict[str, str], cwd: Path, timeout: float = 900
) -> subprocess.CompletedProcess[str]:
    started = time.monotonic()
    done = subprocess.run(
        command, env=env, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False
    )
    took = time.monotonic() - started
    sys.stdout.write(f"{took:.1f} s  {' '.join(command[1:])[:60]}\n")
    assert done.returncode == 0, done.stdout + done.stderr
    return done


@pytest.mark.slow
@pytest.mark.external
def test_the_moved_folder_runs_with_an_empty_environment(
    moved: Path, empty: dict[str, str], tmp_path: Path
) -> None:
    before = _snapshot(moved)
    orss = str(moved / "orss")
    for _ in range(2):  # the second start is the usual one
        version = _run([orss, "--version"], empty, tmp_path)
    assert version.stdout.startswith("orss ")

    report = json.loads(_run([orss, "doctor", "--json"], empty, tmp_path).stdout)
    renderer = next(c for c in report["components"] if c["name"] == "Renderer")
    assert renderer["available"], renderer

    (example,) = moved.glob("python/lib/python*/site-packages/orss/examples/flat_site_*.run.yaml")
    out = tmp_path / "flat"
    done = _run([orss, "run", str(example), "--preview", "-o", str(out)], empty, tmp_path)
    assert list(out.glob("*.zarr")), done.stdout
    assert _snapshot(moved) == before


@pytest.mark.slow
@pytest.mark.external
def test_the_folder_ignores_the_users_python(
    moved: Path, empty: dict[str, str], tmp_path: Path
) -> None:
    trap = tmp_path / "trap"
    version = next(moved.glob("python/lib/python3.*")).name
    user_site = Path(empty["HOME"], ".local", "lib", version, "site-packages")
    for folder in (trap / "orss", user_site / "orss", tmp_path / "orss"):
        folder.mkdir(parents=True)
        (folder / "__init__.py").write_text("raise SystemExit('the wrong orss')\n")
    hostile = {**empty, "PYTHONPATH": str(trap), "PYTHONHOME": str(trap), "PYTHONSTARTUP": "x"}
    assert _run([str(moved / "orss"), "--version"], hostile, tmp_path).stdout.startswith("orss ")


@pytest.mark.slow
@pytest.mark.external
def test_every_import_and_parquet_work_without_what_was_left_out(
    moved: Path, empty: dict[str, str], tmp_path: Path
) -> None:
    before = _snapshot(moved)
    python = next(moved.glob("python/bin/python3.[0-9]*"))
    env = {**empty, "PYTHONDONTWRITEBYTECODE": "1"}
    done = _run([str(python), "-I", "-B", "-c", _EVERY_IMPORT], env, tmp_path)
    assert "imports and parquet ok" in done.stdout
    for part in ("*flight*", "*s3*"):
        assert not list(moved.glob(f"python/lib/python*/site-packages/pyarrow/{part}"))
    assert _snapshot(moved) == before


@pytest.mark.slow
@pytest.mark.external
def test_the_folder_serves_the_studio(moved: Path, empty: dict[str, str], tmp_path: Path) -> None:
    before = _snapshot(moved)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    log = tmp_path / "serve.log"
    started = time.monotonic()
    with log.open("w") as sink:
        server = subprocess.Popen(
            [str(moved / "orss"), "serve", "--port", str(port)],
            env=empty,
            cwd=tmp_path,
            stdout=sink,
            stderr=sink,
        )
    try:
        end = time.monotonic() + 120
        while True:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as answer:
                    page = answer.read()
                break
            except (urllib.error.URLError, OSError):
                assert server.poll() is None, log.read_text()
                assert time.monotonic() < end, log.read_text()
                time.sleep(0.2)
        sys.stdout.write(f"the page answered after {time.monotonic() - started:.1f} s\n")
        assert b'<div id="root">' in page
    finally:
        server.terminate()
        server.wait(timeout=30)
    assert _snapshot(moved) == before


class _Studio:
    """``orss studio --no-browser`` of the folder, and the address it prints."""

    def __init__(self, command: list[str], env: dict[str, str], cwd: Path, log: Path) -> None:
        self.log = log
        with log.open("w") as sink:
            self.process = subprocess.Popen(command, env=env, cwd=cwd, stdout=sink, stderr=sink)

    def address(self) -> str:
        end = time.monotonic() + 180
        while True:
            found = re.search(r"http://127\.0\.0\.1:\d+/\?token=\S+", self.log.read_text())
            if found:
                return found.group()
            assert self.process.poll() is None, self.log.read_text()
            assert time.monotonic() < end, self.log.read_text()
            time.sleep(0.2)


def _call(url: str, cookie: str, body: object = None, method: str = "") -> object:
    request = urllib.request.Request(  # noqa: S310 - our own server
        url,
        data=None if body is None else json.dumps(body).encode(),
        method=method or ("GET" if body is None else "POST"),
        headers={"Cookie": cookie, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as answer:  # noqa: S310
        return json.loads(answer.read())


def _cookie(address: str) -> str:
    """What a browser gets for the one-time address."""
    with urllib.request.urlopen(address, timeout=60) as answer:  # noqa: S310
        return str(answer.headers["Set-Cookie"]).partition(";")[0]


@pytest.mark.slow
@pytest.mark.external
def test_orss_studio_from_the_read_only_folder_runs_a_job_and_quits(
    moved: Path, empty: dict[str, str], tmp_path: Path
) -> None:
    before = _snapshot(moved)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    started = time.monotonic()
    studio = _Studio(
        [str(moved / "orss"), "studio", "--no-browser", "--port", str(port)],
        empty,
        tmp_path,
        tmp_path / "studio.log",
    )
    try:
        address = studio.address()
        sys.stdout.write(f"studio answered after {time.monotonic() - started:.1f} s\n")
        cookie = _cookie(address)
        base = address.partition("/?")[0] + "/api/v1"
        assert Path(empty["HOME"], "ORSS").is_dir()  # the workspace of an installed ORSS

        # a second start, by the other launcher, finds the one that runs
        again = _run([str(moved / "orss-studio"), "--no-browser"], empty, tmp_path, 120)
        assert f"127.0.0.1:{port}/?token=" in again.stderr

        _call(f"{base}/projects", cookie, {"slug": "flat", "name": "Flat"})
        for kind, name in (("scene", "flat_site"), ("run", "flat_site_sentinel2")):
            example = _call(f"{base}/examples/{kind}/{name}", cookie)
            assert isinstance(example, dict)
            url = f"{base}/projects/flat/documents/{kind}/{name}"
            _call(url, cookie, {"content": example["text"]}, "PUT")
        job = _call(
            f"{base}/projects/flat/jobs",
            cookie,
            {
                "operation": "render.run",
                "parameters": {"preview": True},
                "run_name": "flat_site_sentinel2",
            },
        )
        assert isinstance(job, dict)
        end = time.monotonic() + 600
        while job["state"] not in ("succeeded", "failed", "cancelled"):
            assert time.monotonic() < end, job
            time.sleep(1)
            found = _call(f"{base}/jobs/{job['job_id']}", cookie)
            assert isinstance(found, dict)
            job = found
        assert job["state"] == "succeeded", job
        sys.stdout.write(f"job done after {time.monotonic() - started:.1f} s\n")

        said = _call(f"{base}/studio/quit", cookie, {})
        assert said == {"quit": True, "running_jobs": 0}
        assert studio.process.wait(timeout=60) == 0, studio.log.read_text()
    finally:
        if studio.process.poll() is None:
            studio.process.terminate()
            studio.process.wait(timeout=30)
    assert _snapshot(moved) == before


@pytest.mark.slow
@pytest.mark.external
def test_data_list_names_the_users_data_folder(
    moved: Path, empty: dict[str, str], tmp_path: Path
) -> None:
    before = _snapshot(moved)
    listed = _run([str(moved / "orss"), "data", "list", "--long"], empty, tmp_path).stdout
    home = Path(empty["HOME"])
    data = (
        home / "Library" / "Application Support" / "ORSS"
        if sys.platform == "darwin"
        else home / ".local" / "share" / "orss"
    )
    # every data folder it names is the user's; what is in use came in the folder
    paths = re.findall(r"data folder: (.+)", listed)
    assert paths, listed
    assert all(Path(path).is_relative_to(data) for path in paths), listed
    assert listed.count("included with ORSS") >= 3, listed
    assert str(_ROOT) not in listed
    assert _snapshot(moved) == before


@pytest.mark.slow
@pytest.mark.external
def test_a_fresh_folder_without_network_simulates_the_car_park(
    moved: Path, empty: dict[str, str], tmp_path: Path
) -> None:
    """WP-2.14n2 AC4: an empty home, no ORSS_ variable, every proxy at a closed port: the car
    park is simulated with measured spectra, the measured sun and gas absorption, all of which
    came in the folder, and ``ATTRIBUTION.md`` credits them."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        closed = f"http://127.0.0.1:{probe.getsockname()[1]}"
    offline = dict.fromkeys(("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"), closed)
    before = _snapshot(moved)
    (example,) = moved.glob("python/lib/python*/site-packages/orss/examples/car_park_demo.run.yaml")
    out = tmp_path / "car park"
    command = [str(moved / "orss"), "run", str(example), "--preview", "--verbose"]
    command += ["-o", str(out)]
    done = _run(command, {**empty, **offline}, tmp_path)
    said = done.stdout + done.stderr
    assert said.count("included with the application") >= 3, said
    (attribution,) = out.rglob("ATTRIBUTION.md")
    credits = attribution.read_text("utf-8")
    assert "## Data files" in credits
    assert "TSIS-1 Hybrid Solar Reference Spectrum" in credits
    assert "Gas absorption table calculated by ORSS (data-v1)" in credits
    assert "USGS Spectral Library" in credits
    (document,) = out.rglob("product.zarr/zarr.json")
    record = json.loads(document.read_text("utf-8"))["attributes"]["provenance"]["extra"]
    assert [file["version"] for file in record["data_files"]] == ["data-v1", "data-v1"]
    assert [file["sha256_of"] for file in record["data_files"]] == ["file", "contents"]
    assert record["gas_table"]["sha256"] == record["data_files"][1]["sha256"]
    assert _snapshot(moved) == before
