"""WP-2.14a: the wheel holds the Studio's pages, and an installed ORSS works.

The first tests build a wheel from the real build configuration around a stand-in package, in
a moment. The last builds the real wheel, installs it in an empty environment outside the
checkout and uses it; it needs the built Studio, uv and uv's cache or a network.
"""

import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_OPT_OUT = "ORSS_WHEEL_WITHOUT_STUDIO"


def _stand_in(folder: Path, *, studio: bool) -> Path:
    """The repository's build configuration around a package of one line."""
    folder.mkdir()
    for name in ("pyproject.toml", "hatch_build.py", "LICENSE", "NOTICE", "README.md"):
        shutil.copy(_ROOT / name, folder / name)
    (folder / "src" / "orss").mkdir(parents=True)
    (folder / "src" / "orss" / "__init__.py").write_text('__version__ = "0.1.0.dev0"\n')
    (folder / "examples").mkdir()
    (folder / "examples" / "one.run.yaml").write_text("kind: run\n")
    fonts = folder / "studio" / "src" / "ui" / "fonts"
    fonts.mkdir(parents=True)
    (fonts / "OFL.txt").write_text("licence")
    if studio:
        (folder / "studio" / "dist" / "assets").mkdir(parents=True)
        (folder / "studio" / "dist" / "index.html").write_text("<p>studio</p>")
        (folder / "studio" / "dist" / "THIRD-PARTY-NOTICES.txt").write_text("notices")
        (folder / "studio" / "dist" / "assets" / "app.js").write_text("1")
    return folder


def _wheel(root: Path, out: Path) -> set[str]:
    from hatchling.builders.wheel import WheelBuilder

    (artifact,) = WheelBuilder(str(root)).build(directory=str(out), versions=["standard"])
    with zipfile.ZipFile(artifact) as archive:
        return set(archive.namelist())


_PAGES = {
    "orss/studio_dist/index.html",
    "orss/studio_dist/assets/app.js",
    "orss/studio_dist/OFL.txt",
    "orss/studio_dist/THIRD-PARTY-NOTICES.txt",
}


def test_the_wheel_holds_the_studio_and_the_examples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(_OPT_OUT, raising=False)
    names = _wheel(_stand_in(tmp_path / "p", studio=True), tmp_path / "dist")
    assert names >= _PAGES | {"orss/examples/one.run.yaml"}


def test_a_wheel_without_the_studio_does_not_build_unasked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(_OPT_OUT, raising=False)
    root = _stand_in(tmp_path / "p", studio=False)
    with pytest.raises(RuntimeError, match=r"Studio is not built.*ORSS_WHEEL_WITHOUT_STUDIO"):
        _wheel(root, tmp_path / "dist")
    monkeypatch.setenv(_OPT_OUT, "1")
    names = _wheel(root, tmp_path / "dist")
    assert "orss/__init__.py" in names
    assert not [n for n in names if n.startswith("orss/studio_dist")]


def test_pages_without_their_notices_do_not_go_into_a_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-2.14d: not even with the switch that allows a wheel without pages."""
    monkeypatch.setenv(_OPT_OUT, "1")
    root = _stand_in(tmp_path / "p", studio=True)
    (root / "studio" / "dist" / "THIRD-PARTY-NOTICES.txt").unlink()
    with pytest.raises(RuntimeError, match=r"no THIRD-PARTY-NOTICES\.txt"):
        _wheel(root, tmp_path / "dist")


def test_the_sdist_carries_the_pages_a_wheel_needs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hatchling.builders.sdist import SdistBuilder

    monkeypatch.delenv(_OPT_OUT, raising=False)
    root = _stand_in(tmp_path / "p", studio=True)
    (root / ".gitignore").write_text("studio/dist/\n")
    (artifact,) = SdistBuilder(str(root)).build(directory=str(tmp_path), versions=["standard"])
    with tarfile.open(artifact) as archive:
        archive.extractall(tmp_path / "from-sdist", filter="data")
    (unpacked,) = (tmp_path / "from-sdist").iterdir()
    assert _wheel(unpacked, tmp_path / "dist") >= _PAGES


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=10) as answer:  # noqa: S310 - our own server
        body: bytes = answer.read()
    return body


@pytest.mark.slow
@pytest.mark.external
def test_the_installed_wheel_simulates_and_serves(tmp_path: Path) -> None:
    """Outside any checkout, with an empty home: the flat site, then the Studio's page."""
    uv = shutil.which("uv")
    if uv is None or not (_ROOT / "studio" / "dist" / "index.html").is_file():
        pytest.skip("needs uv on PATH and a built Studio (mise run studio-build)")
    home = tmp_path / "home"
    home.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ORSS_", "PYTHON", "XDG_"))}
    env.pop("VIRTUAL_ENV", None)
    run = {"check": True, "cwd": tmp_path, "env": env, "timeout": 900}
    cache = subprocess.run([uv, "cache", "dir"], capture_output=True, text=True, **run)
    env["UV_CACHE_DIR"] = cache.stdout.strip()
    env["HOME"] = str(home)
    subprocess.run([uv, "build", "--wheel", "--out-dir", str(tmp_path), str(_ROOT)], **run)
    (wheel,) = tmp_path.glob("orss-*.whl")
    subprocess.run([uv, "venv", "--python", sys.executable, "env"], **run)
    python = tmp_path / "env" / "bin" / "python"
    subprocess.run([uv, "pip", "install", "--python", str(python), str(wheel)], **run)
    orss = str(python.parent / "orss")
    where = subprocess.run(
        [str(python), "-I", "-c", "import orss; print(orss.__path__[0])"],
        capture_output=True,
        text=True,
        **run,
    )
    package = Path(where.stdout.strip())
    assert package.is_relative_to(tmp_path / "env")

    example = package / "examples" / "flat_site_sentinel2.run.yaml"
    out = tmp_path / "flat"
    subprocess.run([orss, "run", str(example), "--preview", "-o", str(out)], **run)
    assert (out / "summary.json").is_file()

    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    with (tmp_path / "serve.log").open("w") as log:
        server = subprocess.Popen(
            [orss, "serve", "--port", str(port)], cwd=tmp_path, env=env, stdout=log, stderr=log
        )
        try:
            deadline = time.monotonic() + 300
            while True:
                assert server.poll() is None, (tmp_path / "serve.log").read_text()
                try:
                    page = _get(url + "/").decode()
                    break
                except urllib.error.URLError:
                    assert time.monotonic() < deadline
                    time.sleep(0.5)
            script = page.split('src="', 1)[1].split('"', 1)[0]
            assert len(_get(url + script)) > 10_000
            while True:
                renderer = json.loads(_get(url + "/api/v1/info"))["renderer"]
                if renderer["can_simulate"] is not None:
                    break
                assert time.monotonic() < deadline
                time.sleep(0.5)
            assert renderer["can_simulate"], renderer
        finally:
            server.terminate()
            server.wait(60)
    assert (home / "ORSS").is_dir()
