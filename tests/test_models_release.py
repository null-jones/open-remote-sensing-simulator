"""WP-2.14k: ``scripts/build_models_release.py`` makes the folder of release ``models-v1``."""

import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path
from types import ModuleType

import pytest
import yaml
from tests.scene.recipes.published_fixtures import (
    add_model,
    glb,
    png,
    publishable_library,
)

from orss.scene.recipes.assets import AssetLibrary
from orss.scene.recipes.model_index import ModelIndex, shipped_index


@pytest.fixture(scope="module")
def script() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts/build_models_release.py"
    spec = importlib.util.spec_from_file_location("orss_build_models_release", path)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _files(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir())}


def test_the_release_folder(tmp_path: Path, script: ModuleType) -> None:
    """One base and one L1 archive for each model, the index, the README with every credit and
    SHA256SUMS; no preview; unzipped, the archives are a library ORSS reads."""
    library = publishable_library(tmp_path / "lib")
    out = tmp_path / "out"
    index, refused = script.build(library, out, index_out=tmp_path / "index.gz", names=())
    assert not refused
    assert len(index.models) == 11
    names = {f"{m.id}.{kind}.zip" for m in index.models for kind in ("base", "l1")}
    assert set(_files(out)) == names | {"README.md", "SHA256SUMS", "models-index.json"}
    assert ModelIndex.model_validate_json((out / "models-index.json").read_bytes()) == index
    for line in (out / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    readme = (out / "README.md").read_text()
    assert all(f"### {m.id} " in readme for m in index.models)
    assert readme.count("by A. Maker") == 11

    office = index.get("office_small")
    assert office is not None
    assert office.l1 is not None
    assert [m.path for m in office.base.members] == [
        "ATTRIBUTION.md",
        "asset.yaml",
        "maps/shade.png",
        "third_party/l0.glb",
    ]
    assert [m.path for m in office.l1.members] == ["ATTRIBUTION.md", "third_party/l1.glb"]
    assert office.map_sides == {"maps/shade.png": 64}
    whole = tmp_path / "unzipped"
    for path in out.glob("*.zip"):
        with zipfile.ZipFile(path) as archive:
            assert not any("preview" in n for n in archive.namelist())
            archive.extractall(whole)
    assert set(AssetLibrary.open([whole]).assets) == set(AssetLibrary.open([library]).assets)


def test_the_same_input_gives_the_same_bytes(tmp_path: Path, script: ModuleType) -> None:
    first = publishable_library(tmp_path / "a")
    second = publishable_library(tmp_path / "b")
    script.build(first, tmp_path / "1", index_out=tmp_path / "1.gz", names=())
    script.build(second, tmp_path / "2", index_out=tmp_path / "2.gz", names=())
    assert _files(tmp_path / "1") == _files(tmp_path / "2")
    assert (tmp_path / "1.gz").read_bytes() == (tmp_path / "2.gz").read_bytes()


def _manifest(folder: Path, **changes: object) -> None:
    loaded = yaml.safe_load((folder / "asset.yaml").read_text())
    loaded["provenance"].update(changes)
    (folder / "asset.yaml").write_text(yaml.safe_dump(loaded))


def _level(folder: Path, data: bytes) -> None:
    """Replace L0 and state its new checksum."""
    (folder / "third_party/l0.glb").write_bytes(data)
    loaded = yaml.safe_load((folder / "asset.yaml").read_text())
    loaded["levels"]["L0"]["sha256"] = hashlib.sha256(data).hexdigest()
    (folder / "asset.yaml").write_text(yaml.safe_dump(loaded))


def _texture(data: bytes) -> bytes:
    document = {
        "images": [{"bufferView": 0, "mimeType": "image/png"}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(data)}],
    }
    return glb(document, data)


BAD = {
    "no_author": (lambda f: _manifest(f, author=""), "no author"),
    "no_link": (lambda f: _manifest(f, source_url=""), "no source_url"),
    "no_licence": (lambda f: _manifest(f, licence=""), "no licence"),
    "no_licence_link": (lambda f: _manifest(f, licence_url=""), "no licence_url"),
    "no_text": (lambda f: (f / "ATTRIBUTION.md").unlink(), "ATTRIBUTION.md"),
    "share_alike": (lambda f: _manifest(f, licence="CC-BY-SA-4.0"), "is not CC0-1.0"),
    "old_licence": (lambda f: _manifest(f, licence="CC-BY-3.0"), "is not CC0-1.0"),
    "changed": (
        lambda f: (f / "third_party/l0.glb").write_bytes(glb({"extras": 1})),
        "does not match the SHA-256",
    ),
    "changed_l1": (
        lambda f: (f / "third_party/l1.glb").write_bytes(b"other"),
        "does not match the SHA-256",
    ),
    "local_path": (
        lambda f: _level(f, glb({"extras": {"file": "/Users/bob/x.blend"}})),
        "a local path",
    ),
    "windows_path": (
        lambda f: _level(f, glb({"nodes": [{"name": "C:\\models\\car"}]})),
        "a local path",
    ),
    "home_path": (
        lambda f: _manifest(f, modifications=["from /home/bob/model.glb"]),
        "a local path",
    ),
    "email": (lambda f: _manifest(f, modifications=["by bob@example.org"]), "an e-mail address"),
    "image_comment": (
        lambda f: _level(f, _texture(png(8, "drawn by bob@example.org"))),
        "the metadata of image 0",
    ),
    "user": (lambda f: _manifest(f, title="made by Zebedee"), "this computer's user"),
    "not_a_model": (lambda f: _level(f, b"solid ascii stl"), "glTF"),
    "no_digest": (
        lambda f: (f / "asset.yaml").write_text(
            "\n".join(
                line for line in (f / "asset.yaml").read_text().splitlines() if "sha256" not in line
            )
        ),
        "SHA-256",
    ),
}


@pytest.mark.parametrize("case", sorted(BAD))
def test_a_model_is_refused_and_named(tmp_path: Path, script: ModuleType, case: str) -> None:
    """Each refusal is reported with its reason, nothing of the model is written, and the
    others are built. The attribution of the fixture names author, link and licence, so a
    changed manifest is what is judged."""
    library = tmp_path / "lib"
    for name in ("good", "bad"):
        add_model(library, "vehicles", name, (4.0, 1.8, 1.5), None,
                  [{"name": "body", "material_class": "paint.automotive.white"}])  # fmt: skip
    change, reason = BAD[case]
    change(library / "vehicles/bad")
    index, refused = script.build(library, tmp_path / "out", names=("zebedee",))
    assert [m.id for m in index.models] == ["good"]
    assert list(refused) == ["vehicles/bad"]
    assert reason in refused["vehicles/bad"]
    assert not list((tmp_path / "out").glob("bad.*"))
    assert "bad" not in (tmp_path / "out/README.md").read_text()


def test_a_link_in_a_model_is_refused(tmp_path: Path, script: ModuleType) -> None:
    library = publishable_library(tmp_path / "lib")
    secret = tmp_path / "secret.glb"
    secret.write_bytes(glb())
    level = library / "vehicles/suv_compact/third_party/l0.glb"
    level.unlink()
    level.symlink_to(secret)
    _, refused = script.build(library, tmp_path / "out", names=())
    assert "a link" in refused["vehicles/suv_compact"]


def test_a_folder_with_files_is_not_written_into(tmp_path: Path, script: ModuleType) -> None:
    library = publishable_library(tmp_path / "lib")
    (tmp_path / "out").mkdir()
    (tmp_path / "out/mine").write_text("keep")
    with pytest.raises(SystemExit, match="not empty"):
        script.build(library, tmp_path / "out", names=())
    assert (tmp_path / "out/mine").read_text() == "keep"


def test_main_says_what_it_refused(
    tmp_path: Path, script: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    library = publishable_library(tmp_path / "lib")
    _manifest(library / "vehicles/suv_compact", author="")
    assert script.main([str(library), "--out", str(tmp_path / "out")]) == 1
    printed = capsys.readouterr().out
    assert "10 models, 20 archives" in printed
    assert "refused vehicles/suv_compact: no author" in printed


def test_the_shipped_index() -> None:
    """The index that comes with ORSS: every model with its credit, a licence of the two, about
    0.1 MB packed and nothing private."""
    index = shipped_index()
    assert index.release == "models-v1"
    assert len(index.models) == 118
    assert {m.licence for m in index.models} <= {"CC0-1.0", "CC-BY-4.0"}
    assert all(m.author and m.source_url and m.attribution for m in index.models)
    data = json.dumps(index.model_dump(mode="json"))
    assert "/Users/" not in data
    assert "/home/" not in data
    path = Path(__file__).resolve().parents[1] / "src/orss/scene/recipes/models_index.json.gz"
    assert path.stat().st_size < 500_000
