"""WP-2.14k2: the faults the review of "Models by need" found, and those its mutations did not
catch."""

# ruff: noqa: F811 - the fixtures of test_models are imported, then named as parameters

import gzip
import importlib.util
import io
import json
import os
import shutil
import struct
import zipfile
from pathlib import Path
from types import ModuleType

import pytest
import yaml
from tests.scene.recipes.published_fixtures import add_model, publishable_library
from tests.services.dataserver import CONTENT, Script
from tests.services.test_models import (  # noqa: F401 - fixtures
    _catalogue,
    _fetch,
    _save,
    cache,
    index,
    project,
    published,
    release,
    server,
)

from orss._fsutil import try_lock
from orss.errors import (
    AssetLibraryError,
    DataBusyError,
    DataDownloadError,
    DataError,
    DataVerificationError,
    ModelsMissingError,
)
from orss.scene.recipes import model_index
from orss.scene.recipes.assets import AssetLibrary, install_assets
from orss.scene.recipes.model_index import ModelIndex
from orss.services import models
from orss.services.recipes import (
    path_free,
    published_wanted,
    recipe_document,
    without_local_paths,
)
from orss.specs.codes import IssueCode

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/build_models_release.py"


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("orss_build_models_release_3", SCRIPT)
    assert spec
    assert spec.loader
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def _get(server: Script, cache: Path, model_id: str = "bench_park") -> Path:
    assert _fetch(server, {model_id: True}) == (model_id,)
    (found,) = cache.glob(f"*/{model_id}")
    return found


# ---------------------------------------------------------------- the cache


@pytest.mark.parametrize("damage", ["same size", "shorter"])
def test_a_damaged_file_in_the_cache_is_found_and_replaced(
    published: AssetLibrary, server: Script, cache: Path, damage: str
) -> None:
    mesh = _get(server, cache) / "third_party/l0.glb"
    whole = mesh.read_bytes()
    mesh.write_bytes(bytes(len(whole)) if damage == "same size" else whole[:-1])
    # without a fetch, a file of the right size passes; a fetch reads every byte
    (needed,) = models.needed_models({"bench_park": True}).models
    assert (needed.download_bytes == 0) == (damage == "same size")
    assert _fetch(server, {"bench_park": True}) == ("bench_park",)
    assert mesh.read_bytes() == whole
    assert _fetch(server, {"bench_park": True}) == ()


def test_a_model_another_process_is_getting_is_left_alone(
    published: AssetLibrary, server: Script, cache: Path
) -> None:
    (cache / ".partial").mkdir(parents=True)
    lock = try_lock(cache / ".partial/bench_park.lock")
    assert lock is not None
    try:
        with pytest.raises(DataBusyError):
            _fetch(server, {"bench_park": True})
    finally:
        os.close(lock)
    assert not list(cache.glob("*/bench_park"))


@pytest.mark.parametrize("where", ["category", "staging"])
def test_nothing_is_written_through_a_link_in_the_cache(
    published: AssetLibrary,
    server: Script,
    cache: Path,
    tmp_path: Path,
    index: ModelIndex,
    where: str,
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    entry = index.get("bench_park")
    assert entry
    cache.mkdir(parents=True)
    link = cache / (entry.category if where == "category" else ".partial")
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(DataError, match="symbolic link"):
        _fetch(server, {"bench_park": True})
    assert not list(outside.iterdir())


def test_an_archive_with_another_checksum_is_refused(
    published: AssetLibrary,
    server: Script,
    cache: Path,
    index: ModelIndex,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same files and size in another zip: only the archive's SHA-256 tells."""
    entry = index.get("bench_park")
    assert entry
    data = bytearray(CONTENT[entry.base.file])
    data[10] ^= 1  # the time of the first member
    with zipfile.ZipFile(io.BytesIO(bytes(data))) as changed:
        assert changed.testzip() is None
    monkeypatch.setitem(CONTENT, entry.base.file, bytes(data))
    with pytest.raises(DataVerificationError, match="SHA-256"):
        _fetch(server, {"bench_park": False})
    assert not (cache / entry.category / "bench_park").exists()


def test_a_missing_archive_asks_for_an_update(
    published: AssetLibrary, server: Script, index: ModelIndex
) -> None:
    entry = index.get("bench_park")
    assert entry
    server.plan[entry.base.file] = ["status:404"]
    with pytest.raises(DataDownloadError, match="update ORSS"):
        _fetch(server, {"bench_park": False})


# ---------------------------------------------------------------- what counts as there


def _installed(published: AssetLibrary, server: Script, tmp_path: Path) -> tuple[dict, Path]:
    built = recipe_document(
        "car_park", {"seed": 3, "bays": 30, "pixel_m": 0.1, "maps": True}, published
    )
    everything = dict.fromkeys((m.id for m in models.shipped_index().models), True)
    _fetch(server, everything)
    beside = tmp_path / "beside"
    beside.mkdir()
    install_assets(built.document, published, beside)
    return dict(built.document), beside


@pytest.mark.parametrize("gone", ["ATTRIBUTION.md", "asset.yaml", "maps"])
def test_a_model_without_its_credit_or_maps_is_missing(
    published: AssetLibrary, server: Script, tmp_path: Path, gone: str
) -> None:
    document, beside = _installed(published, server, tmp_path)
    assert models._lacking(document, published, beside) == {}
    if gone == "maps":
        found = sorted(beside.glob("assets/*/office_small.*/maps/*.png"))
        assert found
    else:
        found = sorted(beside.glob(f"assets/*/office_small.*/{gone}"))
    found[0].unlink()
    assert "office_small" in models._lacking(document, published, beside)


def test_an_install_stopped_in_the_middle_leaves_no_model_that_counts(
    published: AssetLibrary,
    server: Script,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whatever file the install stops at, no model is there without its credit and maps."""
    from orss.scene.recipes import assets

    document, whole = _installed(published, server, tmp_path)
    count = sum(1 for p in whole.rglob("*") if p.is_file())
    everyone = set(models._lacking(document, published, tmp_path / "nothing"))
    real = assets._put
    for stop in range(0, count, 3):
        beside = tmp_path / f"stop{stop}"
        beside.mkdir()
        left = stop

        def put(target: Path, data: bytes, name: str) -> bool:
            nonlocal left
            if left == 0:
                raise OSError("stopped")
            left -= 1
            return real(target, data, name)

        monkeypatch.setattr(assets, "_put", put)
        with pytest.raises(AssetLibraryError):
            install_assets(document, published, beside)
        monkeypatch.setattr(assets, "_put", real)
        lacking = set(models._lacking(document, published, beside))
        assert lacking <= everyone
        for mesh in beside.glob("assets/*/*/*.glb"):
            folder = mesh.parent
            assert (folder / "ATTRIBUTION.md").is_file()
            assert (folder / "asset.yaml").is_file()


def _other(tmp_path: Path) -> AssetLibrary:
    """A library of the user's own with a model of a published id and another manifest."""
    add_model(tmp_path / "own", "vehicles", "hatchback_compact", (4.2, 1.8, 1.5), 0.05,
              [{"name": "body", "material_class": "paint.automotive.white"}])  # fmt: skip
    return AssetLibrary.open([tmp_path / "own"])


def test_a_model_of_the_users_own_does_not_hide_the_published_one(
    published: AssetLibrary, project: Path, tmp_path: Path, server: Script, cache: Path
) -> None:
    both = _other(tmp_path).over(published)
    assert "hatchback_compact" in both.shadowed
    _save(project, published)  # the scene was made without that library
    needed = models.scene_models(project, "park", both, cache=cache)
    assert "hatchback_compact" in [m.id for m in needed.models]
    assert needed.unknown_paths == ()
    requests = models.scene_requests(project, "park", both)
    _fetch(server, requests)
    models.install_into_scene(project, "park", both)
    assert models.scene_models(project, "park", both, cache=cache).models == ()


def test_models_of_the_users_own_are_never_asked_for(
    published: AssetLibrary, project: Path, tmp_path: Path, cache: Path
) -> None:
    both = _other(tmp_path).over(published)
    _save(project, both)  # drawn with the user's hatchback
    ids = [m.id for m in models.scene_models(project, "park", both, cache=cache).models]
    assert ids
    scene = yaml.safe_load((project / "documents/scenes/park.yaml").read_text())
    own = both.assets["hatchback_compact"]
    drawn = [
        o["geometry"]["path"]
        for o in scene["objects"].values()
        if "hatchback_compact" in str(o["geometry"].get("path", ""))
    ]
    assert drawn
    assert all(f".{own.tag}/" in p for p in drawn)
    assert "hatchback_compact" not in ids
    assert "hatchback_compact" not in models.scene_requests(project, "park", both)


def test_a_mesh_nothing_knows_is_reported(
    published: AssetLibrary, project: Path, cache: Path
) -> None:
    _save(project, published)
    path = project / "documents/scenes/park.yaml"
    scene = yaml.safe_load(path.read_text())
    name, entry = next(
        (k, o) for k, o in scene["objects"].items() if "assets/" in str(o["geometry"])
    )
    entry["geometry"]["path"] = "assets/vehicles/gone.0123456789/l0.glb"
    assert models._unknown(scene, published, path.parent) == (
        "assets/vehicles/gone.0123456789/l0.glb",
    ), name


# ---------------------------------------------------------------- saving, settings, paths


def test_a_saved_scene_says_once_what_is_missing(published: AssetLibrary, project: Path) -> None:
    from orss.services.recipes import save_recipe

    saved = save_recipe(
        project, "park", "car_park", {"seed": 3, "bays": 30, "pixel_m": 0.1}, library=published
    )
    codes = [i.code for i in saved.warnings]
    assert codes.count(IssueCode.MISSING_MODELS.value) == 1
    assert IssueCode.MESH_NOT_FOUND.value not in codes


@pytest.mark.parametrize(
    ("value", "wanted"),
    [("on", True), ("TRUE", True), ("yes", True), ("off", False), ("false", False), ("no", False)],
)
def test_the_switch(monkeypatch: pytest.MonkeyPatch, value: str, wanted: bool) -> None:
    monkeypatch.setenv("ORSS_PUBLISHED_MODELS", value)
    assert published_wanted() is wanted


@pytest.mark.parametrize("value", ["1", "0", "enabled", "onn"])
def test_the_switch_refuses_anything_else(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("ORSS_PUBLISHED_MODELS", value)
    with pytest.raises(AssetLibraryError, match="on, off, true"):
        published_wanted()


def test_no_path_of_this_computer_in_an_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = tmp_path / "private"
    monkeypatch.setenv("ORSS_ASSET_LIBRARY", str(library))
    error = path_free(AssetLibraryError(f"the asset library {library}/x is not a directory"))
    assert str(error) == f"the asset library <asset library>{os.sep}x is not a directory"
    assert type(error) is AssetLibraryError
    assert without_local_paths(f"in {Path.home()}{os.sep}x") == f"in ~{os.sep}x"


def test_the_shipped_index_is_bounded_and_of_this_release(
    monkeypatch: pytest.MonkeyPatch, index: ModelIndex
) -> None:
    assert model_index.read_index(index.to_gzip()).models == index.models
    data = json.loads(index.to_json())
    data["release"] = "models-v9"
    with pytest.raises(AssetLibraryError, match="release"):
        model_index.read_index(gzip.compress(json.dumps(data).encode()))
    monkeypatch.setattr(model_index, "MAX_INDEX_BYTES", 100)
    with pytest.raises(AssetLibraryError, match="larger"):
        model_index.read_index(index.to_gzip())


def test_the_published_library_is_built_once(published: AssetLibrary) -> None:
    assert models.published_assets() is models.published_assets()


# ---------------------------------------------------------------- the build script


def _refused(tmp_path: Path, change: object) -> dict[str, str]:
    library = publishable_library(tmp_path / "library")
    assert callable(change)
    change(library)
    _, refused = _script().build(library, tmp_path / "out", names=("someoneelse",))
    return dict(refused)


def _manifest(folder: Path, **values: object) -> None:
    path = folder / "asset.yaml"
    data = yaml.safe_load(path.read_text())
    for key, value in values.items():
        if key == "licence_url":
            data["provenance"][key] = value
        else:
            data[key] = value
    path.write_text(yaml.safe_dump(data))


BENCH = "infrastructure/bench_park"


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (lambda r: (r / BENCH / "DO_NOT_PUBLISH").touch(), "DO_NOT_PUBLISH"),
        (lambda r: (r / "infrastructure/DO_NOT_PUBLISH").touch(), "DO_NOT_PUBLISH"),
        (lambda r: _manifest(r / BENCH, publish=False), "publish in asset.yaml"),
        (
            lambda r: _manifest(r / BENCH, licence_url="https://example.org/by-nc/4.0/"),
            "not the page",
        ),
    ],
    ids=["model mark", "category mark", "manifest mark", "licence link"],
)
def test_what_is_not_to_be_published(tmp_path: Path, change: object, said: str) -> None:
    refused = _refused(tmp_path, change)
    assert said in refused[BENCH]


@pytest.mark.parametrize(
    ("category", "model", "said"),
    [
        ("secret_project", "drone_x", "not one that is published"),
        ("vehicles", "Drone X", "a-z, 0-9"),
    ],
)
def test_other_categories_and_names_are_refused(
    tmp_path: Path, category: str, model: str, said: str
) -> None:
    def add(library: Path) -> None:
        shutil.copytree(library / BENCH, library / category / model)

    refused = _refused(tmp_path, add)
    assert said in refused[f"{category}/{model}"]
    assert not list((tmp_path / "out").glob("drone*"))
    assert not list((tmp_path / "out").glob("Drone*"))


def _glb(document: dict[str, object], binary: bytes) -> bytes:
    text = json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    binary += b"\0" * (-len(binary) % 4)
    body = struct.pack("<I4s", len(text), b"JSON") + text
    body += struct.pack("<I4s", len(binary), b"BIN\0") + binary
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def _png(*chunks: tuple[bytes, bytes], after: bytes = b"") -> bytes:
    out = b"\x89PNG\r\n\x1a\n"
    for kind, body in (*chunks, (b"IEND", b"")):
        out += struct.pack(">I4s", len(body), kind) + body + b"\0\0\0\0"
    return out + after


@pytest.mark.parametrize(
    "data",
    [
        _glb({}, b"xx /Users/someone/models/a.blend"),
        _glb({}, b"xx someoneelse xx"),
        _glb({"extras": {"from": "/Volumes/disk/models"}}, b""),
        _glb({"extras": {"from": "\\\\server\\share\\a"}}, b""),
        _glb({"extras": {"from": "data: of /home/someone/a"}}, b""),
        _glb({}, b"") + struct.pack("<I4s", 0, b"ABCD"),
    ],
    ids=["binary path", "binary name", "volume", "network", "data text", "third chunk"],
)
def test_private_data_in_a_mesh_is_found(data: bytes) -> None:
    script = _script()
    if data[8:12] != struct.pack("<I", len(data)):  # the third chunk: state the whole length
        data = data[:8] + struct.pack("<I", len(data)) + data[12:]
    with pytest.raises(script.Refused):
        script.check_glb(data, "mesh", ("someoneelse",))


@pytest.mark.parametrize(
    "image",
    [_png((b"prVt", b"hidden")), _png(after=b"more")],
    ids=["unknown chunk", "after the end"],
)
def test_an_image_that_cannot_be_checked_is_refused(image: bytes) -> None:
    script = _script()
    with pytest.raises(script.Refused):
        script.check_image(image, "map", ())
    script.check_image(_png(), "map", ())


def test_a_source_licence_page_is_accepted(tmp_path: Path) -> None:
    def change(library: Path) -> None:
        path = library / BENCH / "asset.yaml"
        data = yaml.safe_load(path.read_text())
        data["provenance"].update(
            licence="CC0-1.0",
            licence_url="https://polyhaven.com/license",
            source_url="https://polyhaven.com/a/bench",
        )
        path.write_text(yaml.safe_dump(data))
        (library / BENCH / "ATTRIBUTION.md").write_text(
            f"{data['provenance']['author']} CC0-1.0 https://polyhaven.com/a/bench\n"
        )

    assert _refused(tmp_path, change) == {}


def test_a_library_missing_a_model_stops_a_data_set() -> None:
    from orss.services.datasets import _ends_the_build

    assert _ends_the_build(ModelsMissingError(["bench_park"]))
    assert _ends_the_build(AssetLibraryError("level does not match the SHA-256"))
    assert not _ends_the_build(ValueError("a fault of the chip"))
