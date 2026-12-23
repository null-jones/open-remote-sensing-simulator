"""WP-2.14k: models by need: the published index as a library, fetching, several libraries."""

import hashlib
import importlib.util
import io
import os
import shutil
import stat
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml
from tests.scene.recipes.published_fixtures import add_model, publishable_library
from tests.services.dataserver import CONTENT, Script, serving

from orss.errors import (
    DataCancelledError,
    DataDownloadError,
    DataSpaceError,
    DataVerificationError,
    DuplicateModelError,
    ModelArchiveError,
    ModelsMissingError,
    UnknownModelError,
)
from orss.scene.recipes.assets import AssetLibrary, install_assets
from orss.scene.recipes.model_index import ModelIndex, shipped_index
from orss.scene.recipes.published import published_library
from orss.services import data, models
from orss.services.data import Catalogue
from orss.services.projects import create_project
from orss.services.recipes import asset_library, recipe_document, save_recipe

FINE_M, COARSE_M = 0.1, 0.5


@pytest.fixture(scope="module")
def release(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A library and the release folder made from it, shared read-only."""
    top = tmp_path_factory.mktemp("release")
    library = publishable_library(top / "library")
    path = Path(__file__).resolve().parents[2] / "scripts/build_models_release.py"
    spec = importlib.util.spec_from_file_location("orss_build_models_release_2", path)
    assert spec
    assert spec.loader
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    _, refused = script.build(library, top / "out", names=())
    assert not refused
    return top


@pytest.fixture
def index(release: Path) -> ModelIndex:
    return ModelIndex.model_validate_json((release / "out/models-index.json").read_bytes())


@pytest.fixture
def server(release: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Script]:
    for path in (release / "out").glob("*.zip"):
        monkeypatch.setitem(CONTENT, path.name, path.read_bytes())
    with serving() as script:
        yield script


@pytest.fixture
def cache(tmp_path: Path) -> Path:
    return tmp_path / "data" / "models" / "models-v1"


@pytest.fixture
def published(
    index: ModelIndex, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> AssetLibrary:
    """The test index as the published models of this process."""
    monkeypatch.delenv("ORSS_ASSET_LIBRARY", raising=False)
    monkeypatch.delenv("ORSS_PUBLISHED_MODELS", raising=False)
    monkeypatch.setattr(models, "shipped_index", lambda: index)
    monkeypatch.setattr(models, "models_cache", lambda: cache)
    return published_library(index, cache)


def _catalogue(server: Script) -> Catalogue:
    return Catalogue.model_validate(
        {
            "schema_version": "1.0.0",
            "hosts": ["127.0.0.1"],
            "datasets": [],
            "schemes": ["http"],
        }
    )


def _fetch(server: Script, requests: dict[str, bool], **options: object) -> tuple[str, ...]:
    return models.fetch_models(
        requests,
        catalogue=_catalogue(server),
        base_url=server.url(""),
        **options,  # type: ignore[arg-type]
    )


def _car_park(library: AssetLibrary | None, pixel_m: float = FINE_M, **values: object) -> str:
    return recipe_document(
        "car_park", {"seed": 3, "bays": 30, "pixel_m": pixel_m, **values}, library
    ).text


# ---------------------------------------------------------------- the same scene


@pytest.mark.parametrize("pixel_m", [FINE_M, COARSE_M])
@pytest.mark.parametrize("recipe", ["car_park", "lawn"])
def test_the_same_scene_before_and_after_fetching(
    release: Path,
    published: AssetLibrary,
    server: Script,
    cache: Path,
    recipe: str,
    pixel_m: float,
) -> None:
    """The same seed gives the same document with the user's complete library, with the index
    before anything is fetched, after, and with both."""
    local = AssetLibrary.open([release / "library"])
    parameters = {"seed": 7, "pixel_m": pixel_m, "maps": True}
    text = recipe_document(recipe, parameters, local).text
    assert "type: mesh" in text
    assert recipe_document(recipe, parameters, published).text == text
    assert recipe_document(recipe, parameters, local.over(published)).text == text
    everything = dict.fromkeys((m.id for m in models.shipped_index().models), True)
    _fetch(server, everything)
    assert recipe_document(recipe, parameters, published).text == text
    assert recipe_document(recipe, parameters, AssetLibrary.open([cache])).text == text


def test_a_local_library_keeps_its_scene(release: Path, published: AssetLibrary) -> None:
    """AC: with a complete local library the published index changes nothing, down to the
    hashes of the assets a dataset build is named after."""
    local = AssetLibrary.open([release / "library"])
    both = asset_library([release / "library"], published=True)
    assert both is not None
    assert set(both.assets) == set(local.assets)
    for name, asset in both.assets.items():
        assert not asset.published
        assert asset.manifest == local.assets[name].manifest
        assert asset.tag == local.assets[name].tag


def test_the_published_models_are_off_unless_asked(
    published: AssetLibrary, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert asset_library() is None
    monkeypatch.setenv("ORSS_PUBLISHED_MODELS", "on")
    found = asset_library()
    assert found is not None
    assert set(found.assets) == set(published.assets)
    assert asset_library(published=False) is None


def test_the_shipped_index_makes_scenes(tmp_path: Path) -> None:
    """The recipes choose from the index that ships with ORSS with no model on the computer:
    real models, at a fine and a coarse pixel, and the references credit them."""
    library = published_library(shipped_index(), tmp_path / "none")
    assert len(library.assets) > 60
    for pixel_m in (FINE_M, COARSE_M):
        built = recipe_document("car_park", {"seed": 1, "pixel_m": pixel_m}, library)
        assert not [i for i in built.issues if i.severity == "error"]
        assert "type: mesh" in built.text
        assert "CC-BY-4.0" in built.text
    assert not (tmp_path / "none").exists()


def test_a_scene_without_maps_needs_its_building(
    release: Path, published: AssetLibrary, server: Script
) -> None:
    """Without maps the roof is drawn from the mesh, so it must be there: ORSS says which
    model, rather than writing another scene. Once fetched the scene is the local one."""
    with pytest.raises(ModelsMissingError) as error:
        _car_park(published, maps=False, building="office_small")
    assert error.value.models == ("office_small",)
    _fetch(server, {"office_small": True})
    local = AssetLibrary.open([release / "library"])
    expected = _car_park(local, maps=False, building="office_small")
    assert _car_park(published, maps=False, building="office_small") == expected


def test_scaled_maps_need_the_model(published: AssetLibrary, server: Script) -> None:
    with pytest.raises(ModelsMissingError):
        _car_park(published, building="office_small", map_max_side=32)
    _fetch(server, {"office_small": True})
    assert ".32.png" in _car_park(published, building="office_small", map_max_side=32)


# ---------------------------------------------------------------- what a scene needs


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    create_project(root, "p")
    return root


def _save(project: Path, library: AssetLibrary, **values: object) -> str:
    saved = save_recipe(
        project, "park", "car_park", {"seed": 3, "bays": 30, **values}, library=library
    )
    assert saved.valid
    return saved.message


@pytest.mark.parametrize("pixel_m", [FINE_M, COARSE_M])
def test_needed_then_fetched(
    release: Path,
    published: AssetLibrary,
    server: Script,
    project: Path,
    cache: Path,
    pixel_m: float,
) -> None:
    """The scene lists what it lacks with the download's size; L1 is asked for vehicles only
    at 0.15 m or finer and for plants always; fetching installs what the local library would."""
    message = _save(project, published, pixel_m=pixel_m)
    assert "have to be fetched" in message
    assert not (project / "documents/scenes/assets").exists()
    needed = models.scene_models(project, "park", published)
    by_id = {m.id: m for m in needed.models}
    assert any(m.category == "vehicles" for m in needed.models)
    for model in needed.models:
        fine = model.category == "vegetation" or pixel_m <= 0.15
        entry = models.shipped_index().get(model.id)
        assert entry is not None
        assert entry.l1 is not None
        assert model.fine == (fine and model.category != "buildings" or model.fine)
        assert model.download_bytes == entry.base.bytes + (entry.l1.bytes if model.fine else 0)
        if model.category == "vehicles":
            assert model.fine == (pixel_m <= 0.15)
        assert model.licence == "CC-BY-4.0"
    assert needed.total_bytes == sum(m.download_bytes for m in needed.models)

    order: list[str] = []
    fetched = _fetch(
        server,
        models.scene_requests(project, "park", published),
        progress=lambda p: order.append(p.name),
    )
    assert set(fetched) == set(by_id)
    assert list(dict.fromkeys(order)) == sorted(by_id, key=lambda i: (by_id[i].download_bytes, i))
    asked = {name for name, _ in server.requests}
    assert asked == {
        f"{m.id}.{kind}.zip"
        for m in needed.models
        for kind in (("base", "l1") if m.fine else ("base",))
    }
    assert models.scene_models(project, "park", published).total_bytes == 0
    models.install_into_scene(project, "park", published)
    assert models.scene_models(project, "park", published).models == ()

    other = project.parent / "other"
    create_project(other, "o")
    _save(other, AssetLibrary.open([release / "library"]), pixel_m=pixel_m)
    mine, theirs = project / "documents/scenes", other / "documents/scenes"
    names = sorted(p.relative_to(theirs) for p in theirs.rglob("*") if p.is_file())
    assert names == sorted(p.relative_to(mine) for p in mine.rglob("*") if p.is_file())
    for name in names:
        if "assets" in name.parts:
            assert (mine / name).read_bytes() == (theirs / name).read_bytes()
    # nothing is left of the download but the models
    assert not list((cache / ".partial").glob("*/*"))


def test_an_install_without_the_models_says_which(
    published: AssetLibrary, project: Path, tmp_path: Path
) -> None:
    _save(project, published, pixel_m=FINE_M)
    document = yaml.safe_load(_car_park(published))
    with pytest.raises(ModelsMissingError) as error:
        install_assets(document, published, tmp_path / "out")
    assert error.value.models
    assert not (tmp_path / "out").exists()


def test_an_unknown_model_fetches_nothing(
    published: AssetLibrary, server: Script, cache: Path
) -> None:
    with pytest.raises(UnknownModelError):
        _fetch(server, {"suv_compact": False, "nothing": False})
    assert not server.requests
    assert not cache.exists()


# ---------------------------------------------------------------- failures


def test_cancelling_leaves_no_half_model(
    published: AssetLibrary, server: Script, cache: Path
) -> None:
    """Cancelled after the base archive arrived and before L1: no folder of the model; the next
    run goes on."""
    base = models.shipped_index().get("suv_compact")
    assert base is not None
    with pytest.raises(DataCancelledError):
        _fetch(
            server,
            {"suv_compact": True},
            cancelled=lambda: any(n.endswith(".l1.zip") for n, _ in server.requests),
        )
    assert not (cache / "vehicles/suv_compact").exists()
    assert _fetch(server, {"suv_compact": True}) == ("suv_compact",)
    assert (cache / "vehicles/suv_compact/third_party/l1.glb").is_file()


def test_a_cut_off_download_goes_on(
    published: AssetLibrary, server: Script, cache: Path
) -> None:
    server.plan["suv_compact.base.zip"] = ["cut:100"]
    with pytest.raises(DataDownloadError):
        _fetch(server, {"suv_compact": False})
    assert not (cache / "vehicles").exists()
    _fetch(server, {"suv_compact": False})
    assert server.requests[-1][1]["Range"] == "bytes=100-"
    assert (cache / "vehicles/suv_compact/asset.yaml").is_file()


@pytest.mark.parametrize("step", ["changed", "shorter", "html", "status:404"])
def test_a_wrong_download_is_not_used(
    published: AssetLibrary, server: Script, cache: Path, step: str
) -> None:
    server.plan["suv_compact.base.zip"] = [step]
    with pytest.raises((DataVerificationError, DataDownloadError)):
        _fetch(server, {"suv_compact": False})
    assert not (cache / "vehicles").exists()


def test_fine_added_to_a_model_already_there(
    published: AssetLibrary, server: Script, cache: Path
) -> None:
    _fetch(server, {"suv_compact": False})
    server.requests.clear()
    _fetch(server, {"suv_compact": True})
    assert [n for n, _ in server.requests] == ["suv_compact.l1.zip"]
    assert (cache / "vehicles/suv_compact/third_party/l1.glb").is_file()
    server.requests.clear()
    assert _fetch(server, {"suv_compact": True}) == ()
    assert not server.requests


def test_no_room(
    published: AssetLibrary, server: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "disk_usage", lambda _: shutil._ntuple_diskusage(1, 1, 0))
    with pytest.raises(DataSpaceError):
        _fetch(server, {"suv_compact": False})
    assert not server.requests


def _repack(release: Path, change: str) -> bytes:
    """The base archive of suv_compact, made hostile."""
    with zipfile.ZipFile(release / "out/suv_compact.base.zip") as source:
        content = {i.filename: source.read(i) for i in source.infolist()}
    out = io.BytesIO()
    level = "vehicles/suv_compact/third_party/l0.glb"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data_ in content.items():
            info = zipfile.ZipInfo(name)
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            if name == level:
                if change == "traversal":
                    info.filename = "vehicles/suv_compact/../../../escaped"
                elif change == "absolute":
                    info.filename = "/tmp/escaped"  # noqa: S108
                elif change == "link":
                    info.external_attr = (stat.S_IFLNK | 0o777) << 16
                elif change == "bomb":
                    data_ = bytes(50_000_000)
                elif change == "content":
                    data_ = bytes(len(data_))
                elif change == "missing":
                    continue
            archive.writestr(info, data_)
        if change == "extra":
            archive.writestr("vehicles/suv_compact/run.sh", "no")
        if change == "twice":
            with pytest.warns(UserWarning, match="Duplicate name"):
                archive.writestr(level, content[level])
    return b"not a zip" if change == "not_zip" else out.getvalue()


HOSTILE = [
    "traversal", "absolute", "link", "bomb", "content", "missing", "extra", "twice", "not_zip",
]  # fmt: skip


@pytest.mark.parametrize("change", HOSTILE)
def test_a_hostile_archive_is_refused(
    release: Path,
    index: ModelIndex,
    published: AssetLibrary,
    server: Script,
    cache: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """Even where the archive has the size and sum the index states (a bad release), only the
    listed files are taken: nothing is written outside and no model appears."""
    data_ = _repack(release, change)
    entry = index.get("suv_compact")
    assert entry is not None
    base = entry.base.model_copy(
        update={"bytes": len(data_), "sha256": hashlib.sha256(data_).hexdigest()}
    )
    changed = tuple(
        m.model_copy(update={"base": base}) if m.id == entry.id else m for m in index.models
    )
    monkeypatch.setattr(
        models, "shipped_index", lambda: index.model_copy(update={"models": changed})
    )
    monkeypatch.setitem(CONTENT, "suv_compact.base.zip", data_)
    with pytest.raises(ModelArchiveError):
        _fetch(server, {"suv_compact": False})
    assert not (cache / "vehicles").exists()
    assert not list(tmp_path.rglob("escaped"))
    assert not list((cache / ".partial").rglob("*.glb"))
    assert not list((cache / ".partial").rglob("*.part"))


def test_addresses_are_the_release_of_the_repository() -> None:
    assert models.BASE_URL == (
        "https://github.com/null-jones/open-remote-sensing-simulator/releases/download/models-v1/"
    )
    assert data.load_catalogue().allows(models.BASE_URL + "suv_compact.base.zip")


# ---------------------------------------------------------------- several libraries


def _one(root: Path, model_id: str, category: str = "vehicles", width: float = 1.8) -> Path:
    add_model(root, category, model_id, (4.0, width, 1.5), None,
              [{"name": "body", "material_class": "paint.automotive.white"}])  # fmt: skip
    return root


def test_two_folders_and_one_name(tmp_path: Path) -> None:
    """One id for two models is refused and both places are named; the same model twice, or
    different ids, are fine."""
    first = _one(tmp_path / "first", "truck_private")
    other = _one(tmp_path / "other", "truck_private", width=2.0)
    with pytest.raises(DuplicateModelError) as error:
        AssetLibrary.open([first, other])
    assert str((first / "vehicles/truck_private").resolve()) in str(error.value)
    assert str((other / "vehicles/truck_private").resolve()) in str(error.value)
    shutil.copytree(first, tmp_path / "copy")
    assert set(AssetLibrary.open([first, tmp_path / "copy"]).assets) == {"truck_private"}
    second = _one(tmp_path / "second", "van_private")
    assert set(AssetLibrary.open([first, second]).assets) == {"truck_private", "van_private"}


def test_private_folders_with_the_published_models(
    published: AssetLibrary,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    project: Path,
) -> None:
    """Private folders named in ORSS_ASSET_LIBRARY join the published models; a user's model
    of a published id wins; private models are never among those to fetch."""
    private = _one(tmp_path / "private", "suv_compact", width=1.7)
    calibration = _one(tmp_path / "calibration_only", "target_own", "calibration")
    second = _one(tmp_path / "second", "van_secret")
    monkeypatch.setenv(
        "ORSS_ASSET_LIBRARY", os.pathsep.join(map(str, (private, calibration, second)))
    )
    found = asset_library(published=True)
    assert found is not None
    assert not found.assets["suv_compact"].published
    assert found.assets["suv_compact"].width_m == 1.7
    assert not found.assets["van_secret"].published
    assert found.assets["hatchback_compact"].published
    # a folder that holds only categories no recipe draws from goes on working
    monkeypatch.setenv("ORSS_ASSET_LIBRARY", str(calibration))
    alone = asset_library(published=True)
    assert alone is not None
    assert set(alone.assets) == set(published.assets)
    monkeypatch.setenv("ORSS_ASSET_LIBRARY", str(private))
    library = asset_library(published=True)
    assert library is not None
    _save(project, library, pixel_m=FINE_M)
    needed = {m.id for m in models.scene_models(project, "park", library).models}
    assert "suv_compact" not in needed
    assert not needed & {"van_secret", "target_own"}
