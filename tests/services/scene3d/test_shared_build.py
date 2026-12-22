"""WP-3d-first-frame: however many views ask, the material pack is opened by one thread."""

from __future__ import annotations

import threading
from collections.abc import Iterator

import pytest

from orss.services import material_library as library
from orss.services.material_library import MaterialLibraryBuilding
from orss.services.scene3d import spectra


@pytest.fixture(autouse=True)
def release_folder(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("ORSS_OPENSPECLIB_DIR", "a-release")
    monkeypatch.delenv("ORSS_MATERIAL_PACK", raising=False)
    spectra._open.cache_clear()
    yield
    spectra._open.cache_clear()


@pytest.mark.parametrize("cached", [False, True])
def test_a_second_request_waits_instead_of_building_again(
    monkeypatch: pytest.MonkeyPatch, cached: bool
) -> None:
    started, finish = threading.Event(), threading.Event()
    opened: list[int] = []
    said: list[bool] = []

    def slow(_: object, **__: object) -> object:
        opened.append(1)
        said.append(library.material_library_building())
        started.set()
        assert finish.wait(10)
        return "the pack"

    monkeypatch.setattr(spectra, "open_materials", slow)
    monkeypatch.setattr(spectra, "starter_pack_cached", lambda: cached)
    first = threading.Thread(target=spectra.configured_pack)
    first.start()
    assert started.wait(10)
    with pytest.raises(MaterialLibraryBuilding):
        spectra.configured_pack()
    finish.set()
    first.join(10)
    assert spectra.configured_pack() == ("the pack", None)
    assert opened == [1]
    # "Building" is said for a build, not for reading a pack that is already saved.
    assert said == [not cached]
