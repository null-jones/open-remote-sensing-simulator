"""WP-1.4k: the cache of atmosphere tables that runs use."""

import os
from dataclasses import replace
from pathlib import Path

import pytest

from orss.atmosphere import (
    AnalyticBackend,
    AtmosphereState,
    AtmosphereTables,
    DiscreteOrdinatesBackend,
    SunViewGeometry,
    TableCache,
    ViewNode,
    synthetic_solar_irradiance,
)
from orss.atmosphere.views import VIEW_LATTICE_VERSION
from orss.core import SpectralGrid
from orss.errors import CacheStoreError, CacheStoreWarning
from orss.services import table_cache
from orss.services.table_cache import (
    cache_problem,
    cached_compute,
    cached_views,
    table_cache_root,
)

BACKEND = AnalyticBackend(synthetic_solar_irradiance())
STATE = AtmosphereState(
    surface_pressure_hpa=1013.25,
    aod_550nm=0.2,
    angstrom_exponent=1.3,
    aerosol_single_scattering_albedo=0.9,
    aerosol_asymmetry=0.7,
)
GEOMETRY = SunViewGeometry(
    solar_zenith_deg=30.0,
    solar_azimuth_deg=100.0,
    view_zenith_deg=0.0,
    view_azimuth_deg=0.0,
    earth_sun_distance_au=1.0,
)
GRID = SpectralGrid([500.0, 600.0])


def compute(grid: SpectralGrid = GRID) -> AtmosphereTables:
    return cached_compute(BACKEND, STATE, GEOMETRY, grid)


def entries(root: Path) -> list[Path]:
    return sorted(root.rglob("*.npz"))


def test_it_is_on_by_default_in_the_users_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ORSS_TABLE_CACHE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))  # where Windows keeps caches
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    root = table_cache_root()
    assert root is not None
    assert root.is_relative_to(tmp_path)
    assert "orss" in [p.lower() for p in root.parts]
    first = compute()
    assert len(entries(root)) == 1
    assert compute() == first


@pytest.mark.parametrize("value", ["off", "OFF", "0", "none"])
def test_it_can_be_switched_off(value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORSS_TABLE_CACHE", value)
    assert table_cache_root() is None
    assert compute() == BACKEND.compute(STATE, GEOMETRY, GRID)


def test_changed_code_does_not_read_old_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_TABLE_CACHE", str(tmp_path))
    compute()
    monkeypatch.setattr(table_cache, "_fingerprint", lambda: "0" * 16)
    compute()
    assert len({path.parent for path in entries(tmp_path)}) == 2


def test_the_size_is_limited_and_other_files_are_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_TABLE_CACHE", str(tmp_path))
    other = tmp_path / "keep.npz"
    other.write_bytes(b"x" * 2_000_000)
    compute()
    (old,) = [p for p in entries(tmp_path) if p != other]
    os.utime(old, (1.0, 1.0))
    size = old.stat().st_size
    monkeypatch.setattr(table_cache, "_limit_bytes", lambda: size + size // 2)
    compute(SpectralGrid([700.0, 800.0]))
    assert not old.exists()
    assert other.exists()
    assert len(entries(tmp_path)) == 2


def test_an_unusable_directory_still_gives_the_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "file").write_text("not a directory")
    monkeypatch.setenv("ORSS_TABLE_CACHE", str(tmp_path / "file"))
    assert compute() == BACKEND.compute(STATE, GEOMETRY, GRID)


def test_a_changed_request_is_another_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_TABLE_CACHE", str(tmp_path))
    first = compute()
    other = cached_compute(BACKEND, replace(STATE, aod_550nm=0.3), GEOMETRY, GRID)
    assert other != first
    assert len(entries(tmp_path)) == 2


def test_the_cache_folder_may_be_named_with_a_tilde(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", "/somewhere")
    monkeypatch.setenv("USERPROFILE", "/somewhere")  # the home directory on Windows
    monkeypatch.setenv("ORSS_TABLE_CACHE", "~/x")
    assert table_cache_root() == Path("/somewhere/x")


def test_a_cache_folder_that_cannot_be_made_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("")
    monkeypatch.setenv("ORSS_TABLE_CACHE", str(blocker / "cache"))
    problem = cache_problem()
    assert problem is not None
    assert "every run computes them again" in problem
    monkeypatch.setenv("ORSS_TABLE_CACHE", "off")
    assert cache_problem() is None


VIEWS = DiscreteOrdinatesBackend(synthetic_solar_irradiance())
NODES = (ViewNode(0, 0), ViewNode(4, 7), ViewNode(9, 14))


def test_view_nodes_are_stored_singly_and_only_missing_ones_computed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_TABLE_CACHE", str(tmp_path))
    fresh = VIEWS.compute_views(STATE, GEOMETRY, GRID, NODES)
    first = cached_views(VIEWS, STATE, GEOMETRY, GRID, NODES[:2])
    assert len(entries(tmp_path)) == 2

    asked: list[tuple[ViewNode, ...]] = []
    original = DiscreteOrdinatesBackend.compute_views

    def counting(self, state, geometry, grid, nodes):  # type: ignore[no-untyped-def]
        asked.append(tuple(nodes))
        return original(self, state, geometry, grid, nodes)

    monkeypatch.setattr(DiscreteOrdinatesBackend, "compute_views", counting)
    both = cached_views(VIEWS, STATE, GEOMETRY, GRID, NODES)
    assert asked == [(NODES[2],)]
    assert len(entries(tmp_path)) == 3
    assert list(both) == list(NODES)
    for node in NODES:
        assert both[node].content_hash() == fresh[node].content_hash()
    assert first[NODES[0]].content_hash() == fresh[NODES[0]].content_hash()
    # a single view with a node's own geometry is computed, not read from the node's entry
    cached_compute(VIEWS, STATE, NODES[1].geometry(GEOMETRY), GRID)
    assert len(entries(tmp_path)) == 4


def test_view_nodes_without_a_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fresh = VIEWS.compute_views(STATE, GEOMETRY, GRID, NODES[:1])
    (tmp_path / "file").write_text("not a directory")
    for value in ("off", str(tmp_path / "file")):
        monkeypatch.setenv("ORSS_TABLE_CACHE", value)
        assert cached_views(VIEWS, STATE, GEOMETRY, GRID, NODES[:1]) == fresh


def test_nodes_stored_by_another_lattice_are_computed_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_TABLE_CACHE", str(tmp_path))
    cached_views(VIEWS, STATE, GEOMETRY, GRID, [ViewNode(1, 0)])
    monkeypatch.setattr(table_cache, "VIEW_LATTICE_VERSION", VIEW_LATTICE_VERSION + 1)
    cached_views(VIEWS, STATE, GEOMETRY, GRID, [ViewNode(1, 0)])
    assert len(entries(tmp_path)) == 2


def test_the_size_limit_holds_for_views_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_TABLE_CACHE", str(tmp_path))
    nodes = [ViewNode(i, 0) for i in range(6)]
    cached_views(VIEWS, STATE, GEOMETRY, GRID, nodes)
    size = entries(tmp_path)[0].stat().st_size
    monkeypatch.setattr(table_cache, "_limit_bytes", lambda: int(2.5 * size))
    cached_views(VIEWS, STATE, GEOMETRY, GRID, [ViewNode(7, 0)])  # storing it trims
    assert len(entries(tmp_path)) <= 2


def test_a_cache_that_cannot_store_views_still_returns_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORSS_TABLE_CACHE", str(tmp_path))

    def full(*_: object) -> None:
        raise CacheStoreError("disk full")

    monkeypatch.setattr(TableCache, "put", full)
    with pytest.warns(CacheStoreWarning, match="disk full"):
        got = cached_views(VIEWS, STATE, GEOMETRY, GRID, [ViewNode(1, 0)])
    assert list(got) == [ViewNode(1, 0)]
