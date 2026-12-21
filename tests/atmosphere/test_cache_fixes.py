"""Tests for the WP-1.4g review fixes to the atmosphere table cache (findings A1 to A8)."""

from __future__ import annotations

import errno
import os
import shutil
import threading
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from orss.atmosphere import cache as cache_module
from orss.atmosphere.cache import TableCache, backend_class_name, cache_key
from orss.atmosphere.model import (
    AtmosphereState,
    AtmosphereTables,
    NoAtmosphereBackend,
    SunViewGeometry,
)
from orss.atmosphere.solar_irradiance import synthetic_solar_irradiance
from orss.core import SpectralGrid
from orss.errors import (
    CacheDirectoryError,
    CacheKeyError,
    CacheStoreError,
    CacheStoreWarning,
    TableValueError,
)

GRID = SpectralGrid.regular(400.0, 410.0, 1.0)
SOLAR = synthetic_solar_irradiance()
STATE = AtmosphereState(
    surface_pressure_hpa=1013.25,
    aod_550nm=0.1,
    angstrom_exponent=1.3,
    aerosol_single_scattering_albedo=0.95,
    aerosol_asymmetry=0.7,
)
GEOMETRY = SunViewGeometry(
    solar_zenith_deg=35.0,
    solar_azimuth_deg=150.0,
    view_zenith_deg=10.0,
    view_azimuth_deg=20.0,
    earth_sun_distance_au=0.983,
)


class SlowBackend(NoAtmosphereBackend):
    """Counts calls, sleeps briefly, can fail the first ``failures`` calls, can block."""

    def __init__(self, delay_s: float = 0.0, failures: int = 0) -> None:
        super().__init__(SOLAR)
        object.__setattr__(self, "_calls", 0)
        object.__setattr__(self, "_guard", threading.Lock())
        object.__setattr__(self, "_delay_s", delay_s)
        object.__setattr__(self, "_failures", failures)
        object.__setattr__(self, "gate", None)
        object.__setattr__(self, "entered", threading.Event())

    @property
    def calls(self) -> int:
        return int(self._calls)  # type: ignore[attr-defined]

    def compute(
        self, state: AtmosphereState, geometry: SunViewGeometry, grid: SpectralGrid
    ) -> AtmosphereTables:
        with self._guard:  # type: ignore[attr-defined]
            self._calls += 1  # type: ignore[attr-defined]
            call = self._calls  # type: ignore[attr-defined]
        self.entered.set()  # type: ignore[attr-defined]
        if self.gate is not None:  # type: ignore[attr-defined]
            assert self.gate.wait(30)  # type: ignore[attr-defined]
        threading.Event().wait(self._delay_s)  # type: ignore[attr-defined]
        if call <= self._failures:  # type: ignore[attr-defined]
            raise RuntimeError(f"backend failure on call {call}")
        return super().compute(state, geometry, grid)


BACKEND = NoAtmosphereBackend(SOLAR)


def tables() -> AtmosphereTables:
    return BACKEND.compute(STATE, GEOMETRY, GRID)


def leftovers(directory: Path) -> list[str]:
    return [p.name for p in directory.iterdir() if not p.name.endswith(".npz")]


def entry(cache: TableCache, backend: Any = BACKEND) -> Path:
    key = cache_key(
        backend.name, backend.version, backend_class_name(backend), STATE, GEOMETRY, GRID
    )
    return cache.directory / f"{key}.npz"


# ------------------------------------------------------------------ A1


class TestA1ReadErrors:
    def test_unreadable_entry_errors_are_a_miss_and_delete(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """WP-1.4g A1: ValueError and KeyError from reading an entry are a miss; the file goes."""
        cache = TableCache(tmp_path)
        for exc in (ValueError("bad"), KeyError("m"), EOFError(), OSError("io")):
            cache.put(tables(), BACKEND)
            path = entry(cache)

            def boom(*_a: Any, _exc: BaseException = exc, **_k: Any) -> Any:
                raise _exc

            monkeypatch.setattr(cache_module, "_validate", boom)
            assert cache.get(BACKEND, STATE, GEOMETRY, GRID) is None
            assert not path.exists()
            monkeypatch.undo()

    @pytest.mark.parametrize(
        "exc", [MemoryError(), KeyboardInterrupt(), RuntimeError("bug"), TypeError("bug")]
    )
    def test_other_errors_propagate_and_keep_the_entry(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: BaseException
    ) -> None:
        """WP-1.4g A1: MemoryError, KeyboardInterrupt and programming errors are not a miss;
        they propagate and the (possibly fine) entry is not deleted."""
        cache = TableCache(tmp_path)
        cache.put(tables(), BACKEND)
        path = entry(cache)

        def boom(*_a: Any, **_k: Any) -> Any:
            raise exc

        monkeypatch.setattr(cache_module, "_validate", boom)
        with pytest.raises(type(exc)):
            cache.get(BACKEND, STATE, GEOMETRY, GRID)
        assert path.exists()


# ------------------------------------------------------------------ A2


def inject_fsync_enospc(monkeypatch: pytest.MonkeyPatch) -> OSError:
    error = OSError(errno.ENOSPC, "No space left on device")

    def fsync(_fd: int) -> None:
        raise error

    monkeypatch.setattr(os, "fsync", fsync)
    return error


def inject_replace_denied(monkeypatch: pytest.MonkeyPatch) -> OSError:
    error = PermissionError(errno.EACCES, "Permission denied")

    def replace(_src: Any, _dst: Any) -> None:
        raise error

    monkeypatch.setattr(os, "replace", replace)
    return error


class TestA2StoreFailures:
    @pytest.mark.parametrize("inject", [inject_fsync_enospc, inject_replace_denied])
    def test_put_raises_cache_store_error_with_cause(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inject: Any
    ) -> None:
        """WP-1.4g A2: a failed store raises CacheStoreError, original as __cause__, no temp
        file left."""
        cache = TableCache(tmp_path)
        error = inject(monkeypatch)
        with pytest.raises(CacheStoreError) as info:
            cache.put(tables(), BACKEND)
        assert info.value.__cause__ is error
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize("inject", [inject_fsync_enospc, inject_replace_denied])
    def test_get_or_compute_returns_the_result_and_warns(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inject: Any
    ) -> None:
        """WP-1.4g A2: a failed store never loses the computed tables: they are returned with
        a CacheStoreWarning, and no temporary file is left."""
        cache = TableCache(tmp_path)
        inject(monkeypatch)
        with pytest.warns(CacheStoreWarning, match="not cached"):
            result = cache.get_or_compute(BACKEND, STATE, GEOMETRY, GRID)
        assert result == tables()
        assert list(tmp_path.iterdir()) == []

    def test_warning_is_not_an_exception_unless_filtered_so(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """WP-1.4g A2: the caller can escalate the warning with the standard filter."""
        cache = TableCache(tmp_path)
        inject_fsync_enospc(monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("error", CacheStoreWarning)
            with pytest.raises(CacheStoreWarning):
                cache.get_or_compute(BACKEND, STATE, GEOMETRY, GRID)

    def test_directory_cannot_be_recreated(self, tmp_path: Path) -> None:
        """WP-1.4g A2: if the directory was replaced by a file, put raises CacheStoreError."""
        cache = TableCache(tmp_path / "c")
        shutil.rmtree(cache.directory)
        cache.directory.write_text("now a file")
        with pytest.raises(CacheStoreError):
            cache.put(tables(), BACKEND)
        with pytest.warns(CacheStoreWarning):
            assert cache.get_or_compute(BACKEND, STATE, GEOMETRY, GRID) == tables()
        with pytest.raises(CacheDirectoryError):
            cache.keys()  # a path that is a file cannot be listed


# ------------------------------------------------------------------ A3


class TestA3DirectoryDisappears:
    def test_reads_see_an_empty_cache_and_writes_recreate(self, tmp_path: Path) -> None:
        """WP-1.4g A3: after the directory is deleted len/keys/get/clear treat it as empty,
        get_or_compute recomputes and recreates the directory; nothing built-in is raised."""
        cache = TableCache(tmp_path / "c")
        cache.put(tables(), BACKEND)
        shutil.rmtree(cache.directory)
        assert len(cache) == 0
        assert cache.keys() == ()
        assert cache.get(BACKEND, STATE, GEOMETRY, GRID) is None
        cache.clear()
        result = cache.get_or_compute(BACKEND, STATE, GEOMETRY, GRID)
        assert result == tables()
        assert len(cache) == 1
        shutil.rmtree(cache.directory)
        cache.put(tables(), BACKEND)
        assert len(cache) == 1


# ------------------------------------------------------------------ A4


class TestA4RelativeDirectory:
    def test_relative_directory_is_resolved_at_construction(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """WP-1.4g A4: a change of working directory does not move the cache."""
        first = tmp_path / "first"
        second = tmp_path / "second"
        first.mkdir()
        second.mkdir()
        monkeypatch.chdir(first)
        cache = TableCache("rel")
        assert cache.directory.is_absolute()
        assert cache.directory == first / "rel"
        monkeypatch.chdir(second)
        cache.put(tables(), BACKEND)
        assert len(list((first / "rel").glob("*.npz"))) == 1
        assert not (second / "rel").exists()
        assert len(cache) == 1


# ------------------------------------------------------------------ A5


class TestA5Surrogates:
    @pytest.mark.parametrize("field", ["backend_name", "backend_version", "backend_class"])
    def test_cache_key_refuses_lone_surrogate(self, field: str) -> None:
        """WP-1.4g A5: unencodable text raises CacheKeyError naming the field."""
        args = {"backend_name": "b", "backend_version": "1", "backend_class": "m.C"}
        args[field] = "x\ud800y"
        with pytest.raises(CacheKeyError, match=field):
            cache_key(args["backend_name"], args["backend_version"], args["backend_class"],
                      STATE, GEOMETRY, GRID)  # fmt: skip

    def test_cache_methods_raise_the_cache_error_not_unicode_error(self, tmp_path: Path) -> None:
        """WP-1.4g A5: get and get_or_compute with a surrogate in the backend name raise
        CacheKeyError, never UnicodeEncodeError."""

        class Bad(NoAtmosphereBackend):
            @property
            def name(self) -> str:
                return "bad\ud800"

        cache = TableCache(tmp_path)
        bad = Bad(SOLAR)
        with pytest.raises(CacheKeyError, match="backend_name"):
            cache.get(bad, STATE, GEOMETRY, GRID)
        with pytest.raises(CacheKeyError, match="backend_name"):
            cache.get_or_compute(bad, STATE, GEOMETRY, GRID)
        # Item 5 of WP-1.4h: the tables themselves refuse the surrogate, so a backend that
        # produces it fails at construction of its tables, naming the field.
        with pytest.raises(TableValueError, match="backend_name"):
            bad.compute(STATE, GEOMETRY, GRID)


# ------------------------------------------------------------------ A6


class TestA6Concurrency:
    def test_eight_threads_compute_once(self, tmp_path: Path) -> None:
        """WP-1.4g A6: eight threads asking for one missing key run the backend once; all
        receive equal tables."""
        cache = TableCache(tmp_path)
        backend = SlowBackend(delay_s=0.2)
        barrier = threading.Barrier(8)
        results: list[Any] = [None] * 8

        def work(i: int) -> None:
            barrier.wait()
            results[i] = cache.get_or_compute(backend, STATE, GEOMETRY, GRID)

        threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        assert backend.calls == 1
        assert all(r == results[0] for r in results)
        assert results[0] == tables()
        assert cache._key_locks == {}

    def test_different_keys_do_not_block_each_other(self, tmp_path: Path) -> None:
        """WP-1.4g A6: no lock is held across keys: while key 1 is computing (and blocked),
        key 2 completes."""
        cache = TableCache(tmp_path)
        blocked = SlowBackend()
        blocked.gate = threading.Event()  # type: ignore[attr-defined]
        other_geometry = SunViewGeometry(
            solar_zenith_deg=40.0,
            solar_azimuth_deg=150.0,
            view_zenith_deg=10.0,
            view_azimuth_deg=20.0,
            earth_sun_distance_au=0.983,
        )
        t1 = threading.Thread(
            target=lambda: cache.get_or_compute(blocked, STATE, GEOMETRY, GRID), daemon=True
        )
        t1.start()
        assert blocked.entered.wait(30)  # type: ignore[attr-defined]
        free = SlowBackend()
        result = cache.get_or_compute(free, STATE, other_geometry, GRID)  # must not wait on t1
        assert result.geometry == other_geometry
        assert t1.is_alive()
        blocked.gate.set()  # type: ignore[attr-defined]
        t1.join(30)
        assert not t1.is_alive()
        assert cache._key_locks == {}

    def test_waiters_compute_themselves_when_the_first_fails(self, tmp_path: Path) -> None:
        """WP-1.4g A6: if the first computation raises, waiters do not hang: each computes for
        itself. Backend fails its first call only: exactly one caller gets the error, the others
        get tables; the lock registry is empty afterwards."""
        cache = TableCache(tmp_path)
        backend = SlowBackend(delay_s=0.1, failures=1)
        barrier = threading.Barrier(6)
        outcomes: list[Any] = [None] * 6

        def work(i: int) -> None:
            barrier.wait()
            try:
                outcomes[i] = cache.get_or_compute(backend, STATE, GEOMETRY, GRID)
            except RuntimeError as exc:
                outcomes[i] = exc

        threads = [threading.Thread(target=work, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        assert not any(t.is_alive() for t in threads)
        errors = [o for o in outcomes if isinstance(o, RuntimeError)]
        good = [o for o in outcomes if isinstance(o, AtmosphereTables)]
        assert len(errors) == 1
        assert len(good) == 5
        assert backend.calls == 2  # the failing call and one success; the rest hit the cache
        assert cache._key_locks == {}

    def test_lock_is_released_after_an_error(self, tmp_path: Path) -> None:
        """WP-1.4g A6: a raising backend leaves no lock held: the next call works."""
        cache = TableCache(tmp_path)
        backend = SlowBackend(failures=1)
        with pytest.raises(RuntimeError):
            cache.get_or_compute(backend, STATE, GEOMETRY, GRID)
        assert cache._key_locks == {}
        assert cache.get_or_compute(backend, STATE, GEOMETRY, GRID) == tables()


# ------------------------------------------------------------------ A7


class TestA7BackendIdentity:
    def test_subclass_does_not_share_entries(self, tmp_path: Path) -> None:
        """WP-1.4g A7: a subclass with the same name and version neither reads nor overwrites
        its parent's entry."""

        class Child(NoAtmosphereBackend):
            pass

        cache = TableCache(tmp_path)
        parent = NoAtmosphereBackend(SOLAR)
        child = Child(SOLAR)
        assert (parent.name, parent.version) == (child.name, child.version)
        cache.put(tables(), parent)
        assert cache.get(parent, STATE, GEOMETRY, GRID) is not None
        assert cache.get(child, STATE, GEOMETRY, GRID) is None
        cache.get_or_compute(child, STATE, GEOMETRY, GRID)
        assert len(cache) == 2

    def test_class_name_is_module_and_qualname(self) -> None:
        """WP-1.4g A7: the identity is the fully qualified class name."""

        class Inner:
            pass

        assert backend_class_name(BACKEND) == "orss.atmosphere.model.NoAtmosphereBackend"
        assert backend_class_name(Inner()) == f"{__name__}.{Inner.__qualname__}"
        assert "<locals>" in backend_class_name(Inner())

    def test_key_changes_with_class(self) -> None:
        """WP-1.4g A7: two class names give two keys."""
        a = cache_key("n", "1", "m.A", STATE, GEOMETRY, GRID)
        b = cache_key("n", "1", "m.B", STATE, GEOMETRY, GRID)
        assert a != b

    def test_stored_class_is_checked_on_read(self, tmp_path: Path) -> None:
        """WP-1.4g A7: an entry whose recorded class differs from the request is a miss even
        when it sits at the requested key's path."""
        cache = TableCache(tmp_path)
        cache.put(tables(), BACKEND)
        path = entry(cache)
        with np.load(path, allow_pickle=False) as archive:
            members = {name: archive[name] for name in archive.files}
        import json

        meta = json.loads(members["metadata_json"].tobytes())
        meta["backend_class"] = "evil.Other"
        members["metadata_json"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
        np.savez(path, **members)
        assert cache.get(BACKEND, STATE, GEOMETRY, GRID) is None


# ------------------------------------------------------------------ A8


class TestA8StillWorks:
    def test_hit_is_byte_identical_in_every_array(self, tmp_path: Path) -> None:
        """WP-1.4g A8: a cache hit equals a fresh computation bit for bit in every array."""
        from orss.atmosphere.model import TABLE_ARRAY_FIELDS

        cache = TableCache(tmp_path)
        cache.get_or_compute(BACKEND, STATE, GEOMETRY, GRID)
        hit = cache.get_or_compute(BACKEND, STATE, GEOMETRY, GRID)
        fresh = BACKEND.compute(STATE, GEOMETRY, GRID)
        for name in TABLE_ARRAY_FIELDS:
            a, b = getattr(hit, name), getattr(fresh, name)
            assert a.dtype == b.dtype
            assert a.tobytes() == b.tobytes(), name
        assert hit.grid.wavelength_nm.tobytes() == fresh.grid.wavelength_nm.tobytes()

    def test_float32_grid_gives_the_same_key(self) -> None:
        """WP-1.4g A8: a grid built from float32 values with exact float64 images has the
        same key as the float64 grid."""
        values = np.arange(400.0, 411.0, 1.0)  # exactly representable in float32
        g32 = SpectralGrid(values.astype(np.float32))
        g64 = SpectralGrid(values)
        assert cache_key("n", "1", "m.C", STATE, GEOMETRY, g32) == cache_key(
            "n", "1", "m.C", STATE, GEOMETRY, g64
        )

    def test_negative_zero_zenith_same_key(self) -> None:
        """WP-1.4g A8: -0.0 and 0.0 view zeniths give the same key."""

        def geometry(zenith: float) -> SunViewGeometry:
            return SunViewGeometry(
                solar_zenith_deg=35.0,
                solar_azimuth_deg=150.0,
                view_zenith_deg=zenith,
                view_azimuth_deg=20.0,
                earth_sun_distance_au=0.983,
            )

        assert cache_key("n", "1", "m.C", STATE, geometry(0.0), GRID) == cache_key(
            "n", "1", "m.C", STATE, geometry(-0.0), GRID
        )

    def test_path_with_spaces_and_non_ascii(self, tmp_path: Path) -> None:
        """WP-1.4g A8: a directory with spaces and non-ASCII characters works."""
        cache = TableCache(tmp_path / "my cache ünïcode ☀ dir")
        cache.get_or_compute(BACKEND, STATE, GEOMETRY, GRID)
        assert len(cache) == 1
        assert cache.get(BACKEND, STATE, GEOMETRY, GRID) == tables()
