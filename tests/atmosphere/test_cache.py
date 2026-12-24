"""Tests for the atmosphere table cache (WP-1.4d, acceptance criterion 9)."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import ArrayLike, NDArray

from orss.atmosphere import cache as cache_module
from orss.atmosphere import model as model_module
from orss.atmosphere.cache import (
    CACHE_FORMAT_VERSION,
    TableCache,
    backend_class_name,
    cache_key,
)
from orss.atmosphere.model import (
    TABLE_ARRAY_FIELDS,
    AtmosphereState,
    AtmosphereTables,
    IsotropicSky,
    NoAtmosphereBackend,
    SunViewGeometry,
)
from orss.atmosphere.solar_irradiance import synthetic_solar_irradiance
from orss.core import SpectralGrid
from orss.errors import (
    AtmosphereError,
    BackendResultMismatchError,
    CacheDirectoryError,
    CacheEntryPathError,
    CacheStoreError,
    CacheStoreWarning,
    UnsupportedSkyBasisError,
)

GRID = SpectralGrid.regular(400.0, 410.0, 1.0)
# The solar spectrum must cover every bin of the grids it is used on (half a step beyond each end).
SOLAR_GRID = SpectralGrid.regular(390.0, 420.0, 0.5)
BACKEND = NoAtmosphereBackend(synthetic_solar_irradiance())
CLS = backend_class_name(BACKEND)


def make_state(**overrides: float) -> AtmosphereState:
    values = {
        "surface_pressure_hpa": 1013.25,
        "aod_550nm": 0.1,
        "angstrom_exponent": 1.3,
        "aerosol_single_scattering_albedo": 0.95,
        "aerosol_asymmetry": 0.7,
    }
    values.update(overrides)
    return AtmosphereState(**values)


def make_geometry(**overrides: float | None) -> SunViewGeometry:
    values: dict[str, float | None] = {
        "solar_zenith_deg": 35.0,
        "solar_azimuth_deg": 150.0,
        "view_zenith_deg": 10.0,
        "view_azimuth_deg": 20.0,
        "earth_sun_distance_au": 0.983,
    }
    values.update(overrides)
    return SunViewGeometry(**values)


STATE = make_state()
GEOMETRY = make_geometry()


class CountingBackend:
    """Delegates to a real backend and counts the calls to ``compute``.

    It borrows the wrapped backend's class identity, so its cache entries are those of
    ``NoAtmosphereBackend`` (the cache key covers the class name); tests that need a different
    identity define their own class.
    """

    __module__ = NoAtmosphereBackend.__module__
    __qualname__ = NoAtmosphereBackend.__qualname__

    def __init__(self, inner: Any = BACKEND) -> None:
        self.inner = inner
        self.calls = 0
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return str(self.inner.name)

    @property
    def version(self) -> str:
        return str(self.inner.version)

    def compute(
        self, state: AtmosphereState, geometry: SunViewGeometry, grid: SpectralGrid
    ) -> AtmosphereTables:
        with self._lock:
            self.calls += 1
        tables: AtmosphereTables = self.inner.compute(state, geometry, grid)
        return tables


class FakeBackend:
    """Reports ``name``/``version`` but returns whatever ``result`` builds."""

    def __init__(
        self,
        result: Callable[[AtmosphereTables], AtmosphereTables],
        name: str | None = None,
        version: str | None = None,
    ) -> None:
        self._result = result
        self.name = name or BACKEND.name
        self.version = version or BACKEND.version

    def compute(
        self, state: AtmosphereState, geometry: SunViewGeometry, grid: SpectralGrid
    ) -> AtmosphereTables:
        return self._result(BACKEND.compute(state, geometry, grid))


def good_tables() -> AtmosphereTables:
    return BACKEND.compute(STATE, GEOMETRY, GRID)


def entry_path(cache: TableCache, tables: AtmosphereTables | None = None) -> Path:
    t = tables or good_tables()
    key = cache_key(t.backend_name, t.backend_version, CLS, t.state, t.geometry, t.grid)
    return cache.directory / f"{key}.npz"


def stored(tmp_path: Path) -> tuple[TableCache, Path]:
    cache = TableCache(tmp_path / "c")
    cache.put(good_tables(), BACKEND)
    return cache, entry_path(cache)


def read_members(path: Path) -> dict[str, NDArray[Any]]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def write_members(path: Path, members: dict[str, NDArray[Any]]) -> None:
    with path.open("wb") as handle:
        np.savez(handle, **members)  # type: ignore[arg-type]


def edit_meta(path: Path, edit: Callable[[dict[str, Any]], None]) -> None:
    members = read_members(path)
    meta = json.loads(members["metadata_json"].tobytes().decode("utf-8"))
    edit(meta)
    members["metadata_json"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    write_members(path, members)


def get(cache: TableCache) -> AtmosphereTables | None:
    return cache.get(BACKEND, STATE, GEOMETRY, GRID)


def temp_files(directory: Path) -> list[str]:
    return [p.name for p in directory.iterdir() if not p.name.endswith(".npz")]


# ------------------------------------------------------------------ round trip


class TestRoundTrip:
    def test_put_then_get_returns_equal_tables(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: put then get returns equal tables with equal content hash, read-only."""
        cache = TableCache(tmp_path)
        original = good_tables()
        hash_before = original.content_hash()
        cache.put(original, BACKEND)
        found = get(cache)
        assert found is not None
        assert found == original
        assert found.content_hash() == original.content_hash() == hash_before
        for name in TABLE_ARRAY_FIELDS:
            assert not getattr(found, name).flags.writeable
        assert not found.grid.wavelength_nm.flags.writeable

    def test_put_does_not_mutate_the_tables(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: the cache never mutates the tables it is given."""
        original = good_tables()
        snapshot = {n: getattr(original, n).copy() for n in TABLE_ARRAY_FIELDS}
        TableCache(tmp_path).put(original, BACKEND)
        for name, before in snapshot.items():
            assert np.array_equal(getattr(original, name), before)
            assert not getattr(original, name).flags.writeable

    def test_second_cache_object_sees_the_entry(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: the entry lives on disk, not in the object."""
        TableCache(tmp_path).put(good_tables(), BACKEND)
        assert get(TableCache(tmp_path)) == good_tables()

    def test_sensor_altitude_and_new_fields_round_trip(self, tmp_path: Path) -> None:
        """Items 4, 5: tables for a sensor at 700 m, with their solar label, flag and
        approximation, come back equal, and are not mistaken for the sensor-at-infinity tables."""
        cache = TableCache(tmp_path)
        low = make_geometry(sensor_altitude_m=700.0)
        tables = BACKEND.compute(STATE, low, GRID)
        cache.put(tables, BACKEND)
        found = cache.get(BACKEND, STATE, low, GRID)
        assert found == tables
        assert found is not None
        assert found.geometry.sensor_altitude_m == 700.0
        assert (found.solar_label, found.solar_is_synthetic, found.approximation) == (
            BACKEND.solar_1au.label,
            True,
            "none",
        )
        assert get(cache) is None  # the request with sensor_altitude_m=None is a different key

    def test_miss_on_empty_cache(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: an empty cache answers None."""
        assert get(TableCache(tmp_path)) is None

    def test_two_bases_and_resolved_flag_round_trip(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: sky basis names and the two_way_resolved flag are restored."""
        base = good_tables()
        n = GRID.size
        two = dataclasses.replace(
            base,
            sky_bases=(IsotropicSky(), IsotropicSky()),
            sky_radiance_coeff_w_m2_sr_nm=np.zeros((2, n)),
            two_way_sky_w_m2_sr_nm=np.zeros((2, n)),
            two_way_resolved=True,
        )
        cache = TableCache(tmp_path)
        cache.put(two, BACKEND)
        found = get(cache)
        assert found == two
        assert found is not None
        assert found.two_way_resolved is True
        assert len(found.sky_bases) == 2

    def test_get_or_compute_computes_once_then_hits(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: get_or_compute calls the backend once, then serves from disk."""
        cache = TableCache(tmp_path)
        backend = CountingBackend()
        first = cache.get_or_compute(backend, STATE, GEOMETRY, GRID)
        second = cache.get_or_compute(backend, STATE, GEOMETRY, GRID)
        third = TableCache(tmp_path).get_or_compute(backend, STATE, GEOMETRY, GRID)
        assert backend.calls == 1
        assert first == second == third == good_tables()

    def test_keys_len_and_clear(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: entries can be listed and counted; clear removes only entries."""
        cache = TableCache(tmp_path)
        (tmp_path / "notes.txt").write_text("keep")
        assert len(cache) == 0
        cache.put(good_tables(), BACKEND)
        cache.put(BACKEND.compute(STATE, make_geometry(solar_zenith_deg=40.0), GRID), BACKEND)
        assert len(cache) == 2
        listed = cache.keys()
        assert listed == tuple(sorted(listed))
        assert entry_path(cache).stem in listed
        cache.clear()
        assert len(cache) == 0
        assert get(cache) is None
        assert (tmp_path / "notes.txt").read_text() == "keep"

    def test_unregistered_sky_basis_cannot_reach_the_cache(self, tmp_path: Path) -> None:
        """WP-1.4 AC9, item 6: tables the registry cannot rebuild cannot be constructed, so
        nothing the cache could not read back is ever written."""

        @dataclasses.dataclass(frozen=True)
        class Zonal(IsotropicSky):
            @property
            def name(self) -> str:
                return "zonal"

        cache = TableCache(tmp_path)
        with pytest.raises(UnsupportedSkyBasisError, match="zonal"):
            dataclasses.replace(good_tables(), sky_bases=(Zonal(),))
        assert len(cache) == 0
        assert temp_files(tmp_path) == []


# ------------------------------------------------------------------ the key


def key_of(
    state: AtmosphereState = STATE,
    geometry: SunViewGeometry = GEOMETRY,
    grid: SpectralGrid = GRID,
    name: str = "b",
    version: str = "1",
) -> str:
    return cache_key(name, version, CLS, state, geometry, grid)


def one_ulp_up(value: float) -> float:
    return float(np.nextafter(value, np.inf))


# the fields of pairs are not numbers; they have tests of their own
STATE_NUMBERS = [
    f.name
    for f in dataclasses.fields(AtmosphereState)
    if not f.name.endswith(("_measured", "_spectrum"))
]


class TestKeySensitivity:
    @pytest.mark.parametrize(
        "field",
        [
            f.name
            for f in dataclasses.fields(AtmosphereState)
            if not f.name.endswith(("_measured", "_spectrum"))
        ],
    )
    def test_each_state_field(self, field: str) -> None:
        """WP-1.4 AC9: one ulp in any state field changes the key."""
        changed = make_state(**{field: one_ulp_up(getattr(STATE, field))})
        assert key_of(state=changed) != key_of()

    @pytest.mark.parametrize("field", [f.name for f in dataclasses.fields(SunViewGeometry)])
    def test_each_geometry_field(self, field: str) -> None:
        """WP-1.4 AC9: one ulp in any geometry field changes the key."""
        if field == "sensor_altitude_m":
            # None (above the atmosphere), 0.0 and 100.0 m are three different requests, and
            # so are 100.0 and its successor.
            keys = {
                key_of(geometry=make_geometry(sensor_altitude_m=h))
                for h in (None, 0.0, 100.0, one_ulp_up(100.0))
            }
            assert len(keys) == 4
            return
        changed = make_geometry(**{field: one_ulp_up(getattr(GEOMETRY, field))})
        assert key_of(geometry=changed) != key_of()

    def test_one_wavelength_by_one_ulp(self) -> None:
        """WP-1.4 AC9: one ulp in one grid wavelength changes the key."""
        wl = GRID.wavelength_nm.copy()
        wl[3] = np.nextafter(wl[3], np.inf)
        assert key_of(grid=SpectralGrid(wl)) != key_of()

    def test_grid_length(self) -> None:
        """WP-1.4 AC9: a longer grid with the same prefix changes the key."""
        assert key_of(grid=SpectralGrid.regular(400.0, 411.0, 1.0)) != key_of()

    def test_backend_name_and_version(self) -> None:
        """WP-1.4 AC9: backend name and version each change the key."""
        assert key_of(name="c") != key_of()
        assert key_of(version="2") != key_of()

    def test_strings_are_framed(self) -> None:
        """WP-1.4 AC9: ('ab', 'c') and ('a', 'bc') do not collide."""
        assert key_of(name="ab", version="c") != key_of(name="a", version="bc")
        assert key_of(name="", version="abc") != key_of(name="abc", version="")

    def test_text_is_utf8_not_normalised(self) -> None:
        """WP-1.4 AC9: visually equal but different Unicode names give different keys."""
        assert key_of(name="\u00e9") != key_of(name="e\u0301")


class TestKeyStability:
    def test_literal_key(self) -> None:
        """WP-1.4 AC9: the key of a fixed input equals a recorded literal (format v3).

        The literal was produced by the independent encoder in the next test, not by cache_key.
        """
        key = cache_key("test-backend", "1.0", "pkg.mod.Backend", STATE, GEOMETRY, GRID)
        assert key == "90c293cc35f128b21ce8672f47f57d0be7e0925d0187c7f3f35109862eec7d71"

    def test_key_matches_an_independent_byte_encoding(self) -> None:
        """WP-1.4 AC9: the key equals SHA-256 over the documented encoding, built by hand."""
        import hashlib
        import struct

        def text(v: str) -> bytes:
            raw = v.encode()
            return struct.pack(">Q", len(raw)) + raw

        blob = text("orss.atmosphere.cache.v3") + text("test-backend") + text("1.0")
        blob += text("pkg.mod.Backend")
        for v in (1013.25, 0.1, 1.3, 0.95, 0.7, 35.0, 150.0, 10.0, 20.0, 0.983):
            blob += struct.pack("<d", v)
        blob += b"\x00"  # sensor_altitude_m is None: presence byte 0
        blob += struct.pack(">QQ", 1, 11)
        for i in range(11):
            blob += struct.pack("<d", 400.0 + i)
        assert cache_key("test-backend", "1.0", "pkg.mod.Backend", STATE, GEOMETRY, GRID) == (
            hashlib.sha256(blob).hexdigest()
        )

    def test_format_version_constant(self) -> None:
        """WP-1.4 AC9: the format version is part of the key and of the file."""
        assert CACHE_FORMAT_VERSION == "orss.atmosphere.cache.v3"

    def test_key_is_identical_in_another_process(self) -> None:
        """WP-1.4 AC9: the key does not depend on PYTHONHASHSEED or the process."""
        code = (
            "from orss.atmosphere.cache import cache_key\n"
            "from orss.atmosphere.model import AtmosphereState, SunViewGeometry\n"
            "from orss.core import SpectralGrid\n"
            "s = AtmosphereState(surface_pressure_hpa=1013.25, aod_550nm=0.1, "
            "angstrom_exponent=1.3, aerosol_single_scattering_albedo=0.95, "
            "aerosol_asymmetry=0.7)\n"
            "g = SunViewGeometry(solar_zenith_deg=35.0, solar_azimuth_deg=150.0, "
            "view_zenith_deg=10.0, view_azimuth_deg=20.0, earth_sun_distance_au=0.983)\n"
            "grid = SpectralGrid.regular(400.0, 410.0, 1.0)\n"
            "print(cache_key('test-backend', '1.0', 'pkg.mod.Backend', s, g, grid))\n"
        )
        env = {**os.environ, "PYTHONHASHSEED": "12345"}
        out = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
        ).stdout.strip()
        assert out == cache_key("test-backend", "1.0", "pkg.mod.Backend", STATE, GEOMETRY, GRID)

    def test_negative_zero_equals_zero(self) -> None:
        """WP-1.4 AC9: -0.0 and 0.0 in a field give the same key."""
        zero = make_state(aod_550nm=0.0)
        neg = make_state(aod_550nm=-0.0)
        assert not np.signbit(neg.aod_550nm)  # normalised on construction
        assert key_of(state=zero) == key_of(state=neg)
        g0 = make_geometry(view_zenith_deg=0.0)
        g1 = make_geometry(view_zenith_deg=-0.0)
        assert not np.signbit(g1.view_zenith_deg)
        assert key_of(geometry=g0) == key_of(geometry=g1)


# ------------------------------------------------------------------ never a wrong hit


class TestNeverAWrongHit:
    def test_file_copied_to_another_key_is_not_returned(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: a file copied to another request's key is never returned, and is removed."""
        cache, path_a = stored(tmp_path)
        geom_b = make_geometry(solar_zenith_deg=40.0)
        key_b = cache_key(BACKEND.name, BACKEND.version, CLS, STATE, geom_b, GRID)
        path_b = cache.directory / f"{key_b}.npz"
        path_b.write_bytes(path_a.read_bytes())
        assert cache.get(BACKEND, STATE, geom_b, GRID) is None
        assert not path_b.exists()
        assert path_a.exists()

    def test_stored_key_must_match_the_requested_key(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: an entry whose inner key differs is a miss even if all else matches."""
        cache, path = stored(tmp_path)
        edit_meta(path, lambda m: m.update(key="0" * 64))
        assert get(cache) is None
        assert not path.exists()

    def test_modified_array_element_with_old_metadata(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: a changed (still valid) array value with the old metadata is a miss."""
        cache, path = stored(tmp_path)
        members = read_members(path)
        members["path_radiance_w_m2_sr_nm"] = members["path_radiance_w_m2_sr_nm"].copy()
        members["path_radiance_w_m2_sr_nm"][2] += 1e-3
        write_members(path, members)
        assert get(cache) is None
        assert not path.exists()

    def test_changed_backend_version_in_metadata(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: a changed stored backend version is a miss."""
        cache, path = stored(tmp_path)
        edit_meta(path, lambda m: m.update(backend_version="other"))
        assert get(cache) is None

    def test_changed_backend_name_in_metadata(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: a changed stored backend name is a miss."""
        cache, path = stored(tmp_path)
        edit_meta(path, lambda m: m.update(backend_name="other"))
        assert get(cache) is None

    def test_changed_state_in_metadata(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: a changed stored state field is a miss."""
        cache, path = stored(tmp_path)
        edit_meta(path, lambda m: m["state"].update(aod_550nm=0.2))
        assert get(cache) is None

    def test_changed_geometry_in_metadata(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: a changed stored geometry field is a miss."""
        cache, path = stored(tmp_path)
        edit_meta(path, lambda m: m["geometry"].update(view_zenith_deg=11.0))
        assert get(cache) is None

    def test_changed_grid_member(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: a stored grid that differs by one ulp is a miss."""
        cache, path = stored(tmp_path)
        members = read_members(path)
        grid_wl = members["grid_wavelength_nm"].copy()
        grid_wl[1] = np.nextafter(grid_wl[1], np.inf)
        members["grid_wavelength_nm"] = grid_wl
        write_members(path, members)
        assert get(cache) is None

    def test_mutated_hash_only(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: a stored content hash that differs from the tables' is a miss."""
        cache, path = stored(tmp_path)
        edit_meta(path, lambda m: m.update(content_hash="0" * 64))
        assert get(cache) is None

    def test_array_valid_for_constructor_but_not_for_hash(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: a negative array fails the AtmosphereTables constructor, a miss."""
        cache, path = stored(tmp_path)
        members = read_members(path)
        members["solar_irradiance_toa_w_m2_nm"] = -members["solar_irradiance_toa_w_m2_nm"]
        write_members(path, members)
        assert get(cache) is None


# ------------------------------------------------------------------ corruption


def truncate(fraction: float | int) -> Callable[[Path], None]:
    def apply(path: Path) -> None:
        data = path.read_bytes()
        cut = fraction if isinstance(fraction, int) else int(len(data) * fraction)
        path.write_bytes(data[:cut])

    return apply


def random_bytes(path: Path) -> None:
    path.write_bytes(np.random.default_rng(1234).bytes(3000))


def member_edit(edit: Callable[[dict[str, NDArray[Any]]], None]) -> Callable[[Path], None]:
    def apply(path: Path) -> None:
        members = read_members(path)
        edit(members)
        write_members(path, members)

    return apply


def meta_edit(edit: Callable[[dict[str, Any]], None]) -> Callable[[Path], None]:
    def apply(path: Path) -> None:
        edit_meta(path, edit)

    return apply


def set_meta_bytes(raw: bytes) -> Callable[[Path], None]:
    def edit(members: dict[str, NDArray[Any]]) -> None:
        members["metadata_json"] = np.frombuffer(raw, dtype=np.uint8)

    return member_edit(edit)


def drop(name: str) -> Callable[[dict[str, NDArray[Any]]], None]:
    return lambda members: members.pop(name)


def replace_member(name: str, value: ArrayLike) -> Callable[[dict[str, NDArray[Any]]], None]:
    def edit(members: dict[str, NDArray[Any]]) -> None:
        members[name] = np.asarray(value)

    return edit


def drop_row(members: dict[str, NDArray[Any]]) -> None:
    members["solar_irradiance_toa_w_m2_nm"] = members["solar_irradiance_toa_w_m2_nm"][:-1]


CORRUPTIONS: dict[str, Callable[[Path], None]] = {
    "empty": truncate(0),
    "one-byte": truncate(1),
    "ten-bytes": truncate(10),
    "half": truncate(0.5),
    "all-but-last-byte": lambda p: truncate(p.stat().st_size - 1)(p),
    "random": random_bytes,
    "missing-array": member_edit(drop("transmittance_up")),
    "missing-metadata": member_edit(drop("metadata_json")),
    "extra-array": member_edit(replace_member("extra", np.zeros(3))),
    "wrong-shape": member_edit(drop_row),
    "wrong-shape-2d": member_edit(replace_member("transmittance_up", np.zeros((1, GRID.size)))),
    "wrong-dtype-float32": member_edit(
        replace_member("transmittance_up", np.ones(GRID.size, dtype=np.float32))
    ),
    "wrong-dtype-int": member_edit(
        replace_member("transmittance_up", np.ones(GRID.size, dtype=np.int64))
    ),
    "grid-wrong-dtype": member_edit(
        replace_member("grid_wavelength_nm", GRID.wavelength_nm.astype(np.float32))
    ),
    "meta-not-json": set_meta_bytes(b"this is { not json"),
    "meta-not-utf8": set_meta_bytes(b"\xff\xfe\xfd"),
    "meta-json-list": set_meta_bytes(b"[1, 2]"),
    "meta-wrong-dtype": member_edit(replace_member("metadata_json", np.zeros(4))),
    "meta-2d": member_edit(replace_member("metadata_json", np.zeros((2, 2), dtype=np.uint8))),
    "basis-count-mismatch": meta_edit(
        lambda m: m.update(sky_bases=[{"name": "isotropic", "spec": {}}] * 2)
    ),
    "basis-list-not-a-list": meta_edit(lambda m: m.update(sky_bases="isotropic")),
    "basis-name-not-str": meta_edit(lambda m: m.update(sky_bases=[{"name": 1, "spec": {}}])),
    "basis-spec-rejected": meta_edit(
        lambda m: m.update(sky_bases=[{"name": "isotropic", "spec": {"lobes": 3}}])
    ),
    "altitude-tampered": meta_edit(lambda m: m["geometry"].update(sensor_altitude_m=500.0)),
    "solar-label-tampered": meta_edit(lambda m: m.update(solar_label="forged")),
    "solar-flag-tampered": meta_edit(lambda m: m.update(solar_is_synthetic=False)),
    "approximation-tampered": meta_edit(lambda m: m.update(approximation="single-scattering")),
    "diffuse-array-tampered": member_edit(
        replace_member("transmittance_up_diffuse", np.full(GRID.size, 0.01))
    ),
    "future-format": meta_edit(lambda m: m.update(format_version="orss.atmosphere.cache.v4")),
    "meta-extra-key": meta_edit(lambda m: m.update(extra=1)),
    "meta-missing-key": meta_edit(lambda m: m.pop("content_hash")),
    "resolved-not-bool": meta_edit(lambda m: m.update(two_way_resolved="yes")),
    "hash-not-str": meta_edit(lambda m: m.update(content_hash=5)),
}


class TestCorruption:
    @pytest.mark.parametrize("name", list(CORRUPTIONS))
    def test_miss_then_repair(self, tmp_path: Path, name: str) -> None:
        """WP-1.4 AC9: every corruption is a miss (no exception, no warning), the file is
        removed, and get_or_compute recomputes and repairs the entry."""
        cache, path = stored(tmp_path)
        CORRUPTIONS[name](path)
        assert get(cache) is None
        assert not path.exists()
        backend = CountingBackend()
        repaired = cache.get_or_compute(backend, STATE, GEOMETRY, GRID)
        assert backend.calls == 1
        assert repaired == good_tables()
        assert get(cache) == good_tables()
        assert temp_files(tmp_path / "c") == []

    def test_pickled_object_array_is_never_unpickled(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: a pickle-bearing file is a miss and its payload never runs."""
        marker = tmp_path / "pwned"

        class Evil:
            def __reduce__(self) -> tuple[Any, ...]:
                return (os.mkdir, (str(marker),))

        cache, path = stored(tmp_path)
        members = read_members(path)
        obj = np.empty(1, dtype=object)
        obj[0] = Evil()
        members["transmittance_up"] = obj
        write_members(path, members)  # savez allows pickle on write
        assert get(cache) is None
        assert not marker.exists()
        assert not path.exists()

    def test_registry_entry_that_builds_a_differently_named_basis(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """WP-1.4 AC9: a rebuilt basis whose name is not the stored name is a miss."""
        monkeypatch.setitem(model_module._SKY_BASIS_FACTORIES, "alias", lambda spec: IsotropicSky())
        cache, path = stored(tmp_path)
        edit_meta(path, lambda m: m.update(sky_bases=[{"name": "alias", "spec": {}}]))
        assert get(cache) is None

    def test_directory_in_place_of_entry_is_a_miss(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: something that is not a file at the entry path is a miss, not a crash."""
        cache = TableCache(tmp_path)
        entry_path(cache).mkdir()
        assert get(cache) is None


# ------------------------------------------------------------------ wrong backend


class TestBackendReturnsTheWrongThing:
    @pytest.mark.parametrize(
        "result",
        [
            lambda t: BACKEND.compute(STATE, make_geometry(solar_zenith_deg=36.0), GRID),
            lambda t: dataclasses.replace(t, backend_version="999"),
            lambda t: dataclasses.replace(t, backend_name="impostor"),
            lambda t: BACKEND.compute(make_state(aod_550nm=0.2), GEOMETRY, GRID),
            lambda t: BACKEND.compute(STATE, GEOMETRY, SpectralGrid.regular(400.0, 409.0, 1.0)),
        ],
        ids=["geometry", "version", "name", "state", "grid"],
    )
    def test_raises_and_stores_nothing(
        self, tmp_path: Path, result: Callable[[AtmosphereTables], AtmosphereTables]
    ) -> None:
        """WP-1.4 AC9: tables for another request raise the specific error and are not cached."""
        cache = TableCache(tmp_path)
        with pytest.raises(BackendResultMismatchError):
            cache.get_or_compute(FakeBackend(result), STATE, GEOMETRY, GRID)
        assert len(cache) == 0
        assert temp_files(tmp_path) == []

    def test_error_family(self) -> None:
        """WP-1.4 AC9: cache errors belong to the atmosphere error family."""
        for exc in (
            BackendResultMismatchError,
            CacheDirectoryError,
            CacheEntryPathError,
            UnsupportedSkyBasisError,
        ):
            assert issubclass(exc, AtmosphereError)


# ------------------------------------------------------------------ atomicity and concurrency


def partial_writer(exc: BaseException) -> Callable[..., None]:
    def write(file: Any, arrays: dict[str, Any]) -> None:
        file.write(b"PK partial garbage")
        file.flush()
        raise exc

    return write


class TestAtomicity:
    @pytest.mark.parametrize("exc", [OSError("disk full"), KeyboardInterrupt()], ids=["os", "kbd"])
    def test_failed_write_leaves_no_trace_and_old_entry(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: BaseException
    ) -> None:
        """WP-1.4 AC9: a write that fails partway leaves no temporary file, no partial entry,
        and a previous valid entry for the same key byte-for-byte intact."""
        cache, path = stored(tmp_path)
        before = path.read_bytes()
        monkeypatch.setattr(cache_module, "_write_npz", partial_writer(exc))
        expected = CacheStoreError if isinstance(exc, OSError) else type(exc)
        with pytest.raises(expected) as info:
            cache.put(good_tables(), BACKEND)
        if isinstance(exc, OSError):
            assert info.value.__cause__ is exc
        assert path.read_bytes() == before
        assert temp_files(cache.directory) == []
        monkeypatch.undo()
        assert get(cache) == good_tables()

    def test_failed_write_without_previous_entry(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """WP-1.4 AC9: a failed first write leaves an empty directory."""
        cache = TableCache(tmp_path)
        monkeypatch.setattr(cache_module, "_write_npz", partial_writer(OSError("x")))
        with pytest.raises(CacheStoreError, match="x"):
            cache.put(good_tables(), BACKEND)
        assert list(tmp_path.iterdir()) == []

    def test_failed_replace_removes_the_temporary_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """WP-1.4 AC9: a failure at the final rename also removes the temporary file."""

        def boom(src: Any, dst: Any) -> None:
            raise OSError("rename failed")

        monkeypatch.setattr(os, "replace", boom)
        cache = TableCache(tmp_path)
        with pytest.raises(CacheStoreError, match="rename failed"):
            cache.put(good_tables(), BACKEND)
        assert list(tmp_path.iterdir()) == []

    def test_temporary_file_is_in_the_cache_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """WP-1.4 AC9: the temporary file is a sibling of the entry (same filesystem), and
        the entry only appears via a rename, never as a half-written file."""
        seen: list[list[str]] = []
        real = cache_module._write_npz

        def spy(file: Any, arrays: dict[str, Any]) -> None:
            seen.append(sorted(p.name for p in tmp_path.iterdir()))
            real(file, arrays)

        monkeypatch.setattr(cache_module, "_write_npz", spy)
        TableCache(tmp_path).put(good_tables(), BACKEND)
        assert len(seen) == 1
        assert len(seen[0]) == 1
        assert seen[0][0].startswith(".tmp-")
        assert seen[0][0].endswith(".part")
        assert len(cache_module.TableCache(tmp_path)) == 1

    def test_twenty_threads_get_or_compute(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: 20 concurrent get_or_compute calls all agree; one entry, no temp files."""
        cache = TableCache(tmp_path)
        backend = CountingBackend()
        barrier = threading.Barrier(20)
        results: list[AtmosphereTables | BaseException] = []

        def worker() -> None:
            barrier.wait()
            try:
                results.append(cache.get_or_compute(backend, STATE, GEOMETRY, GRID))
            except BaseException as exc:
                results.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(results) == 20
        expected = good_tables()
        assert all(isinstance(r, AtmosphereTables) and r == expected for r in results)
        assert len(cache) == 1
        assert temp_files(tmp_path) == []
        assert get(cache) == expected

    def test_two_processes_writing_the_same_key(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: two processes putting the same key concurrently leave one valid entry."""
        code = (
            "import sys\n"
            "from orss.atmosphere.cache import TableCache\n"
            "from orss.atmosphere.model import AtmosphereState, NoAtmosphereBackend, "
            "SunViewGeometry\n"
            "from orss.atmosphere.solar_irradiance import synthetic_solar_irradiance\n"
            "from orss.core import SpectralGrid\n"
            "grid = SpectralGrid.regular(400.0, 410.0, 1.0)\n"
            "solar = synthetic_solar_irradiance()\n"
            "b = NoAtmosphereBackend(solar)\n"
            "s = AtmosphereState(surface_pressure_hpa=1013.25, aod_550nm=0.1, "
            "angstrom_exponent=1.3, aerosol_single_scattering_albedo=0.95, "
            "aerosol_asymmetry=0.7)\n"
            "g = SunViewGeometry(solar_zenith_deg=35.0, solar_azimuth_deg=150.0, "
            "view_zenith_deg=10.0, view_azimuth_deg=20.0, earth_sun_distance_au=0.983)\n"
            "t = b.compute(s, g, grid)\n"
            "c = TableCache(sys.argv[1])\n"
            "for _ in range(15):\n"
            "    c.put(t, b)\n"
        )
        procs = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path)]) for _ in range(2)]
        assert [p.wait(timeout=120) for p in procs] == [0, 0]
        cache = TableCache(tmp_path)
        assert len(cache) == 1
        assert temp_files(tmp_path) == []
        assert get(cache) == good_tables()


# ------------------------------------------------------------------ symlinks and paths


class TestSymlinksAndPaths:
    def test_symlinked_entry_is_not_read(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: an entry that is a symlink to a valid file elsewhere is not read."""
        cache, path = stored(tmp_path)
        outside = tmp_path / "outside.npz"
        outside.write_bytes(path.read_bytes())
        path.unlink()
        path.symlink_to(outside)
        assert get(cache) is None
        assert path.is_symlink()
        assert outside.exists()

    def test_symlinked_entry_is_not_overwritten(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: put refuses a symlinked entry; get_or_compute returns the tables with a
        warning (WP-1.4g A2); the target is left alone."""
        cache = TableCache(tmp_path / "c")
        outside = tmp_path / "outside.txt"
        outside.write_text("precious")
        path = entry_path(cache)
        path.symlink_to(outside)
        with pytest.raises(CacheEntryPathError, match="symlink"):
            cache.put(good_tables(), BACKEND)
        with pytest.warns(CacheStoreWarning, match="symlink"):
            tables = cache.get_or_compute(BACKEND, STATE, GEOMETRY, GRID)
        assert tables == good_tables()  # the result is not lost
        assert outside.read_text() == "precious"
        assert path.is_symlink()
        assert [n for n in temp_files(cache.directory) if n != path.name] == []

    def test_clear_unlinks_symlink_without_following(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: clear removes a symlink entry but never its target."""
        cache = TableCache(tmp_path / "c")
        outside = tmp_path / "outside.txt"
        outside.write_text("precious")
        entry_path(cache).symlink_to(outside)
        cache.clear()
        assert outside.read_text() == "precious"
        assert len(cache) == 0

    def test_missing_directory_is_created(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: a cache directory that does not exist is created, with parents."""
        target = tmp_path / "a" / "b" / "cache"
        cache = TableCache(target)
        assert target.is_dir()
        assert cache.directory == target
        cache.put(good_tables(), BACKEND)
        assert get(cache) == good_tables()

    def test_str_path_is_accepted(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: the directory may be given as a string."""
        assert TableCache(str(tmp_path)).directory == tmp_path

    def test_file_in_place_of_directory_is_refused(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: a path that is a file raises CacheDirectoryError."""
        file = tmp_path / "file"
        file.write_text("x")
        with pytest.raises(CacheDirectoryError, match="not a directory"):
            TableCache(file)
        with pytest.raises(CacheDirectoryError):
            TableCache(file / "sub")


# ------------------------------------------------------------------ determinism


class TestDeterminism:
    def test_equal_tables_give_byte_identical_files(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: two puts of equal tables to two directories give identical bytes
        (no timestamps: numpy writes zip entries with the fixed zip epoch)."""
        a = TableCache(tmp_path / "a")
        b = TableCache(tmp_path / "b")
        a.put(good_tables(), BACKEND)
        b.put(good_tables(), BACKEND)
        first = entry_path(a).read_bytes()
        assert first == entry_path(b).read_bytes()
        a.put(good_tables(), BACKEND)
        assert entry_path(a).read_bytes() == first

    def test_archive_members_use_fixed_timestamps(self, tmp_path: Path) -> None:
        """WP-1.4 AC9: every zip member has the zip epoch, so no wall-clock time is stored."""
        import zipfile

        _, path = stored(tmp_path)
        with zipfile.ZipFile(path) as zf:
            assert {i.date_time for i in zf.infolist()} == {(1980, 1, 1, 0, 0, 0)}

    def test_array_members_match_the_model(self) -> None:
        """WP-1.4 AC9: the cache stores exactly the model's array fields."""
        assert cache_module._ARRAY_FIELDS == TABLE_ARRAY_FIELDS


# ------------------------------------------------------------------ property test


unit = {"allow_nan": False, "allow_infinity": False}
states = st.builds(
    AtmosphereState,
    surface_pressure_hpa=st.floats(300.0, 1100.0, **unit),
    aod_550nm=st.floats(0.0, 5.0, **unit),
    angstrom_exponent=st.floats(-0.5, 3.0, **unit),
    aerosol_single_scattering_albedo=st.floats(0.0, 1.0, **unit),
    aerosol_asymmetry=st.floats(-0.99, 0.99, **unit),
)
geometries = st.builds(
    SunViewGeometry,
    solar_zenith_deg=st.floats(0.0, 89.9, **unit),
    solar_azimuth_deg=st.floats(0.0, 359.9, **unit),
    view_zenith_deg=st.floats(0.0, 89.9, **unit),
    view_azimuth_deg=st.floats(0.0, 359.9, **unit),
    earth_sun_distance_au=st.floats(0.97, 1.03, **unit),
)
PROPERTY_SETTINGS = settings(derandomize=True, database=None, max_examples=40, deadline=None)


class TestProperties:
    @given(state=states, geometry=geometries)
    @PROPERTY_SETTINGS
    def test_put_then_get_is_the_identity(
        self, state: AtmosphereState, geometry: SunViewGeometry
    ) -> None:
        """WP-1.4 AC9: for any valid request, put then get returns the stored tables."""
        with tempfile.TemporaryDirectory() as directory:
            cache = TableCache(directory)
            tables = BACKEND.compute(state, geometry, GRID)
            cache.put(tables, BACKEND)
            found = cache.get(BACKEND, state, geometry, GRID)
            assert found == tables
            assert found is not None
            assert found.content_hash() == tables.content_hash()

    @given(a=st.tuples(states, geometries), b=st.tuples(states, geometries))
    @PROPERTY_SETTINGS
    def test_distinct_requests_have_distinct_keys(
        self, a: tuple[AtmosphereState, SunViewGeometry], b: tuple[AtmosphereState, SunViewGeometry]
    ) -> None:
        """WP-1.4 AC9: requests that differ in any value have different keys; equal ones agree."""
        key_a = cache_key("b", "1", CLS, a[0], a[1], GRID)
        key_b = cache_key("b", "1", CLS, b[0], b[1], GRID)
        assert (key_a == key_b) == (a == b)
