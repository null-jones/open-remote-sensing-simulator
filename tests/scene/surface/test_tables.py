"""WP-surface-tables: the calibration tables are kept between processes, equal to the bit."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from orss.scene.surface import _tables, noise, weights

_SHARES = (0.5, 0.3, 0.2)
_POINTS = np.random.default_rng(3).uniform(-50.0, 50.0, (2000, 2))


def _forget() -> None:
    """As a fresh process: nothing in memory."""
    noise._quantile_table.cache_clear()
    noise._distribution_table.cache_clear()
    weights._offsets.cache_clear()


def _surfaces() -> tuple[bytes, bytes]:
    u = noise.uniform_noise(_POINTS, 7, (4.0, 1.0))
    w = weights.blend_weights(_POINTS, 3, 7, shares=_SHARES)
    return u.tobytes(), w.tobytes()


@pytest.fixture(autouse=True)
def fresh() -> Iterator[None]:
    _forget()
    yield
    _forget()


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ORSS_SURFACE_CACHE", str(tmp_path / "surface"))
    return tmp_path / "surface"


@pytest.fixture
def computed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Which tables were computed."""
    seen: list[str] = []
    for module, name in ((noise, "_measure_quantiles"), (weights, "_solve_offsets")):
        real = getattr(module, name)

        def counted(*args: object, _real=real, _name=name):  # type: ignore[no-untyped-def]
            seen.append(_name)
            return _real(*args)

        monkeypatch.setattr(module, name, counted)
    return seen


def _entries(cache: Path) -> list[Path]:
    return sorted(cache.glob("*.npz"))


def test_tables_are_computed_once_and_the_surfaces_are_the_same_to_the_bit(
    cache: Path, computed: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _surfaces()
    # the noise asked for, the noise of the blend, and the blend's offsets
    assert sorted(computed) == ["_measure_quantiles", "_measure_quantiles", "_solve_offsets"]
    assert len(_entries(cache)) == 3
    _forget()
    assert _surfaces() == first
    assert len(computed) == 3
    _forget()
    monkeypatch.setenv("ORSS_SURFACE_CACHE", "off")
    assert _surfaces() == first
    assert len(computed) == 6


def test_a_table_read_back_cannot_be_written_to(cache: Path) -> None:
    for _ in range(2):
        _forget()
        with pytest.raises(ValueError, match="read-only"):
            weights._offsets(_SHARES, 2.0)[0] = 0.0


@pytest.mark.parametrize("damage", ["truncated", "not a zip", "flipped", "pickled"])
def test_a_damaged_entry_is_computed_again(cache: Path, computed: list[str], damage: str) -> None:
    good = weights._offsets(_SHARES, 2.0).tobytes()
    (entry,) = _entries(cache)
    data = entry.read_bytes()
    if damage == "truncated":
        entry.write_bytes(data[: len(data) // 2])
    elif damage == "not a zip":
        entry.write_bytes(b"nothing")
    elif damage == "flipped":
        at = data.index(b"\x93NUMPY") + 128  # the first value of the first array
        entry.write_bytes(data[:at] + bytes([data[at] ^ 1]) + data[at + 1 :])
    else:
        with entry.open("wb") as out:
            np.savez(out, table=np.array([object()]), allow_pickle=True)
    _forget()
    assert weights._offsets(_SHARES, 2.0).tobytes() == good
    assert len(computed) == 2
    _forget()
    assert weights._offsets(_SHARES, 2.0).tobytes() == good
    assert len(computed) == 2


@pytest.mark.parametrize(
    ("surface", "tables", "kept"),
    [("off", "", False), ("", "off", False), ("here", "off", True)],
)
def test_the_switches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, surface: str, tables: str, kept: bool
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv(
        "ORSS_SURFACE_CACHE", str(tmp_path / surface) if surface == "here" else surface
    )
    monkeypatch.setenv("ORSS_TABLE_CACHE", tables)
    weights._offsets(_SHARES, 2.0)
    assert bool(list(tmp_path.rglob("*.npz"))) is kept


def test_other_parameters_or_code_make_another_entry(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights._offsets(_SHARES, 2.0)
    weights._offsets(_SHARES, 3.0)
    assert len(_entries(cache)) == 2
    _forget()
    monkeypatch.setattr(_tables, "_fingerprint", lambda: "other code")
    weights._offsets(_SHARES, 2.0)
    assert len(_entries(cache)) == 3


def test_each_core_has_its_own_entries(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("python", "rust"):
        core = {"name": name, "version": "1"}
        monkeypatch.setattr(_tables.rust_core, "core_in_use", lambda core=core: core)
        weights._offsets(_SHARES, 2.0)
        _forget()
    assert len(_entries(cache)) == 2


def test_the_size_is_bounded(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORSS_SURFACE_CACHE_MB", "0")
    weights._offsets(_SHARES, 2.0)
    assert _entries(cache) == []


def test_a_cache_that_cannot_be_used_costs_only_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("ORSS_SURFACE_CACHE", str(tmp_path / "file" / "below"))
    assert weights._offsets(_SHARES, 2.0).shape == (3,)


def test_processes_at_the_same_time_get_the_same_tables(cache: Path) -> None:
    code = (
        "import sys, numpy as np\n"
        "from orss.scene.surface import noise, weights\n"
        "p = np.random.default_rng(3).uniform(-50.0, 50.0, (2000, 2))\n"
        "u = noise.uniform_noise(p, 7, (4.0, 1.0))\n"
        f"w = weights.blend_weights(p, 3, 7, shares={_SHARES})\n"
        "sys.stdout.write((u.tobytes() + w.tobytes()).hex())\n"
    )
    children = [
        subprocess.Popen(
            [sys.executable, "-P", "-c", code], stdout=subprocess.PIPE, env=dict(os.environ)
        )
        for _ in range(4)
    ]
    found = {child.communicate(timeout=300)[0] for child in children}
    assert [child.returncode for child in children] == [0, 0, 0, 0]
    u, w = _surfaces()
    assert found == {(u + w).hex().encode()}
    assert len(_entries(cache)) == 3
    assert not list(cache.glob("*.tmp"))
