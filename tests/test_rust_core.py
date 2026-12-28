"""WP-1.16b: the compiled core gives what the Python noise gives, and ORSS works without it.

The Python version is the oracle: it is the reference of ADR-0006, was written first and shares
no code with the Rust one. Tests that need the core are skipped where it is not installed, and
fail instead where ``ORSS_REQUIRE_RUST`` is 1 (CI). Those that only need Python always run.
"""

import importlib
import logging
import os
import sys
import threading
import time
import tomllib
import types
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from orss import __version__, rust_core
from orss.errors import InvalidSurfaceParameterError, RenderError
from orss.scene.surface import noise
from orss.scene.surface.noise import Warp, fractal_noise, uniform_noise, warp_points
from orss.services.find_data import rust_component

#: The promise (docs/guides/running.md): the two cores agree to 1e-12. Coordinates far from the
#: origin
#: have larger rounding steps than that, so warped positions also get two of their own steps.
TOLERANCE = 1e-12


def _forget() -> None:
    rust_core._load.cache_clear()
    rust_core._say_once.cache_clear()


@pytest.fixture(autouse=True)
def fresh_choice(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every test decides for itself which core is chosen."""
    monkeypatch.delenv(rust_core.CHOICE_VARIABLE, raising=False)
    _forget()
    yield
    _forget()


@pytest.fixture
def core() -> types.ModuleType:
    try:
        return importlib.import_module("orss_core")
    except ModuleNotFoundError:
        if os.environ.get("ORSS_REQUIRE_RUST") == "1":
            raise
        pytest.skip("orss-core is not installed (mise run setup with a Rust toolchain)")


@pytest.fixture
def both(monkeypatch: pytest.MonkeyPatch, core: types.ModuleType) -> Callable[..., Any]:
    """``call()`` under each core: ``(python, rust)``."""

    def run(call: Callable[[], Any]) -> tuple[Any, Any]:
        monkeypatch.setenv(rust_core.CHOICE_VARIABLE, "python")
        python = call()
        monkeypatch.setenv(rust_core.CHOICE_VARIABLE, "rust")
        return python, call()

    return run


def _assert_same(python: Any, rust: Any) -> None:
    assert python.shape == rust.shape
    assert python.dtype == rust.dtype == np.float64
    allowed = TOLERANCE + 2 * np.spacing(np.abs(python))
    assert np.all((np.abs(python - rust) <= allowed) | (np.isnan(python) & np.isnan(rust)))


def _scattered(half_width_m: float, n: int = 4000, seed: int = 7) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-half_width_m, half_width_m, (n, 2))


def _cell_borders(seed: int, scale_m: float) -> np.ndarray:
    """Points on and next to the vertices, edges and diagonals of the first octave's lattice."""
    ((_, cos_per_m, sin_per_m, shift_u, shift_v, _),) = noise._octaves(seed, (scale_m,), np.ones(1))
    i, j = np.meshgrid(np.arange(-6.0, 7.0), np.arange(-6.0, 7.0))
    wanted = []
    for di, dj in ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)):
        u = i + di - (i + j + di + dj) * noise._UNSKEW
        v = j + dj - (i + j + di + dj) * noise._UNSKEW
        wanted.append(np.column_stack((u.ravel() - shift_u, v.ravel() - shift_v)))
    lattice = np.concatenate(wanted)
    back = np.linalg.inv(np.array([[cos_per_m, -sin_per_m], [sin_per_m, cos_per_m]]))
    points = lattice @ back.T
    return np.concatenate(
        (points, np.nextafter(points, np.inf), np.nextafter(points, -np.inf), points + 1e-9)
    )


LIMIT = 1.0e8
CORNERS = np.array(
    [[LIMIT, LIMIT], [-LIMIT, LIMIT], [-LIMIT, -LIMIT], [0.0, 0.0], [-0.0, 1e-300], [1.0, -1.0]]
)
POINTS = {
    "scattered": _scattered(100.0),
    "negative": -np.abs(_scattered(50.0)),
    "huge": _scattered(LIMIT),
    "corners": CORNERS,
    "cell-borders": _cell_borders(5, 0.7),
    "integers": np.array([[float(i), float(j)] for i in range(-20, 21) for j in range(-20, 21)]),
    "not-contiguous": _scattered(10.0)[::-3],
    "empty": np.empty((0, 2)),
    "one": np.array([[3.25, -4.5]]),
}
SCALES: dict[str, tuple[tuple[float, ...], tuple[float, ...] | None]] = {
    "one-octave": ((0.7,), None),
    "three": ((5.0, 1.6, 0.4), None),
    "weighted": ((0.2, 0.03, 0.012), (0.5, 0.8, 0.6)),
    "eight": (tuple(100.0 / 3.0**k for k in range(8)), None),
    "zero-weight": ((2.0, 1.0), (0.0, 1.0)),
    "smallest-in-core": ((1e-6,), None),
    "below-the-core": ((3e-7, 1e-7), None),
    "vast": ((1e200,), None),
}
SEEDS = (0, 5, 2**63, 2**64 - 1)


@pytest.mark.parametrize("name", POINTS)
@pytest.mark.parametrize("scales", SCALES)
def test_uniform_and_fractal_noise_agree(both: Callable[..., Any], name: str, scales: str) -> None:
    """WP-1.16b AC5: `uniform_noise` and its fractal sum agree to 1e-12 on every kind of input."""
    scales_m, weights = SCALES[scales]
    points = POINTS[name]
    for seed in SEEDS:
        for function in (uniform_noise, fractal_noise):
            _assert_same(*both(lambda f=function, s=seed: f(points, s, scales_m, weights)))


@pytest.mark.parametrize("name", POINTS)
def test_warps_agree(both: Callable[..., Any], name: str) -> None:
    """WP-1.16b AC5: the warps agree to 1e-12, one and several in turn."""
    points = POINTS[name]
    warps = (Warp(0.4, 2.0), Warp(0.0, 1.0), Warp(0.05, 0.11))
    for seed in SEEDS:
        _assert_same(*both(lambda s=seed: Warp(0.4, 2.0).apply(points, s)))
        if name not in ("huge", "corners"):  # a warp may carry these beyond the limit
            _assert_same(*both(lambda s=seed: warp_points(points, s, warps)))


def test_warping_does_not_change_the_input(both: Callable[..., Any]) -> None:
    """WP-1.16b AC5: the core copies; a read-only input is taken as it is."""
    points = _scattered(10.0)
    points.setflags(write=False)
    before = points.tobytes()
    _assert_same(*both(lambda: Warp(1.0, 3.0).apply(points, 3)))
    assert points.tobytes() == before


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 1.1e8])
def test_bad_coordinates_are_refused_by_both(both: Callable[..., Any], bad: float) -> None:
    """WP-1.16b AC5: NaN, infinity and too large coordinates are refused as Python does."""
    points = np.array([[0.0, 0.0], [1.0, bad]])

    def message(call: Callable[[], Any]) -> str:
        with pytest.raises(InvalidSurfaceParameterError) as caught:
            call()
        return str(caught.value)

    for call in (
        lambda: uniform_noise(points, 1, (1.0,)),
        lambda: fractal_noise(points, 1, (1.0,)),
        lambda: Warp(1.0, 1.0).apply(points, 1),
    ):
        python, rust = both(lambda c=call: message(c))
        assert python == rust
        assert "points_m" in rust


def test_the_core_refuses_hostile_calls_by_itself(core: types.ModuleType) -> None:
    """WP-1.16b AC5: the boundary checks again; its errors are exceptions of orss.errors."""
    octaves = noise._octaves(1, (1.0,), np.ones(1))
    gx, gy = noise._GRAD_X, noise._GRAD_Y
    good = np.zeros((2, 2))
    bad_calls: list[tuple[str, Callable[[], None]]] = [
        ("points_m", lambda: core.fractal(np.full((2, 2), np.nan), gx, gy, octaves, np.empty(2))),
        ("points_m", lambda: core.fractal(np.zeros((2, 3)), gx, gy, octaves, np.empty(2))),
        ("out", lambda: core.fractal(good, gx, gy, octaves, np.empty(3))),
        ("gradients", lambda: core.fractal(good, gx[:5], gy, octaves, np.empty(2))),
        (
            "step",
            lambda: core.uniform(good, gx, gy, octaves, 0.0, 0.0, np.zeros(4), np.empty(2)),
        ),
        (
            "levels",
            lambda: core.uniform(good, gx, gy, octaves, 0.0, 1.0, np.zeros(1), np.empty(2)),
        ),
        (
            "amplitude_m",
            lambda: core.warp(good, gx, gy, octaves, np.inf, np.empty((2, 2))),
        ),
    ]
    for parameter, call in bad_calls:
        with (
            pytest.raises(InvalidSurfaceParameterError) as caught,
            rust_core.translated_errors(core),
        ):
            call()
        assert parameter in str(caught.value)


def test_a_panic_is_an_error_and_the_process_goes_on(core: types.ModuleType) -> None:
    """WP-1.16b AC5: a panic becomes a RenderError; the next call works."""
    with (
        pytest.raises(RenderError, match="asked to by a test"),
        rust_core.translated_errors(core),
    ):
        core._panic()
    assert uniform_noise(np.zeros((3, 2)), 1, (1.0,)).shape == (3,)


@pytest.mark.parametrize("threads", [1, 4, 8])
def test_the_same_bytes_on_any_number_of_threads(
    monkeypatch: pytest.MonkeyPatch, core: types.ModuleType, threads: int
) -> None:
    """WP-1.16b AC5: the core has no threads of its own; the caller's cannot change a result."""
    monkeypatch.setenv(rust_core.CHOICE_VARIABLE, "rust")
    points = _scattered(100.0, n=80_000)
    pieces = np.array_split(points, 16)

    def work(part: np.ndarray) -> bytes:
        moved = Warp(0.3, 2.0).apply(part, 4)
        return moved.tobytes() + uniform_noise(part, 9, (5.0, 1.6)).tobytes()

    alone = [work(part) for part in pieces]
    with ThreadPoolExecutor(max_workers=threads) as pool:
        assert list(pool.map(work, pieces)) == alone


def test_the_interpreter_lock_is_released(core: types.ModuleType) -> None:
    """WP-1.16b AC5: another thread runs Python while the core computes.

    A thread that only wakes every millisecond must run in the middle half of one long call. With
    the lock held it cannot run at all until the call returns, since the call is one bytecode.
    """
    points = _scattered(100.0, n=1_000_000)
    octaves = noise._octaves(1, tuple(100.0 / 2.0**k for k in range(8)), np.full(8, 0.35))
    out = np.empty(len(points))
    ticks: list[float] = []
    stop = threading.Event()

    def tick() -> None:
        while not stop.is_set():
            ticks.append(time.perf_counter())
            time.sleep(0.001)

    thread = threading.Thread(target=tick)
    thread.start()
    try:
        while not ticks:
            time.sleep(0.001)
        start = time.perf_counter()
        core.fractal(points, noise._GRAD_X, noise._GRAD_Y, octaves, out)
        end = time.perf_counter()
    finally:
        stop.set()
        thread.join()
    quarter = (end - start) / 4
    assert any(start + quarter < t < end - quarter for t in ticks), f"call took {end - start:.3f} s"


# ------------------------------------------------------------------ which core is used


def test_without_the_package_orss_says_so_once_and_uses_python(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """WP-1.16b AC6: no package: the Python version, one quiet line, and provenance says so."""
    monkeypatch.setitem(sys.modules, "orss_core", None)
    with caplog.at_level(logging.DEBUG, logger="orss"):
        values = [uniform_noise(_scattered(5.0, n=10), 1, (1.0,)) for _ in range(3)]
        assert rust_core.core_in_use() == {"name": "python", "version": __version__}
    assert np.all((values[0] >= 0) & (values[0] <= 1))
    (record,) = [r for r in caplog.records if r.name == "orss.rust_core"]
    assert "is not installed" in record.getMessage()


def test_the_switch_forces_python_without_a_word(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """WP-1.16b AC6: ORSS_CORE=python does not even import the core, and says nothing."""

    def no_import(name: str) -> None:
        raise AssertionError(f"imported {name}")

    monkeypatch.setattr(rust_core.importlib, "import_module", no_import)
    monkeypatch.setenv(rust_core.CHOICE_VARIABLE, "python")
    with caplog.at_level(logging.DEBUG, logger="orss"):
        uniform_noise(np.zeros((2, 2)), 1, (1.0,))
        assert rust_core.core_in_use()["name"] == "python"
    assert not caplog.records


def test_the_installed_core_is_used_and_recorded(core: types.ModuleType) -> None:
    """WP-1.16b AC1/AC6: an installed core of the same version is used and named."""
    assert rust_core.module() is core
    assert rust_core.core_in_use() == {"name": "rust", "version": __version__}


@pytest.mark.parametrize(
    ("fake", "reason"),
    [
        (types.SimpleNamespace(__version__="9.9.9"), "has version 9.9.9 but orss has"),
        (types.SimpleNamespace(), "has version None"),
        (ImportError("wrong architecture"), "could not be imported (wrong architecture)"),
        (ModuleNotFoundError("x", name="something_else"), "could not be imported"),
    ],
)
def test_a_core_that_does_not_fit_is_not_used(
    monkeypatch: pytest.MonkeyPatch, fake: object, reason: str
) -> None:
    """WP-1.16b AC1: the version must match exactly, checked when the core is imported."""

    def imported(name: str) -> object:
        if isinstance(fake, Exception):
            raise fake
        return fake

    monkeypatch.setattr(rust_core.importlib, "import_module", imported)
    assert rust_core.module() is None
    monkeypatch.setenv(rust_core.CHOICE_VARIABLE, "rust")
    with pytest.raises(RenderError) as caught:
        rust_core.module()
    assert reason in str(caught.value)


def test_an_unknown_choice_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-1.16b AC6: a mistyped switch does not silently pick a core."""
    monkeypatch.setenv(rust_core.CHOICE_VARIABLE, "Python3")
    with pytest.raises(RenderError, match="auto, python, rust"):
        rust_core.module()


def test_a_failed_copy_is_a_render_error() -> None:
    """WP-1.16b AC5: no memory for the copy is reported as the core's failure."""
    fake = types.ModuleType("fake")
    fake.CoreError = type("CoreError", (ValueError,), {})  # type: ignore[attr-defined]
    with pytest.raises(RenderError, match="no memory"), rust_core.translated_errors(fake):
        raise MemoryError("no memory")


@pytest.mark.parametrize("choice", ["auto", "rust"])
def test_wp116k_a_core_that_fails_under_auto_names_the_way_without_it(
    monkeypatch: pytest.MonkeyPatch, choice: str
) -> None:
    """WP-1.16k: ``ORSS_CORE=python`` is named only where the core was not asked for."""
    monkeypatch.setenv(rust_core.CHOICE_VARIABLE, choice)
    fake = types.ModuleType("fake")
    fake.CoreError = type("CoreError", (ValueError,), {})  # type: ignore[attr-defined]
    with pytest.raises(RenderError) as caught, rust_core.translated_errors(fake):
        raise fake.CoreError("internal", "", "a panic")
    assert ("ORSS_CORE=python" in str(caught.value)) == (choice == "auto")


# ------------------------------------------------------------------ the two packages


def _toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def test_the_core_is_an_extra_of_exactly_this_version(repo_root: Path) -> None:
    """WP-1.16b AC1: orss stays pure Python; orss-core is an extra, at the same version."""
    project = _toml(repo_root / "pyproject.toml")["project"]
    assert project["optional-dependencies"]["core"] == [f"orss-core=={__version__}"]
    assert not any("orss-core" in line for line in project["dependencies"])
    package = _toml(repo_root / "rust" / "python" / "pyproject.toml")["project"]
    assert package["version"] == __version__
    cargo = _toml(repo_root / "rust" / "Cargo.toml")["workspace"]["package"]["version"]
    assert cargo.replace("-dev.", ".dev") == __version__


def test_the_crates_keep_their_promises(repo_root: Path) -> None:
    """WP-1.16b AC1: `core` forbids unsafe code and has no dependencies, so no Python."""
    crate = _toml(repo_root / "rust" / "core" / "Cargo.toml")
    assert crate["lints"]["rust"]["unsafe_code"] == "forbid"
    assert "dependencies" not in crate
    boundary = (repo_root / "rust" / "python" / "src" / "lib.rs").read_text(encoding="utf-8")
    assert "unsafe {" not in boundary
    assert "unsafe fn" not in boundary
    features = _toml(repo_root / "rust" / "python" / "Cargo.toml")["dependencies"]["pyo3"]
    assert "abi3-py312" in features["features"]


#: Crates that are built but end in no wheel.
BUILD_ONLY = {
    "heck",
    "proc-macro2",
    "pyo3-build-config",
    "pyo3-macros",
    "pyo3-macros-backend",
    "quote",
    "syn",
    "target-lexicon",
    "unicode-ident",
}
#: Crates whose code is in the wheel; portable-atomic only on processors without 64-bit atomics.
LINKED = {"libc", "once_cell", "portable-atomic", "pyo3", "pyo3-ffi"}


def test_the_wheel_carries_the_notices_of_every_linked_crate(repo_root: Path) -> None:
    """WP-1.16b AC8: only approved crates, and a notice for each whose code is shipped."""
    lock = _toml(repo_root / "rust" / "Cargo.lock")["package"]
    outside = {p["name"]: p for p in lock if "source" in p}
    assert set(outside) == BUILD_ONLY | LINKED
    assert all(len(p["checksum"]) == 64 for p in outside.values())
    folder = repo_root / "rust" / "python"
    notices = (folder / "THIRD-PARTY-NOTICES.md").read_text(encoding="utf-8")
    for name in sorted(LINKED):
        assert f"| {name} {outside[name]['version']} |" in notices, name
    # code taken into a source file, not linked as a crate
    assert "Copyright (c) 2005-2025, NumPy Developers." in notices
    assert "Redistributions in binary form must reproduce the above" in notices
    assert "Neither the name of the NumPy Developers" in notices
    assert "IN NO EVENT SHALL THE COPYRIGHT" in notices
    trig = (repo_root / "rust" / "core" / "src" / "trig.rs").read_text(encoding="utf-8")
    assert "NumPy Developers" in trig
    assert (folder / "LICENSE").read_bytes() == (repo_root / "LICENSE").read_bytes()
    declared = _toml(folder / "pyproject.toml")["project"]["license-files"]
    assert declared == ["LICENSE", "THIRD-PARTY-NOTICES.md"]


@pytest.mark.parametrize("ratios", [(1.0, 0.333333), (1.0, 0.25, 0.076923, 0.025), (1.0, 1e-6)])
def test_the_quantile_tables_measured_by_both_cores_agree(
    both: Callable[..., Any], ratios: tuple[float, ...]
) -> None:
    """The measurement behind every uniform noise (WP-1.16c1, step 0), not read from a cache."""
    amplitudes = tuple(float(a) for a in noise._amplitudes(ratios, None))
    _assert_same(*both(lambda: noise._measure_quantiles(ratios, amplitudes)))


def test_without_the_core_a_workspace_is_told_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    """WP-2.17e, point 4: a second process of the same workspace says nothing; another
    workspace is told."""
    monkeypatch.delenv("ORSS_NOTICES")
    monkeypatch.setattr(rust_core, "cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setitem(sys.modules, "orss_core", None)
    told = []
    for workspace in ("a", "a", "b"):
        monkeypatch.setenv("ORSS_WORKSPACE", str(tmp_path / workspace))
        _forget()  # as a new process
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="orss"):
            assert rust_core.module() is None
        told.append([r.getMessage() for r in caplog.records])
    assert [len(t) for t in told] == [1, 0, 1]
    assert "a run takes about 1.5 times as long" in told[0][0]
    assert "`mise run rust-install`, then `mise run setup`" in told[0][0]


def test_doctor_says_what_is_without_the_core(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-2.17e, point 4: ``orss doctor`` says it every time, with the cost and the command."""
    from orss.services.find_data import rust_component

    monkeypatch.setitem(sys.modules, "orss_core", None)
    for _ in range(2):
        found = rust_component()
        assert (found.name, found.available, found.required) == ("Rust core", False, False)
        assert "a run takes about 1.5 times as long" in found.detail
        assert "`mise run setup`" in found.detail
        assert not found.detail.endswith("\u2026")
        assert found.detail.startswith("orss-core is not installed: ")


@pytest.mark.parametrize("built", [None, rust_core.INTERFACE_VERSION + 1])
@pytest.mark.parametrize(
    ("from_source", "advice"),
    [(True, "python scripts/rust.py build"), (False, "ownload the current version")],
)
def test_wp116i_an_outdated_core_is_not_used_and_says_what_to_do(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    built: int | None,
    from_source: bool,
    advice: str,
) -> None:
    """WP-1.16i: the same version of orss but another interface, or a core too old to say: one
    warning with the remedy, the Python version under auto, a RenderError under rust, and
    ``orss doctor`` says it."""
    fake = types.SimpleNamespace(__version__=__version__)
    if built is not None:
        fake.INTERFACE_VERSION = built
    monkeypatch.setattr(rust_core.importlib, "import_module", lambda name: fake)
    monkeypatch.setattr(rust_core, "_from_source", lambda: from_source)
    monkeypatch.setenv("ORSS_NOTICES", "off")
    with caplog.at_level(logging.DEBUG, logger="orss"):
        assert rust_core.module() is None
        assert rust_core.core_in_use() == {"name": "python", "version": __version__}
    (record,) = [r for r in caplog.records if r.name == "orss.rust_core"]
    assert record.levelno == logging.WARNING
    assert "is outdated" in record.getMessage()
    assert advice in record.getMessage()
    line = rust_component()
    assert not line.available
    assert "is outdated" in line.detail
    assert advice in line.detail
    monkeypatch.setenv(rust_core.CHOICE_VARIABLE, "rust")
    with pytest.raises(RenderError, match="is outdated") as caught:
        rust_core.module()
    assert advice in str(caught.value)


def test_wp116i_the_built_core_has_the_interface_orss_needs(core: types.ModuleType) -> None:
    """WP-1.16i: the core built from these sources says the same number."""
    assert core.INTERFACE_VERSION == rust_core.INTERFACE_VERSION
