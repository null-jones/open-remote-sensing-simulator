"""Tests for the WP-1.4h fixes (adversarial re-review of the atmosphere package).

Items 1 (pickles), 3 (re-entrant cache), 5 (lone surrogates), 6 (basis identity, equality and
hash), 7 (unregistered basis keeps the entry), 8 (old entries, prune), 9 (documented limits)
and 10 (small validation gaps). Item 2 (chunk consistency) is in test_solar_irradiance.py,
item 4 (module rename) in test_package_api.py, item 11 (test time) in
test_analytic_fixes.py.
"""

from __future__ import annotations

import copy
import copyreg
import dataclasses
import io
import json
import math
import pickle
import threading
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import ArrayLike, NDArray

import orss.atmosphere.analytic as analytic
import orss.atmosphere.model as model_module
from orss.atmosphere.analytic import layer_optics, spherical_albedo
from orss.atmosphere.cache import CACHE_FORMAT_VERSION, TableCache, backend_class_name, cache_key
from orss.atmosphere.model import (
    AtmosphereState,
    AtmosphereTables,
    NoAtmosphereBackend,
    SunViewGeometry,
    register_sky_basis,
    sky_basis_from_spec,
)
from orss.atmosphere.solar_irradiance import (
    SolarSpectrum,
    solar_irradiance_from_arrays,
    synthetic_solar_irradiance,
)
from orss.core import Quantity, SpectralGrid, Spectrum
from orss.errors import (
    CacheReentryError,
    InvalidSkyBasisSpecError,
    InvalidSolarSpectrumError,
    PickleRefusedError,
    TableValueError,
    UnsupportedSkyBasisError,
)

FloatArray = NDArray[np.float64]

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
BACKEND = NoAtmosphereBackend(SOLAR)
TABLE_KWARGS: dict[str, Any] = {}


def base_tables() -> AtmosphereTables:
    return BACKEND.compute(STATE, GEOMETRY, GRID)


def tables_with(bases: tuple[Any, ...] | None = None, **changes: Any) -> AtmosphereTables:
    """Tables of the no-atmosphere backend with the given sky bases (one coefficient row each)
    and field changes."""
    t = base_tables()
    n = GRID.size
    fields = {f.name: getattr(t, f.name) for f in dataclasses.fields(t) if f.init}
    if bases is not None:
        fields["sky_bases"] = bases
        fields["sky_radiance_coeff_w_m2_sr_nm"] = np.zeros((len(bases), n))
        fields["two_way_sky_w_m2_sr_nm"] = np.zeros((len(bases), n))
    fields.update(changes)
    return AtmosphereTables(**fields)


# ----------------------------------------------------------------------------- item 1


def hand_built(cls: type, state: Any, *, newobj: bool = False) -> bytes:
    """A pickle that restores ``state`` into a bare instance of ``cls`` (what an old layout, a
    foreign writer or a hand-made payload does), via ``copyreg._reconstructor`` or
    ``copyreg.__newobj__``."""

    class Payload:
        def __reduce__(self) -> tuple[Any, ...]:
            if newobj:
                return (copyreg.__newobj__, (cls,), state)
            return (copyreg._reconstructor, (cls, object, None), state)

    # protocol 0 writes copyreg.__newobj__ as an ordinary REDUCE (protocol 2+ would check it)
    return pickle.dumps(Payload(), protocol=0 if newobj else pickle.HIGHEST_PROTOCOL)


OLD_STATE_LAYOUT = {
    "surface_pressure_hpa": 1013.25,
    "aod_550nm": 0.1,
    "angstrom_exponent": 1.3,
    "aerosol_single_scattering_albedo": 0.95,
    "aerosol_asymmetry": 0.7,
}
OLD_GEOMETRY_LAYOUT = {
    "solar_zenith_deg": 35.0,
    "solar_azimuth_deg": 150.0,
    "view_zenith_deg": 10.0,
    "view_azimuth_deg": 20.0,
    "earth_sun_distance_au": 0.983,
    "sensor_altitude_m": None,
}


def old_tables_layout() -> dict[str, Any]:
    """The state of tables as an older commit pickled them: a ``__dict__`` of the declared
    fields only (no private cache fields), with writable arrays."""
    t = base_tables()
    layout = {f.name: getattr(t, f.name) for f in dataclasses.fields(t) if f.init}
    for name, value in layout.items():
        if isinstance(value, np.ndarray):
            layout[name] = np.array(value)  # writable
    return layout


def old_solar_layout() -> dict[str, Any]:
    return {"spectrum": None, "label": "old", "is_synthetic": True}


CLASSES_AND_STATES: list[tuple[type, Any]] = [
    (AtmosphereState, [math.nan, -5.0, 99.0, 7.0, 3.0]),
    (AtmosphereState, OLD_STATE_LAYOUT),
    (AtmosphereState, (None, OLD_STATE_LAYOUT)),
    (SunViewGeometry, [math.nan, -5.0, 99.0, 7.0, 3.0, None]),
    (SunViewGeometry, OLD_GEOMETRY_LAYOUT),
    (SunViewGeometry, (None, OLD_GEOMETRY_LAYOUT)),
    (AtmosphereTables, old_tables_layout()),
    (AtmosphereTables, (None, old_tables_layout())),
    (AtmosphereTables, [math.nan] * 5),
    (SolarSpectrum, old_solar_layout()),
    (SolarSpectrum, (None, old_solar_layout())),
    (SolarSpectrum, [None, "x", True]),
]


@pytest.mark.parametrize("newobj", [False, True], ids=["_reconstructor", "__newobj__"])
@pytest.mark.parametrize(
    ("cls", "state"),
    CLASSES_AND_STATES,
    ids=[f"{c.__name__}-{i}" for i, (c, _) in enumerate(CLASSES_AND_STATES)],
)
def test_item1_unpickling_by_restoring_state_is_refused(
    cls: type, state: Any, newobj: bool
) -> None:
    """WP-1.4h item 1: a pickle that restores state directly (the reconstructor form with NaN
    and negative values, or an old layout with writable arrays and missing fields) raises the
    package's error instead of loading an unvalidated object."""
    payload = hand_built(cls, state, newobj=newobj)
    with pytest.raises(PickleRefusedError, match=cls.__name__):
        pickle.loads(payload)  # noqa: S301


def test_item1_the_reviewers_exact_payload_raises() -> None:
    """WP-1.4h item 1: ``(copyreg._reconstructor, (AtmosphereState, object, None),
    [nan, -5.0, 99.0, 7.0, 3.0])`` no longer yields an AtmosphereState with NaN pressure."""

    class Payload:
        def __reduce__(self) -> tuple[Any, ...]:
            return (
                copyreg._reconstructor,
                (AtmosphereState, object, None),
                [math.nan, -5.0, 99.0, 7.0, 3.0],
            )

    with pytest.raises(PickleRefusedError, match="constructor"):
        pickle.loads(pickle.dumps(Payload()))  # noqa: S301


def test_item1_the_error_is_a_package_error() -> None:
    """WP-1.4h item 1: PickleRefusedError derives from AtmosphereError (and so OrssError)."""
    from orss.errors import AtmosphereError, OrssError

    assert issubclass(PickleRefusedError, AtmosphereError)
    assert issubclass(PickleRefusedError, OrssError)


@pytest.mark.parametrize(
    "make",
    [
        lambda: STATE,
        lambda: GEOMETRY,
        base_tables,
        lambda: SOLAR,
        lambda: solar_irradiance_from_arrays(
            [300.0, 400.0, 500.0], [1.0, 2.0, 3.0], label="tabulated"
        ),
    ],
    ids=["state", "geometry", "tables", "analytic solar", "tabulated solar"],
)
@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_item1_round_trip_still_works_and_is_equal(make: Callable[[], Any], protocol: int) -> None:
    """WP-1.4h item 1: the constructor route is intact for every protocol."""
    original = make()
    restored = pickle.loads(pickle.dumps(original, protocol=protocol))  # noqa: S301
    assert type(restored) is type(original)
    assert restored == original
    if isinstance(restored, AtmosphereTables):
        assert restored.content_hash() == original.content_hash()
        assert not restored.transmittance_up.flags.writeable


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class StateSub(AtmosphereState):
    extra: float = 1.0


class GeometrySub(SunViewGeometry):
    pass


class TablesSub(AtmosphereTables):
    pass


class SolarSub(SolarSpectrum):
    pass


@pytest.mark.parametrize(
    "make",
    [
        lambda: StateSub(**OLD_STATE_LAYOUT, extra=2.0),
        lambda: GeometrySub(**OLD_GEOMETRY_LAYOUT),
        lambda: TablesSub(
            **{
                f.name: getattr(base_tables(), f.name)
                for f in dataclasses.fields(base_tables())
                if f.init
            }
        ),
        lambda: SolarSub(
            None,
            "sub",
            True,
            planck_temperature_k=5000.0,
            planck_total_solar_irradiance_w_m2=1000.0,
        ),
    ],
    ids=["state", "geometry", "tables", "solar"],
)
def test_item1_pickling_a_subclass_is_refused_not_returned_as_the_base(
    make: Callable[[], Any],
) -> None:
    """WP-1.4h item 1: a subclass either round-trips as that subclass or is refused; here it
    is refused with the package's error, and never silently becomes the base class."""
    obj = make()
    with pytest.raises(PickleRefusedError, match="subclass"):
        pickle.dumps(obj)
    assert copy.copy(obj) is obj  # copying an immutable value is unaffected


# ----------------------------------------------------------------------------- item 3


class ReentrantBackend(NoAtmosphereBackend):
    """Asks the cache for the same key from inside ``compute`` (the same thread)."""

    def compute(
        self, state: AtmosphereState, geometry: SunViewGeometry, grid: SpectralGrid
    ) -> AtmosphereTables:
        cache: TableCache = object.__getattribute__(self, "_cache")
        return cache.get_or_compute(self, state, geometry, grid)


def run_with_timeout(target: Callable[[], Any], timeout_s: float = 20.0) -> Any:
    """Run ``target`` in a daemon thread; fail the test if it has not finished."""
    outcome: dict[str, Any] = {}

    def work() -> None:
        try:
            outcome["value"] = target()
        except BaseException as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(timeout_s)
    assert not thread.is_alive(), "the call hung (re-entrant wait on its own lock)"
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def test_item3_reentry_for_the_same_key_raises_instead_of_hanging(tmp_path: Path) -> None:
    """WP-1.4h item 3: a backend that asks the cache for the key it is computing gets
    CacheReentryError (within the timeout guard), and the cache is usable afterwards."""
    cache = TableCache(tmp_path)
    backend = ReentrantBackend(SOLAR)
    object.__setattr__(backend, "_cache", cache)
    with pytest.raises(CacheReentryError, match="itself"):
        run_with_timeout(lambda: cache.get_or_compute(backend, STATE, GEOMETRY, GRID))
    assert cache._key_locks == {}  # the lock was released
    assert len(cache) == 0
    # the plain backend still computes and stores the same key
    run_with_timeout(lambda: cache.get_or_compute(BACKEND, STATE, GEOMETRY, GRID))


class OtherKeyBackend(NoAtmosphereBackend):
    """Asks the cache for a *different* key (another grid) while computing."""

    def compute(
        self, state: AtmosphereState, geometry: SunViewGeometry, grid: SpectralGrid
    ) -> AtmosphereTables:
        cache: TableCache = object.__getattribute__(self, "_cache")
        other = SpectralGrid.regular(500.0, 505.0, 1.0)
        inner = cache.get_or_compute(BACKEND, state, geometry, other)
        assert inner.grid == other
        return super().compute(state, geometry, grid)


def test_item3_reentry_for_another_key_keeps_working(tmp_path: Path) -> None:
    """WP-1.4h item 3: while computing key A the backend may ask for key B (nested), and both
    end up stored."""
    cache = TableCache(tmp_path)
    backend = OtherKeyBackend(SOLAR)
    object.__setattr__(backend, "_cache", cache)
    result = run_with_timeout(lambda: cache.get_or_compute(backend, STATE, GEOMETRY, GRID))
    assert result.grid == GRID
    assert len(cache) == 2


def test_item3_another_thread_waiting_for_the_key_is_not_a_reentry(tmp_path: Path) -> None:
    """WP-1.4h item 3: a second thread asking for a key that the first thread computes still
    waits (and gets the stored result) rather than raising."""
    cache = TableCache(tmp_path)
    gate = threading.Event()
    entered = threading.Event()

    class Gated(NoAtmosphereBackend):
        def compute(
            self, state: AtmosphereState, geometry: SunViewGeometry, grid: SpectralGrid
        ) -> AtmosphereTables:
            entered.set()
            assert gate.wait(20)
            return super().compute(state, geometry, grid)

    backend = Gated(SOLAR)
    results: list[Any] = []
    first = threading.Thread(
        target=lambda: results.append(cache.get_or_compute(backend, STATE, GEOMETRY, GRID)),
        daemon=True,
    )
    first.start()
    assert entered.wait(20)
    second = threading.Thread(
        target=lambda: results.append(cache.get_or_compute(backend, STATE, GEOMETRY, GRID)),
        daemon=True,
    )
    second.start()
    gate.set()
    first.join(20)
    second.join(20)
    assert not first.is_alive()
    assert not second.is_alive()
    assert len(results) == 2
    assert results[0] == results[1]


# ----------------------------------------------------------------------------- item 5

SURROGATE = "ab\ud800cd"


@pytest.mark.parametrize(
    "field", ["solar_label", "approximation", "backend_name", "backend_version"]
)
def test_item5_tables_refuse_a_lone_surrogate_in_each_text_field(field: str) -> None:
    """WP-1.4h item 5: a lone surrogate in a text field of the tables is refused at
    construction with the package's error naming the field (it used to pass and break
    content_hash, hash and the cache later)."""
    with pytest.raises(TableValueError, match=field):
        tables_with(**{field: SURROGATE})


def test_item5_solar_spectrum_label_refuses_a_lone_surrogate() -> None:
    """WP-1.4h item 5: the label of a solar spectrum, however it is built."""
    good = Spectrum(SpectralGrid([300.0, 400.0, 500.0]), [1.0, 2.0, 3.0], Quantity.IRRADIANCE)
    with pytest.raises(InvalidSolarSpectrumError, match="label"):
        SolarSpectrum(good, SURROGATE, False)
    with pytest.raises(InvalidSolarSpectrumError, match="label"):
        SolarSpectrum(
            None,
            SURROGATE,
            True,
            planck_temperature_k=5000.0,
            planck_total_solar_irradiance_w_m2=1.0,
        )
    with pytest.raises(InvalidSolarSpectrumError, match="label"):
        solar_irradiance_from_arrays([300.0, 400.0, 500.0], [1.0, 2.0, 3.0], label=SURROGATE)


def test_item5_valid_non_ascii_text_is_still_accepted() -> None:
    """WP-1.4h item 5: only unencodable text is refused (an astral character and a
    combining accent are fine)."""
    t = tables_with(solar_label="Soleil \u2600 \U0001f31e e\u0301", approximation="\u00e9")
    assert isinstance(t.content_hash(), str)


def test_item5_a_backend_producing_a_surrogate_name_fails_at_its_tables() -> None:
    """WP-1.4h item 5: the failure is at the tables' construction, naming the field, so no
    result is computed and then lost in get_or_compute."""

    class Bad(NoAtmosphereBackend):
        @property
        def name(self) -> str:
            return SURROGATE

    with pytest.raises(TableValueError, match="backend_name"):
        Bad(SOLAR).compute(STATE, GEOMETRY, GRID)


# ----------------------------------------------------------------------------- item 6


@dataclasses.dataclass(frozen=True)
class Cone:
    """A basis whose spec holds a number that may be an int or a float: ``Cone(1) ==
    Cone(1.0)`` but the specs ``{"width": 1}`` and ``{"width": 1.0}`` serialise differently."""

    width: float
    name: str = "h14-cone"
    horizontal_irradiance_factor: float = 2.0

    def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
        zenith = np.asarray(zenith_deg, dtype=float)
        shape = np.broadcast_shapes(zenith.shape, np.shape(azimuth_deg))
        return np.broadcast_to(np.cos(np.radians(zenith)) ** 2, shape).copy()

    def to_spec(self) -> dict[str, Any]:
        return {"width": self.width}


register_sky_basis("h14-cone", lambda spec: Cone(spec["width"]))


def test_item6_equal_tables_have_equal_hashes_for_int_and_float_specs() -> None:
    """WP-1.4h item 6: Cone(1) and Cone(1.0) used to make tables that compare equal and hash
    differently. Equality now compares (name, canonical spec text, factor): they are unequal,
    and in general equal implies equal hash."""
    a = tables_with((Cone(1),))
    b = tables_with((Cone(1.0),))
    c = tables_with((Cone(1),))
    assert Cone(1) == Cone(1.0)  # the premise: the basis objects are equal
    assert a.content_hash() != b.content_hash()
    assert a != b
    assert a == c
    assert hash(a) == hash(c)
    # the law: equal tables have equal hashes
    for x, y in ((a, b), (a, c), (b, c)):
        assert (x != y) or (hash(x) == hash(y))


@dataclasses.dataclass(frozen=True)
class Liar:
    """Hidden state (``scale``) that the spec does not capture, and an ``__eq__`` that lies."""

    scale: float
    name: str = "h14-liar"
    horizontal_irradiance_factor: float = 2.0

    def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
        shape = np.broadcast_shapes(np.shape(zenith_deg), np.shape(azimuth_deg))
        return np.full(shape, self.scale)

    def to_spec(self) -> dict[str, Any]:
        return {}

    def __eq__(self, other: object) -> bool:
        return True

    def __hash__(self) -> int:
        return 0


register_sky_basis("h14-liar", lambda spec: Liar(scale=1.0))


def test_item6_a_basis_with_a_lying_eq_and_hidden_state_is_refused() -> None:
    """WP-1.4h item 6: a basis whose __eq__ says it equals its rebuilt twin but whose hidden
    state changes what it evaluates to used to be accepted and lose the state on a round
    trip. The identity check also compares the values at probe directions."""
    with pytest.raises(UnsupportedSkyBasisError, match="h14-liar"):
        tables_with((Liar(scale=3.0),))
    tables_with((Liar(scale=1.0),))  # the registered twin itself is fine


@dataclasses.dataclass(frozen=True, eq=False)
class FactorBasis:
    """A basis with a chosen factor; the factor travels in the spec as text, so that NaN and
    infinities can be tested (JSON refuses them as numbers)."""

    factor: float
    name: str = "h14-factor"

    @property
    def horizontal_irradiance_factor(self) -> float:
        return self.factor

    def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
        shape = np.broadcast_shapes(np.shape(zenith_deg), np.shape(azimuth_deg))
        return np.ones(shape)

    def to_spec(self) -> dict[str, Any]:
        return {"factor": repr(self.factor)}

    def __eq__(self, other: object) -> bool:
        return isinstance(other, FactorBasis) and repr(self.factor) == repr(other.factor)

    def __hash__(self) -> int:
        return hash(repr(self.factor))


register_sky_basis("h14-factor", lambda spec: FactorBasis(float(spec["factor"])))


@pytest.mark.parametrize("factor", [0.0, -1.0, -math.pi, math.nan, math.inf, -math.inf])
def test_item6_horizontal_irradiance_factor_must_be_finite_and_positive(factor: float) -> None:
    """WP-1.4h item 6: a zero, negative or non-finite horizontal_irradiance_factor is refused."""
    with pytest.raises(TableValueError, match="horizontal_irradiance_factor"):
        tables_with((FactorBasis(factor),))
    tables_with((FactorBasis(0.5),))


@dataclasses.dataclass(frozen=True, eq=False)
class OddBasis:
    """Evaluates to ``bad`` at a zenith of 89.5 degrees (not a probe direction) and 1 elsewhere."""

    bad: float
    name: str = "h14-odd"
    horizontal_irradiance_factor: float = 2.0

    def __eq__(self, other: object) -> bool:
        return isinstance(other, OddBasis) and repr(self.bad) == repr(other.bad)

    def __hash__(self) -> int:
        return hash(repr(self.bad))

    def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
        zenith = np.asarray(zenith_deg, dtype=float)
        shape = np.broadcast_shapes(zenith.shape, np.shape(azimuth_deg))
        out = np.ones(shape)
        return np.where(np.broadcast_to(zenith, shape) == 89.5, self.bad, out)

    def to_spec(self) -> dict[str, Any]:
        return {"bad": repr(self.bad)}


register_sky_basis("h14-odd", lambda spec: OddBasis(float(spec["bad"])))


@pytest.mark.parametrize("bad", [-0.5, math.nan, math.inf])
def test_item6_evaluated_values_must_be_finite_and_non_negative(bad: float) -> None:
    """WP-1.4h item 6: where the tables evaluate a basis (sky_radiance_w_m2_sr_nm) a negative
    or non-finite value is refused with the package's error."""
    t = tables_with((OddBasis(bad),))
    assert t.sky_radiance_w_m2_sr_nm(45.0, 0.0).shape == (GRID.size,)
    with pytest.raises(TableValueError, match="h14-odd"):
        t.sky_radiance_w_m2_sr_nm(89.5, 0.0)


@dataclasses.dataclass(frozen=True, eq=False)
class NegBasis:
    """Constant ``bad`` in every direction (the probe directions included)."""

    bad: float
    name: str = "h14-neg"
    horizontal_irradiance_factor: float = 2.0

    def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
        return np.full(np.broadcast_shapes(np.shape(zenith_deg), np.shape(azimuth_deg)), self.bad)

    def to_spec(self) -> dict[str, Any]:
        return {"bad": repr(self.bad)}

    def __eq__(self, other: object) -> bool:
        return isinstance(other, NegBasis) and repr(self.bad) == repr(other.bad)

    def __hash__(self) -> int:
        return hash(repr(self.bad))


register_sky_basis("h14-neg", lambda spec: NegBasis(float(spec["bad"])))


@pytest.mark.parametrize("bad", [-0.5, math.nan, math.inf])
def test_item6_a_basis_that_is_negative_at_the_probe_directions_is_refused(bad: float) -> None:
    """WP-1.4h item 6: the construction-time check of the evaluated values."""
    with pytest.raises(TableValueError, match="h14-neg"):
        tables_with((NegBasis(bad),))
    tables_with((NegBasis(0.25),))


class SpecRaises:
    name = "h14-raises"
    horizontal_irradiance_factor = 2.0

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc

    def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
        return np.ones(np.broadcast_shapes(np.shape(zenith_deg), np.shape(azimuth_deg)))

    def to_spec(self) -> dict[str, Any]:
        raise self.exc


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("boom"),
        KeyError("k"),
        ZeroDivisionError(),
        RecursionError(),
        AttributeError("x"),
    ],
)
def test_item6_any_exception_from_to_spec_is_the_package_error(exc: BaseException) -> None:
    """WP-1.4h item 6: an exception raised by a basis's to_spec() is an
    InvalidSkyBasisSpecError naming the basis class, whatever its type."""
    with pytest.raises(InvalidSkyBasisSpecError, match="SpecRaises"):
        tables_with((SpecRaises(exc),))


def nested(depth: int) -> Any:
    value: Any = 1
    for _ in range(depth):
        value = [value]
    return value


def self_referencing_list() -> Any:
    a: list[Any] = []
    a.append(a)
    return a


def self_referencing_dict() -> Any:
    d: dict[str, Any] = {}
    d["me"] = d
    return d


@pytest.mark.parametrize(
    "spec",
    [
        {"n": 10**5000},
        {"n": -(10**5000)},
        {"deep": nested(100)},
        {"deep": nested(100_000)},
        {"loop": self_referencing_list()},
        self_referencing_dict(),
    ],
    ids=["huge int", "huge negative int", "nested 100", "nested 100000", "self list", "self dict"],
)
def test_item6_unencodable_specs_are_the_package_error(spec: dict[str, Any]) -> None:
    """WP-1.4h item 6: integers too large to encode, specs nested too deeply and
    self-referencing specs raise InvalidSkyBasisSpecError (not ValueError or RecursionError),
    both from the registry and from a basis's to_spec()."""
    with pytest.raises(InvalidSkyBasisSpecError):
        sky_basis_from_spec("isotropic", spec)

    class Holder:
        name = "h14-holder"
        horizontal_irradiance_factor = 2.0

        def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
            return np.ones(np.broadcast_shapes(np.shape(zenith_deg), np.shape(azimuth_deg)))

        def to_spec(self) -> dict[str, Any]:
            return spec

    with pytest.raises(InvalidSkyBasisSpecError):
        tables_with((Holder(),))


def test_item6_a_deep_but_legal_spec_is_accepted() -> None:
    """WP-1.4h item 6: the depth limit (64) does not refuse ordinary nesting."""
    built = sky_basis_from_spec("h14-cone", {"width": 1.0})
    assert built == Cone(1.0)
    with pytest.raises(InvalidSkyBasisSpecError):  # the isotropic factory takes no parameters
        sky_basis_from_spec("isotropic", {"a": nested(10)})


def test_item6_the_content_hash_is_computed_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """WP-1.4h item 6: the tables are immutable, so hash() does not recompute SHA-256 over all
    arrays each time: the array encoder runs for one pass (grid + nine arrays) however often
    the hash is asked for."""
    t = tables_with()
    calls = 0
    real = model_module.update_array

    def counting(digest: Any, value: FloatArray) -> None:
        nonlocal calls
        calls += 1
        real(digest, value)

    monkeypatch.setattr(model_module, "update_array", counting)
    first = t.content_hash()
    for _ in range(5):
        assert t.content_hash() == first
        hash(t)
    assert calls == 1 + len(model_module.TABLE_ARRAY_FIELDS)


def test_item6_the_cached_hash_does_not_leak_into_equality_or_pickles() -> None:
    """WP-1.4h item 6: asking for the hash on one table does not make it unequal to a fresh
    equal table, and a pickle of a hashed table equals the original."""
    a = tables_with()
    b = tables_with()
    a.content_hash()
    assert a == b
    assert pickle.loads(pickle.dumps(a)) == b  # noqa: S301


# ----------------------------------------------------------------------------- item 7


def custom_backend_tables(basis: Any, name: str) -> tuple[NoAtmosphereBackend, AtmosphereTables]:
    """A backend whose tables carry ``basis``, plus those tables."""

    class WithBasis(NoAtmosphereBackend):
        def compute(
            self, state: AtmosphereState, geometry: SunViewGeometry, grid: SpectralGrid
        ) -> AtmosphereTables:
            base = super().compute(state, geometry, grid)
            fields = {f.name: getattr(base, f.name) for f in dataclasses.fields(base) if f.init}
            n = grid.size
            fields.update(
                sky_bases=(basis,),
                sky_radiance_coeff_w_m2_sr_nm=np.zeros((1, n)),
                two_way_sky_w_m2_sr_nm=np.zeros((1, n)),
            )
            return AtmosphereTables(**fields)

    backend = WithBasis(SOLAR)
    return backend, backend.compute(STATE, GEOMETRY, GRID)


def test_item7_an_entry_with_an_unregistered_basis_is_a_miss_and_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.4h item 7: a process that has not registered a custom basis reads an entry written
    by one that has: it is a miss, and the file stays (another process still needs it). Once
    the basis is registered the same entry is a hit."""

    @dataclasses.dataclass(frozen=True)
    class Ghost:
        name: str = "h14-ghost"
        horizontal_irradiance_factor: float = 2.0

        def evaluate(self, zenith_deg: ArrayLike, azimuth_deg: ArrayLike) -> FloatArray:
            return np.ones(np.broadcast_shapes(np.shape(zenith_deg), np.shape(azimuth_deg)))

        def to_spec(self) -> dict[str, Any]:
            return {}

    register_sky_basis("h14-ghost", lambda spec: Ghost())
    backend, tables = custom_backend_tables(Ghost(), "h14-ghost")
    cache = TableCache(tmp_path)
    cache.put(tables, backend)
    key = cache_key(
        tables.backend_name,
        tables.backend_version,
        backend_class_name(backend),
        STATE,
        GEOMETRY,
        GRID,
    )
    path = tmp_path / f"{key}.npz"
    assert cache.get(backend, STATE, GEOMETRY, GRID) == tables

    factories = dict(model_module._SKY_BASIS_FACTORIES)
    monkeypatch.delitem(model_module._SKY_BASIS_FACTORIES, "h14-ghost")  # "another process"
    assert cache.get(backend, STATE, GEOMETRY, GRID) is None
    assert path.exists()  # not deleted
    assert cache.keys() == (key,)
    monkeypatch.setattr(model_module, "_SKY_BASIS_FACTORIES", factories)  # registered again
    assert cache.get(backend, STATE, GEOMETRY, GRID) == tables


def test_item7_a_damaged_entry_is_still_removed(tmp_path: Path) -> None:
    """WP-1.4h item 7: only a well-formed entry with an unregistered *name* is kept; one whose
    basis name is not even text is damaged and is removed as before."""
    cache = TableCache(tmp_path)
    cache.put(base_tables(), BACKEND)
    (path,) = tmp_path.glob("*.npz")
    rewrite_metadata(path, lambda meta: meta.update(sky_bases=[{"name": 1, "spec": {}}]))
    assert cache.get(BACKEND, STATE, GEOMETRY, GRID) is None
    assert not path.exists()


def test_item7_the_registration_rule_is_documented() -> None:
    """WP-1.4h item 7: the registry's docstring, the cache module and the physics document say
    that a custom basis must be registered when its defining module is imported, so that
    spawned workers can unpickle tables that use it."""
    import orss.atmosphere.cache as cache_module

    for text in (register_sky_basis.__doc__, cache_module.__doc__, PHYSICS_DOC):
        flat = " ".join((text or "").split())
        assert "spawn" in flat
        assert "module" in flat
        assert "imported" in flat
    assert "worker" in " ".join((register_sky_basis.__doc__ or "").split())


PHYSICS_DOC = (
    Path(__file__).parents[2] / "docs" / "science" / "physics" / "atmosphere.md"
).read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- item 8


def rewrite_metadata(path: Path, edit: Callable[[dict[str, Any]], None]) -> None:
    """Rewrite the ``metadata_json`` member of a cache entry in place."""
    with np.load(path, allow_pickle=False) as archive:
        members = {name: archive[name] for name in archive.files}
    meta = json.loads(members["metadata_json"].tobytes().decode("utf-8"))
    edit(meta)
    text = json.dumps(meta, sort_keys=True, allow_nan=False, separators=(",", ":"))
    members["metadata_json"] = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
    buffer = io.BytesIO()
    np.savez(buffer, **members)
    path.write_bytes(buffer.getvalue())


def make_old_entry(cache: TableCache, name_hex: str, version: str) -> Path:
    """Copy a current entry to ``<name_hex>.npz`` and relabel it as format ``version``."""
    cache.put(base_tables(), BACKEND)
    current_key = cache_key(
        BACKEND.name, BACKEND.version, backend_class_name(BACKEND), STATE, GEOMETRY, GRID
    )
    current = cache.directory / f"{current_key}.npz"
    target = cache.directory / f"{name_hex}.npz"
    target.write_bytes(current.read_bytes())
    rewrite_metadata(target, lambda m: m.update(format_version=version, key=name_hex))
    return target


def test_item8_keys_and_len_count_only_current_format_entries(tmp_path: Path) -> None:
    """WP-1.4h item 8: entries of earlier format versions stay on disk but are not counted by
    len() or listed by keys()."""
    cache = TableCache(tmp_path)
    old_a = make_old_entry(cache, "a" * 64, "orss.atmosphere.cache.v2")
    old_b = make_old_entry(cache, "b" * 64, "orss.atmosphere.cache.v1")
    cache.put(base_tables(), BACKEND)
    current_key = cache_key(
        BACKEND.name, BACKEND.version, backend_class_name(BACKEND), STATE, GEOMETRY, GRID
    )
    assert old_a.exists()
    assert old_b.exists()
    assert cache.keys() == (current_key,)
    assert len(cache) == 1
    assert CACHE_FORMAT_VERSION not in ("orss.atmosphere.cache.v2", "orss.atmosphere.cache.v1")


def test_item8_an_entry_whose_stored_key_is_not_its_file_name_is_not_current(
    tmp_path: Path,
) -> None:
    """WP-1.4h item 8: a current-format file renamed (or copied) to another key is not an
    entry of this cache: it is not listed, and prune() removes it."""
    cache = TableCache(tmp_path)
    cache.put(base_tables(), BACKEND)
    (path,) = tmp_path.glob("*.npz")
    stray = tmp_path / f"{'f' * 64}.npz"
    stray.write_bytes(path.read_bytes())
    assert cache.keys() == (path.stem,)
    assert cache.prune() == (stray.name,)
    assert path.exists()


def test_item8_prune_removes_old_and_unreadable_entries_and_reports_them(
    tmp_path: Path,
) -> None:
    """WP-1.4h item 8: prune() removes entries of other format versions and unreadable files,
    keeps the current ones, and returns the names it removed; a second call removes nothing."""
    cache = TableCache(tmp_path)
    old = make_old_entry(cache, "a" * 64, "orss.atmosphere.cache.v2")
    garbage = tmp_path / f"{'c' * 64}.npz"
    garbage.write_bytes(b"this is not a zip archive")
    empty = tmp_path / f"{'d' * 64}.npz"
    empty.write_bytes(b"")
    other = tmp_path / "notes.txt"  # not an entry: never touched
    other.write_text("keep me")
    cache.put(base_tables(), BACKEND)
    current = next(
        p for p in tmp_path.glob("*.npz") if p.stem not in {"a" * 64, "c" * 64, "d" * 64}
    )
    removed = cache.prune()
    assert removed == tuple(sorted([old.name, garbage.name, empty.name]))
    assert not old.exists()
    assert not garbage.exists()
    assert not empty.exists()
    assert current.exists()
    assert other.exists()
    assert cache.get(BACKEND, STATE, GEOMETRY, GRID) == base_tables()
    assert cache.prune() == ()


def test_item8_prune_keeps_an_entry_with_an_unregistered_basis_and_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.4h item 8: prune() only removes what can never be a hit: it keeps a current-format
    entry that merely needs a basis this process has not registered, and symbolic links."""
    cache = TableCache(tmp_path)
    cache.put(base_tables(), BACKEND)
    (path,) = tmp_path.glob("*.npz")
    rewrite_metadata(path, lambda m: m.update(sky_bases=[{"name": "elsewhere", "spec": {}}]))
    link = tmp_path / f"{'e' * 64}.npz"
    link.symlink_to(tmp_path / "nowhere")
    assert cache.prune() == ()
    assert path.exists()
    assert link.is_symlink()
    cache.clear()  # clear removes every entry file of any version, symlinks unlinked
    assert not path.exists()
    assert not link.is_symlink()


def test_item8_prune_on_a_missing_directory_is_empty(tmp_path: Path) -> None:
    """WP-1.4h item 8: a cache directory that was deleted is an empty cache."""
    import shutil

    cache = TableCache(tmp_path / "gone")
    shutil.rmtree(tmp_path / "gone")
    assert cache.prune() == ()
    assert cache.keys() == ()


# ----------------------------------------------------------------------------- item 9


def test_item9_fork_and_shared_qualified_names_are_documented() -> None:
    """WP-1.4h item 9: the cache documentation (module docstring and the physics document)
    says that forking while another thread holds a key lock can deadlock the child (use
    spawn), and that classes with the same qualified name in ``__main__`` or locally share
    entries, so a script's backend must change its version when its output changes."""
    import orss.atmosphere.cache as cache_module

    for text in (cache_module.__doc__, PHYSICS_DOC):
        flat = " ".join((text or "").split())
        assert "fork" in flat
        assert "deadlock" in flat
        assert "spawn" in flat
        assert "__main__" in flat
        assert "same qualified name" in flat
        assert "version" in flat


# ----------------------------------------------------------------------------- item 10


@pytest.mark.parametrize("bad", [True, False, 1.0, np.int64(1) * 1.0, "1", None])
def test_item10_metadata_version_must_be_an_integer(bad: Any) -> None:
    """WP-1.4h item 10: ``True`` and ``1.0`` used to equal 1 and were accepted."""
    t = base_tables()
    meta = t.to_metadata()
    meta["metadata_version"] = bad
    with pytest.raises(TableValueError, match="metadata_version"):
        AtmosphereTables.from_arrays_and_metadata(t.to_arrays(), meta, t.grid)
    meta["metadata_version"] = 1
    assert AtmosphereTables.from_arrays_and_metadata(t.to_arrays(), meta, t.grid) == t


def test_item10_a_source_starting_exactly_at_the_first_bin_edge_is_accepted() -> None:
    """WP-1.4h item 10: the coverage test is inclusive: a tabulated source whose first sample
    is exactly the first bin edge, and whose last is exactly the last edge, covers the grid."""
    grid = SpectralGrid.regular(400.0, 410.0, 1.0)  # edges 399.5 ... 410.5
    wl = np.arange(399.5, 410.5 + 1e-9, 0.5)
    assert wl[0] == 399.5
    assert wl[-1] == 410.5
    source = solar_irradiance_from_arrays(wl, 2.0 + 0.01 * wl, label="edge")
    assert source.on_grid(grid).values == pytest.approx(
        2.0 + 0.01 * grid.wavelength_nm, rel=1e-12, abs=0
    )
    just_short = solar_irradiance_from_arrays(
        wl[1:], 2.0 + 0.01 * wl[1:], label="short"
    )  # starts at 400.0 > 399.5
    with pytest.raises(InvalidSolarSpectrumError):
        just_short.on_grid(grid)
    ends_short = solar_irradiance_from_arrays(wl[:-1], np.ones(wl.size - 1), label="short-end")
    with pytest.raises(InvalidSolarSpectrumError):
        ends_short.on_grid(grid)


def test_item10_pickle_round_trip_keeps_a_label_with_surrounding_spaces_and_the_digest() -> None:
    """WP-1.4h item 10: the constructor route must not strip or alter the label."""
    original = solar_irradiance_from_arrays(
        [300.0, 400.0, 500.0], [1.0, 2.0, 3.0], label="  Kurucz 1995, padded  "
    )
    restored = pickle.loads(pickle.dumps(original))  # noqa: S301
    assert restored.label == "  Kurucz 1995, padded  "
    assert restored.digest() == original.digest()
    analytic_original = dataclasses.replace(SOLAR, label=" padded ")
    analytic_restored = pickle.loads(pickle.dumps(analytic_original))  # noqa: S301
    assert analytic_restored.label == " padded "
    assert analytic_restored.digest() == analytic_original.digest()
    t = tables_with(solar_label=" padded label ")
    assert pickle.loads(pickle.dumps(t)).solar_label == " padded label "  # noqa: S301


def test_item10_a_non_storage_error_from_put_propagates_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WP-1.4h item 10: only storage failures become a CacheStoreWarning. A ValueError raised
    while storing (here, by the entry encoder) propagates from get_or_compute and no warning
    is issued in its place."""
    cache = TableCache(tmp_path)

    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise ValueError("not a storage failure")

    import orss.atmosphere.cache as cache_module

    monkeypatch.setattr(cache_module, "_entry_arrays", broken)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="not a storage failure"):
            cache.get_or_compute(BACKEND, STATE, GEOMETRY, GRID)


def test_item10_datetime64_arrays_name_datetime64_in_the_error() -> None:
    """WP-1.4h item 10: an array of dates is refused and the message says datetime64."""
    days = np.array(["2020-01-01"] * GRID.size, dtype="datetime64[D]")
    with pytest.raises(TableValueError, match="datetime64"):
        tables_with(solar_irradiance_toa_w_m2_nm=days)
    delta = np.array([1] * GRID.size, dtype="timedelta64[s]")
    with pytest.raises(TableValueError, match="timedelta64"):
        tables_with(solar_irradiance_toa_w_m2_nm=delta)


def test_item10_the_albedo_interpolation_path_is_taken_on_a_long_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WP-1.4h item 10: with 2000 distinct wavelengths the albedo integrals are evaluated at a
    few Chebyshev nodes, not at every wavelength: the quadrature routine sees far fewer optical
    depths than wavelengths, and the result matches direct evaluation to 1e-8 relative."""
    grid = SpectralGrid.regular(400.0, 2398.0, 1.0)
    layer = layer_optics(grid.wavelength_nm, STATE)
    assert np.unique(layer.optical_depth).size == grid.size
    seen: list[int] = []
    real = analytic._albedo_integrals

    def counting(tau: FloatArray, quadrature: Any) -> Any:
        seen.append(int(tau.size))
        return real(tau, quadrature)

    monkeypatch.setattr(analytic, "_albedo_integrals", counting)
    fast = spherical_albedo(layer)
    assert 0 < sum(seen) < grid.size // 4
    seen.clear()
    exact = spherical_albedo(layer, interpolation_nodes=None)
    assert sum(seen) == grid.size
    assert fast == pytest.approx(exact, rel=1e-8, abs=0)
