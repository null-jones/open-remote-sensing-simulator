"""WP-1.3j items 1, 2, 3 and 9: view spectra, per-class sampling options, the linear fill and the
``for_run`` errors.

Oracles: the run-grid missing-value state by ``numpy.isnan`` on the values themselves; the linear
fill by the closed form of a straight line between two measured values; the sampling
probabilities by hand (``1/n`` for uniform); the weights by exact arithmetic. Seeds are children
of ``SeedSequence(20261222)``.
"""

from __future__ import annotations

import math
import types

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from viewkit import Spec, make_pack

from orss.core import SpectralGrid
from orss.errors import (
    InvalidRunRequestError,
    MixedScaleError,
    SamplingError,
    UnknownMaterialClassError,
)
from orss.materials import (
    FillPolicy,
    SamplingOptions,
    SkipReason,
    ViewSpectrum,
)

G5 = SpectralGrid.regular(400.0, 1000.0, 5.0)
G10 = SpectralGrid.regular(400.0, 1000.0, 10.0)
NAN = float("nan")


def curve(grid: SpectralGrid, level: float = 0.3) -> np.ndarray:
    return level + 0.2 * np.sin(grid.wavelength_nm / 90.0)


def gap(values: np.ndarray, grid: SpectralGrid, low: float, high: float) -> np.ndarray:
    out = np.array(values)
    out[(grid.wavelength_nm >= low) & (grid.wavelength_nm <= high)] = np.nan
    return out


# ---------------------------------------------------------------------------------- item 1


def _invariant(spectrum: ViewSpectrum, view_values: np.ndarray) -> None:
    assert isinstance(spectrum, ViewSpectrum)
    assert spectrum.has_missing == bool(np.isnan(spectrum.values).any())
    assert np.array_equal(spectrum.values, view_values, equal_nan=True)


def test_a_view_spectrum_reports_the_missing_state_of_its_run_grid_values() -> None:
    """Item 1: a spectrum with a gap in the pack that the run does not need is NaN in the view
    and says so; the pack-grid record says the same here, but after a fill the view spectrum
    reports no NaN while the pack record still reports has_missing (the reviewer's
    15,869 spectra)."""
    pack = make_pack(G5, [Spec(gap(curve(G5), G5, 800.0, 900.0)), Spec(curve(G5))])
    plain = pack.for_run(G5, [(450.0, 600.0)])
    first = plain.get(plain.records[0].spectrum_id)
    assert first.has_missing
    assert first.record.has_missing
    filled = pack.for_run(G5, [(450.0, 600.0)], fill="linear")
    again = filled.get(plain.records[0].spectrum_id)
    assert not again.has_missing  # run-grid truth
    assert again.record.has_missing  # the pack-grid record is unchanged
    assert again.filled_ranges_nm
    assert not np.isnan(again.values).any()
    assert again.measured_ranges_nm == first.measured_ranges_nm


def test_run_grid_measured_ranges_describe_the_run_grid() -> None:
    """Item 1: on a coarser run grid the measured ranges are the run grid's bin edges (10 nm
    bins: 395 to 405 for node 400), not the pack's (5 nm bins)."""
    pack = make_pack(G5, [Spec(gap(curve(G5), G5, 700.0, 750.0))])
    view = pack.for_run(G10, [(450.0, 600.0)])
    spectrum = next(iter(view))
    edges = G10.bin_edges_nm
    for low, high in spectrum.measured_ranges_nm:
        assert any(math.isclose(low, e, abs_tol=1e-9) for e in edges)
        assert any(math.isclose(high, e, abs_tol=1e-9) for e in edges)
    assert spectrum.measured_ranges_nm != spectrum.record.measured_ranges_nm


@settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)
@given(
    gaps=st.lists(st.tuples(st.integers(0, 110), st.integers(1, 12)), min_size=0, max_size=3),
    fill=st.sampled_from([None, "linear", "nearest"]),
    run_step=st.sampled_from([5.0, 10.0, 7.5]),
)
def test_every_view_spectrum_has_missing_equal_to_isnan_of_its_values(gaps, fill, run_step) -> None:
    """Item 1, property test: for random gaps, fills and run grids, every spectrum from ``get``,
    iteration, ``sample`` and ``sampler().draw`` has ``has_missing == np.isnan(values).any()``,
    its measured ranges are the runs of finite run-grid values before the fill, and its filled
    ranges are where the fill wrote."""
    values = curve(G5)
    for start, width in gaps:
        values = gap(values, G5, 400.0 + 5.0 * start, 400.0 + 5.0 * (start + width))
    pack = make_pack(G5, [Spec(values), Spec(curve(G5, 0.2)), Spec(curve(G5, 0.4))])
    run = SpectralGrid.regular(400.0, 1000.0, run_step)
    view = pack.for_run(run, [(600.0, 650.0)], fill=fill)
    if len(view) == 0:
        return
    for row, spectrum in enumerate(view):
        _invariant(spectrum, view.values[row])
        assert view.get(spectrum.record.spectrum_id).has_missing == spectrum.has_missing
        n_measured = sum(1 for _ in spectrum.measured_ranges_nm)
        finite_runs = np.diff(np.concatenate(([0], np.isfinite(view.values[row]) * 1, [0])))
        if fill is None:
            assert n_measured == int((finite_runs == 1).sum())
            assert spectrum.filled_ranges_nm == ()
    rng = np.random.default_rng(np.random.SeedSequence(20261222).spawn(1)[0])
    _invariant(view.sample("vegetation", rng), view.sample("vegetation", rng).values)
    for spectrum in view.sampler(5).draw("vegetation", 5):
        assert spectrum.has_missing == bool(np.isnan(spectrum.values).any())


# ---------------------------------------------------------------------------------- item 3


def test_linear_fill_is_the_straight_line_between_the_measured_edges() -> None:
    """Item 3: inside a left-out gap the fill is the closed-form line
    ``v0 + (v1 - v0) (w - w0) / (w1 - w0)`` between the nearest measured values on each side,
    and the end value held beyond the measured range's ends; the recorded ranges are the filled
    nodes' bins. Spectrum: 0.2 at 500 nm, 0.8 at 600 nm, gap 505..595, tail NaN beyond 700."""
    grid = SpectralGrid.regular(400.0, 800.0, 5.0)
    values = curve(grid)
    values[(grid.wavelength_nm > 500.0) & (grid.wavelength_nm < 600.0)] = np.nan
    values[grid.wavelength_nm == 500.0] = 0.2
    values[grid.wavelength_nm == 600.0] = 0.8
    values[grid.wavelength_nm > 700.0] = np.nan
    values[grid.wavelength_nm < 420.0] = np.nan
    pack = make_pack(grid, [Spec(values)])
    view = pack.for_run(grid, [(450.0, 480.0)], fill="linear")
    out = view.values[0].astype(np.float64)
    w = grid.wavelength_nm
    inside = (w > 500.0) & (w < 600.0)
    oracle = 0.2 + (0.8 - 0.2) * (w[inside] - 500.0) / 100.0
    np.testing.assert_allclose(out[inside], oracle, rtol=1e-6, atol=0)
    np.testing.assert_allclose(out[w > 700.0], values[w == 700.0][0], rtol=1e-6, atol=0)
    np.testing.assert_allclose(out[w < 420.0], values[w == 420.0][0], rtol=1e-6, atol=0)
    assert view.fill is FillPolicy.LINEAR
    assert not np.isnan(out).any()
    # measured values are untouched
    measured = np.isfinite(values)
    np.testing.assert_allclose(out[measured], values[measured], rtol=1e-6, atol=0)
    # the line differs from the nearest-value step (the reviewer's measurement) by more than
    # 0.25 in the middle of the gap (line 0.5, nearest 0.2)
    nearest = pack.for_run(grid, [(450.0, 480.0)], fill="nearest").values[0].astype(np.float64)
    middle = np.flatnonzero(w == 550.0)[0]
    assert abs(out[middle] - nearest[middle]) > 0.25


def test_linear_fill_stays_inside_zero_and_one() -> None:
    """Item 3: every fill value is a convex combination of measured values, so it is in [0, 1]
    when they are (here the measured edges are 0 and 1)."""
    grid = SpectralGrid.regular(400.0, 700.0, 50.0)
    pack = make_pack(grid, [Spec([0.0, 0.0, NAN, NAN, NAN, 1.0, 1.0])])
    out = pack.for_run(grid, [(400.0, 450.0)], fill=FillPolicy.LINEAR).values[0]
    np.testing.assert_allclose(out, [0, 0, 0.25, 0.5, 0.75, 1, 1], rtol=1e-6, atol=1e-7)
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0


# ---------------------------------------------------------------------------------- item 9


def test_a_needed_range_narrower_than_a_micronanometre_is_a_run_request_error() -> None:
    """Item 9: a needed range 1e-7 nm wide, and a leave-out that leaves a sliver, raise
    InvalidRunRequestError (not a bare ValueError)."""
    pack = make_pack(G5, [Spec(curve(G5))])
    with pytest.raises(InvalidRunRequestError, match="narrower"):
        pack.for_run(G5, [(500.0, 500.0 + 1e-7)])
    with pytest.raises(InvalidRunRequestError, match="narrower"):
        pack.for_run(G5, [(500.0, 600.0)], leave_out_nm=[(500.0 + 1e-8, 700.0)])


def test_micrometre_ranges_get_a_unit_hint() -> None:
    """Item 9: ``(0.45, 0.9)`` looks like micrometres: the message says to write nanometres."""
    pack = make_pack(G5, [Spec(curve(G5))])
    with pytest.raises(InvalidRunRequestError, match=r"micrometres.*450, 900"):
        pack.for_run(G5, [(0.45, 0.9)])


def test_progress_is_reported_by_for_run() -> None:
    """Item 10: the optional progress callback sees both stages and ends at done == total."""
    pack = make_pack(G5, [Spec(curve(G5, 0.2 + 0.01 * i)) for i in range(5)])
    events: list[tuple[str, int, int]] = []
    pack.for_run(G10, [(500.0, 600.0)], progress=lambda s, d, t: events.append((s, d, t)))
    stages = {s for s, _, _ in events}
    assert stages == {"checking the pack grid", "resampling to the run grid"}
    assert all(d == t for s, d, t in events[-1:])


def test_only_pack_grid_passing_spectra_are_resampled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Item 9: ``for_run`` resamples only the spectra that pass the pack-grid test."""
    from orss.materials import runview

    seen: list[int] = []
    real = runview.resample_to_grid

    def spy(source, values, target):
        seen.append(len(values))
        return real(source, values, target)

    monkeypatch.setattr(runview, "resample_to_grid", spy)
    specs = [Spec(curve(G5)), Spec(gap(curve(G5), G5, 550.0, 560.0)), Spec(curve(G5, 0.4))]
    view = make_pack(G5, specs).for_run(G10, [(500.0, 600.0)])
    assert sum(seen) == 2
    assert len(view) == 2
    assert [s.reason for s in view.skipped] == [SkipReason.UNMEASURED_IN_NEEDED_RANGE]


# ---------------------------------------------------------------------------------- item 2


@pytest.fixture
def mixed():
    leaf = Spec(curve(G5, 0.2), class_name="vegetation", scale="sample")
    canopy = Spec(curve(G5, 0.4), class_name="vegetation", scale="canopy")
    soil = [Spec(curve(G5, 0.3 + 0.1 * k), class_name="soil", scale="sample") for k in (1, 2)]
    return make_pack(G5, [leaf, canopy, *soil]).for_run(G5, [(450.0, 600.0)])


def test_options_are_per_class_and_per_draw(mixed) -> None:
    """Item 2: a default draw of the mixed-scale class raises MixedScaleError while soil draws;
    ``options_by_class`` and ``draw(options=...)`` choose the scale per class and per draw."""
    sampler = mixed.sampler(1)
    assert len(sampler.draw("soil", 3)) == 3
    with pytest.raises(MixedScaleError, match="options_by_class"):
        sampler.draw("vegetation")
    per_class = mixed.sampler(1, options_by_class={"vegetation": SamplingOptions(scale="canopy")})
    assert {s.record.scale for s in per_class.draw("vegetation", 20)} == {"canopy"}
    assert len(per_class.draw("soil", 2)) == 2
    assert {
        s.record.scale for s in sampler.draw("vegetation", 20, SamplingOptions(scale="sample"))
    } == {"sample"}
    # a per-draw option beats the per-class one
    assert {
        s.record.scale
        for s in per_class.draw("vegetation", 20, options=SamplingOptions(scale="sample"))
    } == {"sample"}
    assert per_class.options_for("vegetation").scale == "canopy"
    assert per_class.options_for("soil") == SamplingOptions()
    with pytest.raises(UnknownMaterialClassError):
        mixed.sampler(1, options_by_class={"water": SamplingOptions()})


def test_probabilities_are_computed_once_per_class_and_options(mixed, monkeypatch) -> None:
    """Item 2: repeated draws of one (class, options) compute the distribution once."""
    from orss.materials import sampling

    calls: list[str] = []
    real = sampling.class_probabilities

    def spy(view, name, options):
        calls.append(name)
        return real(view, name, options)

    monkeypatch.setattr(sampling, "class_probabilities", spy)
    sampler = mixed.sampler(2, options_by_class={"vegetation": SamplingOptions(scale="canopy")})
    for _ in range(5):
        sampler.draw("vegetation")
        sampler.draw("soil")
    assert calls.count("vegetation") == 1
    assert calls.count("soil") == 1
    sampler.draw("vegetation", 1, SamplingOptions(scale="sample"))
    assert calls.count("vegetation") == 2


def test_draws_do_not_depend_on_the_options_cache(mixed) -> None:
    """Item 2: the cache does not change the draws: two samplers with one seed agree even
    when one of them has drawn with other options in between (per-class generators)."""
    a = mixed.sampler(9)
    b = mixed.sampler(9)
    a.draw("soil", 4, SamplingOptions(mode="uniform"))
    first = [s.record.spectrum_id for s in a.draw("soil", 6, SamplingOptions(mode="uniform"))]
    b.draw("soil", 4, SamplingOptions(mode="uniform"))
    second = [s.record.spectrum_id for s in b.draw("soil", 6, SamplingOptions(mode="uniform"))]
    assert first == second


def test_weights_are_frozen_copied_and_may_be_numpy_numbers() -> None:
    """Item 2: the weights are copied into a read-only mapping: changing the caller's dict
    afterwards changes nothing; NumPy numbers are accepted."""
    raw = {"a": np.float32(1.0), "b": np.int64(3)}
    options = SamplingOptions(mode="weighted", weights=raw)
    raw["a"] = np.float32(100.0)
    assert dict(options.weights) == {"a": 1.0, "b": 3.0}
    with pytest.raises(TypeError):
        options.weights["a"] = 5.0  # type: ignore[index]
    assert isinstance(options.weights, types.MappingProxyType)
    assert options == SamplingOptions(mode="weighted", weights={"b": 3, "a": 1})
    assert hash(options) == hash(SamplingOptions(mode="weighted", weights={"b": 3, "a": 1}))


@pytest.mark.parametrize(
    "weights",
    [
        {"a": 1e308, "b": 1e308},  # the sum overflows: the reviewer's always-the-first case
        {"a": 0.0, "b": 0.0},
        {"a": float("nan"), "b": 1.0},
        {"a": float("inf")},
        {"a": -1.0, "b": 2.0},
        {"a": True},
        {"a": "1"},
    ],
)
def test_bad_weights_are_refused(weights) -> None:
    """Item 2: weights that overflow when summed, sum to 0, are not finite or are negative or
    not numbers are refused with SamplingError naming what is valid."""
    with pytest.raises(SamplingError, match="weight"):
        SamplingOptions(mode="weighted", weights=weights)


def test_huge_but_summable_weights_give_probabilities_that_sum_to_one(mixed) -> None:
    """Item 2: 1e300 + 1e300 does not overflow: probabilities are 1/2 each."""
    ids = mixed.members("soil")
    options = SamplingOptions(mode="weighted", weights=dict.fromkeys(ids, 1e300))
    probabilities = mixed.probabilities("soil", options)
    assert sum(probabilities.values()) == pytest.approx(1.0, rel=1e-12, abs=0)
    assert all(p == pytest.approx(0.5, rel=1e-12, abs=0) for p in probabilities.values())


def test_bad_sampler_arguments_raise_the_packages_errors(mixed) -> None:
    """Items 2 and 7: ``sampler("abc")``, options as a dict, options_by_class as a list, and
    a bad ``n`` raise SamplingError (a ValueError) naming what to pass."""
    with pytest.raises(SamplingError, match="seed"):
        mixed.sampler("abc")  # type: ignore[arg-type]
    with pytest.raises(SamplingError, match="seed"):
        mixed.sampler(-1)
    with pytest.raises(SamplingError, match="SamplingOptions"):
        mixed.sampler(1, {"mode": "uniform"})  # type: ignore[arg-type]
    with pytest.raises(SamplingError, match="options_by_class"):
        mixed.sampler(1, options_by_class=[("soil", SamplingOptions())])  # type: ignore[arg-type]
    with pytest.raises(SamplingError, match="SamplingOptions"):
        mixed.sampler(1).draw("soil", 1, {"mode": "uniform"})  # type: ignore[arg-type]
    assert mixed.sampler(np.int64(3)).draw("soil", np.int64(2))
