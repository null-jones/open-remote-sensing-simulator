"""WP-1.3h item 2: the per-run view of a pack (``MaterialPack.for_run``).

Oracles written out in the tests, not taken from the implementation: the needed ranges of a
``BandSet`` from the Gaussian truncation ``c +- k sigma`` with ``sigma = FWHM / (2 sqrt(2 ln 2))``;
the resampled values from the trapezoid mean of a piecewise-linear function on a 5 nm grid,
``(v[k-1] + 2 v[k] + v[k+1]) / 4`` over a 10 nm bin, and ``numpy.interp`` where the bin holds
fewer than two source samples; the nearest-value fill by hand; the guarantee by a property test
over random packs with an independent definition of "needed grid point".
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from viewkit import Spec, make_pack

from orss.core import BandSet, GaussianResponse, SpectralGrid
from orss.errors import (
    InvalidRunRequestError,
    UnknownMaterialClassError,
    UnknownSpectrumError,
)
from orss.materials import (
    OPAQUE_WATER_VAPOUR_NM,
    FillPolicy,
    RunView,
    opaque_water_vapour_ranges_nm,
)

#: Pack grid of most tests: 400 to 1000 nm at 5 nm (121 nodes); bin edges are the midpoints.
G5 = SpectralGrid.regular(400.0, 1000.0, 5.0)
#: A coarser run grid: 10 nm, whose nodes are every second node of G5.
G10 = SpectralGrid.regular(400.0, 1000.0, 10.0)


def smooth(grid: SpectralGrid, level: float = 0.3) -> np.ndarray:
    """A spectrum in [0.1, 0.5] that is not constant."""
    return level + 0.2 * np.sin(grid.wavelength_nm / 90.0)


def with_nan(values: np.ndarray, grid: SpectralGrid, low: float, high: float) -> np.ndarray:
    """``values`` with NaN at the nodes with ``low <= wavelength <= high``."""
    out = np.array(values)
    out[(grid.wavelength_nm >= low) & (grid.wavelength_nm <= high)] = np.nan
    return out


# ---------------------------------------------------------------------------- needed ranges


def test_needed_ranges_of_a_bandset_are_its_supports_not_its_fwhm() -> None:
    """WP-1.3h item 2: the needed range of each band of a BandSet is its response's support
    (a Gaussian truncated at 6 sigma: ``c +- 6 FWHM / (2 sqrt(2 ln 2))``), merged where they
    overlap. A spectrum missing only between the FWHM edge (c +- 10 nm) and the support edge
    (c +- 50.9 nm) is skipped: taking the FWHM as the band's extent would wrongly keep it."""
    fine = SpectralGrid.regular(400.0, 1000.0, 1.0)
    bands = BandSet([GaussianResponse(600.0, 20.0), GaussianResponse(850.0, 40.0)], fine)
    half = [6.0 * f / (2.0 * math.sqrt(2.0 * math.log(2.0))) for f in (20.0, 40.0)]
    expected = [(600.0 - half[0], 600.0 + half[0]), (850.0 - half[1], 850.0 + half[1])]
    assert half[0] == pytest.approx(50.96, abs=0.01)
    good = smooth(G5)
    in_wing = with_nan(smooth(G5), G5, 640.0, 650.0)  # 40 to 50 nm from 600: in the wing only
    in_core = with_nan(smooth(G5), G5, 595.0, 605.0)
    outside = with_nan(smooth(G5), G5, 700.0, 740.0)  # between the two supports
    pack = make_pack(G5, [Spec(good), Spec(in_wing), Spec(in_core), Spec(outside)])
    view = pack.for_run(G5, bands)
    assert len(view.requested_ranges_nm) == 2
    for got, want in zip(view.requested_ranges_nm, expected, strict=True):
        assert got == pytest.approx(want, rel=1e-9, abs=0)
    assert view.requested_ranges_nm == view.needed_ranges_nm  # nothing left out
    assert view.members("vegetation") == ("c1:s0000", "c1:s0003")
    skipped = {s.spectrum_id: s for s in view.skipped}
    assert set(skipped) == {"c1:s0001", "c1:s0002"}
    # The wing-only spectrum fails the first band's range and not the second's.
    assert len(skipped["c1:s0001"].ranges_nm) == 1
    assert skipped["c1:s0001"].ranges_nm[0] == pytest.approx(expected[0], rel=1e-9, abs=0)


def test_needed_ranges_given_as_a_list_are_merged() -> None:
    """WP-1.3h item 2: explicit ranges are sorted and merged where they overlap or touch."""
    pack = make_pack(G5, [Spec(smooth(G5))])
    view = pack.for_run(G5, [(700.0, 800.0), (450.0, 600.0), (590.0, 650.0), (800.0, 820.0)])
    assert view.requested_ranges_nm == ((450.0, 650.0), (700.0, 820.0))


# ---------------------------------------------------------------------- which spectra are kept


def test_a_spectrum_missing_inside_a_needed_range_is_skipped_and_counted() -> None:
    """WP-1.3h item 2: a spectrum measured everywhere except inside a band's range is excluded
    and counted per class with the reason and the range; one missing outside is kept."""
    pack = make_pack(
        G5,
        [
            Spec(smooth(G5)),
            Spec(with_nan(smooth(G5), G5, 640.0, 660.0), class_name="vegetation"),
            Spec(with_nan(smooth(G5), G5, 640.0, 660.0), class_name="soil"),
            Spec(with_nan(smooth(G5), G5, 900.0, 960.0), class_name="soil"),
        ],
    )
    view = pack.for_run(G5, [(500.0, 700.0)])
    assert view.members("vegetation") == ("c1:s0000",)
    assert view.members("soil") == ("c1:s0003",)
    assert view.skipped_by_class == {
        "soil": {"unmeasured_in_needed_range": 1},
        "vegetation": {"unmeasured_in_needed_range": 1},
    }
    assert {s.spectrum_id: s.ranges_nm for s in view.skipped} == {
        "c1:s0001": ((500.0, 700.0),),
        "c1:s0002": ((500.0, 700.0),),
    }


def test_a_spectrum_missing_only_in_a_left_out_range_is_kept() -> None:
    """WP-1.3h item 2: leaving out an opaque range removes it from the need: a spectrum
    missing only there is kept, one missing at the edge of the need (a node whose bin overlaps
    the needed part) is not. Needed 450 to 950 minus 600 to 700: the needed parts are
    450 to 600 and 700 to 950; node 605's bin (602.5 to 607.5) and node 695's are outside both."""
    inside = with_nan(smooth(G5), G5, 605.0, 695.0)
    at_edge = with_nan(smooth(G5), G5, 605.0, 700.0)  # node 700's bin overlaps 700 to 950
    pack = make_pack(G5, [Spec(inside), Spec(at_edge), Spec(smooth(G5))])
    view = pack.for_run(G5, [(450.0, 950.0)], leave_out_nm=[(600.0, 700.0)])
    assert view.needed_ranges_nm == ((450.0, 600.0), (700.0, 950.0))
    assert view.left_out_ranges_nm == ((600.0, 700.0),)
    assert view.members("vegetation") == ("c1:s0000", "c1:s0002")
    assert [s.spectrum_id for s in view.skipped] == ["c1:s0001"]
    # Without leaving it out neither partly measured spectrum is usable.
    strict = pack.for_run(G5, [(450.0, 950.0)])
    assert strict.members("vegetation") == ("c1:s0002",)


def test_the_standard_opaque_ranges_are_the_two_water_vapour_bands() -> None:
    """WP-1.3h item 2: the documented helper gives 1340-1460 nm and 1790-1960 nm."""
    assert opaque_water_vapour_ranges_nm() == ((1340.0, 1460.0), (1790.0, 1960.0))
    assert opaque_water_vapour_ranges_nm() == OPAQUE_WATER_VAPOUR_NM
    wide = SpectralGrid.regular(400.0, 2500.0, 5.0)
    values = with_nan(smooth(wide), wide, 1345.0, 1455.0)
    values = with_nan(values, wide, 1795.0, 1955.0)
    pack = make_pack(wide, [Spec(values), Spec(smooth(wide))])
    needed = [(1200.0, 2100.0)]
    assert pack.for_run(wide, needed).members("vegetation") == ("c1:s0001",)
    view = pack.for_run(wide, needed, leave_out_nm=opaque_water_vapour_ranges_nm())
    assert view.members("vegetation") == ("c1:s0000", "c1:s0001")
    assert view.needed_ranges_nm == ((1200.0, 1340.0), (1460.0, 1790.0), (1960.0, 2100.0))


# ------------------------------------------------------------------------------- the values


def test_on_the_pack_grid_the_values_are_identical() -> None:
    """WP-1.3h item 2: with the run grid equal to the pack grid the view's values are the
    pack's, bit for bit, NaN included."""
    rng = np.random.default_rng(np.random.SeedSequence(20261221))
    values = rng.uniform(0.05, 0.95, size=(4, G5.size))
    values[1] = with_nan(values[1], G5, 900.0, 1000.0)
    pack = make_pack(G5, [Spec(v) for v in values])
    view = pack.for_run(G5, [(450.0, 800.0)])
    assert view.same_grid
    assert len(view) == 4
    assert np.array_equal(view.values.view(np.uint32), pack.values.view(np.uint32))
    assert view.has_missing_outside_needed
    assert not view.is_finite_everywhere
    assert view.pack_sha256 == pack.content_sha256


def test_resampled_values_follow_the_per_point_rule_against_a_hand_calculation() -> None:
    """WP-1.3h item 2: on a coarser run grid the values are the package's per-point rule. Oracle
    for a 10 nm run grid over a 5 nm pack: a node away from the ends has a bin of 10 nm holding
    three pack samples, so its value is the trapezoid mean of the piecewise-linear function,
    ``(v[k-1] + 2 v[k] + v[k+1]) / 4`` (not the point value ``v[k]``); the two end nodes have
    no full bin inside the data and take their point values. Random values from a SeedSequence."""
    rng = np.random.default_rng(np.random.SeedSequence(20261222))
    v = rng.uniform(0.05, 0.95, size=G5.size)
    pack = make_pack(G5, [Spec(v)])
    view = pack.for_run(G10, [(400.0, 1000.0)])
    assert not view.same_grid
    run = view.values[0].astype(np.float64)
    k = np.arange(0, G5.size, 2)  # the pack nodes that are run nodes
    assert k.size == G10.size
    expected = np.empty(G10.size)
    expected[1:-1] = (v[k[1:-1] - 1] + 2.0 * v[k[1:-1]] + v[k[1:-1] + 1]) / 4.0
    expected[0], expected[-1] = v[0], v[-1]
    np.testing.assert_allclose(run, expected, rtol=1e-6, atol=0)  # float32 storage
    assert not np.allclose(run[1:-1], v[k[1:-1]], rtol=1e-3, atol=0)  # a point value would differ


def test_a_run_grid_coarser_than_the_pack_takes_interpolated_point_values() -> None:
    """WP-1.3h item 2: where the run bin holds fewer than two pack samples (a 10 nm run grid
    on a 50 nm pack) the value is the linear interpolation at the run wavelength
    (``numpy.interp``)."""
    coarse = SpectralGrid.regular(400.0, 1000.0, 50.0)
    rng = np.random.default_rng(np.random.SeedSequence(20261223))
    v = rng.uniform(0.05, 0.95, size=coarse.size)
    pack = make_pack(coarse, [Spec(v)])
    view = pack.for_run(G10, [(400.0, 1000.0)])
    expected = np.interp(G10.wavelength_nm, coarse.wavelength_nm, v)
    np.testing.assert_allclose(view.values[0], expected, rtol=1e-6, atol=0)


def test_values_stay_in_zero_to_one_at_the_extremes() -> None:
    """WP-1.3h item 2: a spectrum that is exactly 0 or exactly 1 everywhere stays in [0, 1]
    after resampling (bin means from cumulative sums can differ from 1 by rounding; the view
    clips that rounding)."""
    ones = np.ones(G5.size)
    zeros = np.zeros(G5.size)
    mixed = np.where(np.arange(G5.size) % 2 == 0, 1.0, 0.0)  # sharp edges at every node
    pack = make_pack(G5, [Spec(ones), Spec(zeros), Spec(mixed)])
    for run in (
        G10,
        SpectralGrid.regular(400.0, 1000.0, 2.5),
        SpectralGrid.regular(400.0, 1000.0, 20.0),
    ):
        view = pack.for_run(run, [(450.0, 950.0)])
        assert len(view) == 3
        assert float(view.values.min()) >= 0.0
        assert float(view.values.max()) <= 1.0
    view = pack.for_run(G10, [(450.0, 950.0)])
    assert np.array_equal(view.values[0, 5:-5], np.ones(G10.size - 10, dtype=np.float32))
    assert np.array_equal(view.values[1, 5:-5], np.zeros(G10.size - 10, dtype=np.float32))


def test_rounding_excess_from_resampling_is_clipped_to_zero_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WP-1.3h item 2: a resampled value that exceeds 1 (or falls below 0) by floating-point
    rounding, 1e-12 here, is clipped, so the view's values are in [0, 1] exactly. The package's
    resampler is replaced by one that returns 1 + 1e-12 and -1e-12 (the size of a cumulative-sum
    rounding error, below the 1e-9 the view tolerates)."""
    pack = make_pack(G5, [Spec(np.full(G5.size, 0.5))])

    def rounded(grid: SpectralGrid, values: np.ndarray, run: SpectralGrid):
        out = np.full((values.shape[0], run.size), 1.0 + 1e-12)
        out[:, ::2] = -1e-12
        return out, np.zeros(out.shape, dtype=np.int8)

    monkeypatch.setattr("orss.materials.runview.resample_to_grid", rounded)
    view = pack.for_run(G10, [(450.0, 950.0)])
    assert float(view.values.max()) == 1.0
    assert float(view.values.min()) == 0.0


def test_resampling_that_loses_a_needed_node_skips_the_spectrum() -> None:
    """WP-1.3h item 2: a spectrum finite at every pack node of the needed range can still be
    unusable on the run grid. One NaN at 950 nm lies outside the pack bins of the needed range
    940 to 946 nm (node 945's bin is 942.5 to 947.5 nm), but the 10 nm run node at 950 nm has
    a bin (945 to 955) that overlaps it and, coinciding with the missing sample, is NaN by the
    per-point rule. It is kept on the pack grid and skipped on the run grid, with the range."""
    missing_950 = with_nan(smooth(G5), G5, 950.0, 950.0)
    pack = make_pack(G5, [Spec(missing_950), Spec(smooth(G5))])
    needed = [(940.0, 946.0)]
    assert pack.for_run(G5, needed).members("vegetation") == ("c1:s0000", "c1:s0001")
    coarse = pack.for_run(G10, needed)
    assert coarse.members("vegetation") == ("c1:s0001",)
    assert [(s.spectrum_id, s.ranges_nm) for s in coarse.skipped] == [
        ("c1:s0000", ((940.0, 946.0),))
    ]


# --------------------------------------------------------------------------------- the fill


def test_fill_nearest_holds_the_nearest_measured_value_and_records_it() -> None:
    """WP-1.3h item 2: without a fill, values outside the needed ranges stay NaN and the view
    says so; ``fill="nearest"`` replaces each by the nearest measured value of the same
    spectrum (the lower wavelength on a tie) and records every range it filled, from bin edge
    to bin edge. Worked by hand on a 50 nm grid of seven nodes (400 to 700 nm)."""
    grid = SpectralGrid.regular(400.0, 700.0, 50.0)
    nan = float("nan")
    a = [nan, 0.2, 0.3, nan, nan, 0.6, nan]
    b = [0.1, 0.2, 0.3, nan, 0.6, 0.7, 0.8]  # node 550 is 50 nm from 500 and from 600: a tie
    c = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]  # nothing to fill
    pack = make_pack(grid, [Spec(a), Spec(b), Spec(c)])
    needed = [(450.0, 500.0)]
    plain = pack.for_run(grid, needed)
    assert plain.has_missing_outside_needed
    assert plain.fill is None
    assert plain.filled_ranges_nm == ((), (), ())
    assert np.isnan(plain.values[0, 0])

    view = pack.for_run(grid, needed, fill="nearest")
    assert view.fill is FillPolicy.NEAREST
    assert view.is_finite_everywhere
    assert not view.has_missing_outside_needed
    np.testing.assert_allclose(
        view.values[0], [0.2, 0.2, 0.3, 0.3, 0.6, 0.6, 0.6], rtol=1e-6, atol=0
    )
    np.testing.assert_allclose(
        view.values[1], [0.1, 0.2, 0.3, 0.3, 0.6, 0.7, 0.8], rtol=1e-6, atol=0
    )
    np.testing.assert_allclose(view.values[2], c, rtol=1e-6, atol=0)
    # Bin edges of the grid: 400, 425, 475, 525, 575, 625, 675, 700.
    assert view.filled_ranges_nm[0] == ((400.0, 425.0), (525.0, 625.0), (675.0, 700.0))
    assert view.filled_ranges_nm[1] == ((525.0, 575.0),)
    assert view.filled_ranges_nm[2] == ()
    # What was measured before the fill is recorded too.
    assert view.measured_ranges_nm[0] == ((425.0, 525.0), (625.0, 675.0))
    # The needed range is untouched by the fill (it was finite already).
    assert np.array_equal(view.values[:, 1:3], plain.values[:, 1:3])
    assert FillPolicy("nearest") is FillPolicy.NEAREST


def test_fill_option_is_validated() -> None:
    """WP-1.3h item 2: an unknown fill name is refused with the valid names."""
    pack = make_pack(G5, [Spec(smooth(G5))])
    with pytest.raises(InvalidRunRequestError, match="nearest"):
        pack.for_run(G5, [(450.0, 500.0)], fill="linear")


# ------------------------------------------------------------------------------- composition


def test_composition_by_dataset_before_and_after_and_the_skipped_counts() -> None:
    """WP-1.3h item 2: each class's composition by dataset before (in the pack) and after (in
    the view), and the number skipped, by hand: vegetation has 3 spectra of dataset ``big``
    and 1 of ``small``; two of ``big`` are not measured at 700 nm."""
    good = smooth(G5)
    bad = with_nan(smooth(G5), G5, 695.0, 705.0)
    specs = [
        Spec(good, dataset="big"),
        Spec(bad, dataset="big"),
        Spec(bad, dataset="big"),
        Spec(good, dataset="small"),
        Spec(bad, class_name="soil", collection="c2"),
    ]
    view = make_pack(G5, specs).for_run(G5, [(650.0, 750.0)])
    assert view.composition == {
        "soil": {"pack": {"c2/(no dataset)": 1}, "view": {}, "skipped": 1},
        "vegetation": {
            "pack": {"c1/big": 3, "c1/small": 1},
            "view": {"c1/big": 1, "c1/small": 1},
            "skipped": 2,
        },
    }
    assert view.classes == ("vegetation",)  # a class with nothing usable is not in the view
    with pytest.raises(UnknownMaterialClassError, match="skipped"):
        view.members("soil")
    with pytest.raises(UnknownMaterialClassError, match="no usable"):
        view.members("water")


# ------------------------------------------------------------------------------------ errors


@pytest.mark.parametrize(
    ("needed", "leave_out", "message"),
    [
        ([(450.0, 1100.0)], (), "pack grid"),
        ([(300.0, 600.0)], (), "pack grid"),
        ([], (), "no wavelength range"),
        ([(450.0, 600.0)], [(400.0, 700.0)], "nothing is needed"),
        ([(600.0, 450.0)], (), "low_nm < high_nm"),
        ([(450.0,)], (), "pairs"),
        ("450-600", (), "sequence of"),
        ([(450.0, float("nan"))], (), "finite"),
        ([(450.0, 600.0)], [(0.0, 5.0)], "low_nm < high_nm"),
    ],
)
def test_invalid_requests_are_refused_naming_what_is_valid(
    needed: object, leave_out: object, message: str
) -> None:
    """WP-1.3h item 2: bad needed ranges, ranges outside the pack, nothing left to need and
    malformed leave-out ranges are refused with InvalidRunRequestError."""
    pack = make_pack(G5, [Spec(smooth(G5))])
    with pytest.raises(InvalidRunRequestError, match=message):
        pack.for_run(G5, needed, leave_out_nm=leave_out)  # type: ignore[arg-type]


def test_a_needed_range_outside_the_run_grid_is_refused() -> None:
    """WP-1.3h item 2: the run grid must cover the needed range (here a run grid that stops at
    800 nm while the sensor needs 900 nm)."""
    pack = make_pack(G5, [Spec(smooth(G5))])
    short = SpectralGrid.regular(400.0, 800.0, 10.0)
    with pytest.raises(InvalidRunRequestError, match="run grid"):
        pack.for_run(short, [(500.0, 900.0)])
    with pytest.raises(InvalidRunRequestError, match="SpectralGrid"):
        pack.for_run("grid", [(500.0, 900.0)])  # type: ignore[arg-type]


# -------------------------------------------------------------------------- the view object


def test_the_view_is_immutable_and_reads_like_a_pack() -> None:
    """WP-1.3h item 2: a view is read-only; ``get``, iteration and ``members`` work; a spectrum
    that was skipped is an UnknownSpectrumError."""
    pack = make_pack(G5, [Spec(smooth(G5)), Spec(with_nan(smooth(G5), G5, 500.0, 520.0))])
    view = pack.for_run(G5, [(450.0, 600.0)])
    assert isinstance(view, RunView)
    assert len(view) == 1
    assert "n_spectra=1" in repr(view)
    spectrum = view.get("c1:s0000")
    assert spectrum.record.spectrum_id == "c1:s0000"
    assert [s.record.spectrum_id for s in view] == ["c1:s0000"]
    with pytest.raises(UnknownSpectrumError, match="skipped"):
        view.get("c1:s0001")
    with pytest.raises(AttributeError):
        view.fill = None  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del view.grid
    with pytest.raises(ValueError, match="read-only"):
        view.values[0, 0] = 0.0
    assert view.scales("vegetation") == {"sample": 1}


# --------------------------------------------------------------- the guarantee, as a property

_NODE_COUNT = G5.size


@st.composite
def _runs(
    draw: st.DrawFn,
) -> tuple[list[list[int]], list[tuple[float, float]], list[tuple[float, float]]]:
    """Random NaN masks (as lists of node indices to blank) and random needed and left-out
    ranges whose ends are at x.1 nm so they never coincide with a 2.5 nm bin edge."""
    n_spectra = draw(st.integers(min_value=1, max_value=6))
    blanks = [
        draw(
            st.lists(st.integers(min_value=0, max_value=_NODE_COUNT - 1), max_size=40, unique=True)
        )
        for _ in range(n_spectra)
    ]

    def ranges(max_count: int, minimum: int) -> list[tuple[float, float]]:
        count = draw(st.integers(min_value=minimum, max_value=max_count))
        out = []
        for _ in range(count):
            a = draw(st.integers(min_value=4000, max_value=9990)) / 10.0 + 0.01
            b = a + draw(st.integers(min_value=1, max_value=3000)) / 10.0
            out.append((a, min(b, 999.9)))
        return [r for r in out if r[0] < r[1]]

    return blanks, ranges(3, 1), ranges(2, 0)


def _required_nodes(
    grid: SpectralGrid, needed: list[tuple[float, float]], left_out: list[tuple[float, float]]
) -> np.ndarray:
    """Independent definition: a node is required if some wavelength of its bin (sampled every
    0.01 nm, interior only) is in a needed range and in no left-out range."""
    edges = grid.bin_edges_nm
    required = np.zeros(grid.size, dtype=bool)
    for j in range(grid.size):
        w = np.linspace(
            edges[j] + 0.005, edges[j + 1] - 0.005, round((edges[j + 1] - edges[j]) / 0.01)
        )
        wanted = np.zeros(w.shape, dtype=bool)
        for low, high in needed:
            wanted |= (w >= low) & (w <= high)
        for low, high in left_out:
            wanted &= ~((w >= low) & (w <= high))
        required[j] = wanted.any()
    return required


@settings(
    max_examples=60,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(_runs())
def test_guarantee_no_nan_and_values_in_zero_one_inside_the_needed_ranges(
    case: tuple[list[list[int]], list[tuple[float, float]], list[tuple[float, float]]],
) -> None:
    """WP-1.3h item 2 (property, derandomised, no example database): for random NaN patterns,
    needed ranges and left-out ranges, on the pack grid and on a 10 nm run grid, every spectrum
    in the view is finite and within [0, 1] at every run node that an independent sampling
    definition calls required; on the pack grid the kept set is exactly the spectra finite at
    every required node."""
    blanks, needed, left_out = case
    if not needed:
        return
    rng = np.random.default_rng(np.random.SeedSequence(77))
    specs = []
    for blank in blanks:
        v = rng.uniform(0.0, 1.0, size=G5.size)
        v[blank] = np.nan
        specs.append(Spec(v))
    pack = make_pack(G5, specs)
    try:
        view = pack.for_run(G5, needed, leave_out_nm=left_out)
    except InvalidRunRequestError:
        # Raised exactly when everything needed is left out: no node is required.
        assert not _required_nodes(G5, needed, left_out).any()
        return
    required = _required_nodes(G5, needed, left_out)
    finite = np.isfinite(pack.values)
    expected_kept = [i for i in range(len(specs)) if finite[i, required].all()]
    kept_ids = [pack.records[i].spectrum_id for i in expected_kept]
    assert [r.spectrum_id for r in view.records] == kept_ids
    if len(view):
        assert np.isfinite(view.values[:, required]).all()
        inside = view.values[:, required]
        assert float(inside.min()) >= 0.0
        assert float(inside.max()) <= 1.0
    # The same on a 10 nm run grid: the guarantee holds at its required nodes.
    coarse = pack.for_run(G10, needed, leave_out_nm=left_out)
    need10 = _required_nodes(G10, needed, left_out)
    if len(coarse):
        assert np.isfinite(coarse.values[:, need10]).all()
        assert float(coarse.values[:, need10].min()) >= 0.0
        assert float(coarse.values[:, need10].max()) <= 1.0
    # A coarser view never has more spectra than the pack-grid view (it needs pack nodes too).
    assert {r.spectrum_id for r in coarse.records} <= set(kept_ids)
