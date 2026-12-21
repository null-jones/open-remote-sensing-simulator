"""WP-1.3h item 3: class sampling on a per-run view.

Oracles: the probabilities are worked out by hand from the rule ``p = 1 / (D M_d N_dm)`` for a
small class of known make-up; the frequencies of draws are compared with them by a chi-square
test (``scipy.stats.chi2``) at significance ALPHA = 1e-4, with seeds derived from one
``SeedSequence``: entropy ``ENTROPY`` and its children 0 to 5 (recorded below). The draws are
deterministic, so a test passes or fails the same way every time; the significance says how
unlikely a correct sampler is to fail by bad luck for a seed chosen in advance.

The class: dataset A (collection c1) has material m1 with 4 spectra and m2 with 1; dataset B
has m3 with 2 spectra; dataset C (collection c2, no dataset id) has m4 with 1. Hierarchical:
D = 3, so each dataset has probability 1/3; A has 2 materials, so m1 and m2 have 1/6 each, each of
the 4 m1 spectra 1/24; B has 1 material, each of its 2 spectra 1/6; the C spectrum 1/3.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from scipy.stats import chi2
from viewkit import Spec, make_pack

from orss.core import SpectralGrid
from orss.errors import (
    MixedScaleError,
    SamplingError,
    UnknownMaterialClassError,
)
from orss.materials import (
    ClassSampler,
    SamplingMode,
    SamplingOptions,
    class_generator,
    selection_probabilities,
)

GRID = SpectralGrid.regular(400.0, 1000.0, 10.0)
ENTROPY = 20261221
SEEDS = np.random.SeedSequence(ENTROPY).spawn(6)  # children 0 to 5: one per test below
ALPHA = 1.0e-4
N_DRAWS = 40_000


def flat(level: float) -> np.ndarray:
    return level + 0.05 * np.sin(GRID.wavelength_nm / 70.0)


def class_specs() -> list[Spec]:
    """The vegetation class of the module docstring; ids ``c1:s0000``... in this order."""
    return (
        [Spec(flat(0.2 + 0.01 * i), dataset="A", material="m1") for i in range(4)]
        + [Spec(flat(0.3), dataset="A", material="m2")]
        + [Spec(flat(0.4 + 0.01 * i), dataset="B", material="m3") for i in range(2)]
        + [Spec(flat(0.5), collection="c2", material="m4")]
    )


@pytest.fixture(scope="module")
def view():
    pack = make_pack(GRID, [*class_specs(), Spec(flat(0.6), class_name="soil", collection="c3")])
    return pack.for_run(GRID, [(450.0, 950.0)])


#: Hand-computed hierarchical probabilities by id (ids are c1:s0000..3 = m1, s0004 = m2,
#: s0005..6 = m3 of B; the C spectrum is c2:s0007).
HIER = {
    "c1:s0000": 1 / 24,
    "c1:s0001": 1 / 24,
    "c1:s0002": 1 / 24,
    "c1:s0003": 1 / 24,
    "c1:s0004": 1 / 6,
    "c1:s0005": 1 / 6,
    "c1:s0006": 1 / 6,
    "c2:s0007": 1 / 3,
}


def chi_square_p(counts: Counter[str], expected: dict[str, float], n: int) -> float:
    ids = sorted(expected)
    observed = np.array([counts.get(i, 0) for i in ids], dtype=float)
    mean = np.array([expected[i] * n for i in ids])
    assert mean.min() >= 5.0  # the chi-square approximation needs expected counts of about 5
    statistic = float(((observed - mean) ** 2 / mean).sum())
    return float(chi2.sf(statistic, df=len(ids) - 1))


# --------------------------------------------------------------------------- probabilities


def test_hierarchical_probabilities_by_hand(view) -> None:
    """WP-1.3h item 3: uniform over dataset, then material name, then spectra: the module
    docstring's hand calculation; they sum to 1."""
    got = view.probabilities("vegetation")
    assert got == pytest.approx(HIER, rel=1e-12, abs=0)
    assert sum(got.values()) == pytest.approx(1.0, rel=1e-12, abs=0)
    assert SamplingOptions().mode is SamplingMode.HIERARCHICAL  # the default


def test_uniform_and_weighted_probabilities(view) -> None:
    """WP-1.3h item 3: uniform is 1/N each (8); weighted is the weight over the sum."""
    uniform = view.probabilities("vegetation", SamplingOptions(mode="uniform"))
    assert uniform == pytest.approx(dict.fromkeys(HIER, 1 / 8), rel=1e-12, abs=0)
    weights = dict.fromkeys(HIER, 1.0) | {"c1:s0000": 5.0, "c2:s0007": 0.0}
    weighted = view.probabilities(
        "vegetation", SamplingOptions(mode=SamplingMode.WEIGHTED, weights=weights)
    )
    assert weighted["c2:s0007"] == 0.0
    assert weighted["c1:s0000"] == pytest.approx(5 / 11, rel=1e-12, abs=0)
    assert weighted["c1:s0001"] == pytest.approx(1 / 11, rel=1e-12, abs=0)


def test_selection_probabilities_on_records_directly(view) -> None:
    """WP-1.3h item 3: the pure function over records agrees with the view's."""
    records = [view.records[r] for r in view.rows("vegetation")]
    p = selection_probabilities(records, SamplingOptions())
    assert p.sum() == pytest.approx(1.0, rel=1e-12, abs=0)
    assert {r.spectrum_id: float(x) for r, x in zip(records, p, strict=True)} == pytest.approx(
        HIER, rel=1e-12, abs=0
    )
    with pytest.raises(SamplingError, match="no spectrum"):
        selection_probabilities([], SamplingOptions())


# ---------------------------------------------------------------------------- frequencies


def test_hierarchical_frequencies_match_the_analytic_probabilities(view) -> None:
    """WP-1.3h item 3: 40,000 draws (seed child 0) have the hand-computed hierarchical
    frequencies (chi-square, 7 degrees of freedom, p > 1e-4); the same draws tested against
    the uniform probabilities fail the same test (so the test can tell them apart)."""
    draws = view.sampler(SEEDS[0]).draw("vegetation", N_DRAWS)
    counts = Counter(s.record.spectrum_id for s in draws)
    assert chi_square_p(counts, HIER, N_DRAWS) > ALPHA
    assert chi_square_p(counts, dict.fromkeys(HIER, 1 / 8), N_DRAWS) < ALPHA
    shares = Counter()
    for spectrum_id, n in counts.items():
        shares[spectrum_id.split(":")[0]] += n
    assert shares["c2"] / N_DRAWS == pytest.approx(1 / 3, abs=0.02)  # the 1-spectrum dataset


def test_uniform_frequencies_match(view) -> None:
    """WP-1.3h item 3: uniform draws have frequency 1/8 per spectrum (seed child 1)."""
    options = SamplingOptions(mode="uniform")
    counts = Counter(
        s.record.spectrum_id for s in view.sampler(SEEDS[1], options).draw("vegetation", N_DRAWS)
    )
    assert chi_square_p(counts, dict.fromkeys(HIER, 1 / 8), N_DRAWS) > ALPHA
    assert chi_square_p(counts, HIER, N_DRAWS) < ALPHA


def test_weighted_frequencies_match_and_a_zero_weight_is_never_drawn(view) -> None:
    """WP-1.3h item 3: weighted draws follow the weights (seed child 2); weight 0 excludes."""
    weights = {
        "c1:s0000": 4.0,
        "c1:s0001": 2.0,
        "c1:s0002": 1.0,
        "c1:s0003": 1.0,
        "c1:s0004": 8.0,
        "c1:s0005": 0.0,
        "c1:s0006": 3.0,
        "c2:s0007": 1.0,
    }
    options = SamplingOptions(mode="weighted", weights=weights)
    counts = Counter(
        s.record.spectrum_id for s in view.sampler(SEEDS[2], options).draw("vegetation", N_DRAWS)
    )
    assert counts.get("c1:s0005", 0) == 0
    expected = {k: v / 20.0 for k, v in weights.items() if v > 0}
    assert chi_square_p(counts, expected, N_DRAWS) > ALPHA


def test_the_rng_interface_draws_with_the_callers_generator(view) -> None:
    """WP-1.3h item 3: ``view.sample(class, rng)`` uses the caller's ``Generator``: 8,000 draws
    (seed child 3) have the hierarchical frequencies, and the same generator state repeats."""
    rng = np.random.default_rng(SEEDS[3])
    counts = Counter(view.sample("vegetation", rng).record.spectrum_id for _ in range(8000))
    assert chi_square_p(counts, HIER, 8000) > ALPHA
    again = [
        view.sample("vegetation", np.random.default_rng(SEEDS[3])).record.spectrum_id
        for _ in range(2)
    ]
    assert again[0] == again[1]  # the same generator state gives the same spectrum
    with pytest.raises(TypeError, match="Generator"):
        view.sample("vegetation", 7)  # type: ignore[arg-type]


# ----------------------------------------------------------------- independence, determinism


def test_the_per_class_generators_are_independent_streams() -> None:
    """WP-1.3h item 3: ``class_generator`` gives a class the same stream for the same seed, a
    different stream for another class or another seed, and accepts an int or a SeedSequence;
    a spawned child sequence gives other streams than its parent."""
    first = class_generator(SEEDS[5], "vegetation").random(4)
    assert np.array_equal(first, class_generator(SEEDS[5], "vegetation").random(4))
    assert not np.array_equal(first, class_generator(SEEDS[5], "soil").random(4))
    assert not np.array_equal(first, class_generator(SEEDS[4], "vegetation").random(4))
    assert np.array_equal(
        class_generator(7, "water").random(3),
        class_generator(np.random.SeedSequence(7), "water").random(3),
    )
    child = np.random.SeedSequence(7).spawn(1)[0]
    assert not np.array_equal(
        class_generator(7, "water").random(3), class_generator(child, "water").random(3)
    )


def test_drawing_one_class_does_not_change_the_draws_of_another() -> None:
    """WP-1.3h item 3: each class has a generator of its own, derived from the seed and the
    class name. With two classes of 40 spectra each, the draws of class b are the same whether
    or not class a was drawn first (and in what amount), and the draws of class a are the same
    whether or not b was drawn; with one shared generator they would differ."""
    specs = [Spec(flat(0.1 + 0.001 * i), class_name="a", material=f"m{i}") for i in range(40)]
    specs += [Spec(flat(0.1 + 0.001 * i), class_name="b", material=f"m{i}") for i in range(40)]
    view = make_pack(GRID, specs).for_run(GRID, [(450.0, 950.0)])

    def ids(spectra) -> list[str]:
        return [s.record.spectrum_id for s in spectra]

    b_alone = ids(view.sampler(SEEDS[4]).draw("b", 12))
    a_alone = ids(view.sampler(SEEDS[4]).draw("a", 12))
    assert len(set(a_alone)) > 1  # the draws are not all one spectrum
    mixed = view.sampler(SEEDS[4])
    mixed.draw("a", 25)
    assert ids(mixed.draw("b", 12)) == b_alone
    interleaved = view.sampler(SEEDS[4])
    first_a = ids(interleaved.draw("a", 5))
    interleaved.draw("b", 7)
    assert first_a + ids(interleaved.draw("a", 7)) == a_alone
    # Contrast: one generator shared by both classes (the rng interface) is order dependent.
    shared = np.random.default_rng(SEEDS[4])
    view.sample("a", shared)
    after_a = [view.sample("b", shared).record.spectrum_id for _ in range(12)]
    fresh = np.random.default_rng(SEEDS[4])
    assert after_a != [view.sample("b", fresh).record.spectrum_id for _ in range(12)]


def test_determinism_and_no_global_random_state(view) -> None:
    """WP-1.3h item 3: the same seed gives the same draws, another seed other draws; no global
    random state is read or changed."""
    state = np.random.get_state()[1].copy()
    a = [s.record.spectrum_id for s in view.sampler(SEEDS[0]).draw("vegetation", 50)]
    b = [s.record.spectrum_id for s in view.sampler(SEEDS[0]).draw("vegetation", 50)]
    c = [s.record.spectrum_id for s in view.sampler(SEEDS[1]).draw("vegetation", 50)]
    assert a == b
    assert a != c
    assert np.array_equal(np.random.get_state()[1], state)
    again = view.sampler(SEEDS[0])
    assert [s.record.spectrum_id for s in again.draw("vegetation", 20)] + [
        s.record.spectrum_id for s in again.draw("vegetation", 30)
    ] == a  # draws continue the class's stream


def test_draws_are_spectra_of_the_view_never_a_skipped_one() -> None:
    """WP-1.3h item 3: sampling works on the per-run view: a spectrum not measured over the
    needed wavelengths is never drawn, and every draw is finite over the needed range."""
    good = [Spec(flat(0.2 + 0.01 * i), material=f"m{i}") for i in range(3)]
    bad_values = flat(0.5)
    bad_values[(GRID.wavelength_nm >= 600.0) & (GRID.wavelength_nm <= 700.0)] = np.nan
    pack = make_pack(GRID, [*good, Spec(bad_values, material="bad")])
    view = pack.for_run(GRID, [(550.0, 750.0)])
    bad_id = "c1:s0003"
    assert bad_id not in view.members("vegetation")
    draws = view.sampler(5).draw("vegetation", 400)
    assert bad_id not in {s.record.spectrum_id for s in draws}
    assert all(
        np.isfinite(s.values[(GRID.wavelength_nm >= 550) & (GRID.wavelength_nm <= 750)]).all()
        for s in draws
    )
    assert view.probabilities("vegetation") == pytest.approx(
        dict.fromkeys(view.members("vegetation"), 1 / 3)
    )


# ----------------------------------------------------------------------------------- scales


def test_a_class_with_two_scales_is_refused_unless_a_scale_or_mixing_is_chosen() -> None:
    """WP-1.3h item 3: a class never mixes scales by default. A class holding ``sample`` and
    ``canopy`` spectra raises MixedScaleError (naming the scales and counts) on sampling or on
    asking for probabilities; ``scale=`` draws one scale only; ``mixed_scales=True`` draws from
    all; a class with one scale needs no choice."""
    specs = [Spec(flat(0.2 + 0.01 * i), scale="sample", material=f"s{i}") for i in range(3)]
    specs += [Spec(flat(0.4 + 0.01 * i), scale="canopy", material=f"c{i}") for i in range(2)]
    specs += [Spec(flat(0.7), class_name="water", scale="sample")]
    view = make_pack(GRID, specs).for_run(GRID, [(450.0, 950.0)])
    assert view.scales("vegetation") == {"canopy": 2, "sample": 3}
    with pytest.raises(MixedScaleError, match="canopy") as caught:
        view.sampler(1).draw("vegetation")
    assert caught.value.class_name == "vegetation"
    assert caught.value.scales == {"canopy": 2, "sample": 3}
    with pytest.raises(MixedScaleError):
        view.probabilities("vegetation")
    with pytest.raises(MixedScaleError):
        view.sample("vegetation", np.random.default_rng(1))
    leaves = view.sampler(1, SamplingOptions(scale="sample")).draw("vegetation", 200)
    assert {s.record.scale for s in leaves} == {"sample"}
    assert {
        s.record.scale
        for s in view.sampler(1, SamplingOptions(scale="canopy")).draw("vegetation", 200)
    } == {"canopy"}
    both = view.sampler(1, SamplingOptions(mixed_scales=True)).draw("vegetation", 400)
    assert {s.record.scale for s in both} == {"sample", "canopy"}
    assert len(view.sampler(1).draw("water", 3)) == 3  # one scale: no choice needed
    with pytest.raises(SamplingError, match="no usable spectrum of scale 'unknown'"):
        view.sampler(1, SamplingOptions(scale="unknown")).draw("vegetation")
    probabilities = view.probabilities("vegetation", SamplingOptions(scale="canopy"))
    assert sorted(probabilities.values()) == pytest.approx([0.5, 0.5], rel=1e-12, abs=0)


# --------------------------------------------------------------------------------- options


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mode": "random"}, "mode must be one of"),
        ({"mode": "weighted"}, "needs weights"),
        ({"mode": "uniform", "weights": {"a": 1.0}}, "only with mode 'weighted'"),
        ({"mode": "weighted", "weights": {"a": -1.0}}, ">= 0"),
        ({"mode": "weighted", "weights": {"a": float("nan")}}, ">= 0"),
        ({"mode": "weighted", "weights": {"a": "1"}}, ">= 0"),
        ({"scale": "forest"}, "scale must be"),
        ({"mixed_scales": 1}, "mixed_scales"),
    ],
)
def test_invalid_options_are_refused(kwargs: dict, message: str) -> None:
    """WP-1.3h item 3: option errors name what is valid."""
    with pytest.raises(SamplingError, match=message):
        SamplingOptions(**kwargs)


def test_weights_must_cover_the_class_and_not_sum_to_zero(view) -> None:
    """WP-1.3h item 3: weights lacking a member are refused naming one; all-zero weights too."""
    partial = SamplingOptions(mode="weighted", weights={"c1:s0000": 1.0})
    with pytest.raises(SamplingError, match="weights lack 7 spectra"):
        view.probabilities("vegetation", partial)
    zero = SamplingOptions(mode="weighted", weights=dict.fromkeys(HIER, 0.0))
    with pytest.raises(SamplingError, match="sum to 0"):
        view.probabilities("vegetation", zero)


def test_sampler_arguments_are_checked(view) -> None:
    """WP-1.3h item 3: unknown classes and bad draw counts are refused; ``options`` is exposed."""
    sampler = view.sampler(3)
    assert isinstance(sampler, ClassSampler)
    assert sampler.options == SamplingOptions()
    with pytest.raises(UnknownMaterialClassError):
        sampler.draw("water")
    for bad in (0, -1, True, 2.5):
        with pytest.raises(ValueError, match="positive integer"):
            sampler.draw("vegetation", bad)  # type: ignore[arg-type]
