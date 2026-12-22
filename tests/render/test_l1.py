"""The L1 oracles judge the renderer (validation/README.md). Fast cases here, all when slow."""

from dataclasses import replace

import numpy as np
import pytest
from validation.l1 import cases
from validation.l1.checks import (
    check_reciprocity,
    check_reflectance_linearity,
    check_sky_from_sun,
    check_sky_superposition,
    run_case,
    summary,
)
from validation.l1.path_histories import PathHistoryRenderer, with_limit
from validation.l1.radiometry import gradient_sky, lobe_sky
from validation.report.entries import reciprocity_plates

from orss.render.intersect import available_backends

pytest.importorskip("embreex", reason="the 'render' extra is not installed")

SEED = 1000
FAST = {0, 4, 7, 11, 13, 19}
ALL = cases.all_cases()


def _check(case, index, backend):
    results = run_case(
        PathHistoryRenderer(backend=backend), with_limit(case), np.random.SeedSequence(SEED + index)
    )
    assert all(r.passed for r in results), summary(results)


@pytest.mark.parametrize(
    "index",
    [pytest.param(i, marks=() if i in FAST else pytest.mark.slow) for i in range(len(ALL))],
    ids=[f"{i}-{c.name}" for i, c in enumerate(ALL)],
)
def test_oracle_case_embree(index):
    _check(ALL[index], index, "embree")


@pytest.mark.parametrize(
    "index",
    [pytest.param(i, marks=() if i in {0, 19} else pytest.mark.slow) for i in sorted(FAST)],
    ids=[ALL[i].name for i in sorted(FAST)],
)
def test_oracle_case_with_stratified_pixels(index):
    """As production renders: the position within the pixel stratified, not independent."""
    renderer = PathHistoryRenderer(backend="embree", stratify_pixels=True)
    results = run_case(renderer, with_limit(ALL[index]), np.random.SeedSequence(SEED + index))
    if ALL[index].name == "shadow_edge":
        # the per-pixel z-test assumes the binomial scatter of a sliver, which stratification
        # removes: only the image means are judged there
        results = [r for r in results if "image mean" in r.name]
    assert results
    assert all(r.passed for r in results), summary(results)


@pytest.mark.external
@pytest.mark.parametrize("index", range(len(ALL)), ids=[c.name for c in ALL])
def test_oracle_case_mitsuba(index):
    if "mitsuba" not in available_backends():
        pytest.skip("Mitsuba cannot be initialised here")
    _check(ALL[index], index, "mitsuba")


def _plates():
    case = cases.perpendicular_plates(vertices=8)
    return case.with_view(replace(case.view, rows=24, columns=24))


@pytest.mark.slow
def test_sky_superposition():
    result = check_sky_superposition(
        PathHistoryRenderer(), _plates(), gradient_sky(90), lobe_sky(40, 200),
        np.random.SeedSequence(2026),
    )  # fmt: skip
    assert result.passed, result


@pytest.mark.slow
def test_linearity_in_reflectance():
    results = check_reflectance_linearity(
        PathHistoryRenderer(), cases.sloped_receiver().with_vertices(8), np.random.SeedSequence(3)
    )
    assert all(r.passed for r in results), summary(results)


@pytest.mark.slow
@pytest.mark.parametrize("projection", ["orthographic", "perspective"])
def test_reciprocity(projection):
    case = reciprocity_plates(projection).with_vertices(8)
    result = check_reciprocity(PathHistoryRenderer(), case, (25.0, 60.0), np.random.SeedSequence(4))
    assert result.passed, result


@pytest.mark.slow
def test_the_sky_is_a_sum_of_suns():
    case = _plates()
    case = replace(case.with_view(replace(case.view, rows=8, columns=8)), sky=cases.SKIES)
    results = check_sky_from_sun(PathHistoryRenderer(), case, np.random.SeedSequence(5), suns=512)
    assert all(r.passed for r in results), summary(results)
