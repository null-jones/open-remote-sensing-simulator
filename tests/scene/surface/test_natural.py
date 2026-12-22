"""WP-1.13f: gathered, faint, soft-edged and fading surface features."""

from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from orss.errors import InvalidSurfaceParameterError
from orss.scene.layered import _layer_keys, compile_scene
from orss.scene.spec.models import SceneSpec
from orss.scene.spec.surfaces import LayeredMaterial
from orss.scene.surface import Cluster, Cracks, NoiseCover, Patches, Paths, Spots

SEEDS = [int(s) for s in np.random.SeedSequence(1313).generate_state(24)]
GATHERED = Cluster(scale_m=20.0, contrast=0.8)


def scattered(seed: int, count: int = 60_000, side_m: float = 500.0) -> np.ndarray:
    return np.random.default_rng(np.random.SeedSequence([seed, 1])).uniform(0, side_m, (count, 2))


def mean_over_seeds(make: Any, count: int = 60_000, side_m: float = 500.0) -> tuple[float, float]:
    """(mean coverage, its standard error) over independent seeds."""
    means = np.array([make(seed).evaluate(scattered(seed, count, side_m)).mean() for seed in SEEDS])
    return float(means.mean()), float(means.std(ddof=1) / np.sqrt(len(means)))


# The requested mean: |z| < 5, and an absolute tolerance for what the z test cannot see. The
# noise distribution is known to 0.002; gathered patches assume the slow field is constant over
# a patch (here 20 m against at most 2 m).
@pytest.mark.parametrize(
    ("make", "expected", "tolerance"),
    [
        (lambda s: NoiseCover(0.2, s, (3.0, 1.0), cluster=GATHERED), 0.2, 0.006),
        (lambda s: NoiseCover(0.6, s, (3.0, 1.0), cluster=GATHERED), 0.6, 0.006),
        (lambda s: NoiseCover(0.3, s, (3.0, 1.0), strength=0.4), 0.12, 0.004),
        (lambda s: NoiseCover(0.3, s, (3.0, 1.0), softness=0.8, grain_m=0.1), 0.3, 0.006),
        (lambda s: Patches(s, coverage=0.1, size_m=(0.5, 2.0), cluster=GATHERED), 0.1, 0.006),
        (lambda s: Patches(s, coverage=0.1, size_m=(0.5, 2.0), edge_m=0.4), 0.1, 0.006),
        (
            lambda s: Patches(s, coverage=0.1, size_m=(0.5, 2.0), strength=(0.2, 0.6)),
            0.04,
            0.004,
        ),
        # options combined: a broad rise and fall on top of a gathering cuts nothing off,
        # and overlapping soft edges add up as the patches do
        (
            lambda s: NoiseCover(
                0.25, s, (3.0, 1.0), cluster=Cluster(20.0, 1.0), modulation=Cluster(10.0, 1.0)
            ),
            0.25,
            0.008,
        ),
        (
            lambda s: NoiseCover(
                0.8, s, (3.0, 1.0), cluster=Cluster(20.0, 1.0), modulation=Cluster(10.0, 0.7)
            ),
            0.8,
            0.008,
        ),
        (lambda s: Patches(s, coverage=0.3, size_m=(0.6, 2.0), edge_m=0.6), 0.3, 0.006),
        # soft edges and gathering at high coverage are approximate: short by up to 0.006
        (lambda s: Patches(s, coverage=0.6, size_m=(0.6, 2.0), edge_m=0.6), 0.6, 0.006),
    ],
)
def test_requested_coverage_is_met(make: Any, expected: float, tolerance: float) -> None:
    mean, error = mean_over_seeds(make)
    assert abs(mean - expected) < 5 * error + 1e-12
    assert mean == pytest.approx(expected, abs=tolerance)


@pytest.mark.parametrize("coverage", [0.3, 0.6])
def test_requested_coverage_is_met_when_gathered_no_wider_than_the_patches(coverage: float) -> None:
    """A patch then averages the slow field over its own footprint."""
    gathered = Cluster(3.0, 1.0)
    mean, error = mean_over_seeds(
        lambda s: Patches(s, coverage=coverage, size_m=(0.6, 2.0), cluster=gathered), 20_000, 150.0
    )
    assert abs(mean - coverage) < 5 * error + 1e-12
    assert mean == pytest.approx(coverage, abs=0.008)


@pytest.mark.parametrize(
    "make",
    [
        lambda c: lambda s: Spots(s, density_per_m2=0.05, diameter_m=(0.3, 1.0), cluster=c),
        lambda c: lambda s: Cracks(s, spacing_m=6.0, width_m=0.2, broken=0.0, cluster=c),
    ],
    ids=["spots", "cracks"],
)
def test_gathering_keeps_the_density_of_spots_and_cracks(make: Any) -> None:
    # a smaller area than elsewhere, so that the points share what is built; the standard
    # error, and with it the z bound, is that of these points
    even, even_error = mean_over_seeds(make(None), 20_000, 150.0)
    gathered, gathered_error = mean_over_seeds(make(GATHERED), 20_000, 150.0)
    # where shapes overlap, gathering them covers a little less: allow 6 % for that
    assert abs(gathered - even) < 5 * np.hypot(even_error, gathered_error) + 0.06 * even


def block_variation(field: Any, block_m: float = 20.0, blocks: int = 20) -> float:
    """Coefficient of variation of the coverage of square blocks."""
    steps = (np.arange(blocks * 40) + 0.5) * block_m / 40
    x, y = np.meshgrid(steps, steps)
    cover = field.evaluate(np.column_stack([x.ravel(), y.ravel()]))
    means = cover.reshape(blocks, 40, blocks, 40).mean(axis=(1, 3))
    return float(means.std() / means.mean())


@pytest.mark.parametrize(
    "make",
    [
        lambda c: NoiseCover(0.1, 5, (2.0, 0.6), cluster=c),
        lambda c: Patches(5, coverage=0.08, size_m=(0.4, 1.5), cluster=c),
        lambda c: Spots(5, density_per_m2=0.2, diameter_m=(0.3, 0.8), cluster=c),
    ],
)
def test_gathered_fields_vary_more_between_blocks_than_even_ones(make: Any) -> None:
    assert block_variation(make(GATHERED)) > 1.6 * block_variation(make(None))


def test_a_soft_edge_thins_over_the_stated_width_with_grain() -> None:
    soft = Patches(3, coverage=0.15, size_m=(8.0, 8.0), aspect_min=1.0, angle_jitter_deg=0.0,
                   ragged_m=0.0, edge_m=1.0)  # fmt: skip
    hard = Patches(3, coverage=0.15, size_m=(8.0, 8.0), aspect_min=1.0, angle_jitter_deg=0.0,
                   ragged_m=0.0)  # fmt: skip
    x = np.arange(0.0, 400.0, 0.05)
    lines = [np.column_stack([x, np.full(len(x), y)]) for y in np.arange(0.0, 300.0, 2.0)]
    points = np.concatenate(lines)
    a, b = soft.evaluate(points), hard.evaluate(points)
    edges = np.flatnonzero(np.diff(b) != 0)
    edges = edges[(edges > 40) & (edges < len(x) * len(lines) - 41)]
    rising = b[edges + 1] > b[edges]
    window = np.arange(-20, 21)
    seen = np.where(rising[:, None], a[edges[:, None] + window], a[edges[:, None] - window + 1])
    mean = seen.mean(axis=0)
    # 1 m wide: about nothing 0.6 m out, about all 0.6 m in, half at the edge
    assert mean[20 - 12] < 0.1
    assert mean[20 + 12] > 0.9
    assert 0.35 < mean[20] < 0.65
    assert 0.15 < mean[20 - 5] < 0.45
    # grain, not a haze: in the band most points are all or nothing
    band = seen[:, 15:26]
    assert np.mean((band < 0.05) | (band > 0.95)) > 0.6


def test_fading_ends_and_varying_width_and_wander() -> None:
    line = (((0.0, 0.0), (100.0, 0.0)),)
    plain = Paths(1, line, width_m=1.0, softness_m=0.0, strength=0.8, ragged_m=0.0, patchiness=0.0)
    fading = Paths(1, line, width_m=1.0, softness_m=0.0, strength=0.8, ragged_m=0.0,
                   patchiness=0.0, fade_m=10.0)  # fmt: skip
    at = np.array([[0.0, 0.0], [5.0, 0.0], [50.0, 0.0], [95.0, 0.0], [100.0, 0.0]])
    assert plain.evaluate(at) == pytest.approx(np.full(5, 0.8))
    # smoothstep(1/2) = 1/2 at half the fading length, 0 at the very ends
    assert fading.evaluate(at) == pytest.approx([0.0, 0.4, 0.8, 0.4, 0.0], abs=1e-9)

    x = np.arange(5.0, 95.0, 0.5)
    y = np.arange(-4.0, 4.0, 0.02)
    grid = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)

    def shape(path: Paths) -> tuple[np.ndarray, np.ndarray]:
        cover = path.evaluate(grid).reshape(len(y), len(x))
        inside = cover > 0
        width = inside.sum(axis=0) * 0.02
        middle = (inside * y[:, None]).sum(axis=0) / np.maximum(inside.sum(axis=0), 1)
        return width, middle

    even_width, even_middle = shape(plain)
    assert np.abs(even_width - 1.0).max() < 0.05
    assert np.abs(even_middle).max() < 0.02
    varied, _ = shape(Paths(1, line, width_m=1.0, softness_m=0.0, ragged_m=0.0, patchiness=0.0,
                            vary=1.0))  # fmt: skip
    assert varied.std() > 0.15
    assert varied.min() > 0.3
    assert varied.max() < 1.7
    _, curved = shape(Paths(1, line, width_m=1.0, softness_m=0.0, ragged_m=0.0, patchiness=0.0,
                            wander_m=1.0))  # fmt: skip
    assert curved.std() > 0.25


@pytest.mark.parametrize(
    "field",
    [
        NoiseCover(0.2, 7, cluster=GATHERED, grain_m=0.1),
        Patches(7, coverage=0.2, cluster=GATHERED, edge_m=0.3, strength=(0.3, 0.9)),
        Spots(7, density_per_m2=0.2, cluster=GATHERED, edge_m=0.2),
        Cracks(7, spacing_m=4.0, width_m=0.1, cluster=GATHERED),
        Paths(7, (((0.0, 0.0), (20.0, 5.0)),), fade_m=3.0, vary=0.5, wander_m=0.6),
    ],
    ids=lambda f: type(f).__name__,
)
def test_values_do_not_depend_on_the_other_points_or_their_order(field: Any) -> None:
    points = np.random.default_rng(2).uniform(-30, 30, (20_000, 2))
    whole = field.evaluate(points)
    order = np.random.default_rng(3).permutation(len(points))
    assert field.evaluate(points[order]) == pytest.approx(whole[order], abs=1e-12)
    assert field.evaluate(points[:50]) == pytest.approx(whole[:50], abs=1e-12)
    assert whole.min() >= 0
    assert whole.max() <= 1
    assert whole.max() > 0


@pytest.mark.parametrize(
    ("parameter", "make"),
    [
        ("scale_m", lambda: Cluster(0.0)),
        ("contrast", lambda: Cluster(1.0, 1.5)),
        ("edge_m", lambda: Patches(1, coverage=0.1, edge_m=9.0)),
        ("strength", lambda: Patches(1, coverage=0.1, strength=(0.5, 1.5))),
        ("cluster", lambda: Spots(1, centres=((0.0, 0.0),), cluster=Cluster(3.0))),
        ("grain_m", lambda: NoiseCover(0.1, 1, grain_m=-1.0)),
        ("fade_m", lambda: Paths(1, (((0.0, 0.0), (1.0, 0.0)),), fade_m=-1.0)),
    ],
)
def test_invalid_values_name_the_parameter(parameter: str, make: Any) -> None:
    with pytest.raises(InvalidSurfaceParameterError, match=parameter):
        make()


def layered(*layers: dict[str, Any]) -> dict[str, Any]:
    return {"type": "layered", "base": {"material": "a"}, "layers": list(layers)}


@pytest.mark.parametrize(
    ("layer", "where"),
    [
        ({"type": "patches", "coverage": 0.1, "edge_m": 2.0}, "edge_m"),
        ({"type": "patches", "coverage": 0.1, "strength": [0.8, 0.2]}, "strength"),
        ({"type": "spots", "centers_m": [[0, 0]], "cluster": {"scale_m": 3}}, "cluster"),
        (
            {"type": "cracks", "pattern": "block", "spacing_m": 1, "area_fraction": 0.1,
             "cluster": {"scale_m": 3}},
            "cluster",
        ),
    ],
)  # fmt: skip
def test_the_document_refuses_what_cannot_be_done(layer: dict[str, Any], where: str) -> None:
    with pytest.raises(ValidationError, match=where):
        LayeredMaterial.model_validate(layered({**layer, "material": "b"}))


def test_new_fields_left_out_keep_the_pattern_of_older_documents() -> None:
    surface = LayeredMaterial.model_validate(
        layered(
            {"type": "noise", "material": "b", "coverage": 0.2},
            {"type": "patches", "material": "b", "coverage": 0.1},
            {"type": "spots", "material": "b", "density_per_m2": 0.1},
            {"type": "paths", "material": "b", "polylines_m": [[[0, 0], [1, 0]]]},
        )
    )
    # the keys of the same layers before these fields existed (commit 48f6607)
    assert list(_layer_keys(surface.layers)) == [
        "noise:b92b9b6f9652f03a:0",
        "patches:6369797cc63cc560:0",
        "spots:79b23e45830a4294:0",
        "paths:0cd10c1a01cadb04:0",
    ]


def test_the_document_reaches_the_fields() -> None:
    cluster = {"scale_m": 6.0, "contrast": 0.9}
    surface = layered(
        {"type": "noise", "material": "b", "coverage": 0.2, "cluster": cluster,
         "strength": 0.5, "grain_m": 0.1},
        {"type": "patches", "material": "b", "coverage": 0.1, "cluster": cluster,
         "strength": [0.2, 0.4], "edge_m": 0.2, "seam": {"material": "b"}},
        {"type": "spots", "material": "b", "density_per_m2": 0.1, "cluster": cluster,
         "edge_m": 0.1},
        {"type": "cracks", "material": "b", "spacing_m": 4, "cluster": cluster},
        {"type": "paths", "material": "b", "polylines_m": [[[0, 0], [9, 0]]], "fade_m": 2.0,
         "vary": 0.5, "wander_m": 0.3},
    )  # fmt: skip
    scene = SceneSpec.model_validate(
        {
            "kind": "scene",
            "schema_version": 0,
            "sun": {"type": "angles", "solar_zenith_deg": 30, "solar_azimuth_deg": 150},
            "ground": {"material": "deck"},
            "materials": {"a": {"reflectance": 0.1}, "b": {"reflectance": 0.5}, "deck": surface},
        }
    )
    compiled = compile_scene(scene).surface(0)
    noise, patches, seam, spots, cracks, paths = compiled._fields
    assert noise.cluster == patches.cluster == spots.cluster == cracks.cluster  # type: ignore[attr-defined]
    assert (noise.strength, noise.grain_m) == (0.5, 0.1)  # type: ignore[attr-defined]
    assert (seam.strength, seam.edge_m) == ((0.2, 0.4), 0.2)  # type: ignore[attr-defined]
    assert (paths.fade_m, paths.vary, paths.wander_m) == (2.0, 0.5, 0.3)  # type: ignore[attr-defined]
    weights = compiled.weights(scattered(1, 5000, 30.0))
    assert weights.sum(axis=0) == pytest.approx(np.ones(5000), abs=1e-12)


@pytest.mark.parametrize("branching", [0.0, 1.0])
def test_cracks_have_the_documented_centre_line_length_and_painted_area(
    branching: float,
) -> None:
    spacing, width = 4.0, 0.02
    length = 2 / spacing * (1 + 0.325 * branching) / (1 + 0.35 * branching)
    means = []
    for seed in SEEDS[:16]:
        cracks = Cracks(seed, spacing, width, broken=0.0, jagged_m=0.0, branching=branching)
        means.append(cracks.evaluate(scattered(seed, 200_000, 100.0)).mean())
    mean, error = np.mean(means), np.std(means, ddof=1) / np.sqrt(len(means))
    expected = length * 0.753 * width
    # 4 %: crossings are counted once (about -1 %), and joints and round ends add a little
    assert abs(mean - expected) < 5 * error + 0.04 * expected


@pytest.mark.parametrize(
    ("coverage", "spread"), [(0.05, 1.0), (0.3, 0.5), (0.3, 3.0), (0.7, 1.5), (0.95, 8.0)]
)
def test_continuous_cover_has_the_requested_mean(coverage: float, spread: float) -> None:
    mean, error = mean_over_seeds(lambda s: NoiseCover(coverage, s, (3.0, 1.0), spread=spread))
    assert abs(mean - coverage) < 5 * error + 1e-12
    assert mean == pytest.approx(coverage, abs=0.004)


def test_continuous_cover_is_mostly_partial_and_modulation_keeps_the_mean() -> None:
    points = scattered(1, 100_000)
    hard = NoiseCover(0.35, 4, (0.5, 0.2)).evaluate(points)
    graded = NoiseCover(0.35, 4, (0.5, 0.2), spread=2.0).evaluate(points)
    partial = lambda c: np.mean((c > 0.05) & (c < 0.95))  # noqa: E731
    assert partial(hard) < 0.35
    assert partial(graded) > 0.8
    swelling = Cluster(12.0, 1.0)
    mean, error = mean_over_seeds(
        lambda s: NoiseCover(0.3, s, (0.5, 0.2), spread=1.0, modulation=swelling)
    )
    assert abs(mean - 0.3) < 5 * error + 1e-12
    assert mean == pytest.approx(0.3, abs=0.006)
    even = block_variation(NoiseCover(0.3, 5, (0.5, 0.2), spread=1.0))
    swollen = block_variation(NoiseCover(0.3, 5, (0.5, 0.2), spread=1.0, modulation=swelling))
    assert swollen > 2 * even


def test_a_spread_of_zero_changes_nothing() -> None:
    points = scattered(2, 5000, 40.0)
    assert np.array_equal(
        NoiseCover(0.3, 8, spread=0.0).evaluate(points), NoiseCover(0.3, 8).evaluate(points)
    )
    with pytest.raises(InvalidSurfaceParameterError, match="spread"):
        NoiseCover(0.3, 8, spread=11.0)


def test_placed_spots_look_the_same_however_their_centre_is_written() -> None:
    points = scattered(3, 5000, 2.0) - 1.0
    one = Spots(4, centres=((0.0, 0.3),), diameter_m=(0.6, 0.6))
    two = Spots(4, centres=((-0.0, 0.1 + 0.2),), diameter_m=(0.6, 0.6))
    assert one.evaluate(points) == pytest.approx(two.evaluate(points), abs=1e-9)
    assert one.evaluate(points).max() > 0
