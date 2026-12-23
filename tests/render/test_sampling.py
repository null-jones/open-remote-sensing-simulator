import numpy as np
import pytest
from validation.l1.radiometry import ISOTROPIC, lobe_sky

from orss.render.sampling import ScrambledNet, SkyImportance


@pytest.mark.parametrize("samples", [16, 64])
def test_scrambled_net_is_stratified_in_both_coordinates(samples):
    net = ScrambledNet(5, np.arange(3), samples, 0)
    for pixel in range(3):
        points = net.points(np.full(samples, pixel), np.arange(samples))
        for k in range(2):
            assert sorted((points[:, k] * samples).astype(int)) == list(range(samples))
        # and jointly, on the square grid
        side = int(np.sqrt(samples))
        cells = (points * side).astype(int)
        assert len({tuple(c) for c in cells}) == samples


def test_sky_importance_density_integrates_to_one_and_matches_its_samples():
    sky = SkyImportance([ISOTROPIC, lobe_sky(40, 200)])
    rng = np.random.default_rng(7)
    direction, density = sky.sample(rng.random((200_000, 2), dtype=np.float32))
    assert direction[:, 2].min() > 0
    np.testing.assert_allclose(sky.density(direction), density, rtol=1e-5)
    # E[1/p] over samples of p is the hemisphere's solid angle
    inverse = 1 / density.astype(np.float64)
    error = inverse.std() / np.sqrt(len(inverse))
    assert abs(inverse.mean() - 2 * np.pi) < 5 * error
    assert sky.density(np.array([[0.0, 0.0, -1.0]]))[0] == 0
    # the lobe is sampled more often than its share of the sky
    lobe = lobe_sky(40, 200).along(direction.astype(float))
    assert lobe.mean() > 1.5 * lobe_sky(40, 200).along(_uniform(rng)).mean()


def _uniform(rng):
    z, a = rng.random(200_000), 2 * np.pi * rng.random(200_000)
    s = np.sqrt(1 - z * z)
    return np.stack([s * np.sin(a), s * np.cos(a), z], axis=1)


def test_sky_density_is_brightness_times_cosine_over_the_floor():
    """WP-1.10h. Under a uniform sky each row of bins (equal in cos zenith) is drawn in
    proportion to the cosine at its centre, over a floor of 0.1 spread evenly; the density
    integrates to 1 over the hemisphere."""
    sky = SkyImportance([ISOTROPIC])
    centres = (np.arange(sky.n_mu) + 0.5) / sky.n_mu
    expected = 0.9 * centres / centres.sum() + 0.1 / sky.n_mu
    assert sky.row_probability == pytest.approx(expected, rel=1e-12, abs=0)
    assert sky.probability.sum() == pytest.approx(1.0, rel=1e-12, abs=0)
    zenith = np.radians([5.0, 85.0])
    towards = np.stack([np.sin(zenith), 0 * zenith, np.cos(zenith)], axis=1)
    high, low = sky.density(towards)
    assert high > 5 * low  # the zenith is drawn far more often than the horizon
