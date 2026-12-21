import numpy as np
import pytest
from validation.l1.radiometry import ISOTROPIC, lobe_sky

from orss.render.sampling import ScrambledNet, SkyImportance


@pytest.mark.parametrize("samples", [16, 64])
def test_scrambled_net_is_stratified_in_both_coordinates(samples):
    net = ScrambledNet(np.random.default_rng(5), 3, samples)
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
