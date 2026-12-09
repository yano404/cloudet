"""The uncertainty of a reference made from median heights."""

import numpy as np
import pytest

from cloudet.register.gap_uncertainty import median_reference_weights


@pytest.mark.parametrize("scales,correlation", [
    ((1, 1, 1), 0),
    ((1, 3, 1), 0),
    ((1, 3, 1), 0.6),
])
def test_reference_sigma_matches_simulated_pose_errors(scales, correlation):
    # Separate heights keep the local ordering under the simulated pose errors.
    heights = np.array([[-100.0, 0.0, 100.0], [0.0, 100.0, 0.0], [100.0, -100.0, -100.0]])
    covariance = np.outer(scales, scales) * (np.eye(3) * (1 - correlation) + correlation)
    weights = median_reference_weights(heights)
    changes = np.random.default_rng(5).multivariate_normal(np.zeros(3), covariance, 20_000)
    reference = np.median(heights + changes[:, :, None], axis=1).mean(axis=1)
    expected = np.sqrt(weights @ covariance @ weights)
    assert reference.std() == pytest.approx(expected, rel=0.025)


def test_even_median_shares_weight_between_its_middle_members():
    heights = np.array([[0.0, np.nan], [1.0, 0.0], [3.0, 2.0], [4.0, np.nan]])
    np.testing.assert_array_equal(median_reference_weights(heights), [0, 0.5, 0.5, 0])
