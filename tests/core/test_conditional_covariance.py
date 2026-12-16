"""The conditional covariance retains small differences in the saved inputs."""

from fractions import Fraction

import numpy as np
import pytest

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.conditional_covariance import conditional_covariance


@pytest.mark.parametrize("variance,photo,cross", [
    (3., 24843., 273.), (5., 45., 15.), (3., 1323., 63.), (1., 961., 31.),
])
def test_exact_and_nearby_schur_complements(variance, photo, cross):
    for value in (variance, np.nextafter(variance, np.inf)):
        response, condition = conditional_covariance([[value]], [[cross]], [[photo]], "pose")
        assert response.item() == float(Fraction(cross) / Fraction(photo))
        assert condition.item() == value - variance
    with pytest.raises(CalculationRefused, match="pose: negative covariance variance"):
        conditional_covariance([[np.nextafter(variance, 0.)]], [[cross]], [[photo]], "pose")


@pytest.mark.parametrize("order", [[0, 1, 2], [2, 1, 0]])
def test_conditional_rank_one_with_correlated_photos(order):
    observed = np.array([[45., 9., 0.], [9., 45., 0.], [0., 0., 1.]])
    # Two pose axes share the same photo readout, with an unrelated photo axis.
    cross = np.array([[9., 9., 0.], [18., 18., 0.]])
    independent_variance = 2.0 ** -47
    covariance = np.array([[3., 6.], [6., 12.]]) + independent_variance

    response, remaining = conditional_covariance(covariance, cross[:, order], observed[np.ix_(order, order)], "pose")

    np.testing.assert_array_equal(response, np.array([[1 / 6, 1 / 6, 0.], [1 / 3, 1 / 3, 0.]])[:, order])
    np.testing.assert_array_equal(remaining, np.full((2, 2), independent_variance))
    covariance[0, 1] = covariance[1, 0] = np.nextafter(covariance[0, 1], np.inf)
    with pytest.raises(CalculationRefused, match="pose: expected a positive semidefinite covariance"):
        conditional_covariance(covariance, cross[:, order], observed[np.ix_(order, order)], "pose")


def test_dense_photo_covariance_can_be_used_without_diagonal_dominance():
    observed = np.full((3, 3), 3.) + np.eye(3)
    cross = [[10., 10., 10.]]
    response, remaining = conditional_covariance([[31.]], cross, observed, "pose")
    np.testing.assert_allclose(response, [[1., 1., 1.]])
    np.testing.assert_array_equal(remaining, [[1.]])


def test_singular_photo_covariance_is_refused_with_cross_covariance():
    with pytest.raises(CalculationRefused, match="pose: photo covariance is not positive definite"):
        conditional_covariance([[3.]], [[1., 1.]], [[1., 1.], [1., 1.]], "pose")


@pytest.mark.parametrize(("covariance", "message"), [
    ([[-1., 0.], [0., 1.]], "nonnegative variances"),
    ([[1., .2], [.3, 1.]], "symmetric covariance"),
])
@pytest.mark.parametrize("photo_size", [0, 1])
def test_zero_cross_still_validates_pose_covariance(covariance, message, photo_size):
    with pytest.raises(CalculationRefused, match=message):
        conditional_covariance(covariance, np.zeros((2, photo_size)), np.eye(photo_size), "pose")


def test_zero_cross_keeps_valid_singular_pose_covariance():
    covariance = np.ones((2, 2))

    response, remaining = conditional_covariance(covariance, np.zeros((2, 1)), np.eye(1), "pose")

    np.testing.assert_array_equal(response, [[0.], [0.]])
    np.testing.assert_array_equal(remaining, covariance)
