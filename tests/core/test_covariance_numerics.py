"""The row-only propagation uses the same finite and nonnegative variance contract."""

import numpy as np
import pytest

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.covariance_numerics import (
    compose_derivatives, largest_covariance_eigenvalue, largest_covariance_sigma,
    prepare_derivative_composition, propagate_covariance, propagate_variances, symmetric_covariance,
)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_covariance_average_keeps_subnormal_and_largest_finite_entries(dtype):
    smallest = np.nextafter(dtype(0), dtype(1))
    largest = np.finfo(dtype).max
    matrix = np.array([[smallest, largest], [largest / 2, largest]], dtype=dtype)
    expected = np.array([[smallest, largest * .75], [largest * .75, largest]], dtype=dtype)

    result = symmetric_covariance(matrix)

    assert result.dtype == matrix.dtype
    np.testing.assert_array_equal(result, expected)


def test_covariance_average_avoids_integer_overflow():
    largest = np.iinfo(np.int64).max
    matrix = np.array([[largest, largest], [largest - 4096, largest]], dtype=np.int64)
    expected = np.array([[2.**63, 2.**63 - 2048], [2.**63 - 2048, 2.**63]])

    np.testing.assert_array_equal(symmetric_covariance(matrix), expected)


def test_covariance_average_preserves_nonfinite_values_and_empty_shape():
    matrix = np.array([[np.inf, np.inf], [-np.inf, np.nan]])
    with np.errstate(invalid="ignore"):
        result = symmetric_covariance(matrix)
    np.testing.assert_array_equal(result, [[np.inf, np.nan], [np.nan, np.nan]])
    empty = symmetric_covariance(np.empty((0, 0), dtype=np.float32))
    assert empty.shape == (0, 0)
    assert empty.dtype == np.float32


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(("covariance", "variance"), [
    ([[0., 0.], [0., 0.]], 0.),
    ([[1., 2.], [2., 4.]], 5.),
    ([[2., .5], [.5, 2.]], 2.5),
    ([[2., 9.], [0., 1.]], 2.),
    ([[-1., 0.], [0., -2.]], -1.),
], ids=["zero", "singular", "correlated", "lower-triangle", "negative"])
def test_largest_covariance_sigma_preserves_spectrum_precision(dtype, covariance, variance):
    matrix = np.array(covariance, dtype=dtype)
    eigenvalue = largest_covariance_eigenvalue(matrix)
    assert eigenvalue.dtype == np.dtype(dtype)
    assert eigenvalue == variance
    assert largest_covariance_sigma(matrix).hex() == float(np.sqrt(dtype(max(variance, 0.)))).hex()


def test_composed_derivatives_keep_small_shared_effect():
    large = 2.0 ** 53
    outer = [[large, 1., -large], [2., 1., 0.]]
    inner = [[1., 0.], [1., 1.], [1., 0.]]

    np.testing.assert_array_equal(compose_derivatives(outer, inner, "assembly"), [[1., 1.], [3., 1.]])


def test_composed_derivatives_keep_subnormal_sum():
    smallest = float.fromhex("0x0.0000000000001p-1022")
    outer = [[.25, .25, .5]]
    inner = [[smallest], [smallest], [smallest]]

    np.testing.assert_array_equal(compose_derivatives(outer, inner, "assembly"), [[smallest]])


def test_prepared_derivative_retains_a_column_that_underflows_before_composition():
    smallest = float.fromhex("0x0.0000000000001p-1022")
    prepared, columns = prepare_derivative_composition([[smallest]], [[.5]], [[0.]], "assembly")

    np.testing.assert_array_equal(columns, [0])
    np.testing.assert_array_equal(prepared.value, [[0.]])
    np.testing.assert_array_equal(prepared.compose([[2.0 ** 1023]], "assembly"), [[2.0 ** -52]])


def test_prepared_derivative_composes_before_rounding_an_overflowing_intermediate():
    largest = np.finfo(float).max
    prepared, columns = prepare_derivative_composition([[largest], [largest]], [[2.]], [[0.], [1.]], "assembly")

    np.testing.assert_array_equal(columns, [0])
    np.testing.assert_array_equal(prepared.compose([[-1., 1.]], "assembly"), [[1.]])


def test_row_variances_keep_cancellation():
    exponent = 2.0 ** -51
    gradient = np.tile([[-3.0, 1.0], [-3.0 - exponent, 1.0], [1.0, 0.0]], (12, 1))
    covariance = np.array([[1.0, 3.0], [3.0, 9.0]])

    rows = propagate_variances(gradient, covariance, "rank-one photo covariance")

    np.testing.assert_array_equal(rows, np.tile([0.0, exponent ** 2, 1.0], 12))
    np.testing.assert_array_equal(rows, np.diag(propagate_covariance(gradient, covariance, "rank-one covariance")))


def test_row_variances_compose_derivatives_by_batch():
    exponent = 2.0 ** -51
    composed = np.tile([[-3.0, 1.0], [-3.0 - exponent, 1.0], [1.0, 0.0]], (25, 1))
    covariance = np.array([[1.0, 3.0], [3.0, 9.0]])
    batches = []

    def derivative_rows(section):
        batches.append(section)
        return composed[section]

    variances = propagate_variances(np.zeros_like(composed), covariance, "photo point", derivative_rows=derivative_rows)

    assert len(batches) > 1
    assert batches[0].start == 0 and batches[-1].stop == len(composed)
    assert all(first.stop == second.start for first, second in zip(batches, batches[1:]))
    np.testing.assert_array_equal(variances, np.tile([0.0, exponent ** 2, 1.0], 25))


def test_row_variances_keep_subnormals():
    smallest = float.fromhex("0x0.0000000000001p-1022")
    variances = propagate_variances([[0.25], [4.0]], [[smallest]], "subnormal photo covariance")
    np.testing.assert_array_equal(variances, [0.0, 16 * smallest])


def test_row_variances_refuse_negatives():
    with pytest.raises(CalculationRefused, match="nonnegative propagated variances"):
        propagate_variances([[1.0]], [[-0.125]], "invalid photo covariance")
