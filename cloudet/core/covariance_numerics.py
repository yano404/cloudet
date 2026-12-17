"""Numerical checks and propagation for covariance matrices."""

from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum, auto
from fractions import Fraction
from functools import lru_cache
from math import frexp

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused


_BINARY64 = np.finfo(np.float64)
_UNIT_ROUNDOFF = _BINARY64.eps / 2
_MIN_SUBNORMAL = float.fromhex("0x0.0000000000001p-1022")
_VARIANCE_BATCH = 32
# Normalizing an entry uses two square roots and divisions.
_NORMALIZATION_ERROR = 8 * _UNIT_ROUNDOFF
# Roundoff in a saved correlation matrix reconstructed from normal equations.
_SAVED_CORRELATION_SYMMETRY_TOLERANCE = 1e-6


class SavedCovariance(Enum):
    """The kind of covariance accepted by the saved adjustment check."""

    ZERO = auto()
    ESTIMATED = auto()


def symmetric_covariance(covariance: np.ndarray) -> np.ndarray:
    """Average the two estimates of each covariance entry."""
    covariance = np.asarray(covariance)
    if covariance.dtype.kind in "biu":
        covariance = covariance.astype(np.float64)
    # Halving after addition preserves subnormal entries. Halve first only
    # where the sum is infinite, to keep an overflowing finite sum usable.
    with np.errstate(over="ignore"):
        average = covariance + covariance.T
    infinite_sum = np.isinf(average)
    average *= 0.5
    if infinite_sum.any():
        average[infinite_sum] = 0.5 * covariance[infinite_sum] + 0.5 * covariance.T[infinite_sum]
    return average


def largest_covariance_eigenvalue(covariance: np.ndarray) -> np.floating:
    """Read the highest eigenvalue from the lower triangle of the covariance."""
    return np.linalg.eigvalsh(covariance)[-1]


def largest_covariance_sigma(covariance: np.ndarray) -> float:
    """Return the largest principal standard deviation in its original units."""
    return float(np.sqrt(max(largest_covariance_eigenvalue(covariance), 0.0)))


def require_positive_covariance(matrix: np.ndarray, location: str) -> None:
    """Check a calculated covariance using correlation and eigenvalue bounds."""
    correlations = _correlation_matrix(matrix, location, saved=False)
    if correlations is None:
        return
    if np.any(np.abs(correlations) > 1 + _NORMALIZATION_ERROR):
        raise CalculationRefused(f"{location}: expected a positive semidefinite covariance")
    _require_symmetric_correlations(correlations, location, saved=False)
    symmetric = (correlations + correlations.T) * 0.5
    # Symmetric eigensolvers have a normwise backward error. Scale only by the
    # small normalized matrix, so a large position variance cannot hide bad tilt.
    error = len(symmetric) * np.finfo(symmetric.dtype).eps * np.linalg.norm(symmetric, ord=np.inf)
    if np.linalg.eigvalsh(symmetric)[0] < -error:
        raise CalculationRefused(f"{location}: expected a positive semidefinite covariance")


def validate_saved_covariance(matrix: np.ndarray, location: str) -> SavedCovariance:
    """Classify valid saved adjustment covariance or refuse invalid covariance."""
    correlations = _correlation_matrix(matrix, location, saved=True)
    if correlations is None:
        return SavedCovariance.ZERO
    _require_symmetric_correlations(correlations, location, saved=True)
    symmetric = symmetric_covariance(correlations)
    tolerance = _BINARY64.eps * len(symmetric)
    try:
        np.linalg.cholesky(symmetric + np.eye(len(symmetric)) * tolerance)
    except np.linalg.LinAlgError as error:
        raise CalculationRefused(f"{location}: covariance is not positive semidefinite") from error
    return SavedCovariance.ESTIMATED


def _correlation_matrix(matrix: np.ndarray, location: str, *, saved: bool) -> np.ndarray | None:
    variances = np.diag(matrix)
    if np.any(variances < 0):
        message = "negative covariance variance" if saved else "expected nonnegative variances"
        raise CalculationRefused(f"{location}: {message}")
    estimated = variances > 0
    if np.any(matrix[~estimated]) or np.any(matrix[:, ~estimated]):
        message = "nonzero covariance for a zero-variance parameter" if saved else "nonzero covariance for a zero variance"
        raise CalculationRefused(f"{location}: {message}")
    if not np.any(estimated):
        return None

    # Compare dimensionless correlations independently of the variance scales.
    scales = np.sqrt(variances[estimated])
    with nullcontext() if saved else np.errstate(over="ignore", invalid="ignore"):
        correlations = (matrix[np.ix_(estimated, estimated)] / scales[:, None]) / scales[None, :]
    if not np.isfinite(correlations).all():
        message = "expected a symmetric covariance matrix" if saved else "expected a positive semidefinite covariance"
        raise CalculationRefused(f"{location}: {message}")
    return correlations


def _require_symmetric_correlations(correlations: np.ndarray, location: str, *, saved: bool) -> None:
    if saved:
        asymmetric = not np.allclose(correlations, correlations.T, rtol=0, atol=_SAVED_CORRELATION_SYMMETRY_TOLERANCE)
        message = "expected a symmetric covariance matrix"
    else:
        asymmetric = np.any(np.abs(correlations - correlations.T) > _NORMALIZATION_ERROR)
        message = "expected a symmetric covariance"
    if asymmetric:
        raise CalculationRefused(f"{location}: {message}")


def propagate_covariance(gradient, covariance, location: str) -> np.ndarray:
    """Propagate one source and resolve cancellation in the represented input values."""
    gradient = np.atleast_2d(np.asarray(gradient, dtype=np.float64))
    covariance = np.asarray(covariance, dtype=np.float64)
    if not np.isfinite(gradient).all() or not np.isfinite(covariance).all():
        raise CalculationRefused(f"{location}: expected finite covariance and derivatives")
    absolute_gradient = np.abs(gradient)
    absolute_covariance = np.abs(covariance)
    if _products_can_underflow(absolute_gradient, absolute_covariance):
        return _exact_covariance(gradient, covariance, location)
    with np.errstate(over="ignore", invalid="ignore"):
        product = (gradient @ covariance) @ gradient.T
        magnitude = (absolute_gradient @ absolute_covariance) @ absolute_gradient.T
    uncertain = _roundoff_sensitive(product, magnitude, 2 * gradient.shape[1])
    if uncertain.any():
        _resolve_cancellation(product, uncertain, gradient, covariance, location)
    try:
        return _checked_propagation(product, location)
    except CalculationRefused:
        # A cancelled diagonal can be positive yet too small for an off-diagonal
        # that was well resolved. Recompute the whole covariance before refusing.
        return _exact_covariance(gradient, covariance, location)


def compose_derivatives(outer, inner, location: str, *, direct=None) -> np.ndarray:
    """Apply the chain rule, resolving cancellation before propagating covariance."""
    outer, inner, direct = _derivative_inputs(outer, inner, direct, location)
    product, magnitude, operations, underflow = _derivative_product(outer, inner, direct)
    uncertain = _roundoff_sensitive(product, magnitude, operations)
    if underflow:
        uncertain[:] = True
    for row, column in np.argwhere(uncertain):
        total = _exact_dot(outer[row], inner[:, column])
        if direct is not None:
            total += Fraction(direct[row, column])
        product[row, column] = _rounded_derivative(total, location)
    return product


def _derivative_inputs(outer, inner, direct, location):
    outer = np.atleast_2d(np.asarray(outer, dtype=np.float64))
    inner = np.asarray(inner, dtype=np.float64)
    if not np.isfinite(outer).all() or not np.isfinite(inner).all():
        raise CalculationRefused(f"{location}: expected finite derivatives")
    if direct is not None:
        direct = np.broadcast_to(np.asarray(direct, dtype=np.float64), (len(outer), inner.shape[1]))
        if not np.isfinite(direct).all():
            raise CalculationRefused(f"{location}: expected finite derivatives")
    return outer, inner, direct


def _derivative_product(outer, inner, direct):
    absolute_outer = np.abs(outer)
    absolute_inner = np.abs(inner)
    operations = outer.shape[1]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        product = outer @ inner
        magnitude = absolute_outer @ absolute_inner
        if direct is not None:
            product += direct
            magnitude += np.abs(direct)
            operations += 1
    underflow = _binary_products_can_underflow(_minimum_nonzero(absolute_outer), _minimum_nonzero(absolute_inner))
    return product, magnitude, operations, underflow


def _exact_dot(left, right):
    return sum(Fraction(a) * Fraction(b) for a, b in zip(left, right) if a and b)


def _rounded_derivative(value, location):
    try:
        return float(value)
    except OverflowError as error:
        raise CalculationRefused(f"{location}: composed derivatives are not finite") from error


@dataclass(frozen=True)
class DerivativeComposition:
    """A product and sum retained with their inputs for a later chain-rule step."""

    value: np.ndarray
    error: np.ndarray
    left: np.ndarray
    right: np.ndarray
    direct: np.ndarray

    def compose(self, outer, location: str) -> np.ndarray:
        """Apply the last derivative without treating previous rounding as input data."""
        outer = np.atleast_2d(np.asarray(outer, dtype=np.float64))
        if not np.isfinite(outer).all():
            raise CalculationRefused(f"{location}: expected finite derivatives")
        result, magnitude, operations, underflow = _derivative_product(outer, self.value, None)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            absolute = np.abs(outer)
            # The output accumulates each intermediate entry's error as well
            # as the roundoff from the final dot product.
            inherited = absolute @ self.error
            inherited = np.where(inherited != 0,
                                 np.nextafter(inherited + _roundoff_bound(inherited, operations), np.inf), 0.)
            if _binary_products_can_underflow(_minimum_nonzero(absolute), _minimum_nonzero(self.error)):
                support = (absolute != 0) @ (self.error != 0)
                inherited += support * (operations * _MIN_SUBNORMAL)
            bound = np.nextafter(_roundoff_bound(magnitude, operations) + inherited, np.inf)
        uncertain = (_roundoff_sensitive(result, magnitude, operations)
                     | ((inherited > 0) & (np.abs(result) <= bound)) | ~np.isfinite(bound))
        if underflow:
            uncertain[:] = True
        previous = None
        for row, column in np.argwhere(uncertain):
            if row != previous:
                previous = row
                indices = np.flatnonzero(outer[row])
                weights = tuple(Fraction(outer[row, index]) for index in indices)
                by_left = [_exact_dot(weights, self.left[indices, axis])
                           for axis in range(self.left.shape[1])]
            total = _exact_dot(by_left, self.right[:, column])
            total += _exact_dot(weights, self.direct[indices, column])
            result[row, column] = _rounded_derivative(total, location)
        return result


def prepare_derivative_composition(left, right, direct, location: str):
    """Retain active coordinates and bound the error of the intermediate product and sum."""
    left, right, direct = _derivative_inputs(left, right, direct, location)
    product, magnitude, operations, underflow = _derivative_product(left, right, direct)
    uncertain = _roundoff_sensitive(product, magnitude, operations)
    error = np.where(magnitude != 0, np.nextafter(_roundoff_bound(magnitude, operations), np.inf), 0.)
    if underflow:
        uncertain[:] = True
    rounded_to_zero = np.zeros(product.shape[1], dtype=bool)
    for row, column in np.argwhere(uncertain):
        exact = _exact_dot(left[row], right[:, column]) + Fraction(direct[row, column])
        try:
            rounded = float(exact)
        except OverflowError:
            product[row, column] = np.inf if exact > 0 else -np.inf
            error[row, column] = np.inf
        else:
            product[row, column] = rounded
            loss = abs(exact - Fraction(rounded))
            error[row, column] = np.nextafter(float(loss), np.inf) if loss else 0
            if not rounded and exact:
                rounded_to_zero[column] = True
    # A later derivative can amplify a response below binary64's range.
    columns = np.flatnonzero(np.any(product, axis=0) | rounded_to_zero)
    selection = DerivativeComposition(product[:, columns], error[:, columns], left, right[:, columns], direct[:, columns])
    return selection, columns


def propagate_variances(gradient, covariance, location: str, *, derivative_rows=None) -> np.ndarray:
    """Propagate scalar variances, optionally composing derivatives one batch at a time."""
    gradient = np.atleast_2d(np.asarray(gradient, dtype=np.float64))
    covariance = np.asarray(covariance, dtype=np.float64)
    column_bounds, minimum_covariance = _column_magnitudes(covariance, location)
    variances = np.empty(len(gradient))
    for start in range(0, len(gradient), _VARIANCE_BATCH):
        stop = min(start + _VARIANCE_BATCH, len(gradient))
        selected = slice(start, stop)
        rows = gradient[selected] if derivative_rows is None else derivative_rows(selected)
        absolute = np.abs(rows)
        if not np.isfinite(absolute).all():
            raise CalculationRefused(f"{location}: expected finite covariance and derivatives")
        minimum = _minimum_nonzero(absolute)
        if _binary_products_can_underflow(minimum, minimum_covariance):
            affected = range(len(rows))
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                values = np.einsum("ij,ij->i", rows @ covariance, rows)
                # Bound each sum of absolute terms by replacing the left
                # derivative by its largest magnitude before summing columns.
                bounds = absolute.max(axis=1, initial=0) * (absolute @ column_bounds)
            variances[start:stop] = values
            uncertain = _roundoff_sensitive(values, bounds, 2 * gradient.shape[1] + 1)
            affected = np.flatnonzero(uncertain | (values < 0))
        pairs = ((index, index) for index in affected)
        for index, _, exact in _exact_entries(rows, covariance, pairs, location):
            variances[start + index] = exact
    if np.any(variances < 0):
        raise CalculationRefused(f"{location}: expected nonnegative propagated variances")
    return variances


def _column_magnitudes(covariance, location):
    """Find the column sums of absolute values with bounded temporary storage."""
    bounds = np.empty(len(covariance))
    minimum = np.inf
    for start in range(0, len(covariance), _VARIANCE_BATCH):
        selected = slice(start, start + _VARIANCE_BATCH)
        absolute = np.abs(covariance[:, selected])
        if not np.isfinite(absolute).all():
            raise CalculationRefused(f"{location}: expected finite covariance and derivatives")
        minimum = min(minimum, _minimum_nonzero(absolute))
        with np.errstate(over="ignore"):
            bounds[selected] = absolute.sum(axis=0)
    return bounds, minimum


def _roundoff_sensitive(product, magnitude, operations):
    """Find values not resolved by the usual dot-product forward error bound."""
    bound = _roundoff_bound(magnitude, operations)
    return (~np.isfinite(product) | ~np.isfinite(magnitude) | ((magnitude > 0) & (np.abs(product) <= bound)))


def _roundoff_bound(magnitude, operations):
    # The sum of absolute terms is itself rounded, so include its error too.
    error = operations * _UNIT_ROUNDOFF
    gamma = np.nextafter(error / np.nextafter(1 - error, 0), np.inf)
    coefficient = np.nextafter(gamma / np.nextafter(1 - gamma, 0), np.inf)
    return np.nextafter(coefficient * magnitude, np.inf)


def _minimum_nonzero(values):
    return np.min(values, where=values != 0, initial=np.inf)


def _products_can_underflow(gradient, covariance):
    """Detect when multiplying represented values could reach the subnormal range."""
    return _binary_products_can_underflow(_minimum_nonzero(gradient), _minimum_nonzero(covariance))


def _binary_products_can_underflow(min_gradient, min_covariance):
    if not np.isfinite(min_gradient) or not np.isfinite(min_covariance):
        return False
    # Every represented binary64 value with exponent e is a multiple of
    # 2**(e - 53). Sums preserve that spacing even if terms nearly cancel.
    gradient_exponent = frexp(min_gradient)[1] - (_BINARY64.nmant + 1)
    covariance_exponent = frexp(min_covariance)[1] - (_BINARY64.nmant + 1)
    first = gradient_exponent + covariance_exponent
    return min(first, first + gradient_exponent) < _BINARY64.minexp


def _exact_covariance(gradient, covariance, location):
    size = len(gradient)
    product = np.empty((size, size))
    _resolve_cancellation(product, np.ones((size, size), dtype=bool), gradient, covariance, location)
    return _checked_propagation(product, location)


def _checked_propagation(product, location):
    result = np.triu(product) + np.triu(product, 1).T
    if np.any(np.diag(result) < 0):
        raise CalculationRefused(f"{location}: expected nonnegative propagated variances")
    if len(result) > 1:
        require_positive_covariance(result, location)
    return result


def _resolve_cancellation(product, uncertain, gradient, covariance, location):
    """Re-evaluate affected elements exactly, then round once to binary64."""
    pairs = np.argwhere(np.triu(uncertain))
    for first, second, value in _exact_entries(gradient, covariance, pairs, location):
        product[first, second] = value


def _exact_entries(gradient, covariance, pairs, location):
    """Evaluate selected covariance entries with one final rounding to binary64."""
    @lru_cache(maxsize=8)
    def derivative(index):
        row = gradient[index]
        return tuple((column, Fraction(row[column])) for column in np.flatnonzero(row))

    previous = None
    for first, second in pairs:
        if first != previous:
            previous = first
            left = derivative(first)
            weighted = {}
        value = 0
        for column, right in derivative(second):
            if column not in weighted:
                weighted[column] = sum(coefficient * Fraction(covariance[index, column])
                                       for index, coefficient in left if covariance[index, column] != 0)
            value += weighted[column] * right
        try:
            yield first, second, float(value)
        except OverflowError as error:
            raise CalculationRefused(f"{location}: propagated covariance is not finite") from error
