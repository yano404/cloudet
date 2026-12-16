"""Separate a covariance conditional on another set of correlated variables."""

from fractions import Fraction

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.covariance_numerics import require_positive_covariance


_UNIT_ROUNDOFF = np.finfo(float).eps / 2
_MIN_SUBNORMAL = float.fromhex("0x0.0000000000001p-1022")


def conditional_covariance(covariance, cross, observed, location, *, validate=require_positive_covariance):
    """Return the response to the observed errors and the remaining covariance."""
    covariance = np.asarray(covariance, dtype=float)
    cross = np.asarray(cross, dtype=float)
    observed = np.asarray(observed, dtype=float)
    response = np.zeros_like(cross)
    if not np.any(cross):
        validate(covariance, location)
        return response, covariance

    components = tuple(columns for columns in _components(observed) if np.any(cross[:, columns]))
    response_error = np.zeros_like(cross)
    unresolved = np.zeros_like(covariance, dtype=bool)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for columns in components:
            block = observed[np.ix_(columns, columns)]
            right = cross[:, columns].T
            estimate, error = _estimate_response(block, right)
            if error is None:
                active = np.any(right, axis=0)
                unresolved |= np.outer(active, active)
            else:
                response[:, columns] = estimate.T
                response_error[:, columns] = error.T

        conditional, rounding = _product_residual(response, cross.T, covariance)
        solve_error = response_error @ np.abs(cross).T
        total_error = np.nextafter(_upper(solve_error, cross.shape[1]) + rounding, np.inf)
        support = (covariance != 0) | (((response != 0) | (response_error != 0)) @ (cross != 0).T)
        unresolved |= ~np.isfinite(conditional) | ~np.isfinite(total_error)
        unresolved |= support & (np.abs(conditional) <= total_error)

    pairs = np.argwhere(np.triu(unresolved | unresolved.T))
    if len(pairs):
        _resolve_exact(covariance, cross, observed, components, response, conditional, pairs, location)
    try:
        result = _symmetric_upper(conditional)
        validate(result, location)
    except CalculationRefused:
        # Correlations can become inconsistent before any individual diagonal
        # loses its sign. Re-evaluate the whole small output at that boundary.
        all_pairs = np.argwhere(np.tri(len(covariance), dtype=bool).T)
        _resolve_exact(covariance, cross, observed, components, response, conditional, all_pairs, location)
        result = _symmetric_upper(conditional)
        validate(result, location)
    return response, result


def _components(covariance):
    """Yield independent coordinate sets in the observed covariance's nonzero pattern."""
    unvisited = np.ones(len(covariance), dtype=bool)
    for first in range(len(covariance)):
        if not unvisited[first]:
            continue
        columns = [first]
        unvisited[first] = False
        for column in columns:
            if not np.any(unvisited):
                break
            neighbours = np.flatnonzero(unvisited & (covariance[column] != 0))
            unvisited[neighbours] = False
            columns.extend(neighbours)
        yield np.asarray(columns)


def _upper(value, operations):
    """Upper bound for rounded nonnegative sums and products."""
    numerator = np.nextafter(value + operations * _MIN_SUBNORMAL, np.inf)
    denominator = np.nextafter(1 - _gamma(operations), 0)
    return np.nextafter(numerator / denominator, np.inf)


def _gamma(operations):
    error = operations * _UNIT_ROUNDOFF
    return np.nextafter(error / np.nextafter(1 - error, 0), np.inf)


def _product_residual(left, right, expected):
    """Return expected − left × right and an upper bound on forming that residual."""
    estimate = expected - left @ right
    magnitude = np.abs(expected) + np.abs(left) @ np.abs(right)
    operations = left.shape[1] + 2
    scaled = np.nextafter(_gamma(operations) * _upper(magnitude, operations), np.inf)
    bound = np.nextafter(scaled + operations * _MIN_SUBNORMAL, np.inf)
    return estimate, bound


def _row_norm(matrix):
    return _upper(np.abs(matrix).sum(axis=1), matrix.shape[1]).max(initial=0)


def _inverse_bound(covariance):
    diagonal = np.diag(covariance)
    off_diagonal = np.abs(covariance)
    np.fill_diagonal(off_diagonal, 0)
    margin = np.nextafter(diagonal - _upper(off_diagonal.sum(axis=1), len(covariance)), -np.inf).min()
    if margin > 0:
        # Strict diagonal dominance gives an inverse infinity-norm bound.
        return np.nextafter(1 / margin, np.inf)
    np.linalg.cholesky(covariance)
    identity = np.eye(len(covariance))
    inverse = np.linalg.solve(covariance, identity)
    residual, error = _product_residual(covariance, inverse, identity)
    remainder = np.nextafter(_row_norm(np.abs(residual) + error), np.inf)
    if remainder >= 1 or not np.isfinite(remainder):
        return np.inf
    # With ||I − P Y|| < 1, a Neumann series bounds ||P⁻¹|| by ||Y|| / (1 − ||I − P Y||).
    return np.nextafter(_row_norm(inverse) / np.nextafter(1 - remainder, -np.inf), np.inf)


def _estimate_response(covariance, right):
    try:
        estimate = np.linalg.solve(covariance, right)
        inverse_bound = _inverse_bound(covariance)
    except np.linalg.LinAlgError:
        return None, None
    if not np.isfinite(inverse_bound) or not np.isfinite(estimate).all():
        return None, None
    residual, error = _product_residual(covariance, estimate, right)
    size = np.nextafter((np.abs(residual) + error).max(axis=0), np.inf)
    bound = np.nextafter(inverse_bound * size, np.inf)
    bound[~np.any(right, axis=0)] = 0
    return estimate, np.broadcast_to(bound, estimate.shape)


def _symmetric_upper(matrix):
    return np.triu(matrix) + np.triu(matrix, 1).T


def _resolve_exact(covariance, cross, observed, components, response, conditional, pairs, location):
    poses = np.unique(pairs)
    entries = {(i, j): Fraction(covariance[i, j]) for i, j in pairs}
    for columns in components:
        active = set(poses[np.any(cross[np.ix_(poses, columns)], axis=1)])
        used_pairs = [(i, j) for i, j in entries if i in active and j in active]
        if not used_pairs:
            continue
        active = np.unique(used_pairs)
        right = cross[np.ix_(active, columns)]
        solutions = _solve_exact(observed[np.ix_(columns, columns)], right.T, location)
        exact_response = dict(zip(active, zip(*solutions)))
        try:
            for pose, solution in exact_response.items():
                response[pose, columns] = tuple(float(value) for value in solution)
            for i, j in used_pairs:
                entries[i, j] -= sum(Fraction(value) * weight
                                     for value, weight in zip(cross[i, columns], exact_response[j]) if value)
        except OverflowError as error:
            raise CalculationRefused(f"{location}: expected finite conditional covariance and response") from error
    for (i, j), value in entries.items():
        if i == j and value < 0:
            raise CalculationRefused(f"{location}: negative covariance variance")
        try:
            conditional[i, j] = float(value)
        except OverflowError as error:
            raise CalculationRefused(f"{location}: expected finite conditional covariance") from error


def _solve_exact(covariance, right, location):
    """Solve one positive definite block using the represented inputs exactly."""
    rows = [[Fraction(value) for value in (*left, *rhs)] for left, rhs in zip(covariance, right)]
    size = len(rows)
    for column in range(size):
        pivot = rows[column][column]
        if pivot <= 0:
            raise CalculationRefused(f"{location}: photo covariance is not positive definite")
        rows[column] = [value / pivot for value in rows[column]]
        for index, row in enumerate(rows):
            if index != column and row[column]:
                rows[index] = [value - row[column] * factor for value, factor in zip(row, rows[column])]
    return [row[size:] for row in rows]
