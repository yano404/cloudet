"""First-order derivatives of scalar and three-vector construction quantities."""

from dataclasses import dataclass

import numpy as np

from cloudet.data.survey.measurement_errors import UndefinedDerivative

DIFFERENTIAL_TOLERANCE = 1e-10  # Rounding allowance when a derivative is identically zero.


@dataclass(frozen=True)
class Differential:
    """A value and its derivative with respect to each input parameter."""

    value: np.ndarray
    jacobian: np.ndarray  # value.shape followed by one input-parameter axis

    @classmethod
    def constant(cls, value, width):
        """Give a fixed value a zero derivative for each input parameter."""
        value = np.asarray(value, dtype=float)
        return cls(value, np.zeros((*value.shape, width)))

    def _coerce(self, other):
        return other if isinstance(other, Differential) else self.constant(other, self.jacobian.shape[-1])

    def __add__(self, other):
        other = self._coerce(other)
        return Differential(self.value + other.value, self.jacobian + other.jacobian)

    __radd__ = __add__

    def __neg__(self):
        return Differential(-self.value, -self.jacobian)

    def __sub__(self, other):
        return self + (-self._coerce(other))

    def __mul__(self, other):
        other = self._coerce(other)
        return Differential(self.value * other.value,
                            self.jacobian * other.value[..., None] + other.jacobian * self.value[..., None])

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self._coerce(other)
        value = self.value / other.value
        derivative = (self.jacobian - value[..., None] * other.jacobian) / other.value[..., None]
        return Differential(value, derivative)

    def aligned(self, nominal):
        """Use the nominal direction convention and value of the geometry layer."""
        nominal = np.asarray(nominal, dtype=float)
        sign = 1 if nominal @ self.value >= 0 else -1
        return Differential(nominal, sign * self.jacobian), sign


def vector_dot(left, right):
    """Differentiate the inner product of two vectors."""
    return Differential(left.value @ right.value, left.value @ right.jacobian + right.value @ left.jacobian)


def vector_cross(left, right):
    """Differentiate the cross product of two three-dimensional vectors."""
    return Differential(np.cross(left.value, right.value),
                        (np.cross(left.jacobian.T, right.value) + np.cross(left.value, right.jacobian.T)).T)


def vector_length(vector):
    """Differentiate the Euclidean length where it has a unique derivative."""
    length = np.linalg.norm(vector.value)
    if length > DIFFERENTIAL_TOLERANCE:
        return Differential(length, vector.value @ vector.jacobian / length)
    if np.max(np.abs(vector.jacobian), initial=0) > DIFFERENTIAL_TOLERANCE:
        raise UndefinedDerivative("uncertainty unavailable at zero length")
    return Differential(length, np.zeros(vector.jacobian.shape[-1]))


def scalar_magnitude(scalar):
    """Differentiate the absolute value where it has a unique derivative."""
    sign = np.sign(scalar.value)
    if abs(scalar.value) < DIFFERENTIAL_TOLERANCE:
        if np.max(np.abs(scalar.jacobian), initial=0) > DIFFERENTIAL_TOLERANCE:
            raise UndefinedDerivative("uncertainty unavailable at the sign change")
        sign = 0
    return Differential(abs(scalar.value), sign * scalar.jacobian)


def angle_differential(sine, cosine, nominal_degrees):
    """Differentiate atan2 in degrees at the nominal angle."""
    denominator = sine.value ** 2 + cosine.value ** 2
    gradient = (cosine.value * sine.jacobian - sine.value * cosine.jacobian) / denominator
    return Differential(np.asarray(nominal_degrees), np.rad2deg(gradient))
