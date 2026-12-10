"""Input refusals specific to a survey or a construction."""

from cloudet.core.calculation_errors import CalculationRefused


class InvalidMeasurement(CalculationRefused):
    """The supplied recipe or observations cannot produce the measurement."""


class UnknownGeometry(KeyError, CalculationRefused):
    """A recipe references geometry that has not been defined."""


class WrongGeometryKind(TypeError, CalculationRefused):
    """A recipe operand has a different geometry type from the one it requires."""


class UndefinedDerivative(ArithmeticError, CalculationRefused):
    """The nominal result has no stable first-order uncertainty."""
