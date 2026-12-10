"""Refusals whose cause can be corrected in the calculation inputs."""


class CalculationRefused(ValueError):
    """A known condition that prevents a calculation from producing a result."""


class DegenerateGeometry(CalculationRefused):
    """The geometry does not uniquely determine the requested result."""
