"""Refusals whose cause can be corrected in the calculation inputs."""


class CalculationRefused(ValueError):
    """A known condition that prevents a calculation from producing a result."""


class SurfaceExtractionRefused(CalculationRefused):
    """The points near the pick cannot seed a connected surface."""


class DegenerateGeometry(CalculationRefused):
    """The geometry does not uniquely determine the requested result."""
