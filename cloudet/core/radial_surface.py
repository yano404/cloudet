"""Distances and diameter shared by radially fitted shapes."""

from abc import ABC, abstractmethod

import numpy as np


class RadialSurface(ABC):
    """A shape whose signed residual is a radial distance minus its radius."""

    diameter_mm: float

    @staticmethod
    def checked_diameter(value) -> float:
        """Require a positive finite diameter in millimetres."""
        diameter = float(value)
        if not np.isfinite(diameter) or diameter <= 0.0:
            raise ValueError("diameter_mm must be finite and > 0")
        return diameter

    @property
    def radius_mm(self) -> float:
        """Return the radius in millimetres."""
        return 0.5 * self.diameter_mm

    @abstractmethod
    def residuals(self, points: np.ndarray) -> np.ndarray:
        """Return signed radial distances in the shape's fitting coordinates."""
        raise NotImplementedError

    def distances(self, points: np.ndarray) -> np.ndarray:
        """Return the magnitudes of the shape's radial residuals."""
        return np.abs(self.residuals(points))
