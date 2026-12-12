"""The fitted plane coordinates used for display and original-vertex selection."""

from dataclasses import dataclass

import numpy as np

from cloudet.core.residual_maps import align_inplane_frame


@dataclass(frozen=True, eq=False)
class FaceSelectionFrame:
    """Attach one u–v coordinate system to a face in the adopted result."""

    origin: np.ndarray
    u: np.ndarray
    v: np.ndarray
    plane_origin: np.ndarray

    @classmethod
    def at(cls, plane, chart):
        """Keep the estimate's orientation while aligning to its fitted plane."""
        u, v = align_inplane_frame(*chart.axes.T, plane.normal)
        origin = chart.origin
        on_plane = origin - plane.signed_distances(origin) * plane.normal
        return cls(origin, u, v, on_plane)

    def project(self, points):
        """Return the coordinates used to address a cell of the residual map."""
        relative = points - self.origin
        return np.column_stack((relative @ self.u, relative @ self.v))

    def to_world(self, uv):
        """Locate the selection outline on the fitted plane in survey axes."""
        return self.plane_origin + uv[..., 0, None] * self.u + uv[..., 1, None] * self.v
