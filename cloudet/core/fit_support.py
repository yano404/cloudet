"""Point support of a fitted shape."""

import numpy as np


class FitSupport:
    """Read the number of samples retained by a fit."""

    inlier_mask: np.ndarray

    @property
    def n_inliers(self) -> int:
        """Count the samples retained by the fit."""
        return int(np.count_nonzero(self.inlier_mask))
