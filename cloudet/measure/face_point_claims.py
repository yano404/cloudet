"""Keep the original scan vertices assigned to distinct measured faces."""

from collections import defaultdict

import numpy as np


class FacePointClaims:
    """Prevent automatic searches from taking the same vertices for different faces."""

    def __init__(self):
        self.indices = defaultdict(dict)

    def available(self, face, scan, rows):
        """Retain original vertices not already held by another face."""
        occupied = [points for owner, points in self.indices[scan].items() if owner != face]
        if not occupied:
            return rows
        return rows[~np.isin(rows, np.concatenate(occupied))]

    def add(self, face, scan, rows):
        """Reserve these original scan vertices for this face."""
        if rows is not None:
            current = self.indices[scan].get(face)
            self.indices[scan][face] = rows if current is None else np.union1d(current, rows)
