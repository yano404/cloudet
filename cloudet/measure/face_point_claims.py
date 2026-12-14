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

    def add_sources(self, face, sources, mark_rows):
        """Reserve the points defined by hand-picked regions and saved Mark fits."""
        for source in sources:
            rows = mark_rows.get(source.mark_key) if source.region is None and source.kind == "mark" else source.region
            self.add(face, source.scan, rows)

    def add(self, face, scan, rows):
        """Reserve these original scan vertices for this face."""
        if rows is not None:
            current = self.indices[scan].get(face)
            self.indices[scan][face] = rows if current is None else np.union1d(current, rows)
