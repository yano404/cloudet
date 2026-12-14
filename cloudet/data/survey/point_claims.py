"""Keep the original scan vertices assigned to distinct measured faces."""

from collections import defaultdict
from dataclasses import replace

import numpy as np

from cloudet.data.object_faces import Source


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


def merge_found_face_sources(face, result, manual_marks, claims):
    """Add acquired sources without taking vertices that another face owns."""
    if result is None or not result.sources:
        return face
    sources = list(face.sources)
    marked = {source.scan for source in sources if source.kind == "mark"}
    picked = {source.scan: index for index, source in enumerate(sources) if source.kind == "pick"}
    found_marks = {source.scan for source in result.sources
                   if source.kind == "mark" and source.mark_key not in manual_marks}
    for source in result.sources:
        scan = source.scan
        if source.kind == "mark":
            if source.mark_key not in manual_marks and scan not in picked:
                sources.append(source)
        elif scan not in marked and scan not in found_marks:
            available = claims.available(face.id, scan, source.region)
            if not len(available):
                continue
            if scan not in picked:
                sources.append(replace(source, region=available))
            else:
                index = picked[scan]
                manual = sources[index]
                if manual.region is not None:
                    joined = np.union1d(manual.region, available)
                    sources[index] = Source("pick", scan, region=joined, refs=manual.refs)
    return replace(face, sources=sources)
