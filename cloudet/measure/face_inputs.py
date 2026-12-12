"""Combine an adjustment's found regions with the faces edited by the operator."""

from dataclasses import replace

import numpy as np

from cloudet.data.face_acquisition import load_face_acquisition
from cloudet.data.object_faces import Source


def measured_faces(root, solution, objects):
    """Supply automatic regions at calculation time without touching saved objects."""
    pairs = objects.faces()
    acquisition = load_face_acquisition(root, solution)
    if acquisition is None:
        return pairs
    manual_marks = {source.mark_key for _, face in pairs for source in face.sources if source.kind == "mark"}
    return [(owner, _with_found_sources(face, acquisition.faces.get(face.id), manual_marks)) for owner, face in pairs]


def _with_found_sources(face, result, manual_marks):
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
            if scan not in picked:
                sources.append(source)
            else:
                index = picked[scan]
                manual = sources[index]
                if manual.region is not None:
                    joined = np.union1d(manual.region, source.region)
                    sources[index] = Source("pick", scan, region=joined, refs=manual.refs)
    return replace(face, sources=sources)
