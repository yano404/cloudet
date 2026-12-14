"""Apply saved face restrictions to the original scan vertices."""

from collections import defaultdict
from dataclasses import replace

import numpy as np

from cloudet.data.files import capture_reads, content_digest, json_digest
from cloudet.data.object_faces import Source
from cloudet.data.survey.source_vertices import recorded_source_vertices


def restricted_face(root, face, *, vertices=recorded_source_vertices):
    """Apply the operator's scan, part and range decisions to a working face."""
    choices = face.decisions
    sources = [source for source in face.sources
               if source.kind != "mark" or source.region is None or source.region.size]
    if not choices.affects_fit():
        return face if len(sources) == len(face.sources) else replace(face, sources=sources)
    scope = None if choices.scope is None else _index_by_scan(choices.scope)
    removed = _index_by_scan(source for source, _ in choices.excluded_regions)
    selected, unchanged = defaultdict(list), []
    with capture_reads() as records:
        for source in sources:
            scan = source.scan
            if scan in choices.excluded_scans or source.mark_key in choices.excluded_marks:
                continue
            if scope is None and scan not in removed:
                unchanged.append(source)
                continue
            if scope is not None and scan not in scope:
                continue
            rows = vertices(root, source, records)
            if scope is not None:
                rows = np.intersect1d(rows, scope[scan])
            if scan in removed:
                rows = np.setdiff1d(rows, removed[scan])
            if len(rows):
                selected[scan].append(rows)
    combined = [Source("pick", scan, region=np.concatenate(parts)) for scan, parts in selected.items()]
    retained = face.photo if scope is None else tuple(name for name in face.photo if name in choices.scope_photo)
    return replace(face, sources=[*unchanged, *combined], photo=retained)


def _index_by_scan(sources):
    regions = defaultdict(list)
    for source in sources:
        if source.region is not None:
            regions[source.scan].append(source.region)
    return {scan: np.unique(np.concatenate(parts)) for scan, parts in regions.items()}


def face_vertex_regions(root, face, *, vertices=recorded_source_vertices):
    """Collect the effective original vertices as one region per scan."""
    indices = defaultdict(list)
    with capture_reads() as records:
        for source in face.sources:
            indices[source.scan].append(vertices(root, source, records))
    return tuple(Source("pick", scan, region=np.concatenate(parts)) for scan, parts in indices.items())


def face_point_digest(root, face):
    """Identify the effective scan vertices and photo point names of a fitted face."""
    hashes = {source.scan: content_digest(memoryview(np.ascontiguousarray(source.region, dtype="<i8")))
              for source in face_vertex_regions(root, face)}
    return json_digest({"vertices": hashes, "photo": sorted(set(face.photo) - set(face.excluded_photo))})


def contains_recorded_vertices(root, face, selected, *, vertices=recorded_source_vertices):
    """Check that each selected scan's vertices still belong to this face."""
    scans = {source.scan for source in selected}
    indexed = defaultdict(list)
    with capture_reads() as records:
        for source in face.sources:
            if source.scan in scans:
                indexed[source.scan].append(vertices(root, source, records))
        return all(indexed[source.scan] and np.isin(vertices(root, source, records),
                                                    np.concatenate(indexed[source.scan])).all()
                   for source in selected)
