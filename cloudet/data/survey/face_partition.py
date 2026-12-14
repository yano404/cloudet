"""Divide a face using selected original vertices and photo point names."""

from dataclasses import replace

import numpy as np

from cloudet.data.face_decisions import FaceDecisions
from cloudet.data.files import capture_reads
from cloudet.data.survey.source_vertices import recorded_source_vertices


def partition_face(root, current, owned, sibling):
    """Keep the unselected sources on the original face and assign the selected part."""
    sources, clipped_marks = _remaining_partition_sources(root, owned.sources, sibling.sources)
    retained = replace(current, photo=tuple(name for name in current.photo if name not in sibling.photo), sources=[],
                       decisions=replace(current.decisions, approved=None))
    for source in sources:
        retained.append_scan_source(source)
    separated = replace(sibling, decisions=FaceDecisions(excluded_marks=clipped_marks, split_from=current.id))
    return retained, separated


def _remaining_partition_sources(root, ownership, moved):
    selected_by_scan = {source.scan: source.region for source in moved}
    retained, clipped_marks = [], []
    with capture_reads() as records:
        for source in ownership:
            selected = selected_by_scan.get(source.scan)
            if selected is None:
                retained.append(source)
                continue
            rows = recorded_source_vertices(root, source, records)
            keep = rows[~np.isin(rows, selected)]
            if len(keep) == len(rows):
                retained.append(source)
                continue
            if source.mark_key is not None:
                clipped_marks.append(source.mark_key)
            # Even an empty Mark assignment prevents Find from reclaiming the moved rows.
            if len(keep) or source.mark_key is not None:
                retained.append(replace(source, region=keep, attachment=None))
    return retained, tuple(clipped_marks)
