"""Move the recorded scan sources from one face to another."""

from dataclasses import replace

from cloudet.data.face_decisions import FaceExclusion
from cloudet.data.object_face_records import materialize_source_region, source_from_record, source_to_record
from cloudet.data.operations.inspection_commands import MOVE_MEASURED_POINTS
from cloudet.data.operations.operation_updates import record_operation


MOVE_SCAN_SOURCES = "catalogue.move_scan_sources"
SCAN_MOVE_COMMANDS = (MOVE_SCAN_SOURCES, MOVE_MEASURED_POINTS)


def record_scan_source_move(origin, destination, sources):
    """Move selected sources and retain their original attachment identities."""
    records = tuple(map(source_to_record, sources))
    _move_selected_sources(origin, destination, sources)
    scans = dict.fromkeys(source.scan for source in sources)
    targets = (f"face:{destination.id}", f"face:{origin.id}", *(f"scan:{scan}" for scan in scans))
    return record_operation(MOVE_SCAN_SOURCES, targets=targets,
                            values={"source_face": origin.id, "scan_sources": records})


def record_measured_point_move(origin, target, sources, selected, support):
    """Move the fitted sources and keep the exact vertices that justified the move."""
    reason = f"Moved to {target.name}"
    _move_fitted_sources(origin, target, sources, reason=reason)
    targets = (f"face:{target.id}", f"face:{origin.id}", *(f"scan:{source.scan}" for source in selected))
    regions = dict(support.regions)
    values = {"source_face": origin.id, "reason": reason, "mark_support": support.records,
              "scan_sources": tuple(source_to_record(source, regions) for source in sources),
              "selected_vertices": tuple(source_to_record(source, regions) for source in selected)}
    return record_operation(MOVE_MEASURED_POINTS, targets=targets, values=values), regions


def apply_measured_point_move(objects, destination, values, base, regions):
    """Replay the recorded fitted sources without acquiring or fitting the face again."""
    origin, target = objects.face(values["source_face"]), objects.face(destination)
    if origin is target:
        raise ValueError("Choose a different face.")
    sources = tuple(source_from_record(record, base, origin.name, regions, listing=True)
                    for record in values["scan_sources"])
    _move_fitted_sources(origin, target, sources, reason=values["reason"], base=base, regions=regions)


def require_moved_mark_planes(face, values):
    """Keep a measured move tied to its original Mark references."""
    marks = {(source["scan"], source["plane_id"]) for source in values["scan_sources"] if source["kind"] == "mark"}
    if not marks <= {source.mark_key for source in face.sources}:
        raise ValueError(f"{face.name} does not contain the Mark planes recorded by this move.")


def _move_fitted_sources(origin, target, sources, *, reason, base=None, regions=None):
    moved_marks, removed = set(), []
    for source in sources:
        append_recorded_scan_source(target, source, base, regions)
        if source.mark_key is not None:
            moved_marks.add(source.mark_key)
        elif source.region is not None or source.attachment is not None:
            removed.append((source, FaceExclusion(reason)))
    origin.sources = [source for source in origin.sources if source.mark_key not in moved_marks]
    decisions = origin.decisions
    origin.decisions = replace(
        decisions, excluded_regions=(*decisions.excluded_regions, *removed),
        excluded_marks=tuple(dict.fromkeys((*decisions.excluded_marks, *sorted(moved_marks)))), approved=None,
    )
    target.decisions = replace(target.decisions, approved=None)


def apply_scan_source_move(objects, destination, values, base, regions):
    """Reapply the move only while the original face still owns those sources."""
    origin = objects.face(values["source_face"])
    target = objects.face(destination)
    if origin is target:
        raise ValueError("Choose a different face.")
    expected = values["scan_sources"]
    sources = tuple(source for source in origin.sources if source_to_record(source) in expected)
    if len(sources) != len(expected):
        raise ValueError("The selected scan sources have changed.")
    _move_selected_sources(origin, target, sources, base=base, regions=regions)


def _move_selected_sources(origin, target, sources, *, base=None, regions=None):
    for source in sources:
        append_recorded_scan_source(target, source, base, regions)
    origin.sources = [source for source in origin.sources if source not in sources]


def append_recorded_scan_source(face, source, base, regions):
    """Load vertex arrays only when the receiving face already has a Pick to merge."""
    previous = next(iter(face.picks(source.scan)), None) if source.kind == "pick" else None
    if previous is not None:
        resolved = materialize_source_region(previous, base, face.name, regions)
        face.sources[face.sources.index(previous)] = resolved
        source = materialize_source_region(source, base, face.name, regions)
    face.append_scan_source(source)
