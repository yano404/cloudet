"""Move the recorded scan sources from one face to another."""

from cloudet.data.object_face_records import source_from_record, source_to_record
from cloudet.data.operations.operation_updates import record_operation


MOVE_SCAN_SOURCES = "catalogue.move_scan_sources"


def record_scan_source_move(origin, destination, sources):
    """Move selected sources and retain their original attachment identities."""
    records = tuple(map(source_to_record, sources))
    _move_selected_sources(origin, destination, sources)
    scans = dict.fromkeys(source.scan for source in sources)
    targets = (f"face:{destination.id}", f"face:{origin.id}", *(f"scan:{scan}" for scan in scans))
    return record_operation(MOVE_SCAN_SOURCES, targets=targets,
                            values={"source_face": origin.id, "scan_sources": records})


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
        resolved = _materialized_source(previous, base, face.name, regions)
        face.sources[face.sources.index(previous)] = resolved
        source = _materialized_source(source, base, face.name, regions)
    face.append_scan_source(source)


def _materialized_source(source, base, name, regions):
    if source.region is None and source.attachment is not None:
        return source_from_record(source_to_record(source), base, name, regions)
    return source
