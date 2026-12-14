"""Move saved scan sources between object faces."""

from cloudet.data.files import project_writer
from cloudet.data.object_face_records import source_to_record
from cloudet.data.object_storage import ANY_OBJECTS_VERSION, load_objects, save_objects
from cloudet.data.operations.catalogue_scan_moves import record_scan_source_move


def move_scan_sources(project, source_face, target_face, *, source_index=None, expected=None,
                      expected_version=ANY_OBJECTS_VERSION):
    """Move one or all scan sources, merging Picks from the same scan."""
    with project_writer(project):
        objects = load_objects(project, expected_version=expected_version)
        source, target = objects.face(source_face), objects.face(target_face)
        if source is target:
            return objects
        if expected is not None and tuple(map(source_to_record, source.sources)) != expected:
            raise ValueError("The selected sources changed. Select them again.")
        selected = tuple(source.sources) if source_index is None else (source.sources[source_index],)
        if selected:
            operation = record_scan_source_move(source, target, selected)
            save_objects(project, objects, action=operation)
        return objects
