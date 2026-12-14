"""Move saved scan sources between object faces."""

from cloudet.data.files import project_writer
from cloudet.data.object_face_records import source_to_record
from cloudet.data.object_storage import ANY_OBJECTS_VERSION, load_objects, save_objects
from cloudet.data.records import edit_timestamp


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
        selected = source.sources if source_index is None else [source.sources[source_index]]
        for entry in selected:
            target.append_scan_source(entry)
        source.sources = [entry for entry in source.sources if entry not in selected]
        objects.edits.append({"at": edit_timestamp(), "op": "move scan sources", "target": target_face,
                              "before": source_face, "after": [entry.label() for entry in selected]})
        save_objects(project, objects, action="move_scan_sources")
        return objects
