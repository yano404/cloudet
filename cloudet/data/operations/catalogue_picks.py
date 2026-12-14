"""Record exactly the vertices added or replaced by a measured Pick."""

from dataclasses import replace

import numpy as np

from cloudet.data.object_face_records import materialize_source_region, source_from_record, source_to_record
from cloudet.data.object_faces import Face, Source
from cloudet.data.operations.catalogue_scan_moves import append_recorded_scan_source
from cloudet.data.operations.operation_updates import record_operation


PICK_ACTION = "catalogue.pick"
REPLACE_PICK_ACTION = "catalogue.replace_pick"
PICK_COMMANDS = (PICK_ACTION, REPLACE_PICK_ACTION)


def _stored_pick_indices(source):
    return np.empty(0, dtype=np.int64) if source is None or source.region is None else source.region


def _pick_source_order_key(source):
    return source.kind, source.scan, source.plane_id


def record_measured_pick(face, previous, counts, backend, *, created, replacing):
    """Describe the selected vertices that changed the face's existing regions."""
    before = {source.scan: source for source in previous if source.kind == "pick"}
    after = {source.scan: source for source in face.picks()}
    regions, added, removed = {}, [], []
    for scan in dict.fromkeys((*before, *after)):
        earlier, later = _stored_pick_indices(before.get(scan)), _stored_pick_indices(after.get(scan))
        added_rows = np.setdiff1d(later, earlier, assume_unique=True)
        removed_rows = np.setdiff1d(earlier, later, assume_unique=True)
        if len(added_rows):
            added.append(source_to_record(Source("pick", scan, region=added_rows), regions))
        if len(removed_rows):
            removed.append(source_to_record(Source("pick", scan, region=removed_rows), regions))
    values = {"added_sources": added, "removed_sources": removed, "vertex_counts": counts, "compute_backend": backend}
    empty = [scan for scan in after if after[scan].region is not None and not len(after[scan].region)]
    if empty:
        values["retain_empty"] = empty
    targets = (f"face:{face.id}", *(f"scan:{scan}" for scan in counts))
    creations = (f"face:{face.id}",) if created else ()
    if created:
        values["created_face"] = {"name": face.name, "made": face.made}
    if replacing:
        values["source_order"] = list(map(_pick_source_order_key, face.sources))
        values["source_order_face"] = face.id
    kind = REPLACE_PICK_ACTION if replacing else PICK_ACTION
    return record_operation(kind, targets=targets, values=values, creates=creations), regions


def _erase_pick_vertices(face, removed, base, regions, retain_empty):
    prior = next(iter(face.picks(removed.scan)), None)
    if prior is None:
        return
    source = materialize_source_region(prior, base, face.name, regions)
    vertices = np.setdiff1d(_stored_pick_indices(source), removed.region, assume_unique=True)
    if len(vertices) or source.refs or removed.scan in retain_empty:
        face.sources[face.sources.index(prior)] = replace(source, region=vertices, attachment=None)
    else:
        face.sources.remove(prior)


def _restore_pick_source_order(face, source_order):
    order = {tuple(key): index for index, key in enumerate(source_order)}
    ordered = sorted((source for source in face.sources if _pick_source_order_key(source) in order),
                    key=lambda source: order[_pick_source_order_key(source)])
    remaining = iter(ordered)
    face.sources = [next(remaining) if _pick_source_order_key(source) in order else source for source in face.sources]


def apply_measured_pick(objects, operation, face_id, base, regions):
    """Apply the recorded vertices while keeping any independent points on the face."""
    values = operation.values
    if f"face:{face_id}" in operation.creates:
        if objects.allocate_face_id(face_id) != face_id:
            raise ValueError(f"Face {face_id} already exists.")
        created = values["created_face"]
        objects.add_face(Face(face_id, created["name"], made=created["made"]))
    face = objects.face(face_id)
    retain_empty = values.get("retain_empty", ())
    for entry in values["removed_sources"]:
        removed = source_from_record(entry, base, face.name, regions)
        _erase_pick_vertices(face, removed, base, regions, retain_empty)
    for entry in values["added_sources"]:
        source = source_from_record(entry, base, face.name, regions)
        append_recorded_scan_source(face, source, base, regions)
    if values.get("source_order_face") == face.id:
        _restore_pick_source_order(face, values["source_order"])
    if values.get("clear_approval"):
        face.decisions = replace(face.decisions, approved=None)
