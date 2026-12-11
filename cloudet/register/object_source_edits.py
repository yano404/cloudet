"""Move saved scan sources between object faces."""

import numpy as np

from cloudet.data.files import project_writer
from cloudet.data.object_faces import Source
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.records import edit_timestamp


def move_scan_sources(project, source_face, target_face, *, source_index=None, expected=None):
    """Move one or all scan sources, merging Picks from the same scan."""
    with project_writer(project):
        objects = load_objects(project)
        source, target = objects.face(source_face), objects.face(target_face)
        if source is target:
            return objects
        if expected is not None and (tuple(source.sources) != expected or
                                     any(not np.array_equal(old.region, current.region)
                                         for old, current in zip(expected, source.sources))):
            raise ValueError("The selected sources changed. Select them again.")
        selected = source.sources if source_index is None else [source.sources[source_index]]
        for entry in selected:
            _append_source(target, entry)
        source.sources = [entry for entry in source.sources if entry not in selected]
        objects.edits.append({"at": edit_timestamp(), "op": "move scan sources", "target": target_face,
                              "before": source_face, "after": [entry.label() for entry in selected]})
        save_objects(project, objects)
        return objects


def _append_source(target, source):
    previous = next(iter(target.picks(source.scan)), None) if source.kind == "pick" else None
    if previous is None:
        target.sources.append(source)
        return
    regions = [part.region for part in (previous, source) if part.region is not None]
    region = np.unique(np.concatenate(regions)) if regions else None
    refs = tuple(dict.fromkeys((*previous.refs, *source.refs)))
    target.sources[target.sources.index(previous)] = Source("pick", source.scan, region=region, refs=refs)
