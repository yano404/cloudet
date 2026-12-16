"""Read the project records used as evidence for an operation."""

from pathlib import Path, PurePosixPath

from cloudet.data.formats import (
    EDGES, EXCLUSIONS, MARKERS, MATCHES, OBJECTS, PHOTOGRAMMETRY, REFERENCES, SCANS, SETTINGS, TRANSFORMS,
    read_validated_record,
)
from cloudet.data.photogrammetry import photogrammetry_from_payload


_INPUT_RECORDS = {
    "scans": ("scans.json", SCANS),
    "markers": ("registration/markers.json", MARKERS),
    "overlaps": ("registration/edges/index.json", EDGES),
    "photogrammetry": ("registration/photogrammetry.json", PHOTOGRAMMETRY),
    "photogrammetry_matches": ("registration/photogrammetry_matches.json", MATCHES),
    "settings": ("settings.json", SETTINGS),
    "references": ("objects/references.json", REFERENCES),
    "photo_objects": ("objects/objects.json", OBJECTS),
    "edge_exclusions": ("registration/excluded_edges.json", EXCLUSIONS),
}

# Overlaps are tracked as an index and a folder of attachments.
INPUTS = {role: PurePosixPath(path).parent.as_posix() if role == "overlaps" else path
          for role, (path, _) in _INPUT_RECORDS.items()}

_CALCULATION_FORMATS = {path: kind for role, (path, kind) in _INPUT_RECORDS.items() if role != "edge_exclusions"}
_REGISTER_SEED = ("scans", "markers", "references", "settings", "photogrammetry", "photogrammetry_matches",
                  "edge_exclusions")
_STORED_FINGERPRINT_FIELDS = {"scans", "photo_objects", "settings"}


def read_calculation_record(root, relative, contents, *, measurement):
    """Read the current decoded fields of a known calculation input from captured bytes."""
    kind = _CALCULATION_FORMATS.get(relative)
    if kind is None and measurement and relative.startswith("registration/transforms") and relative.endswith(".json"):
        kind = TRANSFORMS
    if kind is None:
        return None
    _, values = read_validated_record(Path(root) / relative, kind, contents=contents)
    return kind, values


def read_register_seed_records(root):
    """Read the present Register inputs that are copied into a new history."""
    records = {}
    for role in _REGISTER_SEED:
        relative, kind = _INPUT_RECORDS[role]
        path = root / relative
        if path.is_file():
            _, values = read_validated_record(path, kind)
            records[kind.name] = values
    return records


def read_fingerprint_fields(path, role, contents):
    """Validate a fingerprint input and return stored fields when its values are hashed."""
    if role == "overlaps" or role not in _INPUT_RECORDS:
        return {}
    _, kind = _INPUT_RECORDS[role]
    document, values = read_validated_record(path, kind, contents=contents)
    if kind is PHOTOGRAMMETRY:
        photogrammetry_from_payload(path, values)
    if role in _STORED_FINGERPRINT_FIELDS:
        return {**document["body"], "version": document["version"], "units": document["units"]}
    return {}
