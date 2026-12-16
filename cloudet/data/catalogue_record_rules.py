"""Reject unsupported representations of catalogue commands and split history."""

from cloudet.data.files import json_digest
from cloudet.data.records import InvalidRecord, UnsupportedRecord


RESTORE_SPLIT = "catalogue.undo_split"
LEVEL_SPLIT = "catalogue.apply_split"
REJECT_SPLIT = "catalogue.reject_split"


def require_catalogue_command_values(values):
    """Keep a catalogue command separate from a catalogue input difference."""
    if "faces" in values:
        raise UnsupportedRecord("A catalogue command cannot contain a catalogue face difference.")


def require_current_catalogue_edits(edits):
    """Reject embedded split history without affecting other catalogue edits."""
    if isinstance(edits, (list, tuple)) and any(
        isinstance(edit, dict) and edit.get("op") in ("split face", "undo split") for edit in edits
    ):
        raise UnsupportedRecord("The object catalogue contains unsupported embedded split history.")


def require_current_level_proposal(proposal):
    """Use the proposed levels as the only format for their photo groups."""
    if isinstance(proposal, dict) and "parts" in proposal:
        raise UnsupportedRecord("The level proposal contains an unsupported parts list.")


def _ordered_photo_group(names):
    if isinstance(names, list) and names and all(isinstance(name, str) and name for name in names):
        return sorted(names)
    return None


def require_recorded_level_split(operation):
    """Check the accepted levels against the split's recorded faces and sources."""
    proposal = operation.values.get("proposal")
    require_current_level_proposal(proposal)
    source_error = "The recorded level split has inconsistent original face identities."
    try:
        receipt = operation.values["receipt"]
        source = receipt["target"]
        original = receipt["before"]["original"]["face"]
        original_id = original["id"]
        target, proposed = operation.targets[0], proposal["face"]
    except (IndexError, KeyError, TypeError):
        raise InvalidRecord(source_error) from None
    if (not isinstance(source, str) or not source.strip() or source != original_id or source != proposed
            or target != f"face:{source}"):
        raise InvalidRecord(source_error)
    reason = "The recorded level split does not match its proposed faces and photogrammetry points."
    try:
        levels = proposal["levels"]
        after = receipt["after"]
        faces, parts, records = after["faces"], after["parts"], after["records"]
    except (KeyError, TypeError):
        raise InvalidRecord(reason) from None
    if (not isinstance(levels, list) or not isinstance(faces, list) or not isinstance(parts, list)
            or not isinstance(records, dict) or len(faces) < 2 or len(faces) != len(levels) or len(faces) != len(parts)
            or not all(isinstance(face, str) and face.strip() for face in faces)
            or len({face.casefold() for face in (source, *faces)}) != len(faces) + 1
            or records.keys() != set(faces)
            or operation.creates != tuple(f"face:{face}" for face in faces)):
        raise InvalidRecord(reason)
    if after.get("picks_to") != faces[0]:
        raise InvalidRecord("The recorded level split must assign the scan sources to its first face.")
    sources_error = "The recorded level split has inconsistent scan sources."
    original_sources = original.get("sources")
    if not isinstance(original_sources, list):
        raise InvalidRecord(sources_error)
    for level, part, identity in zip(levels, parts, faces, strict=True):
        record = records[identity]
        if not isinstance(level, dict) or not isinstance(record, dict) or record.get("id") != identity:
            raise InvalidRecord(reason)
        proposed = _ordered_photo_group(level.get("photo"))
        if proposed is None or proposed != _ordered_photo_group(part) or proposed != _ordered_photo_group(record.get("photo")):
            raise InvalidRecord(reason)
        sources = record.get("sources")
        if identity == faces[0]:
            if not isinstance(sources, list) or json_digest(sources) != json_digest(original_sources):
                raise InvalidRecord(sources_error)
        elif sources != []:
            raise InvalidRecord(sources_error)


def require_current_catalogue_proposals(proposals):
    """Check any proposals saved alongside the objects."""
    if isinstance(proposals, (list, tuple)):
        for proposal in proposals:
            require_current_level_proposal(proposal)


def require_current_catalogue_fields(document):
    """Reject unsupported catalogue edits or proposals in a saved snapshot."""
    require_current_catalogue_edits(document.get("edits"))
    require_current_catalogue_proposals(document.get("proposals"))


def require_current_catalogue_difference(changes):
    """Check edits and proposals saved in a catalogue difference."""
    if not isinstance(changes, dict):
        return
    edits = changes.get("edits")
    if isinstance(edits, dict):
        for entries in edits.values():
            require_current_catalogue_edits(entries)
    fields = changes.get("fields")
    if isinstance(fields, dict):
        for side in (fields.get("before"), fields.get("after")):
            if isinstance(side, dict):
                require_current_catalogue_proposals(side.get("proposals"))


def require_current_split_restore(values):
    """Require restoration to refer to its previously recorded split operation."""
    split = values.get("split")
    if "receipt" in values or not isinstance(split, str) or not split.strip():
        raise UnsupportedRecord("A split restoration must refer to its original operation without an embedded receipt.")
