"""Reject unsupported representations of catalogue commands and split history."""

from cloudet.data.records import UnsupportedRecord


RESTORE_SPLIT = "catalogue.undo_split"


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


def require_current_catalogue_difference(changes):
    """Check each saved side of a catalogue's edit history difference."""
    edits = changes.get("edits") if isinstance(changes, dict) else None
    if isinstance(edits, dict):
        for entries in edits.values():
            require_current_catalogue_edits(entries)


def require_current_split_restore(values):
    """Require restoration to refer to its previously recorded split operation."""
    split = values.get("split")
    if "receipt" in values or not isinstance(split, str) or not split.strip():
        raise UnsupportedRecord("A split restoration must refer to its original operation without an embedded receipt.")
