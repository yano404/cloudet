"""Reject alternate saved representations of catalogue splits and restoration."""

from cloudet.data.records import UnsupportedRecord


RESTORE_SPLIT = "catalogue.undo_split"


def require_current_catalogue_edits(edits):
    """Reject embedded split history without affecting other catalogue edits."""
    if isinstance(edits, (list, tuple)) and any(
        isinstance(edit, dict) and edit.get("op") in ("split face", "undo split") for edit in edits
    ):
        raise UnsupportedRecord("The object catalogue contains unsupported embedded split history.")


def require_current_split_restore(values):
    """Require restoration to refer to its previously recorded split operation."""
    split = values.get("split")
    if "receipt" in values or "faces" in values or not isinstance(split, str) or not split.strip():
        raise UnsupportedRecord("A split restoration must refer to its original operation without an embedded receipt or face difference.")
