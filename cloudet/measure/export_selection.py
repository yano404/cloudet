"""Identify and carry the export marks of an evaluated survey."""

from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.measure.assembly_rows import assembly_rows, measured_face_rows


def export_choices(record, *, include_helpers=False):
    """List evaluated quantities eligible for a mark in the saved survey."""
    rows = assembly_rows(record, include_helpers=True) if include_helpers else displayed_assembly_rows(record)
    return measured_face_rows(record) + tuple(row for row in rows if row.values)


def displayed_assembly_rows(record, *, solution_label=None):
    """Present normal results and any formerly marked helper so it can be unchecked."""
    shown = assembly_rows(record, solution_label=solution_label)
    if record is None or not record.is_current:
        return shown
    marked = set(record.body["assembly"]["recipe"].get("export") or ())
    extras = marked - {row.identity for row in shown}
    if not extras:
        return shown
    return (*shown, *(row for row in assembly_rows(record, include_helpers=True) if row.identity in extras))


def export_selection(record):
    """Use the recorded marks or default to all visible evaluated quantities."""
    if record is None:
        return ()
    marked = record.body["assembly"]["recipe"].get("export")
    if marked is None:
        return tuple(row.identity for row in export_choices(record))
    return tuple(marked)


def selected_export_rows(record, chosen=None):
    """Resolve each requested identity to its evaluated geometry or dimension."""
    marked = export_selection(record)
    if chosen is None:
        return eligible_export_rows(record, marked)
    rows = eligible_export_rows(record, chosen)
    unchecked = sorted(set(chosen) - set(marked))
    if unchecked:
        raise InvalidMeasurement("Mark these quantities before exporting: " + ", ".join(unchecked))
    return rows


def eligible_export_rows(record, chosen):
    """Resolve a proposed list of marks to evaluated rows."""
    available = {row.identity: row for row in export_choices(record, include_helpers=True)}
    if not chosen:
        raise InvalidMeasurement("Mark at least one measured quantity to export.")
    missing = sorted(set(chosen) - available.keys())
    if missing:
        raise InvalidMeasurement("No measured export item " + ", ".join(missing))
    return tuple(available[name] for name in dict.fromkeys(chosen))


def _export_row_key(row):
    return ("result", row.identity) if row.face_id is None else ("face", row.face_id)


def carry_export_marks(previous, result, *, renamed=None):
    """Keep choices for existing rows and check newly evaluated visible rows."""
    saved = set(export_selection(previous))
    prior_rows = export_choices(previous, include_helpers=True)
    def previous_key(row):
        kind, identity = _export_row_key(row)
        if row.face_id is None and renamed is not None and identity == renamed[0]:
            identity = renamed[1]
        return kind, identity

    available = {previous_key(row) for row in prior_rows}
    marked = {previous_key(row) for row in prior_rows if row.identity in saved}
    visible = {_export_row_key(row) for row in export_choices(result)}
    return [row.identity for row in export_choices(result, include_helpers=True)
            if (key := _export_row_key(row)) in marked or (key in visible and key not in available)]
