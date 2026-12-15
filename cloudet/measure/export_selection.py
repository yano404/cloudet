"""Select evaluated geometry using the current project export settings."""

from cloudet.data.survey.export_preferences import ExportPreferences
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.recipe_sources import recipe_row_source
from cloudet.measure.assembly_rows import assembly_rows, measured_face_rows


def export_choices(record, *, include_helpers=False):
    """List evaluated quantities eligible for a mark in the saved survey."""
    rows = assembly_rows(record, include_helpers=True) if include_helpers else displayed_assembly_rows(record)
    return measured_face_rows(record) + tuple(row for row in rows if row.values)


def displayed_assembly_rows(record, *, solution_label=None):
    """Include any marked helper so the operator can uncheck it."""
    shown = assembly_rows(record, solution_label=solution_label)
    if record is None or not record.is_current:
        return shown
    helpers = export_preferences(record).included_helpers
    if not helpers:
        return shown
    shown_ids = {row.identity for row in shown}
    return (*shown, *(row for row in assembly_rows(record, include_helpers=True)
                      if row.identity not in shown_ids and row_key(record, row) in helpers))


def row_key(record, row):
    """Identify a measured face or a result of a particular Build operation."""
    if row.face_id is not None:
        return "face", row.face_id
    return record.row_sources.get(row.identity) or recipe_row_source(row.identity, record.recipe_selection)


def export_preferences(record):
    """Use settings, or interpret marks stored in an earlier result."""
    if record.export_preferences is not None:
        return record.export_preferences
    marked = record.body["assembly"]["recipe"].get("export")
    return ExportPreferences() if marked is None else revised_export_preferences(record, marked, ExportPreferences())


def revised_export_preferences(record, marked, previous):
    """Update visible choices while remembering those of currently absent rows."""
    marked = set(marked)
    visible = {row.identity: row_key(record, row)
               for row in measured_face_rows(record) + assembly_rows(record) if row.values}
    eligible = {row.identity: row_key(record, row) for row in export_choices(record, include_helpers=True)}
    unchecked = (previous.unchecked - set(visible.values())) | {key for identity, key in visible.items() if identity not in marked}
    helpers = (previous.included_helpers - set(eligible.values())) | {
        eligible[identity] for identity in marked - visible.keys() if identity in eligible
    }
    return ExportPreferences(frozenset(unchecked), frozenset(helpers))


def export_selection(record):
    """Return the checked rows in display order."""
    if record is None:
        return ()
    unchecked = export_preferences(record).unchecked
    return tuple(row.identity for row in export_choices(record) if row_key(record, row) not in unchecked)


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
