"""Remember the current geometry export choices for each adjustment."""

from dataclasses import dataclass
from pathlib import Path

from cloudet.data.files import project_writer
from cloudet.data.records import InvalidRecord, RecordFormat, read_record, write_record
from cloudet.data.survey.assembly_rows import assembly_rows, measured_face_rows
from cloudet.data.survey.recipe_sources import recipe_row_source


_FORMAT = RecordFormat("cloudet.geometry_export_settings", 1)


@dataclass(frozen=True)
class ExportPreferences:
    """Exceptions to including all visible results and excluding hidden helpers."""

    unchecked: frozenset[tuple[str, ...]] = frozenset()
    included_helpers: frozenset[tuple[str, ...]] = frozenset()


def export_preferences_path(project):
    """Locate the settings independently of measurement outputs and history."""
    return Path(project) / "objects" / "geometry_export_settings.json"


def _read_preferences(project):
    try:
        return read_record(export_preferences_path(project), _FORMAT)["body"]
    except FileNotFoundError:
        return {}


def decode_export_keys(rows):
    """Validate the stable keys used in settings and the result's provenance."""
    lengths = {"face": (2,), "operation": (2, 3), "recipe": (3,)}
    keys = []
    for row in rows:
        if (not isinstance(row, list) or not row or any(not isinstance(part, str) or not part for part in row)
                or len(row) not in lengths.get(row[0], ())):
            raise InvalidRecord("Invalid geometry export identity.")
        keys.append(tuple(row))
    return keys


def read_export_preferences(project, adjustment):
    """Return saved choices, or None when an earlier result may supply them."""
    body = _read_preferences(project).get(adjustment)
    if body is None:
        return None
    if not isinstance(body, dict) or not all(isinstance(body.get(field), list)
                                             for field in ("unchecked", "included_helpers")):
        raise InvalidRecord("Invalid geometry export settings.")
    return ExportPreferences(frozenset(decode_export_keys(body["unchecked"])),
                             frozenset(decode_export_keys(body["included_helpers"])))


def write_export_preferences(project, adjustment, preferences):
    """Save one adjustment's current choices without touching the other entries."""
    with project_writer(project):
        body = _read_preferences(project)
        entry = {"unchecked": [list(key) for key in sorted(preferences.unchecked)],
                 "included_helpers": [list(key) for key in sorted(preferences.included_helpers)]}
        if entry != body.get(adjustment):
            body[adjustment] = entry
            write_record(export_preferences_path(project), _FORMAT, body, root=project)


def row_key(record, row):
    """Identify a measured face or a result of a particular Build operation."""
    if row.face_id is not None:
        return "face", row.face_id
    return record.row_sources.get(row.identity) or recipe_row_source(row.identity, record.recipe_selection)


def revised_export_preferences(record, marked, previous):
    """Update visible choices while remembering those of currently absent rows."""
    marked = set(marked)
    faces = measured_face_rows(record)
    visible = {row.identity: row_key(record, row) for row in faces + assembly_rows(record) if row.values}
    eligible = {row.identity: row_key(record, row)
                for row in faces + assembly_rows(record, include_helpers=True) if row.values}
    unchecked = (previous.unchecked - set(visible.values())) | {key for identity, key in visible.items() if identity not in marked}
    helpers = (previous.included_helpers - set(eligible.values())) | {
        eligible[identity] for identity in marked - visible.keys() if identity in eligible
    }
    return ExportPreferences(frozenset(unchecked), frozenset(helpers))
