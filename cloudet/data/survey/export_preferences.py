"""Remember the current geometry export choices for each adjustment."""

from dataclasses import dataclass
from pathlib import Path

from cloudet.data.files import project_writer
from cloudet.data.records import InvalidRecord, RecordFormat, read_record, write_record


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
