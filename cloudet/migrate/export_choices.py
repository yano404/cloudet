"""Move earlier survey export marks into the current project settings."""

from dataclasses import dataclass, field

from cloudet.data.files import read_bytes
from cloudet.data.project_updates import project_update
from cloudet.data.records import InvalidRecord
from cloudet.data.survey.export_preferences import (
    ExportPreferences, export_preferences_path, read_export_preferences, revised_export_preferences,
    write_export_preferences,
)
from cloudet.data.survey.result_format import MEASURE_RESULTS, validate_survey_record
from cloudet.data.survey.result_sources import recorded_row_sources, selected_recipe_name
from cloudet.migrate.record_conversion import decode_conversion_record
from cloudet.migrate.record_locations import project_records


@dataclass(frozen=True)
class _SavedExportRows:
    """The saved measurement fields and identifiers used to resolve its marks."""

    body: dict
    recipe_selection: str
    row_sources: dict
    is_current: bool = field(default=True, init=False)


def migrate_export_choices(root, *, dry_run, preview=None):
    """Write only absent settings from older saved selections, preserving the original results."""
    choices = {}
    for path, kind in project_records(root):
        if kind is not MEASURE_RESULTS or read_export_preferences(root, path.stem) is not None:
            continue
        if path.resolve() != path:
            raise ValueError(f"{path.name}: the saved result points outside its record location")
        planned = None if preview is None else preview.get(path)
        contents = read_bytes(path) if planned is None else planned.converted
        document, _ = decode_conversion_record(kind, contents, path)
        body = validate_survey_record(document["body"], path.stem)
        marked = body["assembly"]["recipe"].get("export")
        if marked is None:
            continue
        if not isinstance(marked, list) or any(not isinstance(identity, str) for identity in marked):
            raise InvalidRecord(f"{path.name}: the saved export choices must be a list of row names")
        inputs = document["inputs"]
        rows = _SavedExportRows(body, selected_recipe_name(inputs), recorded_row_sources(root, body, inputs))
        choices[path.stem] = revised_export_preferences(rows, marked, ExportPreferences())
    if not choices:
        return ()
    targets = (export_preferences_path(root),)
    if not dry_run:
        with project_update(root, targets):
            for identity, preferences in choices.items():
                write_export_preferences(root, identity, preferences)
    return targets
