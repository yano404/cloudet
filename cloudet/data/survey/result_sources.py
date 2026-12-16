"""Identify the recipe and Build operations behind recorded geometry."""

from cloudet.data.operations.operation_history import OperationHistoryChanged, read_operation_history
from cloudet.data.records import InvalidRecord
from cloudet.data.survey.export_preferences import decode_export_keys
from cloudet.data.survey.paths import SURVEY_RECIPE
from cloudet.data.survey.recipe_operations import replayed_recipe_sources


def selected_recipe_name(inputs):
    """Choose the recorded recipe location, defaulting to the project recipe."""
    return next((entry["recipe_selection"] for entry in inputs if "recipe_selection" in entry), SURVEY_RECIPE.as_posix())


def recorded_row_sources(project, body, inputs):
    """Read the recorded source identities, or recover them from project operations."""
    entry = next((entry for entry in inputs if "row_sources" in entry), None)
    if entry is not None:
        sources = entry["row_sources"]
        if not isinstance(sources, dict) or any(not key for key in sources):
            raise InvalidRecord("Invalid geometry source identities.")
        return dict(zip(sources, decode_export_keys(sources.values()), strict=True))
    if selected_recipe_name(inputs) != SURVEY_RECIPE.as_posix():
        return {}
    try:
        history = read_operation_history(project)
    except (OSError, InvalidRecord, OperationHistoryChanged):
        return {}
    return replayed_recipe_sources(history, set(body["faces"]), body["assembly"]["recipe"])
