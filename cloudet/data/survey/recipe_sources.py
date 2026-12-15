"""Identify the operation that produced each evaluated recipe row."""

from pathlib import Path

from cloudet.data.operations.operation_history import PROJECT_SEED
from cloudet.data.survey.build_commands import BUILD_ACTION, read_build_command
from cloudet.data.survey.editable_recipe import renamed_operation
from cloudet.data.survey.paths import SURVEY_RECIPE


SECTIONS = ("construct", "measures")


def recipe_rows(recipe):
    """Collect the definitions of the construction and measurement rows by ID."""
    return {row["id"]: row for section in SECTIONS for row in recipe.get(section) or ()}


def recipe_row_source(identity, selection=SURVEY_RECIPE):
    """Identify a row supplied by a recipe file rather than a Build operation."""
    return "recipe", Path(selection).as_posix(), identity


class RecipeSources:
    """Track row sources alongside the same sequence that evaluates the recipe."""

    def __init__(self):
        self.keys = {}

    def note_produced_rows(self, previous, updated, operation):
        """Adopt the sources of a successfully applied recipe operation."""
        rows = recipe_rows(updated)
        if operation.kind != BUILD_ACTION:
            self.keys = {
                identity: (recipe_row_source(identity) if operation.kind == PROJECT_SEED else
                           ("operation", operation.identity, identity))
                for identity in rows
            }
            return
        command = read_build_command(operation)
        if command.kind == "geometry.rename" and command.target in self.keys:
            replacement = renamed_operation(previous, command.target, command.arguments["name"])
            self.keys[replacement] = self.keys.pop(command.target)
        elif command.section in SECTIONS:
            self.keys[command.target] = ("operation", operation.identity)
        elif command.section == "centre_sizes":
            shortcut = updated["centre_sizes"][command.target]
            entries = (shortcut, *shortcut["axes"])
            for identity in (name for entry in entries for name in entry.get("operations", ())):
                self.keys[identity] = ("operation", operation.identity, identity)
        self.keys = {identity: source for identity, source in self.keys.items() if identity in rows}

    def matching(self, replayed, saved):
        """Project only row sources whose recipe definitions agree."""
        rows = recipe_rows(replayed)
        return {identity: self.keys[identity] for identity, row in recipe_rows(saved).items()
                if identity in self.keys and rows.get(identity) == row}
