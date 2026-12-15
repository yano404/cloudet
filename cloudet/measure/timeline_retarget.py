"""Resolve a timeline action's replacement operands at its place in history."""

from dataclasses import dataclass

from cloudet.data.files import project_reader
from cloudet.data.object_storage import load_objects, object_catalogue_payload, objects_from_payload, objects_path
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_operations import (
    catalogue_seed_document, is_catalogue_command, is_catalogue_edit, replay_catalogue_operations,
)
from cloudet.data.operations.operation_controls import deleted_actions, effective_actions
from cloudet.data.operations.operation_history import OperationHistory, read_operation_history
from cloudet.data.operations.catalogue_splits import REGION_SPLIT
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.recipe_operations import is_build_edit, is_recipe_load, replay_recipe
from cloudet.measure.timeline import is_measure_action, preview_measure_action
from cloudet.measure.find_faces import revise_find
from cloudet.data.operations.find_history import find_result_key, is_find_action
from cloudet.measure.timeline_operands import TargetChoice, TimelineOperand
from cloudet.measure.timeline_build_edit import (
    build_operand_edit, build_operands, geometry_edit_operands, geometry_edit_values, recorded_geometry_edit,
)
from cloudet.measure.timeline_catalogue_edit import catalogue_operand_edit, catalogue_operands, picked_operand_edit
from cloudet.measure.timeline_inspection_edit import (
    inspection_replacement, require_timeline_point_versions, retarget_region_split,
)


@dataclass(frozen=True)
class _EditContext:
    root: object
    history: object
    action: object
    prefix: object
    document: dict
    base: object
    regions: dict

    def objects_at_operation(self):
        return objects_from_payload(self.document, self.base, listing=True, regions=self.regions)

    def build_geometry(self):
        state = preview_measure_action(self.root, self.history.history_version, self.action.identity)
        return None if state.record is None else state.record.body

    def preceding_recipe(self, history):
        regions = dict(self.regions)
        before = replay_catalogue_operations(history, base=self.base, regions=regions).state or self.document
        objects = objects_from_payload(before, self.base, listing=True, regions=regions)
        return replay_recipe(history, {face.id for _, face in objects.faces()}).state

    def geometry_edit(self, current_recipe):
        command = recorded_geometry_edit(current_recipe, self.action)
        if command is not None:
            return command
        if not any(self.action.values["sections"].get(section, {}).get("remove")
                   for section in ("construct", "measures")):
            return None
        original = self.history.through(self.action.identity)
        before = self.preceding_recipe(OperationHistory(original.operations[:-1]))
        return recorded_geometry_edit(before, original.operations[-1])


def has_replaceable_targets(operation):
    """Recognize Measure's saved actions that have an Edit command."""
    return is_measure_action(operation) and not is_recipe_load(operation) and (
        is_build_edit(operation) or is_catalogue_edit(operation) or is_find_action(operation)
    )


def require_timeline_action(root, version, identity):
    """Read the selected action only if it is still at the version the user saw."""
    history = read_operation_history(root)
    if history is None or history.history_version != version:
        raise InvalidMeasurement("The operation history changed. Select the timeline row again.")
    action = effective_actions(history).get(identity)
    if action is None or not is_measure_action(action) or identity in deleted_actions(history):
        raise InvalidMeasurement("The Measure action is no longer on the timeline.")
    return history, action


def _edit_context(root, history, action):
    prefix = history.timeline_prefix(action.identity, include_selected=False)
    base = objects_path(root).parent
    regions = {}
    document = replay_catalogue_operations(prefix, base=base, regions=regions).state or catalogue_seed_document(history)
    if document is None:
        document = object_catalogue_payload(load_objects(root) or Objects())
    return _EditContext(root, history, action, prefix, document, base, regions)


def timeline_replacements(root, version, identity):
    """Offer compatible destinations available before the selected operation."""
    with project_reader(root):
        history, action = require_timeline_action(root, version, identity)
        context = _edit_context(root, history, action)
        if is_recipe_load(action):
            return ()
        if is_build_edit(action):
            recipe = context.preceding_recipe(context.prefix)
            command = context.geometry_edit(recipe)
            if command is not None:
                return geometry_edit_operands(recipe, command)
            return build_operands(context.prefix, action, context.objects_at_operation(), context.build_geometry())
        if is_catalogue_edit(action):
            return catalogue_operands(action, context.objects_at_operation())
        if is_find_action(action):
            choices = tuple(TargetChoice(face.id, f"{owner.name} › {face.name}" if owner else face.name)
                            for owner, face in context.objects_at_operation().faces())
            return (TimelineOperand(("find",), "Faces to find", choices, selected=action.targets),) if choices else ()
        return ()


def prepare_timeline_replacement(root, history, action, location, destination):
    """Revalidate a replacement against the history held by the project writer."""
    context = _edit_context(root, history, action)
    if is_recipe_load(action):
        raise InvalidMeasurement("This action loads a whole recipe. Use Load recipe to choose another file.")
    if is_build_edit(action):
        if location == ("geometry",):
            recipe = context.preceding_recipe(context.prefix)
            command = context.geometry_edit(recipe)
            if command is None:
                raise InvalidMeasurement("This operation does not rename or remove geometry.")
            return geometry_edit_values(recipe, action, command, destination), {}
        values = build_operand_edit(context.prefix, action, context.objects_at_operation(), context.build_geometry(), location, destination)
        return values, {}
    if is_catalogue_edit(action):
        if action.kind == REGION_SPLIT and is_catalogue_command(action) and location[0] == "faces":
            return retarget_region_split(context, destination)
        if location[0] == "pick_destination":
            require_timeline_point_versions(context)
            if not is_catalogue_command(action):
                original = history.through(action.identity).operations[-1]
                return picked_operand_edit(context, original, location, destination)
        inspection = inspection_replacement(context, location, destination)
        return catalogue_operand_edit(context, location, destination, inspection=inspection)
    raise InvalidMeasurement("This action has no replaceable operand.")


def prepare_retargeted_find(root, history, action, destination, *, cancelled):
    """Recompute a historical Find before exposing its new result."""
    context = _edit_context(root, history, action)
    objects = objects_from_payload(context.document, context.base, regions=context.regions)
    if not isinstance(destination, (tuple, list)) or any(not isinstance(value, str) for value in destination):
        raise InvalidMeasurement("Choose faces for this Find.")
    original = history.through(action.identity).operations[-1]
    return revise_find(root, action, objects, destination, evidence_key=find_result_key(original), cancelled=cancelled)
