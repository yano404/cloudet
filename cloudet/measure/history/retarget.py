"""Resolve a timeline action's replacement operands at its place in history."""

from dataclasses import dataclass

from cloudet.data.files import project_reader
from cloudet.data.object_storage import load_objects, object_catalogue_payload, objects_from_payload, objects_path
from cloudet.data.object_faces import qualified_face_name
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_operations import (
    catalogue_seed_document, is_catalogue_command, is_catalogue_edit, replay_catalogue_operations,
)
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.operations.catalogue_splits import REGION_SPLIT
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.point_inputs import find_point_receipt
from cloudet.data.survey.build_commands import read_build_command
from cloudet.data.survey.recipe_operations import is_build_edit, is_recipe_load, replay_recipe
from cloudet.measure.history.rows import is_measure_action, preview_measure_action
from cloudet.measure.find_faces import revise_find
from cloudet.data.operations.find_history import find_result_key, is_find_action
from cloudet.measure.history.operands import TargetChoice, TimelineOperand
from cloudet.measure.history.build_edit import build_operand_edit, build_operands
from cloudet.measure.history.catalogue_edit import catalogue_operand_edit, catalogue_operands, picked_operand_edit
from cloudet.measure.history.inspection_edit import (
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
        state = preview_measure_action(self.root, self.history.history_version, self.action.identity, before=True)
        return state.record if state is not None else None

    def preceding_recipe(self):
        regions = dict(self.regions)
        before = replay_catalogue_operations(self.prefix, base=self.base, regions=regions).state or self.document
        objects = objects_from_payload(before, self.base, listing=True, regions=regions)
        return replay_recipe(self.prefix, {face.id for _, face in objects.faces()}).state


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
    action = next((step for step in history.operations if step.identity == identity), None)
    if action is None or not is_measure_action(action):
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
            recipe = context.preceding_recipe()
            return tuple(build_operands(read_build_command(action), recipe, context.build_geometry()))
        if is_catalogue_edit(action):
            return catalogue_operands(action, context.objects_at_operation())
        if is_find_action(action):
            choices = tuple(TargetChoice(face.id, qualified_face_name(None if owner is None else owner.name, face.name))
                            for owner, face in context.objects_at_operation().faces())
            return (TimelineOperand(("find",), "Faces to find", choices, selected=action.targets),) if choices else ()
        return ()


def prepare_timeline_replacement(root, history, action, location, destination):
    """Revalidate a replacement against the history held by the project writer."""
    context = _edit_context(root, history, action)
    if is_recipe_load(action):
        raise InvalidMeasurement("This action loads a whole recipe. Use Load recipe to choose another file.")
    if is_build_edit(action):
        values = build_operand_edit(action, context.preceding_recipe(), context.build_geometry(), location, destination)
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
    original = history.through(action.identity).operations[-1]
    find_point_receipt(original.values)
    context = _edit_context(root, history, action)
    objects = objects_from_payload(context.document, context.base, regions=context.regions)
    if not isinstance(destination, (tuple, list)) or any(not isinstance(value, str) for value in destination):
        raise InvalidMeasurement("Choose faces for this Find.")
    return revise_find(root, action, objects, destination, evidence_key=find_result_key(original), cancelled=cancelled)
