"""Replace the face operand of a saved Build step while keeping the step ID."""

from copy import deepcopy

from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.ops import RECIPE_OPERAND_KEYS
from cloudet.measure.recipe_operations import is_build_edit


def can_retarget_build(operation):
    """Tell whether this Build edit has one explicit face operand to replace."""
    return _direct_face_binding(operation) is not None


def build_face_edit(operation, destination):
    """Bind the selected face while preserving the Build step and its downstream references."""
    binding = _direct_face_binding(operation)
    if binding is None:
        raise InvalidMeasurement("This Build edit has no single face operand to replace.")
    source, alias = binding
    values = deepcopy(operation.values)
    faces = values["sections"].setdefault("faces", {"add": {}, "edit": {}, "remove": []})
    if alias in faces["add"]:
        faces["add"][alias] = {"face_id": destination}
    else:
        replacement = f"face:{destination}:{operation.identity}"
        faces["add"][replacement] = {"face_id": destination}
        for step in _changed_geometry(values):
            for field in RECIPE_OPERAND_KEYS.keys() & step.keys():
                if step[field] == alias:
                    step[field] = replacement
    return {"targets": [destination if target == source else target for target in operation.targets], "values": values}


def _direct_face_binding(operation):
    if not is_build_edit(operation) or len(operation.targets) != 1:
        return None
    source = operation.targets[0]
    stem = f"face:{source}"
    aliases = {step[field] for step in _changed_geometry(operation.values) for field in RECIPE_OPERAND_KEYS.keys() & step.keys()
               if step[field] == stem or step[field].startswith(f"{stem}:")}
    return (source, next(iter(aliases))) if len(aliases) == 1 else None


def _changed_geometry(values):
    for section in ("construct", "measures"):
        changes = values["sections"].get(section, {})
        for name in ("add", "edit"):
            yield from changes.get(name, {}).values()
