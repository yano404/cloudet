"""Keep the identity of measured planes independent of the Build steps that use them."""

from cloudet.data.operations.operation_controls import EDIT_OPERATION
from cloudet.measure.ops import RECIPE_OPERAND_KEYS
from cloudet.measure.recipe_checks import frame_ref_ids


def _operand_names(changes):
    sections = changes.get("sections", {})
    fields = changes.get("fields", {})
    referenced = frame_ref_ids(fields.get("add", {}).get("frame", fields.get("edit", {}).get("frame")))
    for section in ("construct", "measures"):
        edit = sections.get(section, {})
        for step in (*edit.get("add", {}).values(), *edit.get("edit", {}).values()):
            referenced.update(step[field] for field in RECIPE_OPERAND_KEYS.keys() & step.keys())
    return referenced


def direct_face_bindings(recipe, delta):
    """List the measured planes directly named by the changed recipe entries."""
    aliases = recipe.get("faces", {})
    return {alias: spec for alias, spec in aliases.items() if alias in _operand_names(delta)}


def _declared_faces(values):
    changes = values.get("recipe_changes", values)
    faces = changes.get("sections", {}).get("faces", {})
    return {**((values.get("recipe") or {}).get("faces") or {}), **faces.get("add", {}), **faces.get("edit", {}),
            **values.get("face_bindings", {})}


def recorded_face_bindings(history):
    """Recover only unambiguous measured-plane bindings known when each old action was recorded."""
    known = {}
    ambiguous = set()
    recorded = {}
    for operation in history.operations:
        values = operation.values["values"] if operation.kind == EDIT_OPERATION else operation.values
        declared = _declared_faces(values)
        for alias, spec in declared.items():
            if alias in known and spec != known[alias]:
                ambiguous.add(alias)
            known[alias] = spec
        changes = values.get("recipe_changes", values)
        bindings = {alias: known[alias] for alias in _operand_names(changes)
                    if alias in known and alias not in ambiguous}
        recorded[operation.identity] = {**bindings, **declared}
        for section in ("construct", "measures"):
            for identity in changes.get("sections", {}).get(section, {}).get("add", {}):
                known.pop(identity, None)
    return recorded


def restore_measured_bindings(recipe, operation, recorded):
    """Restore missing measured inputs without inventing any missing constructed geometry."""
    changes = operation.values.get("recipe_changes", operation.values)
    aliases = recipe.get("faces") or {}
    known = {**recorded, **_declared_faces(operation.values)}
    missing = _operand_names(changes) - aliases.keys()
    if not missing:
        return recipe
    results = {step["id"] for section in ("construct", "measures") for step in recipe.get(section) or ()}
    retained = {alias: known[alias] for alias in sorted(missing - results) if alias in known}
    if not retained:
        return recipe
    return {**recipe, "faces": {**aliases, **retained}}
