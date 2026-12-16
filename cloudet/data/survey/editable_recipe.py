"""Compose survey recipes from measured face IDs and constructed geometry."""

from copy import deepcopy
from dataclasses import dataclass
import re

from cloudet.data.survey.frame_ids import ALIGNED_KIND, ALIGNED_LABELS, is_aligned_id
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.recipe_checks import check_recipe, frame_ref_ids
from cloudet.data.survey.ops import RECIPE_OPERAND_KEYS


@dataclass(frozen=True)
class GeometryChoice:
    """An available operand, with a stable face ID for newly bound planes."""

    identity: str
    label: str
    kind: str
    face_id: str | None = None


def recipe_from_result(record):
    """Return an editable copy while retaining existing operations and bindings."""
    if record is None:
        return {"units": "mm", "faces": {}, "construct": [], "measures": []}
    recipe = deepcopy(record.body["assembly"]["recipe"])
    complete_recipe_sections(recipe)
    return recipe


def complete_recipe_sections(recipe):
    """Provide the collections needed when editing a recipe."""
    for key, empty in (("faces", {}), ("construct", []), ("measures", [])):
        if recipe.get(key) is None:
            recipe[key] = empty


def available_geometry(record, names):
    """List fitted face planes, evaluated constructions and defined display axes."""
    if record is None or not record.is_current:
        return ()
    body = record.body
    assembly = body["assembly"]
    refs = [GeometryChoice(identity, names.get(identity, row["name"]), "plane", identity)
            for identity, row in body["faces"].items() if row.get("plane") is not None]
    aliases = assembly["recipe"].get("faces", {})
    for kind in ("plane", "line", "point"):
        refs.extend(GeometryChoice(identity, names.get(identity, identity), kind)
                    for identity in assembly[kind + "s"] if identity not in aliases)
    if assembly.get("frame") is not None:
        refs.extend(GeometryChoice(identity, ALIGNED_LABELS[identity], kind) for identity, kind in ALIGNED_KIND.items())
    return tuple(refs)


def _used_ids(recipe):
    return set(recipe["faces"]) | {step["id"] for step in (*recipe["construct"], *recipe["measures"])}


def _free_alias(recipe, face_id):
    base = f"face:{face_id}"
    used = _used_ids(recipe)
    candidate = base
    index = 2
    while candidate in used:
        candidate = f"{base}:{index}"
        index += 1
    return candidate


def bind_choice(recipe, choice):
    """Reuse the recipe's existing alias for a face, or bind its stable ID."""
    if choice.face_id is None:
        return choice.identity
    aliases = recipe["faces"]
    existing = next((alias for alias, spec in aliases.items() if spec.get("face_id") == choice.face_id), None)
    if existing is not None:
        return existing
    alias = _free_alias(recipe, choice.face_id)
    aliases[alias] = {"face_id": choice.face_id}
    return alias


def operation_identity(name, *, measurement):
    """Use the same identifier for a recipe operation and its references."""
    label = name.strip()
    return re.sub(r"\s+", "_", label) if measurement else label


def add_operation(recipe, *, action, name, choices, values=(), measurement=False):
    """Append one operation named by the user, keeping all earlier instructions."""
    label = name.strip()
    identity = operation_identity(label, measurement=measurement)
    operation = {"id": identity, "op": action, **dict(values)}
    if measurement:
        operation["label"] = label
    append_operation(recipe, operation, choices, measurement=measurement)
    check_recipe(deepcopy(recipe))
    return recipe


def append_operation(recipe, operation, choices, *, measurement):
    """Bind operands and append a result with its recorded identifier."""
    identity = operation["id"]
    if not identity or is_aligned_id(identity) or identity in _used_ids(recipe):
        raise InvalidMeasurement("Enter a new name for this operation.")
    operands = {field: bind_choice(recipe, choice) for field, choice in choices.items()}
    if identity in recipe["faces"]:
        raise InvalidMeasurement("This name is already used by a face.")
    parameters = {name: value for name, value in operation.items() if name not in ("id", "op", "label")}
    definition = {"id": identity, "op": operation["op"], **operands, **parameters}
    if "label" in operation:
        definition["label"] = operation["label"]
    recipe["measures" if measurement else "construct"].append(definition)
    return recipe


def operation_dependents(recipe, identity):
    """List all steps that refer to the construction directly or indirectly."""
    dependent = {identity}
    steps = (*recipe["construct"], *recipe["measures"])
    frame = recipe.get("frame")
    while True:
        frame_removed = frame is not None and bool(frame_ref_ids(frame) & dependent)
        extra = {step["id"] for step in steps if any(
            operand in dependent or (frame_removed and is_aligned_id(operand))
            for operand in (step[field] for field in RECIPE_OPERAND_KEYS if field in step)
        )}
        if extra <= dependent:
            return tuple(step["id"] for step in steps if step["id"] in dependent and step["id"] != identity)
        dependent.update(extra)


def discard_recipe_faces(recipe, aliases):
    """Remove unavailable face inputs and the geometry that depends on them."""
    if not aliases:
        return
    complete_recipe_sections(recipe)
    for alias in aliases:
        dependent = operation_dependents(recipe, alias)
        change_operation(recipe, alias, remove=dependent)
        recipe["faces"].pop(alias)


def renamed_operation(recipe, identity, name):
    """Return the recipe row ID for a renamed construction or measurement."""
    measuring = any(step["id"] == identity for step in recipe.get("measures") or ())
    return operation_identity(name, measurement=measuring)


def change_operation(recipe, identity, *, rename=None, remove=()):
    """Change a geometry identifier while updating its recorded references."""
    keys = set(remove)
    if rename is None:
        keys.add(identity)
    replacement = None
    groups = ("construct", "measures")
    if rename is not None:
        if not rename.strip():
            raise InvalidMeasurement("Enter a nonempty name.")
        replacement = renamed_operation(recipe, identity, rename)
        if is_aligned_id(replacement) or (replacement != identity and replacement in _used_ids(recipe)):
            raise InvalidMeasurement(f"{rename} is already used.")
    for group in groups:
        recipe[group] = [step for step in recipe[group] if step["id"] not in keys]
        for step in recipe[group]:
            if replacement is not None:
                if step["id"] == identity:
                    step["id"] = replacement
                    if group == "measures":
                        step["label"] = rename.strip()
                for field in RECIPE_OPERAND_KEYS:
                    if step.get(field) == identity:
                        step[field] = replacement
    frame = recipe.get("frame") or {}
    for key in ("axis", "origin", "yaw_plane", "yaw_line"):
        if frame.get(key) in keys:
            recipe.pop("frame", None)
        elif replacement is not None and frame.get(key) == identity:
            frame[key] = replacement
    _edit_centre_references(recipe.get("centre_sizes", {}), identity, keys, replacement)
    for owner, names in recipe.get("automatic_dimensions", {}).items():
        recipe["automatic_dimensions"][owner] = [
            replacement if name == identity and replacement is not None else name for name in names if name not in keys
        ]
    return recipe


def _edit_centre_references(centres, identity, removed, replacement):
    for shortcut in centres.values():
        for group in (shortcut, *shortcut["axes"]):
            for field in ("center", "size"):
                if group.get(field) in removed:
                    group.pop(field)
                elif replacement is not None and group.get(field) == identity:
                    group[field] = replacement
            if "operations" in group:
                group["operations"] = [replacement if name == identity and replacement is not None else name
                                       for name in group["operations"] if name not in removed]
