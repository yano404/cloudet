"""Read face-ID recipes from a project record or an explicitly selected file."""

from copy import deepcopy
from pathlib import Path

from cloudet.data.exports import read_export_or_record, write_export
from cloudet.data.files import json_digest
from cloudet.data.formats import RECIPE, encode_payload, store_payload, validate_payload
from cloudet.data.records import UnsupportedRecord, read_record
from cloudet.data.schema import MULTISCAN_RECIPE_VERSION, RECIPE_VERSION, recipe_needs_conversion
from cloudet.data.survey.paths import FACE_RECIPE_EXPORT
from cloudet.measure.measurement_errors import InvalidMeasurement


def load_recipe(path: str | Path) -> dict:
    return _checked_recipe_document(read_export_or_record(path, FACE_RECIPE_EXPORT, RECIPE))


def _checked_recipe_document(doc):
    if int(doc.get("version", 1)) > MULTISCAN_RECIPE_VERSION:
        raise ValueError(f"unsupported recipe version {doc.get('version')}")
    if doc.get("units", "mm") != "mm":
        raise ValueError(f"recipe units must be mm, got {doc.get('units')!r}")
    if recipe_needs_conversion(doc):
        raise UnsupportedRecord("This recipe needs conversion. Run cloudet migrate with --recipe FILE.")
    return doc


def require_recipe_projection(path, expected, history):
    """Reject overwriting a recipe that no longer represents the recorded actions."""
    try:
        envelope = read_record(path, RECIPE)
        saved = _checked_recipe_document(validate_payload(path, RECIPE, envelope["body"], units=envelope["units"],
                                                         version=envelope["version"]))
    except FileNotFoundError as error:
        raise InvalidMeasurement("The saved recipe is missing. The operation would replace outside changes.") from error
    if encode_payload(RECIPE, saved) == encode_payload(RECIPE, expected):
        return
    for entry in envelope["inputs"]:
        if (entry["role"] == "operations" and entry.get("body_digest") == json_digest(envelope["body"])
                and entry.get("operation") is not None):
            try:
                prefix = history.through(entry["operation"])
            except ValueError:
                continue
            if prefix.history_version == entry.get("history_version"):
                return
    raise InvalidMeasurement("The recipe changed outside these actions. The operation would replace those changes.")


def store_recipe_projection(root, path, recipe, provenance):
    """Bind the saved recipe values to their published history prefix."""
    receipt = {**provenance, "body_digest": json_digest(encode_payload(RECIPE, recipe))}
    return store_payload(path, RECIPE, recipe, root=root, inputs=(receipt,), backup_previous=True)


def scoped_face_recipe(recipe, objects):
    """Copy a recipe and bind its object and face names to this project's IDs."""
    result = deepcopy(recipe)
    scopes = {}
    for owner, face in objects.faces():
        key = (owner.name if owner is not None else None, face.name)
        scopes.setdefault(key, []).append(face.id)
    if not isinstance(result.get("faces"), dict) or not result["faces"]:
        raise InvalidMeasurement("The recipe has no object faces.")
    for alias, spec in result["faces"].items():
        if not isinstance(spec, dict):
            raise InvalidMeasurement(f"{alias}: choose an object and face name.")
        if "face_id" in spec:
            continue
        owner, face = spec.get("object"), spec.get("face")
        candidates = scopes.get((owner, face), ())
        if len(candidates) != 1:
            name = f"{owner or 'Unassigned'} › {face or alias}"
            reason = "matches several faces" if candidates else "is not in this project"
            raise InvalidMeasurement(f"{name} {reason}.")
        spec["face_id"] = candidates[0]
    return result


def save_portable_recipe(project, destination, recipe, objects):
    """Write a version 2 recipe referring to faces by object and face names."""
    exported = deepcopy(recipe)
    exported["version"] = RECIPE_VERSION
    for spec in exported["faces"].values():
        identity = spec.pop("face_id")
        face, owner = objects.face(identity), objects.owner(identity)
        spec.update(object=None if owner is None else owner.name, face=face.name)
    scoped_face_recipe(exported, objects)
    return write_export(destination, FACE_RECIPE_EXPORT, exported, project=project)
