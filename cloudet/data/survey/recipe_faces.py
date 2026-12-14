"""Bind named recipe faces to the catalogue that supplied their names."""

from copy import deepcopy
from datetime import datetime

from cloudet.data.exports import export_record
from cloudet.data.files import content_digest, read_bytes
from cloudet.data.formats import RECIPE, validate_payload
from cloudet.data.records import read_record
from cloudet.data.survey.paths import FACE_RECIPE_EXPORT, SURVEY_RECIPE


def catalogue_face_names(document):
    """Yield object and face names with their IDs from a recorded catalogue."""
    for owner in document.get("objects") or ():
        for face in owner.get("faces") or ():
            yield owner["name"], face["name"], face["id"]
    for face in document.get("unassigned") or ():
        yield None, face["name"], face["id"]


def bind_recipe_faces(recipe, named_faces):
    """Copy a recipe and resolve each name against exactly one catalogue face."""
    result = deepcopy(recipe)
    if not isinstance(result.get("faces"), dict) or not result["faces"]:
        raise ValueError("The recipe has no object faces.")
    scopes = {}
    for owner, face, identity in named_faces:
        scopes.setdefault((owner, face), set()).add(identity)
    for alias, spec in result["faces"].items():
        if not isinstance(spec, dict):
            raise ValueError(f"{alias}: choose an object and face name.")
        if "face_id" in spec:
            continue
        owner, face = spec.get("object"), spec.get("face")
        candidates = scopes.get((owner, face), ())
        if len(candidates) != 1:
            name = f"{owner or 'Unassigned'} › {face or alias}"
            reason = "matches several faces" if candidates else "is not in this project"
            raise ValueError(f"{name} {reason}.")
        spec["face_id"] = next(iter(candidates))
    return result


def saved_recipe_for_seed(path, catalogue, measurement):
    """Keep a saved recipe and identify its original faces before starting replay."""
    try:
        contents = read_bytes(path)
    except FileNotFoundError:
        return {"units": "mm", "faces": {}, "construct": [], "measures": []}, {}, None
    envelope = export_record(path, FACE_RECIPE_EXPORT, contents)
    if envelope is not None:
        recipe = envelope["body"]
    else:
        envelope = read_record(path, RECIPE, contents=contents)
        recipe = validate_payload(path, RECIPE, envelope["body"], units=envelope["units"], version=envelope["version"])
    if not recipe.get("faces"):
        return recipe, {}, None
    measured_ids = _measured_face_ids(contents, measurement)
    bound = deepcopy(recipe)
    for alias, face in bound["faces"].items():
        if isinstance(face, dict) and alias in measured_ids:
            face.setdefault("face_id", measured_ids[alias])
    recorded_at = datetime.fromisoformat(envelope["created"].replace("Z", "+00:00")).replace(microsecond=0)
    names = _face_names_when_saved(catalogue, recorded_at)
    try:
        bound = bind_recipe_faces(bound, names)
    except ValueError as error:
        return recipe, {}, str(error)
    bindings = {alias: face["face_id"] for alias, face in bound["faces"].items() if "face_id" not in recipe["faces"][alias]}
    return recipe, bindings, None


def _measured_face_ids(contents, measurement):
    """Use face IDs only when the saved result read the same recipe bytes."""
    if measurement is None:
        return {}
    digest = content_digest(contents)
    if not any(entry.get("recipe_selection") == SURVEY_RECIPE.as_posix() and entry.get("digest") == digest
               for entry in measurement["inputs"]):
        return {}
    faces = measurement["body"]["assembly"]["recipe"].get("faces", {})
    if not isinstance(faces, dict):
        return {}
    return {alias: face["face_id"] for alias, face in faces.items()
            if isinstance(face, dict) and isinstance(face.get("face_id"), str)}


def _edits_since(catalogue, recorded_at):
    for edit in catalogue.get("edits", ()):
        try:
            changed_at = datetime.fromisoformat(edit["at"].replace("Z", "+00:00"))
            if changed_at >= recorded_at:
                yield edit, changed_at
        except (AttributeError, KeyError, TypeError, ValueError):
            continue


def _face_names_when_saved(catalogue, recorded_at):
    """Use the name before a recorded rename when it still identifies the same face."""
    edits = tuple(_edits_since(catalogue, recorded_at))
    ownership_changed = {edit.get("target") for edit, _ in edits if edit.get("op") in ("move face", "add face")}
    renamed = {edit.get("target") for edit, _ in edits if edit.get("op") == "rename object"}
    removed = {edit.get("before") for edit, _ in edits if edit.get("op") == "delete face"}
    ownership = {face["id"]: owner["id"] for owner in catalogue["objects"] for face in owner["faces"]}
    earlier = {}
    for edit, changed_at in edits:
        if edit.get("op") == "rename face" and isinstance(edit.get("before"), str):
            earlier.setdefault(edit.get("target"), (edit["before"], changed_at))
    for owner, current, identity in catalogue_face_names(catalogue):
        if identity in ownership_changed or ownership.get(identity) in renamed:
            continue
        previous = earlier.get(identity)
        if previous is None:
            if current not in removed:
                yield owner, current, identity
            continue
        name, changed_at = previous
        if name not in removed:
            yield owner, name, identity
        if changed_at == recorded_at and current not in removed:
            yield owner, current, identity
