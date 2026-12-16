"""Bind named recipe faces to the catalogue that supplied their names."""

from copy import deepcopy
from datetime import datetime

from cloudet.data.exports import export_record
from cloudet.data.files import content_digest, read_bytes
from cloudet.data.formats import RECIPE, validate_current_payload
from cloudet.data.schema import require_current_recipe_fields, require_recipe_version
from cloudet.data.survey.paths import FACE_RECIPE_EXPORT, SURVEY_RECIPE
from cloudet.data.survey.recipe_record import read_recipe_record


def recipe_geometry(recipe):
    """Keep the geometric instructions, excluding saved viewing choices."""
    return {key: value for key, value in recipe.items() if key != "export"}


def catalogue_face_names(document):
    """Yield object and face names with their IDs from a recorded catalogue."""
    for owner in document.get("objects") or ():
        for face in owner.get("faces") or ():
            yield owner["name"], face["name"], face["id"]
    for face in document.get("unassigned") or ():
        yield None, face["name"], face["id"]


def bind_recipe_faces(recipe, named_faces):
    """Copy a recipe and resolve each name against exactly one catalogue face."""
    bindings, problems = _name_bindings(recipe, named_faces)
    if problems:
        raise ValueError(next(iter(problems.values())))
    result = deepcopy(recipe)
    for alias, identity in bindings.items():
        result["faces"][alias]["face_id"] = identity
    return result


def _named_recipe_face(alias, spec):
    return f"{spec.get('object') or 'Unassigned'} › {spec.get('face') or alias}"


def _name_bindings(recipe, named_faces):
    faces = recipe.get("faces")
    if not isinstance(faces, dict) or not faces:
        raise ValueError("The recipe has no object faces.")
    scopes = {}
    for owner, face, identity in named_faces:
        scopes.setdefault((owner, face), set()).add(identity)
    bindings, problems = {}, {}
    for alias, spec in faces.items():
        if not isinstance(spec, dict):
            problems[alias] = f"{alias}: choose an object and face name."
        elif "face_id" not in spec:
            candidates = scopes.get((spec.get("object"), spec.get("face")), ())
            if len(candidates) == 1:
                bindings[alias] = next(iter(candidates))
            else:
                reason = "matches several faces" if candidates else "is not in this project"
                problems[alias] = f"{_named_recipe_face(alias, spec)} {reason}."
    return bindings, problems


def saved_recipe_for_seed(path, catalogue, measurement):
    """Keep a saved recipe and identify its original faces before starting replay."""
    try:
        contents = read_bytes(path)
    except FileNotFoundError:
        return {"units": "mm", "faces": {}, "construct": [], "measures": []}, {}, {}
    envelope = export_record(path, FACE_RECIPE_EXPORT, contents)
    if envelope is not None:
        recipe = envelope["body"]
        require_recipe_version(recipe.get("version"))
        require_current_recipe_fields(recipe)
    else:
        envelope = read_recipe_record(path, contents=contents)
        recipe = validate_current_payload(path, RECIPE, envelope)
    if not recipe.get("faces"):
        return recipe, {}, {}
    recorded_at = _recipe_record_time(envelope).replace(microsecond=0)
    edits = tuple(_edits_since(catalogue, recorded_at))
    bindings, problems = _name_bindings(recipe, _face_names_when_saved(catalogue, edits, recorded_at))
    measured_ids = _measured_face_ids(contents, measurement)
    if measured_ids:
        measured_at = _recipe_record_time(measurement)
        previous_edits = tuple((edit, changed_at) for edit, changed_at in edits if changed_at <= measured_at)
        for alias, identity in measured_ids.items():
            spec = recipe["faces"].get(alias)
            if not isinstance(spec, dict) or "face_id" in spec:
                continue
            if _reassigned_face(spec, identity, previous_edits, recorded_at):
                bindings.pop(alias, None)
                problems[alias] = f"The original face for {_named_recipe_face(alias, spec)} could not be verified."
            else:
                bindings[alias] = identity
                problems.pop(alias, None)
    return recipe, bindings, problems


def _recipe_record_time(record):
    return datetime.fromisoformat(record["created"].replace("Z", "+00:00"))


def _reassigned_face(spec, identity, edits, recorded_at):
    """Distinguish a saved measurement from a later run on a reused name."""
    name = spec.get("face")
    reassigned = False
    for edit, changed_at in edits:
        operation, target = edit.get("op"), edit.get("target")
        if target != identity:
            continue
        if operation in ("add face", "move face") or (operation == "rename face" and edit.get("after") == name):
            if changed_at > recorded_at:
                return True
            reassigned = True
    return reassigned and any(edit.get("op") == "delete face" and edit.get("before") == name
                              and edit.get("target") != identity for edit, _ in edits)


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


def _face_names_when_saved(catalogue, edits, recorded_at):
    """Use the name before a recorded rename when it still identifies the same face."""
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
            yield owner, current, identity
            continue
        name, changed_at = previous
        yield owner, name, identity
        if changed_at == recorded_at and current not in removed:
            yield owner, current, identity
