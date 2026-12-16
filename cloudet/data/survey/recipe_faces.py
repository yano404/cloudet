"""Bind named recipe faces to the catalogue that supplied their names."""

from copy import deepcopy

from cloudet.data.exports import export_record
from cloudet.data.files import content_digest, read_bytes
from cloudet.data.formats import RECIPE, validate_current_payload
from cloudet.data.schema import require_current_recipe_fields, require_recipe_version
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.paths import FACE_RECIPE_EXPORT, SURVEY_RECIPE
from cloudet.data.survey.recipe_record import read_recipe_record


_FACE_NAME_EDITS = ("add face", "delete face", "move face", "rename face", "rename object")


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


def _name_bindings(recipe, named_faces, *, allow_named_bindings=True):
    faces = recipe.get("faces")
    if not isinstance(faces, dict) or not faces:
        raise ValueError("The recipe has no object faces.")
    scopes = {}
    for owner, face, identity in named_faces:
        scopes.setdefault((owner, face), set()).add(identity)
    bindings, problems = {}, {}
    for alias, spec in faces.items():
        if not isinstance(spec, dict):
            raise InvalidMeasurement(f"{alias}: choose an object and face name.")
        if "face_id" in spec:
            continue
        owner, face = spec.get("object"), spec.get("face")
        if owner is not None and not isinstance(owner, str):
            raise InvalidMeasurement(f"{alias}: object must be a name or null.")
        if not isinstance(face, str) or not face.strip():
            raise InvalidMeasurement(f"{alias}: choose an object and face name.")
        label = f"{owner or 'Unassigned'} › {face}"
        if not allow_named_bindings:
            problems[alias] = f"The original face for {label} could not be verified."
            continue
        candidates = scopes.get((owner, face), ())
        if len(candidates) == 1:
            bindings[alias] = next(iter(candidates))
        else:
            reason = "matches several faces" if candidates else "is not in this project"
            problems[alias] = f"{label} {reason}."
    return bindings, problems


def unverified_saved_face_names(recipe, catalogue_edits):
    """Report names whose original face cannot be established after older catalogue edits."""
    if not any(isinstance(edit, dict) and edit.get("op") in _FACE_NAME_EDITS for edit in catalogue_edits):
        return {}
    _, problems = _name_bindings(recipe, (), allow_named_bindings=False)
    return problems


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
    problems = unverified_saved_face_names(recipe, catalogue.get("edits") or ())
    if problems:
        return recipe, {}, problems
    bindings, problems = _name_bindings(recipe, catalogue_face_names(catalogue))
    for alias, identity in _measured_face_ids(contents, measurement).items():
        spec = recipe["faces"].get(alias)
        if isinstance(spec, dict) and "face_id" not in spec:
            bindings[alias] = identity
            problems.pop(alias, None)
    return recipe, bindings, problems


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
