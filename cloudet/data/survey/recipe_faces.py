"""Bind named recipe faces to the catalogue that supplied their names."""

from copy import deepcopy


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
        scopes.setdefault((owner, face), []).append(identity)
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
        spec["face_id"] = candidates[0]
    return result
