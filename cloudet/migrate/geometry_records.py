"""Recognize and convert obsolete geometry records during project migration."""

import copy
from typing import Any

from cloudet.core.plane import Plane
from cloudet.data.schema import recipe_needs_conversion
from cloudet.migrate.recipe_records import migrate_recipe


def migrate_plane_record(rec: dict) -> dict:
    """Normalize a plane entity / fit entry: ``abcd`` → ``normal``/``d``, ``of`` → ``parents``."""
    if not isinstance(rec, dict):
        return rec
    out = dict(rec)
    if "abcd" in out:
        plane = Plane.from_array(out.pop("abcd"))
        out["normal"] = plane.normal.tolist()
        out["d"] = float(plane.d)
    if "of" in out and "parents" not in out:
        out["parents"] = out.pop("of")
    elif "of" in out and "parents" in out:
        out.pop("of")
    return out


def migrate_saved_plane(document):
    """Normalize obsolete fields in the single fit stored by a Mark plane."""
    fit = document.get("fit")
    if not isinstance(fit, dict) or not isinstance(plane := fit.get("plane"), dict):
        return None
    if "abcd" not in plane and "of" not in plane:
        return None
    if "normal" in plane and "d" in plane:
        plane = {key: value for key, value in plane.items() if key != "abcd"}
    return {**document, "fit": {**fit, "plane": migrate_plane_record(plane)}}


def _migrate_entity_map(entities: dict | None) -> dict | None:
    if not isinstance(entities, dict):
        return entities
    out: dict[str, Any] = {}
    for eid, rec in entities.items():
        if not isinstance(rec, dict):
            out[eid] = rec
            continue
        kind = rec.get("kind")
        # Plane records either have abcd or are known plane entities.
        if "abcd" in rec or ("normal" in rec and "d" in rec) or kind == "plane":
            out[eid] = migrate_plane_record(rec)
        else:
            migrated = dict(rec)
            if "of" in migrated and "parents" not in migrated:
                migrated["parents"] = migrated.pop("of")
            elif "of" in migrated:
                migrated.pop("of")
            out[eid] = migrated
    return out


def migrate_geometry(doc: dict) -> dict:
    """Normalize geometry.json (planes/lines/points, aligned, recipe.echo)."""
    out = copy.deepcopy(doc)
    for key in ("planes", "lines", "points"):
        if key in out:
            out[key] = _migrate_entity_map(out.get(key)) or {}
    aligned = out.get("aligned")
    if isinstance(aligned, dict):
        aligned_out = dict(aligned)
        for key in ("planes", "lines", "points"):
            if key in aligned_out:
                aligned_out[key] = _migrate_entity_map(aligned_out.get(key)) or {}
        out["aligned"] = aligned_out
    recipe = out.get("recipe")
    if isinstance(recipe, dict):
        recipe_out = dict(recipe)
        echo = recipe_out.get("echo")
        if isinstance(echo, dict):
            recipe_out["echo"] = migrate_recipe(echo)
        out["recipe"] = recipe_out
    return out


def _entity_map_needs_migrate(entities: dict | None) -> bool:
    if not isinstance(entities, dict):
        return False
    for rec in entities.values():
        if not isinstance(rec, dict):
            continue
        if "abcd" in rec or ("of" in rec and "parents" not in rec):
            return True
    return False


def geometry_needs_migrate(doc: dict) -> bool:
    """Check for obsolete geometry records or an embedded recipe requiring conversion."""
    for key in ("planes", "lines", "points"):
        if _entity_map_needs_migrate(doc.get(key)):
            return True
    aligned = doc.get("aligned")
    if isinstance(aligned, dict):
        for key in ("planes", "lines", "points"):
            if _entity_map_needs_migrate(aligned.get(key)):
                return True
    recipe = doc.get("recipe")
    if isinstance(recipe, dict):
        echo = recipe.get("echo")
        if isinstance(echo, dict) and recipe_needs_conversion(echo):
            return True
    return False
