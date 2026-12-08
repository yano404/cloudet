"""Resolve old group names without guessing among candidates."""

from pathlib import Path
import warnings

from cloudet.project.group_files import scan_groups_folder
from cloudet.project.layout import phase_dir


def group_reference(root, scan, phase, name, group_id=None, *, cache):
    """Return the saved ID and display name when the reference is unambiguous."""
    key = scan, phase
    if key not in cache:
        cache[key] = scan_groups_folder(phase_dir(root, scan, phase) / "groups")[0]
    groups = cache[key]
    if group_id is not None:
        group = next((g for g in groups if g.gid == group_id), None)
        return (group_id, str(group.doc.get("name", f"G{group_id}"))) if group is not None else (group_id, name)
    candidates = [g.gid for g in groups if str(g.doc.get("name", f"G{g.gid}")) == name]
    if len(candidates) > 1:
        warnings.warn(f"{scan} ({phase}): group {name!r} is ambiguous; candidate IDs: {candidates}.", stacklevel=2)
    return (candidates[0] if len(candidates) == 1 else None), name


def bind_recipe_groups(path, recipe):
    """Resolve group names only when the recipe lies inside a known project."""
    project = next((d for d in Path(path).resolve().parents if (d / "scans.json").is_file()), None)
    if project is None:
        return recipe
    groups = {}
    def bind(member):
        row = dict(member)
        if row.get("scan") and (row.get("name") is not None or row.get("group_id") is not None):
            gid, label = group_reference(project, row["scan"], row.get("phase") or "measure", row.get("name"),
                                         row.get("group_id"), cache=groups)
            if gid is not None:
                row.update(group_id=gid, name=label)
        return row
    faces = {}
    for alias, spec in recipe.get("faces", {}).items():
        spec = bind(spec) if isinstance(spec, dict) else spec
        if isinstance(spec, dict) and isinstance(spec.get("scans"), list):
            spec["scans"] = [bind(member) for member in spec["scans"]]
        faces[alias] = spec
    return {**recipe, "faces": faces} if "faces" in recipe else recipe
