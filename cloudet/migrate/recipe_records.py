"""Translate older operand names when a recipe is explicitly converted."""

from copy import deepcopy

from cloudet.data.schema import MULTISCAN_RECIPE_VERSION, RECIPE_VERSION, previous_operand_fields


def migrate_recipe(document):
    """Keep existing operands and rename the ones from a previous schema."""
    converted = deepcopy(document)
    version = int(converted.get("version", 1))
    if version > MULTISCAN_RECIPE_VERSION:
        raise ValueError(f"unsupported recipe version {version}")
    faces = converted.get("faces")
    if isinstance(faces, dict):
        for spec in faces.values():
            if isinstance(spec, dict) and "delta_mm" in spec:
                spec.setdefault("face_sigma_mm", spec.pop("delta_mm"))
    for section in ("construct", "measures"):
        entries = converted.get(section)
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict):
                    for previous, current in previous_operand_fields(section, str(entry.get("op", ""))).items():
                        if previous in entry:
                            entry.setdefault(current, entry.pop(previous))
    converted["version"] = max(version, RECIPE_VERSION)
    return converted
