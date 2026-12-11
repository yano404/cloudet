"""Read face-ID recipes from a project record or an explicitly selected file."""

from pathlib import Path

from cloudet.data.exports import read_export_or_record
from cloudet.data.formats import RECIPE
from cloudet.data.schema import MULTISCAN_RECIPE_VERSION, migrate_recipe


def load_recipe(path: str | Path) -> dict:
    doc = read_export_or_record(path, "face_recipe", RECIPE)
    if int(doc.get("version", 1)) > MULTISCAN_RECIPE_VERSION:
        raise ValueError(f"unsupported recipe version {doc.get('version')}")
    if doc.get("units", "mm") != "mm":
        raise ValueError(f"recipe units must be mm, got {doc.get('units')!r}")
    return migrate_recipe(doc)
