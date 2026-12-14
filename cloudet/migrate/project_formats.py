"""Upgrade the recorded formats explicitly, preserving each original file."""

from pathlib import Path

from cloudet.data.files import read_json
from cloudet.data.formats import GEOMETRY, GROUP, MARKERS, RECIPE, load_payload, store_payload
from cloudet.data.mark_planes.availability import previous_mark_record_number
from cloudet.data.markers import markers_path, migrate_markers_doc
from cloudet.data.osfiles import glob_files, list_dir
from cloudet.data.schema import migrate_recipe, recipe_needs_migrate
from cloudet.migrate.geometry_records import geometry_needs_migrate, migrate_geometry
from cloudet.migrate.previous_mark_records import group_doc_needs_migrate, migrate_group_doc, previous_mark_attachments


class MigrationError(ValueError):
    """Some files could not be migrated (``errors``: "path: reason"); ``changed`` were (or, in a
    dry run, would be) migrated anyway: one unreadable file does not stop the others."""

    def __init__(self, changed: list[str], errors: list[str]):
        self.changed, self.errors = list(changed), list(errors)
        super().__init__(f"{len(errors)} file(s) could not be migrated: " + "; ".join(errors))


def migrate_project(
    project_dir: str | Path,
    *,
    recipe_path: str | Path | None = None,
    geometry_path: str | Path | None = None,
    dry_run: bool = False,
) -> list[str]:
    """Migrate group docs and optional recipe/geometry files. Returns changed paths.

    A multi-scan project (``scans.json``) also migrates every scan folder
    (``scans/<id>/``) and ``registration/markers.json``
    (older versions: :func:`cloudet.data.markers.migrate_markers_doc`).

    Each file is migrated on its own: a file that cannot be read or migrated is
    left as it is and the others are migrated; then :class:`MigrationError`
    names every such file (and carries the changed ones).
    """
    for explicit in (recipe_path, geometry_path):
        if explicit is not None and not Path(explicit).is_file():
            raise FileNotFoundError(f"Migration input is missing or is not a file: {explicit}")
    changed: list[str] = []
    errors: list[str] = []
    _migrate_into(Path(project_dir), recipe_path, geometry_path, dry_run, changed, errors)
    if errors:
        raise MigrationError(changed, errors)
    return changed


def _migrate_file(path: Path, kind, migrate, dry_run: bool, changed: list[str], errors: list[str]) -> None:
    """``migrate(doc)`` -> the new document or None (current); written atomically unless ``dry_run``."""
    try:
        if kind is None:
            raw = read_json(path)
            kind = RECIPE if ("faces" in raw or "construct" in raw or raw.get("format") == RECIPE.name) else GEOMETRY
        new = migrate(load_payload(path, kind))
        if new is None:
            return
        if not dry_run:
            if kind is GROUP:
                store_payload(path, kind, new, attachments=lambda: previous_mark_attachments(path))
            else:
                store_payload(path, kind, new)
        changed.append(str(path))
    except Exception as e:  # one file never stops the others
        errors.append(f"{path}: {type(e).__name__}: {e}")


def _group_doc_migrated(doc):
    return migrate_group_doc(doc) if group_doc_needs_migrate(doc) else None


def _recipe_or_geometry_migrated(doc):
    # Heuristic: recipe has faces+construct; geometry has planes/lines/points.
    if "faces" in doc or "construct" in doc:
        return migrate_recipe(doc) if recipe_needs_migrate(doc) else None
    return migrate_geometry(doc) if geometry_needs_migrate(doc) else None


def _migrate_into(root: Path, recipe_path, geometry_path, dry_run: bool, changed: list[str],
                  errors: list[str]) -> None:
    if (root / "scans.json").is_file():
        directory = root / "scans"
        if directory.is_dir():
            for scan in list_dir(directory):
                if scan.is_dir():
                    _migrate_into(scan, None, None, dry_run, changed, errors)
        mp = markers_path(root)
        if mp.is_file():
            _migrate_file(mp, MARKERS, migrate_markers_doc, dry_run, changed, errors)

    groups_dir = root / "groups"
    if groups_dir.is_dir():
        for path in sorted(glob_files(groups_dir, "group_*.json")):
            if previous_mark_record_number(path) is None:
                continue
            _migrate_file(path, GROUP, _group_doc_migrated, dry_run, changed, errors)

    candidates: list[Path] = []
    if recipe_path is not None:
        candidates.append(Path(recipe_path))
    else:
        for name in ("geometry_recipe.json", "recipe.json"):
            p = root / name
            if p.is_file():
                candidates.append(p)
    if geometry_path is not None:
        candidates.append(Path(geometry_path))
    else:
        p = root / "geometry.json"
        if p.is_file():
            candidates.append(p)

    seen: set[Path] = set()
    for path in candidates:
        path = path.resolve()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        _migrate_file(path, None, _recipe_or_geometry_migrated, dry_run, changed, errors)
