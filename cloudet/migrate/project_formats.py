"""Upgrade recorded formats explicitly, preserving each original file."""

from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Callable

from cloudet.data.exports import export_record
from cloudet.data.files import project_reader, project_writer, read_bytes, require_committed_update
from cloudet.data.formats import (
    GEOMETRY, GROUP, MARKERS, MARK_PLANE, MATCHES, OBJECTS, PHOTOGRAMMETRY, RECIPE, SETTINGS, TRANSFORMS,
    encode_payload, validate_payload,
)
from cloudet.data.mark_planes.availability import old_mark_work, previous_mark_record_number, require_mark_planes
from cloudet.data.mark_planes.paths import parse_name
from cloudet.data.mark_planes.reader import read_plane_record
from cloudet.data.operations.catalogue_records import object_region_attachments, objects_path
from cloudet.data.operations.operation_history import operation_history_path
from cloudet.data.osfiles import glob_files
from cloudet.data.photo_matches import matches_path
from cloudet.data.photogrammetry import photogrammetry_path
from cloudet.data.operations.project_seed import initialize_converted_project_history
from cloudet.data.records import conversion_backup_path
from cloudet.data.registration_files import pending_previous, transforms_path
from cloudet.data.scans import scans_path
from cloudet.data.schema import recipe_needs_conversion
from cloudet.data.settings import settings_from_document
from cloudet.data.survey.paths import FACE_RECIPE_EXPORT, MEASURE_GEOMETRY_EXPORT, SURVEY_RECIPE
from cloudet.data.survey.result_format import MEASURE_RESULTS, validate_survey_record
from cloudet.migrate.check_locations import migrate_check_locations, require_consistent_check_index
from cloudet.migrate.conversion_notice import mark_conversion_notice
from cloudet.migrate.geometry_records import geometry_needs_migrate, migrate_geometry, migrate_saved_plane
from cloudet.migrate.history_records import history_conversion_path, migrate_operation_history
from cloudet.migrate.input_backups import convert_input_backups, migrate_matching
from cloudet.migrate.mark_plane_conversion import convert_mark_planes, unassigned_markers
from cloudet.migrate.marker_records import migrate_markers_doc
from cloudet.migrate.overlap_generations import migrate_overlap_generation
from cloudet.migrate.position_records import migrate_position_records
from cloudet.migrate.previous_adjustment import migrate_previous_adjustment
from cloudet.migrate.previous_mark_records import group_doc_needs_migrate, migrate_group_doc, previous_mark_attachments
from cloudet.migrate.record_conversion import (
    ConversionPreview, conversion_adjustment_identity, decode_conversion_record, preview_conversion, preview_export_conversion,
    publish_conversion, publish_export_conversion,
)
from cloudet.migrate.record_locations import project_records, scan_record_directories
from cloudet.migrate.recipe_records import migrate_recipe
from cloudet.migrate.export_choices import migrate_export_choices
from cloudet.migrate.result_versions import migrate_result_versions
from cloudet.migrate.solution_locations import migrate_solution_locations
from cloudet.migrate.settings_records import migrate_adjustment_settings, migrate_settings


class MigrationError(ValueError):
    """Report refused records together with the paths successfully processed."""

    def __init__(self, changed: list[str], errors: list[str]):
        self.changed, self.errors = list(changed), list(errors)
        super().__init__(f"{len(errors)} file(s) could not be migrated: " + "; ".join(errors))


@dataclass(frozen=True)
class WorkspaceMigration:
    """The Mark conversion and the remaining project record updates."""

    mark_groups: bool
    planes: tuple = ()
    unassigned: tuple = ()
    changed: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


def migrate_workspace(root, *, recipe_path=None, geometry_path=None, dry_run=False, warn=None):
    """Bring Mark planes, project records and their history through conversion in order."""
    root = Path(root).resolve()
    _, explicit = _conversion_inputs(recipe_path, geometry_path)
    access = project_reader if dry_run else project_writer
    with ExitStack() as locks:
        for folder in _conversion_lock_folders(root, explicit):
            locks.enter_context(access(folder))
        mark_groups = old_mark_work(root)
        planes = convert_mark_planes(root, dry_run=dry_run) if mark_groups else ()
        if dry_run and mark_groups:
            return WorkspaceMigration(mark_groups, planes)
        unassigned = tuple(unassigned_markers(root)) if planes else ()
        needs_history = objects_path(root).is_file() or (root / SURVEY_RECIPE).is_file()
        try:
            changed = migrate_project(root, recipe_path=recipe_path, geometry_path=geometry_path, dry_run=dry_run,
                                      operation_history=needs_history, warn=warn)
        except MigrationError as error:
            return WorkspaceMigration(mark_groups, planes, unassigned, tuple(error.changed), tuple(error.errors))
        return WorkspaceMigration(mark_groups, planes, unassigned, tuple(changed))


def migrate_project(
    project_dir: str | Path,
    *,
    recipe_path: str | Path | None = None,
    geometry_path: str | Path | None = None,
    dry_run: bool = False,
    operation_history: bool = False,
    warn: Callable[[str], None] | None = None,
) -> list[str]:
    """Convert known project records, returning the files changed or planned."""
    root = Path(project_dir).resolve()
    selected, explicit = _conversion_inputs(recipe_path, geometry_path)
    migration = _ProjectMigration(root, dry_run, warn=warn)
    access = project_reader if dry_run else project_writer
    with ExitStack() as locks:
        for folder in _conversion_lock_folders(root, explicit):
            locks.enter_context(access(folder))
            require_committed_update(folder)
        for kind, path in selected.items():
            if path.resolve() != explicit[kind]:
                raise ValueError(f"{path.name}: the selected file changed before conversion; choose it again.")
        if operation_history and not operation_history_path(root).is_file():
            require_mark_planes(root)
        if pending_previous(root):
            raise ValueError("A solution save was interrupted. Recover it before converting this project.")
        require_consistent_check_index(root)
        if not dry_run and history_conversion_path(root) is not None:
            _verify_history_conversion(root)
        migration.convert_directory(root, explicit)
        migration.convert_related_records()
        needs_history = operation_history or scans_path(root).is_file() or operation_history_path(root).is_file()
        if needs_history and not migration.errors:
            migration.convert_history(allow_seed=mark_conversion_notice(root) is None)
    if migration.errors:
        raise MigrationError(migration.changed, migration.errors)
    return migration.changed


def _conversion_inputs(recipe_path, geometry_path):
    selected = {kind.name: Path(path) for kind, path in ((RECIPE, recipe_path), (GEOMETRY, geometry_path))
                if path is not None}
    explicit = {kind: path.resolve() for kind, path in selected.items()}
    for kind, path in explicit.items():
        if not path.is_file():
            raise FileNotFoundError(f"Migration input is missing or is not a file: {selected[kind]}")
    return selected, explicit


def _conversion_lock_folders(root, explicit):
    return sorted({root, *(path.parent for path in explicit.values() if not path.is_relative_to(root))})


def _verify_history_conversion(root):
    # Check the linked records before replacing any independent project files.
    preview = _ProjectMigration(root, dry_run=True)
    for path, kind in ((objects_path(root), OBJECTS), (root / SURVEY_RECIPE, RECIPE),
                       (photogrammetry_path(root), PHOTOGRAMMETRY), (matches_path(root), MATCHES)):
        if path.is_file():
            preview.convert_file(path, kind)
    if not preview.errors:
        preview.convert_history(allow_seed=False)
    if preview.errors:
        raise MigrationError([], preview.errors)


@dataclass
class _ProjectMigration:
    root: Path
    dry_run: bool
    warn: Callable[[str], None] | None = None
    changed: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    seen: set[Path] = field(default_factory=set)
    preview: dict[Path, ConversionPreview] = field(default_factory=dict)

    def convert_history(self, *, allow_seed):
        """Convert stored operations, or seed an already converted project."""
        try:
            paths = migrate_operation_history(self.root, dry_run=self.dry_run, preview=self.preview)
            if not paths and allow_seed:
                transforms = transforms_path(self.root)
                adjustment = (conversion_adjustment_identity(transforms, derive_only=True)
                              if not self.dry_run and transforms.is_file() else None)
                seed = initialize_converted_project_history(self.root, adjustment, dry_run=self.dry_run)
                paths = () if seed is None else (seed,)
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.errors.append(f"operations.json: {error}")
        else:
            self.changed.extend(str(path) for path in paths if str(path) not in self.changed)

    def convert_related_records(self):
        """Convert record sets after the individual records have been validated."""
        preview = self.preview if self.dry_run else None
        for operation in (partial(migrate_position_records, preview=preview), migrate_solution_locations,
                          migrate_check_locations, partial(migrate_overlap_generation, warn=self.warn),
                          partial(migrate_previous_adjustment, preview=preview), partial(migrate_result_versions, preview=preview),
                          partial(migrate_export_choices, preview=preview)):
            try:
                paths = operation(self.root, dry_run=self.dry_run)
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.errors.append(f"{self.root}: {type(error).__name__}: {error}")
            else:
                self.changed.extend(str(path) for path in paths if str(path) not in self.changed)

    def convert_directory(self, root: Path, explicit):
        for path, kind in project_records(root):
            self.convert_file(path, kind)
        if scans_path(root).is_file():
            for scan in scan_record_directories(root):
                self.convert_directory(scan, {})
        groups = root / "groups"
        for path in sorted(glob_files(groups, "group_*.json")):
            if previous_mark_record_number(path) is not None and path.is_file():
                self.convert_file(path, GROUP)
        for kind, defaults in ((RECIPE, ("geometry_recipe.json", "recipe.json")), (GEOMETRY, ("geometry.json",))):
            supplied = explicit.get(kind.name)
            if supplied is not None:
                self.convert_file(Path(supplied), kind, external=True)
            else:
                for name in defaults:
                    if (path := root / name).is_file():
                        self.convert_file(path, kind)

    def convert_file(self, path, kind, *, external=False):
        path = path.resolve()
        if path in self.seen:
            return
        self.seen.add(path)
        try:
            if not external and not path.is_relative_to(self.root):
                raise ValueError("the record points outside the project")
            contents = read_bytes(path)
            export = {RECIPE: FACE_RECIPE_EXPORT, GEOMETRY: MEASURE_GEOMETRY_EXPORT}.get(kind)
            portable = export_record(path, export, contents) if export is not None else None
            if portable is not None:
                self.convert_export(path, kind, export, portable, contents)
                return
            source, previous_version = decode_conversion_record(kind, contents, path)
            payload = validate_payload(path, kind, source["body"], units=source["units"], version=source["version"])
            changed = _upgraded_payload(path, kind, payload, source_version=previous_version)
            pending = None
            if previous_version is not None or changed is not None:
                pending = conversion_backup_path(path, contents, previous_version)
                self.convert_payload(path, kind, source, previous_version, changed)
            archives = convert_input_backups(path, kind, contents, pending, dry_run=self.dry_run)
            self.changed.extend(str(archive) for archive in archives)
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.errors.append(f"{path}: {type(error).__name__}: {error}")

    def convert_export(self, path, kind, export, document, original):
        updated = _upgraded_payload(path, kind, document["body"])
        if updated is None:
            return
        if self.dry_run:
            self.preview[path] = preview_export_conversion(path, export, document, updated, original)
        else:
            publish_export_conversion(path, export, document, updated, original)
        self.changed.append(str(path))

    def convert_payload(self, path, kind, source, previous_version, changed):
        body = source["body"] if changed is None else encode_payload(kind, changed)
        converted = validate_payload(path, kind, body)
        if kind is SETTINGS:
            settings_from_document(converted, warn=lambda _message: None)
        if kind is MEASURE_RESULTS:
            validate_survey_record(body, path.stem)
        attachments = _record_attachments(path, kind, converted)
        document = {**source, "body": body}
        if self.dry_run:
            self.preview[path] = preview_conversion(path, kind, document, previous_version, read_bytes(path))
        else:
            publish_conversion(path, kind, document, previous_version, attachments=attachments)
        self.changed.append(str(path))


def _record_attachments(path, kind, payload):
    if kind is GROUP:
        files = tuple(previous_mark_attachments(path))
    elif kind is MARK_PLANE:
        owner = parse_name(path.name)
        if owner is None or owner.role != "json":
            raise ValueError("the plane record does not have a canonical name")
        plane = read_plane_record(path.parent, owner.plane_id, path, document=payload)
        files = tuple(attachment for attachment in (plane.ply, plane.indices, *plane.inliers.values()) if attachment)
    elif kind is OBJECTS:
        files = tuple(object_region_attachments(path, payload))
    else:
        return ()
    for attachment in files:
        if not attachment.is_file() or not attachment.resolve().is_relative_to(path.parent):
            raise ValueError(f"cannot preserve the attachment {attachment.name}")
    return files


_PAYLOAD_UPGRADES = {
    SETTINGS: lambda path, payload, _version: migrate_settings(path.parent, payload),
    TRANSFORMS: lambda path, payload, _version: migrate_adjustment_settings(path.parent.parent, payload),
    MARKERS: lambda _path, payload, _version: migrate_markers_doc(payload),
    MATCHES: lambda path, payload, version: migrate_matching(path, payload, source_version=version),
    MARK_PLANE: lambda _path, payload, _version: migrate_saved_plane(payload),
    GROUP: lambda _path, payload, _version: migrate_group_doc(payload) if group_doc_needs_migrate(payload) else None,
    RECIPE: lambda _path, payload, _version: migrate_recipe(payload) if recipe_needs_conversion(payload) else None,
    GEOMETRY: lambda _path, payload, _version: migrate_geometry(payload) if geometry_needs_migrate(payload) else None,
}


def _upgraded_payload(path, kind, payload, *, source_version=None):
    upgrade = _PAYLOAD_UPGRADES.get(kind)
    return None if upgrade is None else upgrade(path, payload, source_version)
