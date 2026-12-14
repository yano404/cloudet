"""Explain the required conversion before the project opens for editing."""

import os
from pathlib import Path
from shlex import quote

from cloudet.data.files import read_bytes
from cloudet.data.formats import CHECK, COMPLETE, MARK_PLANE, RECIPE, TRANSFORMS, load_payload
from cloudet.data.mark_planes.availability import (
    MarkConversionRequired, previous_group_record_paths, previous_mark_folders, require_mark_planes,
)
from cloudet.data.registration_files import ADJUSTMENT_FILES, CHECK_FILENAME, COMPLETE_FILENAME, previous_dir
from cloudet.data.records import UnsupportedRecord
from cloudet.data.schema import recipe_needs_conversion
from cloudet.migrate.history_records import history_conversion_path
from cloudet.migrate.record_conversion import load_conversion_payload
from cloudet.migrate.record_locations import project_records, scan_record_directories
from cloudet.migrate.solution_locations import unmoved_solution_records


def project_conversion_notice(root):
    """Return one list of the files and commands needed before opening the project."""
    root = Path(root).resolve()
    directories = (root, *scan_record_directories(root))
    required = _ordinary_conversions(root, directories)
    mark_notice = mark_conversion_notice(root)
    if not required and mark_notice is None:
        return None
    summary = "Run cloudet migrate before opening this project." if required else mark_notice
    argument = _project_argument(root)
    lines = [summary]
    if required:
        lines.append(f"cloudet migrate {argument}")
    if mark_notice is not None:
        lines.append(f"cloudet convert-project {argument}")
    lines.append("")
    files = (*required, *_mark_conversion_files(directories))
    lines.extend(str(path.relative_to(root)) for path in sorted(set(files)))
    return "\n".join(lines)


def _project_argument(root):
    path = str(root)
    if os.name == "nt":
        return "'" + path.replace("'", "''") + "'"
    return quote(path)


def mark_conversion_notice(root):
    """Describe the Mark layout conversion required before editing its planes."""
    try:
        require_mark_planes(root)
    except MarkConversionRequired as error:
        return str(error)
    return None


def _ordinary_conversions(root, directories):
    files = [path for directory in directories for path, kind in project_records(directory)
             if path.resolve().is_relative_to(root) and _needs_conversion(path, kind)]
    try:
        history = history_conversion_path(root)
    except (OSError, ValueError):
        history = None
    if history is not None and history.resolve().is_relative_to(root):
        files.append(history)
    previous = previous_dir(root)
    for name, kind in ((ADJUSTMENT_FILES[0], TRANSFORMS), (CHECK_FILENAME, CHECK), (COMPLETE_FILENAME, COMPLETE)):
        path = previous / name
        if path.is_file() and path.resolve().is_relative_to(root) and _needs_conversion(path, kind):
            files.append(path)
    for path, (_, kind) in unmoved_solution_records(root).items():
        if path.resolve().is_relative_to(root) and _is_convertible(path, kind):
            files.append(path)
    return files


def _mark_conversion_files(directories):
    for scan in directories:
        for folder in previous_mark_folders(scan):
            yield from previous_group_record_paths(folder)


def _needs_conversion(path, kind):
    try:
        payload = load_payload(path, kind, contents=read_bytes(path))
        if kind is RECIPE:
            return recipe_needs_conversion(payload)
        if kind is MARK_PLANE:
            plane = (payload.get("fit") or {}).get("plane")
            return isinstance(plane, dict) and "abcd" in plane
    except UnsupportedRecord:
        return _is_convertible(path, kind)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False
    return False


def _is_convertible(path, kind):
    try:
        load_conversion_payload(path, kind)
    except (OSError, ValueError, TypeError, KeyError):
        return False
    return True
