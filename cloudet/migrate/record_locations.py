"""Locate the established project records that can be converted in place."""

from pathlib import Path

from cloudet.data.formats import (
    CHECK, EDGES, EXCLUSIONS, EXPORT_PENDING, MANIFEST, MARKERS, MARK_PLANE, MARK_PLANE_CONVERSION, MATCHES,
    OBJECTS, PHOTOGRAMMETRY, REFERENCES, RECIPE, SCANS, SETTINGS, SOLUTION, SOLUTION_NAMES, TRANSFORMS,
)
from cloudet.data.layout import SCANS_SUBDIR
from cloudet.data.mark_planes.paths import parse_name, planes_dir
from cloudet.data.markers import markers_path
from cloudet.data.object_storage import objects_path
from cloudet.data.osfiles import glob_files, list_dir
from cloudet.data.overlap_exclusions import exclusions_path
from cloudet.data.photo_matches import matches_path
from cloudet.data.photogrammetry import photogrammetry_path
from cloudet.data.references import references_path
from cloudet.data.registration_files import CHECK_FILENAME, edges_dir, registration_dir, transforms_path
from cloudet.data.scans import scans_path
from cloudet.data.solutions import NAMES_FILE, solutions_dir
from cloudet.data.sticker_export_status import pending_path
from cloudet.data.survey.paths import SURVEY_RECIPE, SURVEY_RESULTS
from cloudet.data.survey.result_format import MEASURE_RESULTS
from cloudet.migrate.previous_mark_records import MARK_CONVERSION_INDEX


def scan_record_directories(root: Path):
    """Locate scan projects owned by the project directory."""
    folder = root / SCANS_SUBDIR
    if not folder.is_dir():
        return ()
    return tuple(scan for scan in list_dir(folder) if scan.is_dir() and scan.resolve().is_relative_to(root))


def project_records(root: Path):
    """List project files by their recorded purpose, excluding backups and caches."""
    registration = registration_dir(root)
    solutions = solutions_dir(root)
    known = {
        root / "settings.json": SETTINGS,
        root / "manifest.json": MANIFEST,
        root / MARK_CONVERSION_INDEX: MARK_PLANE_CONVERSION,
        scans_path(root): SCANS,
        markers_path(root): MARKERS,
        photogrammetry_path(root): PHOTOGRAMMETRY,
        matches_path(root): MATCHES,
        references_path(root): REFERENCES,
        exclusions_path(root): EXCLUSIONS,
        pending_path(root): EXPORT_PENDING,
        objects_path(root): OBJECTS,
        transforms_path(root): TRANSFORMS,
        edges_dir(root) / "index.json": EDGES,
        registration / CHECK_FILENAME: CHECK,
        solutions / NAMES_FILE: SOLUTION_NAMES,
        root / SURVEY_RECIPE: RECIPE,
    }
    for folder, pattern, kind in (
        (registration, "transforms_*.json", TRANSFORMS),
        (registration, "leave_one_out_*.json", CHECK),
        (registration / "checks", "leave_one_out_*.json", CHECK),
        (solutions, "*.json", SOLUTION),
        (root / SURVEY_RESULTS, "*.json", MEASURE_RESULTS),
    ):
        for path in sorted(glob_files(folder, pattern)):
            if not path.name.endswith(".bak.json"):
                known.setdefault(path, kind)
    for path in sorted(glob_files(planes_dir(root), "plane_*.json")):
        parts = parse_name(path.name)
        if parts is not None and parts.role == "json":
            known[path] = MARK_PLANE
    return ((path, kind) for path, kind in known.items() if path.is_file())
