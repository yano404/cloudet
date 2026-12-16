"""Convert names once and preserve the versions of the same linked inputs."""

from dataclasses import replace

import pytest

from cloudet.data.calculation_values import calculation_payload_version
from cloudet.data.formats import MARKERS, REFERENCES, SCANS
from cloudet.data.input_versions import input_versions, observation_version_changes
from cloudet.data.markers import load_markers
from cloudet.data.operations.operation_history import operation_history_path
from cloudet.data.osfiles import glob_files
from cloudet.data.record_backups import converted_backup_path, position_backup_path
from cloudet.data.references import load_references
from cloudet.data.scans import load_scans, save_scans
from cloudet.data.solution_catalogue import solution_stale
from cloudet.data.solutions import load_solution_entry, record_solution, save_solution
from cloudet.migrate.project_formats import migrate_project
from cloudet.migrate.record_conversion import load_conversion_payload
from tests.support.project_records import write_project_record


def file_snapshot(root):
    return {path: (path.stat().st_mtime_ns, path.read_bytes())
            for path in glob_files(root, "**/*") if path.is_file()}


@pytest.fixture
def named_position(project_root):
    scans = {"scans": [{"id": "a", "cloud": "a.ply", "fixed": True, "position": "Station"},
                       {"id": "b", "cloud": "b.ply", "position": "Station", "position_id": "mount"}],
             "positions": [{"id": "mount", "name": "Mount", "legacy_name": "Station"}]}
    location = {"xyz": [1, 2, 3], "position": "Station"}
    paths = [
        write_project_record(project_root / "scans.json", SCANS, scans),
        write_project_record(project_root / "registration/markers.json", MARKERS,
                             {"observations": [{"scan": "a", "marker": "Cone", **location}]}),
        write_project_record(project_root / "objects/references.json", REFERENCES,
                             {"points": [{"name": "Cone", "observations": [{"scan": "b", **location}]}]}),
    ]
    return {path: path.read_bytes() for path in paths}


def test_dry_run_plans_all_three(project_root, named_position):
    before = file_snapshot(project_root)
    archives = {converted_backup_path(position_backup_path(path)) for path in named_position}
    planned = set(named_position) | archives | {operation_history_path(project_root)}
    assert set(migrate_project(project_root, dry_run=True)) == set(map(str, planned))
    assert file_snapshot(project_root) == before


def test_references_share_id(project_root, named_position):
    migrate_project(project_root)
    scans = load_scans(project_root)
    marker, = load_markers(project_root).observations
    reference, = load_references(project_root).points[0].observations
    for linked in (scans.get("a"), scans.get("b"), marker, reference):
        assert (linked.position, linked.position_id) == ("", "mount")


def test_retains_all_original_records(project_root, named_position):
    migrate_project(project_root)
    for path, original in named_position.items():
        assert path.with_name(path.name + ".before-positions").read_bytes() == original


@pytest.fixture
def converted_solution(project_root, named_position):
    solution = record_solution("s0001", input_versions(project_root), adjustment_id="saved")
    save_solution(project_root, solution)
    migrate_project(project_root)
    return load_solution_entry(project_root, solution.id)


def test_saved_versions_still_match(project_root, converted_solution):
    assert solution_stale(project_root, converted_solution) == (False, [])


def test_observation_versions_still_match(project_root, named_position):
    formats = {"scans.json": SCANS, "markers.json": MARKERS, "references.json": REFERENCES}
    values = {path.relative_to(project_root).as_posix(): load_conversion_payload(path, formats[path.name])
              for path in named_position}
    recorded = {relative: calculation_payload_version(relative, payload) for relative, payload in values.items()}
    solution = record_solution("s0001", input_versions(project_root), adjustment_id="saved", observation_versions=recorded)
    save_solution(project_root, solution)
    before = file_snapshot(project_root)
    planned = migrate_project(project_root, dry_run=True)
    assert file_snapshot(project_root) == before
    assert set(migrate_project(project_root)) == set(planned)
    converted = load_solution_entry(project_root, solution.id)
    assert observation_version_changes(project_root, converted.extra["observation_versions"]) == {}


def test_reassigning_changes_version(project_root, converted_solution):
    scans = load_scans(project_root)
    moved = [replace(scan, position_id="") if scan.id == "a" else scan for scan in scans]
    save_scans(project_root, replace(scans, scans=moved))
    assert solution_stale(project_root, converted_solution) == (True, ["scans"])


def test_rebuilds_missing_archives(project_root, named_position, converted_solution):
    archives = {converted_backup_path(position_backup_path(path)) for path in named_position}
    for archive in archives:
        archive.unlink()

    assert set(migrate_project(project_root)) == set(map(str, archives))
    assert solution_stale(project_root, converted_solution) == (False, [])
