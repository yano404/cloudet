"""Schema migration: recipe v1→v2, plane abcd→normal/d, migrate CLI."""

from __future__ import annotations

import json

import numpy as np
import pytest

from cloudet.cli import main
from cloudet.cli.storage import build_migrate_parser
from cloudet.core.plane import Plane
from cloudet.data.files import file_digest, read_json, write_json_atomic
from cloudet.data.formats import (
    COMPLETE, EDGES, MARKERS, MARK_PLANE, MATCHES, OBJECTS, PHOTOGRAMMETRY, REFERENCES,
    SCANS, SETTINGS, SOLUTION, SOLUTION_NAMES, TRANSFORMS, load_payload, store_payload,
)
from cloudet.data.input_versions import input_versions, observation_version_changes
from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
from cloudet.data.osfiles import glob_files
from cloudet.data.record_backups import restore_record_backup
from cloudet.data.records import edit_timestamp, record_backup_paths
from cloudet.data.references import RefObservation, RefPoint, References, load_references, save_references
from cloudet.data.registration_files import previous_dir, verify_previous_files
from cloudet.data.scans import DevicePosition, Scan, ScanSet, load_scans, save_scans
from cloudet.data.solution_catalogue import solution_names
from cloudet.data.solutions import check_solution, load_solutions, record_solution
from cloudet.data.survey.result_format import MEASURE_RESULTS
from cloudet.measure.survey_workflow import run_survey
from tests.support.project_records import read_project_json, save_plane
from tests.support.survey_testbed import picked_project
from cloudet.data.schema import (
    RECIPE_VERSION,
    migrate_recipe,
    plane_from_json,
    plane_to_json,
)
from cloudet.migrate.geometry_records import migrate_geometry
from cloudet.migrate.previous_mark_records import migrate_group_doc
from cloudet.migrate.project_formats import MigrationError, migrate_project


def test_plane_json_roundtrip():
    plane = Plane(np.array([0.0, 0.0, 1.0]), -12.5)
    rec = plane_to_json(plane)
    assert "normal" in rec and "d" in rec
    assert "abcd" not in rec
    back = plane_from_json(rec)
    np.testing.assert_allclose(back.as_array(), plane.as_array())


def test_plane_from_legacy_abcd():
    plane = plane_from_json({"abcd": [0.0, 1.0, 0.0, -3.0]})
    np.testing.assert_allclose(plane.as_array(), [0.0, 1.0, 0.0, -3.0])


@pytest.fixture
def migrated_recipe():
    return migrate_recipe({
        "version": 1,
        "units": "mm",
        "faces": {"wall": {"from": "group", "name": "G0"}},
        "construct": [
            {"id": "in", "op": "offset", "of": "wall", "distance_mm": 1.0},
            {"id": "axis", "op": "intersect_planes", "a": "in", "b": "wall"},
            {"id": "hit", "op": "intersect_normal_plane", "src": "wall", "dst": "in"},
        ],
        "measures": [
            {"id": "d", "op": "distance_points", "a": "p0", "b": "p1"},
            {"id": "ap", "op": "angle_planes", "a": "wall", "b": "in"},
        ],
    })


def test_recipe_renames_geometry_operands(migrated_recipe):
    """Recipe migration renames construction operands."""
    offset, intersection, normal = migrated_recipe["construct"]
    assert migrated_recipe["version"] == RECIPE_VERSION
    assert offset["plane"] == "wall"
    assert "of" not in offset
    assert intersection["plane_a"] == "in"
    assert intersection["plane_b"] == "wall"
    assert "a" not in intersection
    assert normal["source_plane"] == "wall"
    assert normal["destination_plane"] == "in"


def test_recipe_renames_measurement_operands(migrated_recipe):
    """Recipe migration renames measurement operands."""
    distance, angle = migrated_recipe["measures"]
    assert distance["point_a"] == "p0"
    assert angle["plane_a"] == "wall"


@pytest.fixture
def migrated_geometry():
    return migrate_geometry({
        "planes": {
            "wall": {"kind": "plane", "abcd": [0.0, 0.0, 1.0, 0.0], "of": ["src"], "provenance": "offset"}
        },
        "lines": {},
        "points": {},
        "recipe": {"echo": {
            "version": 1, "construct": [{"id": "in", "op": "offset", "of": "wall", "distance_mm": 1.0}]
        }},
    })


def test_geometry_updates_plane_record(migrated_geometry):
    """Geometry migration updates plane record."""
    wall = migrated_geometry["planes"]["wall"]
    assert wall["normal"] == [0.0, 0.0, 1.0]
    assert wall["d"] == 0.0
    assert "abcd" not in wall
    assert wall["parents"] == ["src"]
    assert "of" not in wall


def test_geometry_updates_recipe_echo(migrated_geometry):
    """Geometry migration updates recipe echo."""
    assert migrated_geometry["recipe"]["echo"]["construct"][0]["plane"] == "wall"


def test_migrate_group_doc():
    doc = {
        "fit": {
            "planes": [
                {
                    "plane_index": 0,
                    "abcd": [1.0, 0.0, 0.0, -2.0],
                    "status": "ok",
                }
            ]
        }
    }
    out = migrate_group_doc(doc)
    p = out["fit"]["planes"][0]
    assert p["normal"] == [1.0, 0.0, 0.0]
    assert p["d"] == -2.0
    assert "abcd" not in p


@pytest.fixture
def project_root(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    return root


@pytest.fixture
def older_project(project_root):
    groups = project_root / "groups"
    groups.mkdir()
    group = groups / "group_000.json"
    group.write_text(json.dumps({
        "fit": {"planes": [{"plane_index": 0, "abcd": [0.0, 0.0, 1.0, -1.0], "status": "ok"}]}
    }))
    (project_root / "recipe.json").write_text(json.dumps({
        "version": 1, "faces": {},
        "construct": [{"id": "in", "op": "offset", "of": "wall", "distance_mm": 1.0}],
    }))
    (project_root / "geometry.json").write_text(json.dumps({
        "planes": {"wall": {"abcd": [1.0, 0.0, 0.0, 0.0], "of": ["x"]}},
        "lines": {}, "points": {},
    }))
    return project_root, group


def test_project_dry_run_lists_changes(older_project):
    """Project dry run lists changes without writing."""
    root, group = older_project
    assert len(migrate_project(root, dry_run=True)) == 3
    assert read_project_json(group)["fit"]["planes"][0]["abcd"]


def test_cli_dry_run_does_not_write(older_project):
    """Cli dry run leaves project unchanged."""
    root, group = older_project
    assert main(["migrate", str(root), "--dry-run"]) == 0
    assert "abcd" in read_project_json(group)["fit"]["planes"][0]


@pytest.mark.parametrize("option", ["--recipe", "--geometry"])
def test_missing_explicit_input_refuses_run(older_project, capsys, option):
    root, group = older_project
    original = group.read_bytes()
    missing = root / "missing.json"

    assert main(["migrate", str(root), option, str(missing)]) == 1
    assert "Migration input is missing" in capsys.readouterr().err
    assert group.read_bytes() == original


@pytest.fixture
def cli_migrated_project(older_project):
    root, _ = older_project
    assert main(["migrate", str(root)]) == 0
    return older_project


def test_cli_migrates_project_records(cli_migrated_project):
    root, group = cli_migrated_project
    plane = read_project_json(group)["fit"]["planes"][0]
    assert plane["normal"] == [0.0, 0.0, 1.0]
    assert "abcd" not in plane
    recipe = read_project_json(root / "recipe.json")
    assert recipe["version"] == RECIPE_VERSION
    assert recipe["construct"][0]["plane"] == "wall"
    wall = read_project_json(root / "geometry.json")["planes"]["wall"]
    assert wall["parents"] == ["x"]
    assert "abcd" not in wall


def test_migrated_project_needs_no_changes(cli_migrated_project):
    root, _ = cli_migrated_project
    assert migrate_project(root) == []


def test_migrate_parser():
    p = build_migrate_parser()
    args = p.parse_args(["proj", "--recipe", "r.json", "--geometry", "g.json", "--dry-run"])
    assert args.project_dir == "proj"
    assert args.recipe == "r.json"
    assert args.geometry == "g.json"
    assert args.dry_run is True


def write_flat(root, name, payload):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture
def saved_photo_version(project_root):
    relative = "registration/photogrammetry.json"
    path = write_flat(project_root, relative, {"points": [{"name": "P1", "xyz": [3, 2, 1]}]})
    versions = {relative: file_digest(path)}
    solution = record_solution("s0001", input_versions(project_root))
    migrate_project(project_root)
    return path, versions, solution


def test_wrapped_photo_has_same_version(project_root, saved_photo_version):
    _, versions, _ = saved_photo_version
    assert observation_version_changes(project_root, versions) == {}


def test_photo_edit_changes_version(project_root, saved_photo_version):
    path, versions, _ = saved_photo_version
    store_payload(path, PHOTOGRAMMETRY, {"points": [{"name": "P1", "xyz": [3, 2, 4]}]})
    assert observation_version_changes(project_root, versions) == {next(iter(versions)): "changed"}


def test_photo_remains_current(project_root, saved_photo_version):
    _, _, solution = saved_photo_version
    _, inputs = check_solution(project_root, solution)
    assert next(entry.status for entry in inputs if entry.input == "photogrammetry") == "same"


@pytest.fixture
def current_payloads(project_root):
    records = {
        "settings.json": (SETTINGS, {"view": {"max_points": 1200}}),
        "scans.json": (SCANS, {"scans": [{"id": "a", "cloud": "a.ply", "fixed": True}]}),
        "registration/markers.json": (MARKERS, {
            "version": 3, "observations": [{"scan": "a", "marker": "C1", "xyz": [1, 2, 3]}],
        }),
        "registration/photogrammetry.json": (PHOTOGRAMMETRY, {"points": [{"name": "P1", "xyz": [3, 2, 1]}]}),
        "registration/photogrammetry_matches.json": (MATCHES, {"pairs": []}),
        "registration/transforms.json": (TRANSFORMS, {"transforms": {"a": np.eye(4).tolist()}}),
        "registration/edges/index.json": (EDGES, {"centers": {"a": [1, 2, 3]}}),
        "objects/references.json": (REFERENCES, {"points": []}),
        "objects/objects.json": (OBJECTS, {"objects": [], "unassigned": []}),
        "objects/solutions/s0001.json": (SOLUTION, {"id": "s0001", "inputs": {}}),
        "objects/solutions/names.json": (SOLUTION_NAMES, {"names": {"s0001": "first"}}),
    }
    return {write_flat(project_root, name, payload): kind for name, (kind, payload) in records.items()}


def snapshot(root):
    return {path: (path.stat().st_mtime_ns, path.read_bytes())
            for path in glob_files(root, "**/*") if path.is_file()}


def test_dry_run_lists_every_record(project_root, current_payloads):
    original = snapshot(project_root)
    assert set(migrate_project(project_root, dry_run=True)) == {str(path) for path in current_payloads}
    assert snapshot(project_root) == original


@pytest.fixture
def upgraded_payloads(project_root, current_payloads):
    before = {path: load_payload(path, kind) for path, kind in current_payloads.items()}
    original = {path: path.read_bytes() for path in current_payloads}
    assert set(migrate_project(project_root)) == {str(path) for path in current_payloads}
    return before, original


def test_preserves_values(current_payloads, upgraded_payloads):
    before, _ = upgraded_payloads
    for path, kind in current_payloads.items():
        assert json.loads(path.read_bytes())["format"] == kind.name
        assert load_payload(path, kind) == before[path]


def test_repetition_has_no_writes(project_root, upgraded_payloads):
    before = snapshot(project_root)
    assert migrate_project(project_root) == []
    assert snapshot(project_root) == before


def test_original_is_kept(current_payloads, upgraded_payloads):
    _, original = upgraded_payloads
    for path, data in original.items():
        backup, = (candidate for candidate in record_backup_paths(path, current_payloads[path]) if candidate.is_file())
        assert backup.read_bytes() == data


def test_can_restore_pick_attachment(project_root):
    record = write_flat(project_root, "objects/objects.json", {
        "objects": [], "unassigned": [{"id": "face", "name": "Plane", "sources": [
            {"kind": "pick", "scan": "a", "region": {"file": "picks/region.npy"}},
        ]}],
    })
    original = record.read_bytes()
    attachment = record.parent / "picks" / "region.npy"
    attachment.parent.mkdir()
    np.save(attachment, np.arange(3, dtype=np.int64))
    migrate_project(project_root)

    restored = project_root / "restore" / "objects.json"
    backup, = (candidate for candidate in record_backup_paths(record, OBJECTS) if candidate.is_file())
    restore_record_backup(backup, restored)

    assert restored.read_bytes() == original
    assert (restored.parent / "picks" / attachment.name).read_bytes() == attachment.read_bytes()


def test_can_restore_plane_attachments(project_root):
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    record = save_plane(project_root, 0, "Plane", points, np.arange(len(points)), None, None)
    payload = load_payload(record, MARK_PLANE)
    record.write_text(json.dumps(payload), encoding="utf-8")
    original = record.read_bytes()

    assert migrate_project(project_root) == [str(record)]
    restored_folder = project_root / "restore" / "planes"
    backup, = (candidate for candidate in record_backup_paths(record, MARK_PLANE) if candidate.is_file())
    restore_record_backup(backup, restored_folder / record.name)

    assert (restored_folder / record.name).read_bytes() == original
    for index in ("ply_file", "indices_file"):
        assert (restored_folder / payload[index]).read_bytes() == (record.parent / payload[index]).read_bytes()


def test_rejected_record_is_unchanged(project_root):
    invalid = write_flat(project_root, "settings.json", {"version": 99})
    original = invalid.read_bytes()
    with pytest.raises(MigrationError, match="settings.json"):
        migrate_project(project_root)
    assert invalid.read_bytes() == original


@pytest.fixture
def named_position(project_root):
    model = DevicePosition("mount", "Mount", legacy_name="Station")
    scans = ScanSet([Scan("a", "a.ply", fixed=True, position="Station"),
                     Scan("b", "b.ply", position="Station", position_id=model.id)], (model,))
    paths = [
        save_scans(project_root, scans),
        save_markers(project_root, MarkerSet([Observation("a", "Cone", (1, 2, 3), position="Station")])),
        save_references(project_root, References([
            RefPoint("Cone", observations=[RefObservation("b", (2, 3, 4), position="Station")]),
        ])),
    ]
    return {path: path.read_bytes() for path in paths}


def test_dry_run_lists_position_links(project_root, named_position):
    before = snapshot(project_root)
    assert set(migrate_project(project_root, dry_run=True)) == {str(path) for path in named_position}
    assert snapshot(project_root) == before


def test_references_share_the_same_position(project_root, named_position):
    migrate_project(project_root)
    scans = load_scans(project_root)
    marker, = load_markers(project_root).observations
    reference, = load_references(project_root).points[0].observations
    for linked in (scans.get("a"), scans.get("b"), marker, reference):
        assert (linked.position, linked.position_id) == ("", "mount")


def test_named_links_keep_original_group(project_root, named_position):
    migrate_project(project_root)
    for path, original in named_position.items():
        assert path.with_name(path.name + ".before-positions").read_bytes() == original


@pytest.fixture
def earlier_solution(project_root):
    record = write_flat(project_root, "objects/runs/first.json",
                        {"id": "first", "created": edit_timestamp(), "inputs": {}, "transforms": "adjusted"})
    names = write_flat(project_root, "objects/run_names.json", {"names": {"first": "Saved first"}})
    return {path: path.read_bytes() for path in (record, names)}


def test_copies_saved_solution(project_root, earlier_solution):
    before = load_solutions(project_root)
    migrate_project(project_root)
    assert (project_root / "objects/solutions/first.json").is_file()
    assert load_solutions(project_root) == before


def test_keeps_the_visible_solution_name(project_root, earlier_solution):
    migrate_project(project_root)
    assert solution_names(project_root) == {"first": "Saved first"}
    for path, original in earlier_solution.items():
        assert path.read_bytes() == original


def test_current_solution_wins(project_root, earlier_solution):
    current = project_root / "objects/solutions/first.json"
    store_payload(current, SOLUTION, {"id": "first", "created": edit_timestamp(), "inputs": {}, "transforms": "current"})
    original = current.read_bytes()
    migrate_project(project_root)
    assert current.read_bytes() == original


def test_relocation_is_idempotent(project_root, earlier_solution):
    migrate_project(project_root)
    before = snapshot(project_root)
    assert migrate_project(project_root) == []
    assert snapshot(project_root) == before


def test_migrates_saved_comparison_text(project_root):
    picked_project(project_root)
    run = run_survey(project_root)
    document = read_json(run.saved)
    document["version"] = 1
    values = document["body"]["comparisons"]["front"][0]
    values.pop("investigation", None)
    values["advice"] = "tilt not checked (one source)"
    write_json_atomic(run.saved, document)

    assert str(run.saved) in migrate_project(project_root)

    updated = read_json(run.saved)
    assert updated["version"] == MEASURE_RESULTS.version
    assert updated["body"]["comparisons"]["front"][0]["investigation"] == "one_source"


@pytest.fixture
def previous_adjustment(project_root):
    transform = write_flat(project_root, "registration/previous/transforms.json",
                           {"transforms": {"a": np.eye(4).tolist()}})
    covariance = transform.parent / "covariance.npz"
    np.savez(covariance, pose=np.eye(6))
    manifest = store_payload(transform.parent / "complete.json", COMPLETE, {
        "files": {path.name: file_digest(path) for path in (transform, covariance)},
    }, root=project_root)
    return transform, covariance, manifest


def test_previous_hashes_match_afterwards(project_root, previous_adjustment):
    transform, covariance, manifest = previous_adjustment
    original_covariance = covariance.read_bytes()
    assert set(migrate_project(project_root)) == {str(transform), str(manifest)}
    verify_previous_files(previous_dir(project_root), load_payload(manifest, COMPLETE)["files"])
    assert covariance.read_bytes() == original_covariance


def test_invalid_bundle_is_kept(project_root, previous_adjustment):
    _, covariance, _ = previous_adjustment
    covariance.write_bytes(b"replacement")
    before = snapshot(project_root)
    with pytest.raises(MigrationError, match="hash for covariance.npz"):
        migrate_project(project_root)
    assert snapshot(project_root) == before


def test_interrupted_save_blocks_conversion(project_root):
    (project_root / "registration" / "previous.new").mkdir(parents=True)
    source = write_flat(project_root, "settings.json", {"registration": {}})
    previous = source.read_bytes()
    with pytest.raises(ValueError, match="solution save was interrupted"):
        migrate_project(project_root)
    assert source.read_bytes() == previous
