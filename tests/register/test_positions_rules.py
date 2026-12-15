"""Stable positions and explicit project naming and suggestion rules."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cloudet.gui.register.objects_ops import name_rule_marker_rows
from cloudet.data.object_edits import apply_marker_rows
from cloudet.surfaces.catalogue_edits import edit_objects
from cloudet.register.position_edits import edit_position, move_scans
from cloudet.data.objects import Objects
from cloudet.data.object_faces import Face
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.operations.operation_controls import SUPPRESS_OPERATION
from cloudet.data.formats import MARKERS, SCANS
from tests.support.project_records import sample_name_rules
from tests.support.project_records import read_project_json
from cloudet.data.records import UnsupportedRecord
from cloudet.migrate.project_formats import migrate_project
from cloudet.measure.history.rows import measure_timeline
from cloudet.measure.history.changes import change_measure_action
from cloudet.data.input_versions import input_versions
from cloudet.data.name_rules import FaceRule, NameRules, ObjectRule, PATTERN
from cloudet.data.rules import RuleValues
from cloudet.data.settings import CloudetSettings, RegistrationParams, load_settings, save_settings
from cloudet.register.adjust import PairEdge, adjust
from cloudet.data.markers import MarkerSet, Observation, load_markers, markers_doc, save_markers
from cloudet.data.photo_edits import photogrammetry_digest
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, load_photogrammetry, save_photogrammetry
from cloudet.data.observation_ownership import resolve_position_cones
from cloudet.data.scans import Scan, ScanSet, legacy_position_id, load_scans
from tests.support.project_records import write_project_record


@pytest.fixture
def migrated_positions(tmp_path):
    scans = ScanSet([Scan("a", "a.ply", fixed=True, position="位置 1"),
                     Scan("b", "b.ply", position="位置 1"), Scan("c", "c.ply", position="位置 2")])
    records = [{"id": scan.id, "cloud": scan.cloud, "fixed": scan.fixed, "position": scan.position} for scan in scans]
    write_project_record(tmp_path / "scans.json", SCANS, {"scans": records})
    xyz = (1, 2, 3)
    markers = MarkerSet([Observation("a", "T4", xyz, position="位置 1"),
                         Observation("c", "T4", xyz, position="位置 2"),
                         Observation("no_scan", "T8", xyz, position="位置 15")], sigma_mm=.02)
    write_project_record(tmp_path / "registration" / "markers.json", MARKERS, markers_doc(markers))
    edge = np.eye(4)
    edges = [PairEdge("c", "b", edge, np.eye(6)), PairEdge("b", "a", edge, np.eye(6))]
    initial = adjust(scans, resolve_position_cones(markers, scans), edges)
    original = (tmp_path / "scans.json").read_bytes()

    assert migrate_project(tmp_path)
    return original, initial, edges, load_scans(tmp_path)


def test_migration_keeps_the_input_files(tmp_path, migrated_positions):
    original, *_ = migrated_positions
    assert (tmp_path / "scans.json.before-positions").read_bytes() == original
    assert (tmp_path / "registration/markers.json.before-positions").exists()
    assert not migrate_project(tmp_path)


def test_migration_keeps_membership(tmp_path, migrated_positions):
    """Migration preserves position membership."""
    _, initial, _, migrated = migrated_positions
    pid = migrated.get("a").position_id
    assert migrated.get("b").position_id == pid
    assert len(migrated.positions) == 3
    assert migrated.matches_position_bindings(initial.device_positions)
    assert not any("position" in scan for scan in read_project_json(tmp_path / "scans.json")["scans"])


@pytest.fixture
def renamed_positions(tmp_path, migrated_positions):
    *_, migrated = migrated_positions
    pid = migrated.get("a").position_id
    keys = input_versions(tmp_path)
    edit_position(tmp_path, pid, "Left arm")
    return load_scans(tmp_path), pid, keys


def test_rename_changes_only_label(tmp_path, migrated_positions, renamed_positions):
    """Renaming a position changes only its label."""
    *_, migrated = migrated_positions
    renamed, pid, keys = renamed_positions
    assert renamed.position_name(pid) == "Left arm"
    assert renamed.position_bindings() == migrated.position_bindings()
    assert input_versions(tmp_path) == keys


def test_cones_follow_renamed_position_id(tmp_path, renamed_positions):
    """Cones follow the position id after renaming."""
    renamed, pid, _ = renamed_positions
    assert load_markers(tmp_path).observations[0].position_id == pid
    resolved = resolve_position_cones(load_markers(tmp_path), renamed)
    assert [row.marker for row in resolved] == ["T4", "T4"]


def test_migration_keeps_solution(tmp_path, migrated_positions, renamed_positions):
    """Migrating positions preserves the solution."""
    _, initial, edges, _ = migrated_positions
    renamed, _, _ = renamed_positions
    resolved = resolve_position_cones(load_markers(tmp_path), renamed)
    final = adjust(renamed, resolved, edges)
    assert [(e.source, e.target) for e in final.edges] == [("c", "b")]
    for scan in renamed.ids():
        np.testing.assert_array_equal(final.transforms[scan], initial.transforms[scan])


def test_position_edit_requires_conversion(tmp_path):
    record = write_project_record(tmp_path / "scans.json", SCANS,
                                  {"scans": [{"id": "a", "cloud": "a.ply", "position": "Position 1"}]})
    before = record.read_bytes()
    with pytest.raises(UnsupportedRecord, match="cloudet migrate"):
        move_scans(tmp_path, legacy_position_id("Position 1"), {"a"}, replace_members=True)
    assert record.read_bytes() == before


@pytest.mark.parametrize("name, expected", [
    ("ZBL1D21", ("Block One", "downstream flange", 21)),
    ("ZBL1D25", ("Block One", "downstream", 25)),
    ("ZPN1L17", ("Panel One", "left plate", 17)),
])
def test_marker_number_selects_the_face(name, expected):
    match, issue = sample_name_rules().interpret(name)
    assert (match.object_name, match.face_name, match.marker) == expected and not issue


@pytest.mark.parametrize("name, issue", [
    ("ZUNKNOWN21", "no object with {sym} UNKNOWN"),
    ("ZBL1X3", "Block One has no face with {face} X"),
])
def test_unrecognized_parts_are_reported(name, issue):
    assert sample_name_rules().interpret(name) == (None, issue)


@pytest.fixture
def named_photogrammetry(tmp_path):
    project = tmp_path
    rules = NameRules((ObjectRule("Block One", ("BL1",), (
        FaceRule("downstream", "D"), FaceRule("flange", "D", "21–24"), FaceRule("bracket", "D", "22, 29"),
    )),), PATTERN)
    names = ("ZBL1D21", "ZBL1D22", "ZBL1D25", "ZBL1D26")
    save_photogrammetry(project, PhotoSet([PhotoPoint(name, (i, 0, 0)) for i, name in enumerate(names)]))
    return project, rules, names


@pytest.fixture
def marker_project(named_photogrammetry):
    project, rules, names = named_photogrammetry
    edit_objects(project, "new object", "BL1", "Block One")
    edit_objects(project, "new face", "BL1", "downstream")
    catalogue = edit_objects(project, "new face", "BL1", "hand-picked")
    face_ids = {face.name: face.id for face in catalogue.object("BL1").faces}
    edit_objects(project, "move photo", ("ZBL1D21",), face_ids["hand-picked"])
    return project, rules, names, face_ids


@pytest.fixture
def marker_preview(marker_project):
    project, rules, names, face_ids = marker_project
    return name_rule_marker_rows(rules, names, load_objects(project)), face_ids


def test_preview_shows_hand_assignment(marker_preview):
    """Preview shows the existing hand assignment."""
    rows, _ = marker_preview
    assert rows[0].source == "hand" and "flange" in rows[0].note


def test_overlapping_ranges_are_flagged(marker_preview):
    """Preview flags overlapping face ranges."""
    rows, _ = marker_preview
    assert rows[1].problem == "two faces" and not rows[1].suggestion


def apply_saved_rows(root, rows):
    catalogue = load_objects(root) or Objects()
    names = {point.name for point in load_photogrammetry(root).points}
    _, count = apply_marker_rows(root, rows, catalogue, names, expected_photo_digest=photogrammetry_digest(root))
    return count


def test_apply_fills_only_clear_empty_rows(tmp_path, marker_preview):
    """Applying the preview fills only unambiguous empty rows."""
    rows, face_ids = marker_preview
    # A human edit after the preview is protected too.
    edit_objects(tmp_path, "move photo", ("ZBL1D26",), face_ids["hand-picked"])
    assert apply_saved_rows(tmp_path, rows) == 1
    saved = load_objects(tmp_path)
    assert saved.face(face_ids["hand-picked"]).photo == ("ZBL1D21", "ZBL1D26")
    assert saved.face(face_ids["downstream"]).photo == ("ZBL1D25",)
    assert saved.face_of_photo("ZBL1D22") is None
    assert apply_saved_rows(tmp_path, rows) == 0


def test_recorded_move_keeps_hand_origin(named_photogrammetry):
    project, rules, names = named_photogrammetry
    name = names[-1]
    catalogue = Objects()
    face = Face("target", "Target", made={"by": "photo-names"})
    catalogue.add_face(face)
    save_objects(project, catalogue)

    edit_objects(project, "move photo", name, face.id)

    assert name_rule_marker_rows(rules, [name], load_objects(project))[0].source == "hand"


def test_reads_rule_origin_on_hand_face(marker_project, marker_preview):
    project, rules, names, _ = marker_project
    rows, _ = marker_preview
    apply_saved_rows(project, rows)

    saved = load_objects(project)

    assert name_rule_marker_rows(rules, names, saved)[2].source == "rule"


def test_suppression_restores_rule_origin(marker_project, marker_preview):
    project, rules, names, faces = marker_project
    rows, _ = marker_preview
    apply_saved_rows(project, rows)
    point = names[2]
    edit_objects(project, "move photo", point, faces["hand-picked"], workspace="measure")
    edit_objects(project, "move photo", point, faces["downstream"], workspace="measure")

    history, moves = measure_timeline(project)
    change_measure_action(project, history.history_version, moves[0].operation.identity,
                          SUPPRESS_OPERATION, {"suppressed": True})

    row, = name_rule_marker_rows(rules, [point], load_objects(project))
    assert row.source == "rule"


@pytest.fixture
def changed_rules(tmp_path):
    edit_objects(tmp_path, "new object", "rail", "Rail")
    edit_objects(tmp_path, "new face", "rail", "Rail support")
    original = load_objects(tmp_path)
    obs = MarkerSet([Observation("a", "T4", (1, 2, 3), use=False)])
    save_markers(tmp_path, obs)
    settings = CloudetSettings(name_rules=sample_name_rules())
    save_settings(tmp_path, replace(settings, rules=replace(settings.rules, strong_p=.006, same_plane_deg=5)))
    return original, obs


def test_new_threshold_changes_test_mark(tmp_path, changed_rules):
    """Changed threshold is used for the test mark."""
    assert RuleValues().test_level(.005) == "suspect"
    assert load_settings(tmp_path).rules.test_level(.005) == "strong"


def test_overlap_defaults_match_thresholds():
    """Overlap defaults match the original thresholds."""
    assert RegistrationParams().min_blocks == 10 and RegistrationParams().min_inliers == 3000


def test_rules_preserve_manual_assignments(tmp_path, changed_rules):
    """Rules leave manual assignments unchanged."""
    original, _ = changed_rules
    assert load_objects(tmp_path) == original


def test_rules_preserve_excluded_cones(tmp_path, changed_rules):
    """Rules leave excluded cones unchanged."""
    _, observations = changed_rules
    assert load_markers(tmp_path).observations == observations.observations


@pytest.mark.parametrize(("pattern", "point"), [
    ("Z{sym}{face}{num}", "ZBL1D21"),
    ("Z{sym}-{face}{num}", "ZBL1-D21"),
    ("P[{num}].{face}+{sym}$", "P[21].D+BL1$"),
])
def test_loads_saved_pattern(tmp_path, pattern, point):
    """The user pattern is restored from settings."""
    rules = replace(sample_name_rules(), pattern=pattern)
    save_settings(tmp_path, CloudetSettings(name_rules=rules))
    rules = load_settings(tmp_path).name_rules
    assert rules.pattern == pattern
    match, problem = rules.interpret(point)
    assert not problem
    assert (match.object_name, match.face_name, match.marker) == ("Block One", "downstream flange", 21)
    if pattern.startswith("P"):
        assert rules.interpret("P[21]xD+BL1$")[0] is None


@pytest.fixture
def object_only_rules():
    return NameRules((ObjectRule("BOX", ("BOX",)),), pattern="Z{sym}")


def test_pattern_can_name_only_the_object(object_only_rules):
    rules = object_only_rules
    match, problem = rules.interpret("ZBOX")
    assert not problem and match.object_name == "BOX"
    assert match.face_name is None and match.marker is None


def test_object_only_matches_create_no_face(tmp_path, object_only_rules):
    """Object only match does not create a face."""
    rules = object_only_rules
    save_photogrammetry(tmp_path, PhotoSet([PhotoPoint("ZBOX", (0, 0, 0))]))
    rows = name_rule_marker_rows(rules, ["ZBOX"], Objects())
    assert rows[0].target == "BOX" and apply_saved_rows(tmp_path, rows) == 0
    assert load_objects(tmp_path) is None


@pytest.fixture
def applied_face_names(tmp_path):
    rules = NameRules(tuple(ObjectRule(obj, (symbol,), (FaceRule("D", "D"),))
                            for obj, symbol in (("Block One", "BL1"), ("BOX", "BOX"))), PATTERN)
    names = ("ZBL1D21", "ZBOXD21")
    save_photogrammetry(tmp_path, PhotoSet([PhotoPoint(name, (i, 0, 0)) for i, name in enumerate(names)]))
    edit_objects(tmp_path, "new object", "BL1", "Block One")
    catalogue = edit_objects(tmp_path, "new face", "BL1", "D")
    existing, = catalogue.object("BL1").faces
    rows = name_rule_marker_rows(rules, names, catalogue)
    assert apply_saved_rows(tmp_path, rows) == 2
    return rules, names, existing.id, load_objects(tmp_path)


def test_faces_are_named_in_their_objects(applied_face_names):
    """Rule application names faces in their own objects."""
    rules, names, _, objs = applied_face_names
    first, second = [objs.face_of_photo(name) for name in names]
    assert first.name == second.name == "D"
    assert first.id != second.id
    assert [objs.owner(face.id).name for face in (first, second)] == ["Block One", "BOX"]
    assert [row.target for row in name_rule_marker_rows(rules, names, objs)] == ["Block One › D", "BOX › D"]


def test_apply_reuses_saved_face_id(applied_face_names):
    """Rule application reuses the saved face id."""
    _, names, identity, objs = applied_face_names
    assert objs.face_of_photo(names[0]).id == identity
