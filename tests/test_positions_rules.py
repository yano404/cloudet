"""Stable positions and explicit project naming and suggestion rules."""

import json
from dataclasses import replace

import numpy as np
import pytest

from cloudet.gui.register.objects_ops import marker_rows
from cloudet.register.object_edits import apply_marker_rows, edit_objects
from cloudet.register.position_edits import edit_position, move_scans
from cloudet.data.objects import Objects
from cloudet.data.object_storage import load_objects
from support import sample_name_rules
from support import read_project_json
from cloudet.data.position_migration import migrate_positions
from cloudet.data.input_versions import input_versions
from cloudet.data.name_rules import FaceRule, NameRules, ObjectRule, PATTERN
from cloudet.data.rules import RuleValues
from cloudet.data.settings import CloudetSettings, RegistrationParams, load_settings, save_settings
from cloudet.register.adjust import PairEdge, adjust
from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
from cloudet.data.observation_ownership import resolve_position_cones
from cloudet.data.scans import Scan, ScanSet, legacy_position_id, load_scans, save_scans


def test_migrate_and_rename_preserves_poses_members_and_cones(tmp_path):
    scans = ScanSet([Scan("a", "a.ply", fixed=True, position="位置 1"),
                     Scan("b", "b.ply", position="位置 1"), Scan("c", "c.ply", position="位置 2")])
    save_scans(tmp_path, scans)
    xyz = (1, 2, 3)
    markers = MarkerSet([Observation("a", "T4", xyz, position="位置 1"),
                         Observation("c", "T4", xyz, position="位置 2"),
                         Observation("no_scan", "T8", xyz, position="位置 15")], sigma_mm=.02)
    save_markers(tmp_path, markers)
    edge = np.eye(4)
    edges = [PairEdge("c", "b", edge, np.eye(6)), PairEdge("b", "a", edge, np.eye(6))]
    initial = adjust(scans, resolve_position_cones(markers, scans), edges)
    original = (tmp_path / "scans.json").read_bytes()

    assert migrate_positions(tmp_path)
    assert (tmp_path / "scans.json.before-positions").read_bytes() == original
    assert (tmp_path / "registration/markers.json.before-positions").exists()
    assert not migrate_positions(tmp_path)
    migrated = load_scans(tmp_path)
    pid = migrated.get("a").position_id
    assert migrated.get("b").position_id == pid
    assert len(migrated.positions) == 3
    assert migrated.matches_position_bindings(initial.device_positions)
    assert not any("position" in s for s in read_project_json(tmp_path / "scans.json")["scans"])
    keys = input_versions(tmp_path)
    edit_position(tmp_path, pid, "Left arm")
    renamed = load_scans(tmp_path)
    assert renamed.position_name(pid) == "Left arm"
    assert renamed.position_bindings() == migrated.position_bindings()
    assert input_versions(tmp_path) == keys
    assert load_markers(tmp_path).observations[0].position_id == pid
    resolved = resolve_position_cones(load_markers(tmp_path), renamed)
    assert [m.marker for m in resolved] == ["T4", "T4"]
    final = adjust(renamed, resolved, edges)
    assert [(e.source, e.target) for e in final.edges] == [("c", "b")]
    for scan in renamed.ids():
        np.testing.assert_array_equal(final.transforms[scan], initial.transforms[scan])


def test_unchanged_scan_membership_leaves_named_positions_on_disk(tmp_path):
    save_scans(tmp_path, ScanSet([Scan("a", "a.ply", position="Position 1")]))
    record = tmp_path / "scans.json"
    before = record.read_bytes()
    move_scans(tmp_path, legacy_position_id("Position 1"), {"a"}, replace_members=True)
    assert record.read_bytes() == before


def test_recognizes_specific_faces_and_reports_unread_names():
    rules = sample_name_rules()
    examples = {"ZBL1D21": ("Block One", "downstream flange", 21),
                "ZBL1D25": ("Block One", "downstream", 25),
                "ZPN1L17": ("Panel One", "left plate", 17)}
    for name, expected in examples.items():
        match, issue = rules.interpret(name)
        assert (match.object_name, match.face_name, match.marker) == expected and not issue
    assert rules.interpret("ZUNKNOWN21") == (None, "no object with {sym} UNKNOWN")
    assert rules.interpret("ZBL1X3") == (None, "Block One has no face with {face} X")


def test_overlapping_ranges_flag_the_marker_and_apply_only_fills_empty_rows(tmp_path):
    rules = NameRules((ObjectRule("Block One", ("BL1",), (
        FaceRule("downstream", "D"), FaceRule("flange", "D", "21–24"), FaceRule("bracket", "D", "22, 29"),
    )),), PATTERN)
    names = ("ZBL1D21", "ZBL1D22", "ZBL1D25", "ZBL1D26")
    save_photogrammetry(tmp_path, PhotoSet([PhotoPoint(name, (i, 0, 0)) for i, name in enumerate(names)]))
    edit_objects(tmp_path, "new object", "BL1", "Block One")
    edit_objects(tmp_path, "new face", "BL1", "downstream")
    edit_objects(tmp_path, "new face", "BL1", "hand-picked")
    edit_objects(tmp_path, "move photo", ("ZBL1D21",), "hand-picked")
    rows = marker_rows(rules, names, load_objects(tmp_path))
    assert rows[0].source == "hand" and "flange" in rows[0].note
    assert rows[1].problem == "two faces" and not rows[1].suggestion
    # A human edit after the preview is protected too.
    edit_objects(tmp_path, "move photo", ("ZBL1D26",), "hand-picked")
    assert apply_marker_rows(tmp_path, rows) == 1
    saved = load_objects(tmp_path)
    assert saved.face("hand-picked").photo == ("ZBL1D21", "ZBL1D26")
    assert saved.face("downstream").photo == ("ZBL1D25",)
    assert saved.face_of_photo("ZBL1D22") is None
    assert apply_marker_rows(tmp_path, rows) == 0


def test_changing_rules_keeps_assignments_and_use_choices(tmp_path):
    edit_objects(tmp_path, "new object", "rail", "Rail")
    edit_objects(tmp_path, "new face", "rail", "Rail support")
    original = load_objects(tmp_path)
    obs = MarkerSet([Observation("a", "T4", (1, 2, 3), use=False)])
    save_markers(tmp_path, obs)
    assert RuleValues().test_level(.005) == "suspect"
    assert RegistrationParams().min_blocks == 10 and RegistrationParams().min_inliers == 3000
    settings = CloudetSettings(name_rules=sample_name_rules())
    save_settings(tmp_path, replace(settings, rules=replace(settings.rules, strong_p=.006, same_plane_deg=5)))
    assert load_settings(tmp_path).rules.test_level(.005) == "strong"
    assert load_objects(tmp_path) == original and load_markers(tmp_path).observations == obs.observations


@pytest.mark.parametrize(("pattern", "point"), [
    ("Z{sym}{face}{num}", "ZBL1D21"),
    ("Z{sym}-{face}{num}", "ZBL1-D21"),
    ("P[{num}].{face}+{sym}$", "P[21].D+BL1$"),
])
def test_name_pattern_literal_text_and_field_order_survive_save(tmp_path, pattern, point):
    rules = replace(sample_name_rules(), pattern=pattern)
    save_settings(tmp_path, CloudetSettings(name_rules=rules))
    rules = load_settings(tmp_path).name_rules
    assert rules.pattern == pattern
    match, problem = rules.interpret(point)
    assert not problem
    assert (match.object_name, match.face_name, match.marker) == ("Block One", "downstream flange", 21)
    if pattern.startswith("P"):
        assert rules.interpret("P[21]xD+BL1$")[0] is None


def test_only_the_symbol_is_required_and_points_keep_their_unassigned_face(tmp_path):
    rules = NameRules((ObjectRule("BOX", ("BOX",)),), pattern="Z{sym}")
    match, problem = rules.interpret("ZBOX")
    assert not problem and match.object_name == "BOX"
    assert match.face_name is None and match.marker is None
    save_photogrammetry(tmp_path, PhotoSet([PhotoPoint("ZBOX", (0, 0, 0))]))
    rows = marker_rows(rules, ["ZBOX"], Objects())
    assert rows[0].target == "BOX" and apply_marker_rows(tmp_path, rows) == 0
    assert load_objects(tmp_path) is None


def test_apply_creates_local_face_names_and_uses_the_existing_face(tmp_path):
    rules = NameRules(tuple(ObjectRule(obj, (symbol,), (FaceRule("D", "D"),))
                            for obj, symbol in (("Block One", "BL1"), ("BOX", "BOX"))), PATTERN)
    names = ("ZBL1D21", "ZBOXD21")
    save_photogrammetry(tmp_path, PhotoSet([PhotoPoint(name, (i, 0, 0)) for i, name in enumerate(names)]))
    edit_objects(tmp_path, "new object", "BL1", "Block One")
    edit_objects(tmp_path, "new face", "BL1", "D")
    rows = marker_rows(rules, names, load_objects(tmp_path))
    assert apply_marker_rows(tmp_path, rows) == 2
    objs = load_objects(tmp_path)
    first, second = [objs.face_of_photo(name) for name in names]
    assert first.name == second.name == "D"
    assert first.id == "D" and first.id != second.id
    assert [objs.owner(face.id).name for face in (first, second)] == ["Block One", "BOX"]
    assert [row.target for row in marker_rows(rules, names, objs)] == ["Block One › D", "BOX › D"]
