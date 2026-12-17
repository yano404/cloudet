"""Stable positions and explicit project naming and suggestion rules."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cloudet.gui.register.objects_ops import name_rule_marker_rows
from cloudet.gui.register.solutions import SolutionsTab
from cloudet.data.object_edits import apply_marker_rows
from cloudet.surfaces.catalogue_edits import edit_objects
from cloudet.register.position_edits import edit_position, move_scans
from cloudet.data.objects import Objects
from cloudet.data.object_faces import Face
from cloudet.data.object_storage import load_objects, object_catalogue_payload, objects_path, save_objects
from cloudet.data.operations.operation_history import PROJECT_INPUT, operation_history_path, read_operation_history
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.formats import SCANS, TRANSFORMS, store_payload
from tests.support.project_records import sample_name_rules
from cloudet.data.records import UnsupportedRecord, edit_entry, read_record
from cloudet.data.registration_files import load_registration, transforms_path
from cloudet.measure.history.rows import measure_timeline
from cloudet.measure.history.changes import TimelineCommand, change_measure_action
from cloudet.data.input_versions import input_versions
from cloudet.data.name_rules import FaceRule, NameRules, ObjectRule, PATTERN
from cloudet.data.rules import RuleValues
from cloudet.data.settings import CloudetSettings, RegistrationParams, load_settings, save_settings
from cloudet.register.adjust import PairEdge, adjust
from cloudet.register.loo import leave_one_out
from cloudet.register.results import adjust_project, restore_previous
from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
from cloudet.data.photo_edits import photogrammetry_digest
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, load_photogrammetry, save_photogrammetry
from cloudet.data.observation_ownership import resolve_position_cones
from cloudet.data.scans import DevicePosition, Scan, ScanSet, load_scans, save_scans
from tests.support.catalogue_changes import catalogue_changes
from tests.support.project_records import write_project_record, save_operation_history
from tests.support.reference_testbed import HELD, saved_reference_project


@pytest.fixture
def current_positions(tmp_path):
    scans = ScanSet([
        Scan("a", "a.ply", fixed=True, position_id="left"),
        Scan("b", "b.ply", position_id="left"),
        Scan("c", "c.ply", position_id="right"),
    ], (DevicePosition("left", "位置 1"), DevicePosition("right", "位置 2"),
        DevicePosition("unused", "位置 15")))
    save_scans(tmp_path, scans)
    xyz = (1, 2, 3)
    save_markers(tmp_path, MarkerSet([
        Observation("a", "T4", xyz, position_id="left"),
        Observation("c", "T4", xyz, position_id="right"),
        Observation("no_scan", "T8", xyz, position_id="unused"),
    ], sigma_mm=.02))
    return scans


def test_rename_changes_only_label(tmp_path, current_positions):
    """Renaming a position changes only its label."""
    pid = current_positions.get("a").position_id
    keys = input_versions(tmp_path)
    edit_position(tmp_path, pid, "Left arm")
    renamed = load_scans(tmp_path)

    assert renamed.position_name(pid) == "Left arm"
    assert renamed.position_bindings() == current_positions.position_bindings()
    assert input_versions(tmp_path) == keys


def test_cones_follow_renamed_position_id(tmp_path, current_positions):
    """Cones follow the position id after renaming."""
    pid = current_positions.get("a").position_id
    edit_position(tmp_path, pid, "Left arm")
    markers = load_markers(tmp_path)
    assert markers.observations[0].position_id == pid
    resolved = resolve_position_cones(markers, load_scans(tmp_path))
    assert [(row.scan, row.marker) for row in resolved] == [("a", "T4"), ("c", "T4")]


def test_position_rename_keeps_edges_and_transforms(tmp_path, current_positions):
    markers = load_markers(tmp_path)
    edge = np.eye(4)
    edge[0, 3] = .25
    edges = [PairEdge("c", "b", edge, np.eye(6)), PairEdge("b", "a", edge, np.eye(6))]
    initial = adjust(current_positions, resolve_position_cones(markers, current_positions), edges)

    edit_position(tmp_path, current_positions.get("a").position_id, "Left arm")
    renamed = load_scans(tmp_path)
    resolved = resolve_position_cones(load_markers(tmp_path), renamed)
    final = adjust(renamed, resolved, edges)
    assert [(e.source, e.target) for e in initial.edges] == [("c", "b")]
    assert [(e.source, e.target) for e in final.edges] == [(e.source, e.target) for e in initial.edges]
    for scan in renamed.ids():
        np.testing.assert_array_equal(final.transforms[scan], initial.transforms[scan])


def test_position_edit_refuses_name_based_membership(tmp_path):
    record = write_project_record(tmp_path / "scans.json", SCANS,
                                  {"scans": [{"id": "a", "cloud": "a.ply", "position": "Position 1"}]})
    before = record.read_bytes()
    with pytest.raises(UnsupportedRecord, match="positions still use names") as failure:
        move_scans(tmp_path, "left", {"a"}, replace_members=True)
    assert "migrate" not in str(failure.value)
    assert record.read_bytes() == before


def test_check_and_solution_status_compare_the_saved_position_ids(tmp_path):
    root = saved_reference_project(tmp_path, match_stickers=False)
    scans = load_scans(root)
    left = DevicePosition("left", "Left arm")
    right = DevicePosition("right", "left")
    assigned = [replace(row, position_id=key) for row, key in zip(scans, ("left", "right", ""))]
    save_scans(root, ScanSet(assigned, (left, right)))
    adjust_project(root, HELD)
    document = load_registration(root)
    assert document["device_positions"] == {"a": "left", "b": "right"}

    def displayed_change():
        view = SimpleNamespace(scans=load_scans(root))
        tab = SimpleNamespace(window=SimpleNamespace(project_state=SimpleNamespace(view=view)))
        return SolutionsTab._position_staleness(tab, load_registration(root), False, [])

    assert leave_one_out(root, HELD, save=False)["adjustment_id"] == document["adjustment_id"]
    assert displayed_change() == (False, [])
    edit_position(root, "left", "Renamed left arm")
    assert leave_one_out(root, HELD, save=False)["adjustment_id"] == document["adjustment_id"]
    assert displayed_change() == (False, [])
    assert load_scans(root).get("c").position_key == ""

    path = transforms_path(root)
    envelope = read_record(path, TRANSFORMS)
    older = {**document, "device_positions": {"a": "old-left", "b": "right"}}
    store_payload(path, TRANSFORMS, older, root=root, inputs=envelope["inputs"])
    archived = path.read_bytes()
    adjust_project(root, HELD)
    assert restore_previous(root)["device_positions"] == older["device_positions"]
    assert path.read_bytes() == archived
    with pytest.raises(ValueError, match="device positions changed"):
        leave_one_out(root, HELD, save=False)
    assert displayed_change() == (True, ["device positions"])

    restore_previous(root)
    assert displayed_change() == (False, [])
    current = load_scans(root)
    save_scans(root, replace(current, scans=[replace(row, position_id="") if row.id == "a" else row for row in current]))
    with pytest.raises(ValueError, match="device positions changed"):
        leave_one_out(root, HELD, save=False)
    assert displayed_change() == (True, ["device positions"])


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
                          TimelineCommand.SUPPRESS, {"suppressed": True})

    row, = name_rule_marker_rows(rules, [point], load_objects(project))
    assert row.source == "rule"


@pytest.mark.parametrize("seeded", [False, True], ids=["catalogue", "seed"])
def test_saved_notes_do_not_override_a_faces_creation_method(named_photogrammetry, seeded):
    project, rules, names = named_photogrammetry
    hand, ruled = names[0], names[2]
    objects = Objects(unassigned=[Face("hand", "Hand", photo=(hand,)),
                                  Face("rule", "Rule", photo=(ruled,), made={"by": "photo-names"})])
    objects.edits = [edit_entry("assign photogrammetry by name rule", hand, None, "hand"),
                     edit_entry("move photogrammetry point", ruled, None, "rule"),
                     edit_entry("operator note", ruled, None, "Keep this note")]
    path = save_objects(project, objects)
    if seeded:
        edit_objects(project, "rename face", "hand", "Hand reassessed", workspace="measure")
        seed = read_operation_history(project).operations[0]
        assert seed.values["catalogue"]["edits"] == objects.edits
    paths = tuple(file for file in (path, operation_history_path(project)) if file.is_file())
    saved = tuple(file.read_bytes() for file in paths)

    reloaded = load_objects(project)
    rows = name_rule_marker_rows(rules, (hand, ruled), reloaded)
    assert [row.source for row in rows] == ["hand", "rule"]
    assert Counter(row.source for row in rows) == {"hand": 1, "rule": 1}
    assert (reloaded.face_of_photo(hand).id, reloaded.face_of_photo(ruled).id) == ("hand", "rule")
    assert reloaded.edits == objects.edits
    assert tuple(file.read_bytes() for file in paths) == saved


@pytest.mark.parametrize("carrier", ["snapshot", "difference"])
def test_input_notes_do_not_override_applied_photo_assignments(marker_project, marker_preview, carrier):
    project, rules, names, faces = marker_project
    rows, _ = marker_preview
    apply_saved_rows(project, rows)
    hand, ruled = names[0], names[2]
    history = read_operation_history(project)
    original = object_catalogue_payload(load_objects(project))
    changed = deepcopy(original)
    changed["edits"] = [edit_entry("assign photogrammetry by name rule", hand, None, faces["hand-picked"]),
                        edit_entry("operator note", ruled, None, "Keep this note")]
    values = {"catalogue": changed} if carrier == "snapshot" else {"catalogue_changes": catalogue_changes(original, changed)}
    revised = history.appending((record_operation(PROJECT_INPUT, values=values),))
    save_operation_history(project, revised, expected_version=history.history_version)
    path = objects_path(project)
    original_bytes = path.read_bytes()
    projection = path.rename(project / "original-catalogue.json")
    saved = operation_history_path(project).read_bytes()

    reloaded = load_objects(project)
    rows = name_rule_marker_rows(rules, (hand, ruled), reloaded)
    assert [row.source for row in rows] == ["hand", "rule"]
    assert Counter(row.source for row in rows) == {"hand": 1, "rule": 1}
    assert (reloaded.face_of_photo(hand).id, reloaded.face_of_photo(ruled).id) == (faces["hand-picked"], faces["downstream"])
    assert reloaded.edits == changed["edits"]
    assert not path.exists() and projection.read_bytes() == original_bytes
    assert operation_history_path(project).read_bytes() == saved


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
