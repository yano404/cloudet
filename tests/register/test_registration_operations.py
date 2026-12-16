"""Connect explicit Register commands to the results they publish."""

from dataclasses import replace
from math import hypot

import numpy as np
import pytest

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data import project_updates
from cloudet.data.files import json_file_bytes
from cloudet.data.formats import SCANS, SETTINGS, SOLUTION, TRANSFORMS
from cloudet.data.operations.operation_history import PROJECT_SEED, operation_history_path, read_operation_history
from cloudet.data.records import UnsupportedRecord, read_record
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.photo_matches import load_matches, match_document
from cloudet.data.registration_files import registration_dir, transforms_path
from cloudet.data.scans import DevicePosition, Scan, ScanSet, load_scans, save_scans, scans_path
from cloudet.data.operations.settings_edits import save_settings_changes
from cloudet.data.settings import load_settings, save_settings
from cloudet.data.solution_catalogue import rename_solution
from cloudet.data.solutions import check_solution, load_solution_entry, solutions_dir
from cloudet.register.adjustment_inputs import inputs_in_use
from cloudet.register.matching import change_project_match
from tests.support.edit_testbed import recorded_edit
from tests.support.photo_replay import replay_photo_registration
from cloudet.register.photo_matching import LLP_POINT_SIGMA_MM, match_project
from cloudet.register.position_edits import edit_position, move_scans
from cloudet.register.position_history import RENAME_POSITION, replay_position_edits
from cloudet.register.precheck import precheck
from cloudet.register.results import adjust_project, adjustment_with_inputs, use_in_measure
from cloudet.register.solution_commands import keep_solution
from tests.support.reference_testbed import HELD, saved_reference_project


@pytest.fixture
def project_folder(tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    return folder


@pytest.fixture
def placed_network(project_folder):
    root = saved_reference_project(project_folder)
    settings = load_settings(root)
    save_settings(root, replace(settings, registration=HELD))
    return root


@pytest.fixture
def added_actions(placed_network):
    offset = len(read_operation_history(placed_network).operations)
    return lambda: read_operation_history(placed_network).operations[offset:]


def test_precheck_preserves_saved_steps(placed_network, added_actions):
    precheck(placed_network, HELD)

    assert not added_actions()


def test_first_position_preserves_its_seed(project_folder):
    save_scans(project_folder, ScanSet())
    position = edit_position(project_folder, None, "West")

    seed, action = read_operation_history(project_folder).operations
    assert seed.kind == PROJECT_SEED
    assert not seed.values["register"][SCANS.name].get("positions")
    assert action.creates == (f"position:{position}",)


@pytest.fixture
def named_scan(project_folder):
    save_scans(project_folder, ScanSet([Scan("left", "left.ply")]))
    return project_folder


def test_replays_assignments(named_scan):
    position = edit_position(named_scan, None, "West")
    edit_position(named_scan, position, "Near")
    move_scans(named_scan, position, ("left",))

    saved = load_scans(named_scan)
    rebuilt = replay_position_edits(read_operation_history(named_scan))
    assert rebuilt.state.with_scans(saved) == saved


def test_undo_revisits_prior_assignments(named_scan):
    initial = load_scans(named_scan)
    position, create = recorded_edit(named_scan, edit_position, None, "West")
    created = load_scans(named_scan)
    _, rename = recorded_edit(named_scan, edit_position, position, "Near")
    renamed = load_scans(named_scan)
    _, move = recorded_edit(named_scan, move_scans, position, ("left",))

    for edit, expected in ((move, renamed), (rename, created), (create, initial)):
        edit.restore_records(undo=True)
        assert load_scans(named_scan) == expected


def test_undo_refuses_an_added_scan(named_scan):
    position = edit_position(named_scan, None, "West")
    _, edit = recorded_edit(named_scan, move_scans, position, ("left",))
    updated = load_scans(named_scan)
    extra = Scan("right", "right.ply", label="New reading")
    save_scans(named_scan, replace(updated, scans=[*updated.scans, extra]))

    with pytest.raises(CalculationRefused, match="scans.json changed"):
        edit.restore_records(undo=True)

    assert load_scans(named_scan).get("right") == extra


def test_undo_keeps_previous_name(named_scan):
    original = DevicePosition("side", "Here")
    previous = load_scans(named_scan)
    save_scans(named_scan, replace(previous, positions=(original,)))
    old_action = record_operation(RENAME_POSITION, targets=("position:side",), values={"name": "East"})
    earlier = replace(original, name="East")
    with publish_project_actions(named_scan, (old_action,), (scans_path(named_scan),)):
        save_scans(named_scan, replace(previous, positions=(earlier,)))

    _, edit = recorded_edit(named_scan, edit_position, "side", "Near")
    edit.restore_records(undo=True)

    assert load_scans(named_scan).positions == (earlier,)
    assert read_operation_history(named_scan).operations[-1] == old_action


def test_undo_removes_first_saved_record(project_folder):
    _, edit = recorded_edit(project_folder, edit_position, None, "West")

    edit.restore_records(undo=True)

    assert load_scans(project_folder) is None


def test_kept_solution_cites_its_inputs(placed_network, added_actions):
    pending, versions = adjustment_with_inputs(placed_network, HELD)
    assert not added_actions()
    saved, message = keep_solution(placed_network, pending, versions, name="Baseline")
    assert not message

    record = read_record(solutions_dir(placed_network) / f"{saved.id}.json", SOLUTION)
    action, = added_actions()
    assert action.kind == "register.solution.keep"
    assert {entry["path"] for entry in record["inputs"]} >= {entry["path"] for entry in pending.inputs}
    assert record["body"]["observation_versions"] == pending.snapshot.observation_versions()
    assert not record["body"]["inputs"]


def test_current_kept_solution_can_be_replayed(placed_network):
    pending, versions = adjustment_with_inputs(placed_network, HELD)
    saved, _ = keep_solution(placed_network, pending, versions)
    poses = transforms_path(placed_network, saved.id)
    original = poses.read_bytes()

    reopened = load_solution_entry(placed_network, saved.id)
    assert not check_solution(placed_network, reopened)[0]
    params, inputs = inputs_in_use(placed_network, HELD, saved.id)
    replayed = inputs.adjust(params)
    assert poses.read_bytes() == original
    for scan, pose in replayed.transforms.items():
        np.testing.assert_array_equal(pose, pending.adjustment.transforms[scan])


def test_older_solution_input_list_is_refused(placed_network):
    pending, versions = adjustment_with_inputs(placed_network, HELD)
    saved, _ = keep_solution(placed_network, pending, versions)
    path = solutions_dir(placed_network) / f"{saved.id}.json"
    record = read_record(path, SOLUTION)
    record["body"].pop("observation_versions")
    record["body"]["inputs"] = versions
    path.write_bytes(json_file_bytes(record))
    source = path.read_bytes()

    with pytest.raises(UnsupportedRecord, match="unsupported solution input versions"):
        load_solution_entry(placed_network, saved.id)
    assert path.read_bytes() == source


def test_adjust_does_not_add_a_step(placed_network, added_actions):
    adjust_project(placed_network, HELD)
    registration = read_record(transforms_path(placed_network), TRANSFORMS)

    assert registration["body"]["transforms"]
    assert not added_actions()


def test_replay_recreates_the_recorded_pairs(placed_network):
    matches = match_project(placed_network, HELD)
    saved = replay_photo_registration(read_operation_history(placed_network))

    assert match_document(saved.state.matches) == match_document(matches)


def test_undo_restores_the_computed_pairs(placed_network):
    original = match_project(placed_network, HELD)
    pair = original.used_pairs()[0]
    _, edit = recorded_edit(placed_network, change_project_match, "exclude", pair.photo,
                            marker=pair.marker, reason="Check the photo")
    edit.restore_records(undo=True)

    assert match_document(load_matches(placed_network)) == match_document(original)


@pytest.mark.parametrize("photo_sigma", [0.05, 0.5])
def test_match_records_search_noise(placed_network, added_actions, photo_sigma):
    params = replace(HELD, photogrammetry_sigma_mm=photo_sigma)
    match_project(placed_network, params)

    action, = added_actions()
    assert action.values["settings"]["sigma_mm"] == pytest.approx(hypot(photo_sigma, LLP_POINT_SIGMA_MM))


@pytest.mark.parametrize("workspace", ("mark", "register"))
def test_rule_edit_records_changed_values(placed_network, added_actions, workspace):
    before = load_settings(placed_network)
    after = replace(before, rules=replace(before.rules, suspect_p=0.02))
    save_settings_changes(placed_network, before, after, sections=("rules",), workspace=workspace)

    action, = added_actions()
    assert action.values["settings"] == {"rules": {"suspect_p": 0.02}}
    assert action.kind == f"{workspace}.settings.apply"
    assert read_record(placed_network / "settings.json", SETTINGS)["inputs"][0]["operation"] == action.identity


def test_rename_records_the_solution(placed_network, added_actions):
    pending, versions = adjustment_with_inputs(placed_network, HELD)
    saved, _ = keep_solution(placed_network, pending, versions, name="Before")

    rename_solution(placed_network, saved.id, "After")

    assert [action.kind for action in added_actions()] == ["register.solution.keep", "register.solution.rename"]


@pytest.mark.parametrize("saved_elsewhere", (False, True))
def test_unchanged_settings_keep_receipt(placed_network, saved_elsewhere):
    before = load_settings(placed_network)
    changed = replace(before, rules=replace(before.rules, suspect_p=0.02))
    save_settings_changes(placed_network, before, changed)
    paths = (placed_network / "settings.json", operation_history_path(placed_network))
    saved = tuple(path.read_bytes() for path in paths)

    save_settings_changes(placed_network, before if saved_elsewhere else changed, changed)

    assert tuple(path.read_bytes() for path in paths) == saved


@pytest.mark.parametrize("change", ["first switch", "next switch", "adjust"])
def test_failed_publication_keeps_records(placed_network, monkeypatch, change):
    root = placed_network
    adjust_project(root, HELD)
    saved = []
    for _ in range(2):
        result, versions = adjustment_with_inputs(root, HELD)
        saved.append(keep_solution(root, result, versions)[0].id)
    if change != "first switch":
        use_in_measure(root, saved[0])

    def records():
        files = [operation_history_path(root), *registration_dir(root).rglob("*")]
        return {path: path.read_bytes() for path in files if path.is_file() and path.name != ".next-id"}

    before = records()
    write = project_updates.write_json_atomic
    refused = False

    def refuse_commit(path, document, **options):
        nonlocal refused
        if path.name == "manifest.json" and document.get("complete") is True and not refused:
            refused = True
            raise OSError("could not finish the switch")
        return write(path, document, **options)

    monkeypatch.setattr(project_updates, "write_json_atomic", refuse_commit)
    with pytest.raises(OSError, match="finish the switch"):
        if change == "adjust":
            adjust_project(root, HELD)
        else:
            use_in_measure(root, saved[1])

    assert records() == before
