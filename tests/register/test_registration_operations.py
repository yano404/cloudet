"""Connect explicit Register commands to the results they publish."""

from dataclasses import replace
from math import hypot

import pytest

from cloudet.data import project_updates
from cloudet.data.formats import SCANS, SETTINGS, SOLUTION, TRANSFORMS
from cloudet.data.operations.operation_history import PROJECT_SEED, operation_history_path, read_operation_history
from cloudet.data.records import read_record
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.photo_matches import load_matches, match_document, matches_path, save_matches
from cloudet.data.registration_files import registration_dir, transforms_path
from cloudet.data.scans import ScanSet, save_scans
from cloudet.data.operations.settings_edits import save_settings_changes
from cloudet.data.settings import load_settings, save_settings
from cloudet.data.solution_catalogue import rename_solution
from cloudet.data.solutions import solutions_dir
from cloudet.register.matching import edit_project_match, rematch_project
from cloudet.register.pair_edits import change_match
from cloudet.register.photo_history import replay_photo_registration, undo_photo_registration
from cloudet.register.network_recording import run_recorded_precheck
from cloudet.register.photo_matching import LLP_POINT_SIGMA_MM, match_project
from cloudet.register.position_edits import edit_position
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


def test_only_explicit_precheck_is_recorded(placed_network, added_actions):
    computed = precheck(placed_network, HELD)
    assert not added_actions()

    run_recorded_precheck(placed_network, HELD)

    action, = added_actions()
    assert action.kind == "register.precheck"
    assert action.values["result"]["ok"] == computed.ok
    assert action.values["inputs"]


def test_first_position_preserves_its_seed(project_folder):
    save_scans(project_folder, ScanSet())
    position = edit_position(project_folder, None, "West")

    seed, action = read_operation_history(project_folder).operations
    assert seed.kind == PROJECT_SEED
    assert not seed.values["register"][SCANS.name].get("positions")
    assert action.creates == (f"position:{position}",)


def test_kept_solution_cites_its_adjustment(placed_network, added_actions):
    pending, versions = adjustment_with_inputs(placed_network, HELD)
    action, = added_actions()
    saved, message = keep_solution(placed_network, pending, versions, name="Baseline")
    assert not message

    record = read_record(solutions_dir(placed_network) / f"{saved.id}.json", SOLUTION)
    assert action.kind == "register.adjust"
    assert any(entry.get("operation") == action.identity for entry in record["inputs"])


def test_adjust_records_active_scan_poses(placed_network, added_actions):
    adjust_project(placed_network, HELD)
    seed = read_operation_history(placed_network).operations[0]
    action, = added_actions()
    registration = read_record(transforms_path(placed_network), TRANSFORMS)

    assert seed.kind == PROJECT_SEED
    assert action.kind == "register.adjust"
    assert action.targets == tuple(registration["body"]["transforms"])
    assert any(entry.get("operation") == action.identity for entry in registration["inputs"])


def test_matching_undo_is_recorded(placed_network, added_actions):
    _, undo = rematch_project(placed_network, HELD)
    undo(placed_network)

    computed, restored = added_actions()
    assert computed.kind == "register.match.compute"
    assert restored.targets == (computed.identity,)


def test_replay_recreates_the_recorded_pairs(placed_network):
    matches = match_project(placed_network, HELD)
    saved = replay_photo_registration(read_operation_history(placed_network))

    assert match_document(saved.state.matches) == match_document(matches)


def test_undo_restores_the_computed_pairs(placed_network):
    original = match_project(placed_network, HELD)
    pair = original.used_pairs()[0]
    _, undo = edit_project_match(placed_network, "exclude", pair.photo, marker=pair.marker, reason="Check the photo")
    undo(placed_network)

    assert match_document(load_matches(placed_network)) == match_document(original)


def test_saved_checkpoint_can_be_undone(project_folder):
    root = saved_reference_project(project_folder)
    current = load_matches(root)
    pair = current.used_pairs()[0]
    revised = change_match(current, "exclude", pair.photo, marker=pair.marker, reason="Check the photo")
    entry = record_operation("register.match.exclude", targets=(f"photo:{pair.photo}",), values={
        "matching": {"before": match_document(current), "after": match_document(revised)},
    })
    with publish_project_actions(root, (entry,), (matches_path(root),)):
        save_matches(root, revised)
    undo_photo_registration(root, entry.identity)

    assert match_document(load_matches(root)) == match_document(current)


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

    assert [action.kind for action in added_actions()] == [
        "register.adjust", "register.solution.keep", "register.solution.rename",
    ]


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
