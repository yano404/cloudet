"""Connect explicit Register commands to the results they publish."""

from dataclasses import replace
from math import hypot

import pytest

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data import project_updates
from cloudet.data.markers import MarkerSet, Observation, save_markers
from cloudet.data.formats import SCANS, SETTINGS, SOLUTION, TRANSFORMS
from cloudet.data.operations.operation_history import PROJECT_SEED, operation_history_path, read_operation_history
from cloudet.data.records import read_record
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.data.photo_matches import load_matches, match_document, matches_path, save_matches
from cloudet.data.registration_files import registration_dir, transforms_path
from cloudet.data.scans import DevicePosition, Scan, ScanSet, load_scans, save_scans, scans_path
from cloudet.data.operations.settings_edits import save_settings_changes
from cloudet.data.settings import load_settings, save_settings
from cloudet.data.solution_catalogue import rename_solution
from cloudet.data.solutions import solutions_dir
from cloudet.register.matching import edit_project_match, rematch_project
from cloudet.register.pair_edits import change_match
from cloudet.register.photo_history import replay_photo_registration, undo_photo_registration
from cloudet.register.network_recording import run_recorded_precheck
from cloudet.register.photo_matching import LLP_POINT_SIGMA_MM, match_project
from cloudet.register.position_edits import edit_position, move_scans
from cloudet.register.position_history import RENAME_POSITION, replay_position_edits, undo_position_edit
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


@pytest.fixture
def named_scan(project_folder):
    save_scans(project_folder, ScanSet([Scan("left", "left.ply")]))
    return project_folder


def undo_latest_position(root):
    """Undo the last saved action after loading its identity from disk."""
    action = read_operation_history(root).latest_undo_candidate()
    undo_position_edit(root, action.identity)


def test_replays_assignments(named_scan):
    position = edit_position(named_scan, None, "West")
    edit_position(named_scan, position, "Near")
    move_scans(named_scan, position, ("left",))

    saved = load_scans(named_scan)
    rebuilt = replay_position_edits(read_operation_history(named_scan))
    assert rebuilt.state.with_scans(saved) == saved


def test_undo_revisits_prior_assignments(named_scan):
    initial = load_scans(named_scan)
    position = edit_position(named_scan, None, "West")
    created = load_scans(named_scan)
    edit_position(named_scan, position, "Near")
    renamed = load_scans(named_scan)
    move_scans(named_scan, position, ("left",))

    for expected in (renamed, created, initial):
        undo_latest_position(named_scan)
        assert load_scans(named_scan) == expected


def test_undo_keeps_unassigned_scan(named_scan):
    position = edit_position(named_scan, None, "West")
    move_scans(named_scan, position, ("left",))
    updated = load_scans(named_scan)
    extra = Scan("right", "right.ply", label="New reading")
    save_scans(named_scan, replace(updated, scans=[*updated.scans, extra]))

    undo_latest_position(named_scan)

    scans = load_scans(named_scan)
    assert scans.get("right") == extra
    assert scans.get("left").position_id == ""


@pytest.mark.parametrize("existing", [False, True])
def test_undo_keeps_later_membership(named_scan, existing):
    datum = edit_position(named_scan, None, "Datum")
    target = edit_position(named_scan, None, "Other")
    move_scans(named_scan, target, ("left",))
    current = load_scans(named_scan)
    extra_position = DevicePosition("new", "Extra")
    extra = Scan("right", "right.ply", position_id=datum if existing else extra_position.id)
    positions = current.positions if existing else (*current.positions, extra_position)
    save_scans(named_scan, replace(current, scans=[*current.scans, extra], positions=positions))

    undo_latest_position(named_scan)

    restored = load_scans(named_scan)
    assert restored.get("right") == extra
    assert restored.get("left").position_id == ""
    assert restored.positions == tuple(position if position.id != target else
                                       replace(position, history=position.history[:-1]) for position in positions)


def test_undo_crosses_a_later_seed(named_scan):
    target = edit_position(named_scan, None, "Other")
    move_scans(named_scan, target, ("left",))
    current = load_scans(named_scan)
    extra_position = DevicePosition("new", "Extra")
    extra = Scan("right", "right.ply", position_id=extra_position.id)
    save_scans(named_scan, replace(current, scans=[*current.scans, extra], positions=(*current.positions, extra_position)))
    edit_position(named_scan, target, "Renamed")

    undo_latest_position(named_scan)
    undo_latest_position(named_scan)

    restored = load_scans(named_scan)
    assert restored.get("left").position_id == ""
    assert restored.get("right") == extra
    assert {position.name for position in restored.positions} == {"Other", "Extra"}


def test_undo_refuses_changed_membership(named_scan):
    target = edit_position(named_scan, None, "Other")
    datum = edit_position(named_scan, None, "Datum")
    move_scans(named_scan, target, ("left",))
    current = load_scans(named_scan)
    save_scans(named_scan, replace(current, scans=[replace(current.get("left"), position_id=datum)]))
    files = (scans_path(named_scan), operation_history_path(named_scan))
    before = [path.read_bytes() for path in files]

    with pytest.raises(CalculationRefused, match="Scan left changed position"):
        undo_latest_position(named_scan)

    assert [path.read_bytes() for path in files] == before


def test_undo_keeps_a_position_in_use(named_scan):
    target = edit_position(named_scan, None, "Other")
    current = load_scans(named_scan)
    save_scans(named_scan, replace(current, scans=[replace(current.get("left"), position_id=target)]))
    files = (scans_path(named_scan), operation_history_path(named_scan))
    before = [path.read_bytes() for path in files]

    with pytest.raises(CalculationRefused, match="A scan still uses this position"):
        undo_latest_position(named_scan)

    assert [path.read_bytes() for path in files] == before


def test_undo_keeps_external_choices(named_scan):
    position = edit_position(named_scan, None, "West")
    move_scans(named_scan, position, ("left",))
    current = load_scans(named_scan)
    save_scans(named_scan, replace(current, positions=(DevicePosition(position, "External name"),)))
    files = (scans_path(named_scan), operation_history_path(named_scan))
    before = [path.read_bytes() for path in files]

    with pytest.raises(CalculationRefused, match="outside the recorded operations"):
        undo_latest_position(named_scan)

    assert [path.read_bytes() for path in files] == before


def test_undo_keeps_previous_name(named_scan):
    original = DevicePosition("side", "Here")
    previous = load_scans(named_scan)
    save_scans(named_scan, replace(previous, positions=(original,)))
    old_action = record_operation(RENAME_POSITION, targets=("position:side",), values={"name": "East"})
    earlier = replace(original, name="East")
    with publish_project_actions(named_scan, (old_action,), (scans_path(named_scan),)):
        save_scans(named_scan, replace(previous, positions=(earlier,)))

    edit_position(named_scan, "side", "Near")
    undo_latest_position(named_scan)

    assert load_scans(named_scan).positions == (earlier,)
    assert not read_operation_history(named_scan).undone_ids.intersection({old_action.identity})


def test_undo_refuses_referenced_place(named_scan):
    position = edit_position(named_scan, None, "West")
    reading = Observation("left", "Observation 1", (1., 2., 3.), position_id=position)
    save_markers(named_scan, MarkerSet([reading]))

    with pytest.raises(CalculationRefused, match="still uses this position"):
        undo_latest_position(named_scan)

    assert load_scans(named_scan).positions[0].id == position


def test_undo_removes_first_saved_record(project_folder):
    edit_position(project_folder, None, "West")

    undo_latest_position(project_folder)

    assert load_scans(project_folder) is None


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
