"""Use the same current records for saved matching and in-memory replay."""

from dataclasses import replace

import pytest

from cloudet.data.operations.operation_history import (
    OPERATION_HISTORY, operation_history_path, read_operation_history,
)
from tests.support.project_records import save_operation_history
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.data.operations.photo_commands import MATCH_COMPUTE
from cloudet.data.photo_edits import apply_photo_rows, photogrammetry_digest, save_point_table
from cloudet.data.photo_matches import load_matches, match_document, matches_path
from cloudet.data.photogrammetry import load_photogrammetry, photogrammetry_path
from cloudet.data.project_updates import capture_project_edit
from cloudet.data.records import InvalidRecord, write_record
from cloudet.data.settings import load_settings, save_settings
from cloudet.register.matching import change_project_match
from cloudet.register.photo_history import apply_match_edit, exclude_points_and_pairs
from tests.support.photo_replay import replay_photo_registration
from cloudet.register.photo_matching import match_project
from tests.support.reference_testbed import HELD, saved_reference_project


@pytest.fixture
def matched_project(tmp_path):
    root = saved_reference_project(tmp_path, match_stickers=False)
    save_settings(root, replace(load_settings(root), registration=HELD))
    original = match_project(root, HELD)
    first, second, *_ = original.used_pairs()
    edited = change_project_match(root, "exclude", first.photo, marker=first.marker, reason="Review")
    manual = read_operation_history(root).operations[-1]
    exclude_points_and_pairs(root, (second.photo,), expected_version=None)
    history = read_operation_history(root)
    compute = next(operation for operation in history.operations if operation.kind == MATCH_COMPUTE)
    return root, history, (compute, manual, history.operations[-1]), original, edited


def _without(values, field):
    return {key: value for key, value in values.items() if key != field}


@pytest.mark.parametrize("index, mutation, reason", [
    pytest.param(0, lambda op: replace(op, values={"matching": {"before": None, "after": {}}}),
                 "earlier matching snapshots", id="only-old-compute"),
    pytest.param(0, lambda op: replace(op, values={**op.values, "matching": {"before": None, "after": {}}}),
                 "earlier matching snapshots", id="mixed-compute"),
    pytest.param(0, lambda op: replace(op, values=_without(op.values, "matching_version")),
                 "matching version", id="compute-without-version"),
    pytest.param(0, lambda op: replace(op, values={**op.values, "photos": [["P1", [1, True, 3]]]}),
                 "matching inputs", id="compute-mistyped-point"),
    pytest.param(1, lambda op: replace(op, values={**op.values, "matching": {}}),
                 "earlier matching snapshots", id="mixed-manual-edit"),
    pytest.param(1, lambda op: replace(op, targets=()), "photo point target", id="no-target"),
    pytest.param(1, lambda op: replace(op, targets=("photo:P1", "photo:P2")), "one recorded", id="two-targets"),
    pytest.param(1, lambda op: replace(op, targets=("photo:",)), "photo point target", id="empty-photo"),
    pytest.param(1, lambda op: replace(op, targets=("face:P1",)), "photo point target", id="wrong-target-kind"),
    pytest.param(1, lambda op: replace(op, values={**op.values, "matching_version": None}),
                 "matching version", id="manual-without-matches"),
    pytest.param(2, lambda op: replace(op, values={**op.values, "pairs_after": []}),
                 "earlier matching snapshots", id="mixed-exclusion-notes"),
    pytest.param(2, lambda op: replace(op, values=_without(op.values, "matching_version")),
                 "matching version", id="exclusion-without-version"),
    pytest.param(2, lambda op: replace(op, targets=("photo:elsewhere",)),
                 "targets differ", id="different-exclusion-target"),
    pytest.param(2, lambda op: replace(op, values={**op.values, "use": {op.targets[0][6:]: 1}}),
                 "true or false", id="mistyped-use-flag"),
])
def test_malformed_photo_operations_are_refused_in_memory_on_read_and_before_save(matched_project, index, mutation, reason):
    root, history, actions, original, _ = matched_project
    action = actions[index]
    replacement = replace(mutation(action), suppressed=True)
    candidate = history.replacing(action.identity, replacement)
    history_path = operation_history_path(root)
    files = (history_path, matches_path(root), photogrammetry_path(root))
    before = tuple(path.read_bytes() for path in files)

    with pytest.raises(InvalidRecord, match=reason):
        save_operation_history(root, candidate, expected_version=history.history_version)
    active = history.replacing(action.identity, replace(replacement, suppressed=False))
    outcome = next(row for row in replay_photo_registration(active).outcomes if row.identity == action.identity)
    assert outcome.status is OperationStatus.UNAVAILABLE and reason in outcome.reason
    if index == 1:
        with pytest.raises(InvalidRecord, match=reason):
            apply_match_edit(original, replacement)
    assert tuple(path.read_bytes() for path in files) == before

    write_record(history_path, OPERATION_HISTORY, candidate.record_values(), root=root)
    injected = history_path.read_bytes()
    with pytest.raises(InvalidRecord, match=reason):
        read_operation_history(root)
    assert tuple(path.read_bytes() for path in files) == (injected, *before[1:])


def test_valid_replay_checks_the_preceding_matching_version_and_target(matched_project):
    root, history, (compute, manual, _), original, edited = matched_project
    assert "matching_version" in compute.values and compute.values["matching_version"] is None
    prefix = history.through(manual.identity)
    assert match_document(replay_photo_registration(prefix).state.matches) == match_document(edited)
    changed = (
        replace(manual, values={**manual.values, "matching_version": "0" * 64}),
        replace(manual, targets=("photo:does-not-exist",)),
    )
    recorded = matches_path(root).read_bytes()

    for replacement in changed:
        replay = replay_photo_registration(prefix.replacing(manual.identity, replacement))
        assert replay.outcomes[-1].status is OperationStatus.UNAVAILABLE
        assert match_document(replay.state.matches) == match_document(original)
    assert matches_path(root).read_bytes() == recorded


@pytest.fixture
def linked_project(matched_project):
    root, _, _, _, _ = matched_project
    matches = load_matches(root)
    photos = load_photogrammetry(root)
    pair = matches.used_pairs()[0]
    added = replace(photos.get(pair.photo), name="NEW", xyz=(200., 300., 400.))
    table, changes = apply_photo_rows(photos, [], [*photos.points, added])
    save_point_table(root, table, changes, based_on=photogrammetry_digest(root))
    change_project_match(root, "link", added.name, reason="Confirm this point", marker=pair.marker)
    return root, read_operation_history(root), matches, added


@pytest.mark.parametrize("changes", [
    {"marker": None}, {"photo_xyz": None}, {"photo_xyz": [1, True, 3]},
    {"distance_mm": None}, {"distance_mm": -0.01},
])
def test_recorded_link_requires_a_marker_coordinates_and_nonnegative_distance(linked_project, changes):
    root, history, matches, _ = linked_project
    action = history.operations[-1]
    bad = replace(action, values={**action.values, **changes})
    candidate = history.replacing(action.identity, bad)
    files = (operation_history_path(root), matches_path(root), photogrammetry_path(root))
    before = tuple(file.read_bytes() for file in files)

    with pytest.raises(InvalidRecord, match="register.match.link"):
        save_operation_history(root, candidate, expected_version=history.history_version)
    replay = replay_photo_registration(candidate)
    assert replay.outcomes[-1].status is OperationStatus.UNAVAILABLE
    assert match_document(replay.state.matches) == match_document(matches)
    assert tuple(file.read_bytes() for file in files) == before

    write_record(files[0], OPERATION_HISTORY, candidate.record_values(), root=root)
    injected = files[0].read_bytes()
    with pytest.raises(InvalidRecord, match="register.match.link"):
        read_operation_history(root)
    assert tuple(file.read_bytes() for file in files) == (injected, *before[1:])


def test_regular_link_with_a_new_photo_replays_its_genuine_measurements(linked_project):
    root, history, _, added = linked_project
    action = history.operations[-1]
    state = replay_photo_registration(history)
    assert state.outcomes[-1].status is OperationStatus.APPLIED
    assert tuple(action.values["photo_xyz"]) == added.xyz and action.values["distance_mm"] >= 0
    assert match_document(state.state.matches) == match_document(load_matches(root))
    zero_distance = replace(action, values={**action.values, "distance_mm": 0.0})
    boundary = replay_photo_registration(history.replacing(action.identity, zero_distance))
    assert boundary.outcomes[-1].status is OperationStatus.APPLIED


@pytest.mark.parametrize("condition, problem", [
    ("unknown", "is not in photogrammetry.json"),
    ("unused", "is not used"),
    ("moved", "is not the point it was matched for"),
])
def test_link_replay_checks_the_photo_in_effect_without_touching_files(linked_project, condition, problem):
    root, history, matches, _ = linked_project
    introduction, link = history.operations[-2:]
    if condition == "unknown":
        candidate = history.replacing(link.identity, replace(link, targets=("photo:unknown",)))
    else:
        revised = {"use": False} if condition == "unused" else {"xyz": [205., 300., 400.]}
        edits = [{**row, "after": {**row["after"], **revised}} for row in introduction.values["changes"]]
        introduction = replace(introduction, values={**introduction.values, "changes": edits})
        candidate = history.replacing(introduction.identity, introduction)
    files = (operation_history_path(root), matches_path(root), photogrammetry_path(root))
    before = tuple(file.read_bytes() for file in files)

    state = replay_photo_registration(candidate)

    assert state.outcomes[-1].status is OperationStatus.UNAVAILABLE and problem in state.outcomes[-1].reason
    assert match_document(state.state.matches) == match_document(matches)
    assert tuple(file.read_bytes() for file in files) == before


def test_photo_exclusion_without_correspondence_replays_and_keeps_undo_redo(tmp_path):
    root = saved_reference_project(tmp_path, match_stickers=False)
    path = photogrammetry_path(root)
    history_path = operation_history_path(root)
    files = (path, history_path)
    before = path.read_bytes()
    assert not history_path.exists()
    name = load_photogrammetry(root).points[0].name
    with capture_project_edit(root) as edit:
        exclude_points_and_pairs(root, (name,), expected_version=None)
    after = tuple(file.read_bytes() for file in files)
    history = read_operation_history(root)
    action = history.operations[-1]
    replay = replay_photo_registration(history)

    assert "matching_version" in action.values and action.values["matching_version"] is None
    assert replay.state.matches is None and load_matches(root) is None
    assert next(row for row in replay.state.table["points"] if row["name"] == name)["use"] is False
    assert replay.outcomes[-1].status is OperationStatus.APPLIED
    edit.restore_records(undo=True)
    assert path.read_bytes() == before and not history_path.exists()
    edit.restore_records(undo=False)
    assert tuple(file.read_bytes() for file in files) == after
