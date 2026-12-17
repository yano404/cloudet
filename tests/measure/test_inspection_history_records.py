"""Use current Inspect decisions throughout project history and its actual edits."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cloudet.data.face_decisions import FaceExclusion
from cloudet.data.face_acquisition import AcquiredFace, FaceAcquisition, prepare_acquisition_write
from cloudet.data.object_face_records import source_to_record
from cloudet.data.object_faces import Face, Source
from cloudet.data.object_storage import load_objects, objects_path, objects_version, save_objects
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_changes import catalogue_face_rows
from cloudet.data.operations.catalogue_operations import is_catalogue_command, replay_catalogue_operations, retained_catalogue_regions
from cloudet.data.operations.catalogue_records import object_catalogue_payload
from cloudet.data.operations.catalogue_scan_moves import MOVE_SCAN_SOURCES
from cloudet.data.operations.catalogue_splits import LEVEL_SPLIT, record_level_split
from cloudet.data.operations.find_history import find_result_key
from cloudet.data.operations import inspection_evidence
from cloudet.data.operations.inspection_commands import (
    APPROVAL, EXCLUDE_MARK, EXCLUDE_REGION, EXCLUDE_SCAN, MOVE_MEASURED_POINTS, POINT_INSPECTIONS, POINT_STEPS, REGION_SPLIT, SCOPE,
)
from cloudet.data.operations.inspection_evidence import point_steps_version
from cloudet.data.operations.operation_history import (
    FIND_ACTION, OPERATION_HISTORY, PROJECT_INPUT, PROJECT_SEED, OperationHistory, history_from_values, operation_history_path,
    read_operation_history,
)
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.project_updates import capture_project_edit
from cloudet.data.records import InvalidRecord, write_record
from cloudet.measure.history.changes import TimelineCommand, change_measure_action, retarget_measure_action
from cloudet.measure.history.inspection_edit import inspection_replacement
from cloudet.measure.history.retarget import timeline_replacements
from cloudet.measure.inspection_edits import (
    accept_face, exclude_mark, exclude_part, exclude_scan, fit_in_region, move_measured_face_points, prepare_region_split, separate_face,
)
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import run_survey
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.support.catalogue_changes import catalogue_changes
from tests.support.survey_testbed import attach_coincident_mark, picked_project
from tests.support.project_records import save_operation_history


_KINDS = (APPROVAL, SCOPE, EXCLUDE_SCAN, EXCLUDE_MARK, EXCLUDE_REGION)


def _half(uv):
    return uv[:, 0] < np.median(uv[:, 0])


@pytest.mark.parametrize("kind", _KINDS)
def test_current_inspection_operations_save_and_replay_with_one_decision(tmp_path, kind):
    root = tmp_path
    picked_project(root)
    attach_coincident_mark(root)
    run_survey(root)
    measure = load_active_survey(root)
    version = objects_version(root)
    reason = FaceExclusion("Selected by operator", difference_mm=0.15, probability=0.8)
    catalogue = objects_path(root)
    history_path = operation_history_path(root)
    initial = catalogue.read_bytes()
    had_history = history_path.is_file()

    with capture_project_edit(root) as edit:
        if kind == APPROVAL:
            result = accept_face(root, "front", measure, expected_version=version)
        elif kind == SCOPE:
            result = fit_in_region(root, "front", measure, _half, expected_version=version)
        elif kind == EXCLUDE_SCAN:
            result = exclude_scan(root, "front", "scan", reason, expected_version=version)
        elif kind == EXCLUDE_MARK:
            result = exclude_mark(root, "front", ("scan", 1), expected_version=version)
        else:
            result = exclude_part(root, "front", measure, _half, reason, expected_version=version)

    history = read_operation_history(root)
    operation = history.operations[-1]
    assert operation.kind == kind and operation.identity == result.operation_id
    assert "faces" not in operation.values and operation.values["decision"]
    if kind in POINT_INSPECTIONS:
        earlier = history.timeline_prefix(operation.identity, include_selected=False)
        assert operation.values[POINT_STEPS] == point_steps_version(earlier)
        assert operation.values["mark_support"]
    else:
        assert POINT_STEPS not in operation.values
    replayed = replay_catalogue_operations(history, base=catalogue.parent)
    assert replayed.outcomes[-1].status is OperationStatus.APPLIED
    assert object_catalogue_payload(load_objects(root)) == replayed.state
    saved = catalogue.read_bytes(), history_path.read_bytes()
    edit.restore_records(undo=True)
    assert catalogue.read_bytes() == initial and history_path.is_file() == had_history
    edit.restore_records(undo=False)
    assert (catalogue.read_bytes(), history_path.read_bytes()) == saved
    assert read_operation_history(root) == history


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("form", ["legacy difference", "mixed difference", "incorrect decision type"])
def test_noncurrent_inspection_forms_are_rejected_by_all_history_entry_points(tmp_path, kind, form):
    root = tmp_path
    operation = record_operation(kind, targets=("face:front",), values={"decision": {}, POINT_STEPS: ""})
    values = dict(operation.values)
    if form != "incorrect decision type":
        values["faces"] = {"before": {}, "after": {}}
    if form == "legacy difference":
        del values["decision"]
    if form == "incorrect decision type":
        values["decision"] = ["not a decision"]
    operation = replace(operation, values=values, suppressed=True)
    history = OperationHistory((operation,))
    reason = "catalogue command cannot contain a catalogue face difference" if "faces" in values else "recorded Inspect decision"

    with pytest.raises(InvalidRecord, match=reason):
        save_operation_history(root, history, expected_version=None)
    assert not operation_history_path(root).exists()
    with pytest.raises(InvalidRecord, match=reason):
        replay_catalogue_operations(history)
    context = SimpleNamespace(action=operation)
    with pytest.raises(InvalidRecord, match=reason):
        inspection_replacement(context, ("faces", "front"), "other")
    write_record(operation_history_path(root), OPERATION_HISTORY, history.record_values(), root=root)
    damaged = operation_history_path(root).read_bytes()
    with pytest.raises(InvalidRecord, match=reason):
        read_operation_history(root)
    with pytest.raises(InvalidRecord, match=reason):
        timeline_replacements(root, history.history_version, operation.identity)
    assert operation_history_path(root).read_bytes() == damaged and not objects_path(root).exists()


@pytest.mark.parametrize(("kind", "decision"), [
    (APPROVAL, {"approved": {"adjustment": False, "point_digest": "a" * 64}}),
    (SCOPE, {"scope": [], "scope_photo": "P1"}),
    (SCOPE, {"scope_photo": ["P1"]}),
    (EXCLUDE_SCAN, {"excluded_scans": {"scan": {"reason": "Manual", "difference_mm": False}}}),
    (EXCLUDE_MARK, {"excluded_marks": [["scan", "1"]]}),
    (EXCLUDE_MARK, {"excluded_marks": [["scan", True]]}),
    (EXCLUDE_REGION, {"excluded_regions": [{"region": None, "reason": {"reason": "Manual"}}]}),
    (EXCLUDE_SCAN, {"approved": {"adjustment": "placed", "point_digest": "a" * 64}}),
])
def test_inspection_values_have_the_types_and_fields_of_their_command(kind, decision):
    malformed = record_operation(kind, targets=("face:front",), values={"decision": decision, POINT_STEPS: ""})
    history = OperationHistory((malformed,))
    with pytest.raises(InvalidRecord, match="recorded Inspect decision"):
        history_from_values(history.record_values())
    with pytest.raises(InvalidRecord, match="recorded Inspect decision"):
        replay_catalogue_operations(history)


@pytest.mark.parametrize("kind", (SCOPE, EXCLUDE_REGION))
@pytest.mark.parametrize("version", [None, False, "a" * 63, "A" * 64])
def test_existing_point_inspections_never_receive_an_inferred_ownership_version(kind, version):
    values = {"decision": {}}
    if version is not None:
        values[POINT_STEPS] = version
    malformed = record_operation(kind, targets=("face:front",), values=values)
    history = OperationHistory((malformed,))
    with pytest.raises(InvalidRecord, match="point ownership version"):
        history_from_values(history.record_values())


def test_initial_empty_version_and_clear_decisions_allow_catalogue_input_differences():
    face = Face("front", "Front")
    before = object_catalogue_payload(Objects(unassigned=[face]))
    after = object_catalogue_payload(Objects(unassigned=[replace(face, name="Different")]))
    initial = record_operation(PROJECT_SEED, values={"catalogue": before})
    diff = record_operation(PROJECT_INPUT, values={"catalogue_changes": catalogue_changes(before, after)})
    cleared = tuple(record_operation(kind, targets=("face:front",), values={"decision": {}, POINT_STEPS: ""})
                    for kind in (APPROVAL, SCOPE))
    history = OperationHistory((initial, diff, *cleared))

    read = history_from_values(history.record_values())
    replayed = replay_catalogue_operations(read)

    assert all(outcome.status is OperationStatus.APPLIED for outcome in replayed.outcomes)
    assert replayed.state == after


def test_retargeted_scope_records_the_new_prefix_and_preserves_mark_attachments(tmp_path):
    root = tmp_path
    picked_project(root)
    attach_coincident_mark(root)
    objects = load_objects(root)
    front = objects.face("front")
    objects.add_face(Face("other", "Other", sources=list(front.picks())))
    save_objects(root, objects)
    edit_objects(root, "new object", None, "Earlier object", workspace="measure")
    earlier = read_operation_history(root).operations[-1]
    run_survey(root)
    scoped = fit_in_region(root, "front", load_active_survey(root), _half, expected_version=objects_version(root))
    history = read_operation_history(root)
    previous = history.operations[-1]
    assert previous.values["mark_support"] and previous.identity == scoped.operation_id
    original_scope = load_objects(root).face("front").decisions.scope[0].region
    preserved = {name: (objects_path(root).parent / "picks" / name).read_bytes()
                 for name in retained_catalogue_regions(history)}

    change_measure_action(root, history.history_version, earlier.identity, TimelineCommand.SUPPRESS, {"suppressed": True})
    history = read_operation_history(root)
    prefix = history.timeline_prefix(previous.identity, include_selected=False)
    assert point_steps_version(prefix) != previous.values[POINT_STEPS]
    with capture_project_edit(root) as edit:
        retarget_measure_action(root, history.history_version, previous.identity, ("faces", "front"), "other")

    updated = read_operation_history(root).operations[-1]
    assert updated.identity == previous.identity and updated.values[POINT_STEPS] == point_steps_version(prefix)
    assert updated.values["mark_support"] and "faces" not in updated.values
    np.testing.assert_array_equal(load_objects(root).face("other").decisions.scope[0].region, original_scope)
    assert {name: (objects_path(root).parent / "picks" / name).read_bytes() for name in preserved} == preserved
    edit.restore_records(undo=True)
    assert load_objects(root).face("other").decisions.scope is None
    np.testing.assert_array_equal(load_objects(root).face("front").decisions.scope[0].region, original_scope)
    edit.restore_records(undo=False)
    np.testing.assert_array_equal(load_objects(root).face("other").decisions.scope[0].region, original_scope)


@pytest.mark.parametrize("kind", (SCOPE, EXCLUDE_REGION))
@pytest.mark.parametrize("carrier", ["memory", "disk"])
@pytest.mark.parametrize(("source", "applied"), [
    ("missing Find result", False), ("verified", True), ("verified different vertices", False),
    ("manual without Find", True), ("another adjustment", False), ("suppressed", False), ("matching prefix", True),
    ("starting Find", True),
])
def test_revised_inspection_only_uses_find_ownership_with_its_own_point_evidence(
    tmp_path, monkeypatch, kind, carrier, source, applied,
):
    root = tmp_path
    regions = {}
    chosen = Source("pick", "scan", region=np.array([25, 73], dtype=np.int64))
    manual = [chosen] if source == "manual without Find" else []
    original = object_catalogue_payload(Objects(unassigned=[Face("front", "Front", sources=manual)]), regions)
    seed = record_operation(PROJECT_SEED, values={"catalogue": original})
    previous = record_operation(FIND_ACTION, targets=("front",), values={
        "adjustment": "active", "assignments": "previous", "scans": ["scan"], "scan_inputs": "a" * 64,
    })
    adjustment = "other" if source in {"another adjustment", "manual without Find"} else "active"
    find = replace(record_operation(FIND_ACTION, targets=("front",), values={
        "adjustment": adjustment, "assignments": "candidate", "scans": ["scan"], "scan_inputs": "a" * 64,
    }), suppressed=source in {"suppressed", "starting Find"})
    key = find_result_key(find)
    stored_key = find_result_key(previous) if source == "missing Find result" else key
    vertices = replace(chosen, region=np.array([26, 78], dtype=np.int64)) if source == "verified different vertices" else chosen
    acquisition = FaceAcquisition(adjustment, faces={"front": AcquiredFace(sources=(vertices,))}, result_key=stored_key)
    if source == "starting Find":
        seed = replace(seed, values={**seed.values, "acquisitions": {"active": key}})
    if carrier == "disk":
        cached = prepare_acquisition_write(root, acquisition, active=False).store(root, inputs=())
        before = cached.read_bytes()
        acquired = {}
    else:
        acquired = {(adjustment, stored_key): acquisition}
    earlier = OperationHistory((seed,)) if source in {"starting Find", "manual without Find"} else OperationHistory((seed, previous))
    revised = earlier.appending((find,))
    owner_version = point_steps_version(revised if source == "matching prefix" else earlier)
    selected = source_to_record(chosen, regions)
    if kind == SCOPE:
        decision = {"scope": [selected], "scope_photo": []}
    else:
        decision = {"excluded_regions": [{"region": selected, "reason": {"reason": "Selected"}}]}
    recorded = record_operation(kind, targets=("face:front",), values={
        "decision": decision, "adjustment": "active", POINT_STEPS: owner_version,
    })
    history = history_from_values(revised.appending((recorded,)).record_values())
    cache_reads = []
    load = inspection_evidence.load_face_acquisition

    def track(*args, **kwargs):
        cache_reads.append(kwargs["result_key"])
        return load(*args, **kwargs)

    monkeypatch.setattr(inspection_evidence, "load_face_acquisition", track)
    outcome = replay_catalogue_operations(history, base=objects_path(root).parent, regions=regions, acquisitions=acquired)

    assert outcome.outcomes[-1].status is (OperationStatus.APPLIED if applied else OperationStatus.UNAVAILABLE)
    assert bool(outcome.state["unassigned"][0].get("decisions")) == applied
    reads_current = source in {"missing Find result", "verified", "verified different vertices", "starting Find"}
    assert cache_reads.count(key) == (1 if reads_current and (carrier == "disk" or source == "missing Find result") else 0)
    if source == "missing Find result":
        assert stored_key not in cache_reads
    assert not operation_history_path(root).exists()
    if carrier == "disk":
        assert cached.read_bytes() == before



@pytest.fixture(params=[MOVE_MEASURED_POINTS, REGION_SPLIT], ids=["move", "split"])
def saved_vertex_edit(tmp_path, request):
    root = tmp_path
    picked_project(root)
    objects = load_objects(root)
    objects.add_face(Face("other", "Other"))
    save_objects(root, objects)
    edit_objects(root, "new object", None, "Earlier", workspace="measure")
    earlier = read_operation_history(root).operations[-1]
    run_survey(root)
    record = load_active_survey(root)
    version = objects_version(root)
    if request.param == MOVE_MEASURED_POINTS:
        move_measured_face_points(root, "front", "other", record, expected_version=version)
    else:
        separate_face(root, "front", record, _half, expected_version=version)
    history = read_operation_history(root)
    selected = history.operations[-1]
    assert selected.kind == request.param and selected.values["selected_vertices"]
    assert selected.values[POINT_STEPS] == point_steps_version(history.timeline_prefix(selected.identity, include_selected=False))
    return root, history, earlier, selected


@pytest.mark.parametrize("change_name, invalid", [
    ("missing-version", None), ("wrong-version-type", False), ("short-version", "0" * 63),
    ("uppercase-version", "A" * 64), ("missing-selection", None), ("missing-both", None),
    ("wrong-selection-type", {}), ("invalid-selection-row", [True]),
    ("empty-selection", []), ("different-selection-scan", "unrelated"), ("different-applied-source", "unrelated"),
])
@pytest.mark.parametrize("suppressed", [False, True])
def test_saved_vertex_edits_require_evidence(saved_vertex_edit, change_name, invalid, suppressed):
    root, history, earlier, selected = saved_vertex_edit
    values = deepcopy(selected.values)
    reason = "point ownership version"
    if change_name == "missing-version":
        del values[POINT_STEPS]
    elif change_name == "missing-both":
        del values[POINT_STEPS]
        del values["selected_vertices"]
    elif change_name == "missing-selection":
        del values["selected_vertices"]
        reason = "selected vertices"
    elif change_name == "different-selection-scan":
        values["selected_vertices"] = [{**row, "scan": invalid} for row in values["selected_vertices"]]
        reason = "selected vertices do not match"
    elif change_name == "different-applied-source":
        if selected.kind == MOVE_MEASURED_POINTS:
            values["scan_sources"] = [{**row, "scan": invalid} for row in values["scan_sources"]]
        else:
            after = values["receipt"]["after"]
            sibling = after["faces"][1]
            after["records"][sibling]["sources"] = []
        reason = "selected vertices do not match"
    elif "selection" in change_name:
        values["selected_vertices"] = invalid
        reason = "selected vertices"
    else:
        values[POINT_STEPS] = invalid
    changed = history.replacing(selected.identity, replace(selected, values=values, suppressed=suppressed))
    path = operation_history_path(root)
    write_record(path, OPERATION_HISTORY, changed.record_values(), root=root)
    files = path, objects_path(root), *tuple((root / "objects" / "measure_results").rglob("*.json"))
    before = tuple(file.read_bytes() for file in files)

    with pytest.raises(InvalidRecord, match=reason):
        read_operation_history(root)
    with pytest.raises(InvalidRecord, match=reason):
        replay_catalogue_operations(changed)
    commands = ((TimelineCommand.EDIT, {"targets": earlier.targets, "values": earlier.values}),
                (TimelineCommand.SUPPRESS, {"suppressed": True}), (TimelineCommand.DELETE, None))
    for command, change in commands:
        with pytest.raises(ValueError, match=reason):
            change_measure_action(root, changed.history_version, earlier.identity, command, change)
    assert tuple(file.read_bytes() for file in files) == before


@pytest.mark.parametrize("form", ["mixed", "difference only"])
@pytest.mark.parametrize("suppressed", [False, True])
def test_point_edits_reject_catalogue_differences_before_replay(saved_vertex_edit, form, suppressed):
    root, history, earlier, selected = saved_vertex_edit
    catalogue, path = objects_path(root), operation_history_path(root)
    saved = catalogue.read_bytes(), path.read_bytes()
    prefix = history.timeline_prefix(selected.identity, include_selected=False)
    original = replay_catalogue_operations(prefix, base=catalogue.parent).state
    changed = deepcopy(original)
    catalogue_face_rows(changed)["other"]["face"]["name"] = "Name from the difference"
    difference = catalogue_changes(original, changed)
    values = {**selected.values, **difference} if form == "mixed" else difference
    altered = replace(selected, values=values, suppressed=suppressed)
    malformed = history.replacing(selected.identity, altered)
    reason = "catalogue command cannot contain a catalogue face difference"

    assert is_catalogue_command(altered)
    with pytest.raises(InvalidRecord, match=reason):
        save_operation_history(root, malformed, expected_version=history.history_version)
    with pytest.raises(InvalidRecord, match=reason):
        replay_catalogue_operations(malformed, base=catalogue.parent)
    assert load_objects(root).face("other").name == "Other"
    assert (catalogue.read_bytes(), path.read_bytes()) == saved

    write_record(path, OPERATION_HISTORY, malformed.record_values(), root=root)
    damaged = path.read_bytes()
    with pytest.raises(InvalidRecord, match=reason):
        read_operation_history(root)
    with pytest.raises(ValueError, match=reason):
        change_measure_action(root, malformed.history_version, earlier.identity, TimelineCommand.SUPPRESS, {"suppressed": True})
    assert (catalogue.read_bytes(), path.read_bytes()) == (saved[0], damaged)
    projection = catalogue.rename(root / "saved-catalogue.json")
    with pytest.raises(InvalidRecord, match=reason):
        load_objects(root)
    assert not catalogue.exists() and projection.read_bytes() == saved[0] and path.read_bytes() == damaged


@pytest.mark.parametrize("saved_vertex_edit", [REGION_SPLIT], indirect=True)
@pytest.mark.parametrize("field", [
    "operation target", "receipt target", "original record", "retained face",
    "retained record", "sibling record", "created face", "empty retained face",
])
@pytest.mark.parametrize("suppressed", [False, True])
def test_region_split_identity_mismatches_preserve_saved_faces(saved_vertex_edit, field, suppressed):
    root, history, _, split = saved_vertex_edit
    catalogue, path = objects_path(root), operation_history_path(root)
    saved = catalogue.read_bytes(), path.read_bytes()
    values = deepcopy(split.values)
    receipt = values["receipt"]
    after = receipt["after"]
    retained, sibling = after["faces"]
    targets, creates = split.targets, split.creates
    if field == "operation target":
        targets = ("face:other", *targets[1:])
    elif field == "receipt target":
        receipt["target"] = "other"
    elif field == "original record":
        receipt["before"]["original"]["face"]["id"] = "other"
    elif field in {"retained face", "empty retained face"}:
        identity = "other" if field == "retained face" else ""
        after["faces"][0] = identity
        after["records"][identity] = {**after["records"].pop(retained), "id": identity}
    elif field == "retained record":
        after["records"][retained]["id"] = "other"
    elif field == "sibling record":
        after["records"][sibling]["id"] = "other"
    else:
        creates = ("face:other",)
    if suppressed:
        values[POINT_STEPS] = "0" * 64
    altered = replace(split, values=values, targets=targets, creates=creates, suppressed=suppressed)
    malformed = history.replacing(split.identity, altered)
    reason = "split face identities do not match"

    with pytest.raises(InvalidRecord, match=reason):
        save_operation_history(root, malformed, expected_version=history.history_version)
    with pytest.raises(InvalidRecord, match=reason):
        replay_catalogue_operations(malformed, base=catalogue.parent)
    assert (catalogue.read_bytes(), path.read_bytes()) == saved

    write_record(path, OPERATION_HISTORY, malformed.record_values(), root=root)
    damaged = path.read_bytes()
    with pytest.raises(InvalidRecord, match=reason):
        read_operation_history(root)
    with pytest.raises(InvalidRecord, match=reason):
        edit_objects(root, "undo split", retained, workspace="measure")
    assert catalogue.read_bytes() == saved[0]
    projection = catalogue.rename(root / "saved-catalogue.json")
    with pytest.raises(InvalidRecord, match=reason):
        load_objects(root)
    assert not catalogue.exists() and projection.read_bytes() == saved[0] and path.read_bytes() == damaged


def test_region_split_can_change_presentation_retarget_and_restore(tmp_path):
    root = tmp_path
    picked_project(root)
    objects = load_objects(root)
    original = objects.face("front").picks()[0]
    objects.add_face(Face("other", "Other", sources=[original]))
    save_objects(root, objects)
    owner, = edit_objects(root, "new object", None, "Parts", workspace="measure").objects
    run_survey(root)
    result = separate_face(root, "front", load_active_survey(root), _half, expected_version=objects_version(root))
    history = read_operation_history(root)
    sibling = result.face_to_select
    retarget_measure_action(root, history.history_version, result.operation_id, ("name", "faces", sibling), "Renamed part")
    assert load_objects(root).face(sibling).name == "Renamed part"
    history = read_operation_history(root)
    retarget_measure_action(root, history.history_version, result.operation_id, ("owner", sibling), owner.id)
    assert load_objects(root).owner(sibling).id == owner.id

    history = read_operation_history(root)
    retarget_measure_action(root, history.history_version, result.operation_id, ("faces", "front"), "other")
    split = read_operation_history(root).operations[-1]
    receipt = split.values["receipt"]
    assert split.targets[0] == "face:other"
    assert receipt["target"] == receipt["before"]["original"]["face"]["id"] == receipt["after"]["faces"][0] == "other"
    assert receipt["after"]["records"]["other"]["id"] == "other"
    assert receipt["after"]["records"][sibling]["id"] == sibling
    projected = load_objects(root)
    np.testing.assert_array_equal(projected.face("front").picks()[0].region, original.region)
    np.testing.assert_array_equal(np.union1d(projected.face("other").picks()[0].region,
                                             projected.face(sibling).picks()[0].region), original.region)
    assert projected.face(sibling).name == "Renamed part"
    assert projected.owner(sibling).id == owner.id
    with pytest.raises(ValueError, match="its parts are in different objects"):
        edit_objects(root, "undo split", "other", workspace="measure")
    history = read_operation_history(root)
    retarget_measure_action(root, history.history_version, result.operation_id, ("owner", sibling), None)
    edit_objects(root, "undo split", "other", workspace="measure")
    restored = load_objects(root)
    assert {face.id for _, face in restored.faces()} == {"front", "other"}
    for identity in ("front", "other"):
        np.testing.assert_array_equal(restored.face(identity).picks()[0].region, original.region)


def test_vertex_version_allows_an_explicit_empty_prefix():
    row = {"kind": "pick", "scan": "one", "region": {"file": "picks/row.npy", "n": 1, "sha256": "a" * 64}}
    selected = record_operation(MOVE_MEASURED_POINTS, targets=("face:one", "face:two", "scan:one"),
                                values={"selected_vertices": [row], "scan_sources": [row, row], POINT_STEPS: ""})
    history = OperationHistory((selected,))
    assert history_from_values(history.record_values()) == history


@pytest.mark.parametrize("kind", [MOVE_SCAN_SOURCES, LEVEL_SPLIT])
def test_nonvertex_commands_need_no_point_version(kind):
    if kind == LEVEL_SPLIT:
        catalogue = Objects(unassigned=[Face("top", "Top", photo=("P1", "P2"))])
        proposal = {"face": "top", "levels": [{"photo": ["P1"]}, {"photo": ["P2"]}]}
        operation, _ = record_level_split(catalogue, "top", proposal)
    else:
        operation = record_operation(kind)
    assert POINT_STEPS not in operation.values
    history = OperationHistory((operation,))
    assert history_from_values(history.record_values()) == history



def test_photo_partition_keeps_an_explicit_empty_selection(tmp_path):
    first = Face("first", "Face", photo=("P1", "P2"))
    sibling = Face("second", "Face (2)", photo=("P2",))
    objects = Objects(unassigned=[first])
    save_objects(tmp_path, objects)
    operation, regions = prepare_region_split(tmp_path, objects, first, sibling)
    save_objects(tmp_path, objects, action=operation, additional_regions=regions)

    history = read_operation_history(tmp_path)
    saved = history.operations[-1]
    assert saved.kind == REGION_SPLIT and saved.values["selected_vertices"] == []
    assert POINT_STEPS in saved.values
    projected = load_objects(tmp_path)
    assert projected.face("first").photo == ("P1",)
    assert projected.face("second").photo == ("P2",)
