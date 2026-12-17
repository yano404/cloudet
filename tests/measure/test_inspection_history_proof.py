"""Check Inspect targets and replay ownership before using saved selections."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cloudet.data.face_acquisition import AcquiredFace, FaceAcquisition
from cloudet.data.object_face_records import source_to_record
from cloudet.data.object_faces import Face, Source
from cloudet.data.object_storage import objects_path
from cloudet.data.objects import Objects
from cloudet.data.operations import inspection_evidence
from cloudet.data.operations.catalogue_operations import replay_catalogue_operations
from cloudet.data.operations.catalogue_records import object_catalogue_payload
from cloudet.data.operations.find_history import find_result_key
from cloudet.data.operations.inspection_commands import INSPECTION_COMMANDS, POINT_STEPS, SCOPE
from cloudet.data.operations.operation_history import (
    FIND_ACTION, OPERATION_HISTORY, PROJECT_SEED, OperationHistory, history_from_values, operation_history_path,
    read_operation_history,
)
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.records import InvalidRecord, write_record
from cloudet.measure.history.inspection_edit import inspection_replacement
from cloudet.measure.history.retarget import timeline_replacements
from tests.support.project_records import save_operation_history


@pytest.mark.parametrize("kind", sorted(INSPECTION_COMMANDS))
@pytest.mark.parametrize("primary", [(), ("scan:scan",), ("face:",), ("face:   ",), (False,)])
def test_inspection_requires_a_face_as_its_first_target(tmp_path, kind, primary):
    root = tmp_path
    operation = record_operation(kind, targets=("face:front",), values={"decision": {}, POINT_STEPS: ""})
    invalid = {"operations": [{**OperationHistory((operation,)).record_values()["operations"][0], "targets": list(primary),
                                "suppressed": True}]}
    object.__setattr__(operation, "targets", primary)
    object.__setattr__(operation, "suppressed", True)
    history = OperationHistory((operation,))

    with pytest.raises(InvalidRecord, match="face identity"):
        save_operation_history(root, history, expected_version=None)
    assert not operation_history_path(root).exists()
    with pytest.raises(InvalidRecord, match="face identity"):
        replay_catalogue_operations(history)
    with pytest.raises(InvalidRecord, match="face identity"):
        inspection_replacement(SimpleNamespace(action=operation), ("faces", "front"), "other")
    write_record(operation_history_path(root), OPERATION_HISTORY, invalid, root=root)
    before = operation_history_path(root).read_bytes()
    with pytest.raises(InvalidRecord, match="face identity|Operation targets"):
        read_operation_history(root)
    with pytest.raises(InvalidRecord, match="face identity|Operation targets"):
        timeline_replacements(root, history.history_version, operation.identity)
    assert operation_history_path(root).read_bytes() == before and not objects_path(root).exists()


@pytest.mark.parametrize("kind", sorted(INSPECTION_COMMANDS))
def test_inspection_keeps_later_qualified_targets(kind):
    targets = ("face:front", "scan:scan", "mark:scan:1", "photo:P1", "object:housing")
    operation = record_operation(kind, targets=targets, values={"decision": {}, POINT_STEPS: ""})
    initial = record_operation(PROJECT_SEED, values={"catalogue": object_catalogue_payload(Objects(unassigned=[
        Face("front", "Front"),
    ]))})
    history = history_from_values(OperationHistory((initial, operation)).record_values())

    assert history.operations[-1].targets == targets
    assert replay_catalogue_operations(history).outcomes[-1].status is OperationStatus.APPLIED


@pytest.mark.parametrize(("proof", "applied"), [
    ("missing Mark support", False), ("empty Mark support", False), ("missing attachment", False),
    ("changed attachment", False),
    ("manual Pick", True), ("partial manual Pick", False), ("clipped Mark", True), ("archived Mark", True),
    ("verified Find Mark", True), ("verified Find Pick", True), ("verified Find Pick on the manual Mark scan", False),
    ("two scans proved", True), ("one of two scans proved", False),
    ("missing photo", False), ("proved photo", True), ("unchanged history", True),
])
def test_inspection_replay_checks_all_selected_inputs_without_using_unproved_mark_vertices(tmp_path, monkeypatch, proof, applied):
    root = tmp_path
    regions = {}
    selected = Source("pick", "a", region=np.array([25, 73], dtype=np.int64))
    other = Source("pick", "b", region=np.array([5, 8], dtype=np.int64))
    unknown_mark = Source("mark", "b" if proof == "verified Find Pick" else "a", 1)
    sources = [unknown_mark]
    photos = []
    requested = [selected]
    requested_photo = []
    if proof in {"manual Pick", "two scans proved", "missing photo", "proved photo"}:
        sources.append(selected)
    if proof == "partial manual Pick":
        sources.append(replace(selected, region=selected.region[:1]))
    if proof == "clipped Mark":
        sources.append(Source("mark", "a", 2, region=selected.region))
    if proof in {"two scans proved", "one of two scans proved"}:
        requested.append(other)
        sources.append(other)
    if proof in {"missing photo", "proved photo"}:
        photos = ["P1"]
        requested_photo = ["P1" if proof == "proved photo" else "P2"]

    face = Face("front", "Front", photo=tuple(photos), sources=sources)
    seed = record_operation(PROJECT_SEED, values={"catalogue": object_catalogue_payload(Objects(unassigned=[face]), regions)})
    earlier = OperationHistory((seed,))
    find = record_operation(FIND_ACTION, targets=("front",), values={
        "adjustment": "active", "assignments": "found", "scans": ["a"], "scan_inputs": "a" * 64,
    })
    prefix = earlier.appending((find,))
    version = inspection_evidence.point_steps_version(prefix if proof == "unchanged history" else earlier)
    key = find_result_key(find)
    found = Source("mark", "a", 2, region=selected.region) if proof == "verified Find Mark" else selected
    stored = FaceAcquisition("active", {"front": AcquiredFace(sources=(found,))}, result_key=key)
    values = {
        "decision": {"scope": [source_to_record(region, regions) for region in requested], "scope_photo": requested_photo},
        "adjustment": "active", POINT_STEPS: version,
    }
    if proof == "empty Mark support":
        values["mark_support"] = {}
    if proof in {"missing attachment", "changed attachment", "archived Mark"}:
        if proof == "changed attachment":
            saved_mark = replace(selected, region=np.array([3, 9], dtype=np.int64))
            mark_support = source_to_record(saved_mark, regions)
            path = objects_path(root).parent / mark_support["region"]["file"]
            path.parent.mkdir(parents=True)
            regions.pop(path.name)
            np.save(path, selected.region)
        else:
            mark_support = source_to_record(selected, regions)
        if proof == "missing attachment":
            mark_support["region"] = {"file": "picks/unavailable.npy", "n": 2, "sha256": "a" * 64}
        values["mark_support"] = {inspection_evidence._mark_source_identity(unknown_mark): mark_support}
    recorded = record_operation(SCOPE, targets=("face:front",), values=values)
    history = history_from_values(prefix.appending((recorded,)).record_values())

    def refuse_live_vertices(*_args):
        pytest.fail("inspection replay opened current Mark vertices instead of archived evidence")

    monkeypatch.setattr(inspection_evidence, "recorded_source_vertices", refuse_live_vertices)
    acquisitions = {("active", key): stored} if proof.startswith("verified Find") else {}
    replayed = replay_catalogue_operations(history, base=objects_path(root).parent,
                                           regions=regions, acquisitions=acquisitions)

    assert replayed.outcomes[-1].status is (OperationStatus.APPLIED if applied else OperationStatus.UNAVAILABLE)
    assert bool(replayed.state["unassigned"][0].get("decisions")) == applied
    assert not operation_history_path(root).exists()
