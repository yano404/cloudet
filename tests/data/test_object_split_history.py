"""Keep split restoration bound to the current operation history."""

from copy import deepcopy
from dataclasses import replace

import pytest

from cloudet.data.catalogue_record_rules import LEVEL_SPLIT, REJECT_SPLIT, RESTORE_SPLIT
from cloudet.data.object_faces import Face
from cloudet.data.object_storage import load_object_listing, load_objects, objects_path
from cloudet.data.objects import Objects
from cloudet.data.operations.catalogue_operations import is_catalogue_command, replay_catalogue_operations
from cloudet.data.operations.catalogue_records import object_catalogue_payload
from cloudet.data.operations.operation_history import (
    OPERATION_HISTORY, PROJECT_INPUT, PROJECT_SEED, OperationHistory, operation_history_path, read_operation_history,
)
from cloudet.data.operations.operation_updates import record_operation
from tests.support.project_records import save_operation_history
from cloudet.data.records import UnsupportedRecord, edit_entry, write_record
from tests.support.catalogue_changes import catalogue_changes


def _require_rejection(root, history, reason):
    path = operation_history_path(root)
    with pytest.raises(UnsupportedRecord, match=reason):
        save_operation_history(root, history, expected_version=None)
    with pytest.raises(UnsupportedRecord, match=reason):
        replay_catalogue_operations(history, base=objects_path(root).parent)
    assert not path.exists()

    write_record(path, OPERATION_HISTORY, history.record_values(), root=root)
    unsupported = path.read_bytes()
    for read in (read_operation_history, load_object_listing, load_objects):
        with pytest.raises(UnsupportedRecord, match=reason):
            read(root)
    assert path.read_bytes() == unsupported and not objects_path(root).parent.exists()


@pytest.mark.parametrize("carrier", ["seed", "input snapshot", "input difference", "catalogue difference"])
@pytest.mark.parametrize("suppressed", [False, True])
def test_embedded_split_history_is_rejected_in_catalogue_history(tmp_path, carrier, suppressed):
    before = object_catalogue_payload(Objects(unassigned=[Face("other", "Other")]))
    after = deepcopy(before)
    after["edits"].append(edit_entry("split face", "top", {}, {}))
    seed = record_operation(PROJECT_SEED, values={"catalogue": before, "catalogue_saved": True})
    difference = catalogue_changes(before, after)
    if carrier == "seed":
        history = OperationHistory((replace(seed, values={**seed.values, "catalogue": after}, suppressed=suppressed),))
    else:
        if carrier == "input snapshot":
            kind, values = PROJECT_INPUT, {"catalogue": after}
        elif carrier == "input difference":
            kind, values = PROJECT_INPUT, {"catalogue_changes": difference}
        else:
            kind, values = "catalogue.pick_by_reference", difference
        operation = replace(record_operation(kind, values=values), suppressed=suppressed)
        history = OperationHistory((seed, operation))
    _require_rejection(tmp_path, history, "unsupported embedded split history")


@pytest.mark.parametrize("values", [{"receipt": {}}, {"split": "valid", "receipt": {}},
                                    {"split": "valid", "faces": {}}, {"split": " "}, {}])
@pytest.mark.parametrize("suppressed", [False, True])
def test_restore_rejects_alternate_history_and_missing_split_reference(tmp_path, values, suppressed):
    action = record_operation(RESTORE_SPLIT, targets=("face:top",), values=values)
    assert is_catalogue_command(action)
    history = OperationHistory((replace(action, suppressed=suppressed),))
    reason = "catalogue command cannot contain a catalogue face difference" if "faces" in values else "must refer to its original operation"
    _require_rejection(tmp_path, history, reason)


@pytest.mark.parametrize("kind", [LEVEL_SPLIT, REJECT_SPLIT])
@pytest.mark.parametrize("suppressed", [False, True])
def test_level_history_refuses_old_proposal_parts(tmp_path, kind, suppressed):
    proposal = {"levels": [{"photo": ["P1"]}, {"photo": ["P2"]}], "parts": [["P1"], ["P2"]]}
    operation = record_operation(kind, targets=("face:top",), values={"proposal": proposal})
    history = OperationHistory((replace(operation, suppressed=suppressed),))
    _require_rejection(tmp_path, history, "unsupported parts list")


@pytest.mark.parametrize("carrier", ["seed", "input snapshot", "input difference"])
def test_catalogue_inputs_refuse_old_proposal_parts(tmp_path, carrier):
    before = object_catalogue_payload(Objects(unassigned=[Face("top", "Top", photo=("P1", "P2"))]))
    after = deepcopy(before)
    after["proposals"] = [{"face": "top", "parts": [["P1"], ["P2"]]}]
    seed = record_operation(PROJECT_SEED, values={"catalogue": before, "catalogue_saved": True})
    if carrier == "seed":
        history = OperationHistory((replace(seed, values={**seed.values, "catalogue": after}),))
    else:
        values = {"catalogue": after} if carrier == "input snapshot" else {"catalogue_changes": catalogue_changes(before, after)}
        history = OperationHistory((seed, record_operation(PROJECT_INPUT, values=values)))
    _require_rejection(tmp_path, history, "unsupported parts list")
