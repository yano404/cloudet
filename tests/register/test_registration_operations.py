"""Connect explicit Register commands to the results they publish."""

from dataclasses import replace

import pytest

from cloudet.data.formats import SOLUTION
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.records import read_record
from cloudet.data.settings import load_settings, save_settings, save_settings_changes
from cloudet.data.solutions import solutions_dir
from cloudet.register.matching import rematch_project
from cloudet.register.network_recording import run_recorded_precheck
from cloudet.register.precheck import precheck
from cloudet.register.results import adjustment_with_inputs
from cloudet.register.solution_commands import keep_solution
from tests.support.reference_testbed import HELD, saved_reference_project


@pytest.fixture
def placed_network(tmp_path):
    root = saved_reference_project(tmp_path)
    settings = load_settings(root)
    save_settings(root, replace(settings, registration=HELD))
    return root


def test_only_explicit_precheck_is_recorded(placed_network):
    computed = precheck(placed_network, HELD)
    assert read_operation_history(placed_network) is None

    run_recorded_precheck(placed_network, HELD)

    action, = read_operation_history(placed_network).operations
    assert action.kind == "register.precheck"
    assert action.values["result"]["ok"] == computed.ok
    assert action.values["inputs"]


def test_kept_solution_cites_its_adjustment(placed_network):
    pending, versions = adjustment_with_inputs(placed_network, HELD, authored=True)
    action, = read_operation_history(placed_network).operations
    saved, message = keep_solution(placed_network, pending, versions, name="Baseline")
    assert not message

    record = read_record(solutions_dir(placed_network) / f"{saved.id}.json", SOLUTION)
    assert action.kind == "register.adjust"
    assert any(entry.get("operation") == action.identity for entry in record["inputs"])


def test_matching_undo_is_recorded(placed_network):
    _, undo = rematch_project(placed_network, HELD)
    undo(placed_network)

    computed, restored = read_operation_history(placed_network).operations
    assert computed.kind == "register.match.compute"
    assert restored.kind == "register.match.undo"


def test_rule_edit_records_changed_values(placed_network):
    before = load_settings(placed_network)
    after = replace(before, rules=replace(before.rules, suspect_p=0.02))
    save_settings_changes(placed_network, before, after, sections=("rules",), authored=True)

    action, = read_operation_history(placed_network).operations
    assert action.values["settings"] == {"rules": {"suspect_p": 0.02}}
