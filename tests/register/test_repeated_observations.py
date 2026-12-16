"""Compare saved solutions that use different readings of the same cone."""

from dataclasses import replace

import pytest

from cloudet.data.markers import load_markers, save_markers
from cloudet.data.settings import load_settings
from cloudet.register import solution_comparison
from cloudet.register.adjustment_inputs import adjustment_inputs
from cloudet.register.results import adjustment_with_inputs
from cloudet.register.solution_commands import keep_solution
from cloudet.register.use_switch import set_use
from tests.support.register_testbed import root  # noqa: F401 - fixture


SECOND_READING = "second-contact"


@pytest.fixture
def twice_read_cone(root):
    params = load_settings(root).registration
    markers = load_markers(root)
    first = next(row for row in markers.observations if (row.scan, row.marker) == ("b", "T1"))
    second = replace(first, xyz=(first.xyz[0] + 0.44, *first.xyz[1:]), reading_id=SECOND_READING)
    save_markers(root, replace(markers, observations=[*markers.observations, second]))
    return root, params


def _save_solution(root, result, version, name):
    saved, warning = keep_solution(root, result, version, name=name)
    assert not warning
    return saved.id


@pytest.fixture
def saved_choices(twice_read_cone):
    root, params = twice_read_cone
    full, version = adjustment_with_inputs(root, params)
    both = _save_solution(root, full, version, "Both readings")
    set_use(root, ("cone", "b", "T1", SECOND_READING), False)
    reduced, version = adjustment_with_inputs(root, params)
    one = _save_solution(root, reduced, version, "One reading")
    return root, params, both, one


def test_lists_the_omitted_repeat(saved_choices):
    root, params, both, one = saved_choices

    report = solution_comparison.compare_solutions(root, params, both, one)

    group, = report["left_out"]
    assert group["leaver"] == one
    assert group["rows"] == [("cone T1 in b · reading second-contact", None, "not predicted")]
    assert "changed since the solution was made" in group["note"]


def test_marks_unidentifiable_repeats(saved_choices, monkeypatch):
    root, params, both, one = saved_choices
    read = solution_comparison.solution_doc
    removed = set()

    def without_ids(project, name, *, solutions=None):
        document = read(project, name, solutions=solutions)
        for row in document.get("observations", []):
            if (row["scan"], row["marker"]) == ("b", "T1"):
                if row.pop("reading_id", None) is not None:
                    removed.add(name)
        return document

    monkeypatch.setattr(solution_comparison, "solution_doc", without_ids)
    report = solution_comparison.compare_solutions(root, params, both, one)

    assert removed == {both, one}
    assert ("cone readings", "", "could not be compared by ID") in report["differs"]
    assert any("Repeated cone T1 in b could not be matched" in group["note"] for group in report["left_out"])
    assert not any(group["rows"] for group in report["left_out"])


def _exclude_second(inputs):
    observations = [replace(row, use=False) if row.reading_id == SECOND_READING else row
                    for row in inputs.markers.observations]
    return replace(inputs, markers=replace(inputs.markers, observations=observations))


def test_uses_the_omitted_coordinates(twice_read_cone, monkeypatch):
    root, params = twice_read_cone
    full, version = adjustment_with_inputs(root, params)
    both = _save_solution(root, full, version, "Both readings")
    reduced = _exclude_second(adjustment_inputs(root, params)).adjust(params)
    one = _save_solution(root, replace(full, adjustment=reduced), version, "One reading")
    reload = solution_comparison.inputs_in_use

    def restore_choice(project, settings, name):
        used, inputs = reload(project, settings, name)
        return used, _exclude_second(inputs) if name == one else inputs

    monkeypatch.setattr(solution_comparison, "inputs_in_use", restore_choice)
    report = solution_comparison.compare_solutions(root, params, both, one)

    group, = report["left_out"]
    (label, test, reason), = group["rows"]
    assert label == "cone T1 in b · reading second-contact"
    assert not reason
    assert test.p < 0.001
