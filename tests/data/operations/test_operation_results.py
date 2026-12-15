"""Check the calculation key against its actual inputs and options."""

from dataclasses import replace

import pytest

from cloudet.data.operations.find_history import find_result_key
from cloudet.data.operations.operation_history import FIND_ACTION, Operation
from cloudet.data.operations.operation_results import operation_result_key


@pytest.fixture
def search():
    return Operation("find-1", FIND_ACTION, "2026-01-01T00:00:00Z", targets=("face-1",),
                     values={"band_mm": 3.0, "adjustment": "before", "assignments": "assigned"})


def test_key_ignores_recording_time(search):
    assert find_result_key(search) == find_result_key(replace(search, created="2026-01-01T01:00:00Z"))


@pytest.mark.parametrize(("field", "updated"), [("targets", ("face-2",)),
                                                ("creates", ("another-surface",))])
def test_key_tracks_the_selected_ids(search, field, updated):
    assert find_result_key(replace(search, **{field: updated})) != find_result_key(search)


def test_key_tracks_the_calculation_values(search):
    other_band = replace(search, values={**search.values, "band_mm": 6.0})
    assert find_result_key(other_band) != find_result_key(search)


def test_key_tracks_the_input_versions():
    values = {"band_mm": 3.0}
    before = operation_result_key("find face", values, {"face-1": "source-a"}, calculation_version=1)
    after = operation_result_key("find face", values, {"face-1": "source-b"}, calculation_version=1)
    assert before != after


def test_key_tracks_the_calculation_version():
    values, inputs = {"band_mm": 3.0}, {"face-1": "source-a"}
    assert operation_result_key("find face", values, inputs, calculation_version=1) != operation_result_key(
        "find face", values, inputs, calculation_version=2)


def test_key_retains_the_saved_digest():
    key = operation_result_key("find face", {"band_mm": 3.0}, {"face-1": "source-a"}, calculation_version=1,
                               targets=("face-1",))
    assert key == "2bb0594f2c2613fc5eb410887719505dc1c072f3efab3b095f0c42ac60397f70"
