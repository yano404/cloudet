"""Edit the faces searched by a saved Find operation."""

from dataclasses import replace

import numpy as np
import pytest

from cloudet.data.face_acquisition import load_face_acquisition
from cloudet.data.object_faces import Face
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.settings import load_settings, save_settings
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.timeline import measure_timeline
from cloudet.measure.timeline_changes import retarget_measure_action
from cloudet.measure.timeline_retarget import timeline_replacements
from tests.measure.test_find_faces import changed_cloud, find, search_project


@pytest.fixture
def recorded_search(search_project):
    objects = load_objects(search_project)
    objects.unassigned.append(Face("unused", "No photo points"))
    save_objects(search_project, objects)
    before = find(search_project)
    return search_project, before


def _latest_request(root):
    history, rows = measure_timeline(root)
    return root, history.history_version, rows[-1].operation.identity


def test_scope_keeps_original_vertices(recorded_search):
    root, original = recorded_search
    request = _latest_request(root)
    scope, = timeline_replacements(*request)
    assert scope.selected == ("top", "unused")

    retarget_measure_action(*request, scope.location, ("top",))

    result = load_face_acquisition(root, original.solution)
    assert tuple(result.faces) == ("top",)
    for revised, saved in zip(result.faces["top"].sources, original.faces["top"].sources, strict=True):
        np.testing.assert_array_equal(revised.region, saved.region)


def test_deselected_face_can_be_restored(recorded_search):
    root, original = recorded_search
    retarget_measure_action(*_latest_request(root), ("find",), ("top",))

    retarget_measure_action(*_latest_request(root), ("find",), ("top", "unused"))

    result = load_face_acquisition(root, original.solution)
    assert result.result_key == original.result_key


def test_rejects_changed_cloud(changed_cloud):
    root, original = changed_cloud

    with pytest.raises(InvalidMeasurement, match="source clouds changed"):
        retarget_measure_action(*_latest_request(root), ("find",), ("top",))

    assert load_face_acquisition(root, original.solution).result_key == original.result_key


def test_earlier_edit_keeps_active_result(recorded_search):
    root, _ = recorded_search
    request = _latest_request(root)
    # A later Find has different settings and gets its own result key.
    settings = load_settings(root)
    settings.rules = replace(settings.rules, pick_same_face_mm=settings.rules.pick_same_face_mm + 0.5)
    save_settings(root, settings)
    active = find(root)
    history, _ = measure_timeline(root)

    retarget_measure_action(root, history.history_version, request[2], ("find",), ("top",))

    assert load_face_acquisition(root, active.solution).result_key == active.result_key
