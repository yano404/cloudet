"""Move the vertices of a saved Pick without moving earlier assignments."""

from dataclasses import replace

import numpy as np
import pytest

from cloudet.data.object_faces import Face, Source
from cloudet.data.object_source_edits import move_scan_sources
from cloudet.data.object_storage import load_objects, objects_path, save_objects
from cloudet.data.operations.catalogue_picks import record_measured_pick
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.measure.history import changes
from cloudet.measure.history.rows import measure_timeline
from cloudet.measure.history.changes import retarget_measure_action
from cloudet.measure.history.retarget import timeline_replacements
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.support.survey_testbed import fitted_survey


@pytest.fixture
def recorded_addition(fitted_survey):
    root, _, _ = fitted_survey
    objects = load_objects(root)
    left = objects.face("left")
    source, = left.sources
    earlier = source.region[:12]
    selected = source.region[12:24]
    left.sources = [replace(source, region=earlier, attachment=None)]
    save_objects(root, objects)
    previous = tuple(left.sources)
    original, = objects.face("right").sources
    left.sources = [replace(source, region=np.r_[earlier, selected], attachment=None)]
    operation, regions = record_measured_pick(left, previous, {source.scan: len(selected)}, None,
                                              created=False, replacing=False)
    save_objects(root, objects, action=operation, additional_regions=regions)
    history, rows = measure_timeline(root)
    request = root, history.history_version, rows[0].operation.identity
    operand, = timeline_replacements(*request)
    return request, operand.location, original.region, earlier, selected


def test_keeps_existing_destination_vertices(recorded_addition):
    request, location, original, _, selected = recorded_addition

    retarget_measure_action(*request, location, "right")

    right, = load_objects(request[0]).face("right").sources
    np.testing.assert_array_equal(right.region, np.union1d(original, selected))


def test_keeps_earlier_origin_vertices(recorded_addition):
    request, location, _, earlier, _selected = recorded_addition

    retarget_measure_action(*request, location, "right")

    left, = load_objects(request[0]).face("left").sources
    np.testing.assert_array_equal(left.region, earlier)


def test_rolls_back_combined_region(recorded_addition, monkeypatch):
    request, location, _, _earlier, _selected = recorded_addition
    root, version, _identity = request
    attachments = objects_path(root).parent / "picks"
    before = set(attachments.glob("*.npy"))

    def fail_saving(_root, *, cancelled):
        assert not cancelled()
        raise OSError("fixture refuses the refit")

    monkeypatch.setattr(changes, "run_survey", fail_saving)
    with pytest.raises(OSError, match="refuses the refit"):
        retarget_measure_action(*request, location, "right")

    assert set(attachments.glob("*.npy")) == before
    assert read_operation_history(root).history_version == version


@pytest.mark.parametrize("recorded", [False, True], ids=["before-state", "vertex-action"])
def test_creation_can_use_an_existing_face(fitted_survey, recorded):
    root, _, _ = fitted_survey
    objects = load_objects(root)
    original = objects.face("right").sources[0].region
    points = objects.face("left").sources[0].region[:5]
    face = objects.add_face(Face("addition", "Picked", sources=[Source("pick", "scan", region=points)]))
    if recorded:
        operation, regions = record_measured_pick(face, (), {"scan": len(points)}, None, created=True, replacing=False)
        save_objects(root, objects, action=operation, additional_regions=regions)
    else:
        save_objects(root, objects, action="pick")
    history, rows = measure_timeline(root)
    request = root, history.history_version, rows[0].operation.identity
    operand = next(item for item in timeline_replacements(*request) if item.label == "Destination for the picked points")

    retarget_measure_action(*request, operand.location, "right")

    revised = load_objects(root)
    assert all(face.id != "addition" for _, face in revised.faces())
    np.testing.assert_array_equal(revised.face("right").sources[0].region, np.union1d(original, points))


def test_move_joins_an_occupied_scan(fitted_survey):
    root, _, _ = fitted_survey
    objects = load_objects(root)
    moved = objects.face("left").sources[0].region
    retained = objects.face("right").sources[0].region[:30]
    objects.unassigned.append(Face("third", "Another face", sources=[Source("pick", "scan", region=retained)]))
    save_objects(root, objects)
    move_scan_sources(root, "left", "right")
    history, rows = measure_timeline(root)

    retarget_measure_action(root, history.history_version, rows[0].operation.identity, ("faces", "right"), "third")

    source, = load_objects(root).face("third").sources
    np.testing.assert_array_equal(source.region, np.union1d(moved, retained))


def test_can_rebind_scan_move_origin(fitted_survey):
    root, _, _ = fitted_survey
    objects = load_objects(root)
    replacement = objects.add_face(Face("replacement", "Replacement"))
    save_objects(root, objects)
    source = objects.face("left").sources[0]
    region = source.region[:200]
    picked = objects.add_face(Face("picked", "Picked face", sources=[Source("pick", source.scan, region=region)]))
    operation, regions = record_measured_pick(picked, (), {source.scan: len(region)}, None,
                                              created=True, replacing=False)
    save_objects(root, objects, action=operation, additional_regions=regions)
    move_scan_sources(root, picked.id, "right")
    history, rows = measure_timeline(root)
    retarget_measure_action(root, history.history_version, rows[0].operation.identity,
                            ("pick_destination", picked.id), replacement.id)
    changed, rows = measure_timeline(root)
    motion = rows[1].operation.identity
    choices = timeline_replacements(root, changed.history_version, motion)
    origin = next(operand for operand in choices if operand.location == ("scan_origin", picked.id))

    repaired = retarget_measure_action(root, changed.history_version, motion, origin.location, replacement.id)

    assert not repaired.objects.face(replacement.id).sources


@pytest.fixture
def recorded_replacement(recorded_addition):
    request, location, original, earlier, selected = recorded_addition
    root = request[0]
    objects = load_objects(root)
    replacement = selected + len(selected)
    face = objects.face("left")
    previous = tuple(face.sources)
    face.sources = [Source("pick", "scan", region=np.r_[earlier, replacement])]
    operation, regions = record_measured_pick(face, previous, {"scan": len(replacement)}, None,
                                              created=False, replacing=True)
    save_objects(root, objects, action=operation, additional_regions=regions)
    history, rows = measure_timeline(root)
    return root, history, rows[-1].operation.identity, location, original, replacement


def test_replacing_keeps_unrelated_points(recorded_replacement):
    root, history, identity, location, original, replacement = recorded_replacement
    retarget_measure_action(root, history.history_version, identity, location, "right")

    right, = load_objects(root).face("right").sources
    np.testing.assert_array_equal(right.region, np.union1d(original, replacement))


def test_replacing_keeps_the_later_name(recorded_replacement):
    root, _, identity, location, original, replacement = recorded_replacement
    edit_objects(root, "rename face", "right", "Boundary", workspace="measure")
    history, _ = measure_timeline(root)

    retarget_measure_action(root, history.history_version, identity, location, "right")

    face = load_objects(root).face("right")
    assert face.name == "Boundary"
    source, = face.sources
    np.testing.assert_array_equal(source.region, np.union1d(original, replacement))
