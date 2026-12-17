"""Saved Measure and history verify every point receipt before using it."""

from dataclasses import replace
from shutil import copytree

import pytest

from cloudet.core.plyio import read_ply_xyz, write_ply_xyz
from cloudet.data.formats import OBJECTS
from cloudet.data.object_storage import load_objects, objects_path, save_objects
from cloudet.data.operations.operation_history import operation_history_path, read_operation_history
from tests.support.project_records import save_operation_history
from cloudet.data.operations.operation_updates import publish_operations
from cloudet.data.records import read_record, write_record
from cloudet.data.scans import load_scans, save_scans
from cloudet.data.survey import point_inputs
from cloudet.data.survey.build_commands import result_command
from cloudet.data.survey.editable_recipe import available_geometry
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.paths import result_path
from cloudet.data.survey.point_inputs import capture_point_files, point_file_receipt
from cloudet.data.survey.result_format import MEASURE_RESULTS
from cloudet.measure.find_faces import find_faces
from cloudet.measure import measure_survey
from cloudet.measure.history.changes import retarget_measure_action
from cloudet.measure.history.rows import measure_timeline, preview_measure_action
from cloudet.measure.inspection_edits import accept_face
from cloudet.measure.measure_export import export_measure, geometry_summary_path
from cloudet.measure.measure_records import read_active_survey
from cloudet.measure.survey_workflow import refit_stale_survey, refit_switched_survey, run_survey, save_survey_build
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.support.survey_testbed import (
    fixed_adjustment, opposing_faces_project, opposing_scans_project, photogrammetry_search_project, picked_project,
)


_FIELDS = {"placed_scans", "scan_input_version", "scan_version_kind"}


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "survey"
    root.mkdir()
    opposing_faces_project(root)
    edit_objects(root, "rename face", "left", "Boundary", workspace="measure")
    edit_objects(root, "rename face", "right", "Opposite", workspace="measure")
    run_survey(root)
    return root


def _modify_saved_result(root, path, revise):
    document = read_record(path, MEASURE_RESULTS)
    index = next(i for i, entry in enumerate(document["inputs"]) if "scan_input_version" in entry)
    receipt = document["inputs"][index]
    document["inputs"][index:index+1] = revise(receipt)
    write_record(path, MEASURE_RESULTS, document["body"], root=root, inputs=document["inputs"])


def _modify_latest_receipt(root, revise):
    history = read_operation_history(root)
    latest = history.operations[-1]
    receipt, = latest.values["survey_inputs"]
    updated = replace(latest, values={**latest.values, "survey_inputs": revise(receipt)})
    changed = history.replacing(latest.identity, updated)
    path = objects_path(root)
    document = read_record(path, OBJECTS)
    with publish_operations(root, history, changed, (path,)) as provenance:
        write_record(path, OBJECTS, document["body"], root=root, inputs=(provenance,))


def _preview(root, index):
    history, rows = measure_timeline(root)
    return preview_measure_action(root, history.history_version, rows[index].operation.identity)


def _without(receipt, *fields):
    return {key: value for key, value in receipt.items() if key not in fields}


@pytest.mark.parametrize("revise, result_reason, history_reason", [
    pytest.param(lambda receipt: [_without(receipt, "scan_version_kind")], "incomplete", "incomplete", id="unlabelled"),
    pytest.param(lambda receipt: [{**receipt, "scan_version_kind": "another"}], "version kind", "version kind", id="unknown-kind"),
    pytest.param(lambda receipt: [{**receipt, "scan_version_kind": 3}], "version kind", "version kind", id="integer-kind"),
    pytest.param(lambda receipt: [{**receipt, "placed_scans": ["scan", "scan"]}], "list of source scans",
                 "list of source scans", id="duplicate-scan"),
    pytest.param(lambda receipt: [{**receipt, "placed_scans": ["scan", "missing"]}], "saved adjustment",
                 "saved adjustment", id="missing-scan"),
    pytest.param(lambda receipt: [{**receipt, "scan_input_version": "no"}], "point content version",
                 "point content version", id="malformed-digest"),
    pytest.param(lambda receipt: [receipt, {**receipt, "scan_input_version": "0" * 64}], "conflicting",
                 "conflicting", id="later-conflict"),
    pytest.param(lambda receipt: [receipt, {**receipt, "scan_version_kind": False}], "version kind",
                 "version kind", id="later-mistyped"),
    pytest.param(lambda receipt: [_without(receipt, "scan_input_version")], "incomplete", "incomplete", id="partial"),
    pytest.param(lambda receipt: [_without(receipt, *_FIELDS)], "were not recorded", None, id="omitted"),
])
def test_invalid_receipts_stop_the_requested_work_and_keep_saved_files(project, tmp_path, revise, result_reason, history_reason):
    root = project
    identity = read_active_survey(root).record.solution.identity
    saved = result_path(root, identity)
    _modify_saved_result(root, saved, revise)
    _modify_latest_receipt(root, revise)
    before = saved.read_bytes()
    history_version = read_operation_history(root).history_version

    state = read_active_survey(root)
    assert not state.record.is_current and result_reason in state.refit_block
    assert refit_stale_survey(root, identity).refit_block == state.refit_block
    assert refit_switched_survey(root, identity).refit_block == state.refit_block
    assert saved.read_bytes() == before
    assert read_operation_history(root).history_version == history_version
    assert _preview(root, 0).record is not None
    if history_reason is None:
        latest = _preview(root, 1)
        assert latest.record is None and latest.limitation == "Point cloud versions were not recorded for this state."
    else:
        with pytest.raises(ValueError, match=history_reason):
            _preview(root, 1)
    for selection in ("", identity):
        destination = tmp_path / "refused.json"
        with pytest.raises(InvalidMeasurement, match="inputs changed"):
            export_measure(root, destination, solution=selection)
        assert not destination.exists() and not geometry_summary_path(destination).exists()


def test_absent_latest_receipt_does_not_borrow_an_earlier_receipt(project):
    _modify_latest_receipt(project, lambda _: [])

    assert _preview(project, 0).record is not None
    latest = _preview(project, 1)
    assert latest.record is None and latest.limitation == "Point cloud versions were not recorded for this state."
    assert read_active_survey(project).record.is_current


def test_identical_receipts_and_unrelated_inputs_allow_relocation(project, tmp_path, monkeypatch):
    original = read_active_survey(project).record
    saved = result_path(project, original.solution.identity)
    _modify_saved_result(project, saved, lambda receipt: [receipt, receipt])
    _modify_latest_receipt(project, lambda receipt: [receipt, {"role": "settings", "path": "settings.json"}, receipt])
    copied = copytree(project, tmp_path / "relocated")
    digest = point_inputs.point_content_version
    checked = []

    def count_checks(root, sources):
        checked.append(tuple(source.scan for source in sources))
        return digest(root, sources)

    monkeypatch.setattr(point_inputs, "point_content_version", count_checks)
    state = read_active_survey(copied)

    assert state.record.is_current and not state.refit_block
    assert state.record.body == original.body
    assert checked == [("scan",)]
    assert _preview(copied, 1).record is not None
    destination = tmp_path / "geometry.json"
    assert export_measure(copied, destination, chosen=("face:left",)) == destination
    assert geometry_summary_path(destination).is_file()


def test_omitting_a_measured_scan_cannot_use_the_valid_empty_digest(project):
    identity = read_active_survey(project).record.solution.identity
    empty = point_file_receipt(project, ())
    _modify_saved_result(project, result_path(project, identity), lambda receipt: [{**receipt, **empty}])
    _modify_latest_receipt(project, lambda receipt: [{**receipt, **empty}])

    state = read_active_survey(project)
    assert not state.record.is_current and "omits scans used" in state.refit_block
    with pytest.raises(ValueError, match="omits scans used"):
        _preview(project, 1)


def test_an_ordinary_point_file_change_remains_a_refittable_change(project):
    source = project / "sample.ply"
    write_ply_xyz(source, read_ply_xyz(source) + (0.1, 0.0, 0.0))
    state = read_active_survey(project)
    assert not state.record.is_current and "scan point files changed" in state.record.outdated_inputs
    assert not state.refit_block
    assert refit_stale_survey(project, state.record.solution.identity).record.is_current


def test_an_invalid_receipt_arriving_before_the_switch_refit_blocks_publication(project):
    original = read_active_survey(project).record
    saved = result_path(project, original.solution.identity)
    source = project / "sample.ply"
    write_ply_xyz(source, read_ply_xyz(source) + (0.1, 0.0, 0.0))
    before = []

    def after_initial_check():
        _modify_saved_result(project, saved, lambda receipt: [_without(receipt, "scan_version_kind")])
        before.append(saved.read_bytes())
        return False

    state = refit_switched_survey(project, original.solution.identity, cancelled=after_initial_check)

    assert len(before) == 1 and saved.read_bytes() == before[0]
    assert not state.record.is_current and "incomplete" in state.refit_block


def _store_offset(root, identity):
    run_survey(root)
    record = read_active_survey(root).record
    choice = next(row for row in available_geometry(record, {}) if row.identity == identity)
    save_survey_build(root, record, result_command("offset", "Offset", {"plane": choice}, {"distance_mm": 12.}))
    return read_operation_history(root)


def _manual_build(root, *, one_scan):
    opposing_scans_project(root)
    fixed_adjustment(root, "first", translations={"scan": (0, 0, 0), "other": (0, 0, 0)})
    if one_scan:
        edit_objects(root, "delete face", "right", workspace="measure")
    else:
        edit_objects(root, "rename face", "left", "Manual", workspace="measure")
    return _store_offset(root, "left")


def test_manual_measure_and_build_history_allow_fewer_scans_than_the_adjustment(tmp_path):
    history = _manual_build(tmp_path, one_scan=True)
    record = read_active_survey(tmp_path).record
    receipt = next(entry for entry in history.operations[-1].values["survey_inputs"] if "scan_input_version" in entry)
    assert receipt["placed_scans"] == ["scan"] and record.is_current
    assert _preview(tmp_path, 0).record is not None
    assert _preview(tmp_path, 1).record is not None


@pytest.mark.parametrize("one_scan, recorded", [
    (True, ()), (True, ("other",)), (False, ("scan",)),
], ids=["empty", "different-scan", "incomplete-scan-set"])
def test_build_preview_refuses_missing_used_scans_before_reading_fit_points(tmp_path, monkeypatch, one_scan, recorded):
    history = _manual_build(tmp_path, one_scan=one_scan)
    retained = _preview(tmp_path, 1)
    assert retained.record is not None
    build = history.operations[-1]
    sources = capture_point_files(tmp_path, load_scans(tmp_path), set(recorded))
    fabricated = point_file_receipt(tmp_path, sources)
    inputs = [{**entry, **fabricated} if "scan_input_version" in entry else entry
              for entry in build.values["survey_inputs"]]
    forged = replace(build, values={**build.values, "survey_inputs": inputs})
    changed = history.replacing(build.identity, forged)
    save_operation_history(tmp_path, changed, expected_version=history.history_version)
    paths = (result_path(tmp_path, "first"), operation_history_path(tmp_path), objects_path(tmp_path))
    before = tuple(path.read_bytes() for path in paths)

    def refuse_unverified_points(*args, **kwargs):
        pytest.fail("replay started reading fit points without a receipt for their scan")

    monkeypatch.setattr(measure_survey, "load_fit_points", refuse_unverified_points)
    with pytest.raises(ValueError, match="omits scans used by the measurement"):
        preview_measure_action(tmp_path, changed.history_version, forged.identity)
    assert tuple(path.read_bytes() for path in paths) == before
    cloud = tmp_path / "left.ply"
    write_ply_xyz(cloud, read_ply_xyz(cloud) + (0.75, 0, 0))
    with pytest.raises(ValueError, match="omits scans used by the measurement"):
        preview_measure_action(tmp_path, changed.history_version, forged.identity)
    assert tuple(path.read_bytes() for path in paths) == before


def test_photo_only_build_replays_the_ordinary_empty_receipt(tmp_path):
    picked_project(tmp_path, with_photo=True)
    objects = load_objects(tmp_path)
    objects.face("front").sources = []
    save_objects(tmp_path, objects)
    history = _store_offset(tmp_path, "front")
    build = history.operations[-1]
    receipt = next(entry for entry in build.values["survey_inputs"] if "scan_input_version" in entry)

    assert {key: receipt[key] for key in _FIELDS} == point_file_receipt(tmp_path, ())
    state = preview_measure_action(tmp_path, history.history_version, build.identity)
    assert state.record is not None and state.record.face("front").plane is not None


def test_inspect_retarget_rejects_a_scan_without_a_receipt_when_the_selected_step_is_suppressed(tmp_path):
    _manual_build(tmp_path, one_scan=False)
    record = read_active_survey(tmp_path).record
    accept_face(tmp_path, "left", record, expected_version=load_objects(tmp_path).saved_version)
    history = read_operation_history(tmp_path)
    build, approval = history.operations[-2:]
    empty = point_file_receipt(tmp_path, ())
    inputs = [{**entry, **empty} if "scan_input_version" in entry else entry for entry in build.values["survey_inputs"]]
    forged = replace(build, values={**build.values, "survey_inputs": inputs})
    changed = history.replacing(build.identity, forged).replacing(approval.identity, replace(approval, suppressed=True))
    save_operation_history(tmp_path, changed, expected_version=history.history_version)
    paths = (result_path(tmp_path, "first"), operation_history_path(tmp_path), objects_path(tmp_path))
    before = tuple(path.read_bytes() for path in paths)

    with pytest.raises(ValueError, match="omits scans used"):
        retarget_measure_action(tmp_path, changed.history_version, approval.identity, ("faces", "left"), "right")

    assert tuple(path.read_bytes() for path in paths) == before


def test_measure_that_uses_find_requires_even_the_placed_scan_without_a_fit(tmp_path):
    photogrammetry_search_project(tmp_path)
    distant = tmp_path / "second.ply"
    write_ply_xyz(distant, read_ply_xyz(distant) + (10_000.0, 0.0, 0.0))
    acquisition = find_faces(tmp_path, cancelled=lambda: False, progress=lambda *_: None)
    assert acquisition.faces["top"].scans == ("first",)
    run_survey(tmp_path)
    record = read_active_survey(tmp_path).record
    receipt = next(entry for entry in record.inputs if "scan_input_version" in entry)
    assert receipt["placed_scans"] == ["first", "second"] and record.is_current
    assert {source["scan"] for source in record.body["faces"]["top"]["sources"] if source.get("scan")} == {"first"}
    sources = capture_point_files(tmp_path, load_scans(tmp_path), {"first"})
    incomplete = point_file_receipt(tmp_path, sources)
    saved = result_path(tmp_path, acquisition.solution)
    _modify_saved_result(tmp_path, saved, lambda receipt: [{**receipt, **incomplete}])

    state = read_active_survey(tmp_path)
    assert not state.record.is_current and "saved adjustment" in state.refit_block


def test_unlabelled_content_is_refused_without_rewriting(project):
    saved = result_path(project, read_active_survey(project).record.solution.identity)
    without_kind = lambda receipt: [_without(receipt, "scan_version_kind")]
    _modify_saved_result(project, saved, without_kind)
    _modify_latest_receipt(project, without_kind)
    before = saved.read_bytes(), read_operation_history(project).history_version

    assert not read_active_survey(project).record.is_current
    assert (saved.read_bytes(), read_operation_history(project).history_version) == before


def test_empty_find_and_measure_have_a_valid_empty_scan_receipt(tmp_path):
    photogrammetry_search_project(tmp_path)
    scans = load_scans(tmp_path)
    save_scans(tmp_path, replace(scans, scans=[replace(scan, enabled=False) for scan in scans.scans]))
    acquisition = find_faces(tmp_path, cancelled=lambda: False, progress=lambda *_: None)
    run_survey(tmp_path)
    record = read_active_survey(tmp_path).record
    document = read_record(result_path(tmp_path, acquisition.solution), MEASURE_RESULTS)
    receipt = next(entry for entry in document["inputs"] if "scan_input_version" in entry)

    assert record.is_current and _preview(tmp_path, 0).record is not None
    assert {key: receipt[key] for key in _FIELDS} == point_file_receipt(tmp_path, ())
