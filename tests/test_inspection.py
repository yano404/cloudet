"""Inspection flags use saved differences and manual choices use original vertices."""

import numpy as np
import pytest

from cloudet.core.plyio import read_ply_xyz
from cloudet.data.face_decisions import FaceDecisions, FaceExclusion
from cloudet.data.files import capture_reads
from cloudet.data.layout import scan_dir
from cloudet.data.object_faces import Source
from cloudet.data.object_storage import load_objects, objects_version, save_objects
from cloudet.data.rules import RuleValues
from cloudet.measure.face_inputs import measured_faces
from cloudet.measure.face_point_rows import rectangle_contains
from cloudet.measure.face_residuals import FaceResiduals
from cloudet.measure.face_source_points import source_vertex_numbers
from cloudet.measure.inspection import InspectionIssue, IssueKind, group_scan_issues, inspect_faces, residual_patches, scan_issues
from cloudet.measure.inspection_edits import accept_face, change_inspection, exclude_mark, exclude_scan, fit_in_region, separate_face
from cloudet.measure.inspection_edits import InspectionChange, InspectionUndo, undo_inspection
from cloudet.measure.measure_records import RecordedSurvey, load_active_survey
from cloudet.measure.survey_solution import SurveySolution
from cloudet.measure.survey_workflow import run_survey
from support import save_plane
from survey_testbed import fixed_adjustment, picked_project


@pytest.mark.parametrize("difference,p,flagged", [(0.12, .01, True), (0.10, .01, False), (0.2, .05, False)])
def test_scan_offset_requires_both_thresholds(difference, p, flagged):
    result = RecordedSurvey(SurveySolution("solution", None), {
        "faces": {"face": {"sources": [{"scan": "scan"}]}},
        "comparisons": {"face": [{"label": "scan", "position_p": p, "difference_mm": difference,
                                  "investigation": None}]},
    }, ())

    assert bool(scan_issues(result, "face", RuleValues())) is flagged


def test_repeated_scan_offsets_form_one_registration_issue():
    issues = tuple(InspectionIssue(IssueKind.SCAN, (face,), "scan", .18, .01) for face in ("top", "left", "right"))

    issue, = group_scan_issues(issues, 3)

    assert issue.kind is IssueKind.REPEATED
    assert issue.faces == ("top", "left", "right")


def test_disconnected_bins_do_not_make_a_patch():
    values = np.zeros((10, 10))
    values[2:5, 2:4] = 0.07
    values[0, 0] = 0.11
    edges = np.arange(11)
    residuals = FaceResiduals(values, edges, edges, 50., {}, {}, True, values.ravel())

    patch, = residual_patches(residuals, RuleValues())

    assert patch.fraction == 0.06
    assert patch.contains(np.array([[2.5, 2.5], [0.5, 0.5]])).tolist() == [True, False]


@pytest.fixture
def fitted_project(tmp_path):
    picked_project(tmp_path)
    run_survey(tmp_path)
    return tmp_path


def test_fitting_the_rectangle_saves_a_scope_in_original_vertices(fitted_project):
    root = fitted_project
    record = load_active_survey(root)
    fit_in_region(root, "front", record, rectangle_contains((-200., 0., -200., 200.)),
                  expected_version=objects_version(root))

    objects = load_objects(root)
    source = objects.face("front").picks()[0]
    scope = objects.face("front").decisions.scope[0]
    effective = measured_faces(root, record.solution.identity, objects)[0][1].picks()[0]
    assert len(source.region) == 2500
    assert 0 < len(scope.region) < 2500
    np.testing.assert_array_equal(effective.region, scope.region)


def test_undo_scope_restores_the_previous_vertices(fitted_project):
    root = fitted_project
    record = load_active_survey(root)
    edit = fit_in_region(root, "front", record, rectangle_contains((-200., 0., -200., 200.)),
                         expected_version=objects_version(root))

    change_inspection(root, "front", lambda _: edit.previous, expected_version=objects_version(root))

    effective = measured_faces(root, record.solution.identity, load_objects(root))[0][1]
    np.testing.assert_array_equal(effective.picks()[0].region, np.arange(2500))


def test_excluding_a_scan_records_the_observed_difference(fitted_project):
    root = fitted_project
    reason = FaceExclusion("scan off", .21, .004)

    exclude_scan(root, "front", "scan", reason, expected_version=objects_version(root))

    objects = load_objects(root)
    assert objects.face("front").decisions.excluded_scans == {"scan": reason}
    assert not measured_faces(root, "scan-scan", objects)[0][1].sources


def test_separating_a_face_does_not_keep_shared_vertices(fitted_project):
    root = fitted_project
    record = load_active_survey(root)
    edit = separate_face(root, "front", record, rectangle_contains((-200., 0., -200., 200.)),
                         expected_version=objects_version(root))

    objects = load_objects(root)
    sibling = objects.face(edit.face_to_select)
    old, new = (face.picks()[0].region for _, face in measured_faces(root, record.solution.identity, objects))
    assert sibling.decisions.split_from == "front"
    assert not np.intersect1d(old, new).size
    np.testing.assert_array_equal(np.union1d(old, new), np.arange(2500))


def test_approval_applies_only_to_its_saved_adjustment(fitted_project):
    root = fitted_project
    record = load_active_survey(root)
    accept_face(root, "front", record, expected_version=objects_version(root))
    current = load_active_survey(root)
    assert inspect_faces(root, current, RuleValues(), cancelled=lambda: False).approved == {"front"}

    fixed_adjustment(root, "other")
    run_survey(root)

    current = load_active_survey(root)
    assert not inspect_faces(root, current, RuleValues(), cancelled=lambda: False).approved


def test_moving_the_measured_points_keeps_the_original_scan_rows(fitted_project):
    from cloudet.data.object_faces import Face
    from cloudet.data.object_storage import save_objects
    from cloudet.measure.inspection_edits import move_measured_face_points

    root = fitted_project
    objects = load_objects(root)
    objects.add_face(Face("other", "Other"))
    save_objects(root, objects)
    run_survey(root)
    record = load_active_survey(root)

    move_measured_face_points(root, "front", "other", record, expected_version=objects_version(root))

    faces = {face.id: face for _, face in measured_faces(root, record.solution.identity, load_objects(root))}
    assert not faces["front"].sources
    np.testing.assert_array_equal(faces["other"].picks()[0].region, np.arange(2500))


def test_pick_after_a_split_adds_vertices_to_the_fit(fitted_project):
    from cloudet.data.object_faces import Source
    from cloudet.data.object_storage import save_objects
    from cloudet.register.object_source_edits import append_scan_source

    root = fitted_project
    extra = np.arange(2497, 2500)
    objects = load_objects(root)
    objects.face("front").sources = [Source("pick", "scan", region=np.arange(extra[0]))]
    save_objects(root, objects)
    run_survey(root)
    original = load_active_survey(root)
    separate_face(root, "front", original, rectangle_contains((-200., 0., -200., 200.)),
                  expected_version=objects_version(root))

    objects = load_objects(root)
    append_scan_source(objects.face("front"), Source("pick", "scan", region=extra))
    save_objects(root, objects)
    effective = measured_faces(root, original.solution.identity, load_objects(root))[0][1]

    assert np.isin(extra, effective.picks()[0].region).all()


def test_same_acquisition_cannot_reclaim_points_moved_to_a_sibling(tmp_path):
    from cloudet.measure.find_faces import find_faces
    from survey_testbed import photogrammetry_search_project

    root = tmp_path
    photogrammetry_search_project(root)
    find_faces(root, cancelled=lambda: False, progress=lambda *_: None)
    run_survey(root)
    before = load_active_survey(root)
    edit = separate_face(root, "top", before, lambda uv: uv[:, 0] > 80,
                         expected_version=objects_version(root))
    objects = load_objects(root)
    original = objects.face("top")
    extra = objects.face(edit.face_to_select)
    assert len(original.photo) == 4 and not extra.photo
    measured = {face.id: face for _, face in measured_faces(root, before.solution.identity, objects)}

    for part in extra.sources:
        retained = measured["top"].picks(part.scan)[0].region
        assert not np.intersect1d(retained, part.region).size


def test_splitting_a_scoped_fit_keeps_the_points_outside_its_scope(fitted_project):
    root = fitted_project
    record = load_active_survey(root)
    fit = fit_in_region(root, "front", record, rectangle_contains((-200., 0., -200., 200.)),
                        expected_version=objects_version(root))
    run_survey(root)
    record = load_active_survey(root)
    scope = load_objects(root).face("front").decisions.scope[0].region
    assert len(scope) == 1229
    result = separate_face(root, "front", record, lambda uv: uv[:, 1] < 0,
                           expected_version=objects_version(root))
    assigned = load_objects(root)
    left = assigned.face("front").picks()[0].region
    right = assigned.face(result.face_to_select).picks()[0].region
    outside = np.setdiff1d(np.arange(2500), scope)
    assert np.isin(outside, left).all()
    assert np.intersect1d(left, right).size == 0

    undo_inspection(root, "front", fit.undo, expected_version=objects_version(root))

    effective = measured_faces(root, record.solution.identity, load_objects(root))
    rows = np.concatenate([face.picks()[0].region for _, face in effective])
    np.testing.assert_array_equal(np.sort(rows), np.arange(2500))


def test_undoing_a_scope_leaves_exclusions_added_by_a_later_split():
    from cloudet.data.object_faces import Source

    scoped = FaceDecisions(scope=(Source("pick", "scan", region=np.arange(4)),))
    undo = InspectionUndo(InspectionChange.FIT_SCOPE, FaceDecisions(), scoped)
    removed = Source("pick", "scan", region=np.arange(2))
    current = FaceDecisions(scope=scoped.scope, excluded_regions=((removed, FaceExclusion("Excluded Mark plane")),))

    restored = undo.restore(current)

    assert restored.scope is None
    np.testing.assert_array_equal(restored.excluded_regions[0][0].region, removed.region)


@pytest.fixture
def split_with_excluded_mark(tmp_path):
    picked_project(tmp_path)
    points = read_ply_xyz(tmp_path / "sample.ply")
    picked = np.arange(1900)
    mark_rows = np.arange(1000, 2500)
    plane = {"normal": [0., 0., 1.], "d": 0., "n_points": len(mark_rows),
             "inlier_local": np.arange(len(mark_rows))}
    save_plane(scan_dir(tmp_path, "scan"), 1, "Panel", points[mark_rows], mark_rows,
               None, None, fit_summary={"plane": plane})
    objects = load_objects(tmp_path)
    objects.face("front").sources = [Source("pick", "scan", region=picked), Source("mark", "scan", plane_id=1)]
    save_objects(tmp_path, objects)
    exclusion = exclude_mark(tmp_path, "front", ("scan", 1), expected_version=objects_version(tmp_path))
    run_survey(tmp_path)
    record = load_active_survey(tmp_path)

    result = separate_face(tmp_path, "front", record, lambda uv: uv[:, 1] < 0,
                           expected_version=objects_version(tmp_path))

    moved = load_objects(tmp_path).face(result.face_to_select).picks()[0].region
    return tmp_path, record.solution.identity, exclusion.undo, result.undo, moved


def fitted_vertices(root, solution, identity):
    faces = dict((face.id, face) for _, face in measured_faces(root, solution, load_objects(root)))
    with capture_reads() as files:
        return np.unique(np.concatenate([source_vertex_numbers(root, source, files)
                                         for source in faces[identity].sources]))


def test_splitting_keeps_an_excluded_mark_plane_out_of_the_fit(split_with_excluded_mark):
    root, solution, _, _, moved = split_with_excluded_mark

    np.testing.assert_array_equal(fitted_vertices(root, solution, "front"), np.setdiff1d(np.arange(1900), moved))


def test_undoing_a_mark_exclusion_keeps_only_the_unmoved_vertices(split_with_excluded_mark):
    root, solution, exclusion, _, moved = split_with_excluded_mark

    undo_inspection(root, "front", exclusion, expected_version=objects_version(root))

    np.testing.assert_array_equal(fitted_vertices(root, solution, "front"), np.setdiff1d(np.arange(2500), moved))


def test_undoing_a_split_restores_the_original_vertices(split_with_excluded_mark):
    root, solution, _, split, _ = split_with_excluded_mark

    undo_inspection(root, split.part, split, expected_version=objects_version(root))

    np.testing.assert_array_equal(fitted_vertices(root, solution, "front"), np.arange(1900))


def test_undoing_a_split_keeps_a_mark_exclusion_already_undone(split_with_excluded_mark):
    root, solution, exclusion, split, _ = split_with_excluded_mark
    undo_inspection(root, "front", exclusion, expected_version=objects_version(root))

    undo_inspection(root, split.part, split, expected_version=objects_version(root))

    np.testing.assert_array_equal(fitted_vertices(root, solution, "front"), np.arange(2500))


def test_undoing_a_split_keeps_a_part_with_new_vertices(split_with_excluded_mark):
    root, _, _, split, _ = split_with_excluded_mark
    objects = load_objects(root)
    part = objects.face(split.part)
    part.sources = [Source("pick", "scan", region=np.arange(2500))]
    save_objects(root, objects)

    with pytest.raises(ValueError, match="changed since the split"):
        undo_inspection(root, split.part, split, expected_version=objects_version(root))


def test_tilted_fit_selects_the_vertices_drawn_in_the_rectangle(fitted_project):
    from copy import deepcopy
    from dataclasses import replace

    from cloudet.measure.face_point_rows import select_point_rows
    from cloudet.measure.face_residuals import read_face_residuals

    root = fitted_project
    record = load_active_survey(root)
    body = deepcopy(record.body)
    normal = np.array([.2, 0., 1.])
    body["faces"]["front"]["plane"] = [*(normal / np.linalg.norm(normal)), 0.]
    tilted = replace(record, body=body)
    residuals = read_face_residuals(root, tilted, "front")
    points, = residuals.scan_points.values()
    axes = tilted.face("front").chart
    original_uv = (points.xyz - axes.origin) @ axes.axes
    selected_index = np.argmax(np.linalg.norm(points.uv - original_uv, axis=1))
    u, v = points.uv[selected_index]
    margin = 1e-5
    contains = rectangle_contains((u - margin, u + margin, v - margin, v + margin))

    selected = select_point_rows(root, tilted, load_objects(root).face("front"), contains)

    np.testing.assert_array_equal(selected.sources[0].region, [selected_index])
