"""Inspection flags use saved differences and manual choices use original vertices."""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from cloudet.core.plyio import read_ply_xyz
from cloudet.data.face_decisions import FaceDecisions, FaceExclusion
from cloudet.data.files import capture_reads, content_digest
from cloudet.data.layout import scan_dir
from cloudet.data.object_faces import Face, Source, SourceIdentity
from cloudet.data.object_storage import load_objects, objects_version, save_objects
from cloudet.data.rules import RuleValues
from cloudet.measure.face_inputs import measured_faces
from cloudet.measure.face_point_rows import rectangle_contains
from cloudet.measure.face_residuals import FaceResiduals, read_face_samples
from cloudet.measure.face_source_points import load_fit_points, source_vertex_numbers
from cloudet.measure.inspection import InspectionIssue, IssueKind, group_scan_issues, inspect_faces, residual_patches, scan_issues
from cloudet.measure.inspection_edits import (
    accept_face, change_inspection, exclude_mark, exclude_scan, fit_in_region, move_measured_face_points, separate_face,
)
from cloudet.measure.inspection_edits import InspectionChange, restore_inspection_choice
from cloudet.measure.inspection_planes import split_opening
from cloudet.measure import measure_survey as measurement
from cloudet.measure.measure_survey import measure_survey
from cloudet.measure.review_projection import read_face_plots
from cloudet.measure.review_sources import review_sources
from cloudet.measure.measure_records import RecordedSurvey, load_active_survey
from cloudet.measure.survey_solution import SurveySolution
from cloudet.measure.survey_workflow import run_survey
from tests.support.project_records import save_plane
from tests.support.survey_testbed import attach_coincident_mark, fixed_adjustment, picked_project


@pytest.mark.parametrize("difference,p,flagged", [(0.12, .01, True), (0.10, .01, False), (0.2, .05, False)])
def test_scan_offset_needs_both_thresholds(difference, p, flagged):
    """Scan offset requires both thresholds."""
    result = RecordedSurvey(SurveySolution("solution", None), {
        "faces": {"face": {"sources": [{"scan": "scan"}]}},
        "comparisons": {"face": [{"label": "scan", "position_p": p, "difference_mm": difference,
                                  "investigation": None}]},
    }, ())

    assert bool(scan_issues(result, "face", RuleValues())) is flagged


def test_repeated_offsets_flag_registration():
    """Repeated scan offsets form one registration issue."""
    issues = tuple(InspectionIssue(IssueKind.SCAN, (face,), "scan", .18, .01) for face in ("top", "left", "right"))

    issue, = group_scan_issues(issues, 3)

    assert issue.kind is IssueKind.REPEATED
    assert issue.faces == ("top", "left", "right")


def test_disconnected_bins_are_not_a_patch():
    """Disconnected bins do not make a patch."""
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


def test_same_vertices_enter_the_fit_once(fitted_project):
    project = fitted_project
    old = measure_survey(project).faces[0]
    attach_coincident_mark(project)
    fitted = measure_survey(project).faces[0]
    assert len(fitted.sources) == 1
    np.testing.assert_allclose(fitted.covariance["combined"], old.covariance["combined"], atol=1e-12)


def test_shared_fit_keeps_both_identities(fitted_project):
    project = fitted_project
    attach_coincident_mark(project)
    run_survey(project)

    fit, = review_sources(load_active_survey(project), "front")
    assert set(fit.members) == {SourceIdentity("mark", "scan", 1), SourceIdentity("pick", "scan")}


def test_review_projects_a_shared_fit_once(fitted_project):
    project = fitted_project
    attach_coincident_mark(project)
    run_survey(project)

    review = read_face_plots(project, load_active_survey(project), "front").review
    choice, = review.choices.values()
    assert all(review.key_for(member) == choice.key for member in choice.identities)


def test_inspect_compares_a_shared_fit(fitted_project):
    project = fitted_project
    attach_coincident_mark(project)
    run_survey(project)

    samples = read_face_samples(project, load_active_survey(project), "front")
    patch = SimpleNamespace(contains=lambda uv: uv[:, 0] > 0)
    opening = split_opening(patch, samples, samples.fitted.selection_frame)
    assert opening is not None and np.isfinite(opening.distance_mm)


def test_earlier_fits_keep_their_points(fitted_project, monkeypatch):
    project = fitted_project
    attach_coincident_mark(project)
    monkeypatch.setattr(measurement, "load_fit_points", partial(load_fit_points, combine=False))
    run_survey(project)

    samples = read_face_samples(project, load_active_survey(project), "front")
    assert sorted(map(len, samples.scans.values())) == [2500, 2500]


def test_partial_overlap_ignores_link_order(fitted_project):
    project = fitted_project
    objects = load_objects(project)
    face = objects.face("front")
    points = read_ply_xyz(project / "sample.ply")
    for identity, indices in enumerate((np.arange(len(points) - 3), np.arange(len(points))), 1):
        fit = {"plane": {"normal": [0., 0., 1.], "d": 0., "inlier_source": indices}}
        save_plane(scan_dir(project, "scan"), identity, str(identity), points[indices], indices, None, None, fit_summary=fit)
    face.sources = [Source("mark", "scan", 1), Source("mark", "scan", 2)]
    save_objects(project, objects)
    forward = measure_survey(project).faces[0]
    face.sources.reverse()
    save_objects(project, objects)
    reverse = measure_survey(project).faces[0]
    np.testing.assert_allclose(forward.value, reverse.value)
    np.testing.assert_allclose(forward.covariance["combined"], reverse.covariance["combined"])
    assert len(forward.sources) == 1 and "Mark plane p1" in forward.sources[0].label and "Mark plane p2" in forward.sources[0].label


def test_rectangle_scope_keeps_vertex_ids(fitted_project):
    """Fitting the rectangle saves a scope in original vertices."""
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


def test_undo_scope_restores_vertices(fitted_project):
    """Undo scope restores the previous vertices."""
    root = fitted_project
    record = load_active_survey(root)
    edit = fit_in_region(root, "front", record, rectangle_contains((-200., 0., -200., 200.)),
                         expected_version=objects_version(root))

    change_inspection(root, "front", lambda _: edit.previous, expected_version=objects_version(root))

    effective = measured_faces(root, record.solution.identity, load_objects(root))[0][1]
    np.testing.assert_array_equal(effective.picks()[0].region, np.arange(2500))


@pytest.fixture
def repeated_scope(fitted_project):
    root = fitted_project
    record = load_active_survey(root)
    first = fit_in_region(root, "front", record, rectangle_contains((-200., 0., -200., 200.)),
                          expected_version=objects_version(root))
    vertices = first.objects.face("front").decisions.scope[0].region
    run_survey(root)
    second = fit_in_region(root, "front", load_active_survey(root), lambda uv: uv[:, 1] > np.median(uv[:, 1]),
                           expected_version=objects_version(root))
    return root, vertices, second


def test_replaces_scope_on_the_same_scan(repeated_scope):
    root, first, _edit = repeated_scope

    scope = load_objects(root).face("front").decisions.scope[0].region

    assert 0 < len(scope) < len(first)


def test_replaced_scope_retains_vertices(repeated_scope):
    root, vertices, second = repeated_scope

    second.undo(root, expected_version=objects_version(root))

    scope = load_objects(root).face("front").decisions.scope[0].region
    np.testing.assert_array_equal(scope, vertices)


@pytest.fixture
def changed_scoped_mark(fitted_project):
    root = fitted_project
    objects = load_objects(root)
    front = objects.face("front")
    left, right = np.array_split(front.picks()[0].region, 2)
    points = read_ply_xyz(root / "sample.ply")
    directory = scan_dir(root, "scan")
    fit = {"plane": {"normal": [0., 0., 1.], "d": 0., "inlier_source": left}}
    record_path = save_plane(directory, 1, "Side", points[left], left, None, None, fit_summary=fit)
    digest = content_digest(record_path.read_bytes())
    front.sources = [Source("mark", "scan", plane_id=1, fingerprint=digest)]
    objects.unassigned.append(Face("other", "Other", sources=[Source("pick", "scan", region=right)]))
    save_objects(root, objects)
    record = run_survey(root)
    fit_in_region(root, "front", load_active_survey(root), lambda uv: uv[:, 0] < np.median(uv[:, 0]),
                  expected_version=objects_version(root))
    save_plane(directory, 1, "Renamed side", points[left], left, None, None, fit_summary=fit)
    return root, record.measurement.faces[1]


def test_scope_reports_changed_mark(changed_scoped_mark):
    root, _ = changed_scoped_mark
    affected = measure_survey(root).faces[0]

    assert affected.value is None
    assert any("Mark plane changed after assignment" in warning for warning in affected.warnings)


def test_scope_failure_keeps_other_fit(changed_scoped_mark):
    root, before = changed_scoped_mark
    unaffected = measure_survey(root).faces[1]

    assert before.value is not None
    np.testing.assert_array_equal(unaffected.value, before.value)


def test_exclusion_records_scan_difference(fitted_project):
    """Excluding a scan records the observed difference."""
    root = fitted_project
    reason = FaceExclusion("scan off", .21, .004)

    exclude_scan(root, "front", "scan", reason, expected_version=objects_version(root))

    objects = load_objects(root)
    assert objects.face("front").decisions.excluded_scans == {"scan": reason}
    assert not measured_faces(root, "scan-scan", objects)[0][1].sources


def test_separate_faces_share_no_vertices(fitted_project):
    """Separating a face does not keep shared vertices."""
    root = fitted_project
    record = load_active_survey(root)
    edit = separate_face(root, "front", record, rectangle_contains((-200., 0., -200., 200.)),
                         expected_version=objects_version(root))

    objects = load_objects(root)
    sibling = objects.face(edit.face_to_select)
    old, new = (face.picks()[0].region for _, face in measured_faces(root, record.solution.identity, objects))
    assert sibling.decisions.split_from == "front"
    assert not objects.edits
    assert not np.intersect1d(old, new).size
    np.testing.assert_array_equal(np.union1d(old, new), np.arange(2500))


def test_approval_is_adjustment_specific(fitted_project):
    """Approval applies only to its saved adjustment."""
    root = fitted_project
    record = load_active_survey(root)
    accept_face(root, "front", record, expected_version=objects_version(root))
    current = load_active_survey(root)
    assert inspect_faces(root, current, RuleValues(), cancelled=lambda: False).approved == {"front"}

    fixed_adjustment(root, "other")
    run_survey(root)

    current = load_active_survey(root)
    assert not inspect_faces(root, current, RuleValues(), cancelled=lambda: False).approved


@pytest.mark.parametrize("with_mark", [False, True], ids=["pick", "pick-with-mark"])
def test_move_keeps_scan_measurements(fitted_project, with_mark):
    """Moving the measured points keeps the original scan rows."""
    root = fitted_project
    if with_mark:
        attach_coincident_mark(root)
    objects = load_objects(root)
    objects.add_face(Face("other", "Other"))
    save_objects(root, objects)
    run_survey(root)
    record = load_active_survey(root)

    move_measured_face_points(root, "front", "other", record, expected_version=objects_version(root))

    faces = {face.id: face for _, face in measured_faces(root, record.solution.identity, load_objects(root))}
    assert not faces["front"].sources
    np.testing.assert_array_equal(faces["other"].picks()[0].region, np.arange(2500))


def test_pick_adds_vertices_after_split(fitted_project):
    """Pick after a split adds vertices to the fit."""
    from cloudet.data.object_faces import Source, SourceIdentity
    from cloudet.data.object_storage import save_objects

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
    objects.face("front").append_scan_source(Source("pick", "scan", region=extra))
    save_objects(root, objects)
    effective = measured_faces(root, original.solution.identity, load_objects(root))[0][1]

    assert np.isin(extra, effective.picks()[0].region).all()


def test_acquisition_respects_moved_points(tmp_path):
    """Same acquisition cannot reclaim points moved to a sibling."""
    from cloudet.measure.find_faces import find_faces
    from tests.support.survey_testbed import photogrammetry_search_project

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


def test_split_keeps_outside_scope(fitted_project):
    """Splitting a scoped fit keeps the points outside its scope."""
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

    fit.undo(root, expected_version=objects_version(root))

    effective = measured_faces(root, record.solution.identity, load_objects(root))
    rows = np.concatenate([face.picks()[0].region for _, face in effective])
    np.testing.assert_array_equal(np.sort(rows), np.arange(2500))


def test_undo_scope_keeps_later_exclusions():
    """Undoing a scope leaves exclusions added by a later split."""
    from cloudet.data.object_faces import Source, SourceIdentity

    scoped = FaceDecisions(scope=(Source("pick", "scan", region=np.arange(4)),))
    removed = Source("pick", "scan", region=np.arange(2))
    current = FaceDecisions(scope=scoped.scope, excluded_regions=((removed, FaceExclusion("Excluded Mark plane")),))

    restored = restore_inspection_choice(current, InspectionChange.FIT_SCOPE, FaceDecisions(), scoped)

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
    return tmp_path, record.solution.identity, exclusion.undo, result, moved


def fitted_vertices(root, solution, identity):
    faces = dict((face.id, face) for _, face in measured_faces(root, solution, load_objects(root)))
    with capture_reads() as files:
        return np.unique(np.concatenate([source_vertex_numbers(root, source, files)
                                         for source in faces[identity].sources]))


def test_split_keeps_mark_plane_excluded(split_with_excluded_mark):
    """Splitting keeps an excluded mark plane out of the fit."""
    root, solution, _, _, moved = split_with_excluded_mark

    np.testing.assert_array_equal(fitted_vertices(root, solution, "front"), np.setdiff1d(np.arange(1900), moved))


def test_undo_exclusion_keeps_unmoved_points(split_with_excluded_mark):
    """Undoing a mark exclusion keeps only the unmoved vertices."""
    root, solution, exclusion, _, moved = split_with_excluded_mark

    exclusion(root, expected_version=objects_version(root))

    np.testing.assert_array_equal(fitted_vertices(root, solution, "front"), np.setdiff1d(np.arange(2500), moved))


def test_undo_split_restores_vertices(split_with_excluded_mark):
    """Undoing a split restores the original vertices."""
    root, solution, _, split, _ = split_with_excluded_mark

    split.undo(root, expected_version=objects_version(root))

    np.testing.assert_array_equal(fitted_vertices(root, solution, "front"), np.arange(1900))


def test_undo_split_keeps_restored_mark(split_with_excluded_mark):
    """Undoing a split keeps a mark exclusion already undone."""
    root, solution, exclusion, split, _ = split_with_excluded_mark
    exclusion(root, expected_version=objects_version(root))

    split.undo(root, expected_version=objects_version(root))

    np.testing.assert_array_equal(fitted_vertices(root, solution, "front"), np.arange(2500))


def test_undo_split_keeps_added_vertices(split_with_excluded_mark):
    """Undoing a split keeps a part with new vertices."""
    root, _, _, split, _ = split_with_excluded_mark
    objects = load_objects(root)
    part = objects.face(split.face_to_select)
    part.sources = [Source("pick", "scan", region=np.arange(2500))]
    save_objects(root, objects)

    with pytest.raises(ValueError, match="changed since the split"):
        split.undo(root, expected_version=objects_version(root))


def test_rectangle_fits_tilted_plane(fitted_project):
    """Tilted fit selects the vertices drawn in the rectangle."""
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
