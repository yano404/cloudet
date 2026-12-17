"""Acquire a connected region without changing the operator's object file."""

from dataclasses import replace
from os import utime
from shutil import copytree
from types import SimpleNamespace

import numpy as np
import pytest

from cloudet.core.plyio import read_ply_xyz, write_ply_xyz
from cloudet.data import block_cache
from cloudet.data.face_acquisition import (
    face_acquisition_path,
    load_face_acquisition,
    save_face_acquisition,
)
from cloudet.data.files import json_digest
from cloudet.data.formats import TRANSFORMS, store_payload
from cloudet.data.layout import scan_dir
from cloudet.data.mark_assignment import MarkPlane, mark_links
from cloudet.data.markers import MarkerSet, Observation, save_markers
from cloudet.data.object_faces import Face, Source
from cloudet.data.object_storage import load_objects, objects_path, save_objects
from cloudet.data.operations.find_history import find_result_key, timeline_find_key
from cloudet.data.operations.operation_history import (
    FIND_ACTION, OPERATION_HISTORY, PROJECT_SEED, operation_history_path, read_operation_history,
)
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity, save_matches
from cloudet.data.photogrammetry import (
    PhotoPoint,
    PhotoSet,
    load_photogrammetry,
    save_photogrammetry,
)
from cloudet.data.registration_files import covariance_path, load_registration, transforms_path
from cloudet.data.records import InvalidRecord, write_record
from cloudet.data.scans import Scan, load_scans, save_scans
from cloudet.data.settings import load_settings, save_settings
from cloudet.data.solutions import record_solution, save_solution
from cloudet.data.survey import point_inputs
from cloudet.data.survey.point_inputs import placed_point_inputs
from cloudet.measure.face_guides import read_face_guides
from cloudet.measure.face_inputs import measured_faces
from cloudet.measure.find_faces import find_faces, revise_find
from cloudet.measure.history.changes import TimelineCommand, change_measure_action
from cloudet.measure.history.inspection_edit import require_timeline_point_versions
from cloudet.measure.history.placements import timeline_clouds_recorded
from cloudet.measure.history.retarget import prepare_retargeted_find
from cloudet.measure.history.rows import measure_timeline, preview_measure_action
from cloudet.measure.measure_records import load_active_survey
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.measure.survey_workflow import refit_switched_survey, run_survey
from cloudet.register.results import use_in_measure
from cloudet.surfaces import coarse_face_search
from cloudet.surfaces.mark_guides import MarkGuideChange

from tests.support.project_records import save_plane
from tests.support.survey_testbed import photogrammetry_search_project


def find(root, *, cancelled=lambda: False):
    return find_faces(root, cancelled=cancelled, progress=lambda *_: None)


@pytest.mark.parametrize("patch_shape", [None, (23, 23), (48, 59)])
def test_keeps_vertex_ids_in_both_scans(tmp_path, monkeypatch, patch_shape):
    """Keeps original vertex numbers in both scans."""
    project = tmp_path
    photogrammetry_search_project(project)
    if patch_shape is not None:
        monkeypatch.setattr(coarse_face_search, "MAX_SAMPLE_POINTS", 60)
        across, along = np.meshgrid(*(np.arange(length) - (length - 1) / 2 for length in patch_shape))
        patch = np.c_[across.ravel(), along.ravel(), np.zeros(across.size)]
        rows, columns = np.meshgrid(np.arange(122), np.arange(98))
        distant = np.c_[rows.ravel() + 2050., columns.ravel(), np.zeros(rows.size)]
        corners = ((-6., -6., .28), (6., -6., .28), (6., 6., .28), (-6., 6., .28))
        save_photogrammetry(project, PhotoSet([PhotoPoint(f"P{number}", point)
                                              for number, point in enumerate(corners, start=1)]))
        for scan in ("first", "second"):
            write_ply_xyz(project / f"{scan}.ply", np.vstack((patch, distant)))

    find(project)

    saved = load_face_acquisition(project, "placed").faces["top"]
    assert saved.scans == ("first", "second")
    if patch_shape is not None:
        assert all(np.array_equal(source.region, np.arange(len(patch))) for source in saved.sources)
    else:
        assert all(len(source.region) >= 500 and source.region.max() < 201 ** 2 for source in saved.sources)


def test_automatic_find_keeps_original_vertices_far_from_the_origin(tmp_path):
    photogrammetry_search_project(tmp_path)
    across, along = np.meshgrid(np.arange(-11., 12.), np.arange(-11., 12.))
    patch = np.c_[across.ravel(), along.ravel(), np.zeros(across.size)]
    corners = ((-6., -6., .28), (6., -6., .28), (6., 6., .28), (-6., 6., .28))
    save_photogrammetry(tmp_path, PhotoSet([PhotoPoint(f"P{number}", point)
                                          for number, point in enumerate(corners, start=1)]))
    shift = [83886080., -83886080., 83886080.]
    registration = load_registration(tmp_path)
    for scan in ("first", "second"):
        write_ply_xyz(tmp_path / f"{scan}.ply", patch[::-1] if scan == "first" else patch)
        pose = np.eye(4)
        pose[:3, 3] = shift
        registration["transforms"][scan] = pose.tolist()
    registration["photogrammetry"]["similarity"]["translation"] = shift
    store_payload(transforms_path(tmp_path), TRANSFORMS, registration, root=tmp_path)

    find(tmp_path)

    saved = load_face_acquisition(tmp_path, "placed").faces["top"]
    assert saved.scans == ("first", "second")
    assert all(np.array_equal(source.region, np.arange(len(patch))) for source in saved.sources)


@pytest.fixture
def sparse_face_project(tmp_path):
    photogrammetry_search_project(tmp_path)
    rows, columns = np.meshgrid(np.arange(10), np.arange(6))
    sparse_cloud = np.c_[500 + rows.ravel(), columns.ravel(), np.zeros(rows.size)]
    write_ply_xyz(tmp_path / "sparse.ply", sparse_cloud)
    scans = load_scans(tmp_path)
    scans.scans.append(Scan("sparse", "sparse.ply", fixed=True))
    save_scans(tmp_path, scans)
    registration = load_registration(tmp_path)
    registration["transforms"]["sparse"] = np.eye(4).tolist()
    registration["scans"]["sparse"] = {"fixed": True}
    store_payload(transforms_path(tmp_path), TRANSFORMS, registration, root=tmp_path)
    photos = load_photogrammetry(tmp_path)
    corners = ((499., -1., .28), (510., -1., .28), (510., 6., .28), (499., 6., .28))
    sparse_photo = [PhotoPoint(f"S{index}", corner) for index, corner in enumerate(corners)]
    save_photogrammetry(tmp_path, PhotoSet([*photos.points, *sparse_photo]))
    objects = load_objects(tmp_path)
    objects.objects[0].faces.insert(0, Face("sparse", "Sparse", photo=tuple(point.name for point in sparse_photo)))
    save_objects(tmp_path, objects)
    return tmp_path


def test_sparse_face_keeps_its_reason(sparse_face_project):
    result = find(sparse_face_project)

    assert "60 points near the pick, fewer than 200" in result.faces["sparse"].reason


@pytest.mark.parametrize("point_file_present", [True, False])
def test_find_continues_to_the_next_face(sparse_face_project, point_file_present):
    if not point_file_present:
        (sparse_face_project / "sparse.ply").unlink()
    result = find(sparse_face_project)

    assert result.faces["top"].scans == ("first", "second")
    assert not result.faces["top"].reason


def test_switch_measures_the_remaining_faces(sparse_face_project):
    root = sparse_face_project
    find(root)
    name = "s0002"
    registration = load_registration(root)
    registration["adjustment_id"] = "switched"
    registration["transforms"]["second"][1][3] = 0.1
    target = transforms_path(root, name)
    store_payload(target, TRANSFORMS, registration, root=root)
    with np.load(covariance_path(root), allow_pickle=False) as archive:
        np.savez(covariance_path(root, name), **{**dict(archive), "adjustment_id": "switched"})
    save_solution(root, record_solution(name, {}, adjustment_id="switched", transforms=target.name))
    use_in_measure(root, name)

    state = refit_switched_survey(root, "switched", "placed")

    assert not state.refit_block and state.record.is_current
    assert state.record.face("top").plane is not None
    assert state.record.face("sparse").plane is None


@pytest.fixture
def search_project(tmp_path):
    photogrammetry_search_project(tmp_path)
    return tmp_path


@pytest.fixture
def changed_cloud(search_project):
    root = search_project
    before = find(root)
    far = read_ply_xyz(root / "first.ply") + (7000., 0., 0.)
    write_ply_xyz(root / "far.ply", far)
    scans = load_scans(root)
    scans.scans[0] = replace(scans.scans[0], cloud="far.ply")
    save_scans(root, scans)
    return root, before


def test_reuse_checks_referenced_cloud(changed_cloud):
    root, previous = changed_cloud
    reused = find_faces(root, cancelled=lambda: False, progress=lambda *_: None, reuse=True)
    direct = find(root)

    assert reused.result_key != previous.result_key
    assert reused.faces["top"].scans == direct.faces["top"].scans == ("second",)
    np.testing.assert_array_equal(reused.faces["top"].sources[0].region, direct.faces["top"].sources[0].region)


def test_changed_cloud_marks_result_stale(changed_cloud):
    root, _ = changed_cloud
    result = read_face_guides(root).acquired.faces["top"]

    assert result.stale
    assert result.reason == "source clouds could not be verified against this Find"
    assert not measured_faces(root, "placed", load_objects(root))[0][1].sources


def test_versionless_sources_warn_before_fit(search_project):
    latest = find(search_project)
    save_face_acquisition(search_project, replace(latest, result_key=None, scan_input_version=None))
    result = run_survey(search_project)

    warning = "Find again to use the scan sources (source cloud versions were not recorded)."
    assert warning in result.measurement.faces[0].warnings and any(warning in message for message in result.assembly.warnings)


def test_refuses_results_for_replaced_points(search_project):
    find(search_project)
    record = face_acquisition_path(search_project, "placed")
    before = record.read_bytes()

    def replace_points(done, total):
        if done == total:
            cloud = search_project / "first.ply"
            write_ply_xyz(cloud, read_ply_xyz(cloud) + (7000., 0., 0.))

    with pytest.raises(InvalidMeasurement, match="scan points changed during Find"):
        find_faces(search_project, cancelled=lambda: False, progress=replace_points)

    assert record.read_bytes() == before


def test_saved_values_notice_cloud_change(search_project):
    root = search_project
    find(root)
    result = run_survey(root)
    before = result.saved.read_bytes()
    assert load_active_survey(root).is_current

    cloud = root / "first.ply"
    write_ply_xyz(cloud, read_ply_xyz(cloud) + (7000., 0., 0.))

    assert load_active_survey(root).outdated_inputs == ("scan point files changed",)
    assert result.saved.read_bytes() == before


def test_reacquiring_keeps_manual_points(search_project):
    objects = load_objects(search_project)
    manual = Source("pick", "first", region=np.arange(3))
    objects.face("top").sources.append(manual)
    save_objects(search_project, objects)
    index = objects_path(search_project)
    before = index.read_bytes()

    find(search_project)

    assert index.read_bytes() == before
    _, face = measured_faces(search_project, "placed", load_objects(search_project))[0]
    assert np.isin(manual.region, face.picks("first")[0].region).all()


@pytest.mark.parametrize("during_blocks", [False, True])
def test_cancel_keeps_previous_acquisition(search_project, monkeypatch, during_blocks):
    """Cancellation keeps the previous acquisition."""
    find(search_project)
    path = face_acquisition_path(search_project, "placed")
    before = path.read_bytes()
    stopped = not during_blocks
    if during_blocks:
        (block_cache.blocks_dir(search_project, "first") / block_cache.HEADER).unlink()

        def interrupt_build(*args, **kwargs):
            nonlocal stopped
            stopped = True
            return None

        monkeypatch.setattr(block_cache, "build_blocks", interrupt_build)

    assert find(search_project, cancelled=lambda: stopped) is None
    assert stopped
    assert path.read_bytes() == before


def test_ambiguous_stickers_stay_unassigned(tmp_path):
    """Marks with stickers on two faces are unassigned."""
    photogrammetry_search_project(tmp_path)
    objects = load_objects(tmp_path)
    face = objects.face("top")
    face.photo = face.photo[:3]
    objects.add_face(Face("side", "Side", photo=("P4",)), "fixture")
    mark = MarkPlane("first", 4, "p4", photo=("P1", "P4"))

    linked, notices = mark_links(objects, (mark,))

    assert not linked
    assert notices == ("first › p4 has paired stickers on 2 faces.",)


def test_mark_link_uses_sticker_matches(tmp_path):
    photogrammetry_search_project(tmp_path)
    objects = load_objects(tmp_path)
    mark = MarkPlane("first", 4, "p4", photo=("P1", "P2"))

    linked, _ = mark_links(objects, (mark, replace(mark, plane_id=5, photo=())))

    assert linked == {"top": [mark]}


def test_moving_photo_points_invalidates_fit(tmp_path):
    """Reassigning photo points refuses the old automatic regions."""
    photogrammetry_search_project(tmp_path)
    objects = load_objects(tmp_path)
    face = objects.face("top")
    face.sources.append(Source("pick", "first", region=np.arange(3)))
    save_objects(tmp_path, objects)
    photos = load_photogrammetry(tmp_path)
    other = tuple(PhotoPoint(f"Other {point.name}", tuple(np.asarray(point.xyz) + (0, 0, 20)))
                  for point in photos.points)
    save_photogrammetry(tmp_path, PhotoSet([*photos.points, *other]))
    assert find(tmp_path).faces["top"].scans == ("first", "second")

    face.photo = tuple(point.name for point in other)
    save_objects(tmp_path, objects)

    _, current = measured_faces(tmp_path, "placed", load_objects(tmp_path))[0]
    source, = current.sources
    np.testing.assert_array_equal(source.region, np.arange(3))
    notice = read_face_guides(tmp_path).acquired.faces["top"]
    assert notice.stale and not notice.sources
    saved = load_face_acquisition(tmp_path, "placed").faces["top"]
    assert saved.inputs["photo_points"]["P1"] == [-45., -45., .28]


def test_rename_keeps_acquired_regions(tmp_path):
    """Renaming a face keeps its automatic regions."""
    photogrammetry_search_project(tmp_path)
    find(tmp_path)
    objects = load_objects(tmp_path)
    objects.face("top").name = "Renamed"
    save_objects(tmp_path, objects)

    _, current = measured_faces(tmp_path, "placed", load_objects(tmp_path))[0]
    assert tuple(source.scan for source in current.sources) == ("first", "second")


@pytest.fixture
def released_vertices(tmp_path):
    project = tmp_path
    photogrammetry_search_project(project)
    objects = load_objects(project)
    points = read_ply_xyz(project / "first.ply")
    other = objects.add_face(Face("other", "Other", sources=[
        Source("pick", "first", region=np.arange(len(points))),
    ]))
    save_objects(project, objects)
    original = find(project)
    assert original.faces["top"].scans == ("second",)
    other.sources.clear()
    save_objects(project, objects)
    return project


def test_released_vertices_mark_result_stale(released_vertices):
    """A result computed while points were held is marked for another search."""
    guides = read_face_guides(released_vertices)
    assert guides.acquired.faces["top"].stale


def test_reuse_returns_released_vertices(released_vertices, monkeypatch):
    """A fresh search can claim points released by a different face."""
    monkeypatch.setattr(coarse_face_search.CoarseFaceSearch, "refine_surface",
                        lambda *_: pytest.fail("the search inputs for this face did not change"))
    current = find_faces(released_vertices, cancelled=lambda: False, progress=lambda *_: None, reuse=True)
    assert current.faces["top"].scans == ("first", "second")


@pytest.fixture
def manually_claimed_mark(search_project):
    root = search_project
    points = read_ply_xyz(root / "first.ply")
    rows = np.arange(len(points))
    fit = {"plane": {"normal": [0., 0., 1.], "d": 0., "n_points": len(points), "inlier_local": rows}}
    save_plane(scan_dir(root, "first"), 7, "Marked", points, rows, None, None, fit_summary=fit)
    objects = load_objects(root)
    objects.add_face(Face("other", "Other"), "fixture")
    save_objects(root, objects)
    assert find(root).faces["top"].scans == ("first", "second")
    guide, = (entry for entry in read_face_guides(root).marks if entry.key == ("first", 7))
    MarkGuideChange(guide, "other", True).save(root, load_objects(root).saved_version)
    return root, guide


def test_manual_mark_invalidates_old_region(manually_claimed_mark):
    root, _ = manually_claimed_mark
    old = read_face_guides(root).acquired.faces["top"]
    assert old.stale and old.reason == "Mark plane assignments changed since Find"

    measured = {face.id: face for _, face in measured_faces(root, "placed", load_objects(root))}
    assert not measured["top"].picks("first")
    assert [source.mark_key for source in measured["other"].sources] == [("first", 7)]


def test_unlink_reuses_candidate_points(manually_claimed_mark):
    root, guide = manually_claimed_mark
    assigned = find_faces(root, cancelled=lambda: False, progress=lambda *_: None, reuse=True)
    assert assigned.faces["top"].scans == ("second",)

    MarkGuideChange(guide, "other", False).save(root, load_objects(root).saved_version)
    released = find_faces(root, cancelled=lambda: False, progress=lambda *_: None, reuse=True)

    assert released.faces["top"].scans == ("first", "second")


def test_records_completed_search(tmp_path):
    project = tmp_path
    photogrammetry_search_project(project)

    find(project)

    seed, operation = read_operation_history(project).operations
    assert (seed.kind, operation.kind, operation.targets) == (PROJECT_SEED, "measure.find", ("top",))


def test_find_conflict_is_refused_before_historical_use_or_retargeting(tmp_path, monkeypatch):
    project = tmp_path
    photogrammetry_search_project(project)
    acquisition = find(project)
    history = read_operation_history(project)
    original = history.operations[-1]
    assert acquisition.result_key == find_result_key(original)
    path = operation_history_path(project)
    active_path = face_acquisition_path(project, acquisition.solution)
    before = path.read_bytes(), active_path.read_bytes()
    receipt, = placed_point_inputs(project)["survey_inputs"]
    conflicting = replace(original, values={**original.values, "survey_inputs": [
        receipt, {**receipt, "placed_scans": list(reversed(receipt["placed_scans"]))},
    ]})
    invalid_history = history.replacing(original.identity, conflicting)

    def unexpected_hash(*args, **kwargs):
        pytest.fail("checking recorded Find fields read the point cloud")

    monkeypatch.setattr(point_inputs, "prepare_cloud_identity", unexpected_hash)
    read, rows = measure_timeline(project)
    assert read.history_version == history.history_version
    assert not rows[-1].geometry_unavailable and find_result_key(rows[-1].operation) == acquisition.result_key
    with pytest.raises(InvalidRecord, match="conflicting records"):
        revise_find(project, conflicting, load_objects(project), ("top",),
                    evidence_key=acquisition.result_key, cancelled=lambda: False)
    with pytest.raises(InvalidRecord, match="conflicting records"):
        prepare_retargeted_find(project, invalid_history, conflicting, ("top",), cancelled=lambda: False)
    with pytest.raises(InvalidRecord, match="conflicting records"):
        change_measure_action(project, history.history_version, original.identity, TimelineCommand.EDIT, {
            "targets": original.targets, "values": conflicting.values,
        })
    assert before == (path.read_bytes(), active_path.read_bytes())

    write_record(path, OPERATION_HISTORY, invalid_history.record_values(), root=project)
    bad_bytes = path.read_bytes()
    with pytest.raises(InvalidRecord, match="conflicting records"):
        preview_measure_action(project, invalid_history.history_version, original.identity)
    assert (path.read_bytes(), active_path.read_bytes()) == (bad_bytes, before[1])


def test_timeline_does_not_borrow_a_receipt_for_an_unrecorded_find(tmp_path):
    project = tmp_path
    photogrammetry_search_project(project)
    acquisition = find(project)
    history = read_operation_history(project)
    original = history.operations[-1]
    receipt, = placed_point_inputs(project)["survey_inputs"]
    unrecorded = record_operation(FIND_ACTION, targets=original.targets, values={
        key: value for key, value in original.values.items() if key not in ("scans", "scan_inputs")
    })
    generic = record_operation("catalogue.rename_face", values={
        "adjustment": acquisition.solution, "survey_inputs": [receipt],
    })
    reordered = replace(original, values={**original.values, "scans": list(reversed(original.values["scans"]))})
    with pytest.raises(ValueError, match="scan point files changed"):
        timeline_clouds_recorded(project, history.replacing(original.identity, reordered), acquisition.solution)
    other = replace(unrecorded, identity="find-in-another-adjustment", values={**unrecorded.values, "adjustment": "other"})
    with_other = history.appending((other, generic))
    assert timeline_clouds_recorded(project, with_other, acquisition.solution)
    before = history.appending((generic, unrecorded))
    after = history.appending((unrecorded, generic))
    for changed in (before, after):
        assert timeline_find_key(changed, acquisition.solution) == find_result_key(unrecorded)
        with pytest.raises(InvalidRecord, match="does not record the source scans"):
            timeline_clouds_recorded(project, changed, acquisition.solution)
        undone = changed.replacing(unrecorded.identity, replace(unrecorded, suppressed=True))
        assert timeline_clouds_recorded(project, undone, acquisition.solution)
    assert timeline_clouds_recorded(project, after.timeline_prefix(unrecorded.identity, include_selected=False), acquisition.solution)
    with pytest.raises(InvalidRecord, match="does not record the source scans"):
        require_timeline_point_versions(SimpleNamespace(root=project, history=after, action=generic))

    path = operation_history_path(project)
    active_path = face_acquisition_path(project, acquisition.solution)
    active_before = active_path.read_bytes()
    # Keep only the unrecorded acquisition change in the displayed legacy prefix.
    legacy = history.appending((unrecorded,))
    write_record(path, OPERATION_HISTORY, legacy.record_values(), root=project)
    old_bytes = path.read_bytes()
    with pytest.raises(InvalidRecord, match="does not record the source scans"):
        measure_timeline(project)
    with pytest.raises(InvalidRecord, match="does not record the source scans"):
        preview_measure_action(project, legacy.history_version, unrecorded.identity)
    assert (path.read_bytes(), active_path.read_bytes()) == (old_bytes, active_before)

    cloud = project / "second.ply"
    write_ply_xyz(cloud, read_ply_xyz(cloud)[:-1])
    updated_receipt, = placed_point_inputs(project)["survey_inputs"]
    updated = replace(generic, values={**generic.values, "survey_inputs": [updated_receipt]})
    with pytest.raises(ValueError, match="scan point files changed"):
        timeline_clouds_recorded(project, history.appending((updated,)), acquisition.solution)


def test_find_with_no_placed_scan_records_the_empty_content_version(tmp_path, monkeypatch):
    project = tmp_path
    photogrammetry_search_project(project)
    scans = load_scans(project)
    save_scans(project, replace(scans, scans=[replace(scan, enabled=False) for scan in scans.scans]))

    def unexpected_hash(*args, **kwargs):
        pytest.fail("an empty source receipt does not read any point cloud")

    monkeypatch.setattr(point_inputs, "prepare_cloud_identity", unexpected_hash)
    acquisition = find(project)
    history = read_operation_history(project)
    original = history.operations[-1]
    assert original.values["scans"] == [] and original.values["scan_inputs"] == json_digest([])
    assert timeline_clouds_recorded(project, history, acquisition.solution)
    assert not acquisition.faces["top"].scans
    revised = revise_find(project, original, load_objects(project), ("top",),
                          evidence_key=acquisition.result_key, cancelled=lambda: False)
    assert revised.acquisition.result_key == acquisition.result_key and not revised.acquisition.faces["top"].scans
    wrong_hash = "a" * 64
    forged = replace(original, values={**original.values, "scan_inputs": wrong_hash})
    assert wrong_hash != original.values["scan_inputs"]
    forged_history = history.replacing(original.identity, forged)
    with pytest.raises(ValueError, match="scan point files changed"):
        timeline_clouds_recorded(project, forged_history, acquisition.solution)
    with pytest.raises(InvalidMeasurement, match="source clouds changed"):
        revise_find(project, forged, load_objects(project), ("top",),
                    evidence_key=acquisition.result_key, cancelled=lambda: False)


def test_reuses_retained_region(tmp_path, monkeypatch):
    project = tmp_path
    photogrammetry_search_project(project)
    original = find(project)
    path = face_acquisition_path(project, "placed")
    path.unlink()
    monkeypatch.setattr(coarse_face_search.CoarseFaceSearch, "refine_surface",
                        lambda *_: pytest.fail("a retained search should not extract points"))

    reused = find_faces(project, cancelled=lambda: False, progress=lambda *_: None, reuse=True)

    assert reused.result_key == original.result_key
    assert load_face_acquisition(project, "placed").faces["top"].scans == ("first", "second")


def test_search_rules_version_cached_fit(tmp_path):
    """Changing a search rule invalidates the cached fit."""

    photogrammetry_search_project(tmp_path)
    find(tmp_path)
    run_survey(tmp_path)
    assert load_active_survey(tmp_path).is_current
    settings = load_settings(tmp_path)

    save_settings(tmp_path, replace(settings, rules=replace(settings.rules, pick_same_face_mm=4.)))

    assert load_active_survey(tmp_path).outdated_inputs == ("settings.json",)


def test_mark_refit_expires_only_its_face(tmp_path):
    """Refitting a paired mark plane invalidates only its face."""

    photogrammetry_search_project(tmp_path)
    objects = load_objects(tmp_path)
    objects.add_face(Face("other", "Other"))
    save_objects(tmp_path, objects)
    centre = (-45., -45., 0.)
    sticker = Observation("first", "S1", (-45., -45., .28), kind="sticker", face_xyz=centre,
                          normal=(0., 0., 1.), offset_mm=.28, plane_id=7, circle_index=0)
    save_markers(tmp_path, MarkerSet([sticker]))
    save_matches(tmp_path, MatchResult(Similarity(np.eye(3), np.zeros(3)), [MatchPair("P1", "S1")], 2.))
    points = read_ply_xyz(tmp_path / "first.ply")
    indices = np.arange(len(points))

    def store_fit(distance):
        fit = {"normal": [0., 0., 1.], "d": distance, "n_points": len(points), "inlier_local": indices}
        circle = {"circle_index": 0, "center": centre, "normal": [0., 0., 1.], "diameter_mm": 12.}
        save_plane(scan_dir(tmp_path, "first"), 7, "Upper", points, indices, None, None,
                   fit_summary={"plane": fit, "circles": [circle]})

    store_fit(0.)
    previous = find(tmp_path)
    original = next(source for source in previous.faces["top"].sources if source.mark_key == ("first", 7))
    store_fit(.2)

    displayed = read_face_guides(tmp_path).acquired
    assert displayed.faces["top"].stale
    assert not displayed.faces["other"].stale
    reacquired = find_faces(tmp_path, cancelled=lambda: False, progress=lambda *_: None, reuse=True)
    current = next(source for source in reacquired.faces["top"].sources if source.mark_key == ("first", 7))
    assert current.fingerprint != original.fingerprint


def test_preview_includes_acquired_extent(tmp_path):
    """Preview covers acquired points outside photo extent."""
    photogrammetry_search_project(tmp_path)
    outlines = {}
    find_faces(tmp_path, cancelled=lambda: False, progress=lambda *_: None,
               found=lambda _, _face, regions: outlines.update(regions))

    assert outlines.keys() == {"first", "second"}
    assert all(np.ptp(points[:, 0]) > 90 for points in outlines.values())


def test_copy_keeps_acquired_vertices(search_project):
    original = find(search_project)
    destination = search_project.with_name(f"{search_project.name}-copy")
    copytree(search_project, destination)

    acquired = read_face_guides(destination).acquired
    assert acquired.result_key == original.result_key
    assert acquired.faces["top"].scans == ("first", "second")


def test_rename_keeps_saved_measurement(search_project):
    find(search_project)
    run_survey(search_project)
    destination = search_project.with_name(f"{search_project.name}-moved")
    search_project.rename(destination)

    assert load_active_survey(destination).is_current
    assert read_face_guides(destination).acquired.faces["top"].scans == ("first", "second")


def test_restored_mtime_does_not_keep_points(search_project):
    find(search_project)
    cloud = search_project / "first.ply"
    original = cloud.stat()
    substitute = search_project / "substitute.ply"
    write_ply_xyz(substitute, read_ply_xyz(cloud) + (7000.0, 0.0, 0.0))
    utime(substitute, ns=(original.st_atime_ns, original.st_mtime_ns))
    substitute.replace(cloud)

    assert (cloud.stat().st_size, cloud.stat().st_mtime_ns) == (original.st_size, original.st_mtime_ns)
    assert find(search_project).faces["top"].scans == ("second",)
