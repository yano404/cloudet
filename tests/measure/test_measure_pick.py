"""Measure saves one Pick's original rows from its visible scans."""

from dataclasses import replace
from time import time_ns
from types import SimpleNamespace

import numpy as np
import pytest

from cloudet.core.plyio import write_ply_xyz
from cloudet.data import cloud_identity
from cloudet.data.mark_planes.catalogue import register_planes
from cloudet.data.mark_planes.files import plane_files_for_id
from cloudet.data.object_faces import Face
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.objects import Objects
from cloudet.measure import pick_assignment
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.measure.pick_assignment import save_pick
from cloudet.measure.pick_surface import RaySurface, collect_pick, find_ray_surfaces
from cloudet.measure.survey_workflow import run_survey
from cloudet.measure.history.rows import measure_timeline, preview_measure_action

from tests.support.project_records import save_plane
from tests.support.survey_testbed import fixed_adjustment, placed_scan_project


@pytest.fixture
def two_scans(tmp_path, monkeypatch):
    # Build the test cache with file timestamps outside the memo's recency guard.
    with monkeypatch.context() as clock:
        clock.setattr(cloud_identity, "time", SimpleNamespace(time_ns=lambda: time_ns() + cloud_identity.RACY_NS))
        return tmp_path, placed_scan_project(tmp_path)


def _pick(project, display, *, scan="first"):
    return collect_pick(project, RaySurface(scan, np.zeros(3)), tuple(display), display,
                        np.array([0., 0., -1.]), np.array([0., 1., 0.]), cancelled=lambda: False)


def test_one_pick_keeps_both_scans(two_scans):
    """One pick saves rows from both visible scans."""
    project, display = two_scans
    assignment = save_pick(project, _pick(project, display))

    assert {source.scan for source in assignment.objects.face(assignment.face_id).sources} == {"first", "second"}


def test_replacement_orders_primary_first(two_scans):
    project, display = two_scans
    face = Face("surface", "Surface")
    save_objects(project, Objects(unassigned=[face]))
    first = save_pick(project, _pick(project, display), destination=face.id)

    save_pick(project, _pick(project, display, scan="second"), destination=face.id, replace_pick=first.edit)

    assert [source.scan for source in load_objects(project).face(face.id).picks()] == ["second", "first"]


def test_reuses_blocks_without_hashing(two_scans, monkeypatch):
    """Existing blocks are opened without hashing the source."""
    project, display = two_scans

    def unexpected_hash(*args, **options):
        pytest.fail("Pick hashed the entire cloud")

    monkeypatch.setattr(cloud_identity, "file_digest", unexpected_hash)
    assert _pick(project, display).face.regions.keys() == {"second"}


def test_same_rows_add_nothing(two_scans, monkeypatch):
    """Picking the same rows again reuses them without reading their coordinates."""
    project, display = two_scans
    picked = _pick(project, display)
    first = save_pick(project, picked)
    monkeypatch.setattr(pick_assignment, "read_source_points", lambda *_: pytest.fail("read existing face geometry"))
    second = save_pick(project, picked)

    assert second.face_id == first.face_id
    assert second.counts == {"first": 0, "second": 0}


def test_same_rows_ignore_pick_normal(two_scans):
    """Same rows reuse the face with a different pick normal."""
    project, display = two_scans
    picked = _pick(project, display)
    first = save_pick(project, picked)
    angle = np.deg2rad(1)
    normal = np.array([np.sin(angle), 0., np.cos(angle)])
    again = replace(picked, face=replace(picked.face, n=normal))

    second = save_pick(project, again)

    assert second.face_id == first.face_id
    assert second.counts == {"first": 0, "second": 0}


def test_shared_rows_add_only_new_points(two_scans):
    """Shared rows include only the new points."""
    project, display = two_scans
    picked = _pick(project, display)
    kept = picked.face.index[1:-1]
    partial = replace(picked, face=replace(picked.face, index=kept, uvh=picked.face.uvh[1:-1]))
    first = save_pick(project, partial)

    extended = save_pick(project, picked)

    assert extended.face_id == first.face_id
    assert extended.counts == {"first": 2, "second": 0}


def test_switch_preserves_matching_source(two_scans):
    """Same source rows reuse the face after switching solution."""
    project, display = two_scans
    first = save_pick(project, _pick(project, display))
    fixed_adjustment(project, "different", translations={name: (0., 0., 30.) for name in display})
    picked = collect_pick(project, RaySurface("first", np.array([0., 0., 30.])), tuple(display), display,
                          np.array([0., 0., -1.]), np.array([0., 1., 0.]), cancelled=lambda: False)

    again = save_pick(project, picked)

    assert again.face_id == first.face_id
    assert again.counts == {"first": 0, "second": 0}


def test_pick_does_not_duplicate_mark_face(two_scans):
    """A pick over a marked face does not duplicate it."""
    project, display = two_scans
    picked = _pick(project, display)
    rows = picked.face.index
    plane = {"normal": [0., 0., 1.], "d": 0., "n_points": len(rows),
             "inlier_local": np.arange(len(rows))}
    save_plane(project / "scans" / "first", 1, "Panel", display["first"][rows], rows,
               None, None, fit_summary={"plane": plane})

    assignment = save_pick(project, picked)

    assert assignment.face_id is None
    assert "Already marked on first" in assignment.reason


def test_pick_refuses_invalid_mark_inliers(two_scans):
    project, display = two_scans
    picked = _pick(project, display)
    rows = picked.face.index
    scan = project / "scans" / "first"
    plane = {"normal": [0., 0., 1.], "d": 0., "n_points": len(rows),
             "inlier_local": np.arange(len(rows))}
    save_plane(scan, 1, "Panel", display["first"][rows], rows, None, None, fit_summary={"plane": plane})
    saved = plane_files_for_id(scan, 1)
    np.save(saved.inliers["plane", None], np.r_[rows[:-1], -1])

    with pytest.raises(InvalidMeasurement, match="first.*Panel.*vertex rows outside"):
        save_pick(project, picked)

    assert load_objects(project) is None
    face = Face("surface", "Surface")
    save_objects(project, Objects(unassigned=[face]))
    assigned = save_pick(project, picked, destination=face.id)
    assert assigned.face_id == face.id


@pytest.mark.parametrize("damage", ["missing", "truncated", "noninteger"])
def test_pick_reports_unreadable_mark(two_scans, damage):
    project, display = two_scans
    picked = _pick(project, display)
    rows = picked.face.index
    scan = project / "scans" / "first"
    plane = {"normal": [0., 0., 1.], "d": 0., "inlier_local": np.arange(len(rows))}
    save_plane(scan, 1, "Panel", display["first"][rows], rows, None, None, fit_summary={"plane": plane})
    path = plane_files_for_id(scan, 1).inliers["plane", None]
    if damage == "missing":
        path.unlink()
    elif damage == "truncated":
        path.write_bytes(path.read_bytes()[:32])
    else:
        np.save(path, rows.astype(float))
    save_plane(scan, 2, "Other panel", display["first"][rows], rows, None, None, fit_summary={"plane": plane})

    assert [(name, record.plane_id) for name, record in register_planes(project)] == [("first", 2)]

    with pytest.raises(InvalidMeasurement) as raised:
        save_pick(project, picked)

    assert "first" in str(raised.value) and "Panel" in str(raised.value)
    assert path.name in str(raised.value)
    assert load_objects(project) is None
    face = Face("surface", "Surface")
    save_objects(project, Objects(unassigned=[face]))
    assert save_pick(project, picked, destination=face.id).face_id == face.id


def test_pick_ignores_unseen_bad_mark(two_scans):
    project, display = two_scans
    picked = _pick(project, {"first": display["first"]})
    rows = np.arange(100)
    scan = project / "scans" / "second"
    plane = {"normal": [0., 0., 1.], "d": 0., "inlier_local": rows}
    save_plane(scan, 1, "Other scan", display["second"][rows], rows, None, None, fit_summary={"plane": plane})
    plane_files_for_id(scan, 1).inliers["plane", None].unlink()

    assert save_pick(project, picked).face_id is not None


def test_pick_ignores_region_without_inliers(two_scans):
    project, display = two_scans
    picked = _pick(project, display)
    rows = picked.face.index
    scan = project / "scans" / "first"
    save_plane(scan, 1, "Unfitted region", display["first"][rows], rows, None, None)
    plane_files_for_id(scan, 1).indices.unlink()

    assert save_pick(project, picked).face_id is not None


def test_surfaces_are_ordered_on_the_ray():
    axis = np.arange(-2., 2.1, .25)
    uu, vv = np.meshgrid(axis, axis)
    front = np.c_[uu.ravel(), vv.ravel(), np.zeros(uu.size)]
    behind = front + (0., 0., -20.)
    clouds = {"front": front, "behind": behind}
    transforms = {name: np.eye(4) for name in clouds}

    surfaces = find_ray_surfaces(clouds, transforms, np.array([0., 0., 20.]), np.array([0., 0., -1.]), 10.)

    assert [surface.scan for surface in surfaces] == ["front", "behind"]


def test_refuses_rows_on_multiple_faces(two_scans):
    """Automatic pick refuses rows already on more than one face."""

    project, display = two_scans
    save_objects(project, Objects(unassigned=[Face("left", "Left"), Face("right", "Right")]))
    picked = _pick(project, display)
    face = picked.face
    partial = replace(picked, face=replace(face, index=face.index[1:-1], uvh=face.uvh[1:-1]))
    save_pick(project, partial, destination="left")
    save_pick(project, picked, destination="right")

    ambiguous = save_pick(project, picked)

    assert ambiguous.face_id is None
    assert "Left (first, second), Right (first, second)" in ambiguous.reason
    assert "Choose the destination" in ambiguous.reason
    assert len(ambiguous.objects.face("left").sources[0].region) == len(partial.face.index)


def test_history_checks_added_scan(two_scans):
    project, display = two_scans
    save_objects(project, Objects(unassigned=[Face("left", "Left"), Face("right", "Right")]))
    save_pick(project, _pick(project, {"first": display["first"]}), destination="left")
    run_survey(project)
    second = collect_pick(project, RaySurface("second", np.array([30., 0., 0.])), ("second",),
                          {"second": display["second"]}, np.array([0., 0., -1.]), np.array([0., 1., 0.]),
                          cancelled=lambda: False)
    save_pick(project, second, destination="right")
    history, rows = measure_timeline(project)
    assert preview_measure_action(project, history.history_version, rows[-1].operation.identity).record is not None
    write_ply_xyz(project / "second.ply", display["second"] + [0.0, 0.0, 0.5])
    run_survey(project)

    with pytest.raises(ValueError, match="scan point files changed"):
        preview_measure_action(project, history.history_version, rows[-1].operation.identity)


def test_point_change_cancels_save(two_scans):
    project, display = two_scans
    picked = _pick(project, display)
    write_ply_xyz(project / "second.ply", display["second"] + [0.0, 0.0, 0.5])

    with pytest.raises(InvalidMeasurement, match="scan points changed during Pick"):
        save_pick(project, picked)
