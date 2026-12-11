"""Measure saves one Pick's original rows from its visible scans."""

from dataclasses import replace

import numpy as np
import pytest

from cloudet.measure.pick_assignment import save_pick
from cloudet.measure.pick_surface import RaySurface, collect_pick, find_ray_surfaces
from support import save_group
from survey_testbed import fixed_adjustment, placed_scan_project


@pytest.fixture
def two_scans(tmp_path):
    return tmp_path, placed_scan_project(tmp_path)


def _pick(project, display):
    return collect_pick(project, RaySurface("first", np.zeros(3)), tuple(display), display,
                        np.array([0., 0., -1.]), np.array([0., 1., 0.]), cancelled=lambda: False)


def test_one_pick_saves_rows_from_both_visible_scans(two_scans):
    project, display = two_scans
    assignment = save_pick(project, _pick(project, display))

    assert {source.scan for source in assignment.objects.face(assignment.face_id).sources} == {"first", "second"}


def test_existing_blocks_are_opened_without_hashing_the_source(two_scans, monkeypatch):
    from cloudet.data import cloud_identity

    project, display = two_scans

    def unexpected_hash(*args, **options):
        pytest.fail("Pick hashed the entire cloud")

    monkeypatch.setattr(cloud_identity, "file_digest", unexpected_hash)
    assert _pick(project, display).face.regions.keys() == {"second"}


def test_another_pick_of_the_same_rows_adds_nothing(two_scans):
    project, display = two_scans
    picked = _pick(project, display)
    first = save_pick(project, picked)
    second = save_pick(project, picked)

    assert second.face_id == first.face_id
    assert second.counts == {"first": 0, "second": 0}


def test_same_rows_reuse_the_face_with_a_different_pick_normal(two_scans):
    project, display = two_scans
    picked = _pick(project, display)
    first = save_pick(project, picked)
    angle = np.deg2rad(1)
    normal = np.array([np.sin(angle), 0., np.cos(angle)])
    again = replace(picked, face=replace(picked.face, n=normal))

    second = save_pick(project, again)

    assert second.face_id == first.face_id
    assert second.counts == {"first": 0, "second": 0}


def test_shared_rows_include_only_the_new_points(two_scans):
    project, display = two_scans
    picked = _pick(project, display)
    kept = picked.face.index[1:-1]
    partial = replace(picked, face=replace(picked.face, index=kept, uvh=picked.face.uvh[1:-1]))
    first = save_pick(project, partial)

    extended = save_pick(project, picked)

    assert extended.face_id == first.face_id
    assert extended.counts == {"first": 2, "second": 0}


def test_same_source_rows_reuse_the_face_after_switching_solution(two_scans):
    project, display = two_scans
    first = save_pick(project, _pick(project, display))
    fixed_adjustment(project, "different", translations={name: (0., 0., 30.) for name in display})
    picked = collect_pick(project, RaySurface("first", np.array([0., 0., 30.])), tuple(display), display,
                          np.array([0., 0., -1.]), np.array([0., 1., 0.]), cancelled=lambda: False)

    again = save_pick(project, picked)

    assert again.face_id == first.face_id
    assert again.counts == {"first": 0, "second": 0}


def test_a_pick_over_a_marked_face_does_not_duplicate_it(two_scans):
    project, display = two_scans
    picked = _pick(project, display)
    rows = picked.face.index
    plane = {"plane_index": 0, "normal": [0., 0., 1.], "d": 0., "n_points": len(rows),
             "inlier_local": np.arange(len(rows))}
    save_group(project / "scans" / "first", 1, "Panel", display["first"][rows], rows,
               None, None, fit_summary={"planes": [plane]})

    assignment = save_pick(project, picked)

    assert assignment.face_id is None
    assert "Already marked on first" in assignment.reason


def test_surfaces_are_ordered_on_the_ray():
    axis = np.arange(-2., 2.1, .25)
    uu, vv = np.meshgrid(axis, axis)
    front = np.c_[uu.ravel(), vv.ravel(), np.zeros(uu.size)]
    behind = front + (0., 0., -20.)
    clouds = {"front": front, "behind": behind}
    transforms = {name: np.eye(4) for name in clouds}

    surfaces = find_ray_surfaces(clouds, transforms, np.array([0., 0., 20.]), np.array([0., 0., -1.]), 10.)

    assert [surface.scan for surface in surfaces] == ["front", "behind"]


def test_automatic_pick_refuses_rows_already_on_more_than_one_face(two_scans):
    from cloudet.data.object_faces import Face
    from cloudet.data.objects import Objects
    from cloudet.data.object_storage import save_objects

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
