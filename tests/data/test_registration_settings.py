from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("open3d")

from cloudet.data.formats import SETTINGS
from tests.support.project_records import write_project_record
from cloudet.data.settings import RegistrationParams, load_settings, save_settings
from cloudet.migrate.project_formats import migrate_project
from cloudet.register.overlap_cache import voxel_downsample
from cloudet.register.overlaps import estimate_overlap
from tests.support.project_records import read_project_json


def test_voxel_downsample_averages_each_cube():
    pts = np.array([[0.1, 0.1, 0.1], [0.3, 0.5, 0.9], [5.2, 0.0, 0.0]])
    out = voxel_downsample(pts, 2.0)
    out = out[np.argsort(out[:, 0])]
    np.testing.assert_allclose(out, [[0.2, 0.3, 0.5], [5.2, 0.0, 0.0]])


def test_overlap_estimate():
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 300, size=(40000, 3))
    assert estimate_overlap(a, a + 0.5, 3.0) == pytest.approx(len(a), rel=0.01)
    assert estimate_overlap(a, a + 1000.0, 3.0) == 0
    half = estimate_overlap(a, a[a[:, 0] < 150], 3.0)
    assert 0.45 * len(a) < half < 0.6 * len(a)


def test_candidate_count_ignores_row_order():
    retained = np.column_stack((np.arange(4000) * 4., np.zeros((4000, 2))))
    remote = retained + [0., 100., 0.]
    spread = np.stack((remote, retained), axis=1).reshape(-1, 3)
    expected = estimate_overlap(spread, retained, 3.)
    assert expected == 4000
    assert estimate_overlap(retained, spread[::-1], 3.) == expected


def test_registration_settings_round_trip(tmp_path):
    s = load_settings(tmp_path)
    assert s.registration == RegistrationParams()
    assert (s.registration.voxel_mm, s.registration.icp_block_mm, s.registration.icp_shared_sigma_mm) == (2.0, 100.0, 0.05)
    # the a-priori sticker noise (the starting point of variance component
    # estimation, which estimates both parts by default)
    assert (s.registration.sticker_sigma_normal_mm, s.registration.sticker_sigma_tangent_mm) == (0.10, 0.21)
    assert (s.registration.hold_sticker_normal, s.registration.hold_sticker_tangent) == (False, False)
    assert not hasattr(s.registration, "hold_sticker_sigma")
    from dataclasses import replace

    s.registration = replace(s.registration, icp_block_mm=50.0, icp_shared_sigma_mm=0.02)
    save_settings(tmp_path, s)
    assert load_settings(tmp_path).registration.icp_block_mm == 50.0
    assert read_project_json(tmp_path / "settings.json")["registration"]["icp_shared_sigma_mm"] == 0.02


def test_old_sigmas_keep_their_roles(tmp_path):
    """Legacy error settings keep their numbers by role."""
    project = tmp_path
    path = project / "settings.json"
    write_project_record(path, SETTINGS, {"registration": {
        "long_sigma_mm": 0.08, "block_mm": 120.0, "face_gap_block_mm": 90.0,
    }})
    migrate_project(project)
    settings = load_settings(project)
    params = settings.registration
    assert params.icp_shared_sigma_mm == params.face_gap_surface_sigma_mm == params.face_sigma_mm == 0.08
    assert params.icp_block_mm == 120.0
    assert params.face_gap_block_mm == 90.0
    save_settings(project, settings)
    saved = read_project_json(path)["registration"]
    assert not {"long_sigma_mm", "block_mm"} & saved.keys()
    assert load_settings(project).registration == params


@pytest.mark.parametrize("held", [True, False])
def test_old_sticker_hold_fixes_both_terms(tmp_path, held):
    """The old hold sticker sigma setting holds both parts."""
    project = tmp_path
    write_project_record(project / "settings.json", SETTINGS, {"version": 1, "registration": {"hold_sticker_sigma": held}})
    migrate_project(project)
    warned = []
    params = load_settings(project, warn=warned.append).registration
    assert (params.hold_sticker_normal, params.hold_sticker_tangent) == (held, held) and warned == []
    write_project_record(project / "settings.json", SETTINGS, {"version": 1, "registration": {"hold_sticker_sigma": True, "hold_sticker_tangent": False}})
    migrate_project(project)
    params = load_settings(project, warn=warned.append).registration
    assert (params.hold_sticker_normal, params.hold_sticker_tangent) == (False, False)
