"""The Measure CLI uses one saved input set and keeps shared errors correlated."""

import numpy as np

from cloudet.cli import main
from cloudet.core.plyio import write_ply_xyz
from cloudet.data.objects import Face, Objects, Source, load_objects, save_objects
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.measure.face_block_fit import FaceChart
from cloudet.measure.face_covariance import FaceSourceEstimate, SharedFaceErrors, combine_face
from cloudet.measure.measure_survey import measure_survey
from cloudet.measure.source_comparison import compare_survey


def _picked_project(root):
    rng = np.random.default_rng(100)
    centers = [(60 * row, 60 * col) for row in range(-2, 3) for col in range(-2, 3)]
    xyz = np.vstack([np.c_[rng.uniform(-8., 8., (100, 2)) + xy,
                           rng.normal(0.0, 0.03, 100) + rng.normal(0.0, 0.04)] for xy in centers])
    write_ply_xyz(root / "sample.ply", xyz)
    save_scans(root, ScanSet([Scan("scan", "sample.ply")]))
    face = Face("front", "Front", sources=[Source("pick", "scan", region=np.arange(len(xyz)))])
    save_objects(root, Objects(unassigned=[face]))


def test_measure_faces_uses_the_cli_entry_point(tmp_path, capsys):
    _picked_project(tmp_path)
    assert main(["measure", "faces", str(tmp_path)]) == 0
    report = capsys.readouterr().out
    assert "laser only" in report
    assert "front (Front) | face | fit |" in report
    assert "unavailable" not in report


def test_pick_provenance_is_the_selected_rows(tmp_path):
    _picked_project(tmp_path)
    result = measure_survey(tmp_path)
    assert len(result.point_samples[0]["sha256_points"]) == 64
    assert all(not record["path"].endswith(".ply") for record in result.provenance())


def test_an_old_pick_needs_to_be_made_again(tmp_path):
    _picked_project(tmp_path)
    objects = load_objects(tmp_path)
    objects.unassigned[0].sources = [Source("pick", "scan", refs=(("register", "g", 0, ""),))]
    save_objects(tmp_path, objects)
    face, = measure_survey(tmp_path).faces
    assert any("Pick the face again" in warning for warning in face.warnings)
    assert face.covariance is None


def test_shared_pose_error_does_not_average_away():
    chart = FaceChart.at(np.zeros(3), np.array([0., 0., 1.]))
    sources = [FaceSourceEstimate(name, name, np.zeros(3), np.eye(3), np.eye(3), np.zeros((3, 3)))
               for name in ("scan-a", "scan-b")]
    shared = SharedFaceErrors(np.eye(3), np.zeros((3, 3)), {}, {})
    fitted = combine_face(Face("plane", "Plane"), chart, sources, [], shared)
    np.testing.assert_allclose(fitted.covariance["combined"], 1.5 * np.eye(3), atol=1e-12)


def test_measure_options_round_trip(tmp_path):
    face = Face("front", "Front", photo=("p", "q"), assumed_error_mm=0.04, excluded_photo=("q",))
    save_objects(tmp_path, Objects(unassigned=[face]))
    loaded = load_objects(tmp_path).face("front")
    assert (loaded.assumed_error_mm, loaded.excluded_photo) == (0.04, ("q",))


def test_comparison_cancels_a_shared_pose():
    from types import SimpleNamespace

    chart = FaceChart.at(np.zeros(3), np.array([0., 0., 1.]))
    sources = [
        FaceSourceEstimate(name, name, np.array([offset, 0., 0.]), np.eye(3), np.eye(3), np.zeros((3, 3)))
        for name, offset in (("left", -2.), ("right", 2.))
    ]
    shared = SharedFaceErrors(100 * np.eye(3), np.zeros((3, 3)), {}, {})
    face = combine_face(Face("surface", "Surface"), chart, sources, [], shared)
    (_, compared), = compare_survey(SimpleNamespace(faces=(face,), shared=shared))
    np.testing.assert_allclose([entry.difference_mm for entry in compared], [-2., 2.])
    np.testing.assert_allclose([entry.sigma_mm for entry in compared], [np.sqrt(0.5), np.sqrt(0.5)])


def test_compare_explains_the_single_source(tmp_path, capsys):
    _picked_project(tmp_path)
    assert main(["measure", "compare", str(tmp_path), "--face", "front"]) == 0
    assert "tilt not checked (one source)" in capsys.readouterr().out
