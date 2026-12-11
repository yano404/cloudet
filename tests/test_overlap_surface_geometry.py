from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("open3d")



def test_a_cylinder_grows_as_one_face_and_is_told_from_a_plane():
    from cloudet.register.overlap_faces import directions, overlap_faces
    from cloudet.register.precheck import OverlapHold

    rng = np.random.default_rng(3)
    t = rng.uniform(0, np.pi, 40000)
    y = rng.uniform(0, 400, 40000)
    cyl = np.c_[1000 + 150 * np.cos(t), y, 150 * np.sin(t)]  # a half cylinder, axis +y, r 150 mm
    g = rng.uniform(0, 400, (30000, 2))
    wall = np.c_[np.full(30000, 1300.0), g[:, 0], g[:, 1] - 200]  # a plane x = 1300
    A = np.vstack([cyl, wall])
    B = A + rng.normal(scale=0.01, size=A.shape)
    found = overlap_faces(B, A, np.eye(4), overlap_mm=3.0)
    kinds = {f.kind: f for f in found.faces[:2]}
    assert set(kinds) == {"cylinder", "plane"}
    c = kinds["cylinder"]
    assert c.radius_mm == pytest.approx(150, abs=1) and abs(c.normal[1]) > 0.999  # its axis +y, its radius
    assert c.n_points > 0.9 * sum(f.n_points for f in found.faces if f.kind != "plane")  # one face, not bands
    H = np.zeros((6, 6))
    H[:3, :3] = np.eye(3) * 1e6
    H[3:, 3:] = np.diag([1e4, 1e2, 1e4])  # y (along the axis) weakest
    d = directions(H, 1.0, [kinds["cylinder"]])
    assert d["holds"][0][2] == "cylinder" and d["weakest"][0] == "along the axis of face A"
    h = OverlapHold("a", "b", d["sigmas_um"], d["faces"], d["holds"], d["weakest"])
    assert h.text().startswith("1 cylinder (axis ≈ +y, r 150 mm, 100% of the ICP's points): holds across it")


def _noisy(A, seed=1):
    return A + np.random.default_rng(seed).normal(scale=0.01, size=A.shape)


@pytest.mark.parametrize("shape", ["fillet", "tangent", "crease"])
def test_planes_joined_by_a_smooth_turn_are_split_again_not_one_curved_face(shape):
    """One face, one shape: a part grown over smooth turns is split into its planes (and cylinder)."""
    from cloudet.register.overlap_faces import overlap_faces

    rng = np.random.default_rng(1)
    N = 60000
    if shape == "fillet":  # two perpendicular walls joined by an r 80 mm fillet
        t = rng.uniform(0, np.pi / 2, N // 2)
        y = rng.uniform(0, 300, N // 2)
        A = np.vstack([np.c_[80 * np.cos(t), y, 80 * np.sin(t)],
                       np.c_[np.full(N, 80.0), rng.uniform(0, 300, N), -rng.uniform(0, 300, N)],
                       np.c_[-rng.uniform(0, 300, N), rng.uniform(0, 300, N), np.full(N, 80.0)]])
        want = {"plane": 2, "cylinder": 1}
    elif shape == "tangent":  # a plane tangent to a half cylinder (r 150 mm)
        t = rng.uniform(-np.pi / 2, np.pi / 2, N)
        g = rng.uniform(0, 300, (N, 2))
        A = np.vstack([np.c_[150 * np.cos(t), rng.uniform(0, 300, N), 150 * np.sin(t)],
                       np.c_[-g[:, 0], g[:, 1], np.full(N, 150.0)]])
        want = {"plane": 1, "cylinder": 1}
    else:  # two planes 7° apart meeting at a crease
        a = np.radians(7)
        g = rng.uniform(0, 300, (N, 2))
        A = np.vstack([np.c_[g[:, 0], g[:, 1], np.zeros(N)],
                       np.c_[-g[:, 0] * np.cos(a), g[:, 1], g[:, 0] * np.sin(a)]])
        want = {"plane": 2}
    found = overlap_faces(_noisy(A), A, np.eye(4), overlap_mm=3.0)
    big = [f for f in found.faces if f.n_points >= 0.1 * found.n_overlap]
    got = {k: sum(f.kind == k for f in big) for k in ("plane", "cylinder", "curved")}
    assert all(got[k] == v for k, v in want.items()) and got["curved"] == 0, got


def test_each_icp_point_s_label_is_its_own_face():
    """The labels and the faces agree: a cylinder's label is on the cylinder's points, a plane's on the plane's."""
    from cloudet.register.overlap_faces import overlap_faces

    rng = np.random.default_rng(3)
    t = rng.uniform(0, np.pi, 40000)
    cyl = np.c_[1000 + 150 * np.cos(t), rng.uniform(0, 400, 40000), 150 * np.sin(t)]
    g = rng.uniform(0, 400, (30000, 2))
    wall = np.c_[np.full(30000, 1300.0), g[:, 0], g[:, 1] - 200]
    A = np.vstack([cyl, wall])
    found = overlap_faces(_noisy(A, 3), A, np.eye(4), overlap_mm=3.0)
    for k, f in enumerate(found.faces[:2]):
        P = found.points[found.labels == k]
        if f.kind == "cylinder":
            q = P - np.asarray(f.axis_point)
            q -= np.outer(q @ f.axis, f.axis)
            assert np.abs(np.linalg.norm(q, axis=1) - f.radius_mm).max() < 3.0
        else:
            assert np.abs((P - np.asarray(f.centroid)) @ np.asarray(f.normal)).max() < 3.0


def test_a_cylinder_review_is_the_same_moved_and_turned(tmp_path):
    """The cylinder's Review in the registered frame: the same d and (u, v) → points moved with the scans."""
    from scipy.spatial.transform import Rotation

    from cloudet.register.cylinder_surface import cylinder_review
    from cloudet.register.overlap_review import OverlapLook
    from cloudet.core.plyio import write_ply_xyz
    from cloudet.data.scans import Scan, ScanSet, save_scans
    from cloudet.register.overlap_faces import overlap_faces

    rng = np.random.default_rng(5)
    t = rng.uniform(0, np.pi, 60000)
    y = rng.uniform(0, 300, 60000)

    def cyl(r):
        return np.c_[1000.0 + r * np.cos(t), y, r * np.sin(t)]

    root = tmp_path / "cyl"
    (root / "ply").mkdir(parents=True)
    write_ply_xyz(root / "ply" / "t.ply", cyl(120.0))
    write_ply_xyz(root / "ply" / "s.ply", cyl(120.2))
    save_scans(root, ScanSet([Scan("t", "ply/t.ply", fixed=True), Scan("s", "ply/s.ply")]))
    found = overlap_faces(cyl(120.2), cyl(120.0), np.eye(4), overlap_mm=3.0)
    f = found.faces[0]
    look = OverlapLook("s", "t", np.eye(4), found)
    M = np.eye(4)
    M[:3, :3] = Rotation.from_euler("xyz", [20, -35, 50], degrees=True).as_matrix()
    M[:3, 3] = [300.0, -120.0, 75.0]
    face0, g0, w0 = cylinder_review(root, look, f, {"s": np.eye(4), "t": np.eye(4)})
    face1, g1, w1 = cylinder_review(root, look, f, {"s": M, "t": M})
    assert g1["s"].summary["median_um"] == pytest.approx(g0["s"].summary["median_um"], abs=5)
    assert g1["s"].summary["median_um"] == pytest.approx(200, abs=20)
    for u, v in ((0.0, 0.0), (50.0, 30.0), (-80.0, 120.0)):
        assert np.allclose(w1(u, v), M[:3, :3] @ w0(u, v) + M[:3, 3], atol=1e-6)
