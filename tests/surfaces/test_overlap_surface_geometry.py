from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("open3d")

from cloudet.register.overlap_faces import OverlapFaceOptions, overlap_faces

@pytest.fixture(scope="module")
def mixed_surfaces():
    rng = np.random.default_rng(3)
    angle = rng.uniform(0, np.pi, 40_000)
    height = rng.uniform(0, 400, 40_000)
    cylinder = np.c_[1000 + 150 * np.cos(angle), height, 150 * np.sin(angle)]
    lateral = rng.uniform(0, 400, (30_000, 2))
    wall = np.c_[np.full(30_000, 1300.0), lateral[:, 0], lateral[:, 1] - 200]
    target = np.vstack([cylinder, wall])
    source = target + rng.normal(scale=0.01, size=target.shape)
    return overlap_faces(source, target, np.eye(4), options=OverlapFaceOptions(overlap_mm=3.0))


def test_a_cylinder_grows_as_one_face(mixed_surfaces):
    kinds = {face.kind: face for face in mixed_surfaces.faces[:2]}
    assert set(kinds) == {"cylinder", "plane"}
    cylinder = kinds["cylinder"]
    assert cylinder.radius_mm == pytest.approx(150, abs=1) and abs(cylinder.normal[1]) > 0.999
    assert cylinder.n_points > 0.9 * sum(face.n_points for face in mixed_surfaces.faces if face.kind != "plane")


def test_cylinder_reveals_weak_axis(mixed_surfaces):
    """Cylinder support identifies the weak axis."""
    from cloudet.register.overlap_faces import directions
    from cloudet.register.precheck import OverlapHold

    information = np.zeros((6, 6))
    information[:3, :3] = np.eye(3) * 1e6
    information[3:, 3:] = np.diag([1e4, 1e2, 1e4])
    cylinder = next(face for face in mixed_surfaces.faces[:2] if face.kind == "cylinder")
    support = directions(information, 1.0, [cylinder])
    assert support["holds"][0][2] == "cylinder" and support["weakest"][0] == "along the axis of face A"
    hold = OverlapHold("a", "b", support["sigmas_um"], support["faces"], support["holds"], support["weakest"])
    assert hold.text().startswith("1 cylinder (axis ≈ +y, r 150 mm, 100% of the ICP's points): holds across it")


def _noisy(A, seed=1):
    return A + np.random.default_rng(seed).normal(scale=0.01, size=A.shape)


@pytest.mark.parametrize("shape", ["fillet", "tangent", "crease"])
def test_smooth_turn_separates_planes(shape):
    """One face, one shape: a part grown over smooth turns is split into its planes (and cylinder).

    Planes joined by a smooth turn are split again not one curved face.
    """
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
    found = overlap_faces(_noisy(A), A, np.eye(4), options=OverlapFaceOptions(overlap_mm=3.0))
    big = [f for f in found.faces if f.n_points >= 0.1 * found.n_overlap]
    got = {k: sum(f.kind == k for f in big) for k in ("plane", "cylinder", "curved")}
    assert all(got[k] == v for k, v in want.items()) and got["curved"] == 0, got


def test_icp_points_have_own_face_labels():
    """The labels and the faces agree: a cylinder's label is on the cylinder's points, a plane's on the plane's.

    Each icp point s label is its own face.
    """
    rng = np.random.default_rng(3)
    t = rng.uniform(0, np.pi, 40000)
    cyl = np.c_[1000 + 150 * np.cos(t), rng.uniform(0, 400, 40000), 150 * np.sin(t)]
    g = rng.uniform(0, 400, (30000, 2))
    wall = np.c_[np.full(30000, 1300.0), g[:, 0], g[:, 1] - 200]
    A = np.vstack([cyl, wall])
    found = overlap_faces(_noisy(A, 3), A, np.eye(4), options=OverlapFaceOptions(overlap_mm=3.0))
    for k, f in enumerate(found.faces[:2]):
        P = found.points[found.labels == k]
        if f.kind == "cylinder":
            q = P - np.asarray(f.axis_point)
            q -= np.outer(q @ f.axis, f.axis)
            assert np.abs(np.linalg.norm(q, axis=1) - f.radius_mm).max() < 3.0
        else:
            assert np.abs((P - np.asarray(f.centroid)) @ np.asarray(f.normal)).max() < 3.0


@pytest.fixture(scope="module")
def relocated_cylinder_review(tmp_path_factory):
    from scipy.spatial.transform import Rotation

    from cloudet.register.cylinder_surface import cylinder_review
    from cloudet.register.overlap_review import OverlapLook
    from cloudet.core.plyio import write_ply_xyz
    from cloudet.data.scans import Scan, ScanSet, save_scans
    rng = np.random.default_rng(5)
    angle = rng.uniform(0, np.pi, 60_000)
    height = rng.uniform(0, 300, 60_000)

    def cylinder(radius):
        return np.c_[1000.0 + radius * np.cos(angle), height, radius * np.sin(angle)]

    root = tmp_path_factory.mktemp("placed-cylinder")
    (root / "ply").mkdir()
    write_ply_xyz(root / "ply" / "t.ply", cylinder(120.0))
    write_ply_xyz(root / "ply" / "s.ply", cylinder(120.2))
    save_scans(root, ScanSet([Scan("t", "ply/t.ply", fixed=True), Scan("s", "ply/s.ply")]))
    found = overlap_faces(
        cylinder(120.2),
        cylinder(120.0),
        np.eye(4),
        options=OverlapFaceOptions(overlap_mm=3.0),
    )
    look = OverlapLook("s", "t", np.eye(4), found)
    placement = np.eye(4)
    placement[:3, :3] = Rotation.from_euler("xyz", [20, -35, 50], degrees=True).as_matrix()
    placement[:3, 3] = [300.0, -120.0, 75.0]
    before = cylinder_review(root, look, found.faces[0], {"s": np.eye(4), "t": np.eye(4)})
    after = cylinder_review(root, look, found.faces[0], {"s": placement, "t": placement})
    return before, after, placement


def test_radial_gap_is_placement_invariant(relocated_cylinder_review):
    """Cylinder radial difference is invariant to placement."""
    (_, original, _), (_, moved, _), _ = relocated_cylinder_review
    assert moved["s"].summary["median_um"] == pytest.approx(original["s"].summary["median_um"], abs=5)
    assert moved["s"].summary["median_um"] == pytest.approx(200, abs=20)


def test_cylinder_map_follows_placement(relocated_cylinder_review):
    """Cylinder map points follow the placement."""
    (_, _, original), (_, _, moved), placement = relocated_cylinder_review
    for u, v in ((0.0, 0.0), (50.0, 30.0), (-80.0, 120.0)):
        assert np.allclose(moved(u, v), placement[:3, :3] @ original(u, v) + placement[:3, 3], atol=1e-6)
