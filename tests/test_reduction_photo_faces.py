"""Stage 2: a face merged from its LLP planes and its photogrammetry plane by GLS (D72), with the poses'
covariance with the photogrammetry points (D71)."""

from __future__ import annotations

import numpy as np
import pytest

from cloudet.reduction.multiscan import MultiScanModel, PhotoFace
from cloudet.registration.faces import FacePlane
from cloudet.registration.propagate import PoseCovariance


def _spd(rng, n, scale):
    A = rng.normal(size=(n, n))
    return scale * (A @ A.T / n + 0.2 * np.eye(n))


def _model(rng, *, cross=True, llp=None, joint=None, nz=1.0, outward=(0.0, 0.0, 1.0)):
    """Scans a, b (free, correlated poses) see the face z = 0 at x = −300 and +300; five stickers on it;
    the stickers' points correlated with the poses."""
    if joint is None:
        P = np.diag(np.tile([1e-10, 1e-10, 1e-10, 1e-3, 1e-3, 1e-3], 2))
        Ph = np.kron(np.eye(5), np.diag([0.01, 0.01, 0.01]))
        X = np.zeros((12, 15))  # each scan's tz with each sticker's z (the points tie the poses): ρ = 0.3
        for i in range(2):
            for j in range(5):
                X[6 * i + 5, 3 * j + 2] = 0.3 * np.sqrt(1e-3 * 0.01)
        joint = np.block([[P, X], [X.T, Ph]])
        joint = joint + 1e-9 * np.eye(27)  # keep it positive definite
        w, V = np.linalg.eigh(joint)
        joint = V @ np.diag(np.maximum(w, 1e-12)) @ V.T
    P, X, Ph = joint[:12, :12], joint[:12, 12:], joint[12:, 12:]
    pose = PoseCovariance(P, np.zeros(3), {"a": 0, "b": 6}, {"a": np.eye(4), "b": np.eye(4)})
    sq = np.array([[-50, -50, 0], [50, -50, 0], [50, 50, 0], [-50, 50, 0]], float)
    faces = {"F": [FacePlane("a", "F", 0, np.array([0, 0, nz]), np.array([-300.0, 0, 0]), sq + [-300, 0, 0], 5000, 0.05),
                   FacePlane("b", "F", 0, np.array([0, 0, nz]), np.array([300.0, 0, 0]), sq + [300, 0, 0], 5000, 0.05)]}
    pts = np.array([[-400, -40, 0.285], [-200, 40, 0.285], [0, 0, 0.285], [200, -40, 0.285], [400, 40, 0.285]], float)
    ph = PhotoFace(tuple(f"Z{i}" for i in range(5)), pts, Ph, 0.285, 0.02,
                   None if outward is None else np.asarray(outward, dtype=np.float64))
    pc = {(s, f"Z{j}"): X[6 * i:6 * i + 6, 3 * j:3 * j + 3] for i, s in enumerate("ab") for j in range(5)}
    tilt = np.diag([1e-8, 1e-8])
    m = MultiScanModel(pose, faces, 0.085, tilts={"a/F/p0": tilt, "b/F/p0": tilt}, photo={"F": ph},
                       photo_cross=pc, include_photo_cross=cross, llp={"F": llp} if llp else {})
    return m, joint


def _height(m, z):
    pl = m.planes(z)["F"]
    n = pl.normal if pl.normal[2] > 0 else -pl.normal
    d = pl.d if pl.normal[2] > 0 else -pl.d
    return -d / n[2]  # at x = y = 0


@pytest.mark.parametrize("llp", [None, "position"])
def test_the_merged_plane_s_covariance_matches_a_simulation_with_the_poses_correlated_with_the_points(llp):
    """Draw every variable jointly (poses, LLP fit errors, points, thickness, and the poses' covariance with
    the points); the merged plane's height spread is what the propagation (with the cross part) says, and
    not what it says without; the GLS χ² averages its degrees of freedom."""
    rng = np.random.default_rng(3)
    m, joint = _model(rng, llp=llp)
    m0, _ = _model(np.random.default_rng(3), cross=False, llp=llp, joint=joint)
    assert m.consistency["F"]["dof"] == (6 if llp is None else 2) + 3 - 3
    C = m.joint_covariance()
    J = np.zeros(m.size)
    st = m._steps()
    for c in range(m.size):
        dz = np.zeros(m.size)
        dz[c] = st[c]
        J[c] = (_height(m, dz) - _height(m, -dz)) / (2 * st[c])
    predicted = float(J @ C @ J)
    C0 = m0.joint_covariance()
    without = float(J @ C0 @ J)
    L = np.linalg.cholesky(C + 1e-15 * np.eye(len(C)))
    hs, chis = [], []
    g = m.gls["F"]
    W = np.linalg.pinv(g["Cy"])
    for _ in range(4000):
        z = L @ rng.normal(size=m.size)
        hs.append(_height(m, z))
        y = m._gls_y("F", z)
        r = y - g["H"] @ (g["K"] @ y)
        chis.append(float(r @ W @ r))
    emp = float(np.var(hs))
    assert emp == pytest.approx(predicted, rel=0.1)
    assert abs(predicted - without) > 0.2 * predicted  # the cross part matters here
    assert np.mean(chis) == pytest.approx(m.consistency["F"]["dof"], rel=0.1)


def test_each_llp_plane_is_compared_with_the_photogrammetry_plane_less_the_thickness():
    m, _ = _model(np.random.default_rng(4))
    rows = m.consistency["F"]["llp_vs_photo"]
    assert [r["scan"] for r in rows] == ["a", "b"]
    for r in rows:  # the LLP planes are z = 0, the stickers' points z = t: no height, no angle
        assert abs(r["height_mm"]) < 1e-9 and r["angle_mrad"] < 1e-6
    assert m.consistency["F"]["one_face"] and set(m.consistency["F"]["by_kind"]) == {"llp:a", "llp:b", "photogrammetry"}


def test_the_thickness_is_taken_off_on_the_side_the_stickers_stand_out_to():
    """The LLP planes' normals follow Plane's sign rule, not the face's outside: the stickers' outward side
    (from the registration's sticker observations) decides where the face is: below the points by t."""
    for nz in (1.0, -1.0):
        m, _ = _model(np.random.default_rng(5), nz=nz)
        assert m.consistency["F"]["outward"] == "stickers"
        assert abs(_height(m, np.zeros(m.size))) < 1e-9  # the face z = 0, the stickers' points at z = t
        assert all(abs(r["height_mm"]) < 1e-9 for r in m.consistency["F"]["llp_vs_photo"])
    m, _ = _model(np.random.default_rng(5), nz=-1.0, outward=None)  # side unknown: by the planes' rule
    assert m.consistency["F"]["outward"] == "unknown"
