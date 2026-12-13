"""Every kind of observation gives the same answer whatever the frame.

For each kind — cones, stickers (normal and in-face parts, with the photogrammetry), ICP edges, the
photogrammetry — the adjustment is made with another scan fixed, about another origin and, where it
applies, in the photogrammetry frame: the scans' relative poses, the covariance of a point seen from
two scans, and every leave-one-out test (the quick one and the exact one) must not change.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from cloudet.register.adjust import AdjustOptions, adjust
from tests.support.project_records import edge_prediction_test
from cloudet.register.adjustment_observations import MarkerObservation, PhotogrammetryObservations
from cloudet.data.scans import ScanSet
from cloudet.core.se3 import adjoint_of, translate
from tests.support.photo_network_testbed import photo_observations
from tests.support.reference_testbed import observation_case

def _kinds():
    scans, markers, names, xyz, edges = observation_case()
    cones = replace(markers, observations=[o for o in markers.observations if o.kind != "sticker"])
    photo = photo_observations(names, xyz, fixed_scale=True)
    # anisotropic, as the delivered CSV's Sigma X/Y/Z: a weight that is not turned into the common frame shows
    photo = replace(photo, covariance=np.kron(np.eye(len(names)), np.diag([0.05, 0.1, 0.25]) ** 2))
    return {
        "cones": dict(scans=scans, markers=cones, edges=(), photo=None),
        "stickers": dict(scans=scans, markers=markers, edges=(), photo=photo),
        "edges": dict(scans=scans, markers=cones, edges=edges, photo=None),
        "photogrammetry": dict(scans=scans, markers=markers, edges=edges, photo=photo),
    }


def _fixed(scans: ScanSet, sid: str) -> ScanSet:
    return ScanSet([replace(s, fixed=(s.id == sid)) for s in scans.scans])


def _frames(case):
    """The same adjustment in several frames: (label, keyword arguments for adjust)."""
    out = [("a fixed", dict(scans=case["scans"])), ("b fixed", dict(scans=_fixed(case["scans"], "b"))),
           ("far origin", dict(scans=case["scans"], origin=[5000.0, -3000.0, 2500.0]))]
    if case["photo"] is not None:
        out.append(("photogrammetry frame", dict(scans=case["scans"], photogrammetry_datum=True)))
    return out


def _adjust(case, **kw):
    # variance components off: their estimate stops within 0.1 % (D41), which would blur the comparison
    return adjust(kw.pop("scans"), case["markers"], case["edges"], photogrammetry=case["photo"],
                  options=AdjustOptions(variance_components=False, **kw))


def _relative(a, s1, s2):
    return np.linalg.inv(a.transforms[s1]) @ a.transforms[s2]


def _relative_covariance(a, s1, s2):
    """6 × 6 covariance of the relative pose T_s1⁻¹ T_s2, as a twist in s1's exported frame (about its
    origin): the same whatever the reference."""
    n = a.covariance.shape[0]

    def block(s):
        B = np.zeros((6, n))
        if s in a.scan_columns:
            k = a.scan_columns[s]
            B[:, k : k + 6] = np.eye(6)
        return B

    # a correction ξ (about the origin, common frame) of each scan, seen on the relative pose in s1's frame
    A = adjoint_of(np.linalg.inv(a.transforms[s1]) @ translate(a.origin))
    J = A @ (block(s2) - block(s1))
    return J @ a.covariance @ J.T


def _quick(a):
    q = {f"obs/{o.scan}/{o.marker}": o.test for o in a.observations}
    q.update({f"edge/{e.source}/{e.target}": e.test for e in a.edges})
    if a.photogrammetry is not None:
        q.update({f"photo/{p.name}": p.test for p in a.photogrammetry.residuals})
    return q


def _exact(case, full, **kw):
    """The exact test of one observation of each kind present (left out, adjusted again)."""
    out = {}
    scales = lambda b: {k: c.weight_scale for k, c in b.classes.items()}  # noqa: E731
    if case["edges"]:
        b = _adjust(dict(case, edges=list(case["edges"][1:])), **dict(kw))
        out["edge 0"] = edge_prediction_test(b, case["edges"][0], scales(b).get("edges", 1.0))
    obs = case["markers"].observations
    cone = next(i for i, o in enumerate(obs) if o.kind != "sticker")
    # a sticker of scan b (moved by a large rotation in the moved-frame test: its normal must turn with it)
    sticker = next((i for i, o in enumerate(obs) if o.kind == "sticker" and o.scan == "b"), None)
    for label, i in (("a cone", cone),) + ((("a sticker", sticker),) if case["photo"] is not None else ()):
        o = obs[i]
        b = _adjust(dict(case, markers=replace(case["markers"], observations=obs[:i] + obs[i + 1:])), **dict(kw))
        k = next(k for k in full.kinds if isinstance(k, MarkerObservation) and (k.scan, k.marker) == (o.scan, o.marker))
        photo = next((p for p in b.kinds if isinstance(p, PhotogrammetryObservations) and p.k), None)
        point = None
        if case["photo"] is not None and o.marker in case["photo"].markers:
            j = case["photo"].markers.index(o.marker)
            point = (case["photo"].xyz[j], case["photo"].covariance[3 * j : 3 * j + 3, 3 * j : 3 * j + 3])
        out[label] = k.prediction_test(b.solution, scales(b), photo, point)
    return out


# Measured differences, all old behaviour (the same before the common form; decisions D55), far below a
# frame mistake (the photogrammetry weight not turned gave 56 µm, D42):
# - cones alone: none (1e-12 mm);
# - another reference with stickers / photogrammetry: relative poses ≈ 0.07 µm, covariances ≈ 0.1 %
#   (a marker's Jacobian takes the scan's side at the observation and the marker's at its estimate, so a
#   common motion of everything is not exactly free while residuals remain);
# - edges about an origin 5 m away: relative poses ≈ 0.26 µm, covariances ≈ 0.14 % (the edge's
#   Jacobian leaves out the log's own Jacobian, which matters more as the twist's translation grows).
TOL = dict(rotation=1e-7, translation_mm=5e-4, cov=1e-2, chi2=2e-2)


@pytest.fixture(scope="module", params=["cones", "stickers", "edges", "photogrammetry"])
def adjustments_in_different_frames(request):
    case = _kinds()[request.param]
    return case, [(label, _adjust(case, **dict(options)), options) for label, options in _frames(case)]


def test_relative_poses_are_frame_invariant(adjustments_in_different_frames):
    """Relative poses are invariant to the frame."""
    _, results = adjustments_in_different_frames
    _, reference, _ = results[0]
    for label, adjustment, _ in results[1:]:
        for first, second in (("a", "b"), ("b", "c"), ("a", "c")):
            pose = _relative(adjustment, first, second)
            previous = _relative(reference, first, second)
            np.testing.assert_allclose(pose[:3, :3], previous[:3, :3], atol=TOL["rotation"], err_msg=label)
            np.testing.assert_allclose(pose[:3, 3], previous[:3, 3], atol=TOL["translation_mm"], err_msg=label)


def test_relative_covariances_ignore_frame(adjustments_in_different_frames):
    """Relative covariances are invariant to the frame."""
    _, results = adjustments_in_different_frames
    _, reference, _ = results[0]
    for label, adjustment, _ in results[1:]:
        for first, second in (("a", "b"), ("b", "c"), ("a", "c")):
            covariance = _relative_covariance(adjustment, first, second)
            previous = _relative_covariance(reference, first, second)
            tolerance = TOL["cov"]
            np.testing.assert_allclose(covariance, previous, rtol=tolerance,
                                       atol=tolerance * np.abs(previous).max(), err_msg=label)


def test_quick_diagnostics_ignore_frame(adjustments_in_different_frames):
    """Quick diagnostics are invariant to the frame."""
    _, results = adjustments_in_different_frames
    _, reference, _ = results[0]
    original = _quick(reference)
    assert any(test is not None for test in original.values())
    for label, adjustment, _ in results[1:]:
        quick = _quick(adjustment)
        assert quick.keys() == original.keys()
        for key, previous in original.items():
            test = quick[key]
            assert (test is None) == (previous is None), (label, key)
            if previous is not None:
                tolerance = TOL["chi2"]
                assert test.chi2 == pytest.approx(previous.chi2, rel=tolerance, abs=tolerance), (label, key)
                assert test.dof == previous.dof, (label, key)


def test_exact_diagnostics_ignore_frame(adjustments_in_different_frames):
    """Exact diagnostics are invariant to the frame."""
    case, results = adjustments_in_different_frames
    _, reference, settings = results[0]
    original = _exact(case, reference, **dict(settings))
    assert all(test is not None for test in original.values())
    for label, adjustment, settings in results[1:]:
        for key, test in _exact(case, adjustment, **dict(settings)).items():
            previous = original[key]
            tolerance = TOL["chi2"]
            assert test.chi2 == pytest.approx(previous.chi2, rel=tolerance, abs=tolerance), (label, key)
            assert test.dof == previous.dof, (label, key)


# --------------------------------------------------------------------------- each scan's own frame moved


def _move_scans(case, D: dict):
    """The same survey with scan s's exported frame moved by D[s] (x' = D x): its points and normals,
    the edges' transforms and information (target frame about its origin). Scan a (fixed) is not moved,
    so the common frame and the photogrammetry's start stay."""
    from cloudet.register.adjust import PairEdge

    def moved_obs(o):
        M = D.get(o.scan, np.eye(4))
        R = M[:3, :3]

        def pt(x):
            return None if x is None else tuple(R @ np.asarray(x, float) + M[:3, 3])

        return replace(o, xyz=pt(o.xyz), face_xyz=pt(o.face_xyz), xyz_detect=pt(o.xyz_detect),
                       normal=None if o.normal is None else tuple(R @ np.asarray(o.normal, float)))

    markers = replace(case["markers"], observations=[moved_obs(o) for o in case["markers"].observations])
    edges = []
    for e in case["edges"]:
        Ds, Dt = D.get(e.source, np.eye(4)), D.get(e.target, np.eye(4))
        B = np.zeros((6, 6))
        B[:3, :3] = B[3:, 3:] = Dt[:3, :3]  # a twist about the origin, in the target's frame, turned with it
        p = np.asarray(e.information_origin)
        edges.append(PairEdge(e.source, e.target, Dt @ e.transform @ np.linalg.inv(Ds), B @ e.information @ B.T,
                              information_origin=tuple(Dt[:3, :3] @ p + Dt[:3, 3])))
    return dict(case, markers=markers, edges=edges)


@pytest.mark.parametrize("kind", ["cones", "stickers", "edges", "photogrammetry"])
def test_per_scan_frame_shift_is_invariant(kind):
    """Large rotations and shifts of the scans' own frames (the frames really differ, unlike the
    synthetic survey's 0.03°): every relative pose (brought back) and every quick and exact test
    stays. A Jacobian taken in the wrong scan's frame or a normal not turned with its scan shows.

    Moving one scans own frame changes nothing.
    """
    from tests.support.photo_network_testbed import TRUE_POSES

    from cloudet.core.se3 import make_transform, so3_exp

    case = _kinds()[kind]
    D = {"b": make_transform(so3_exp([0.6, -0.9, 0.4]), [3000.0, -1200.0, 800.0]),
         "c": make_transform(so3_exp([-1.1, 0.3, 0.8]), [-2500.0, 900.0, 4000.0])}
    moved = _move_scans(case, D)
    start = {s: T @ np.linalg.inv(D.get(s, np.eye(4))) for s, T in TRUE_POSES.items()}  # near the answer
    a0 = _adjust(case, scans=case["scans"])
    a1 = _adjust(moved, scans=case["scans"], initial_transforms=start)
    for s1, s2 in (("a", "b"), ("b", "c"), ("a", "c")):
        back = np.linalg.inv(D.get(s1, np.eye(4))) @ _relative(a1, s1, s2) @ D.get(s2, np.eye(4))
        np.testing.assert_allclose(back[:3, :3], _relative(a0, s1, s2)[:3, :3], atol=TOL["rotation"])
        np.testing.assert_allclose(back[:3, 3], _relative(a0, s1, s2)[:3, 3], atol=TOL["translation_mm"])
    q0, q1 = _quick(a0), _quick(a1)
    assert q0.keys() == q1.keys()
    for key, t0 in q0.items():
        if t0 is not None:
            assert q1[key].chi2 == pytest.approx(t0.chi2, rel=TOL["chi2"], abs=TOL["chi2"]) and q1[key].dof == t0.dof, key
    e0 = _exact(case, a0, scans=case["scans"])
    e1 = _exact(moved, a1, scans=case["scans"], initial_transforms=start)
    for key, t0 in e0.items():
        assert e1[key].chi2 == pytest.approx(t0.chi2, rel=TOL["chi2"], abs=TOL["chi2"]) and e1[key].dof == t0.dof, key
