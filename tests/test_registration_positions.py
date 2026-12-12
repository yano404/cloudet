"""A device position shares a pose, not a point cloud or an observation row."""

from dataclasses import replace

import numpy as np
import pytest

from cloudet.register.reference_points import apply_polyworks_cones, load_reference_points, save_reference_points
from cloudet.data.settings import PositionRegistrationParams, RegistrationParams
from cloudet.register.adjust import AdjustOptions, PairEdge, adjust
from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
from cloudet.data.observation_ownership import resolve_position_cones
from cloudet.register.polyworks_cones import (
    apply_mappings,
    propose_polyworks_mappings,
    read_polyworks_cones,
)
from cloudet.register.results import RegistrationResult, registration_doc, save_registration
from cloudet.data.scans import Scan, ScanSet, load_scans, save_scans


def test_two_scans_share_one_free_pose_and_its_covariance(tmp_path):
    scans = ScanSet([Scan("scan_1", "a.ply", fixed=True), Scan("scan_2a", "b.ply", position="位置 2"),
                     Scan("scan_2b", "c.ply", position="位置 2")])
    save_scans(tmp_path, scans)
    assert load_scans(tmp_path) == scans
    transform = np.eye(4)
    transform[:3, 3] = [1, 2, 3]
    ties = [PairEdge("scan_2a", "scan_1", transform, np.eye(6)),
            PairEdge("scan_2a", "scan_2b", transform, np.eye(6) * 100)]
    a = adjust(scans, edges=ties)
    np.testing.assert_allclose(a.transforms["scan_2a"], transform, atol=1e-10)
    np.testing.assert_array_equal(a.transforms["scan_2a"], a.transforms["scan_2b"])
    assert a.scan_columns["scan_2a"] == a.scan_columns["scan_2b"]
    assert a.covariance.shape == (6, 6)
    assert [(e.source, e.target) for e in a.edges] == [("scan_2a", "scan_1")]
    assert registration_doc(RegistrationResult(a, RegistrationParams(), {}))["device_positions"] == {
        "scan_2a": "位置 2", "scan_2b": "位置 2"}


def test_polyworks_import_replaces_at_position_and_preserves_the_probe_id(tmp_path):
    scans = ScanSet([Scan("scan_1a", "a.ply", fixed=True),
                     Scan("scan_1b", "b.ply"), Scan("scan_7", "c.ply")])
    save_scans(tmp_path, scans)
    save_markers(tmp_path, MarkerSet([Observation("scan_1b", "T2", (0, 0, 0), use=False, sigma_mm=.02)]))
    paths = [tmp_path / name for name in ("markers_位置 1.txt", "markers_位置 7 (3).txt", "markers_位置 15.txt")]
    for path, text in zip(paths, ("P1-T2,1,2,3", "P7-T2,4,5,6", "P15-T9,7,8,9")):
        path.write_text(text + "\r\n", encoding="utf-8-sig")
    proposals = propose_polyworks_mappings(paths, scans)
    assert proposals[0].scan_ids == ("scan_1a", "scan_1b")
    assert proposals[2].scan_ids == ()
    scans, bound = apply_mappings(scans, proposals)
    plan = read_polyworks_cones(bound, scans)
    assert not list(resolve_position_cones(MarkerSet(plan.observations), ScanSet([replace(s, position_id="") for s in scans])))

    save_scans(tmp_path, scans)
    assert len(plan.observations) == 3 and "位置 15" in plan.notices[0]
    assert "scan_1a, scan_1b" in plan.files[0]
    state = load_reference_points(tmp_path)
    save_reference_points(tmp_path, apply_polyworks_cones(state.references, plan.observations, scans),
                          based_on=state.based_on)
    markers = load_markers(tmp_path)
    first, seventh, orphan = markers.observations
    assert not scans.members(orphan.position_id)
    assert len(resolve_position_cones(markers, scans).observations) == 2
    assert first.scan == "scan_1a" and first.position_id == scans.get("scan_1a").position_id and first.xyz == (1, 2, 3)
    assert not first.use and first.sigma_mm == .02 and "P1-T2" in first.source
    assert seventh.scan == "scan_7" and seventh.position_id == scans.get("scan_7").position_id and seventh.xyz == (4, 5, 6)
    assert seventh.sigma_mm == .017
    alternate = replace(scans, scans=[replace(s, enabled=False) if s.id == "scan_1a" else s for s in scans])
    assert resolve_position_cones(markers, alternate).observations[0].scan == "scan_1b"


def test_m1_estimates_only_eligible_cone_shift_and_marginalises_it(tmp_path):
    scans = ScanSet([Scan("ref", "a.ply", fixed=True), Scan("moving", "b.ply", position="device B"),
                     Scan("other", "c.ply")])
    save_scans(tmp_path, scans)
    edge = np.eye(4)
    edges = [PairEdge(s, "ref", edge, np.eye(6) * 1e4) for s in ("moving", "other")]
    tetra = np.array([[0., 0., 0.], [10., 0., 0.], [0., 20., 0.], [0., 0., 30.]])
    shift = np.array([.2, -.1, .15])
    obs = []
    for i, xyz in enumerate(np.vstack((tetra, tetra + 15))):
        obs.append(Observation("ref" if i < 4 else "other", f"T{i}", tuple(xyz)))
        obs.append(Observation("moving", f"T{i}", tuple(xyz + shift)))
    ms = MarkerSet(obs, sigma_mm=.02)
    base = adjust(scans, ms, edges)
    m1 = adjust(scans, ms, edges, options=AdjustOptions(cone_position_shifts=True))
    assert set(m1.cone_shifts) == {"moving"}
    np.testing.assert_allclose(m1.cone_shifts["moving"]["b_mm"], shift, atol=1e-9)
    np.testing.assert_allclose(m1.transforms["moving"], edge, atol=1e-9)
    assert np.trace(m1.scan_covariance("moving")) > np.trace(base.scan_covariance("moving"))
    assert m1.solution.Ninv.shape[0] == m1.covariance.shape[0] + 3
    p = PositionRegistrationParams(cone_position_shifts=True, variance_components=False)
    (tmp_path / "registration").mkdir()
    save_registration(tmp_path, RegistrationResult(m1, p, {}))
    from cloudet.data.registration_files import load_registration

    doc = load_registration(tmp_path)
    assert doc["params"]["cone_position_shifts"]
    assert doc["cone_shifts"]["moving"]["direction_sigma_mm"] > 0
    assert doc["cone_shifts"]["moving"]["p"] == pytest.approx(m1.cone_shifts["moving"]["p"])


def test_confirming_positions_preserves_the_shared_registration():
    legacy = ScanSet([Scan("scan_1a", "a.ply", fixed=True, position="位置 1"),
                      Scan("scan_1b", "b.ply", position="位置 1"), Scan("scan_7", "c.ply")])
    confirmed = ScanSet([*legacy.scans[:2], replace(legacy.scans[2], position="位置 7")])
    shift = np.array([1., 2., 3.])
    edge = np.eye(4)
    edge[:3, 3] = shift
    points = [(1., 0., 0.), (0., 2., 0.), (0., 0., 3.), (2., 4., 8.)]
    old = []
    new = []
    for n, point in enumerate(points):
        old.extend([Observation("scan_1a", f"T{n}", point), Observation("scan_7", f"T{n}", tuple(point - shift))])
        new.extend([replace(old[-2], position="位置 1"), replace(old[-1], position="位置 7")])
    edges = [PairEdge("scan_7", "scan_1b", edge, np.eye(6))]
    before = adjust(legacy, MarkerSet(old, sigma_mm=.02), edges)
    after = adjust(confirmed, resolve_position_cones(MarkerSet(new, sigma_mm=.02), confirmed), edges)
    assert before.converged and after.converged
    for sid in confirmed.ids():
        np.testing.assert_array_equal(after.transforms[sid], before.transforms[sid])
