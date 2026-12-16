"""A device position shares a pose, not a point cloud or an observation row."""

from dataclasses import replace
import json

import numpy as np
import pytest

from cloudet.data.formats import MARKERS, REFERENCES, SCANS, store_payload
from cloudet.data.markers import MarkerSet, Observation, load_markers, markers_path, save_markers
from cloudet.data.observation_ownership import resolve_position_cones
from cloudet.data.pose_files import read_pose_snapshot
from cloudet.data.records import UnsupportedRecord
from cloudet.data.references import RefObservation, RefPoint, References, references_path, save_references
from cloudet.data.registration_files import covariance_path, load_registration, registration_dir
from cloudet.data.scans import DevicePosition, Scan, ScanSet, load_scans, save_scans, scans_path
from cloudet.data.settings import PositionRegistrationParams, RegistrationParams
from cloudet.register.adjust import AdjustOptions, PairEdge, adjust
from cloudet.register.polyworks_cones import (
    apply_mappings,
    propose_polyworks_mappings,
    read_polyworks_cones,
)
from cloudet.register.reference_points import apply_polyworks_cones, load_reference_points, save_reference_points
from cloudet.register.results import RegistrationResult, registration_doc, save_registration


@pytest.fixture
def shared_position(tmp_path):
    position = DevicePosition("second", "位置 2")
    scans = ScanSet([Scan("scan_1", "a.ply", fixed=True), Scan("scan_2a", "b.ply", position_id=position.id),
                     Scan("scan_2b", "c.ply", position_id=position.id)], (position,))
    save_scans(tmp_path, scans)
    transform = np.eye(4)
    transform[:3, 3] = [1, 2, 3]
    ties = [PairEdge("scan_2a", "scan_1", transform, np.eye(6)),
            PairEdge("scan_2a", "scan_2b", transform, np.eye(6) * 100)]
    return scans, transform, adjust(scans, edges=ties)


def test_catalog_keeps_shared_membership(tmp_path, shared_position):
    scans, _, _ = shared_position
    assert load_scans(tmp_path) == scans


@pytest.mark.parametrize("name", ["Old name", ""])
def test_current_writers_refuse_retired_position_fields(tmp_path, name):
    position = DevicePosition("left", "Left arm")
    scans = ScanSet([Scan("a", "a.ply", position_id=position.id)], (position,))
    marker = Observation("a", "Cone", (1., 2., 3.), position_id=position.id)
    reading = RefObservation("a", (1., 2., 3.), position_id=position.id)
    save_scans(tmp_path, scans)
    save_markers(tmp_path, MarkerSet([marker]))
    save_references(tmp_path, References([RefPoint("Cone", observations=[reading])]))
    records = (
        (scans_path(tmp_path), SCANS, lambda body: body["scans"][0]),
        (markers_path(tmp_path), MARKERS, lambda body: body["observations"][0]),
        (references_path(tmp_path), REFERENCES, lambda body: body["points"][0]["observations"][0]),
    )
    for path, kind, find in records:
        before = path.read_bytes()
        body = json.loads(before)["body"]
        find(body)["position"] = name
        with pytest.raises(UnsupportedRecord, match="current format requires position IDs"):
            store_payload(path, kind, body, root=tmp_path)
        assert path.read_bytes() == before


@pytest.mark.parametrize("alias", ["", "Retired label"])
def test_position_catalogue_refuses_legacy_alias(tmp_path, alias):
    scans = ScanSet([Scan("a", "a.ply", position_id="left")], (DevicePosition("left", "West"),))
    path = save_scans(tmp_path, scans)
    original = path.read_bytes()
    document = json.loads(original)
    assert "legacy_name" not in document["body"]["positions"][0]
    document["body"]["positions"][0]["legacy_name"] = alias
    with pytest.raises(UnsupportedRecord, match="unsupported legacy_name"):
        store_payload(path, SCANS, document["body"], root=tmp_path)
    assert path.read_bytes() == original

    path.write_text(json.dumps(document))
    saved = path.read_bytes()
    with pytest.raises(UnsupportedRecord, match="unsupported legacy_name"):
        load_scans(tmp_path)
    assert path.read_bytes() == saved


def test_shared_position_has_one_pose(shared_position):
    """Scans at one position get the same pose."""
    _, expected, adjustment = shared_position
    np.testing.assert_allclose(adjustment.transforms["scan_2a"], expected, atol=1e-10)
    np.testing.assert_array_equal(adjustment.transforms["scan_2a"], adjustment.transforms["scan_2b"])


def test_shared_position_has_one_covariance(shared_position):
    """Scans at one position get the same covariance block."""
    _, _, adjustment = shared_position
    assert adjustment.scan_columns["scan_2a"] == adjustment.scan_columns["scan_2b"]
    assert adjustment.covariance.shape == (6, 6)


def test_same_position_overlap_is_excluded(shared_position):
    """Overlap within one position is left out."""
    _, _, adjustment = shared_position
    assert [(edge.source, edge.target) for edge in adjustment.edges] == [("scan_2a", "scan_1")]


def test_saved_solution_records_membership(shared_position):
    """Saved solution describes the position membership."""
    _, _, adjustment = shared_position
    doc = registration_doc(RegistrationResult(adjustment, RegistrationParams(), {}))
    assert doc["device_positions"] == {"scan_2a": "second", "scan_2b": "second"}


def test_shared_position_rejects_a_different_saved_pose(tmp_path, shared_position):
    _, _, adjustment = shared_position
    result = RegistrationResult(adjustment, RegistrationParams(), {})
    registration_dir(tmp_path).mkdir()
    path = save_registration(tmp_path, result)
    stored = read_pose_snapshot(tmp_path).registration
    assert stored["transforms"]["scan_2a"] == stored["transforms"]["scan_2b"]
    before = path.read_bytes()
    document = json.loads(before)
    document["body"]["transforms"]["scan_2b"][0][3] += 1.0
    damaged = json.dumps(document).encode()
    path.write_bytes(damaged)

    with pytest.raises(ValueError, match="different poses at the same device position"):
        read_pose_snapshot(tmp_path)
    assert path.read_bytes() == damaged


def test_shared_position_save_refuses_a_different_pose(tmp_path, shared_position):
    _, _, adjustment = shared_position
    result = RegistrationResult(adjustment, RegistrationParams(), {})
    registration_dir(tmp_path).mkdir()
    path = save_registration(tmp_path, result)
    before = path.read_bytes()
    covariance = covariance_path(tmp_path)
    prior_covariance = covariance.read_bytes()
    moved = adjustment.transforms["scan_2b"].copy()
    moved[0, 3] += 1.0
    transforms = {**adjustment.transforms, "scan_2b": moved}
    damaged = replace(result, adjustment=replace(adjustment, transforms=transforms))

    with pytest.raises(ValueError, match="different poses at the same device position"):
        save_registration(tmp_path, damaged)
    assert path.read_bytes() == before
    assert covariance.read_bytes() == prior_covariance


@pytest.fixture
def imported_cones(tmp_path):
    scans = ScanSet([Scan("scan_1a", "a.ply", fixed=True),
                     Scan("scan_1b", "b.ply"), Scan("scan_7", "c.ply")])
    save_scans(tmp_path, scans)
    save_markers(tmp_path, MarkerSet([Observation("scan_1b", "T2", (0, 0, 0), use=False, sigma_mm=.02)]))
    paths = [tmp_path / name for name in ("markers_位置 1.txt", "markers_位置 7 (3).txt", "markers_位置 15.txt")]
    for path, text in zip(paths, ("P1-T2,1,2,3", "P7-T2,4,5,6", "P15-T9,7,8,9")):
        path.write_text(text + "\r\n", encoding="utf-8-sig")
    proposals = propose_polyworks_mappings(paths, scans)
    scans, bound = apply_mappings(scans, proposals)
    plan = read_polyworks_cones(bound, scans)
    save_scans(tmp_path, scans)
    state = load_reference_points(tmp_path)
    save_reference_points(tmp_path, apply_polyworks_cones(state.references, plan.observations, scans),
                          based_on=state.based_on)
    return scans, proposals, plan, load_markers(tmp_path)


def test_polyworks_suggests_position_members(imported_cones):
    """Polyworks suggests both scans at the same position."""
    _, proposals, plan, _ = imported_cones
    assert proposals[0].scan_ids == ("scan_1a", "scan_1b")
    assert "scan_1a, scan_1b" in plan.files[0]


def test_unmatched_cone_excluded_from_fit(imported_cones):
    """An unmatched cone position is listed without observations for the fit."""
    scans, proposals, plan, markers = imported_cones
    assert proposals[2].scan_ids == ()
    assert len(plan.observations) == 3
    assert "位置 15" in plan.notices[0]
    assert not scans.members(markers.observations[2].position_id)
    assert len(resolve_position_cones(markers, scans).observations) == 2


def test_unassigned_scan_does_not_get_cones(imported_cones):
    """Cones do not silently attach to a scan without position ids."""
    scans, _, plan, _ = imported_cones
    unlinked = ScanSet([replace(scan, position_id="") for scan in scans])
    assert not list(resolve_position_cones(MarkerSet(plan.observations), unlinked))


def test_reimport_preserves_cone_metadata(imported_cones):
    """Import updates the cone without losing its source or use."""
    scans, _, _, markers = imported_cones
    first, seventh, _ = markers.observations
    assert first.scan == "scan_1a"
    assert first.position_id == scans.get("scan_1a").position_id
    assert first.xyz == (1, 2, 3)
    assert not first.use
    assert first.sigma_mm == .02
    assert "P1-T2" in first.source
    assert seventh.scan == "scan_7"
    assert seventh.position_id == scans.get("scan_7").position_id
    assert seventh.xyz == (4, 5, 6)
    assert seventh.sigma_mm == .017


def test_disabled_scan_leaves_cone_to_peer(imported_cones):
    """A disabled scan leaves the cone with its other position member."""
    scans, _, _, markers = imported_cones
    alternate = replace(scans, scans=[replace(scan, enabled=False) if scan.id == "scan_1a" else scan for scan in scans])
    assert resolve_position_cones(markers, alternate).observations[0].scan == "scan_1b"


@pytest.fixture(scope="module")
def estimated_cone_shift():
    position = DevicePosition("moving-position", "device B")
    scans = ScanSet([Scan("ref", "a.ply", fixed=True), Scan("moving", "b.ply", position_id=position.id),
                     Scan("other", "c.ply")], (position,))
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
    fitted = adjust(scans, ms, edges, options=AdjustOptions(cone_position_shifts=True))
    return scans, shift, edge, base, fitted


def test_shift_only_eligible_positions(estimated_cone_shift):
    """Only the eligible position can shift its cones."""
    _, shift, edge, _, fitted = estimated_cone_shift
    assert set(fitted.cone_shifts) == {"moving"}
    np.testing.assert_allclose(fitted.cone_shifts["moving"]["b_mm"], shift, atol=1e-9)
    np.testing.assert_allclose(fitted.transforms["moving"], edge, atol=1e-9)

def test_pose_covariance_marginalizes_shift(estimated_cone_shift):
    """Pose covariance marginalises the cone shift."""
    _, _, _, base, fitted = estimated_cone_shift
    assert np.trace(fitted.scan_covariance("moving")) > np.trace(base.scan_covariance("moving"))
    assert fitted.solution.Ninv.shape[0] == fitted.covariance.shape[0] + 3

def test_saved_solution_records_cone_shift(tmp_path, estimated_cone_shift):
    """Saved solution contains the cone shift diagnostics."""
    scans, _, _, _, fitted = estimated_cone_shift
    save_scans(tmp_path, scans)
    p = PositionRegistrationParams(cone_position_shifts=True, variance_components=False)
    (tmp_path / "registration").mkdir()
    save_registration(tmp_path, RegistrationResult(fitted, p, {}))

    doc = load_registration(tmp_path)
    assert doc["params"]["cone_position_shifts"]
    assert doc["cone_shifts"]["moving"]["direction_sigma_mm"] > 0
    assert doc["cone_shifts"]["moving"]["p"] == pytest.approx(fitted.cone_shifts["moving"]["p"])


def test_confirmed_positions_keep_shared_fit():
    """Confirming positions preserves the shared registration."""
    positions = (DevicePosition("left", "位置 1"), DevicePosition("right", "位置 7"))
    initial = ScanSet([Scan("scan_1a", "a.ply", fixed=True, position_id="left"),
                       Scan("scan_1b", "b.ply", position_id="left"), Scan("scan_7", "c.ply")], positions)
    confirmed = replace(initial, scans=[*initial.scans[:2], replace(initial.scans[2], position_id="right")])
    shift = np.array([1., 2., 3.])
    edge = np.eye(4)
    edge[:3, 3] = shift
    points = [(1., 0., 0.), (0., 2., 0.), (0., 0., 3.), (2., 4., 8.)]
    old = []
    new = []
    for n, point in enumerate(points):
        old.extend([Observation("scan_1a", f"T{n}", point), Observation("scan_7", f"T{n}", tuple(point - shift))])
        new.extend([replace(old[-2], position_id="left"), replace(old[-1], position_id="right")])
    edges = [PairEdge("scan_7", "scan_1b", edge, np.eye(6))]
    before = adjust(initial, MarkerSet(old, sigma_mm=.02), edges)
    after = adjust(confirmed, resolve_position_cones(MarkerSet(new, sigma_mm=.02), confirmed), edges)
    assert before.converged and after.converged
    for sid in confirmed.ids():
        np.testing.assert_array_equal(after.transforms[sid], before.transforms[sid])
