"""Faces from the photogrammetry's stickers (stage 2, §1)."""

from __future__ import annotations

import numpy as np

from cloudet.data.store import CloudetSettings
from cloudet.register.face_gap import Crop
from cloudet.measure.sticker_faces import extract_group, face_name, sticker_groups
from cloudet.register.plane_levels import split_by_height


def test_groups_and_names():
    g = sticker_groups(["ZBOXU11", "ZBOXU12", "ZBL1D11", "ZBL1D21", "ZBOXU3", "odd"])
    assert g == {"ZBL1D": ["ZBL1D11", "ZBL1D21"], "ZBOXU": ["ZBOXU3", "ZBOXU11", "ZBOXU12"]}
    assert face_name("ZBOXU") == "BOX_U" and face_name("ZBL1D") == "BL1_D" and face_name("ZFRD") == "FR_D"


def test_stickers_on_two_levels_are_two_faces():
    rng = np.random.default_rng(1)
    low = np.c_[rng.uniform(0, 300, (5, 2)), rng.normal(0, 0.1, 5)]
    high = np.c_[rng.uniform(0, 300, (4, 2)), 25 + rng.normal(0, 0.1, 4)]
    parts = split_by_height(np.vstack([low, high]))
    assert sorted(map(sorted, (p.tolist() for p in parts))) == [[0, 1, 2, 3, 4], [5, 6, 7, 8]]
    assert len(split_by_height(low)) == 1


def _scene(rng):
    """The face z = 0 seen by a (x < −100) and b (x > 100), nothing between (a blind spot); stickers
    (points 0.285 above it) on both parts; a plate at z = 20 with three stickers of the same group."""
    def patch(x0, x1, z, n):
        return np.c_[rng.uniform(x0, x1, n), rng.uniform(-150, 150, n), z + rng.normal(0, 0.01, n)]
    clouds = {"a": np.vstack([patch(-400, -100, 0.0, 150_000)]),
              "b": np.vstack([patch(100, 400, 0.0, 150_000), patch(150, 350, 20.0, 60_000)])}
    pts = {f"ZTU{11 + i}": np.array([x, y, 0.285]) for i, (x, y) in enumerate([(-300, -80), (-200, 90), (-150, 0),
                                                                              (200, -90), (300, 60)])}
    pts.update({f"ZTU{21 + i}": np.array([x, y, 20.285]) for i, (x, y) in enumerate([(200, 0), (300, -60), (250, 80)])})
    return clouds, {k: (v, 0.01 * np.eye(3)) for k, v in pts.items()}


def _reader(clouds):
    def read(scan, origin, n, u, v, us, vs, band):
        X = clouds[scan]
        r = X - origin
        m = (np.abs(r @ n) <= band) & (r @ u >= us[0]) & (r @ u <= us[1]) & (r @ v >= vs[0]) & (r @ v <= vs[1])
        idx = np.flatnonzero(m)
        return Crop(scan, np.asarray(origin, float), 0.0, X[idx].astype(np.float32), idx)
    return read


def test_a_face_cut_by_a_blind_spot_is_one_face_from_its_stickers_and_a_level_above_is_another():
    rng = np.random.default_rng(2)
    clouds, points = _scene(rng)
    T = {"a": np.eye(4), "b": np.eye(4)}
    for s in T:  # the scanners above the face (their normals point up)
        T[s] = np.eye(4)
    res = extract_group(None, "ZTU", sorted(points), transforms=T, points=points,
                        detection=CloudetSettings().detection, read=_reader(clouds))
    assert res.split and len(res.parts) == 2 and "different heights" in res.note
    low, high = sorted(res.parts, key=lambda p: len(p.stickers), reverse=True)
    assert low.name == "T_U_1" and set(low.stickers) == {f"ZTU{11 + i}" for i in range(5)}
    assert set(low.members) == {"a", "b"}  # both parts of the cut face, one face
    for s, m in low.members.items():
        pts = clouds[s][m.indices]
        assert np.abs(pts[:, 2]).max() < 0.1  # the face's points only, not the plate's
        for name in low.stickers:  # nothing within 12 mm of a sticker's centre
            c = points[name][0]
            assert np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]).min() >= 12.0
    assert set(high.members) == {"b"} and abs(np.median(clouds["b"][high.members["b"].indices][:, 2]) - 20) < 0.1


def test_the_side_stickers_stand_out_to_comes_from_their_observations(tmp_path):
    """D77: the dot top is the face point plus its offset along the normal (xyz − face_xyz), turned by the
    scan's transform; unmatched stickers give no side."""
    from cloudet.data.markers import MarkerSet, Observation, save_markers
    from cloudet.data.photogrammetry import MatchPair, MatchResult, Similarity, save_matches
    from cloudet.measure.sticker_faces import outward_normal

    (tmp_path / "registration").mkdir()
    obs = [Observation("a", "S1", (0.0, 0.0, -0.3), kind="sticker", normal=(0.0, 0.0, -1.0), offset_mm=0.3,
                       face_xyz=(0.0, 0.0, 0.0)),  # its face below the plate: stands out to −z
           Observation("b", "S2", (10.0, 0.0, 0.3), kind="sticker", normal=(0.0, 0.0, 1.0))]
    save_markers(tmp_path, MarkerSet(obs))
    save_matches(tmp_path, MatchResult(Similarity(np.eye(3), np.zeros(3)), [MatchPair("Z1", "S1"), MatchPair("Z2", "S2")],
                                       tolerance_mm=2.0))
    T = {"a": np.eye(4), "b": np.diag([1.0, -1.0, -1.0, 1.0])}  # b turned 180° about x: its +z is −z
    np.testing.assert_allclose(outward_normal(tmp_path, ["Z1", "Z2"], T), [0, 0, -1.0], atol=1e-12)
    assert outward_normal(tmp_path, ["Z9"], T) is None


def test_the_side_from_the_detector_shape_away_from_its_stickers_centroid():
    """D86: a box detector ZBX with stickers on its L (x = 0), R (x = 100) and U (z = 50) faces: each face's
    stickers stand out away from the centroid of all of the detector's stickers; a face of a detector with no
    other face's stickers has no side."""
    from cloudet.measure.sticker_faces import shape_outward

    pts = {}
    for i, (y, z) in enumerate([(0, 0), (80, 10), (40, 40)]):
        pts[f"ZBXL1{i}"] = np.array([0.0, y, z])
        pts[f"ZBXR1{i}"] = np.array([100.0, y, z])
        pts[f"ZBXU1{i}"] = np.array([20.0 + 30 * i, y, 50.0])
    np.testing.assert_allclose(shape_outward([f"ZBXL1{i}" for i in range(3)], pts), [-1, 0, 0], atol=1e-9)
    np.testing.assert_allclose(shape_outward([f"ZBXR1{i}" for i in range(3)], pts), [1, 0, 0], atol=1e-9)
    np.testing.assert_allclose(shape_outward([f"ZBXU1{i}" for i in range(3)], pts), [0, 0, 1], atol=1e-9)
    lone = {f"ZQQD1{i}": np.array([float(i), 2.0 * i * i, 0.0]) for i in range(3)}
    assert shape_outward(list(lone), lone) is None
