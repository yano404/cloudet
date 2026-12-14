"""Orient a face from its photogrammetry stickers."""

import numpy as np

from cloudet.measure.sticker_orientation import object_outward, sticker_outward


def test_outward_uses_rotated_observations():
    """the dot top is the face point plus its offset along the normal (xyz − face_xyz), turned by the
    scan's transform; unmatched stickers give no side.

    Outward uses observations rotated to a common frame.
    """
    from cloudet.data.markers import MarkerSet, Observation
    from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity

    obs = [Observation("a", "S1", (0.0, 0.0, -0.3), kind="sticker", normal=(0.0, 0.0, -1.0), offset_mm=0.3,
                       face_xyz=(0.0, 0.0, 0.0)),  # its face below the plate: stands out to −z
           Observation("b", "S2", (10.0, 0.0, 0.3), kind="sticker", normal=(0.0, 0.0, 1.0))]
    markers = MarkerSet(obs)
    matches = MatchResult(Similarity(np.eye(3), np.zeros(3)), [MatchPair("Z1", "S1"), MatchPair("Z2", "S2")],
                                       tolerance_mm=2.0)
    T = {"a": np.eye(4), "b": np.diag([1.0, -1.0, -1.0, 1.0])}  # b turned 180° about x: its +z is −z
    np.testing.assert_allclose(sticker_outward(["Z1", "Z2"], T, matches, markers), [0, 0, -1.0], atol=1e-12)
    assert sticker_outward(["Z9"], T, matches, markers) is None


def test_outward_faces_away_from_centroid():
    """A box ZBX with stickers on its L (x = 0), R (x = 100) and U (z = 50) faces: each face's
    stickers stand out away from the centroid of all of the object's stickers; a face of an object with no
    other face's stickers has no side.

    The outward side points away from the object centroid.
    """

    pts = {}
    for i, (y, z) in enumerate([(0, 0), (80, 10), (40, 40)]):
        pts[f"ZBXL1{i}"] = np.array([0.0, y, z])
        pts[f"ZBXR1{i}"] = np.array([100.0, y, z])
        pts[f"ZBXU1{i}"] = np.array([20.0 + 30 * i, y, 50.0])
    np.testing.assert_allclose(object_outward([f"ZBXL1{i}" for i in range(3)], pts, pts), [-1, 0, 0], atol=1e-9)
    np.testing.assert_allclose(object_outward([f"ZBXR1{i}" for i in range(3)], pts, pts), [1, 0, 0], atol=1e-9)
    np.testing.assert_allclose(object_outward([f"ZBXU1{i}" for i in range(3)], pts, pts), [0, 0, 1], atol=1e-9)
    lone = {f"ZQQD1{i}": np.array([float(i), 2.0 * i * i, 0.0]) for i in range(3)}
    assert object_outward(list(lone), lone, lone) is None


def test_ignores_unassigned_point():
    face = {"one": [0, 0, 0], "two": [100, 0, 0], "three": [0, 100, 0]}
    owned = (*face, "back")
    points = {**face, "back": [0, 0, -100], "unassigned": [0, 0, 1000]}
    np.testing.assert_allclose(object_outward(face, owned, points), [0, 0, 1])
