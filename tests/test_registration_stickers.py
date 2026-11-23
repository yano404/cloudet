"""Sticker circles: fit statistics, markers.json schema, export, per-class weights."""

from __future__ import annotations

import json

import numpy as np
import pytest

from cloudet.core.circle import Circle, marker_circle_stats
from cloudet.registration import (
    MarkerSet,
    Observation,
    Scan,
    ScanSet,
    adjust,
    load_markers,
    merge_stickers,
    save_markers,
    select_features,
    sticker_observations,
)
from cloudet.registration.markers import parse_markers_text
from cloudet.registration.stickers import centre_on_plane
from cloudet.registration.se3 import apply, make_transform, so3_exp

R = 10.16


def _sticker_cloud(rng, center=(5.0, -3.0, 0.0), height=0.3, noise=0.01):
    """Face z=0 with a raised disc (sticker) whose rim is dense; normal +z."""
    face = rng.uniform(-30, 30, size=(6000, 2))
    r = np.linalg.norm(face - np.asarray(center[:2]), axis=1)
    face = face[r > R + 0.3]
    disc = rng.uniform(-R, R, size=(3000, 2))
    disc = disc[np.linalg.norm(disc, axis=1) < R - 0.3] + np.asarray(center[:2])
    th = rng.uniform(0, 2 * np.pi, 800)
    rim = np.c_[np.cos(th), np.sin(th)] * R + np.asarray(center[:2])
    pts = np.vstack([
        np.c_[face, np.zeros(len(face))],
        np.c_[disc, np.full(len(disc), height)],
        np.c_[rim, np.zeros(len(rim))],
    ])
    return pts + rng.normal(scale=noise, size=pts.shape)


def test_marker_circle_stats_center_scatter_and_height():
    rng = np.random.default_rng(0)
    pts = _sticker_cloud(rng)
    c = Circle(center=np.array([5.0, -3.0, 0.0]), normal=np.array([0, 0, 1.0]),
               diameter_mm=2 * R, diameter_fixed=True)
    rim = np.abs(np.linalg.norm(pts[:, :2] - [5.0, -3.0], axis=1) - R) < 0.05
    st = marker_circle_stats(pts, c, rim)
    assert 0 < st["center_sigma_mm"] < 0.005
    assert st["normal_offset_mm"] == pytest.approx(0.3, abs=0.01)


def test_rim_band_selection_takes_height_from_the_group():
    rng = np.random.default_rng(1)
    group = _sticker_cloud(rng)
    group = np.vstack([group, [[5.0, -3.0, 40.0]] * 20])  # other structure above: outside the slab
    c = Circle(center=np.array([5.0, -3.0, 0.0]), normal=np.array([0, 0, 1.0]),
               diameter_mm=2 * R, diameter_fixed=True)
    d = np.linalg.norm(group[:, :2] - [5.0, -3.0], axis=1)
    band = group[np.abs(d - R) < 0.4]  # what a rim selection holds
    rim = np.abs(np.linalg.norm(band[:, :2] - [5.0, -3.0], axis=1) - R) < 0.05
    assert marker_circle_stats(band, c, rim)["normal_offset_mm"] is None
    st = marker_circle_stats(band, c, rim, height_points=group)
    assert st["normal_offset_mm"] == pytest.approx(0.3, abs=0.01)
    assert st["center_sigma_mm"] is not None


def test_marker_circle_stats_without_ring_points_has_no_offset():
    c = Circle(center=np.zeros(3), normal=np.array([0, 0, 1.0]), diameter_mm=2 * R)
    th = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    rim = np.c_[np.cos(th) * R, np.sin(th) * R, np.zeros(50)]
    st = marker_circle_stats(rim, c, np.ones(50, dtype=bool))
    assert st["normal_offset_mm"] is None


def test_observation_schema_roundtrip(tmp_path):
    obs = [
        Observation("scan_1", "T1", (1.0, 2.0, 3.0)),
        Observation("scan_1", "S001", (4.0, 5.0, 6.0), sigma_mm=0.05, kind="sticker",
                    normal=(0.0, 0.0, 2.0), offset_mm=0.31, fit_sigma_mm=0.012),
    ]
    save_markers(tmp_path, MarkerSet(obs, sigma_mm=0.02))
    doc = json.loads((tmp_path / "registration" / "markers.json").read_text())
    assert "class" not in doc["observations"][0]
    assert doc["observations"][1]["class"] == "sticker"
    back = load_markers(tmp_path)
    assert back.observations[0].kind == "cone"
    s = back.observations[1]
    assert (s.kind, s.normal, s.offset_mm, s.fit_sigma_mm) == ("sticker", (0.0, 0.0, 1.0), 0.31, 0.012)
    assert back.classes() == ["cone", "sticker"]


def test_class_column_in_text_and_validation():
    rows = parse_markers_text("scan,marker,x,y,z,class\nscan_1,S1,0,0,0,Sticker\nscan_1,T1,1,1,1,\n")
    assert [o.kind for o in rows] == ["sticker", "cone"]
    with pytest.raises(ValueError, match="class"):
        Observation("scan_1", "X", (0, 0, 0), kind="Bad Name")
    with pytest.raises(ValueError, match="normal"):
        Observation("scan_1", "X", (0, 0, 0), normal=(0, 0, 0))


def _cloudet_project(path, circles):
    (path / "groups").mkdir(parents=True)
    doc = {"group_id": 0, "name": "face", "fit": {"planes": [], "circles": circles}}
    (path / "groups" / "group_000.json").write_text(json.dumps(doc))
    return path


def _cir(i, center, name=None, **extra):
    # height 0 by default: these tests are about names and selection, so the
    # marker point (surface centre) is the circle centre
    d = {"circle_index": i, "center": list(center), "normal": [0, 0, 1], "diameter_mm": 20.32,
         "diameter_fixed": True, "normal_offset_mm": 0.0, **extra}
    if name:
        d["name"] = name
    return d


def test_merge_names_by_label_and_position(tmp_path):
    a = _cloudet_project(tmp_path / "a", [
        _cir(0, (0, 0, 0), "M1", center_sigma_mm=0.01, normal_offset_mm=0.3),
        _cir(1, (500, 0, 0)),
        _cir(2, (0, 800, 0)),
    ])
    b = _cloudet_project(tmp_path / "b", [
        _cir(0, (1.0, 0.5, 0)),          # unnamed, next to M1
        _cir(1, (500.8, 0.2, 0)),        # unnamed, next to scan_a's unnamed one
        _cir(2, (300, 300, 0), "M9"),
    ])
    circles = sticker_observations(a, "scan_a") + sticker_observations(b, "scan_b")
    cones = MarkerSet([Observation("scan_a", "T1", (9, 9, 9)), Observation("scan_b", "S001", (8, 8, 8))],
                      sigma_mm=0.02)
    out = merge_stickers(circles, cones)
    names = {(o.scan, o.note): o.marker for o in out.markers if o.kind == "sticker"}
    assert names[("scan_b", "face/cir0")] == "M1"
    assert names[("scan_a", "face/cir1")] == names[("scan_b", "face/cir1")] == "S002"  # S001 is taken
    assert names[("scan_a", "face/cir2")] == "S003"
    assert [o.marker for o in out.markers if o.kind == "cone"] == ["T1", "S001"]
    m1 = next(o for o in out.markers if o.marker == "M1" and o.scan == "scan_a")
    assert (m1.fit_sigma_mm, m1.offset_mm, m1.sigma_mm) == (0.01, 0.3, 0.05)
    assert m1.xyz == pytest.approx((0.0, 0.0, 0.3))  # the sticker's surface, 0.3 mm above the face
    row = next(r for r in out.rows if r["name"] == "M1")
    # scan_b's M1 has height 0: its surface is the face
    assert row["scans"] == ["scan_a", "scan_b"] and row["spread_mm"] == pytest.approx(np.sqrt(1 + 0.25 + 0.09))
    assert not out.warnings
    again = merge_stickers(circles, out.markers)  # re-export replaces, does not duplicate
    assert len(again.markers) == len(out.markers)


def test_names_win_over_positions_and_near_misses_are_reported(tmp_path):
    a = _cloudet_project(tmp_path / "a", [_cir(0, (0, 0, 0), "M1"), _cir(1, (300, 0, 0))])
    b = _cloudet_project(tmp_path / "b", [_cir(0, (6, 0, 0), "M1"), _cir(1, (308, 0, 0))])
    out = merge_stickers(sticker_observations(a, "scan_a") + sticker_observations(b, "scan_b"))
    by = {(o.scan, o.note): o.marker for o in out.markers}
    assert by[("scan_a", "face/cir0")] == by[("scan_b", "face/cir0")] == "M1"  # 6 mm apart, same name
    assert by[("scan_a", "face/cir1")] != by[("scan_b", "face/cir1")]  # unnamed, 8 mm: not merged
    text = "\n".join(out.warnings)
    assert "M1: centers 6.00 mm apart" in text
    near = [w for w in out.warnings if "give both the same name" in w]
    assert len(near) == 1 and "8.0 mm away" in near[0]


def test_merge_warns_on_wrong_names(tmp_path):
    a = _cloudet_project(tmp_path / "a", [_cir(0, (0, 0, 0), "M1"), _cir(1, (100, 0, 0), "M1")])
    b = _cloudet_project(tmp_path / "b", [_cir(0, (50, 0, 0), "M1")])
    out = merge_stickers(sticker_observations(a, "scan_a") + sticker_observations(b, "scan_b"))
    text = " ".join(out.warnings)
    assert "used more than once in scan_a" in text
    assert "apart across scans" in text


def test_auto_names_are_per_project_and_matched_by_position(tmp_path):
    feat = {"reasons": ["circular_feature", "detect"], "status": "ok", "name_auto": True}
    a = _cloudet_project(tmp_path / "a", [_cir(0, (0, 0, 0), "S001", **feat)])
    b = _cloudet_project(tmp_path / "b", [
        _cir(0, (400, 0, 0), "S001", **feat),   # another sticker, same automatic label
        _cir(1, (0.5, 0, 0), "S002", **feat),   # the sticker of scan_a
    ])
    out = merge_stickers(sticker_observations(a, "scan_a") + sticker_observations(b, "scan_b"))
    by = {(o.scan, o.note): o.marker for o in out.markers}
    assert by[("scan_a", "face/cir0")] == by[("scan_b", "face/cir1")]
    assert by[("scan_b", "face/cir0")] != by[("scan_a", "face/cir0")]
    assert not out.warnings


def test_feature_normal_carries_the_sign_of_the_height(tmp_path):
    proj = _cloudet_project(tmp_path / "a", [
        _cir(0, (0, 0, 0), normal_offset_mm=0.3, feature_normal=[0, 0, -1]),
    ])
    (c,) = sticker_observations(proj, "s")
    assert c.normal == (0.0, 0.0, -1.0) and c.offset_mm == 0.3


def test_select_features_keeps_clean_feature_circles_of_one_diameter(tmp_path):
    feat = {"reasons": ["circular_feature", "click"], "status": "ok"}
    proj = _cloudet_project(tmp_path / "a", [
        _cir(0, (0, 0, 0), **feat),
        _cir(1, (100, 0, 0), **{**feat, "status": "warn"}),
        _cir(2, (200, 0, 0)),                                   # rim fit, not a feature
        {**_cir(3, (300, 0, 0), **feat), "diameter_mm": 12.0},
    ])
    pick = lambda **kw: [c.source for c in sticker_observations(proj, "s", select=select_features(**kw))]
    assert pick(diameter_mm=20.32) == ["face/cir0"]
    assert pick(diameter_mm=20.32, include_warned=True) == ["face/cir0", "face/cir1"]
    assert pick() == ["face/cir0", "face/cir3"]
    assert len(sticker_observations(proj, "s")) == 4


def test_sticker_class_gets_its_own_variance_factor():
    rng = np.random.default_rng(3)
    truth = {"s1": np.eye(4), "s2": make_transform(so3_exp([2e-4, -1e-4, 3e-4]), [0.3, -0.2, 0.1])}
    world = {f"T{k}": rng.uniform(-400, 400, 3) for k in range(6)}
    world |= {f"S{k}": rng.uniform(-600, 600, 3) for k in range(10)}
    obs = []
    for m, X in world.items():
        sticker = m.startswith("S")
        for s in ("s1", "s2"):
            noise = rng.normal(scale=0.1 if sticker else 0.02, size=3)
            x = apply(np.linalg.inv(truth[s]), X) + noise
            obs.append(Observation(s, m, tuple(x), kind="sticker" if sticker else "cone",
                                   sigma_mm=0.05 if sticker else None))
    scans = ScanSet([Scan("s1", "a.ply", fixed=True), Scan("s2", "b.ply")])
    res = adjust(scans, MarkerSet(obs, sigma_mm=0.02), variance_components=True)
    assert set(res.classes) == {"markers", "markers:sticker", "edges"}
    assert res.classes["markers:sticker"].count == 20
    assert res.classes["markers:sticker"].weight_scale == pytest.approx(0.25, rel=0.6)  # (0.05/0.1)^2
    assert res.classes["markers"].weight_scale == pytest.approx(1.0, rel=0.6)
    assert {o.kind for o in res.observations} == {"cone", "sticker"}

    held = adjust(scans, MarkerSet(obs, sigma_mm=0.02), variance_components=True,
                  fixed_variance=("markers:sticker",))
    assert held.classes["markers:sticker"].weight_scale == 1.0
    assert held.classes["markers:sticker"].variance_factor > 2.0
    # over-weighted stickers pull the pose; the cones absorb it
    assert held.classes["markers"].weight_scale < res.classes["markers"].weight_scale



def test_marker_point_is_the_sticker_surface_centre():
    """Photogrammetry measures the printed surface: the circle centre (on the
    face) moved by the height along the normal, whatever the normal's sign."""
    from cloudet.registration.stickers import marker_point

    rim_out = _cir(0, (1.0, 2.0, 3.0), normal_offset_mm=0.3)                       # normal out of the face
    rim_in = {**_cir(0, (1.0, 2.0, 3.0), normal_offset_mm=-0.3), "normal": [0, 0, -1]}  # normal into it
    detect = {**_cir(0, (1.0, 2.0, 3.0), normal_offset_mm=0.3), "normal": [0, 0, -1], "feature_normal": [0, 0, 2]}
    for c in (rim_out, rim_in, detect):
        assert marker_point(c) == pytest.approx((1.0, 2.0, 3.3))
    assert marker_point({**_cir(0, (1.0, 2.0, 3.0)), "normal_offset_mm": None}) is None


def test_a_circle_without_height_is_not_exported(tmp_path):
    proj = _cloudet_project(tmp_path / "a", [_cir(0, (0, 0, 0), "M1"), {**_cir(1, (50, 0, 0), "M2"), "normal_offset_mm": None}])
    assert [c.name for c in sticker_observations(proj, "s")] == ["M1"]


def test_version_1_stickers_move_to_their_surface(tmp_path):
    from cloudet.registration.markers import markers_path

    path = markers_path(tmp_path)
    path.parent.mkdir(parents=True)
    v1 = {"version": 1, "units": "mm", "observations": [
        {"scan": "a", "marker": "T1", "xyz": [1, 2, 3]},
        {"scan": "a", "marker": "S001", "xyz": [1, 2, 3], "class": "sticker", "normal": [0, 0, -1], "offset_mm": -0.3},
    ]}
    path.write_text(json.dumps(v1))
    m = load_markers(tmp_path)
    assert m.observations[0].xyz == (1.0, 2.0, 3.0)  # cones unchanged
    assert m.observations[1].xyz == pytest.approx((1.0, 2.0, 3.3))
    save_markers(tmp_path, m)
    assert json.loads(path.read_text())["version"] == 2
    assert load_markers(tmp_path).observations[1].xyz == pytest.approx((1.0, 2.0, 3.3))  # not moved twice

    # A version 1 sticker without height has no surface point: read as unused
    # (not refused, so a sticker export can still replace it); cones are kept.
    del v1["observations"][1]["offset_mm"]
    path.write_text(json.dumps(v1))
    m = load_markers(tmp_path)
    assert not m.observations[1].use and "export the stickers again" in m.observations[1].note
    assert m.observations[0].use and m.observations[0].xyz == (1.0, 2.0, 3.0)

    # Written back as version 2 and set to use by hand, it is still not used:
    # a sticker without height is never used, whatever the file says.
    save_markers(tmp_path, m)
    doc = json.loads(path.read_text())
    doc["observations"][1]["use"] = True
    path.write_text(json.dumps(doc))
    again = load_markers(tmp_path).observations[1]
    assert not again.use and again.note == m.observations[1].note  # the note is not repeated



def test_rim_fit_from_seed_finds_the_rim_from_off_centre_seeds():
    from cloudet.core.circle import rim_fit_from_seed
    from cloudet.core.plane import Plane

    pts = _sticker_cloud(np.random.default_rng(0))
    plane = Plane(np.array([0.0, 0.0, 1.0]), 0.0)
    for du, dv in [(0, 0), (2, 0), (5, -3), (8, 0)]:
        res, sel = rim_fit_from_seed(pts, plane, 2 * R, np.array([5.0 + du, -3.0 + dv, 0.7]), threshold=0.5)
        assert np.hypot(res.circle.center[0] - 5.0, res.circle.center[1] + 3.0) < 0.05
        assert res.circle.diameter_mm == pytest.approx(2 * R) and len(sel) == len(res.inlier_mask)
    assert rim_fit_from_seed(pts[:10], plane, 2 * R, np.zeros(3), threshold=0.5) is None



def test_marker_circle_stats_reports_where_the_face_is():
    """A sticker on a face 0.25 mm above the circle's plane: height 0.3 above
    that face, and the face's own offset."""
    pts = _sticker_cloud(np.random.default_rng(0)) + [0.0, 0.0, 0.25]
    c = Circle(center=np.array([5.0, -3.0, 0.0]), normal=np.array([0.0, 0.0, 1.0]), diameter_mm=2 * R)
    st = marker_circle_stats(pts, c, np.zeros(len(pts), bool))
    assert st["face_offset_mm"] == pytest.approx(0.25, abs=0.01)
    assert st["normal_offset_mm"] == pytest.approx(0.3, abs=0.01)


def test_centre_to_face_moves_an_old_rim_fit_as_a_refit_would():
    """An old rim fit (centre on the group plane, the face 0.25 mm above it):
    the centre goes onto the face, the height stays 0.3 above the face, and
    the marker point is the sticker's top surface."""
    from cloudet.core.circle import on_face
    from cloudet.registration.stickers import centre_to_face, marker_point

    pts = _sticker_cloud(np.random.default_rng(0)) + [0.0, 0.0, 0.25]
    old = _cir(3, (5.0, -3.0, 0.0), "M1", diameter_mm=2 * R, normal_offset_mm=0.3,
               reasons=["circular_feature", "uv_selection"],
               feature_quality={"feature_height_mm": 0.3, "warnings": ["kept"]})
    assert centre_on_plane(old)
    assert marker_point(old)[2] == pytest.approx(0.3)  # 0.25 low: the bug being fixed

    ch = centre_to_face(old, pts)
    new = {**old, **ch}
    assert not centre_on_plane(new) and new["center_on"] == "face"
    assert new["center"][2] == pytest.approx(0.25, abs=0.01)
    assert new["normal_offset_mm"] == pytest.approx(0.3, abs=0.01)
    assert marker_point(new)[2] == pytest.approx(0.55, abs=0.01)
    assert new["feature_quality"] == {"feature_height_mm": new["normal_offset_mm"], "warnings": ["kept"]}
    assert old["feature_quality"]["feature_height_mm"] == 0.3  # input untouched

    # the same numbers a new rim fit stores (marker_circle_stats + on_face)
    c = Circle(np.array([5.0, -3.0, 0.0]), np.array([0.0, 0.0, 1.0]), 2 * R, True)
    st = marker_circle_stats(pts, c, np.zeros(len(pts), bool))
    assert new["normal_offset_mm"] == st["normal_offset_mm"]
    np.testing.assert_array_equal(new["center"], on_face(c, st["face_offset_mm"]).center)


def test_centre_to_face_without_a_face_ring_or_on_a_wrong_circle():
    from cloudet.registration.stickers import centre_to_face

    rim = _cir(0, (5.0, -3.0, 0.0), diameter_mm=2 * R, reasons=["circular_feature", "rim_click"])
    far = _sticker_cloud(np.random.default_rng(0)) + [500.0, 0.0, 0.0]
    assert centre_to_face(rim, far) is None
    ring_only = _sticker_cloud(np.random.default_rng(0))
    ring_only = ring_only[np.hypot(ring_only[:, 0] - 5.0, ring_only[:, 1] + 3.0) > R]
    assert centre_to_face(rim, ring_only) is None  # a face but no sticker: the old height stays
    for c in (_cir(0, (0, 0, 0), reasons=["circular_feature"]),             # quick fit
              {**rim, "center_on": "face"}):                                # already moved
        with pytest.raises(ValueError, match="not a rim fit"):
            centre_to_face(c, far)


def _print_hole(pts, center=(5.0, -3.0), frac=0.72):
    """The sticker's print returned no points: nothing within ``frac`` R."""
    return pts[np.hypot(pts[:, 0] - center[0], pts[:, 1] - center[1]) >= frac * R]


def test_sticker_height_falls_back_to_the_band_inside_the_rim():
    from cloudet.core.circle import RIM_BAND_OUTER, sticker_height

    c = Circle(np.array([5.0, -3.0, 0.0]), np.array([0.0, 0.0, 1.0]), 2 * R, True)
    full = _sticker_cloud(np.random.default_rng(0))
    st = sticker_height(full, c)
    assert st["height_from"] == "inside" and st["normal_offset_mm"] == pytest.approx(0.3, abs=0.01)

    holed = _print_hole(full)
    st = sticker_height(holed, c)
    assert st["height_from"] == "rim_band" and st["normal_offset_mm"] == pytest.approx(0.3, abs=0.01)
    assert st["n_inside"] == 0 and st["n_band"] > 0

    st = sticker_height(_print_hole(full, frac=RIM_BAND_OUTER - 0.02), c)  # no band left
    assert st["normal_offset_mm"] is None and st["height_from"] is None


def test_the_band_keeps_off_the_hole_edge():
    """As scan_2 S010: points within 0.1 R of the hole's edge read shallow
    (here 0.05 mm toward the face); the band starts past them."""
    from cloudet.core.circle import sticker_height

    c = Circle(np.array([5.0, -3.0, 0.0]), np.array([0.0, 0.0, 1.0]), 2 * R, True)
    pts = _print_hole(_sticker_cloud(np.random.default_rng(0), noise=0.005), frac=0.75)
    r = np.hypot(pts[:, 0] - 5.0, pts[:, 1] + 3.0)
    pts[(r < 0.85 * R), 2] -= 0.05
    st = sticker_height(pts, c)
    assert st["height_from"] == "rim_band" and st["normal_offset_mm"] == pytest.approx(0.3, abs=0.01)


def test_centre_to_face_gives_a_print_hole_sticker_its_height_from_the_band():
    """As scan_2 S010: an old rim fit without height, no points inside the print."""
    from cloudet.registration.stickers import centre_to_face, height_from_band, marker_point

    pts = _print_hole(_sticker_cloud(np.random.default_rng(0)) + [0.0, 0.0, 0.25])
    old = _cir(0, (5.0, -3.0, 0.0), "S010", diameter_mm=2 * R, normal_offset_mm=None,
               reasons=["circular_feature", "uv_selection"])
    assert marker_point(old) is None
    new = {**old, **centre_to_face(old, pts)}
    assert height_from_band(new) and new["normal_offset_mm"] == pytest.approx(0.3, abs=0.01)
    assert marker_point(new)[2] == pytest.approx(0.55, abs=0.01)


# --- silver-dot marker point (local face + h_dot) ------------------------------

def _dot_cloud(rng, center=(5.0, -3.0), tilt_deg=1.0, face_z=0.25, dot_h=0.2, black_h=0.3,
               dot_r=2.5, noise=0.005):
    """A sticker on a face that, around it, is tilted ``tilt_deg`` about x and
    ``face_z`` above the group plane z=0. The silver dot (r < ``dot_r``) is
    ``dot_h`` above the local face, the black print ``black_h`` (reads high)."""
    cx, cy = center
    t = np.radians(tilt_deg)
    n = np.array([0.0, -np.sin(t), np.cos(t)])          # local face normal
    p0 = np.array([cx, cy, face_z])                      # local face point under the centre

    def on_face(xy, h):
        # points with in-plane offsets xy (in the plane's own basis) at height h
        u = np.array([1.0, 0.0, 0.0])
        v = np.cross(n, u)
        return p0 + xy[:, :1] * u + xy[:, 1:2] * v + h[:, None] * n

    face = rng.uniform(-30, 30, (20000, 2))
    face = face[np.hypot(face[:, 0], face[:, 1]) > R + 0.3]
    disc = rng.uniform(-R, R, (6000, 2))
    rr = np.hypot(disc[:, 0], disc[:, 1])
    disc = disc[rr < R - 0.3]
    rr = np.hypot(disc[:, 0], disc[:, 1])
    hd = np.where(rr < dot_r, dot_h, black_h)
    pts = np.vstack([on_face(face, np.zeros(len(face))), on_face(disc, hd)])
    return pts + rng.normal(scale=noise, size=pts.shape), p0, n


def test_marker_dot_measures_the_silver_dot_on_the_local_face():
    from cloudet.core.circle import marker_dot

    pts, p0, n = _dot_cloud(np.random.default_rng(0))
    c = Circle(np.array([5.0, -3.0, 0.0]), np.array([0.0, 0.0, 1.0]), 2 * R, True)  # on the group plane
    d = marker_dot(pts, c, up=np.array([0.0, 0.0, 1.0]))
    assert np.dot(d["normal"], n) == pytest.approx(1.0, abs=1e-5)
    # the in-plane centre carried along the circle's normal onto the local face
    assert d["face_xyz"][:2] == pytest.approx([5.0, -3.0], abs=1e-9)
    assert d["face_xyz"][2] == pytest.approx(p0[2], abs=0.003)
    assert d["height_mm"] == pytest.approx(0.2, abs=0.003)   # the silver dot, not the black 0.3
    assert d["n_dot"] > 100 and 0 < d["height_sigma_mm"] < 0.002
    assert d["n_ring"] > 100 and d["ring_coverage"] == 1.0 and d["ring_rms_mm"] < 0.01
    assert d["params"] == {"ring": [1.3, 2.1], "dot_radius_mm": 3.0, "slab_mm": 2.0}

    flipped = marker_dot(pts, c, up=np.array([0.0, 0.0, -1.0]))  # either side: the same point
    np.testing.assert_allclose(np.add(flipped["face_xyz"], flipped["height_mm"] * np.asarray(flipped["normal"])),
                               np.add(d["face_xyz"], d["height_mm"] * np.asarray(d["normal"])), atol=1e-9)
    assert flipped["height_mm"] == pytest.approx(-d["height_mm"])


def test_marker_dot_ring_and_dot_radius_are_settings():
    from cloudet.core.circle import marker_dot

    pts, _, _ = _dot_cloud(np.random.default_rng(0), dot_r=1.5)
    c = Circle(np.array([5.0, -3.0, 0.0]), np.array([0.0, 0.0, 1.0]), 2 * R, True)
    small = marker_dot(pts, c, up=c.normal, dot_radius_mm=1.4, ring=(1.4, 2.4))
    assert small["height_mm"] == pytest.approx(0.2, abs=0.003)
    assert small["params"]["ring"] == [1.4, 2.4] and small["params"]["dot_radius_mm"] == 1.4
    assert marker_dot(pts, c, up=c.normal)["height_mm"] > 0.21  # 3 mm takes black print in


def test_marker_dot_says_what_it_could_not_measure():
    from cloudet.core.circle import marker_dot

    pts, _, _ = _dot_cloud(np.random.default_rng(0))
    c = Circle(np.array([5.0, -3.0, 0.0]), np.array([0.0, 0.0, 1.0]), 2 * R, True)
    r = np.hypot(pts[:, 0] - 5.0, pts[:, 1] + 3.0)
    no_dot = marker_dot(pts[r >= 3.5], c, up=c.normal)          # the dot returned no points
    assert no_dot["face_xyz"] is not None and no_dot["height_mm"] is None and no_dot["n_dot"] == 0
    assert no_dot["height_sigma_mm"] is None
    no_face = marker_dot(pts[(r < 1.2 * R) | (r > 2.2 * R)], c, up=c.normal)  # nothing in the ring
    assert no_face["face_xyz"] is None and no_face["normal"] is None and no_face["height_mm"] is None
    half = marker_dot(pts[~((r > 1.2 * R) & (pts[:, 0] < 5.0))], c, up=c.normal)  # one side of the ring
    assert half["ring_coverage"] == pytest.approx(0.5, abs=0.09) and half["height_mm"] == pytest.approx(0.2, abs=0.005)
