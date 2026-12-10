"""Sticker circles: fit statistics, markers.json schema, export, per-class weights."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cloudet.core.circle import Circle, marker_circle_stats
from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
from cloudet.data.scans import Scan, ScanSet
from cloudet.register.adjust import adjust
from cloudet.mark.stickers import merge_stickers, select_features
from support import sticker_observations
from support import read_project_json
from cloudet.data.markers import parse_markers_text
from cloudet.core.se3 import apply, make_transform, so3_exp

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


def _sticker(scan="scan_1", marker="S001", face=(4.0, 5.0, 6.0), h=0.2, **kw):
    """A version 3 sticker observation: xyz = face_xyz + h_dot · normal."""
    return Observation(scan, marker, (face[0], face[1], face[2] + h), kind="sticker", normal=(0.0, 0.0, 1.0),
                       offset_mm=h, face_xyz=face, offset_n=kw.pop("offset_n", 800),
                       offset_sigma_mm=kw.pop("offset_sigma_mm", 0.002), **kw)


def test_observation_schema_roundtrip(tmp_path):
    obs = [Observation("scan_1", "T1", (1.0, 2.0, 3.0)),
           _sticker(sigma_mm=0.05, fit_sigma_mm=0.012)]
    save_markers(tmp_path, MarkerSet(obs, sigma_mm=0.02))
    doc = read_project_json(tmp_path / "registration" / "markers.json")
    assert doc["version"] == 3 and "class" not in doc["observations"][0]
    assert doc["observations"][1] == {
        "scan": "scan_1", "marker": "S001", "xyz": [4.0, 5.0, 6.2], "sigma_mm": 0.05, "class": "sticker",
        "normal": [0.0, 0.0, 1.0], "offset_mm": 0.2, "fit_sigma_mm": 0.012,
        "face_xyz": [4.0, 5.0, 6.0], "offset_n": 800, "offset_sigma_mm": 0.002,
    }
    back = load_markers(tmp_path)
    assert back.observations == obs and back.classes() == ["cone", "sticker"]


def test_a_sticker_xyz_must_be_its_face_point_plus_the_dot_height(tmp_path):
    """face_xyz, normal and offset_mm rebuild xyz. Writing a sticker where they
    disagree is refused; reading one keeps the rest of the file usable and
    reads that sticker as not used, with a note."""
    from cloudet.data.markers import markers_path

    bad = Observation("scan_1", "S001", (4.0, 5.0, 6.3), kind="sticker", normal=(0, 0, 1), offset_mm=0.2,
                      face_xyz=(4.0, 5.0, 6.0))
    with pytest.raises(ValueError, match="S001.*xyz.*face_xyz"):
        save_markers(tmp_path, MarkerSet([bad]))
    assert not markers_path(tmp_path).exists()
    save_markers(tmp_path, MarkerSet([_sticker(), _sticker(marker="S002", face=(9.0, 9.0, 9.0))]))
    doc = read_project_json(markers_path(tmp_path))
    doc["observations"][1]["xyz"][2] += 0.1                       # edited by hand
    markers_path(tmp_path).write_text(json.dumps(doc))
    ok, edited = load_markers(tmp_path).observations
    assert ok.use and ok == _sticker()
    assert not edited.use and "xyz is not face_xyz + offset_mm * normal" in edited.note
    with pytest.raises(ValueError, match="offset_n"):
        _sticker(offset_n=-1)
    with pytest.raises(ValueError, match="offset_sigma_mm"):
        _sticker(offset_sigma_mm=-0.1)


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


def _dot(face_xyz, h=0.0, normal=(0.0, 0.0, 1.0), n_dot=500, **extra):
    """A circle's ``dot`` record (core.circle.marker_dot) as saved."""
    return {"face_xyz": [float(x) for x in face_xyz], "normal": [float(x) for x in normal],
            "height_mm": h, "n_dot": n_dot, "height_sigma_mm": None if h is None else 0.001,
            "n_ring": 500, "ring_rms_mm": 0.02, "ring_coverage": 1.0,
            "params": {"ring": [1.3, 2.1], "dot_radius_mm": 3.0, "slab_mm": 2.0}, **extra}


def _cir(i, center, name=None, **extra):
    # dot height 0 by default: these tests are about names and selection, so
    # the marker point is the circle centre
    d = {"circle_index": i, "center": list(center), "normal": [0, 0, 1], "diameter_mm": 20.32,
         "diameter_fixed": True, "normal_offset_mm": 0.3, "dot": _dot(center), **extra}
    if name:
        d["name"] = name
    return d


def test_merge_names_by_label_and_position(tmp_path):
    a = _cloudet_project(tmp_path / "a", [
        _cir(0, (0, 0, 0), "M1", center_sigma_mm=0.01, dot=_dot((0, 0, 0), 0.3)),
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
    assert m1.xyz == pytest.approx((0.0, 0.0, 0.3))  # the silver dot, 0.3 mm above the face
    row = next(r for r in out.rows if r["name"] == "M1")
    # scan_b's M1 has height 0: its surface is the face
    assert row["scans"] == ["scan_a", "scan_b"] and row["spread_mm"] == pytest.approx(np.sqrt(1 + 0.25 + 0.09))
    assert not out.warnings
    again = merge_stickers(circles, out.markers)  # re-export replaces, does not duplicate
    assert len(again.markers) == len(out.markers)


def test_a_sticker_set_not_used_stays_so_while_its_measurement_is_unchanged(tmp_path):
    """Setting a sticker observation not used (with why, in its note) is a
    decision about that measurement: a re-export keeps it while the circle
    gives the same point, and says when it drops it."""
    from dataclasses import replace

    a = _cloudet_project(tmp_path / "a", [_cir(0, (0, 0, 0), dot=_dot((0, 0, 0), 0.3)),
                                          _cir(1, (500, 0, 0), dot=_dot((500, 0, 0), 0.3))])
    circles = sticker_observations(a, "scan_a")
    out = merge_stickers(circles)
    first = next(o for o in out.markers if o.note == "face/cir0")
    why = "face/cir0; not used: normalized residual 3.4 after the adjustment of 2026-11-23"
    save_markers(tmp_path, MarkerSet([replace(o, use=False, note=why) if o is first else o
                                      for o in out.markers.observations]))
    existing = load_markers(tmp_path)  # through the file, as the GUI does

    again = merge_stickers(circles, existing)
    o = next(o for o in again.markers if o.xyz == first.xyz)
    assert (o.use, o.note, o.marker) == (False, why, first.marker)
    assert again.names[("scan_a", "face/cir0")] == first.marker
    assert any("kept not used" in w and first.marker in w for w in again.warnings)
    assert all(o.use for o in again.markers if o.xyz != first.xyz)

    moved = [replace(c, center=(0.0, 0.2, 0.3), face_xyz=(0.0, 0.2, 0.0)) if c.source == "face/cir0" else c
             for c in circles]  # measured again: a new measurement
    third = merge_stickers(moved, existing)
    o = next(o for o in third.markers if o.xyz == (0.0, 0.2, 0.3))
    assert o.use and o.note == "face/cir0"
    assert any("no longer" in w and first.marker in w for w in third.warnings)


def test_a_sticker_of_an_older_file_is_not_kept_unused_by_the_export(tmp_path):
    """Read as not used only because its file is older: the export replaces it."""
    a = _cloudet_project(tmp_path / "a", [_cir(0, (0, 0, 0))])
    circles = sticker_observations(a, "scan_a")
    old = MarkerSet([Observation("scan_a", "S001", (0, 0, 0), use=False, kind="sticker",
                                 note="sticker without its silver-dot point")])
    o, = merge_stickers(circles, old).markers.observations
    assert o.use


def test_unnamed_stickers_keep_their_names_from_one_export_to_the_next(tmp_path):
    """Photogrammetry pairs and decisions refer to sticker names: a circle
    added, measured again (moved < match_mm) or removed does not rename the
    others, and a removed sticker's name is not given to another one."""
    a = _cloudet_project(tmp_path / "a", [_cir(0, (100, 0, 0)), _cir(1, (200, 0, 0)), _cir(2, (300, 0, 0))])
    b = _cloudet_project(tmp_path / "b", [_cir(0, (200.5, 0, 0))])
    first = merge_stickers(sticker_observations(a, "scan_a") + sticker_observations(b, "scan_b"))
    was = dict(first.names)
    assert len(set(was.values())) == 3

    # scan_a: a new sticker before the others, the second measured again, the third removed;
    # scan_b sees a new sticker where scan_a's first one is
    a2 = _cloudet_project(tmp_path / "a2", [_cir(0, (0, 0, 0)), _cir(1, (100, 0, 0)), _cir(2, (201, 0, 0))])
    b2 = _cloudet_project(tmp_path / "b2", [_cir(0, (200.5, 0, 0)), _cir(1, (100.4, 0, 0))])
    second = merge_stickers(sticker_observations(a2, "scan_a") + sticker_observations(b2, "scan_b"),
                            first.markers)
    now = second.names
    assert now[("scan_a", "face/cir1")] == was[("scan_a", "face/cir0")]
    assert now[("scan_a", "face/cir2")] == was[("scan_a", "face/cir1")] == now[("scan_b", "face/cir0")]
    assert now[("scan_b", "face/cir1")] == was[("scan_a", "face/cir0")]  # joins the kept name
    assert now[("scan_a", "face/cir0")] not in set(was.values())  # the removed S003 is not reused
    assert not second.warnings


def test_a_point_that_kept_two_names_gets_one_with_a_warning(tmp_path):
    """Two circles of different scans that were two stickers and are now at
    one point (measured again): one sticker, the smaller name, said."""
    a = _cloudet_project(tmp_path / "a", [_cir(0, (0, 0, 0))])
    b = _cloudet_project(tmp_path / "b", [_cir(0, (10, 0, 0))])
    first = merge_stickers(sticker_observations(a, "scan_a") + sticker_observations(b, "scan_b"))
    na, nb = first.names[("scan_a", "face/cir0")], first.names[("scan_b", "face/cir0")]
    assert na < nb
    b2 = _cloudet_project(tmp_path / "b2", [_cir(0, (1.0, 0, 0))])
    old = MarkerSet([o if o.scan == "scan_a" else Observation(o.scan, o.marker, (1.0, 0.0, 0.0), kind="sticker")
                     for o in first.markers.observations])  # scan_b's earlier point already here
    second = merge_stickers(sticker_observations(a, "scan_a") + sticker_observations(b2, "scan_b"), old)
    assert second.names[("scan_b", "face/cir0")] == second.names[("scan_a", "face/cir0")] == na
    assert any(f"scan_b face/cir0: was {nb}, now {na}" in w for w in second.warnings)


def test_a_previous_name_given_by_hand_means_that_sticker_and_every_rename_is_said(tmp_path):
    """Following the near-miss warning, the user types scan_a's name on scan_b's
    circle: names win, so the two are one sticker, and scan_a's circle keeps
    its name (photogrammetry pairs refer to it); scan_b's rename is said."""
    a = _cloudet_project(tmp_path / "a", [_cir(0, (0, 0, 0))])
    b = _cloudet_project(tmp_path / "b", [_cir(0, (8, 0, 0))])
    first = merge_stickers(sticker_observations(a, "scan_a") + sticker_observations(b, "scan_b"))
    na, nb = first.names[("scan_a", "face/cir0")], first.names[("scan_b", "face/cir0")]
    b2 = _cloudet_project(tmp_path / "b2", [_cir(0, (8, 0, 0), na)])
    second = merge_stickers(sticker_observations(a, "scan_a") + sticker_observations(b2, "scan_b"), first.markers)
    assert second.names[("scan_a", "face/cir0")] == second.names[("scan_b", "face/cir0")] == na
    assert any(f"scan_b face/cir0: was {nb}, now {na}" in w for w in second.warnings)
    assert not any("scan_a face/cir0: was" in w for w in second.warnings)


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
    assert set(res.classes) == {"markers", "markers:sticker"}  # no edges: not reported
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



def test_rim_fit_from_seed_finds_the_rim_from_off_centre_seeds():
    from cloudet.core.circle import rim_fit_from_seed
    from cloudet.core.plane import Plane

    pts = _sticker_cloud(np.random.default_rng(0))
    plane = Plane(np.array([0.0, 0.0, 1.0]), 0.0)
    for du, dv in [(0, 0), (2, 0), (5, -3), (8, 0)]:
        res, sel = rim_fit_from_seed(pts, plane, 2 * R, np.array([5.0 + du, -3.0 + dv, 0.7]), threshold=0.5)
        assert np.hypot(res.circle.center[0] - 5.0, res.circle.center[1] + 3.0) < 0.05
        assert res.circle.diameter_mm == pytest.approx(2 * R) and len(sel) == len(res.inlier_mask)
    with pytest.raises(ValueError, match="too few points"):
        rim_fit_from_seed(pts[:10], plane, 2 * R, np.zeros(3), threshold=0.5)



# --- silver-dot marker point (local face + h_dot) ------------------------------

def test_marker_point_is_the_top_of_the_silver_dot():
    """face_xyz + h_dot · normal (either sign of the normal); the black-print
    height (normal_offset_mm) is not used. No dot record, no face or no dot
    height: no marker point."""
    from cloudet.mark.stickers import marker_point

    up = _cir(0, (1.0, 2.0, 0.0), dot=_dot((1.0, 2.0, 0.25), 0.2), normal_offset_mm=0.3)
    down = _cir(0, (1.0, 2.0, 0.0), dot=_dot((1.0, 2.0, 0.25), -0.2, normal=(0, 0, -1)))
    for c in (up, down):
        assert marker_point(c) == pytest.approx((1.0, 2.0, 0.45))
    old = {k: v for k, v in _cir(0, (1.0, 2.0, 0.0)).items() if k != "dot"}     # made before the dot
    no_dot = _cir(0, (1.0, 2.0, 0.0), dot=_dot((1.0, 2.0, 0.25), None, n_dot=0))
    no_face = _cir(0, (1.0, 2.0, 0.0), dot={**_dot((0, 0, 0), None), "face_xyz": None, "normal": None})
    assert [marker_point(c) for c in (old, no_dot, no_face)] == [None, None, None]


def test_dot_warnings_say_why_a_sticker_is_not_exported_or_less_certain():
    from cloudet.mark.stickers import (
        FEW_DOT_POINTS,
        dot_warnings,
        FEW_DOT_WARNING,
        NO_DOT_WARNING,
        NO_FACE_WARNING,
        NOT_MEASURED_WARNING,
        PARTIAL_RING_WARNING,
        ROUGH_FACE_WARNING,
        TILTED_FACE_WARNING,
    )

    assert dot_warnings(_cir(0, (0, 0, 0))) == []
    assert dot_warnings({k: v for k, v in _cir(0, (0, 0, 0)).items() if k != "dot"}) == [NOT_MEASURED_WARNING]
    no_face = {**_dot((0, 0, 0), None), "face_xyz": None, "normal": None}
    assert dot_warnings(_cir(0, (0, 0, 0), dot={**no_face, "reason": "few_ring_points"})) == [NO_FACE_WARNING]
    assert dot_warnings(_cir(0, (0, 0, 0), dot={**no_face, "reason": "face_tilted"})) == [TILTED_FACE_WARNING]
    assert dot_warnings(_cir(0, (0, 0, 0), dot=_dot((0, 0, 0), None, n_dot=2, reason="few_dot_points"))) == [NO_DOT_WARNING]
    few = dot_warnings(_cir(0, (0, 0, 0), dot=_dot((0, 0, 0), 0.2, n_dot=FEW_DOT_POINTS - 1)))
    assert few == [FEW_DOT_WARNING.format(n=FEW_DOT_POINTS - 1)]
    assert dot_warnings(_cir(0, (0, 0, 0), dot=_dot((0, 0, 0), 0.2, ring_coverage=0.4))) == [PARTIAL_RING_WARNING]
    assert dot_warnings(_cir(0, (0, 0, 0), dot=_dot((0, 0, 0), 0.2, ring_rms_mm=0.3))) == [ROUGH_FACE_WARNING.format(rms=0.3)]


def test_sticker_circles_carry_the_dot_record(tmp_path):
    proj = _cloudet_project(tmp_path / "a", [
        _cir(0, (0, 0, 0), dot=_dot((0, 0, 0.25), -0.2, normal=(0, 0, -1), n_dot=321)),
        {k: v for k, v in _cir(1, (50, 0, 0)).items() if k != "dot"},   # not measured: left out
    ])
    (c,) = sticker_observations(proj, "s")
    assert c.center == pytest.approx((0.0, 0.0, 0.45)) and c.normal == (0.0, 0.0, -1.0)
    assert (c.offset_mm, c.face_xyz, c.offset_n, c.offset_sigma_mm) == (-0.2, (0.0, 0.0, 0.25), 321, 0.001)
    (o,) = merge_stickers([c]).markers.observations
    assert o.xyz == pytest.approx((0.0, 0.0, 0.45)) and o.face_xyz == (0.0, 0.0, 0.25)
    assert (o.normal, o.offset_mm, o.offset_n, o.offset_sigma_mm) == ((0.0, 0.0, -1.0), -0.2, 321, 0.001)


def test_older_markers_are_read_in_memory_and_migrate_preserves_the_original(tmp_path):
    """Versions 1 and 2 stored a sticker at the black print's height (or at the
    face): there is no silver-dot point to convert to. Both kinds of
    migration retain those stickers as unused and keep the cones as they are."""
    from cloudet.data.schema import migrate_project
    from cloudet.data.markers import markers_path

    path = markers_path(tmp_path)
    path.parent.mkdir(parents=True)
    (tmp_path / "scans.json").write_text(json.dumps({"version": 2, "units": "mm", "scans": [
        {"id": "a", "cloud": "a.ply", "fixed": True}]}))
    for version in (1, 2):
        path.write_text(json.dumps({"version": version, "observations": [
            {"scan": "a", "marker": "T1", "xyz": [1, 2, 3]},
            {"scan": "a", "marker": "S001", "xyz": [1, 2, 3.3], "class": "sticker", "normal": [0, 0, 1],
             "offset_mm": 0.3, "note": "mine"},
        ]}))
        original = path.read_bytes()
        before = load_markers(tmp_path)
        assert path.read_bytes() == original and not before.observations[1].use
        assert migrate_project(tmp_path, dry_run=True) == [str(path)]
        assert read_project_json(path)["version"] == version  # a dry run writes nothing
        assert migrate_project(tmp_path) == [str(path)]
        assert migrate_project(tmp_path) == []                       # converted once
        assert path.with_suffix(f".v{version}.bak.json").read_bytes() == original
        assert load_markers(tmp_path) == before
        cone, st = load_markers(tmp_path).observations
        assert cone.use and cone.xyz == (1.0, 2.0, 3.0)
        assert not st.use and st.xyz == (1.0, 2.0, 3.3)
        assert st.note == f"version {version} sticker: not at its silver dot; not used, export the stickers again (mine)"
        doc = read_project_json(path)
        doc["observations"][1]["use"] = True                 # set to use by hand
        path.write_text(json.dumps(doc))
        again = load_markers(tmp_path).observations[1]
        assert not again.use and again.note == st.note       # still unused; the note once
    # a version 3 sticker without its silver-dot point is not used either
    path.write_text(json.dumps({"version": 3, "observations": [
        {"scan": "a", "marker": "S002", "xyz": [1, 2, 3], "class": "sticker"}]}))
    assert not load_markers(tmp_path).observations[0].use


def test_cloudet_migrate_converts_the_groups_of_every_scan_of_a_multi_scan_project(tmp_path):
    from cloudet.data.schema import migrate_project

    (tmp_path / "scans.json").write_text(json.dumps({"version": 2, "units": "mm", "scans": [
        {"id": "a", "cloud": "a.ply", "fixed": True}]}))
    for phase in ("scans", "measure"):
        g = tmp_path / phase / "a" / "groups"
        g.mkdir(parents=True)
        (g / "group_000.json").write_text(json.dumps({"group_id": 0, "fit": {"planes": [
            {"plane_index": 0, "abcd": [0.0, 0.0, 1.0, -2.0]}]}}))
    changed = migrate_project(tmp_path)
    assert sorted(Path(p).parts[-4] for p in changed) == ["measure", "scans"]
    assert migrate_project(tmp_path) == []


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
    assert no_dot["height_sigma_mm"] is None and no_dot["reason"] == "few_dot_points"
    no_face = marker_dot(pts[(r < 1.2 * R) | (r > 2.2 * R)], c, up=c.normal)  # nothing in the ring
    assert no_face["face_xyz"] is None and no_face["normal"] is None and no_face["height_mm"] is None
    assert no_face["reason"] == "few_ring_points"
    assert marker_dot(pts, c, up=c.normal)["reason"] is None
    ring = (r >= 1.3 * R) & (r <= 2.1 * R)
    sparse = pts[~ring | (np.cumsum(ring) <= 19)]                  # 19 ring points: fewer than min_ring
    assert marker_dot(sparse, c, up=c.normal)["face_xyz"] is None
    assert marker_dot(pts[~ring | (np.cumsum(ring) <= 20)], c, up=c.normal)["face_xyz"] is not None
    core = r < 2.8                                    # clear of the 3 mm edge (the face is tilted)
    four, five = (pts[(r >= 3.2) | core & (np.cumsum(core) <= k)] for k in (4, 5))
    assert marker_dot(four, c, up=c.normal)["n_dot"] == 4 and marker_dot(four, c, up=c.normal)["height_mm"] is None
    assert marker_dot(five, c, up=c.normal)["n_dot"] == 5 and marker_dot(five, c, up=c.normal)["height_mm"] is not None
    half = marker_dot(pts[~((r > 1.2 * R) & (pts[:, 0] < 5.0))], c, up=c.normal)  # one side of the ring
    assert half["ring_coverage"] == pytest.approx(0.5, abs=0.09) and half["height_mm"] == pytest.approx(0.2, abs=0.005)


def test_marker_dot_drops_what_is_not_the_face_or_the_dot():
    """A neighbouring sticker (0.3 mm high) in part of the ring is dropped from
    the face fit (3 MAD); points more than 2 mm off the face (other structure)
    are not dot points; a ring tilted more than 60° from the circle is not
    the sticker's face."""
    from cloudet.core.circle import marker_dot

    rng = np.random.default_rng(0)
    pts, p0, _ = _dot_cloud(rng, tilt_deg=0.0)
    c = Circle(np.array([5.0, -3.0, 0.0]), np.array([0.0, 0.0, 1.0]), 2 * R, True)
    r = np.hypot(pts[:, 0] - 5.0, pts[:, 1] + 3.0)
    neighbour = (r > 1.3 * R) & (r < 2.1 * R) & (pts[:, 0] > 5.0 + 1.6 * R)
    pts[neighbour, 2] += 0.3
    assert 0.05 < neighbour.sum() / ((r > 1.3 * R) & (r < 2.1 * R)).sum() < 0.2
    d = marker_dot(pts, c, up=c.normal)
    assert d["face_xyz"][2] == pytest.approx(p0[2], abs=0.003)
    assert d["height_mm"] == pytest.approx(0.2, abs=0.003)
    far = np.c_[rng.uniform(3.5, 6.5, (2000, 2)) - [0, 6.0], np.full(2000, p0[2] + 2.5)]  # 2.5 mm over the dot
    assert marker_dot(np.vstack([pts, far]), c, up=c.normal)["n_dot"] == d["n_dot"]

    # a steep ring: a wall 70° from the circle's plane, passing through the ring
    th = np.radians(70)
    wall_n = np.array([np.sin(th), 0.0, np.cos(th)])
    uv = rng.uniform(-30, 30, (20000, 2))
    a = np.cross(wall_n, [0.0, 1.0, 0.0]); a /= np.linalg.norm(a)
    wall = np.array([5.0, -3.0, 0.0]) + uv[:, :1] * a + uv[:, 1:2] * np.array([0.0, 1.0, 0.0])
    steep = marker_dot(wall, c, up=c.normal, slab_mm=50.0)
    assert steep["face_xyz"] is None and steep["reason"] == "face_tilted"


# --- rim fit checks: scan lines, ring outliers, an independent centre ------------

def _lined_sticker(spacing=0.3, step=0.1, center=(0.0, 0.0), h=0.2, noise=0.005, seed=0, half=30.0):
    """A face z=0 scanned in lines along x, ``spacing`` apart (points ``step``
    apart, in file order line by line), with a raised sticker (disc of R)."""
    rng = np.random.default_rng(seed)
    ys = np.arange(-half, half, spacing)
    xs = np.arange(-half, half, step)
    X, Y = np.meshgrid(xs, ys)                       # row = one scan line, in order
    pts = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)]
    r = np.hypot(pts[:, 0] - center[0], pts[:, 1] - center[1])
    pts[r < R - 0.05, 2] = h
    pts += rng.normal(scale=noise, size=pts.shape)
    order = np.arange(len(pts)) * 3 + 1000           # global indices, increasing along the lines
    return pts, order


def test_scan_line_coverage_measures_the_line_spacing():
    from cloudet.core.circle import scan_line_coverage

    c = Circle(np.zeros(3), np.array([0.0, 0.0, 1.0]), 2 * R, True)
    for spacing in (0.3, 1.5):
        pts, order = _lined_sticker(spacing=spacing)
        cov = scan_line_coverage(pts, order, c)
        assert cov["line_step_mm"] == pytest.approx(0.1, abs=0.01)
        assert cov["line_spacing_mm"] == pytest.approx(spacing, rel=0.05)
        assert cov["line_gap_mm"] == pytest.approx(spacing, rel=0.1)
        assert abs(cov["line_direction"][0]) == pytest.approx(1.0, abs=1e-3)
    pts, order = _lined_sticker(spacing=0.3)
    ys = np.arange(-30.0, 30.0, 0.3)
    hole = (ys > 1.0) & (ys < 2.5)
    gap = ys[np.flatnonzero(hole)[-1] + 1] - ys[np.flatnonzero(hole)[0] - 1]   # lines missing over 1.0-2.5 mm
    keep = ~((pts[:, 1] > 1.0) & (pts[:, 1] < 2.5))
    assert scan_line_coverage(pts[keep], order[keep], c)["line_gap_mm"] == pytest.approx(gap, abs=0.05)
    assert scan_line_coverage(pts[:3], order[:3], c)["line_gap_mm"] is None  # too few points
    # lines broken into pieces (dropped points): the pieces of one line are one line
    broken = np.arange(len(pts)) % 40 != 0
    assert scan_line_coverage(pts[broken], order[broken], c)["line_spacing_mm"] == pytest.approx(0.3, rel=0.05)
    # whole lines inside the region, so one line's last index runs on into the next line's first
    whole, wo = _lined_sticker(spacing=0.3, half=10.0)                      # all within 1.5 R
    assert scan_line_coverage(whole, wo, c)["line_spacing_mm"] == pytest.approx(0.3, rel=0.05)


def test_rim_check_compares_the_rim_centre_with_an_independent_one():
    from cloudet.mark.stickers import (
        DETECT_DISAGREE_MM,
        DETECT_DISAGREE_WARNING,
        SPARSE_LINES_WARNING,
        rim_check,
        rim_check_warnings,
    )

    assert DETECT_DISAGREE_MM == 0.3
    pts, order = _lined_sticker(spacing=0.2)
    rim = _cir(0, (0.0, 0.0, 0.0), reasons=["circular_feature", "uv_selection"], diameter_mm=2 * R)
    chk = rim_check(rim, pts, order)
    assert chk["detect_offset_mm"] < 0.05 and chk["detect"]["mismatch"] < 0.15
    assert rim_check_warnings({**rim, "rim_check": chk}) == []
    lifted = rim_check({**rim, "center": [0.0, 0.0, 0.5]}, pts, order)        # off along the normal only
    assert lifted["detect_offset_mm"] < 0.05
    off = {**rim, "center": [0.4, 0.0, 0.0]}                                  # the rim fit 0.4 mm off
    chk = rim_check(off, pts, order)
    assert chk["detect_offset_mm"] == pytest.approx(0.4, abs=0.05)
    assert rim_check_warnings({**off, "rim_check": chk}) == [DETECT_DISAGREE_WARNING.format(d=chk["detect_offset_mm"])]
    assert rim_check_warnings({**off, "rim_check": chk}, centre_warning_mm=0.5) == []
    sparse, so = _lined_sticker(spacing=1.2)
    w = rim_check_warnings({**rim, "rim_check": rim_check(rim, sparse, so)})
    assert SPARSE_LINES_WARNING.format(gap=1.2)[:30] in " ".join(w)
    assert rim_check_warnings(rim) == []                                      # not checked: nothing to say


def test_detects_centre_is_kept_and_exported_as_a_second_marker_point(tmp_path):
    """The independent centre is saved (rim_check.detect_center); its marker
    point is the rim fit's moved in the face, and the export carries it as
    xyz_detect (through markers.json) without using it."""
    from cloudet.mark.stickers import detect_marker_point, rim_check

    pts, order = _lined_sticker(spacing=0.2, h=0.2)
    off = _cir(0, (0.4, 0.0, 0.0), reasons=["circular_feature", "uv_selection"], diameter_mm=2 * R,
               dot=_dot((0.4, 0.0, 0.0), 0.2))
    chk = rim_check(off, pts, order)
    assert np.hypot(*chk["detect_center"][:2]) < 0.05                          # the true centre
    c = {**off, "rim_check": {**chk, "detect_center": [0.1, 0.05, 0.7]}}      # off the face: only in-face counts
    assert detect_marker_point(c) == pytest.approx((0.1, 0.05, 0.2))
    assert detect_marker_point(off) is None                                    # no independent centre
    far = {**off, "rim_check": {**chk, "detect_center": [1.5, 0.0, 0.0]}}      # 1.1 mm away: another edge's
    assert detect_marker_point(far) is None and detect_marker_point(far, max_move_mm=2.0) is not None
    proj = _cloudet_project(tmp_path / "a", [c])
    out = merge_stickers(sticker_observations(proj, "scan_a"))
    save_markers(tmp_path, out.markers)
    (o,) = load_markers(tmp_path).observations
    assert o.xyz == pytest.approx((0.4, 0.0, 0.2)) and o.xyz_detect == pytest.approx((0.1, 0.05, 0.2))
    with pytest.raises(ValueError, match="xyz_detect"):
        Observation("scan_a", "S1", (0, 0, 0), xyz_detect=(0, float("nan"), 0))


def test_marker_dot_reports_the_ring_outlier_share():
    from cloudet.core.circle import marker_dot
    from cloudet.mark.stickers import RING_OUTLIERS_WARNING, dot_warnings

    pts, _, _ = _dot_cloud(np.random.default_rng(0), tilt_deg=0.0)
    c = Circle(np.array([5.0, -3.0, 0.0]), np.array([0.0, 0.0, 1.0]), 2 * R, True)
    assert marker_dot(pts, c, up=c.normal)["ring_outlier_frac"] < 0.02
    r = np.hypot(pts[:, 0] - 5.0, pts[:, 1] + 3.0)
    step = (r > 1.3 * R) & (r < 2.1 * R) & (pts[:, 0] > 5.0 + 1.2 * R)
    pts[step, 2] += 0.5                                                        # a step in the ring
    d = marker_dot(pts, c, up=c.normal)
    assert 0.1 < d["ring_outlier_frac"] < 0.3
    assert RING_OUTLIERS_WARNING.format(f=d["ring_outlier_frac"]) in dot_warnings(_cir(0, (5, -3, 0), dot=d))



def _rim_fit_without_an_independent_centre():
    from cloudet.mark.stickers import rim_check, with_rim_quality

    pts, order = _lined_sticker(spacing=0.2, h=0.0)                            # nothing raised
    rim = _cir(0, (0.0, 0.0, 0.0), reasons=["circular_feature", "uv_selection"], diameter_mm=2 * R)
    chk = rim_check(rim, pts, order)
    return {**rim, "rim_check": chk, "feature_quality": with_rim_quality({"feature_height_mm": 0.3}, chk)}


def test_a_rim_fit_without_an_independent_centre_is_said():
    """Detect finds no raised disc (a flat face): the rim check says so and
    the quality values are None (not 0)."""
    from cloudet.mark.stickers import NO_DETECT_WARNING, rim_check_warnings

    c = _rim_fit_without_an_independent_centre()
    assert c["rim_check"]["detect"] is None and c["rim_check"]["detect_offset_mm"] is None
    assert rim_check_warnings(c) == [NO_DETECT_WARNING]
    assert c["feature_quality"]["mismatch"] is None


def test_a_rim_fit_without_an_independent_centre_is_shown_as_such():
    """The tree text shows the missing values as —."""
    pytest.importorskip("PySide6")
    from cloudet.gui.mark.marker_tools import feature_quality_text

    c = _rim_fit_without_an_independent_centre()
    assert "mis —" in feature_quality_text(c) and "cov —/—" in feature_quality_text(c)


# ---------------------------------------------------------------- the rim fit's finish


def _rim_scene(rng, decoy=None):
    """A dense flat face with a sticker (raised disc + its dense edge ring) at
    the origin; ``decoy``: another, denser ring of the same radius there."""
    face = rng.uniform(-40, 40, size=(60000, 2))
    disc = np.linalg.norm(face, axis=1) < R
    z = np.where(disc, 0.3, 0.0) + rng.normal(0, 0.01, len(face))
    pts = [np.c_[face, z]]
    th = rng.uniform(0, 2 * np.pi, 2500)
    pts.append(np.c_[R * np.cos(th), R * np.sin(th), rng.normal(0, 0.01, len(th))])
    if decoy is not None:
        th = rng.uniform(0, 2 * np.pi, 6000)
        pts.append(np.c_[decoy[0] + R * np.cos(th), decoy[1] + R * np.sin(th), rng.normal(0, 0.01, len(th))])
    return np.vstack(pts)


def test_the_rim_fit_finish_converges_to_one_centre_from_any_nearby_start():
    from cloudet.core.circle import rim_fit_finish
    from cloudet.core.plane import Plane

    rng = np.random.default_rng(4)
    pts = _rim_scene(rng)
    plane = Plane(np.array([0.0, 0.0, 1.0]), 0.0)
    ends = []
    for start in ((0.3, 0.0), (-0.5, 0.6), (0.0, -0.9)):
        res, sel, rounds = rim_fit_finish(pts, plane, 2 * R, np.array([*start, 0.0]), threshold=0.5)
        ends.append(np.asarray(res.circle.center)[:2])
        assert rounds >= 1 and len(sel) > 100
    ends = np.array(ends)
    assert np.linalg.norm(ends - ends.mean(axis=0), axis=1).max() < 0.02  # one centre
    assert np.linalg.norm(ends.mean(axis=0)) < 0.05                        # the sticker's
    # its result is where it stays: finishing it again moves nothing (measuring again edits nothing)
    again, _sel, rounds = rim_fit_finish(pts, plane, 2 * R, np.array([*ends[0], 0.0]), threshold=0.5)
    assert rounds == 1 and np.linalg.norm(np.asarray(again.circle.center)[:2] - ends[0]) < 1e-4
    # no random sampling in the rounds (a RANSAC each round cycled between centres on real stickers)
    import cloudet.core.circle as circle_mod

    def no_ransac(*a, **k):
        raise AssertionError("the finish sampled at random")

    real = circle_mod.ransac_circle
    circle_mod.ransac_circle = no_ransac
    try:
        rim_fit_finish(pts, plane, 2 * R, np.array([0.3, 0.0, 0.0]), threshold=0.5)
    finally:
        circle_mod.ransac_circle = real
    # a centre that has not settled when the rounds run out is not an answer
    with pytest.raises(ValueError, match="not settled"):
        rim_fit_finish(pts, plane, 2 * R, np.array([0.0, -0.9, 0.0]), threshold=0.5, max_rounds=1)


def test_a_rim_fit_from_detect_starts_narrow_and_does_not_slide_to_another_edge():
    """Started with the click bands (6 → 3 → 1.5 mm) the fit can slide onto a
    denser edge 5 mm away; from Detect's centre (within ~0.3 mm) it starts
    with the narrow band and stays on the sticker."""
    from cloudet.core.circle import rim_fit_from_seed
    from cloudet.core.plane import Plane
    from cloudet.mark.stickers import rim_fit_from_detect

    rng = np.random.default_rng(5)
    pts = _rim_scene(rng, decoy=(5.0, 0.0))
    plane = Plane(np.array([0.0, 0.0, 1.0]), 0.0)
    start = np.array([0.2, -0.1, 0.0])
    wide, _sel = rim_fit_from_seed(pts, plane, 2 * R, start, threshold=0.5)
    assert np.linalg.norm(np.asarray(wide.circle.center)[:2] - [5.0, 0.0]) < 0.5   # the decoy wins wide
    refit = rim_fit_from_detect(pts, plane, start, 2 * R, plane_index=0, group_indices=np.arange(len(pts)))
    assert refit.entry is not None and refit.moved_mm < 0.5
    assert np.linalg.norm(np.asarray(refit.entry["center"])[:2]) < 0.1


def test_cloudet_migrate_goes_on_past_a_file_it_cannot_read_and_names_it(tmp_path, capsys):
    from cloudet.cli import main
    from cloudet.data.schema import MigrationError, migrate_project
    from cloudet.data.markers import markers_path

    (tmp_path / "scans.json").write_text(json.dumps({"version": 2, "units": "mm", "scans": [
        {"id": "a", "cloud": "a.ply", "fixed": True}, {"id": "b", "cloud": "b.ply"}]}))
    ga, gb = tmp_path / "scans" / "a" / "groups", tmp_path / "scans" / "b" / "groups"
    ga.mkdir(parents=True)
    gb.mkdir(parents=True)
    (ga / "group_000.json").write_text(json.dumps({"group_id": 0, "fit": {"planes": [
        {"plane_index": 0, "abcd": [0.0, 0.0, 1.0, -2.0]}]}}))
    (gb / "group_000.json").write_text("{\n broken")
    mp = markers_path(tmp_path)
    mp.parent.mkdir()
    mp.write_text(json.dumps({"version": 2, "observations": [
        {"scan": "a", "marker": "S001", "xyz": [1, 2, 3.3], "class": "sticker"}]}))
    with pytest.raises(MigrationError) as e:
        migrate_project(tmp_path, dry_run=True)
    assert str(gb / "group_000.json") in e.value.errors[0] and len(e.value.changed) == 2
    assert main(["migrate", str(tmp_path)]) == 1
    out = capsys.readouterr()
    assert "updated 2 file(s)" in out.out and str(gb / "group_000.json") in out.err
    doc = read_project_json(mp)
    assert doc["version"] == 3 and doc["observations"][0]["use"] is False  # written on disk, not only on reading
    assert (gb / "group_000.json").read_text() == "{\n broken"


def test_cloudet_migrate_leaves_a_markers_file_of_the_wrong_shape_as_it_is(tmp_path):
    from cloudet.data.schema import MigrationError, migrate_project
    from cloudet.data.markers import markers_path

    (tmp_path / "scans.json").write_text(json.dumps({"version": 2, "units": "mm", "scans": [
        {"id": "a", "cloud": "a.ply", "fixed": True}]}))
    mp = markers_path(tmp_path)
    mp.parent.mkdir()
    for bad in ({"version": 2, "observations": {"keep": "me"}}, {"version": 1, "observations": ["x"]}):
        mp.write_text(json.dumps(bad))
        before = mp.read_bytes()
        with pytest.raises(MigrationError, match="observations"):
            migrate_project(tmp_path)
        assert mp.read_bytes() == before
