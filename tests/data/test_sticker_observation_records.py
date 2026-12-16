from __future__ import annotations

import json
import numpy as np
import pytest
from cloudet.core.se3 import apply, make_transform, so3_exp
from cloudet.data.formats import MARKERS, SCANS, store_payload
from cloudet.data.markers import (
    MarkerSet,
    Observation,
    load_markers,
    markers_path,
    parse_markers_text,
    save_markers,
)
from cloudet.data.records import UnsupportedRecord
from cloudet.data.scans import Scan, ScanSet
from cloudet.register.adjust import AdjustOptions, adjust
from tests.support.project_records import read_project_json, write_project_record


def sticker_observation(scan="scan_1", marker="S001", face=(4.0, 5.0, 6.0), h=0.2, **kw):
    """A version 3 sticker observation: xyz = face_xyz + h_dot · normal."""
    return Observation(scan, marker, (face[0], face[1], face[2] + h), kind="sticker", normal=(0.0, 0.0, 1.0),
                       offset_mm=h, face_xyz=face, offset_n=kw.pop("offset_n", 800),
                       offset_sigma_mm=kw.pop("offset_sigma_mm", 0.002), **kw)


def test_observation_schema_roundtrip(tmp_path):
    obs = [Observation("scan_1", "T1", (1.0, 2.0, 3.0)),
           sticker_observation(sigma_mm=0.05, fit_sigma_mm=0.012)]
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


def test_xyz_matches_face_plus_dot_height(tmp_path):
    """face_xyz, normal and offset_mm rebuild xyz. Writing a sticker where they
    disagree is refused; reading one keeps the rest of the file usable and
    reads that sticker as not used, with a note.

    A sticker xyz must be its face point plus the dot height.
    """
    bad = Observation("scan_1", "S001", (4.0, 5.0, 6.3), kind="sticker", normal=(0, 0, 1), offset_mm=0.2,
                      face_xyz=(4.0, 5.0, 6.0))
    with pytest.raises(ValueError, match="S001.*xyz.*face_xyz"):
        save_markers(tmp_path, MarkerSet([bad]))
    assert not markers_path(tmp_path).exists()
    save_markers(tmp_path, MarkerSet([sticker_observation(), sticker_observation(marker="S002", face=(9.0, 9.0, 9.0))]))
    doc = read_project_json(markers_path(tmp_path))
    doc["observations"][1]["xyz"][2] += 0.1                       # edited by hand
    write_project_record(markers_path(tmp_path), MARKERS, doc)
    ok, edited = load_markers(tmp_path).observations
    assert ok.use and ok == sticker_observation()
    assert not edited.use and "xyz is not face_xyz + offset_mm * normal" in edited.note
    with pytest.raises(ValueError, match="offset_n"):
        sticker_observation(offset_n=-1)
    with pytest.raises(ValueError, match="offset_sigma_mm"):
        sticker_observation(offset_sigma_mm=-0.1)


def test_text_class_is_optional():
    rows = parse_markers_text("scan,marker,x,y,z,class\nscan_1,S1,0,0,0,Sticker\nscan_1,T1,1,1,1,\n")
    assert [row.kind for row in rows] == ["sticker", "cone"]


def test_unknown_marker_class_is_refused():
    with pytest.raises(ValueError, match="class"):
        Observation("scan_1", "X", (0, 0, 0), kind="Bad Name")


def test_zero_normal_is_refused():
    with pytest.raises(ValueError, match="normal"):
        Observation("scan_1", "X", (0, 0, 0), normal=(0, 0, 0))


def test_sticker_has_own_variance_factor():
    """Sticker class gets its own variance factor."""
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
    res = adjust(scans, MarkerSet(obs, sigma_mm=0.02), options=AdjustOptions(variance_components=True))
    assert set(res.classes) == {"markers", "markers:sticker"}  # no edges: not reported
    assert res.classes["markers:sticker"].count == 20
    assert res.classes["markers:sticker"].weight_scale == pytest.approx(0.25, rel=0.6)  # (0.05/0.1)^2
    assert res.classes["markers"].weight_scale == pytest.approx(1.0, rel=0.6)
    assert {o.kind for o in res.observations} == {"cone", "sticker"}

    held = adjust(scans, MarkerSet(obs, sigma_mm=0.02), options=AdjustOptions(variance_components=True,
                  fixed_variance=("markers:sticker",)))
    assert held.classes["markers:sticker"].weight_scale == 1.0
    assert held.classes["markers:sticker"].variance_factor > 2.0
    # over-weighted stickers pull the pose; the cones absorb it
    assert held.classes["markers"].weight_scale < res.classes["markers"].weight_scale


@pytest.fixture(params=[1, 2])
def older_marker_file(tmp_path, request):

    version = request.param
    path = markers_path(tmp_path)
    path.parent.mkdir(parents=True)
    store_payload(tmp_path / "scans.json", SCANS, {"scans": [
        {"id": "a", "cloud": "a.ply", "fixed": True}]})
    path.write_text(json.dumps({"version": version, "observations": [
        {"scan": "a", "marker": "T1", "xyz": [1, 2, 3]},
        {"scan": "a", "marker": "S001", "xyz": [1, 2, 3.3], "class": "sticker", "normal": [0, 0, 1],
         "offset_mm": 0.3, "note": "mine"},
    ]}))
    return tmp_path, path, version


def test_old_marker_file_keeps_bytes(older_marker_file):
    """Loading older markers leaves original bytes."""
    root, path, _ = older_marker_file
    original = path.read_bytes()
    with pytest.raises(UnsupportedRecord, match="missing record header|unsupported marker observation version|unsupported version"):
        load_markers(root)
    assert path.read_bytes() == original


def test_missing_silver_dot_is_unused(tmp_path):
    """Current sticker without silver dot is unused."""
    store_payload(tmp_path / "scans.json", SCANS, {"scans": [
        {"id": "a", "cloud": "a.ply", "fixed": True}]})
    path = markers_path(tmp_path)
    path.parent.mkdir(parents=True)
    write_project_record(path, MARKERS, {"version": 3, "observations": [
        {"scan": "a", "marker": "S002", "xyz": [1, 2, 3], "class": "sticker"}]})
    assert not load_markers(tmp_path).observations[0].use
