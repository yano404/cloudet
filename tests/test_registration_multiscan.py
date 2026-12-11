"""Multi-scan projects: import, prune, fingerprint, sticker table / export, GUI switching."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cloudet.core.plyio import write_ply_xyz
from cloudet.data.store import SourceInfo, save_manifest
from support import save_group
from support import read_project_json
from cloudet.core.picking import PickParams
from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
from cloudet.data.scans import Scan, ScanSet
from cloudet.data.markers import markers_path
from cloudet.data.layout import PHASE_MEASURE, PHASE_REGISTER, measure_dir, phase_dir, scan_dir
from cloudet.data.scan_projects import (
    add_scans,
    import_single_project,
    is_multiscan,
    is_new_project,
    ply_files_in,
    propose_scans,
    scan_display_xyz,
)
from cloudet.mark.sticker_table import marker_rows, sticker_table, export_markers
from support import load_phase_docs, load_scan_docs
from cloudet.data.scans import load_scans, save_scans
from cloudet.mark.stickers import merge_stickers, StickerCircle


def _feature(i, center, *, name=None, status="ok", diameter=20.32):
    return {
        "circle_index": i,
        "center": list(center),
        "normal": [0.0, 0.0, 1.0],
        "diameter_mm": diameter,
        "diameter_fixed": True,
        "name": name or f"S{i + 1:03d}",
        "name_auto": name is None,
        "status": status,
        "reasons": ["circular_feature", "uv_selection"],  # a rim fit: exportable
        "center_sigma_mm": 0.02,
        "normal_offset_mm": 0.3,
        "feature_normal": [0.0, 0.0, 1.0],
        "feature_quality": {"feature_height_mm": 0.3, "center_sigma_mm": 0.02, "mismatch": 0.03,
                            "warnings": [] if status == "ok" else ["feature only partly covered"]},
        "dot": _dot(center, 0.3),
    }


def _dot(face_xyz, h, n_dot=500, **extra):
    """A circle's ``dot`` record (core.circle.marker_dot): marker point = face_xyz + h · z."""
    return {"face_xyz": [float(x) for x in face_xyz], "normal": [0.0, 0.0, 1.0], "height_mm": h,
            "n_dot": n_dot, "height_sigma_mm": None if h is None else 0.002, "n_ring": 400,
            "ring_rms_mm": 0.03, "ring_coverage": 1.0,
            "params": {"ring": [1.3, 2.1], "dot_radius_mm": 3.0, "slab_mm": 2.0}, **extra}


def _plane():
    return {"plane_index": 0, "normal": [0.0, 0.0, 1.0], "d": 0.0, "n_points": 10,
            "status": "ok", "mad_sigma_mm": 0.01, "threshold_mm": 0.5}


def _save_project(d: Path, circles, *, gid=0, n_points=100):
    pts = np.zeros((10, 3))
    save_group(d, gid, f"G{gid}", points=pts, indices=np.arange(10), coarse_plane=None,
               clicked=None, fit_summary={"planes": [_plane()], "circles": circles})
    save_manifest(d, SourceInfo(path="x.ply", n_points=n_points), PickParams(), n_groups=1)


def _root(tmp_path, ids=("scan_5", "scan_6"), n_points=100):
    root = tmp_path / "proj"
    (root / "ply").mkdir(parents=True)
    scans = []
    for k, sid in enumerate(ids):
        write_ply_xyz(root / "ply" / f"{sid}.ply", np.random.default_rng(k).normal(size=(n_points, 3)))
        scans.append(Scan(sid, f"ply/{sid}.ply", fixed=k == 0))
    save_scans(root, ScanSet(scans))
    return root


def test_phase_dirs_keep_register_and_measure_groups_apart(tmp_path):
    root = _root(tmp_path, ids=("scan_5",))
    assert phase_dir(root, "scan_5", PHASE_REGISTER) == scan_dir(root, "scan_5")
    assert phase_dir(root, "scan_5", PHASE_MEASURE) == measure_dir(root, "scan_5")
    _save_project(scan_dir(root, "scan_5"), [_feature(0, (1, 2, 3))])
    _save_project(measure_dir(root, "scan_5"), [], gid=0)
    save_group(
        measure_dir(root, "scan_5"), 1, "Det", points=np.zeros((10, 3)), indices=np.arange(10),
        coarse_plane=None, clicked=None, fit_summary={"planes": [_plane()], "circles": []},
    )
    assert len(load_scan_docs(root, "scan_5")) == 1
    assert len(load_phase_docs(root, "scan_5", PHASE_MEASURE)) == 2
    assert load_phase_docs(root, "scan_5", PHASE_REGISTER)[0]["name"] == "G0"


def test_new_project_gets_scans_from_files_without_copying(tmp_path):
    root = tmp_path / "new"
    root.mkdir()
    (root / "settings.json").write_text("{}")
    assert is_new_project(root) and not is_multiscan(root)
    data = tmp_path / "data"
    data.mkdir()
    for k in (6, 5):
        write_ply_xyz(data / f"surface_scan_{k}.ply", np.zeros((10 + k, 3)))
    (data / "notes.txt").write_text("")
    files = ply_files_in(data)
    assert [f.name for f in files] == ["surface_scan_5.ply", "surface_scan_6.ply"]

    new = propose_scans(root, files)
    assert [(s.id, s.n_points, s.fixed) for s in new] == [("scan_5", 15, True), ("scan_6", 16, False)]
    assert new[0].cloud == "../data/surface_scan_5.ply"
    scans = add_scans(root, new)
    assert is_multiscan(root) and not is_new_project(root)
    assert scan_dir(root, "scan_6").is_dir() and not list(root.rglob("*.ply"))

    assert propose_scans(root, files, scans) == []
    other = tmp_path / "other"
    other.mkdir()
    write_ply_xyz(other / "scan_5.ply", np.zeros((3, 3)))
    (again,) = propose_scans(root, [other / "scan_5.ply"], scans)
    assert again.id == "scan_5_2" and not again.fixed

    old = tmp_path / "old"
    _save_project(old, [])
    assert not is_new_project(old)


def test_scan_display_points_are_decimated_once_and_cached_in_the_scan(tmp_path):
    root = _root(tmp_path, n_points=500)
    scan = load_scans(root).get("scan_6")
    calls = []
    kw = dict(voxel_size=0.0, max_points=100, backend="numpy")
    xyz = scan_display_xyz(root, scan, on_decimate=calls.append, **kw)
    assert calls == [500] and 0 < len(xyz) <= 100
    again = scan_display_xyz(root, scan, on_decimate=calls.append, **kw)
    assert calls == [500] and np.array_equal(again, xyz)
    assert (scan_dir(root, "scan_6") / "cache").is_dir()


def test_import_single_project_checks_size_and_refuses_overwrite(tmp_path):
    root = _root(tmp_path)
    src = tmp_path / "single"
    _save_project(src, [_feature(0, (0, 0, 0))])
    with pytest.raises(ValueError, match="100"):
        import_single_project(root, "scan_5", src, expected_n_points=99)
    dest = import_single_project(root, "scan_5", src, expected_n_points=100)
    assert dest == scan_dir(root, "scan_5")
    assert len(load_scan_docs(root, "scan_5")) == 1
    assert (dest / "manifest.json").is_file()
    with pytest.raises(FileExistsError):
        import_single_project(root, "scan_5", src, expected_n_points=100)
    assert is_multiscan(root) and not is_multiscan(src)
    assert load_scan_docs(root, "scan_6") == []


def test_merge_stickers_clears_scans_without_circles():
    old = MarkerSet([
        Observation("scan_6", "S009", (0.0, 0.0, 0.0), kind="sticker", sigma_mm=0.1),
        Observation("scan_6", "T1", (1.0, 0.0, 0.0)),
    ], sigma_mm=0.02)
    c = StickerCircle("scan_5", None, (5.0, 0.0, 0.0), (0, 0, 1.0), None, None, "G0/cir0")
    keep = merge_stickers([c], old)
    assert {o.marker for o in keep.markers.observations} == {"S009", "T1", "S001"}
    cleared = merge_stickers([c], old, scans=["scan_5", "scan_6"])
    assert {o.marker for o in cleared.markers.observations} == {"T1", "S001"}


def test_sticker_table_matches_by_position_and_export_keeps_cones(tmp_path):
    root = _root(tmp_path)
    save_markers(root, MarkerSet([Observation("scan_5", "T1", (9.0, 9.0, 9.0))], sigma_mm=0.02))
    _save_project(scan_dir(root, "scan_5"), [
        _feature(0, (100.0, 0.0, 0.0)),
        _feature(1, (300.0, 0.0, 0.0), status="warn"),
        _feature(2, (500.0, 0.0, 0.0), diameter=12.0),
    ])
    live = {"scan_6": [{"group_id": 0, "name": "G0", "fit": {"planes": [_plane()], "circles": [
        _feature(0, (100.9, 0.2, 0.0)), _feature(1, (200.0, 0.0, 0.0), name="P_B")]}}]}
    rows, merged = sticker_table(root, ["scan_5", "scan_6"], live, sigma_mm=0.1)
    by = {(r.scan, r.source): r for r in rows}
    a5, a6 = by[("scan_5", "G0/cir0")], by[("scan_6", "G0/cir0")]
    assert a5.used and a6.used and a5.export_name == a6.export_name and a5.n_scans == 2
    assert not by[("scan_5", "G0/cir1")].used  # warned
    assert not by[("scan_5", "G0/cir2")].used  # other diameter
    assert by[("scan_6", "G0/cir1")].export_name == "P_B"

    path = export_markers(root, merged)
    m = load_markers(root)
    assert {o.marker for o in m.observations if o.kind == "cone"} == {"T1"}
    st = [o for o in m.observations if o.kind == "sticker"]
    assert len(st) == 3 and all(o.sigma_mm == 0.1 for o in st)
    assert path.with_name("markers.json.bak").is_file()

    _, warned = sticker_table(root, ["scan_5", "scan_6"], live, include_warned=True)
    assert sum(1 for o in warned.markers.observations if o.kind == "sticker") == 4


def test_a_rim_fit_whose_finish_failed_is_not_exported(tmp_path):
    """Every exported centre comes from the rim fit (by hand, from a click, or
    started at Detect's centre); one whose finish failed is not exported and says so."""
    root = _root(tmp_path)
    by_hand = _feature(0, (100.0, 0.0, 0.0))
    from_detect = dict(_feature(1, (300.0, 0.0, 0.0)), reasons=["circular_feature", "rim_detect"])
    failed = dict(_feature(3, (700.0, 0.0, 0.0)), reasons=["circular_feature", "rim_detect"],
                  rim_finish={"failed": "the narrow-band rim fit moved 1.20 mm from this centre (more than 1 mm)",
                              "moved_mm": 1.2})
    _save_project(scan_dir(root, "scan_5"), [by_hand, from_detect, failed])
    rows, merged = sticker_table(root, ["scan_5"])
    by = {r.source: r for r in rows}
    assert by["G0/cir0"].used and by["G0/cir1"].used
    assert not by["G0/cir3"].used and any("1.20 mm" in w and "by hand" in w for w in by["G0/cir3"].warnings)
    assert sum(1 for o in merged.markers.observations if o.kind == "sticker") == 2
    (w,) = [w for w in merged.warnings if "not exported" in w]   # said before export
    assert "G0/cir3" in w and "G0/cir0" not in w
    # one that moved too far is not exported either
    wandered = dict(_feature(4, (900.0, 0.0, 0.0)), rim_finish={"failed": "the narrow-band rim fit moved 2.40 mm",
                                                                 "moved_mm": 2.4})
    _save_project(scan_dir(root, "scan_5"), [by_hand, wandered])
    rows, _ = sticker_table(root, ["scan_5"])
    r = next(r for r in rows if r.source == "G0/cir4")
    assert not r.used and any("2.40 mm" in w and "again" in w for w in r.warnings)


def test_two_circles_of_one_scan_at_one_place_are_reported():
    from cloudet.mark.stickers import merge_stickers, StickerCircle

    def circ(scan, x, src):
        return StickerCircle(scan, None, (x, 0.0, 0.0), (0.0, 0.0, 1.0), None, None, src)

    merged = merge_stickers([circ("A", 0.0, "G0/cir0"), circ("A", 0.4, "G0/cir1"), circ("B", 0.2, "G0/cir0")])
    assert any(w.startswith("A: G0/cir0 and G0/cir1 are 0.40 mm apart") for w in merged.warnings), merged.warnings


def test_sticker_table_exports_silver_dot_points_and_says_what_is_not(tmp_path):
    from cloudet.mark.stickers import FEW_DOT_POINTS, NO_DOT_WARNING, NOT_MEASURED_WARNING

    root = _root(tmp_path)
    ok = dict(_feature(0, (100.0, 0.0, 0.0)), dot=_dot((100.0, 0.0, 0.25), 0.2, n_dot=640))
    old = {k: v for k, v in _feature(1, (200.0, 0.0, 0.0)).items() if k != "dot"}   # made before the dot
    no_dot = dict(_feature(2, (300.0, 0.0, 0.0)), dot=_dot((300.0, 0.0, 0.0), None, n_dot=0))
    few = dict(_feature(3, (400.0, 0.0, 0.0)), dot=_dot((400.0, 0.0, 0.0), 0.2, n_dot=FEW_DOT_POINTS - 1))
    _save_project(scan_dir(root, "scan_5"), [ok, old, no_dot, few])
    rows, merged = sticker_table(root, ["scan_5"])
    by = {r.source: r for r in rows}
    r = by["G0/cir0"]
    assert r.used and r.center == pytest.approx((100.0, 0.0, 0.45))
    assert (r.dot_height_mm, r.dot_n, r.height_mm) == (0.2, 640, 0.3)   # black-print height: shown only
    assert not by["G0/cir1"].used and NOT_MEASURED_WARNING in by["G0/cir1"].warnings
    assert by["G0/cir1"].center is None                                  # no marker point: no position
    assert not by["G0/cir2"].used and NO_DOT_WARNING in by["G0/cir2"].warnings
    assert by["G0/cir3"].used and any("points on the silver dot" in w for w in by["G0/cir3"].warnings)
    o = next(o for o in merged.markers.observations if o.note == "G0/cir0")
    assert o.xyz == pytest.approx((100.0, 0.0, 0.45)) and o.face_xyz == (100.0, 0.0, 0.25)
    assert (o.offset_mm, o.offset_n, o.offset_sigma_mm) == (0.2, 640, 0.002)
    (w,) = [w for w in merged.warnings if "not exported" in w]           # every one said before export
    assert w.startswith("2 selected circle(s) are not exported")
    assert "scan_5 G0/cir1 S002 (marker point not measured" in w and "scan_5 G0/cir2 S003 (no points on the silver dot" in w


def test_exported_circles_with_quality_warnings_are_listed_before_export(tmp_path):
    from cloudet.mark.stickers import DETECT_DISAGREE_WARNING

    root = _root(tmp_path)
    rim = dict(_feature(0, (100.0, 0.0, 0.0)), reasons=["circular_feature", "uv_selection"],
               rim_check={"detect_offset_mm": 0.45, "detect": {"mismatch": 0.05}, "line_gap_mm": 0.2})
    fine = dict(_feature(1, (200.0, 0.0, 0.0)), reasons=["circular_feature", "uv_selection"],
                rim_check={"detect_offset_mm": 0.1, "detect": {"mismatch": 0.05}, "line_gap_mm": 0.2})
    _save_project(scan_dir(root, "scan_5"), [rim, fine])
    rows, merged = sticker_table(root, ["scan_5"])
    assert all(r.used for r in rows)                                   # exported all the same
    assert DETECT_DISAGREE_WARNING.format(d=0.45) in rows[0].warnings and not rows[1].warnings
    assert not any("exported with warnings" in w for w in merged.warnings)
    (w,) = [w for w in merged.notes if "exported with warnings" in w]
    assert w.startswith("1 circle(s) exported with warnings") and "scan_5 G0/cir0 S001 (rim centre 0.45 mm" in w


def test_stickers_are_exported_with_their_normal_and_no_sigmas_of_their_own(tmp_path):
    """The sticker noise along the normal and in the face is a setting of the
    adjustment (it applies at Adjust); the export writes only the normal."""
    root = _root(tmp_path)
    _save_project(scan_dir(root, "scan_5"), [_feature(0, (100.0, 0.0, 0.0))])
    _rows, merged = sticker_table(root, ["scan_5"], sigma_mm=0.1)
    export_markers(root, merged)
    (o,) = [o for o in load_markers(root).observations if o.kind == "sticker"]
    assert (o.sigma_mm, o.sigma_n_mm, o.sigma_t_mm, o.normal) == (0.1, None, None, (0.0, 0.0, 1.0))


def _cones(root):
    save_markers(root, MarkerSet([
        Observation("scan_5", "T1", (1.0, 2.0, 3.0), note="probe"),
        Observation("scan_6", "T1", (1.5, 2.0, 3.0)),
        Observation("scan_6", "T2", (9.0, 9.0, 9.0), use=False, note="cone not seated"),
        Observation("scan_5", "T2", (8.0, 9.0, 9.0)),
    ], sigma_mm=0.03))


def test_marker_rows_list_the_stickers_and_the_hand_entered_markers(tmp_path):
    """One table: stickers (from the circles) and every other class from
    markers.json, each with its class, scan, name, position, use, note and
    the number of scans that use the name."""
    root = _root(tmp_path)
    _save_project(scan_dir(root, "scan_5"), [_feature(0, (100.0, 0.0, 0.0))])
    _save_project(scan_dir(root, "scan_6"), [_feature(0, (100.2, 0.0, 0.0))])
    _cones(root)
    rows = marker_rows(*sticker_table(root, ["scan_5", "scan_6"]))
    by = {(r.kind, r.scan, r.name): r for r in rows}
    s5 = by[("sticker", "scan_5", "S001")]
    assert s5.use and s5.n_scans == 2 and s5.sticker is not None and s5.note == "G0/cir0"
    assert s5.xyz == pytest.approx((100.0, 0.0, 0.3))
    t1 = by[("cone", "scan_5", "T1")]
    assert (t1.xyz, t1.use, t1.note, t1.n_scans, t1.sticker) == ((1.0, 2.0, 3.0), True, "probe", 2, None)
    t2 = by[("cone", "scan_6", "T2")]
    assert (t2.use, t2.note, t2.n_scans) == (False, "cone not seated", 1)  # its unused row is not counted
    assert [r.kind for r in rows].count("cone") == 4


def test_the_marker_list_has_marker_circles_only_and_only_marker_points(tmp_path):
    """Circles that are not markers (no circular-feature fit) are not listed;
    a marker whose silver-dot point could not be measured has no position
    (not its circle centre in its place) and says why."""
    root = _root(tmp_path)
    hole = {**_feature(1, (300.0, 0.0, 0.0)), "reasons": ["uv_selection"], "name": "H1"}
    no_dot = {**_feature(2, (500.0, 0.0, 0.0)), "dot": _dot((500.0, 0.0, 0.0), None, n_dot=2, reason="few_dot_points")}
    _save_project(scan_dir(root, "scan_5"), [_feature(0, (100.0, 0.0, 0.0)), hole, no_dot])
    rows, merged = sticker_table(root, ["scan_5"])
    assert [r.source for r in rows] == ["G0/cir0", "G0/cir2"]
    lost = rows[1]
    assert lost.center is None and not lost.used and any("no marker point" in w for w in lost.warnings)
    m = {r.sticker.source: r for r in marker_rows(rows, merged)}
    assert m["G0/cir2"].xyz is None and m["G0/cir0"].xyz == pytest.approx((100.0, 0.0, 0.3))


def test_marker_rows_show_the_residuals_of_the_last_adjustment(tmp_path):
    """Stickers: along the normal and in the face; cones (isotropic): 3-D."""
    root = _root(tmp_path)
    _save_project(scan_dir(root, "scan_5"), [_feature(0, (100.0, 0.0, 0.0))])
    _cones(root)
    doc = {"observations": [
        {"scan": "scan_5", "marker": "S001", "kind": "sticker", "residual_mm": [0.0, 0.03, 0.04],
         "residual_normal_mm": 0.04, "residual_tangent_mm": 0.03},
        {"scan": "scan_5", "marker": "T1", "kind": "cone", "residual_mm": [0.0, 0.003, 0.004]},
    ]}
    rows = marker_rows(*sticker_table(root, ["scan_5", "scan_6"]), doc)
    by = {(r.kind, r.scan, r.name): r for r in rows}
    s = by[("sticker", "scan_5", "S001")]
    assert (s.residual_normal_mm, s.residual_tangent_mm) == (0.04, 0.03)
    c = by[("cone", "scan_5", "T1")]
    assert c.residual_mm == pytest.approx(0.005) and c.residual_normal_mm is None
    assert by[("cone", "scan_5", "T2")].residual_mm is None   # not in that adjustment
    assert marker_rows(*sticker_table(root, ["scan_5"]))[0].residual_mm is None  # no adjustment


def test_export_replaces_the_stickers_of_an_older_file(tmp_path):
    import json as _json

    root = _root(tmp_path)
    path = markers_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_json.dumps({"version": 2, "units": "mm", "observations": [
        {"scan": "scan_5", "marker": "T1", "xyz": [9, 9, 9]},
        {"scan": "scan_5", "marker": "S001", "xyz": [100, 0, 0.3], "class": "sticker",
         "normal": [0, 0, 1], "offset_mm": 0.3},
    ]}))
    _save_project(scan_dir(root, "scan_5"), [_feature(0, (100.0, 0.0, 0.0))])
    original = path.read_bytes()
    _rows, merged = sticker_table(root, ["scan_5"])
    assert path.read_bytes() == original
    export_markers(root, merged)
    assert path.with_suffix(".v2.bak.json").read_bytes() == original
    assert read_project_json(path)["version"] == 3
    obs = load_markers(root).observations
    assert [(o.kind, o.marker, o.use) for o in obs] == [("cone", "T1", True), ("sticker", "S001", True)]
    assert obs[1].xyz == pytest.approx((100.0, 0.0, 0.3)) and obs[1].face_xyz == (100.0, 0.0, 0.0)


# --- hand-entered markers -------------------------------------------------------


def _with_stickers(root):
    _save_project(scan_dir(root, "scan_5"), [_feature(0, (100.0, 0.0, 0.0), name="P1")])
    _rows, merged = sticker_table(root, ["scan_5"])
    export_markers(root, merged)


def test_hand_entered_markers_replace_the_old_ones_and_keep_stickers(tmp_path):
    """Export markers… with hand-entered markers (as the Markers dock does)."""
    def export(manual):
        export_markers(root, sticker_table(root, [], manual=manual)[1])

    root = _root(tmp_path)
    _with_stickers(root)
    export([Observation("scan_5", "T1", (1, 2, 3)), Observation("scan_6", "T1", (1, 2, 3.2))])
    assert [o.marker for o in load_markers(root).observations if o.kind == "cone"] == ["T1", "T1"]
    export([Observation("scan_6", "T2", (4, 5, 6), sigma_mm=0.02, note="probe")])
    m = load_markers(root)
    assert [(o.kind, o.scan, o.marker) for o in m.observations] == [("cone", "scan_6", "T2"), ("sticker", "scan_5", "P1")]
    assert m.observations[0].sigma_mm == 0.02 and m.observations[0].note == "probe"
    assert markers_path(root).with_name("markers.json.bak").is_file()


def test_hand_entered_markers_are_checked(tmp_path):
    from cloudet.data.marker_checks import check_manual_markers

    root = _root(tmp_path)
    _with_stickers(root)
    ok = [Observation("scan_5", "T1", (0, 0, 0)), Observation("scan_6", "T1", (0, 0, 0.5))]
    assert check_manual_markers(root, ok) == ([], [])
    bad = [
        Observation("scan_9", "T1", (0, 0, 0)),                    # no such scan
        Observation("scan_5", "T2", (0, 0, 0)), Observation("scan_5", "T2", (1, 0, 0)),  # twice
        Observation("scan_5", "P1", (0, 0, 0)),                    # also a sticker of scan_5
        Observation("scan_6", "S9", (0, 0, 0), kind="sticker"),     # stickers come from circles
    ]
    errors, _ = check_manual_markers(root, bad)
    joined = " | ".join(errors)
    for part in ("'scan_9' is not in scans.json", "marker 'T2'", "marker 'P1'", "class 'sticker'"):
        assert part in joined, joined
    far = [Observation("scan_5", "T1", (0, 0, 0)), Observation("scan_6", "T1", (0, 0, 2.0))]
    errors, warnings = check_manual_markers(root, far)
    assert not errors and len(warnings) == 1 and "'T1'" in warnings[0]


# --- GUI: scan switching ---------------------------------------------------------

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402

from cloudet.gui.window import NewWindow  # noqa: E402


@pytest.fixture
def open_mark(qapp):
    windows = []

    def open_project(root):
        window = NewWindow(root)
        windows.append(window)
        window.show()
        messages = []
        window.statusBar().messageChanged.connect(messages.append)
        window.raise_errors = True
        window.set_workspace("mark")
        host = window.mark_page
        host.status_messages = messages
        return host

    yield open_project
    for window in windows:
        window.mark_page.outer.project_state.mark.discard_all()
        window.close()


def _set_groups(win, dicts):
    """Replace the open scan's groups (as the GUI would, through commands)."""
    with win.outer.project_state.mark.transaction():
        win.outer.project_state.mark.delete_groups(win.outer.project_state.mark.doc().ids)
        for d in dicts:
            win.outer.project_state.mark.add_group(d["indices"], name=d["name"], fit=d["fit"])


def _choose(win, sid):
    win.scans_panel.open_cloud_now(sid)


def _rows(win):
    tree = win.groups_panel.tree
    return {row.data(0, Qt.UserRole)[1]: row
            for index in range(tree.topLevelItemCount()) if (row := tree.topLevelItem(index)).data(0, Qt.UserRole)}


@pytest.mark.rendering
def test_project_open_opens_the_fixed_scan_with_its_cloud(open_mark, tmp_path):
    """The scan shown as open is: its groups and its cloud."""
    root = _root(tmp_path)
    _save_project(scan_dir(root, "scan_5"), [_feature(0, (1, 2, 3))])
    win = open_mark(root)
    assert win.state.open_scan == "scan_5"
    assert len(win.state.full_points) == 100
    assert len(win.edits.groups) == 1 and win.edits.groups[0]["fit"]["circles"]
    _choose(win, "scan_5")  # Open again: the same cloud, kept
    assert len(win.state.full_points) == 100 and len(win.edits.groups) == 1


@pytest.mark.rendering
def test_project_open_without_the_scans_cloud_opens_its_groups_and_says_why(open_mark, tmp_path):
    """A cloud on a disk not mounted: the project still opens (groups, markers); Open loads it later."""
    root = _root(tmp_path)
    _save_project(scan_dir(root, "scan_5"), [_feature(0, (1, 2, 3))])
    (root / "ply" / "scan_5.ply").rename(root / "ply" / "away.ply")
    win = open_mark(root)
    assert win.state.open_scan == "scan_5" and len(win.state.full_points) == 0 and len(win.edits.groups) == 1
    assert any("groups only, its cloud is not found" in m for m in win.status_messages)


@pytest.mark.rendering
def test_switching_keeps_session_and_save_all_writes_all(open_mark, tmp_path):
    root = _root(tmp_path)
    _save_project(scan_dir(root, "scan_6"), [_feature(0, (100.9, 0.2, 0.0))])
    win = open_mark(root)
    assert list(_rows(win)) == ["scan_5", "scan_6"]
    assert win.state.open_scan == "scan_5" and len(win.state.full_points) == 100

    _choose(win, "scan_5")
    assert win.state.project_dir == scan_dir(root, "scan_5") and len(win.state.full_points) == 100
    assert win.edits.groups == () and not win.scans_panel.has_dirty_groups()

    _set_groups(win, [{"id": 0, "name": "G0", "indices": np.arange(10),
                       "fit": {"planes": [_plane()], "circles": [_feature(0, (100.0, 0.0, 0.0))]}}])
    assert win.stickers.table.rowCount() == 2  # one live in scan_5, one saved in scan_6
    assert win.scans_panel.has_dirty_groups()

    # Switching keeps scan_5 edits in the session (no prompt).
    _choose(win, "scan_6")
    assert win.state.open_scan == "scan_6" and len(win.edits.groups) == 1
    assert load_scan_docs(root, "scan_5") == []  # not on disk yet
    assert win.scans_panel.has_dirty_groups()  # scan_5 still dirty in session

    # Back to scan_5 restores the session edit.
    _choose(win, "scan_5")
    assert win.state.open_scan == "scan_5" and len(win.edits.groups) == 1
    assert win.edits.groups[0]["name"] == "G0"

    # Save All writes every dirty scan (here scan_5).
    win.stickers.save_all_scans()
    assert not win.scans_panel.has_dirty_groups()
    assert len(load_scan_docs(root, "scan_5")) == 1
    assert _rows(win)["scan_5"].text(1) == "1 markers"

    # Empty scan_6 in session, then Save All clears it on disk.
    _choose(win, "scan_6")
    _set_groups(win, [])
    assert win.scans_panel.has_dirty_groups()
    win.stickers.save_all_scans()
    assert not win.scans_panel.has_dirty_groups()
    assert load_scan_docs(root, "scan_6") == []


@pytest.mark.rendering
def test_saving_the_scans_writes_every_scans_stickers_to_markers_json(open_mark, tmp_path):
    """Mark's Save (Ctrl+S) gathers every scan's stickers again and writes markers.json: what Export markers…
    writes (layout design K6), without asking; a circle not written stays in the table with why."""
    root = _root(tmp_path)
    _save_project(scan_dir(root, "scan_6"), [_feature(0, (100.9, 0.2, 0.0))])
    save_markers(root, MarkerSet([Observation("scan_5", "T1", (1, 2, 3)), Observation("scan_6", "T1", (1, 2, 3.1))]))
    win = open_mark(root)
    _choose(win, "scan_5")
    nodot = dict(_feature(1, (300.0, 0.0, 0.0)), dot=_dot((300.0, 0.0, 0.0), None))  # no marker point: not written
    _set_groups(win, [{"id": 0, "name": "G0", "indices": np.arange(10),
                       "fit": {"planes": [_plane()], "circles": [_feature(0, (100.0, 0.0, 0.0)), nodot]}}])
    win.stickers.save_all_scans()
    m = load_markers(root)
    expected = sticker_table(root, ["scan_5", "scan_6"])[1].markers  # the export's content from the saved groups
    assert m.observations == expected.observations
    assert sorted((o.kind, o.scan) for o in m.observations) == [
        ("cone", "scan_5"), ("cone", "scan_6"), ("sticker", "scan_5"), ("sticker", "scan_6")]
    assert any("markers.json: 2 sticker(s), 2 hand-entered" in s and "1 circle(s) not written" in s
               for s in win.status_messages), win.status_messages
    rows = [win.stickers.table.item(r, 0).data(Qt.UserRole) for r in range(win.stickers.table.rowCount())]
    assert [r.sticker.source for r in rows if r.sticker is not None and not r.sticker.used] == ["G0/cir1"]
    # nothing to save: markers.json is not written again
    before = markers_path(root).stat().st_mtime_ns
    win.stickers.save_all_scans()
    assert markers_path(root).stat().st_mtime_ns == before


@pytest.mark.rendering
def test_a_scan_with_a_group_not_read_keeps_its_stickers_when_the_scans_are_saved(open_mark, tmp_path):
    """Review of K6: Ctrl+S writes without asking, so a scan whose group cannot be read must not lose the stickers
    an earlier export wrote for it (none of its circles written, its stickers kept, said); and an unchanged
    markers.json is not written again (its .bak keeps the last real change)."""
    root = _root(tmp_path)
    _save_project(scan_dir(root, "scan_6"), [_feature(0, (100.9, 0.2, 0.0))])
    _save_project(scan_dir(root, "scan_5"), [_feature(0, (100.0, 0.0, 0.0))])
    export_markers(root, sticker_table(root, ["scan_5", "scan_6"])[1])
    before = sorted((o.scan, o.marker) for o in load_markers(root).observations)
    assert before == [("scan_5", "S001"), ("scan_6", "S001")]
    sorted((scan_dir(root, "scan_6") / "groups").glob("*.json"))[0].write_text("{ not json")
    rows, merged = sticker_table(root, ["scan_5", "scan_6"])
    assert any("scan_6: group" in w and "kept as they are" in w for w in merged.warnings), merged.warnings
    assert sorted((o.scan, o.marker) for o in merged.markers.observations) == before
    win = open_mark(root)
    _choose(win, "scan_5")
    _set_groups(win, [{"id": 0, "name": "G0", "indices": np.arange(10),
                       "fit": {"planes": [_plane()], "circles": [_feature(0, (100.2, 0.0, 0.0))]}}])
    win.stickers.save_all_scans()
    assert sorted((o.scan, o.marker) for o in load_markers(root).observations) == before
    bak = markers_path(root).with_name("markers.json.bak")
    kept = bak.read_bytes()
    win.stickers.save_all_scans()  # nothing changed: neither markers.json nor its .bak is written
    assert bak.read_bytes() == kept


def test_writing_the_same_markers_again_leaves_markers_json_and_its_bak_alone(tmp_path):
    """Mark's every save writes markers.json: an unchanged one is not written, so its .bak keeps the last change."""
    from cloudet.data.markers import save_markers

    root = _root(tmp_path)
    old = MarkerSet([Observation("scan_5", "T1", (1, 2, 3))])
    new = MarkerSet([Observation("scan_5", "T1", (1, 2, 4))])
    save_markers(root, old)
    save_markers(root, new)  # a change: the old one goes to .bak
    bak = markers_path(root).with_name("markers.json.bak")
    kept, mtime = bak.read_bytes(), markers_path(root).stat().st_mtime_ns
    save_markers(root, new)  # the same again
    assert bak.read_bytes() == kept and markers_path(root).stat().st_mtime_ns == mtime
    assert load_markers(root).observations[0].xyz == (1, 2, 4)




@pytest.mark.rendering
def test_new_folder_starts_a_multiscan_project(open_mark, tmp_path):
    root = tmp_path / "new"
    root.mkdir()
    win = open_mark(root)
    assert not _rows(win)
    assert not win.scan_import.import_action.isEnabled() and win.scan_import.add_files_action.isEnabled()

    data = tmp_path / "data"
    data.mkdir()
    for k in (5, 6):
        write_ply_xyz(data / f"s_{k}.ply", np.zeros((20 + k, 3)))
    assert win.scan_import.add_clouds(ply_files_in(data), confirm=False) == ["scan_5", "scan_6"]
    assert win.state.open_scan == "scan_5" and len(win.state.full_points) == 25
    assert win.state.project_dir == scan_dir(root, "scan_5") and win.scan_import.import_action.isEnabled()
    assert list(_rows(win)) == ["scan_5", "scan_6"]

    win.scan_import.open_startup_cloud(data / "s_6.ply")
    assert win.state.open_scan == "scan_6" and len(win.state.full_points) == 26
    write_ply_xyz(data / "s_7.ply", np.zeros((27, 3)))
    win.scan_import.open_startup_cloud(data / "s_7.ply")
    assert win.state.open_scan == "scan_6" and list(_rows(win)) == ["scan_5", "scan_6", "scan_7"]
    _choose(win, "scan_7")
    assert win.state.open_scan == "scan_7" and len(win.state.full_points) == 27




@pytest.mark.rendering
def test_an_older_single_scan_folder_opens_as_a_project_without_scans(open_mark, tmp_path):
    """Every project is a multi-scan project (decisions D57): an older single-scan folder (groups/ at
    its root, no scans.json) opens with no scan, says its groups are not read, and writes nothing."""
    d = tmp_path / "single"
    _save_project(d, [])
    before = {p.relative_to(d): p.read_bytes() for p in d.rglob("*") if p.is_file()}
    win = open_mark(d)
    assert win.outer.project_state.view.root == d and win.scans_panel.project_scan_ids() == []
    assert not win.scans_panel.has_dirty_groups()
    assert any("older single-scan project" in m for m in win.status_messages)
    assert win.outer.close()
    assert {p.relative_to(d): p.read_bytes() for p in d.rglob("*") if p.is_file()} == before


@pytest.mark.rendering
def test_clear_all_stays_empty_across_switch(open_mark, tmp_path):
    """Unsaved clear-all must remain empty (and dirty) after A→B→A."""
    root = _root(tmp_path, ids=("scan_5", "scan_6"))
    _save_project(scan_dir(root, "scan_5"), [_feature(0, (1, 2, 3))])
    win = open_mark(root)
    win.scans_panel.switch_scan("scan_5", load_cloud=True)
    assert len(win.edits.groups) == 1
    _set_groups(win, [])
    win.scans_panel.switch_scan("scan_6", load_cloud=True)
    win.scans_panel.switch_scan("scan_5", load_cloud=True)
    assert win.edits.groups == ()
    assert win.outer.project_state.mark.is_dirty("scan_5")


@pytest.mark.rendering
def test_switch_restores_active_group_id(open_mark, tmp_path):
    """Returning to a scan must reselect a group (Fit / UV need active_group_id)."""
    root = _root(tmp_path, ids=("scan_5", "scan_6"))
    _save_project(scan_dir(root, "scan_5"), [_feature(0, (1, 2, 3))])
    win = open_mark(root)
    win.scans_panel.switch_scan("scan_5", load_cloud=True)
    win.outer.project_state.mark.add_group(np.arange(5), name="extra")
    win.outer.project_state.mark.select(0, "circle", 0)
    win.scans_panel.switch_scan("scan_6", load_cloud=True)
    assert win.edits.active_group_id is None
    win.scans_panel.switch_scan("scan_5", load_cloud=True)
    assert len(win.edits.groups) == 2
    assert win.edits.active_group_id == 0 and win.edits.focus_kind == "circle"
    assert win.outer.project_state.mark.doc().next_group_id == 2


@pytest.mark.rendering
def test_closed_scan_marker_count_uses_session(open_mark, tmp_path):
    """Browser counts for a closed scan must reflect unsaved session edits."""
    root = _root(tmp_path, ids=("scan_5", "scan_6"))
    win = open_mark(root)
    win.scans_panel.switch_scan("scan_5", load_cloud=True)
    _set_groups(win, [
        {
            "id": 0,
            "name": "G0",
            "indices": np.arange(10),
            "fit": {"planes": [_plane()], "circles": [_feature(0, (1, 0, 0))]},
        }
    ])
    win.scans_panel.switch_scan("scan_6", load_cloud=True)
    assert win.scan_markers.count("scan_5") == 1


@pytest.mark.rendering
def test_dirty_query_does_not_mutate_session(open_mark, tmp_path):
    """Dirty checks, counts and previews never change the edit state."""
    root = _root(tmp_path, ids=("scan_5", "scan_6"))
    _save_project(scan_dir(root, "scan_5"), [_feature(0, (1, 2, 3))])
    win = open_mark(root)
    win.scans_panel.switch_scan("scan_5", load_cloud=True)
    docs = dict(win.outer.project_state.mark._docs)
    win.scans_panel.dirty_scan_ids()
    win.scans_panel.has_dirty_groups()
    win.scan_markers.count("scan_6")
    win.stickers.refresh_marker_rows()
    win.groups_panel.refresh_tree()
    assert win.outer.project_state.mark._docs == docs
    with pytest.raises(TypeError):
        win.edits.groups[0]["name"] = "x"  # views are read-only
    with pytest.raises(AttributeError):
        win.edits.active_group_id = 3


@pytest.mark.rendering
def test_scan_switch_reuses_cloud_from_ram_cache(open_mark, tmp_path):
    """Switching back to a scan must not re-read its PLY."""
    root = _root(tmp_path, ids=("scan_5", "scan_6"), n_points=50)
    win = open_mark(root)
    win._n_displayed = 0
    loads = {"n": 0}

    def counting_load(*, prepared=None):
        loads["n"] += 1
        from cloudet.gui.mark.state import display_key

        win.state.replace_cloud(np.zeros((50, 3)), path=win.state.cloud_edit_path, display=np.zeros((10, 3)),
                       display_key=display_key(win.state.settings.view), grid=object())  # grid: stand-in

    win.groups_panel.load_cloud = counting_load

    assert len(win.state.full_points) == 50  # scan_5, opened with the project
    win.scans_panel.switch_scan("scan_6", load_cloud=True)
    assert loads["n"] == 1
    win.scans_panel.switch_scan("scan_5", load_cloud=True)
    win.scans_panel.switch_scan("scan_6", load_cloud=True)
    assert loads["n"] == 1  # both restored from RAM
    assert len(win.state.full_points) == 50
    assert win.state.grid is not None




def test_the_report_says_which_circles_fitting_by_hand_can_fix(tmp_path):
    """A rim fit whose finish failed: fit it by hand; one without silver-dot
    points: fitting does not help."""
    from cloudet.register.report import _not_exported

    root = _root(tmp_path)
    finish = dict(_feature(0, (100.0, 0.0, 0.0)), rim_finish={"failed": "the narrow-band rim fit moved 1.04 mm",
                                                              "moved_mm": 1.04})
    no_dot = dict(_feature(2, (500.0, 0.0, 0.0)), dot=_dot((500.0, 0.0, 0.0), None, n_dot=0))
    _save_project(scan_dir(root, "scan_5"), [finish, no_dot])
    by = {x["circle"]: x for x in _not_exported(root, load_scans(root))}
    assert by["G0/cir0"]["fix"].startswith("fit it by hand") and by["G0/cir0"]["moved_mm"] == 1.04
    assert by["G0/cir2"]["fix"].startswith("fitting cannot")
