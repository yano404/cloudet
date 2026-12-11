from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")

from cloudet.data.markers import MarkerSet, Observation, save_markers
from cloudet.data.layout import scan_dir
from cloudet.mark.sticker_table import marker_rows, sticker_table
from scan_project_testbed import dot_measurement_record, sticker_feature, plane_fit_record, write_scan_project, write_saved_features, replace_groups, open_mark


def write_cones(root):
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
    root = write_scan_project(tmp_path)
    write_saved_features(scan_dir(root, "scan_5"), [sticker_feature(0, (100.0, 0.0, 0.0))])
    write_saved_features(scan_dir(root, "scan_6"), [sticker_feature(0, (100.2, 0.0, 0.0))])
    write_cones(root)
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
    root = write_scan_project(tmp_path)
    hole = {**sticker_feature(1, (300.0, 0.0, 0.0)), "reasons": ["uv_selection"], "name": "H1"}
    no_dot = {**sticker_feature(2, (500.0, 0.0, 0.0)), "dot": dot_measurement_record((500.0, 0.0, 0.0), None, n_dot=2, reason="few_dot_points")}
    write_saved_features(scan_dir(root, "scan_5"), [sticker_feature(0, (100.0, 0.0, 0.0)), hole, no_dot])
    rows, merged = sticker_table(root, ["scan_5"])
    assert [r.source for r in rows] == ["G0/cir0", "G0/cir2"]
    lost = rows[1]
    assert lost.center is None and not lost.used and any("no marker point" in w for w in lost.warnings)
    m = {r.sticker.source: r for r in marker_rows(rows, merged)}
    assert m["G0/cir2"].xyz is None and m["G0/cir0"].xyz == pytest.approx((100.0, 0.0, 0.3))


def test_marker_rows_show_the_residuals_of_the_last_adjustment(tmp_path):
    """Stickers: along the normal and in the face; cones (isotropic): 3-D."""
    root = write_scan_project(tmp_path)
    write_saved_features(scan_dir(root, "scan_5"), [sticker_feature(0, (100.0, 0.0, 0.0))])
    write_cones(root)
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


@pytest.mark.rendering
def test_closed_scan_marker_count_uses_session(open_mark, tmp_path):
    """Browser counts for a closed scan must reflect unsaved session edits."""
    root = write_scan_project(tmp_path, ids=("scan_5", "scan_6"))
    window = open_mark(root)
    window.scans_panel.switch_scan("scan_5", load_cloud=True)
    replace_groups(window, [
        {
            "id": 0,
            "name": "G0",
            "indices": np.arange(10),
            "fit": {"planes": [plane_fit_record()], "circles": [sticker_feature(0, (1, 0, 0))]},
        }
    ])
    window.scans_panel.switch_scan("scan_6", load_cloud=True)
    assert window.scan_markers.count("scan_5") == 1
