from __future__ import annotations

import numpy as np
import pytest
from dataclasses import replace

pytest.importorskip("PySide6")

from cloudet.data.markers import MarkerSet, Observation, save_markers
from cloudet.data.layout import scan_dir
from cloudet.mark.sticker_table import build_sticker_panel_rows, sticker_table
from tests.support.project_records import save_plane
from tests.support.scan_project_testbed import dot_measurement_record, sticker_feature, plane_fit_record, write_scan_project, write_saved_features, replace_groups, open_mark


def write_cones(root):
    save_markers(root, MarkerSet([
        Observation("scan_5", "T1", (1.0, 2.0, 3.0), note="probe"),
        Observation("scan_6", "T1", (1.5, 2.0, 3.0)),
        Observation("scan_6", "T2", (9.0, 9.0, 9.0), use=False, note="cone not seated"),
        Observation("scan_5", "T2", (8.0, 9.0, 9.0)),
    ], sigma_mm=0.03))


@pytest.fixture
def table_with_stickers_and_cones(tmp_path):
    root = write_scan_project(tmp_path)
    write_saved_features(scan_dir(root, "scan_5"), [sticker_feature(0, (100.0, 0.0, 0.0))])
    write_saved_features(scan_dir(root, "scan_6"), [sticker_feature(0, (100.2, 0.0, 0.0))])
    write_cones(root)
    rows = build_sticker_panel_rows(*sticker_table(root, ["scan_5", "scan_6"]))
    return {(row.kind, row.scan, row.name): row for row in rows}


def test_sticker_row_describes_its_point(table_with_stickers_and_cones):
    sticker = table_with_stickers_and_cones[("sticker", "scan_5", "S001")]
    assert sticker.use and sticker.n_scans == 2 and sticker.sticker is not None and sticker.note == "p0/cir0"
    assert sticker.xyz == pytest.approx((100.0, 0.0, 0.3))


def test_cone_rows_keep_manual_observations(table_with_stickers_and_cones):
    rows = table_with_stickers_and_cones
    seated = rows[("cone", "scan_5", "T1")]
    assert (seated.xyz, seated.use, seated.note, seated.n_scans, seated.sticker) == ((1.0, 2.0, 3.0), True, "probe", 2, None)
    unseated = rows[("cone", "scan_6", "T2")]
    assert (unseated.use, unseated.note, unseated.n_scans) == (False, "cone not seated", 1)
    assert [row.kind for row in rows.values()].count("cone") == 4


@pytest.fixture
def stickers_with_missing_dot(tmp_path):
    root = write_scan_project(tmp_path)
    hole = {**sticker_feature(1, (300.0, 0.0, 0.0)), "reasons": ["uv_selection"], "name": "H1"}
    no_dot = {
        **sticker_feature(2, (500.0, 0.0, 0.0)),
        "dot": dot_measurement_record((500.0, 0.0, 0.0), None, n_dot=2, reason="few_dot_points"),
    }
    write_saved_features(scan_dir(root, "scan_5"), [sticker_feature(0, (100.0, 0.0, 0.0)), hole, no_dot])
    return sticker_table(root, ["scan_5"])


def test_non_marker_circle_is_omitted(stickers_with_missing_dot):
    rows, _ = stickers_with_missing_dot
    assert [row.source for row in rows] == ["p0/cir0", "p0/cir2"]


def test_missing_dot_never_uses_rim_centre(stickers_with_missing_dot):
    """Missing dot does not use circle center."""
    rows, merged = stickers_with_missing_dot
    missing_dot = next(row for row in rows if row.source == "p0/cir2")
    assert missing_dot.center is None and not missing_dot.used
    assert any("no marker point" in warning for warning in missing_dot.warnings)
    by_source = {row.sticker.source: row for row in build_sticker_panel_rows(rows, merged)}
    assert by_source["p0/cir2"].xyz is None
    assert by_source["p0/cir0"].xyz == pytest.approx((100.0, 0.0, 0.3))


def test_rows_show_latest_residuals(tmp_path):
    """Stickers: along the normal and in the face; cones (isotropic): 3-D.

    Marker rows show the residuals of the last adjustment.
    """
    root = write_scan_project(tmp_path)
    write_saved_features(scan_dir(root, "scan_5"), [sticker_feature(0, (100.0, 0.0, 0.0))])
    write_cones(root)
    doc = {"observations": [
        {"scan": "scan_5", "marker": "S001", "kind": "sticker", "residual_mm": [0.0, 0.03, 0.04],
         "residual_normal_mm": 0.04, "residual_tangent_mm": 0.03},
        {"scan": "scan_5", "marker": "T1", "kind": "cone", "residual_mm": [0.0, 0.003, 0.004]},
    ]}
    rows = build_sticker_panel_rows(*sticker_table(root, ["scan_5", "scan_6"]), doc)
    by = {(r.kind, r.scan, r.name): r for r in rows}
    s = by[("sticker", "scan_5", "S001")]
    assert (s.residual_normal_mm, s.residual_tangent_mm) == (0.04, 0.03)
    c = by[("cone", "scan_5", "T1")]
    assert c.residual_mm == pytest.approx(0.005) and c.residual_normal_mm is None
    assert by[("cone", "scan_5", "T2")].residual_mm is None   # not in that adjustment
    assert build_sticker_panel_rows(*sticker_table(root, ["scan_5"]))[0].residual_mm is None  # no adjustment


@pytest.fixture
def repeated_cones(tmp_path):
    root = write_scan_project(tmp_path)
    save_markers(root, MarkerSet([
        Observation("scan_5", "T1", (1., 0., 0.), reading_id="first"),
        Observation("scan_5", "T1", (2., 0., 0.), reading_id="second"),
        Observation("scan_5", "T1", (3., 0., 0.), reading_id="excluded", use=False),
    ]))
    return sticker_table(root, ["scan_5"])


def test_repeated_cones_use_their_reading_residual(repeated_cones):
    adjustment = {"observations": [
        {"scan": "scan_5", "marker": "T1", "kind": "cone", "reading_id": identity,
         "residual_mm": residual}
        for identity, residual in (("second", [0.289, 0.0, 0.0]), ("first", [0.20, 0.0, 0.0]))
    ]}

    rows = build_sticker_panel_rows(*repeated_cones, adjustment)

    assert {row.xyz[0]: row.residual_mm for row in rows} == {
        1.: pytest.approx(.2), 2.: pytest.approx(.289), 3.: None,
    }


def test_repeated_cones_do_not_guess_old_residuals(repeated_cones):
    adjustment = {"observations": [
        {"scan": "scan_5", "marker": "T1", "kind": "cone", "residual_mm": [0.2, 0., 0.]},
    ]}

    rows = build_sticker_panel_rows(*repeated_cones, adjustment)

    assert all(row.residual_mm is None for row in rows)


def test_cone_residual_can_belong_to_its_position_scan(repeated_cones):
    adjustment = {"observations": [
        {"scan": "scan_6", "marker": "T1", "kind": "cone", "reading_id": "second",
         "residual_mm": [0.289, 0., 0.]},
    ]}

    rows = build_sticker_panel_rows(*repeated_cones, adjustment)

    assert {row.xyz[0]: row.residual_mm for row in rows} == {1.: None, 2.: pytest.approx(.289), 3.: None}


def test_old_cone_residual_requires_one_saved_reading(tmp_path):
    root = write_scan_project(tmp_path)
    save_markers(root, MarkerSet([Observation("scan_5", "T1", (1., 0., 0.), reading_id="current")]))
    adjustment = {"observations": [
        {"scan": "scan_5", "marker": "T1", "kind": "cone", "residual_mm": [0.123, 0., 0.]},
        {"scan": "scan_5", "marker": "T1", "kind": "cone", "reading_id": "previous", "residual_mm": [0.25, 0., 0.]},
    ]}

    row, = build_sticker_panel_rows(*sticker_table(root, ["scan_5"]), adjustment)

    assert row.residual_mm is None


def test_identical_labels_keep_separate_rows(tmp_path):
    """Identical plane labels do not mix sticker records."""
    root = write_scan_project(tmp_path)
    scan = "scan_5"
    folder = scan_dir(root, scan)
    points = np.zeros((3, 3))
    for plane_id, name, position in ((0, "first", (100., 0., 0.)), (1, "second", (200., 0., 0.))):
        circle = dict(sticker_feature(0, position), name=name, name_auto=False)
        save_plane(folder, plane_id, "same", points, np.arange(3), None, None,
                   fit_summary={"plane": plane_fit_record(), "circles": [circle]})
    _, preview = sticker_table(root, [scan])
    prior = [replace(row, use=False, note="left out") if row.plane_id == 0 else row for row in preview.markers]
    save_markers(root, MarkerSet(prior))
    adjustment = {"observations": [{"scan": scan, "marker": "second", "kind": "sticker",
                                    "residual_mm": [0.01, 0., 0.]}]}

    rows = build_sticker_panel_rows(*sticker_table(root, [scan]), adjustment)

    assert [(row.sticker.circle_key, row.name, row.use, row.residual_mm) for row in rows] == [
        ((scan, 0, 0), "first", False, None),
        ((scan, 1, 0), "second", True, pytest.approx(0.01)),
    ]


@pytest.mark.rendering
def test_closed_scan_count_uses_session(open_mark, tmp_path):
    """Browser counts for a closed scan must reflect unsaved session edits.

    Closed scan marker count uses session.
    """
    root = write_scan_project(tmp_path, ids=("scan_5", "scan_6"))
    window = open_mark(root)
    window.scans.switch_scan("scan_5", load_cloud=True)
    replace_groups(window, [
        {
            "id": 0,
            "name": "p0",
            "indices": np.arange(10),
            "fit": {"plane": plane_fit_record(), "circles": [sticker_feature(0, (1, 0, 0))]},
        }
    ])
    window.scans.switch_scan("scan_6", load_cloud=True)
    assert window.scan_markers.count("scan_5") == 1
