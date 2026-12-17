from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QPlainTextEdit

from cloudet.data.layout import scan_dir
from cloudet.data.mark_planes.paths import plane_record_name, planes_dir
from cloudet.data.marker_checks import check_manual_markers
from cloudet.data.markers import MarkerSet, Observation, load_markers, markers_path, save_markers
from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity, load_matches, save_matches
from cloudet.data.scans import load_scans
from cloudet.gui.common.errors import UserError
from cloudet.mark.sticker_table import export_markers, sticker_table, unexported_stickers
from cloudet.mark.sticker_undo import StickerUndo
from cloudet.mark.stickers import (
    DETECT_DISAGREE_WARNING, FEW_DOT_POINTS, NO_DOT_WARNING, NOT_MEASURED_WARNING, StickerCircle, merge_stickers,
)
from tests.support.scan_project_testbed import (
    open_scan,
    dot_measurement_record,
    sticker_feature,
    plane_fit_record,
    write_scan_project,
    write_saved_features,
    replace_groups,
    open_mark,
)


def test_empty_scan_clears_saved_stickers():
    """Merge stickers clears scans without circles."""
    old = MarkerSet([
        Observation("scan_6", "S009", (0.0, 0.0, 0.0), kind="sticker", sigma_mm=0.1),
        Observation("scan_6", "T1", (1.0, 0.0, 0.0)),
    ], sigma_mm=0.02)
    c = StickerCircle("scan_5", None, (5.0, 0.0, 0.0), (0, 0, 1.0), None, None, "p0/cir0")
    keep = merge_stickers([c], old)
    assert {o.marker for o in keep.markers.observations} == {"S009", "T1", "S001"}
    cleared = merge_stickers([c], old, scans=["scan_5", "scan_6"])
    assert {o.marker for o in cleared.markers.observations} == {"T1", "S001"}


@pytest.fixture
def stickers_on_two_scans(tmp_path):
    root = write_scan_project(tmp_path)
    save_markers(root, MarkerSet([Observation("scan_5", "T1", (9.0, 9.0, 9.0))], sigma_mm=0.02))
    write_saved_features(scan_dir(root, "scan_5"), [
        sticker_feature(0, (100.0, 0.0, 0.0)),
        sticker_feature(1, (300.0, 0.0, 0.0), status="warn"),
        sticker_feature(2, (500.0, 0.0, 0.0), diameter=12.0),
    ])
    live = {"scan_6": [{"plane_id": 0, "name": "p0", "fit": {"plane": plane_fit_record(), "circles": [
        sticker_feature(0, (100.9, 0.2, 0.0)), sticker_feature(1, (200.0, 0.0, 0.0), name="P_B")]}}]}
    return root, live


@pytest.fixture
def sticker_rows(stickers_on_two_scans):
    root, live = stickers_on_two_scans
    rows, _ = sticker_table(root, ["scan_5", "scan_6"], live, sigma_mm=0.1)
    return {(row.scan, row.source): row for row in rows}


def test_nearby_circles_share_export_name(sticker_rows):
    """Close stickers in two scans share an export name."""
    by = sticker_rows
    a5, a6 = by[("scan_5", "p0/cir0")], by[("scan_6", "p0/cir0")]
    assert a5.used and a6.used and a5.export_name == a6.export_name and a5.n_scans == 2


@pytest.mark.parametrize("source", ["p0/cir1", "p0/cir2"], ids=["warned", "other-diameter"])
def test_unselected_stickers_are_excluded(sticker_rows, source):
    assert not sticker_rows["scan_5", source].used


def test_a_sticker_keeps_its_manual_name(sticker_rows):
    assert sticker_rows["scan_6", "p0/cir1"].export_name == "P_B"


@pytest.fixture
def exported_sticker_rows(stickers_on_two_scans):
    root, live = stickers_on_two_scans
    _, merged = sticker_table(root, ["scan_5", "scan_6"], live, sigma_mm=0.1)
    path = export_markers(root, merged)
    return path, load_markers(root).observations


def test_export_keeps_cones(exported_sticker_rows):
    _, observations = exported_sticker_rows
    assert {row.marker for row in observations if row.kind == "cone"} == {"T1"}


def test_selected_stickers_keep_export_sigma(exported_sticker_rows):
    """Export writes the selected stickers with the export sigma."""
    _, observations = exported_sticker_rows
    stickers = [row for row in observations if row.kind == "sticker"]
    assert len(stickers) == 3 and all(row.sigma_mm == 0.1 for row in stickers)


@pytest.mark.parametrize("unreadable", [False, True], ids=["outside-selection", "unreadable"])
def test_explicit_sigma_leaves_stickers_in_untouched_scans(stickers_on_two_scans, unreadable):
    root, live = stickers_on_two_scans
    _, first = sticker_table(root, ["scan_5", "scan_6"], live, sigma_mm=0.063)
    export_markers(root, first)
    original = load_markers(root)
    scans = ["scan_5", "scan_6"] if unreadable else ["scan_5"]
    bad = {"scan_6": {0: "unreadable plane"}} if unreadable else None
    _, preview = sticker_table(root, scans, live, unreadable=bad, sigma_mm=0.22,
                               apply_sigma=True)

    assert preview.replaced_scans == {"scan_5"}
    assert set(preview.markers.observations) == {
        replace(row, sigma_mm=0.22) if row.kind == "sticker" and row.scan == "scan_5" else row
        for row in original.observations
    }


def test_preview_skips_restoration_for_unreadable_scan(stickers_on_two_scans):
    root, live = stickers_on_two_scans
    scans = ["scan_5", "scan_6"]
    _, initial = sticker_table(root, scans, live)
    current = initial.markers
    target = [row for row in current.observations if row.kind == "sticker" and row.scan == "scan_6"]
    assert target and all(row.use for row in target)
    reviewed = replace(current, observations=[
        replace(row, use=False, note="Reviewed before the edit") if row in target else row
        for row in current.observations
    ])
    undo = StickerUndo()
    edit = undo.track("scan_6", [row.plane_id for row in target])
    undo.planes_saved("scan_6", "changed")
    undo.published({"scan_6": "changed"}, scans, saved=reviewed, effective=reviewed, after=current)
    undo.restore((edit,), current, lambda: None)

    _, readable = sticker_table(root, scans, live, existing=current, restore_observations=undo.preview_previous)
    assert readable.replaced_scans == {"scan_5", "scan_6"}
    assert all(not readable.by_circle[row.circle_key].use for row in target)

    _, blocked = sticker_table(root, scans, live, existing=current, restore_observations=undo.preview_previous,
                               unreadable={"scan_6": {0: "unreadable plane"}})
    assert blocked.replaced_scans == {"scan_5"}
    assert {row for row in blocked.markers.observations if row.scan == "scan_6" and row.kind == "sticker"} == set(target)
    assert all(row.circle_key not in blocked.by_circle for row in target)


def test_export_keeps_observation_backup(exported_sticker_rows):
    """Export keeps a backup of the previous observations."""
    path, _ = exported_sticker_rows
    assert path.with_name("markers.json.bak").is_file()


def test_warned_stickers_can_be_included(stickers_on_two_scans):
    root, live = stickers_on_two_scans
    _, warned = sticker_table(root, ["scan_5", "scan_6"], live, include_warned=True)
    assert sum(1 for row in warned.markers.observations if row.kind == "sticker") == 4


def test_failed_rim_finish_blocks_export(tmp_path):
    """Every exported centre comes from the rim fit (by hand, from a click, or
    started at Detect's centre); one whose finish failed is not exported and says so.

    A rim fit whose finish failed is not exported.
    """
    root = write_scan_project(tmp_path)
    by_hand = sticker_feature(0, (100.0, 0.0, 0.0))
    from_detect = dict(sticker_feature(1, (300.0, 0.0, 0.0)), reasons=["circular_feature", "rim_detect"])
    failed = dict(sticker_feature(3, (700.0, 0.0, 0.0)), reasons=["circular_feature", "rim_detect"],
                  rim_finish={"failed": "the narrow-band rim fit moved 1.20 mm from this centre (more than 1 mm)",
                              "moved_mm": 1.2})
    write_saved_features(scan_dir(root, "scan_5"), [by_hand, from_detect, failed])
    rows, merged = sticker_table(root, ["scan_5"])
    by = {r.source: r for r in rows}
    assert by["p0/cir0"].used and by["p0/cir1"].used
    assert not by["p0/cir3"].used
    assert any("1.20 mm" in warning and "not exported" in warning for warning in by["p0/cir3"].warnings)
    assert sum(1 for o in merged.markers.observations if o.kind == "sticker") == 2
    (w,) = [w for w in merged.warnings if "not exported" in w]   # said before export
    assert "p0/cir3" in w and "p0/cir0" not in w
    # one that moved too far is not exported either
    wandered = dict(sticker_feature(4, (900.0, 0.0, 0.0)), rim_finish={"failed": "the narrow-band rim fit moved 2.40 mm",
                                                                 "moved_mm": 2.4})
    write_saved_features(scan_dir(root, "scan_5"), [by_hand, wandered])
    rows, _ = sticker_table(root, ["scan_5"])
    rejected = next(row for row in rows if row.source == "p0/cir4")
    assert not rejected.used
    assert any("2.40 mm" in warning and "not exported" in warning for warning in rejected.warnings)


def test_reports_circles_sharing_location():
    """Two circles of one scan at one place are reported."""

    def circ(scan, x, src):
        return StickerCircle(scan, None, (x, 0.0, 0.0), (0.0, 0.0, 1.0), None, None, src)

    merged = merge_stickers([circ("A", 0.0, "p0/cir0"), circ("A", 0.4, "p0/cir1"), circ("B", 0.2, "p0/cir0")])
    assert any(w.startswith("A: p0/cir0 and p0/cir1 are 0.40 mm apart") for w in merged.warnings), merged.warnings


@pytest.fixture
def stickers_with_dot_measurements(tmp_path):
    root = write_scan_project(tmp_path)
    good = dict(sticker_feature(0, (100.0, 0.0, 0.0)),
                dot=dot_measurement_record((100.0, 0.0, 0.25), 0.2, n_dot=640))
    unmeasured = {key: value for key, value in sticker_feature(1, (200.0, 0.0, 0.0)).items() if key != "dot"}
    empty = dict(sticker_feature(2, (300.0, 0.0, 0.0)),
                 dot=dot_measurement_record((300.0, 0.0, 0.0), None, n_dot=0))
    sparse = dict(sticker_feature(3, (400.0, 0.0, 0.0)),
                  dot=dot_measurement_record((400.0, 0.0, 0.0), 0.2, n_dot=FEW_DOT_POINTS - 1))
    write_saved_features(scan_dir(root, "scan_5"), [good, unmeasured, empty, sparse])
    rows, merged = sticker_table(root, ["scan_5"])
    return {row.source: row for row in rows}, merged


def test_table_separates_dot_from_print(stickers_with_dot_measurements):
    """Table distinguishes the silver dot from the print."""
    rows, _ = stickers_with_dot_measurements
    marker = rows["p0/cir0"]
    assert marker.used and marker.center == pytest.approx((100.0, 0.0, 0.45))
    assert (marker.dot_height_mm, marker.dot_n, marker.height_mm) == (0.2, 640, 0.3)


def test_unmeasured_dot_has_no_position(stickers_with_dot_measurements):
    """Unmeasured dot has no marker position."""
    rows, _ = stickers_with_dot_measurements
    marker = rows["p0/cir1"]
    assert not marker.used and NOT_MEASURED_WARNING in marker.warnings
    assert marker.center is None


def test_dot_with_no_points_is_not_used(stickers_with_dot_measurements):
    rows, _ = stickers_with_dot_measurements
    marker = rows["p0/cir2"]
    assert not marker.used and NO_DOT_WARNING in marker.warnings


def test_sparse_dot_is_usable_with_warning(stickers_with_dot_measurements):
    """Dot with few points remains usable with a warning."""
    rows, _ = stickers_with_dot_measurements
    marker = rows["p0/cir3"]
    assert marker.used and any("points on the silver dot" in warning for warning in marker.warnings)


@pytest.fixture
def exported_silver_dot(stickers_with_dot_measurements):
    _, merged = stickers_with_dot_measurements
    return next(row for row in merged.markers.observations if row.note == "p0/cir0")


def test_dot_uses_marker_space_coordinates(exported_silver_dot):
    """Silver dot exports marker space coordinates."""
    assert exported_silver_dot.xyz == pytest.approx((100.0, 0.0, 0.45))
    assert exported_silver_dot.face_xyz == (100.0, 0.0, 0.25)


def test_exports_dot_offset(exported_silver_dot):
    """Silver dot exports offset measurement."""
    point = exported_silver_dot
    assert (point.offset_mm, point.offset_n, point.offset_sigma_mm) == (0.2, 640, 0.002)


def test_warning_lists_unlocated_dots(stickers_with_dot_measurements):
    """Export warning lists each dot without a position."""
    _, merged = stickers_with_dot_measurements
    (warning,) = [warning for warning in merged.warnings if "not exported" in warning]
    assert warning.startswith("2 selected circle(s) are not exported")
    assert "scan_5 p0/cir1 S002 (marker point not measured" in warning
    assert "scan_5 p0/cir2 S003 (no points on the silver dot" in warning


def test_warned_circles_listed_before_export(tmp_path):
    """Exported circles with quality warnings are listed before export."""
    root = write_scan_project(tmp_path)
    rim = dict(sticker_feature(0, (100.0, 0.0, 0.0)), reasons=["circular_feature", "uv_selection"],
               rim_check={"detect_offset_mm": 0.45, "detect": {"mismatch": 0.05}, "line_gap_mm": 0.2})
    fine = dict(sticker_feature(1, (200.0, 0.0, 0.0)), reasons=["circular_feature", "uv_selection"],
                rim_check={"detect_offset_mm": 0.1, "detect": {"mismatch": 0.05}, "line_gap_mm": 0.2})
    write_saved_features(scan_dir(root, "scan_5"), [rim, fine])
    rows, merged = sticker_table(root, ["scan_5"])
    assert all(r.used for r in rows)                                   # exported all the same
    assert DETECT_DISAGREE_WARNING.format(d=0.45) in rows[0].warnings and not rows[1].warnings
    assert not any("exported with warnings" in w for w in merged.warnings)
    (w,) = [w for w in merged.notes if "exported with warnings" in w]
    assert w.startswith("1 circle(s) exported with warnings") and "scan_5 p0/cir0 S001 (rim centre 0.45 mm" in w


def test_adjust_gets_directional_uncertainty(tmp_path):
    """The sticker noise along the normal and in the face is a setting of the
    adjustment (it applies at Adjust); the export writes only the normal.

    Directional sticker uncertainty is left to adjust.
    """
    root = write_scan_project(tmp_path)
    write_saved_features(scan_dir(root, "scan_5"), [sticker_feature(0, (100.0, 0.0, 0.0))])
    scan_rows, merged = sticker_table(root, ["scan_5"], sigma_mm=0.1)
    export_markers(root, merged)
    (o,) = [o for o in load_markers(root).observations if o.kind == "sticker"]
    assert (o.sigma_mm, o.sigma_n_mm, o.sigma_t_mm, o.normal) == (0.1, None, None, (0.0, 0.0, 1.0))


def test_republishes_existing_observations(tmp_path):
    root = write_scan_project(tmp_path)
    manual = Observation("scan_5", "T1", (9, 9, 9))
    prior = Observation("scan_5", "S001", (100, 0, 0.3), kind="sticker", normal=(0, 0, 1))
    path = save_markers(root, MarkerSet([manual, prior]))
    saved_manual, _ = load_markers(root).observations
    write_saved_features(scan_dir(root, "scan_5"), [sticker_feature(0, (100.0, 0.0, 0.0))])
    original = path.read_bytes()
    _, merged = sticker_table(root, ["scan_5"])
    assert path.read_bytes() == original

    export_markers(root, merged)

    assert path.with_name("markers.json.bak").read_bytes() == original
    cone, updated = load_markers(root).observations
    assert cone == saved_manual
    assert updated.marker == "S001" and updated.use and updated.kind == "sticker"
    assert updated.xyz == pytest.approx((100.0, 0.0, 0.3)) and updated.face_xyz == (100.0, 0.0, 0.0)


def _with_stickers(root):
    write_saved_features(scan_dir(root, "scan_5"), [sticker_feature(0, (100.0, 0.0, 0.0), name="P1")])
    scan_rows, merged = sticker_table(root, ["scan_5"])
    export_markers(root, merged)


@pytest.fixture
def replaced_cones(tmp_path):
    root = write_scan_project(tmp_path)
    _with_stickers(root)
    previous = [Observation("scan_5", "T1", (1, 2, 3)), Observation("scan_6", "T1", (1, 2, 3.2))]
    export_markers(root, sticker_table(root, [], manual=previous)[1])
    assert [row.marker for row in load_markers(root).observations if row.kind == "cone"] == ["T1", "T1"]
    chosen = [Observation("scan_6", "T2", (4, 5, 6), sigma_mm=0.02, note="probe")]
    export_markers(root, sticker_table(root, [], manual=chosen)[1])
    return root, load_markers(root).observations


def test_entered_cones_replace_old_cones(replaced_cones):
    """Hand entered cones replace previous cone rows."""
    _, observations = replaced_cones
    cones = [row for row in observations if row.kind == "cone"]
    assert [(row.scan, row.marker) for row in cones] == [("scan_6", "T2")]
    assert cones[0].sigma_mm == 0.02 and cones[0].note == "probe"


def test_entered_cones_keep_stickers(replaced_cones):
    """Hand entered cones do not replace stickers."""
    _, observations = replaced_cones
    assert [(row.scan, row.marker) for row in observations if row.kind == "sticker"] == [("scan_5", "P1")]


def test_export_backs_up_hand_entered_cones(replaced_cones):
    root, _ = replaced_cones
    assert markers_path(root).with_name("markers.json.bak").is_file()


@pytest.mark.parametrize("row, reason", [
    (Observation("scan_9", "T1", (0, 0, 0)), "'scan_9' is not in scans.json"),
    (Observation("scan_5", "P1", (0, 0, 0)), "marker 'P1'"),
    (Observation("scan_6", "S9", (0, 0, 0), kind="sticker"), "class 'sticker'"),
])
def test_manual_refuses_invalid_rows(replaced_cones, row, reason):
    root, _ = replaced_cones
    errors, _ = check_manual_markers(root, [row])
    assert len(errors) == 1 and reason in errors[0]


def test_manual_accepts_repeat_readings(replaced_cones):
    root, _ = replaced_cones
    rows = [Observation("scan_5", "T2", (0, 0, 0)), Observation("scan_5", "T2", (1, 0, 0))]
    assert check_manual_markers(root, rows) == ([], [])


@pytest.mark.parametrize("distance, warning_count", [(0.5, 0), (2.0, 1)])
def test_manual_warns_about_disagreement(replaced_cones, distance, warning_count):
    root, _ = replaced_cones
    rows = [Observation("scan_5", "T1", (0, 0, 0)), Observation("scan_6", "T1", (0, 0, distance))]
    errors, warnings = check_manual_markers(root, rows)
    assert not errors and len(warnings) == warning_count
    assert all("'T1'" in warning for warning in warnings)


@pytest.mark.rendering
def test_save_exports_every_scans_stickers(open_mark, tmp_path):
    """Mark's Save (Ctrl+S) gathers every scan's stickers again and writes markers.json: what Export markers…
    writes without asking; a circle not written stays in the table with why.

    Saving the scans writes every scans stickers to markers json.
    """
    root = write_scan_project(tmp_path)
    write_saved_features(scan_dir(root, "scan_6"), [sticker_feature(0, (100.9, 0.2, 0.0))])
    save_markers(root, MarkerSet([Observation("scan_5", "T1", (1, 2, 3)), Observation("scan_6", "T1", (1, 2, 3.1))]))
    window = open_mark(root)
    open_scan(window, "scan_5")
    nodot = dict(sticker_feature(1, (300.0, 0.0, 0.0)), dot=dot_measurement_record((300.0, 0.0, 0.0), None))  # no marker point: not written
    replace_groups(window, [{"id": 0, "name": "p0", "indices": np.arange(10),
                       "fit": {"plane": plane_fit_record(), "circles": [sticker_feature(0, (100.0, 0.0, 0.0)), nodot]}}])
    window.stickers.save_all_scans()
    m = load_markers(root)
    expected = sticker_table(root, ["scan_5", "scan_6"])[1].markers  # the export's content from the saved groups
    assert m.observations == expected.observations
    assert sorted((o.kind, o.scan) for o in m.observations) == [
        ("cone", "scan_5"), ("cone", "scan_6"), ("sticker", "scan_5"), ("sticker", "scan_6")]
    assert any("Saved 2 stickers and 2 hand-entered" in s and "1 circle needs attention" in s
               for s in window.status_messages), window.status_messages
    table = window.stickers.table
    model = table.model()
    rows = [table.record_at(model.index(row, 0)) for row in range(model.rowCount())]
    assert [r.sticker.source for r in rows if r.sticker is not None and not r.sticker.used] == ["p0/cir1"]
    # nothing to save: markers.json is not written again
    before = markers_path(root).stat().st_mtime_ns
    window.stickers.save_all_scans()
    assert markers_path(root).stat().st_mtime_ns == before


@pytest.mark.rendering
def test_unreadable_group_keeps_old_stickers(open_mark, tmp_path):
    """Review of K6: Ctrl+S writes without asking, so a scan whose group cannot be read must not lose the stickers
    an earlier export wrote for it (none of its circles written, its stickers kept, said); and an unchanged
    markers.json is not written again (its .bak keeps the last real change).

    A scan with a group not read keeps its stickers when the scans are saved.
    """
    root = write_scan_project(tmp_path)
    write_saved_features(scan_dir(root, "scan_6"), [sticker_feature(0, (100.9, 0.2, 0.0))])
    write_saved_features(scan_dir(root, "scan_5"), [sticker_feature(0, (100.0, 0.0, 0.0))])
    export_markers(root, sticker_table(root, ["scan_5", "scan_6"])[1])
    before = {o.scan: o for o in load_markers(root).observations}
    assert {scan: row.marker for scan, row in before.items()} == {"scan_5": "S001", "scan_6": "S001"}
    plane = planes_dir(scan_dir(root, "scan_6")) / plane_record_name(0)
    previous = plane.read_bytes()
    malformed = b"{ not json"
    assert isinstance(json.loads(previous), dict)
    plane.write_bytes(malformed)
    assert plane.read_bytes() == malformed
    rows, merged = sticker_table(root, ["scan_5", "scan_6"])
    assert any("scan_6: plane" in w and "kept as they are" in w for w in merged.warnings), merged.warnings
    assert {o.scan: o for o in merged.markers.observations} == before
    window = open_mark(root)
    open_scan(window, "scan_5")
    replace_groups(window, [{"id": 0, "name": "p0", "indices": np.arange(10),
                       "fit": {"plane": plane_fit_record(), "circles": [sticker_feature(0, (100.2, 0.0, 0.0))]}}])
    window.stickers.save_all_scans()
    after = {o.scan: o for o in load_markers(root).observations}
    assert after["scan_6"] == before["scan_6"]
    assert after["scan_5"].marker == "S002"
    bak = markers_path(root).with_name("markers.json.bak")
    kept = bak.read_bytes()
    window.stickers.save_all_scans()  # nothing changed: neither markers.json nor its .bak is written
    assert bak.read_bytes() == kept


def test_saving_unchanged_markers_is_a_no_op(tmp_path):
    """Mark's every save writes markers.json: an unchanged one is not written, so its .bak keeps the last change."""
    root = write_scan_project(tmp_path)
    old = MarkerSet([Observation("scan_5", "T1", (1, 2, 3))])
    new = MarkerSet([Observation("scan_5", "T1", (1, 2, 4))])
    save_markers(root, old)
    save_markers(root, new)  # a change: the old one goes to .bak
    bak = markers_path(root).with_name("markers.json.bak")
    kept, mtime = bak.read_bytes(), markers_path(root).stat().st_mtime_ns
    save_markers(root, new)  # the same again
    assert bak.read_bytes() == kept and markers_path(root).stat().st_mtime_ns == mtime
    assert load_markers(root).observations[0].xyz == (1, 2, 4)


def test_report_names_refittable_circles(tmp_path):
    """A rim fit whose finish failed: fit it by hand; one without silver-dot
    points: fitting does not help.

    The report says which circles fitting by hand can fix.
    """
    root = write_scan_project(tmp_path)
    finish = dict(sticker_feature(0, (100.0, 0.0, 0.0)), rim_finish={"failed": "the narrow-band rim fit moved 1.04 mm",
                                                              "moved_mm": 1.04})
    no_dot = dict(sticker_feature(2, (500.0, 0.0, 0.0)), dot=dot_measurement_record((500.0, 0.0, 0.0), None, n_dot=0))
    write_saved_features(scan_dir(root, "scan_5"), [finish, no_dot])
    by = {row["circle"]: row for row in unexported_stickers(root, load_scans(root))}
    assert by["p0/cir0"]["fix"].startswith("fit it by hand") and by["p0/cir0"]["moved_mm"] == 1.04
    assert by["p0/cir2"]["fix"].startswith("fitting cannot")



@pytest.fixture
def project_with_a_saved_pair(tmp_path):
    root = write_scan_project(tmp_path)
    write_saved_features(scan_dir(root, "scan_5"), [sticker_feature(0, (100., 0., 0.))])
    export_markers(root, sticker_table(root, ("scan_5", "scan_6"))[1])
    save_matches(root, MatchResult(Similarity(np.eye(3), np.zeros(3)), [MatchPair("P1", "S001")], 2.))
    return root


def test_replacing_sticker_lists_saved_pair(project_with_a_saved_pair):
    """Replacing a sticker lists its affected saved pair."""
    root = project_with_a_saved_pair
    write_saved_features(scan_dir(root, "scan_5"), [sticker_feature(0, (125., 0., 0.))])

    _, draft = sticker_table(root, ("scan_5", "scan_6"))

    notice, = draft.pair_changes
    assert "S001 → S002" in notice
    assert "saved pair loses its used sticker: P1 ↔ S001" in notice


@pytest.mark.rendering
def test_cancel_rename_keeps_saved_marker(open_mark, project_with_a_saved_pair, monkeypatch):
    """Cancelling changed sticker names keeps the saved measurement."""
    project = project_with_a_saved_pair
    page = open_mark(project)
    open_scan(page, "scan_5")
    before = load_markers(project)
    seen = []

    def cancel(dialog):
        assert dialog.windowTitle() == "Review sticker name changes"
        seen.append(dialog.findChild(QPlainTextEdit).toPlainText())
        return QDialog.Rejected

    monkeypatch.setattr(page.window().dialogs, "run", cancel)
    replace_groups(page, [{"id": 0, "name": "p0", "indices": np.arange(10),
                           "fit": {"plane": plane_fit_record(), "circles": [sticker_feature(0, (125., 0., 0.))]}}])
    with pytest.raises(UserError, match="cancelled"):
        page.stickers.save_all_scans()

    assert seen and "S001" in seen[0] and "P1" in seen[0]
    assert load_markers(project) == before
    assert load_matches(project).pairs[0].marker == "S001"
    page.window().project_state.mark.discard_all()
