"""The use check of the OBSERVATIONS table (newgui_4, layout design 12-02): one switch for every kind, saved where each
kind keeps it, the reason optional (the note column), Pre-check run again, "*" where the solution shown differs."""

from __future__ import annotations

from cloudet.gui.common.jobs import JobName
import os
import shutil

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from adjustment_window_testbed import qapp, walls  # noqa: E402,F401 - fixtures
from window_actions import wait_for_result


pytestmark = pytest.mark.rendering


@pytest.fixture
def window(qtbot, qapp, walls, tmp_path):  # noqa: F811
    from cloudet.gui.window import ProjectWindow
    from cloudet.data.markers import MarkerSet, Observation, save_markers
    from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity, save_matches
    from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry

    root = tmp_path / "p"
    shutil.copytree(walls, root)
    save_markers(root, MarkerSet([Observation("a", "T1", (2100.0, -400.0, 1100.0)),
                                  Observation("b", "T1", (2100.0, -400.0, 1100.0)),
                                  Observation("a", "S1", (2101.0, -400.0, 1100.0), kind="sticker"),  # no silver dot
                                  Observation("a", "S2", (2101.0, -399.0, 1100.3), kind="sticker", normal=(0, 0, 1),
                                              offset_mm=0.3, face_xyz=(2101.0, -399.0, 1100.0), offset_n=500,
                                              offset_sigma_mm=0.002)], sigma_mm=0.03))
    save_photogrammetry(root, PhotoSet([PhotoPoint("P1", (1.0, 2.0, 3.0)), PhotoPoint("P2", (5.0, 2.0, 3.0))]))
    save_matches(root, MatchResult(Similarity(np.eye(3), np.zeros(3), 1.0), [MatchPair("P1", "S1", (1.0, 2.0, 3.0), 0.1)],
                                   2.0, unmatched_photo=["P2"]))
    w = ProjectWindow(root)
    w.actions.raise_errors = True
    wait_for_result(qtbot, lambda: not w.job_queue.active and w.register_panes.precheck.result is not None, timeout=60_000)
    yield w
    w.close()


def _row(w, key):
    from PySide6.QtCore import Qt

    t = w.register_panes.table.table
    for i in range(t.rowCount()):
        if t.item(i, 0).data(Qt.UserRole + 1) == key:
            return i
    raise AssertionError(f"no row {key}")


def _tick(w, key, on: bool):
    from PySide6.QtCore import Qt

    w.register_panes.table.table.item(_row(w, key), 0).setCheckState(Qt.Checked if on else Qt.Unchecked)


def test_unticking_an_overlap_records_it_without_a_reason_and_runs_the_precheck_again(qtbot, window, qapp):
    from cloudet.data.overlap_exclusions import load_edge_exclusions

    w = window
    w.register_panes.table.set_kind("ICP overlap")
    key = ("overlap", "a", "b")
    _tick(w, key, False)  # no note typed: no reason
    got = load_edge_exclusions(w.project_state.view.root)
    assert [(e.scans, e.reason) for e in got] == [(("a", "b"), "")] and got[0].date  # the date kept
    assert w.register_panes.precheck.stale() or JobName.PRECHECK in w.job_queue.active  # runs again
    wait_for_result(qtbot, lambda: not w.job_queue.active and not w.register_panes.precheck.stale(), timeout=60_000)
    assert all((o.source, o.target) != ("a", "b") for o in w.register_panes.precheck.result.overlaps)  # left out of the next
    from cloudet.register.precheck import changes

    moved = changes(w.register_panes.precheck.previous, w.register_panes.precheck.result)
    assert moved and all("→" in v for v in moved.values())  # what unticking did, per scan
    from PySide6.QtCore import Qt

    t = w.register_panes.table.table
    assert t.item(_row(w, key), 0).checkState() == Qt.Unchecked
    assert "left out" in t.item(_row(w, key), w.register_panes.table.STATUS).text()
    _tick(w, key, True)
    assert load_edge_exclusions(w.project_state.view.root) == []


def test_a_note_typed_first_is_the_reason_when_unticked(window):
    from cloudet.data.overlap_exclusions import load_edge_exclusions

    w = window
    w.register_panes.table.set_kind("ICP overlap")
    key = ("overlap", "a", "c")
    w.register_panes.table.table.item(_row(w, key), w.register_panes.table.NOTE).setText("mirror faces")
    _tick(w, key, False)
    assert [e.reason for e in load_edge_exclusions(w.project_state.view.root)] == ["mirror faces"]


def test_a_cone_and_a_sticker_are_switched_in_markers_json(window):
    from cloudet.data.references import load_references
    from cloudet.data.markers import load_markers

    w = window
    w.register_panes.table.set_kind("cone")
    _tick(w, ("cone", "a", "T1"), False)
    obs = {(o.scan, o.marker): o for o in load_markers(w.project_state.view.root).observations}
    assert obs[("a", "T1")].use is False and obs[("b", "T1")].use is True
    e = load_references(w.project_state.view.root).edits[-1]  # when and the value before (use true: not written)
    assert e["at"] and "use" not in e["before"] and e["after"]["use"] is False
    _tick(w, ("cone", "a", "T1"), True)
    assert {(o.scan, o.marker): o.use for o in load_markers(w.project_state.view.root).observations}[("a", "T1")] is True
    w.register_panes.table.set_kind("sticker")
    _tick(w, ("sticker", "a", "S2"), False)  # a sticker with its silver-dot point: switched
    assert {(o.scan, o.marker): o.use for o in load_markers(w.project_state.view.root).observations}[("a", "S2")] is False
    _tick(w, ("sticker", "a", "S2"), True)
    assert {(o.scan, o.marker): o.use for o in load_markers(w.project_state.view.root).observations}[("a", "S2")] is True
    from PySide6.QtCore import Qt

    i = _row(w, ("sticker", "a", "S1"))  # without its silver-dot point: read as not used whatever is written
    assert not (w.register_panes.table.table.item(i, 0).flags() & Qt.ItemIsUserCheckable)
    assert "silver-dot" in w.register_panes.table.table.item(i, w.register_panes.table.STATUS).text()


def test_a_used_sticker_s_note_is_not_written_where_mark_would_drop_it(window):
    from cloudet.register.use_switch import set_note, set_use
    from cloudet.data.markers import load_markers

    w = window
    with pytest.raises(ValueError, match="untick it"):
        set_note(w.project_state.view.root, ("sticker", "a", "S2"), "why")
    set_use(w.project_state.view.root, ("sticker", "a", "S2"), False, "glare")  # unticked: its note is kept by Mark's export
    o = next(o for o in load_markers(w.project_state.view.root).observations if o.marker == "S2")
    assert o.use is False and o.note == "glare"
    with pytest.raises(ValueError, match="silver-dot"):
        set_use(w.project_state.view.root, ("sticker", "a", "S1"), True)


def test_a_photogrammetry_point_is_switched_through_its_pair(window):
    from PySide6.QtCore import Qt

    from cloudet.data.photo_matches import load_matches

    w = window
    w.register_panes.table.set_kind("photogrammetry")
    t = w.register_panes.table.table
    assert not (t.item(_row(w, ("photo", "P2")), 0).flags() & Qt.ItemIsUserCheckable)  # no sticker: greyed
    _tick(w, ("photo", "P1"), False)
    res = load_matches(w.project_state.view.root)
    assert res.pairs[0].excluded and res.edits[-1]["op"] == "exclude" and res.edits[-1]["reason"] == ""
    _tick(w, ("photo", "P1"), True)
    assert not load_matches(w.project_state.view.root).pairs[0].excluded


def test_an_overlap_left_out_by_the_rule_cannot_be_switched(window):
    from dataclasses import replace

    from PySide6.QtCore import Qt

    from cloudet.data.settings import load_settings, save_settings

    w = window
    s = load_settings(w.project_state.view.root)
    save_settings(w.project_state.view.root, replace(s, registration=replace(s.registration, min_blocks=10 ** 6)))
    w.files.refresh_from_disk()
    w.register_panes.table.set_kind("ICP overlap")
    i = _row(w, ("overlap", "a", "b"))
    assert not (w.register_panes.table.table.item(i, 0).flags() & Qt.ItemIsUserCheckable)
    assert "blocks" in w.register_panes.table.table.item(i, w.register_panes.table.STATUS).text()
