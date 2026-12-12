"""Toggle each observation type, persist its use flag, and update Pre-check."""

from __future__ import annotations

import os
import shutil

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
from cloudet.data.overlap_exclusions import load_edge_exclusions
from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity, save_matches
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
from cloudet.data.references import load_references
from cloudet.gui.common.jobs import JobName
from cloudet.gui.window import ProjectWindow
from cloudet.register.precheck import changes
from adjustment_window_testbed import qapp, walls  # noqa: E402,F401 - fixtures
from window_actions import wait_for_result


pytestmark = pytest.mark.rendering


@pytest.fixture
def window(qtbot, qapp, walls, tmp_path):  # noqa: F811

    root = tmp_path / "p"
    shutil.copytree(walls, root)
    save_markers(root, MarkerSet([Observation("a", "T1", (2100.0, -400.0, 1100.0)),
                                  Observation("b", "T1", (2100.0, -400.0, 1100.0)),
                                  Observation("a", "S1", (2101.0, -400.0, 1100.0), kind="sticker"),  # no silver dot
                                  Observation("a", "S2", (2101.0, -399.0, 1100.3), kind="sticker", normal=(0, 0, 1),
                                              offset_mm=0.3, face_xyz=(2101.0, -399.0, 1100.0), offset_n=500,
                                              offset_sigma_mm=0.002)], sigma_mm=0.03))
    save_photogrammetry(root, PhotoSet([PhotoPoint("P1", (1.0, 2.0, 3.0)), PhotoPoint("P2", (5.0, 2.0, 3.0))]))
    save_matches(root, MatchResult(Similarity(np.eye(3), np.zeros(3), 1.0), [MatchPair("P1", "S2", (1.0, 2.0, 3.0), 0.1)],
                                   2.0, unmatched_photo=["P2"]))
    w = ProjectWindow(root)
    w.actions.raise_errors = True
    wait_for_result(qtbot, lambda: not w.job_queue.active and w.register_panes.precheck.result is not None, timeout=60_000)
    yield w
    w.close()


def _row(w, key):

    t = w.register_panes.table.table
    for i in range(t.rowCount()):
        if t.item(i, 0).data(Qt.UserRole + 1) == key:
            return i
    raise AssertionError(f"no row {key}")


def _tick(w, key, on: bool):

    w.register_panes.table.table.item(_row(w, key), 0).setCheckState(Qt.Checked if on else Qt.Unchecked)


@pytest.fixture
def unchecked_overlap(window):
    observations = window.register_panes.table
    observations.set_kind("ICP overlap")
    key = ("overlap", "a", "b")
    _tick(window, key, False)
    return window, key


def test_unticking_an_overlap_saves_the_exclusion_without_a_note(unchecked_overlap):
    window, _ = unchecked_overlap
    exclusions = load_edge_exclusions(window.project_state.view.root)
    assert [(entry.scans, entry.reason) for entry in exclusions] == [(("a", "b"), "")]
    assert exclusions[0].date


@pytest.fixture
def precheck_excluding_overlap(qtbot, unchecked_overlap):
    window, key = unchecked_overlap
    precheck = window.register_panes.precheck
    assert precheck.stale() or JobName.PRECHECK in window.job_queue.active
    wait_for_result(qtbot, lambda: not window.job_queue.active and not precheck.stale(), timeout=60_000)
    return window, key, precheck


def test_precheck_leaves_out_an_unticked_overlap(precheck_excluding_overlap):
    _, _, precheck = precheck_excluding_overlap
    assert all((overlap.source, overlap.target) != ("a", "b") for overlap in precheck.result.overlaps)


def test_precheck_reports_what_moved_after_exclusion(precheck_excluding_overlap):
    _, _, precheck = precheck_excluding_overlap
    moved = changes(precheck.previous, precheck.result)
    assert moved and all("→" in move for move in moved.values())


def test_table_marks_an_excluded_overlap_as_left_out(precheck_excluding_overlap):
    window, key, _ = precheck_excluding_overlap
    observations = window.register_panes.table
    row = _row(window, key)
    assert observations.table.item(row, 0).checkState() == Qt.Unchecked
    assert "left out" in observations.table.item(row, observations.STATUS).text()


def test_checking_an_overlap_again_removes_its_exclusion(precheck_excluding_overlap):
    window, key, _ = precheck_excluding_overlap
    _tick(window, key, True)
    assert load_edge_exclusions(window.project_state.view.root) == []


def test_a_note_typed_first_is_the_reason_when_unticked(window):

    w = window
    w.register_panes.table.set_kind("ICP overlap")
    key = ("overlap", "a", "c")
    w.register_panes.table.table.item(_row(w, key), w.register_panes.table.NOTE).setText("mirror faces")
    _tick(w, key, False)
    assert [e.reason for e in load_edge_exclusions(w.project_state.view.root)] == ["mirror faces"]


@pytest.mark.parametrize("kind, marker", [("cone", "T1"), ("sticker", "S2")])
def test_a_marker_use_flag_roundtrips_in_the_record(window, kind, marker):
    root = window.project_state.view.root
    window.register_panes.table.set_kind(kind)
    for used in (False, True):
        _tick(window, (kind, "a", marker), used)
        observations = {(row.scan, row.marker): row.use for row in load_markers(root).observations}
        assert observations["a", marker] is used
        if kind == "cone":
            assert observations["b", marker] is True


def test_cone_use_change_records_the_previous_value(window):
    window.register_panes.table.set_kind("cone")
    _tick(window, ("cone", "a", "T1"), False)
    edit = load_references(window.project_state.view.root).edits[-1]
    assert edit["at"] and "use" not in edit["before"] and edit["after"]["use"] is False


def test_a_sticker_without_a_silver_dot_cannot_be_ticked(window):
    observations = window.register_panes.table
    observations.set_kind("sticker")
    row = _row(window, ("sticker", "a", "S1"))
    assert not (observations.table.item(row, 0).flags() & Qt.ItemIsUserCheckable)
    assert "silver-dot" in observations.table.item(row, observations.STATUS).text()


def test_a_used_sticker_s_note_is_not_written_where_mark_would_drop_it(window):
    from cloudet.register.use_switch import set_note, set_use

    w = window
    with pytest.raises(ValueError, match="untick it"):
        set_note(w.project_state.view.root, ("sticker", "a", "S2"), "why")
    set_use(w.project_state.view.root, ("sticker", "a", "S2"), False, "glare")  # unticked: its note is kept by Mark's export
    o = next(o for o in load_markers(w.project_state.view.root).observations if o.marker == "S2")
    assert o.use is False and o.note == "glare"
    with pytest.raises(ValueError, match="silver-dot"):
        set_use(w.project_state.view.root, ("sticker", "a", "S1"), True)


def test_a_photogrammetry_point_is_switched_through_its_pair(window):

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


    from cloudet.data.settings import load_settings, save_settings

    w = window
    s = load_settings(w.project_state.view.root)
    save_settings(w.project_state.view.root, replace(s, registration=replace(s.registration, min_blocks=10 ** 6)))
    w.files.refresh_from_disk()
    w.register_panes.table.set_kind("ICP overlap")
    i = _row(w, ("overlap", "a", "b"))
    assert not (w.register_panes.table.table.item(i, 0).flags() & Qt.ItemIsUserCheckable)
    assert "blocks" in w.register_panes.table.table.item(i, w.register_panes.table.STATUS).text()
