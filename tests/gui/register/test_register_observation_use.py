"""Toggle each observation type, persist its use flag, and update Pre-check."""

from __future__ import annotations

import os
import shutil
from dataclasses import replace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.overlap_exclusions import load_edge_exclusions
from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity, save_matches
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
from cloudet.data.references import load_references
from cloudet.gui.common.jobs import JobName
from cloudet.gui.window import ProjectWindow
from cloudet.register.precheck import changes
from tests.support.adjustment_window_testbed import walls
from tests.support.register_testbed import open_window
from tests.support.window_actions import wait_for_result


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


def _observation_index(window, key, column=0):
    table = window.register_panes.table.table
    model = table.model()
    return next(model.index(row, column) for row in range(model.rowCount())
                if table.record_at(model.index(row, 0)).key == key)


def _tick(window, key, on: bool):
    index = _observation_index(window, key)
    index.model().setData(index, Qt.Checked if on else Qt.Unchecked, Qt.CheckStateRole)


@pytest.fixture
def unchecked_overlap(window):
    observations = window.register_panes.table
    observations.set_kind("ICP overlap")
    key = ("overlap", "a", "b")
    _tick(window, key, False)
    return window, key


def test_unticking_saves_without_reason(unchecked_overlap):
    """Unticking an overlap saves the exclusion without a note."""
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


def test_precheck_omits_unticked_overlap(precheck_excluding_overlap):
    """Precheck leaves out an unticked overlap."""
    _, _, precheck = precheck_excluding_overlap
    assert all((overlap.source, overlap.target) != ("a", "b") for overlap in precheck.result.overlaps)


def test_precheck_reports_exclusion_movement(precheck_excluding_overlap):
    """Precheck reports what moved after exclusion."""
    _, _, precheck = precheck_excluding_overlap
    moved = changes(precheck.previous, precheck.result)
    assert moved and all("→" in move for move in moved.values())


def test_table_marks_excluded_overlap(precheck_excluding_overlap):
    """Table marks an excluded overlap as left out."""
    window, key, _ = precheck_excluding_overlap
    observations = window.register_panes.table
    assert _observation_index(window, key).data(Qt.CheckStateRole) == Qt.Unchecked
    assert "left out" in _observation_index(window, key, observations.STATUS).data()


def test_rechecking_removes_exclusion(precheck_excluding_overlap):
    """Checking an overlap again removes its exclusion."""
    window, key, _ = precheck_excluding_overlap
    _tick(window, key, True)
    assert load_edge_exclusions(window.project_state.view.root) == []


def test_existing_note_becomes_reason(window):

    """A note typed first is the reason when unticked."""
    w = window
    w.register_panes.table.set_kind("ICP overlap")
    key = ("overlap", "a", "c")
    index = _observation_index(w, key, w.register_panes.table.NOTE)
    index.model().setData(index, "mirror faces")
    _tick(w, key, False)
    assert [e.reason for e in load_edge_exclusions(w.project_state.view.root)] == ["mirror faces"]


@pytest.mark.parametrize("kind, marker", [("cone", "T1"), ("sticker", "S2")])
def test_marker_use_flag_round_trips(window, kind, marker):
    """A marker use flag roundtrips in the record."""
    root = window.project_state.view.root
    window.register_panes.table.set_kind(kind)
    for used in (False, True):
        _tick(window, (kind, "a", marker), used)
        observations = {(row.scan, row.marker): row.use for row in load_markers(root).observations}
        assert observations["a", marker] is used
        if kind == "cone":
            assert observations["b", marker] is True


def test_cone_use_logs_previous_value(window):
    """Cone use change records the previous value."""
    window.register_panes.table.set_kind("cone")
    _tick(window, ("cone", "a", "T1"), False)
    edit = load_references(window.project_state.view.root).edits[-1]
    assert edit["at"] and "use" not in edit["before"] and edit["after"]["use"] is False


def test_objects_refresh_keeps_save_notice(window, qtbot):
    panes = window.register_panes
    panes.tabs.setCurrentWidget(panes.objects_tab.page)
    panes.table.set_kind("cone")

    _tick(window, ("cone", "a", "T1"), False)
    wait_for_result(qtbot, lambda: not window.job_queue.active and panes.objects_tab.reads.worker is None
                    and not panes.precheck.stale())

    message = window.status_message(workspace="register")
    assert "T1" in message and "next Adjust" in message


def test_undo_refuses_replaced_cone(window, qtbot):
    pane = window.register_panes.table
    pane.set_kind("cone")
    _tick(window, ("cone", "a", "T1"), False)
    root = window.project_state.view.root
    current = load_markers(root)
    rows = [replace(row, xyz=(2100.0, -400.0, 1101.0)) if (row.scan, row.marker) == ("a", "T1") else row
            for row in current]
    save_markers(root, replace(current, observations=rows))

    window.edit_history.action.trigger()
    _wait_for_observations(qtbot, window)

    assert not window.edit_history.action.isEnabled()
    assert "changed outside this window" in window.status_message(workspace="register")


def test_sticker_needs_silver_dot_for_use(window):
    """A sticker without a silver dot cannot be ticked."""
    observations = window.register_panes.table
    observations.set_kind("sticker")
    key = "sticker", "a", "S1"
    assert not (_observation_index(window, key).flags() & Qt.ItemIsUserCheckable)
    assert "silver-dot" in _observation_index(window, key, observations.STATUS).data()


def test_used_sticker_note_is_not_lost(window):
    """A used sticker s note is not written where mark would drop it."""
    from cloudet.register.use_switch import set_note, set_use

    w = window
    with pytest.raises(ValueError, match="untick it"):
        set_note(w.project_state.view.root, ("sticker", "a", "S2"), "why")
    set_use(w.project_state.view.root, ("sticker", "a", "S2"), False, "glare")  # unticked: its note is kept by Mark's export
    o = next(o for o in load_markers(w.project_state.view.root).observations if o.marker == "S2")
    assert o.use is False and o.note == "glare"
    with pytest.raises(ValueError, match="silver-dot"):
        set_use(w.project_state.view.root, ("sticker", "a", "S1"), True)


def test_photo_use_follows_its_pair(window):

    """A photogrammetry point is switched through its pair."""
    from cloudet.data.photo_matches import load_matches

    w = window
    w.register_panes.table.set_kind("photogrammetry")
    assert not (_observation_index(w, ("photo", "P2")).flags() & Qt.ItemIsUserCheckable)  # no sticker: greyed
    _tick(w, ("photo", "P1"), False)
    res = load_matches(w.project_state.view.root)
    assert res.pairs[0].excluded and res.edits[-1]["op"] == "exclude" and res.edits[-1]["reason"] == ""
    _tick(w, ("photo", "P1"), True)
    assert not load_matches(w.project_state.view.root).pairs[0].excluded


def test_rule_rejected_overlap_cannot_toggle(window):
    """An overlap left out by the rule cannot be switched."""
    from dataclasses import replace


    from cloudet.data.settings import load_settings, save_settings

    w = window
    s = load_settings(w.project_state.view.root)
    save_settings(w.project_state.view.root, replace(s, registration=replace(s.registration, min_blocks=10 ** 6)))
    w.files.refresh_from_disk()
    w.register_panes.table.set_kind("ICP overlap")
    key = "overlap", "a", "b"
    assert not (_observation_index(w, key).flags() & Qt.ItemIsUserCheckable)
    assert "blocks" in _observation_index(w, key, w.register_panes.table.STATUS).data()


def test_second_cone_reading_is_edited(window):
    root = window.project_state.view.root
    markers = load_markers(root)
    repeated = Observation("a", "T1", (2100.0, -400.0, 1103.0))
    save_markers(root, MarkerSet([*markers, repeated], sigma_mm=markers.sigma_mm))
    window.files.inputs_changed(records=("markers",))
    table = window.register_panes.table
    table.set_kind("cone")
    rows = [row for row in table.visible_observations if row.key[:3] == ("cone", "a", "T1")]
    _tick(window, rows[1].key, False)
    readings = {row.xyz[2]: row.use for row in load_markers(root) if (row.scan, row.marker) == ("a", "T1")}
    assert readings == {1100.0: True, 1103.0: False}
    action = read_operation_history(root).operations[-1]
    assert action.targets == (f"cone:{rows[1].reading_id}",)


@pytest.fixture(params=[
    ("cone", ("cone", "a", "T1")),
    ("sticker", ("sticker", "a", "S2")),
    ("ICP overlap", ("overlap", "a", "b")),
], ids=["cone", "sticker", "overlap"])
def changed_observation(qtbot, walls, tmp_path, request):
    kind, key = request.param
    root = tmp_path / "changed"
    shutil.copytree(walls, root)
    save_markers(root, MarkerSet([
        Observation("a", "T1", (2100., -400., 1100.)),
        Observation("b", "T1", (2100., -400., 1100.)),
        Observation("a", "S2", (2101., -399., 1100.3), kind="sticker", normal=(0, 0, 1), offset_mm=0.3,
                    face_xyz=(2101., -399., 1100.), offset_n=500, offset_sigma_mm=0.002),
    ], sigma_mm=0.03))
    with open_window(qtbot, root) as window:
        pane = window.register_panes.table
        pane.set_kind(kind)
        before = _shown_decision(window, key)
        assert before[0] == Qt.Checked
        _tick(window, key, False)
        _wait_for_observations(qtbot, window)
        unused = _shown_decision(window, key)
        index = _observation_index(window, key, pane.NOTE)
        index.model().setData(index, "Check this measurement", Qt.EditRole)
        _wait_for_observations(qtbot, window)
        assert _shown_decision(window, key) == (Qt.Unchecked, "Check this measurement")
        yield window, root, kind, key, before, unused


def _shown_decision(window, key):
    check = _observation_index(window, key).data(Qt.CheckStateRole)
    note = _observation_index(window, key, window.register_panes.table.NOTE).data()
    return check, note


def _wait_for_observations(qtbot, window):
    wait_for_result(qtbot, lambda: not window.job_queue.active and not window.job_queue.sequence.busy)


def _undo_decision(qtbot, window):
    latest = read_operation_history(window.project_state.view.root).operations[-1]
    action = window.edit_history.action
    assert action.isEnabled() and action.text() != "Undo"
    action.trigger()
    _wait_for_observations(qtbot, window)
    remaining = read_operation_history(window.project_state.view.root)
    assert remaining is None or all(step.identity != latest.identity for step in remaining.operations)


def test_reopening_clears_note_undo(qtbot, changed_observation):
    current, root, kind, key, _, _ = changed_observation
    assert current.close()
    with open_window(qtbot, root) as window:
        window.register_panes.table.set_kind(kind)

        assert not window.edit_history.action.isEnabled()
        assert _shown_decision(window, key) == (Qt.Unchecked, "Check this measurement")


def test_repeated_undo_restores_use(qtbot, changed_observation):
    window, _, _, key, before, unchecked = changed_observation

    _undo_decision(qtbot, window)
    assert _shown_decision(window, key) == unchecked
    _undo_decision(qtbot, window)

    assert _shown_decision(window, key) == before


def test_redo_reapplies_note(qtbot, changed_observation):
    window, _, _, key, _, unchecked = changed_observation
    _undo_decision(qtbot, window)
    assert _shown_decision(window, key) == unchecked

    window.edit_history.redo_action.trigger()
    _wait_for_observations(qtbot, window)

    assert _shown_decision(window, key) == (Qt.Unchecked, "Check this measurement")
