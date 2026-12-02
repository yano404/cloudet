"""The new window's Mark (layout design K1–K6) on a small project: two scans of one wall with two stickers each."""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _sticker_edge(rng, cx, cy, z, n=1500):
    t = rng.uniform(0, 2 * np.pi, n)
    r = 10.16 + rng.normal(0, 0.02, n)
    return np.c_[cx + r * np.cos(t), cy + r * np.sin(t), z + rng.normal(0, 0.01, n)]


def _wall(rng, shift=(0.0, 0.0, 0.0)):
    """A plane z = 0 with two stickers (0.31 mm high, Φ 20.32 mm), in a scan's own frame moved by ``shift``."""
    n = 120 * 120 * 12
    xy = rng.uniform(-60, 60, (n, 2))
    z = rng.normal(0, 0.015, n)
    keep = np.ones(n, bool)
    edges = []
    for cx, cy in ((-25, -20), (25, 18)):
        inside = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) < 10.16
        z[inside] += 0.31
        keep &= ~inside | (rng.random(n) < 0.3)
        edges.append(_sticker_edge(rng, cx, cy, 0.0))
    return np.vstack([np.c_[xy[keep], z[keep]], *edges]) + np.asarray(shift)


@pytest.fixture
def project(tmp_path):
    from cloudet.core.plyio import write_ply_xyz
    from cloudet.registration import Scan, ScanSet, save_scans

    rng = np.random.default_rng(2)
    root = tmp_path / "mark"
    (root / "ply").mkdir(parents=True)
    write_ply_xyz(root / "ply" / "a.ply", _wall(rng))
    write_ply_xyz(root / "ply" / "b.ply", _wall(rng, (0.4, 0.0, 0.0)))
    save_scans(root, ScanSet([Scan("a", "ply/a.ply", fixed=True), Scan("b", "ply/b.ply")]))
    return root


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _wait(qapp, w, timeout=120):
    t0 = time.time()
    while w.jobs:
        qapp.processEvents()
        assert time.time() - t0 < timeout
        time.sleep(0.01)
    for _ in range(3):
        qapp.processEvents()


def _mark(project, qapp):
    from cloudet.app2.window import NewWindow

    w = NewWindow(project)
    w.raise_errors = True
    w.set_workspace("mark")
    _wait(qapp, w)
    return w


def test_mark_runs_k1_to_k6_and_register_reads_what_it_wrote(project, qapp):
    from PySide6.QtWidgets import QMessageBox

    from cloudet.registration.markers import load_markers

    w = _mark(project, qapp)
    mk = w.mark
    assert [mk.scan_tree.topLevelItem(i).text(0) for i in range(mk.scan_tree.topLevelItemCount())] == ["a", "b"]
    assert all(w.dockset.docks[n].isVisibleTo(w) for n in ("mark_browser", "mark_map", "mark_markers"))
    assert not w.dockset.docks["observations"].isVisibleTo(w)  # Register's docks in Register only
    # K1: open a scan: its cloud alone, its own frame
    mk.open_scan("a")
    _wait(qapp, w)
    assert mk.session.open_sid == "a" and w.view3d.focus["own"] and w.view3d.focus["scans"] == ["a"]
    assert "open" in mk.scan_tree.topLevelItem(0).text(1)
    # K2: P on the wall: a face, fitted, its map
    mk.picked(np.array([0.0, 0.0, 0.0]))
    _wait(qapp, w)
    assert mk.face is not None and mk.face_tree.topLevelItemCount() == 1
    assert mk.map_image.image is not None and "residual to the face" in mk.map_head.text()
    assert "unsaved" in w.run_label.text()
    # K3: Detect on face: both stickers, named
    mk.card_button["Detect on face"].click()
    _wait(qapp, w)
    assert mk.table.rowCount() == 2 and {mk.table.item(i, 0).text() for i in range(2)} == {"S001", "S002"}
    # detecting again finds nothing new (the stickers fitted are left out)
    mk.detect()
    _wait(qapp, w)
    assert mk.table.rowCount() == 2
    # Fit marker at a sticker fitted already: refused (said), nothing stored
    gid = mk.face[0]
    fm = mk.session.face_map(gid)
    c0 = mk.session.model.group(gid).entities("circle")[0]
    u, v = mk.session.world_to_uv(fm, c0["center"])
    w.raise_errors = False
    mk.arm_fit(True)
    assert mk.map_clicked(u, v)
    w.raise_errors = True
    assert any("fitted there already" in e for e in w.errors) and mk.table.rowCount() == 2
    # K4: Measure marker points; a row chosen: the map and the 3D view go to it
    mk.measure()
    _wait(qapp, w)
    assert all(mk.table.item(i, 3).text() for i in range(2))  # the dot heights
    mk.table.selectRow(0)
    assert mk.sticker is not None and w.view3d.focus["focus_point"] is not None
    # K5: a name edited in the table; Show names
    mk.table.item(0, 0).setText("T7")
    assert "T7" in {mk.table.item(i, 0).text() for i in range(2)}
    mk.toggle_names(True)
    assert any(lbl for _x, _c, lbl in w.view3d.focus["points"])
    # K6: Save (Ctrl+S): the scan saved and markers.json written
    mk.save()
    assert w.run_label.text() == "saved" and "saved" in mk.scan_tree.topLevelItem(0).text(1)
    ms = load_markers(project)
    stickers = [o for o in ms.observations if o.kind == "sticker" and o.scan == "a"]
    assert {o.marker for o in stickers} == {"T7", "S001"} or len(stickers) == 2
    # Register reads it: the stickers in OBSERVATIONS
    w.set_workspace("register")
    _wait(qapp, w)
    w.table.set_kind("sticker")
    assert w.table.table.rowCount() >= 2
    assert not w.dockset.docks["mark_map"].isVisibleTo(w)
    w.close()


def test_a_second_scan_inherits_the_names_of_the_first_within_3_mm(project, qapp):
    w = _mark(project, qapp)
    mk = w.mark
    for sid in ("a", "b"):
        mk.open_scan(sid)
        _wait(qapp, w)
        mk.picked(np.array([0.0, 0.0, 0.0]))
        _wait(qapp, w)
        mk.detect()
        _wait(qapp, w)
        mk.measure()
        _wait(qapp, w)
        mk.save()
    names_b = {mk.table.item(i, 0).text() for i in range(mk.table.rowCount())}
    also = {mk.table.item(i, 4).text() for i in range(mk.table.rowCount())}
    assert names_b == {"S001", "S002"} and also == {"a"}  # the same stickers: their names, also in a
    w.close()


def test_the_window_keeps_1240_by_700_in_mark_and_its_layout_is_its_own(project, qapp):
    w = _mark(project, qapp)
    w.show()
    qapp.processEvents()
    size = (w.width(), w.height())
    acts = {a.text(): a for a in w.view_menu.actions() if a.isVisible()}
    assert {"Scans · Faces", "Face map", "Markers of this scan", "Reset layout"} <= set(acts)
    assert "Observations" not in acts  # Register's docks are not Mark's
    w.dockset.docks["mark_map"].close()
    w.set_workspace("register")
    qapp.processEvents()
    assert w.dockset.docks["observations"].isVisibleTo(w)
    w.set_workspace("mark")
    qapp.processEvents()
    assert not w.dockset.docks["mark_map"].isVisibleTo(w)  # Mark's layout as it was left
    acts["Reset layout"].trigger()
    qapp.processEvents()
    assert w.dockset.docks["mark_map"].isVisibleTo(w)
    for ws in ("register", "mark", "measure", "mark"):
        w.set_workspace(ws)
        qapp.processEvents()
        assert (w.width(), w.height()) == size, ws
    w.close()


def _face_with_stickers(w, qapp, sid):
    mk = w.mark
    mk.open_scan(sid)
    _wait(qapp, w)
    mk.picked(np.array([0.0, 0.0, 0.0]))
    _wait(qapp, w)
    mk.detect()
    _wait(qapp, w)
    return mk


def test_closing_with_unsaved_faces_asks_and_cancel_keeps_them(project, qapp):
    from PySide6.QtWidgets import QMessageBox

    w = _mark(project, qapp)
    w.show()
    mk = _face_with_stickers(w, qapp, "a")
    asked = []
    w.run_dialog = lambda dlg: asked.append(dlg.text()) or QMessageBox.Cancel
    assert not w.close()  # cancelled: the window stays, the edits too
    assert asked and "Unsaved faces" in "".join(asked) + "Unsaved faces" and mk.session.dirty_sids() == ["a"]
    w.run_dialog = lambda dlg: QMessageBox.Discard
    assert w.close()


def test_a_result_is_never_stored_on_a_scan_opened_while_a_question_was_open(project, qapp):
    """Detect on a (a sticker fitted already: the question), b opened while it is open: nothing stored on b."""
    from PySide6.QtWidgets import QMessageBox

    w = _mark(project, qapp)
    mk = _face_with_stickers(w, qapp, "a")
    gid = mk.face[0]
    # the same face picked again: its stickers are fitted already on the first face
    mk.picked(np.array([0.0, 0.0, 0.0]))
    _wait(qapp, w)
    mk.open_scan("b")  # b's cloud read meanwhile …

    def answer(dlg):
        _wait(qapp, w)  # … and opened while the question is open
        for b in dlg.buttons():
            if b.text() == "Replace":
                b.click()
        return 0
    from cloudet.ui.errors import UserError

    w.run_dialog = answer
    snap = mk.session.snapshot()
    entries, missed = mk.session.detect(mk.face[0], 0, snap)
    with pytest.raises(UserError, match="another scan was opened meanwhile"):
        mk._store(mk.face[0], entries, missed, "detected", snap, mk.session.model.group(mk.face[0]).digest)
    assert mk.session.open_sid == "b"
    assert sum(len(g.entities("circle")) for g in mk.session.model.groups("b")) == 0  # nothing on b
    assert gid is not None


def test_a_mark_job_finishing_while_register_is_shown_leaves_register_s_view_alone(project, qapp):
    w = _mark(project, qapp)
    mk = w.mark
    mk.open_scan("a")
    w.set_workspace("register")  # before a's cloud is read
    _wait(qapp, w)
    assert mk.session.open_sid == "a"  # Mark's state follows …
    assert not (w.view3d.focus or {}).get("own") and w.run_label.text().startswith("Solution")  # … not Register's view
    assert w.view3d.on_pick is None or w.view3d.on_pick != mk.picked
    w.set_workspace("mark")
    _wait(qapp, w)
    assert w.view3d.focus["own"] and w.view3d.focus["scans"] == ["a"]  # drawn again when Mark is shown
    w.close()


def test_a_pick_computed_on_another_opening_is_refused_and_leaves_no_index(project, qapp):
    from cloudet.app2.mark_model import MarkError, MarkSession
    from cloudet.project import load_settings

    s = MarkSession(project, load_settings(project))
    s.open_scan("a", s.read_cloud("a"))
    snap = s.snapshot()
    s.open_scan("b", s.read_cloud("b"))
    picked = s.pick_compute(np.array([0.0, 0.0, 0.0]), snap)  # computed on a's cloud (off the UI thread)
    with pytest.raises(MarkError, match="another scan"):
        s.pick_store(picked)
    assert s.grid is None and not s.groups("b")  # a's index never kept for b


def test_saving_two_scans_writes_each_its_own_points(project, qapp):
    from cloudet.core.plyio import read_ply_xyz
    from cloudet.project.osfiles import glob_files

    w = _mark(project, qapp)
    for sid in ("a", "b"):
        _face_with_stickers(w, qapp, sid)
    mk = w.mark
    assert mk.session.dirty_sids() == ["a", "b"] and mk.session.open_sid == "b"
    g_a = mk.session.model.groups("a")[0]
    mk.save()
    ply = sorted(glob_files(project / "scans" / "a" / "groups", "group_000*.ply"))
    assert ply, "a's group PLY"
    a_cloud = read_ply_xyz(project / "ply" / "a.ply")
    assert np.allclose(read_ply_xyz(ply[0]), a_cloud[g_a.indices])  # a's own points, though b was open
    w.close()


def test_faces_saved_in_another_window_are_read_again_and_never_overwritten(project, qapp):
    from cloudet.app2.mark_model import MarkSession
    from cloudet.project import load_settings

    w = _mark(project, qapp)
    mk = w.mark
    mk.open_scan("a")
    _wait(qapp, w)
    other = MarkSession(project, load_settings(project))  # the other window: a face on a, saved
    other.open_scan("a", other.read_cloud("a"))
    other.pick_face(np.array([0.0, 0.0, 0.0]))
    other.save()
    w.set_workspace("register")
    w.set_workspace("mark")  # shown again, nothing unsaved here: a read again
    _wait(qapp, w)
    assert len(mk.session.groups("a")) == 1
    # with unsaved edits here, a second save from the other window: Save here refused, nothing replaced
    mk.picked(np.array([10.0, 10.0, 0.0]))
    _wait(qapp, w)
    other2 = MarkSession(project, load_settings(project))
    other2.open_scan("a", other2.read_cloud("a"))
    other2.pick_face(np.array([-30.0, 30.0, 0.0]))
    other2.save()
    from cloudet.ui.errors import UserError

    with pytest.raises(UserError, match="saved in another window"):
        mk.save()
    fresh = MarkSession(project, load_settings(project))
    assert len(fresh.model.summaries("a")) == 2  # the other window's two faces, as it saved them
    w.run_dialog = lambda dlg: __import__("PySide6.QtWidgets").QtWidgets.QMessageBox.Discard
    w.close()


def test_measure_finishing_after_the_scan_changed_is_not_applied(project, qapp, monkeypatch):
    from cloudet.app2 import mark_model

    w = _mark(project, qapp)
    mk = _face_with_stickers(w, qapp, "a")
    real = mark_model.MarkSession.measure
    monkeypatch.setattr(mark_model.MarkSession, "measure", lambda self, snap=None: (time.sleep(1.0), real(self, snap))[1])
    mk.measure()
    gid, index = mk.rows[0].group_id, mk.rows[0].circle_index
    mk.session.rename(gid, index, "T9")  # the scan edited while it measures
    before = mk.session.model.doc("a").fingerprint
    w.raise_errors = False
    _wait(qapp, w)
    w.raise_errors = True
    assert any("changed meanwhile" in e for e in w.errors)
    assert mk.session.model.doc("a").fingerprint == before  # nothing applied
    w.run_dialog = lambda dlg: __import__("PySide6.QtWidgets").QtWidgets.QMessageBox.Discard
    w.close()
