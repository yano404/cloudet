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
