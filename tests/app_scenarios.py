"""End-to-end scenarios on the real CloudetAppWindow (run by test_app_window_e2e.py).

Each scenario builds the full window (VTK view included), drives it through
the same methods the buttons and the tree call, and asserts on the model and
on disk. Run one directly: ``python tests/app_scenarios.py single_scan``.
The window is never shown; it needs a Qt platform that can create the VTK
widget (``cocoa`` on macOS, ``xcb`` with a display on Linux; ``offscreen``
crashes inside pyvistaqt).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from cloudet.core.plyio import write_ply_xyz
from cloudet.fit.picking import PickParams
from cloudet.project.store import SourceInfo, save_manifest
from cloudet.registration import Scan, ScanSet
from cloudet.registration.multiscan import load_phase_docs
from cloudet.registration.scans import save_scans

APP = QApplication.instance() or QApplication([])


def _window(project: Path, cloud: Path | None = None):
    from cloudet.ui.main_window import CloudetAppWindow

    win = CloudetAppWindow(str(project), cloud_path=None if cloud is None else str(cloud))
    errors: list[str] = []
    status = win._status

    def record(msg):
        if str(msg).startswith("error"):
            errors.append(str(msg))
        status(msg)

    win._status = record
    win.errors = errors
    win.groups_panel.autofit_cb.setChecked(True)
    return win


def _floor_and_wall(rng, n=40000):
    floor = np.c_[rng.uniform(0, 200, (n, 2)), rng.normal(0, 0.02, n)]
    wall = np.c_[rng.uniform(0, 200, n), rng.normal(300, 0.02, n), rng.uniform(10, 210, n)]
    return np.vstack([floor, wall])


def _single_project(tmp: Path, pts: np.ndarray) -> tuple[Path, Path]:
    ply = tmp / "scan.ply"
    write_ply_xyz(ply, pts)
    proj = tmp / "proj"
    proj.mkdir()
    save_manifest(proj, SourceInfo(path=str(ply), n_points=len(pts)), PickParams(), n_groups=0)
    return proj, ply


def _multi_project(tmp: Path, rng) -> Path:
    root = tmp / "proj"
    (root / "ply").mkdir(parents=True)
    for sid in ("scan_a", "scan_b"):
        write_ply_xyz(root / "ply" / f"{sid}.ply", _floor_and_wall(rng, 30000))
    save_scans(root, ScanSet([Scan("scan_a", "ply/scan_a.ply", fixed=True), Scan("scan_b", "ply/scan_b.ply")]))
    return root


def _rows(win):
    return list(win.groups_panel._iter_group_tree_items())


def single_scan(tmp: Path) -> None:
    """Pick, tree select / rename / hide, merge, fit, save, delete, save."""
    proj, ply = _single_project(tmp, _floor_and_wall(np.random.default_rng(0)))
    win = _window(proj, ply)
    win.groups_panel._load_cloud()
    win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0]))
    win.groups_panel._handle_pick(np.array([100.0, 300.0, 100.0]))
    assert [len(g["indices"]) for g in win.groups] == [40000, 40000]
    assert all(g["fit"] for g in win.groups) and win.active_group_id == 1
    assert win.model.is_dirty()

    win.tree.setCurrentItem(_rows(win)[0])
    APP.processEvents()
    assert win.active_group_id == 0
    _rows(win)[0].setText(0, "Floor")
    _rows(win)[1].setCheckState(0, Qt.Unchecked)
    for _ in range(3):
        APP.processEvents()
    assert [g["name"] for g in win.groups] == ["Floor", "G1"]
    assert [g["visible"] for g in win.groups] == [True, False]

    for row in _rows(win):
        row.setSelected(True)
    win.groups_panel._merge_selected()
    assert [(len(g["indices"]), g["fit"]) for g in win.groups] == [(80000, None)]
    win.groups_panel._fit_active()
    assert win.groups[0]["fit"]["planes"]
    win.groups_panel._save_all()
    assert not win.model.is_dirty()
    assert (proj / "groups" / "group_000.json").is_file()

    win.groups_panel._delete_groups([win.groups[0]["id"]])
    win.groups_panel._save_all()
    assert not list((proj / "groups").iterdir())
    assert not win.errors, win.errors


def multi_scan(tmp: Path) -> None:
    """Switch with unsaved edits, Save All, phases, delete-all, discard, reopen."""
    root = _multi_project(tmp, np.random.default_rng(1))
    win = _window(root)
    assert win._ms_current == "scan_a" and len(win.full_points) == 0
    win.scans_panel._ms_choose("scan_a")
    win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0]))
    win.groups_panel._handle_pick(np.array([100.0, 300.0, 100.0]))
    win.model.select(0, "plane", 0)
    win.scans_panel._ms_choose("scan_b")
    win.groups_panel._handle_pick(np.array([50.0, 50.0, 0.0]))
    assert win.model.dirty_sids() == ["scan_a", "scan_b"]
    scan_rows = {
        win.tree.topLevelItem(i).data(0, Qt.UserRole)[1]: win.tree.topLevelItem(i)
        for i in range(win.tree.topLevelItemCount())
    }
    assert scan_rows["scan_a"].childCount() == 2  # closed scan shows its unsaved groups

    win.scans_panel._ms_choose("scan_a")
    assert [g["name"] for g in win.groups] == ["G0", "G1"]
    assert (win.active_group_id, win._tree_focus, win._active_plane_index) == (0, "plane", 0)

    win.groups_panel._save_all()  # writes scan_b too, without switching to it
    assert win.model.dirty_sids() == [] and win._ms_current == "scan_a"
    assert len(load_phase_docs(root, "scan_a", "register")) == 2
    assert len(load_phase_docs(root, "scan_b", "register")) == 1

    n_points = len(win.full_points)
    win.scans_panel._ms_set_phase("measure")
    assert win.project_dir.parent.name == "measure" and win.groups == ()
    assert len(win.full_points) == n_points  # same scan: cloud kept
    win.groups_panel._handle_pick(np.array([120.0, 120.0, 0.0]))
    win.model.save()
    win.scans_panel._ms_set_phase("register")
    assert len(win.groups) == 2 and len(load_phase_docs(root, "scan_a", "measure")) == 1

    win.groups_panel._delete_groups([g["id"] for g in win.groups])
    win.scans_panel._ms_choose("scan_b")
    win.scans_panel._ms_choose("scan_a")
    assert win.groups == () and win.model.dirty_sids() == ["scan_a"]
    win.scans_panel._ms_discard_dirty()
    assert len(win.groups) == 2 and win.model.dirty_sids() == []

    fresh = _window(root)
    assert [g["name"] for g in fresh.groups] == ["G0", "G1"]
    assert not win.errors and not fresh.errors, (win.errors, fresh.errors)


def faces_and_features(tmp: Path) -> None:
    """Feature detect, u–v refit, u–v circle fit, circle rename, entity deletes."""
    rng = np.random.default_rng(2)
    n = 120 * 120 * 12
    xy = rng.uniform(-60, 60, (n, 2))
    z = rng.normal(0, 0.015, n)
    keep = np.ones(n, bool)
    for cx, cy in ((-25, -20), (25, 18)):
        inside = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) < 10.16
        z[inside] += 0.31
        keep &= ~inside | (rng.random(n) < 0.3)
    proj, ply = _single_project(tmp, np.c_[xy[keep], z[keep]])
    win = _window(proj, ply)
    win.groups_panel._load_cloud()
    win.groups_panel._handle_pick(np.array([0.0, 0.0, 0.0]))
    gid = win.groups[0]["id"]
    win.model.select(gid, "plane", 0)
    assert win._aux(win.uv_panel._active_plane_entry()).get("uv") is not None

    win.feature_panel._detect_features()
    assert len(win.feature_panel._feat_candidates) == 2
    win.feature_panel._accept_feature_candidates(list(win.feature_panel._feat_candidates))
    assert [c["name"] for c in win.groups[0]["fit"]["circles"]] == ["S001", "S002"]
    assert win._tree_focus == "circle"

    win.model.select(gid, "plane", 0)
    win.uv_panel._apply_uv_rect(-50, 0, -50, 0)
    win.uv_panel._refit_uv_selection()
    assert [p["plane_index"] for p in win.groups[0]["fit"]["planes"]] == [0, 1]
    assert (win._tree_focus, win._active_plane_index) == ("plane", 1)

    win.model.select(gid, "plane", 0)
    win.uv_panel._apply_uv_rect(-37, -13, -32, -8)
    win.uv_panel._fit_circle_uv_selection()
    assert len(win.groups[0]["fit"]["circles"]) == 3
    from cloudet.registration.stickers import is_quick_fit

    rim = win.groups[0]["fit"]["circles"][-1]
    assert "circular_feature" in rim["reasons"] and not is_quick_fit(rim)  # exported as a precise fit

    for item in _rows(win):
        for j in range(item.childCount()):
            child = item.child(j)
            if child.data(0, Qt.UserRole)[:1] == ("circle",) and child.data(0, Qt.UserRole)[2] == 0:
                child.setText(0, "T07")
    for _ in range(3):
        APP.processEvents()
    assert win.groups[0]["fit"]["circles"][0]["name"] == "T07"

    win.uv_panel._clear_uv_refit()
    assert [p["plane_index"] for p in win.groups[0]["fit"]["planes"]] == [0]
    win.groups_panel._delete_circles([(gid, 0)])
    assert [c["circle_index"] for c in win.groups[0]["fit"]["circles"]] == [1, 2]
    win.groups_panel._delete_planes([(gid, 0)])
    assert win.groups[0]["fit"] is None and win._tree_focus == "group"
    assert not win.errors, win.errors


def cylinder(tmp: Path) -> None:
    """3-point cylinder seed, refit, save."""
    rng = np.random.default_rng(4)
    n, radius = 200000, 50.0
    th, zz = rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 300, n)
    r = radius + rng.normal(0, 0.02, n)
    proj, ply = _single_project(tmp, np.c_[r * np.cos(th), r * np.sin(th), zz])
    win = _window(proj, ply)
    win.groups_panel._load_cloud()
    win.groups_panel.fit_kind_cb.setCurrentIndex(win.groups_panel.fit_kind_cb.findData("cylinder"))
    win.groups_panel._cyl_seed_points = [np.array([radius, 0, 150.0]), np.array([0, radius, 150.0])]
    win.groups_panel._pick_layers = [{"seed": np.array([-radius, 0, 150.0]), "depth_mm": 100.0, "n_points": 100}]
    win.groups_panel._pick_layer_i = 0
    win.groups_panel._handle_cylinder_3pt_pick(wall_t0=None, replace_last=False)
    g = win.groups[-1]
    assert abs(g["fit"]["cylinders"][0]["diameter_mm"] - 2 * radius) < 0.1
    assert win._tree_focus == "cylinder" and "_fit_cylinder_init" not in g
    win.groups_panel._fit_active()
    win.groups_panel._save_all()
    assert not win.model.is_dirty() and not win.errors, win.errors


def resources(tmp: Path) -> None:
    """Workspaces, settings apply, overlays kept across edits, stale pick index refused."""
    root = _multi_project(tmp, np.random.default_rng(5))
    win = _window(root)
    win.scans_panel._ms_choose("scan_a")
    win.scans_panel._ms_overlay_ids.add("scan_b")
    win.scans_panel._ms_draw_overlays()
    overlay = win.plotter.actors.get("ms_overlay_scan_b")
    win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0]))
    assert overlay is not None and win.plotter.actors.get("ms_overlay_scan_b") is overlay

    win.model.save_all()
    from cloudet.ui.workspace import WORKSPACES

    shown = {"register": "registration_dock", "reduce": "reduction_dock", "measure": "measure_dock"}
    for ws in WORKSPACES:
        win.workspace_panel._ws_set(ws, confirm=False)
        APP.processEvents()
        if ws in shown:  # the workspace finds its docks on the window by name
            assert getattr(win, shown[ws]).isVisibleTo(win), ws
    win.workspace_panel._ws_set("mark", confirm=False)
    assert win._ms_phase == "register" and len(win.groups) == 1
    from dataclasses import replace

    win.settings.view = replace(win.settings.view, cloud_cache_max_points=1_234_567)  # not in the form
    win.settings.detection = replace(win.settings.detection, final_refit_rounds=7, final_refit_tolerance=0.001)
    win.groups_panel.s_maxoverlay.setValue(10_000)
    win.groups_panel._apply_settings()
    assert win.settings.view.cloud_cache_max_points == 1_234_567  # kept by Apply
    assert (win.settings.detection.final_refit_rounds, win.settings.detection.final_refit_tolerance) == (7, 0.001)
    assert win.settings.view.overlay_max_points == 10_000
    overlay = win.plotter.actors.get("ms_overlay_scan_b")
    assert overlay is not None and overlay.GetMapper().GetInput().GetNumberOfPoints() == 10_000

    pts_a = win.full_points
    win.scans_panel._ms_choose("scan_b")
    assert not win._attach_to_cloud(pts_a, grid=object())
    assert win.grid is None
    win.groups_panel._ensure_grid()
    assert win.grid is not None
    # A background build for scan_b that reports after switching to scan_a is
    # refused by the cloud itself, not only by the worker token.
    pts_b = win.full_points
    win.scans_panel._ms_choose("scan_a")
    grid_a = win.grid

    from cloudet.ui.groups_panel import _GridJob

    late = _GridJob(pts_b, win.grid.cell_size)
    jobs = win.groups_panel._grid_jobs
    jobs.running = jobs.wanted = late  # even if the queue still wanted it
    win.groups_panel._on_grid_built(late, object(), "")
    assert win.grid is grid_a
    assert not win.errors, win.errors


def grid_builds(tmp: Path) -> None:
    """Switching scans quickly never runs two spatial index builds at once."""
    import time

    import cloudet.ui.groups_panel as groups_panel

    class SlowGrid(groups_panel.VoxelHashGrid):  # a build that outlasts the switches
        def __init__(self, *a, **k):
            time.sleep(1.5)
            super().__init__(*a, **k)

    groups_panel.VoxelHashGrid = SlowGrid
    root = _multi_project(tmp, np.random.default_rng(9))
    win = _window(root)
    gp = win.groups_panel
    starts = []
    start = gp._grid_jobs._start_fn

    def spy(job):
        assert gp._grid_thread is None, "a build is still running"
        starts.append(job)
        start(job)

    gp._grid_jobs._start_fn = spy
    for sid in ("scan_a", "scan_b", "scan_a", "scan_b"):
        win.scans_panel._ms_choose(sid)
        APP.processEvents()  # the deferred _schedule_grid_build runs
    deadline = time.monotonic() + 120
    while gp._grid_jobs.running is not None and time.monotonic() < deadline:
        win._pump()
        time.sleep(0.02)
    assert gp._grid_jobs.running is None
    assert 1 <= len(starts) <= 2, starts  # the first build, then only the latest wanted one
    assert win._ms_current == "scan_b" and win.grid is not None
    assert gp._ensure_grid() is win.grid
    assert not win.errors, win.errors


def reduction_per_scan(tmp: Path) -> None:
    """Unsaved reduction steps of a scan survive switching away and back; saving clears them."""
    root = _multi_project(tmp, np.random.default_rng(6))
    win = _window(root)
    win.scans_panel._ms_choose("scan_a")
    win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0]))
    key = f"plane:{win.groups[0]['id']}:0"
    idx = win.reduction_panel.rd_bind_combo.findData(key)
    assert idx >= 0, [win.reduction_panel.rd_bind_combo.itemData(i) for i in range(win.reduction_panel.rd_bind_combo.count())]
    win.reduction_panel.rd_bind_combo.setCurrentIndex(idx)
    win.reduction_panel._reduction_bind_active()
    ids = list(win._reduction.ids())
    assert ids and [k[1] for k, _s, _f in win.reduction_panel._reduction_unsaved()] == ["scan_a"]

    win.scans_panel._ms_choose("scan_b")
    assert not win._reduction.ids()
    win.scans_panel._ms_choose("scan_a")
    assert list(win._reduction.ids()) == ids  # not lost by the switch

    win.reduction_panel._reduction_save_unsaved()
    assert (root / "scans" / "scan_a" / "recipe.json").is_file()
    assert win.reduction_panel._reduction_unsaved() == []
    assert not win.errors, win.errors


def unreadable_group(tmp: Path) -> None:
    """A group that cannot be read is reported once and survives saving the scan."""
    import cloudet.ui.edit_state as edit_state

    root = _multi_project(tmp, np.random.default_rng(1))
    win = _window(root)
    win.scans_panel._ms_choose("scan_a")
    for xyz in ([100.0, 100.0, 0.0], [100.0, 300.0, 100.0]):
        win.groups_panel._handle_pick(np.array(xyz))
    win.groups_panel._save_all()
    gdir = root / "scans" / "scan_a" / "groups"
    (gdir / "group_000_indices.npy").unlink()

    shown = []
    edit_state.QMessageBox.warning = staticmethod(lambda *a: shown.append(a[2]))
    fresh = _window(root)
    fresh.scans_panel._ms_choose("scan_a")
    APP.processEvents()  # the report is shown after the command
    assert [g["id"] for g in fresh.groups] == [1]
    assert len(shown) == 1 and "G0" in shown[0], shown
    fresh.groups_panel._delete_groups([1])
    fresh.groups_panel._save_all()  # deletes G1 only
    assert (gdir / "group_000.json").exists() and not list(gdir.glob("group_001*"))
    fresh.scans_panel._ms_choose("scan_b")
    fresh.scans_panel._ms_choose("scan_a")
    APP.processEvents()
    assert len(shown) == 1  # once per scan
    assert not win.errors and not fresh.errors, (win.errors, fresh.errors)


def busy_input(tmp: Path) -> None:
    """While a long step pumps the event loop, input to the app's windows is dropped, not queued."""
    from PySide6.QtCore import QEvent, QTimer
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QDialog, QWidget

    from cloudet.ui.app_common import BUSY_MESSAGE

    class Probe(QWidget):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.keys = 0
            self.releases = 0

        def event(self, e):
            if e.type() == QEvent.KeyPress:
                self.keys += 1
                return True
            if e.type() == QEvent.KeyRelease:
                self.releases += 1
                return True
            return super().event(e)

    proj, _ply = _single_project(tmp, _floor_and_wall(np.random.default_rng(8), 5000))
    win = _window(proj)
    win.groups_dock.setFloating(True)  # a floating dock is its own top-level window
    dialog = QDialog(win)  # a non-modal dialog of the window
    dialog.show()
    probes = {
        "window": Probe(win),
        "floating dock": Probe(win.groups_dock),
        "dialog": Probe(dialog),
    }
    other = Probe()  # an unrelated top-level window

    def key(kind=QEvent.KeyPress):
        return QKeyEvent(kind, Qt.Key_Delete, Qt.NoModifier)

    def post_all():
        for p in (*probes.values(), other):
            QApplication.postEvent(p, key())

    post_all()
    ran = []
    QTimer.singleShot(0, lambda: ran.append(win._guard(lambda: ran.append("ran"))))
    win._pump()
    assert {k: p.keys for k, p in probes.items()} == dict.fromkeys(probes, 0)
    assert other.keys == 1 and ran == [False]
    assert win.statusBar().currentMessage() == BUSY_MESSAGE
    APP.processEvents()
    assert all(p.keys == 0 for p in probes.values())  # dropped, not replayed afterwards

    # an inner pump does not lift the gate of the outer one
    def inner():
        win._pump()
        post_all()
        QApplication.sendPostedEvents()  # delivered now, while the outer pump runs

    QTimer.singleShot(0, inner)
    win._pump()
    assert all(p.keys == 0 for p in probes.values()), {k: p.keys for k, p in probes.items()}

    # releases pass, so nothing is left pressed
    QApplication.postEvent(probes["window"], key(QEvent.KeyRelease))
    win._pump()
    assert probes["window"].releases == 1

    # a modal dialog the step opens, and the widgets inside it, still get input
    modal_probe = []

    def open_modal():
        modal = QDialog(win)
        modal.setModal(True)
        modal.show()
        modal_probe.append(Probe(modal))
        QApplication.postEvent(modal_probe[0], key())
        QApplication.postEvent(probes["window"], key())
        QApplication.sendPostedEvents()
        modal.close()

    QTimer.singleShot(0, open_modal)
    win._pump()
    assert modal_probe and modal_probe[0].keys == 1 and probes["window"].keys == 0

    # a refused action redraws the edit-state views from the model afterwards
    redraws = []
    render = win._render_edit_state
    win._render_edit_state = lambda change: (redraws.append(change), render(change))
    QTimer.singleShot(0, lambda: win._guard(lambda: None))
    win._pump()
    for _ in range(20):
        APP.processEvents()
    assert redraws, "no redraw after a refused action"
    win._render_edit_state = render

    # Accept refused while busy: the review dialog stays open with its candidates
    review = QDialog(win)
    review.show()
    win._pumping += 1
    win.feature_panel._accept_feature_review(review, [])
    win._pumping -= 1
    assert review.isVisible()
    win.feature_panel._accept_feature_review(review, [])
    assert not review.isVisible()

    post_all()
    APP.processEvents()
    assert all(p.keys == 1 for p in probes.values())  # outside a long step input is delivered
    assert win._guard(lambda: ran.append("ran")) is True and ran == [False, "ran"]
    dialog.close()
    assert not win.errors, win.errors


def _check_group_actors(win) -> None:
    """Group actors on screen are exactly the visible groups, each drawn from its current points."""
    import cloudet.ui.render_panel as render_panel

    on_screen = {n for n in win.plotter.actors if n.startswith("group_")}
    want = {f"group_{g['id']:03d}" for g in win.groups if g["visible"]}
    assert on_screen == want, (on_screen, want)
    settings = win.render_panel._group_display_settings()
    for g in win.groups:
        if not g["visible"]:
            continue
        actor = win.plotter.actors[f"group_{g['id']:03d}"]
        n = actor.GetMapper().GetInput().GetNumberOfPoints()
        expect = len(render_panel.display_xyz(win.full_points[g["indices"]], *settings[:2], backend=settings[2]))
        assert n == expect, (g["id"], n, expect)


def group_display_switch(tmp: Path) -> None:
    """Switching scans while groups are decimated leaves no actor of the scan left behind."""
    import time

    import cloudet.ui.render_panel as render_panel

    real = render_panel._group_display_xyz

    def slow(points, indices, settings):
        time.sleep(0.4)
        return real(points, indices, settings)

    render_panel._group_display_xyz = slow
    render_panel.SYNC_GROUP_DISPLAY_POINTS = 0
    root = _multi_project(tmp, np.random.default_rng(1))
    win = _window(root)
    win.groups_panel.autofit_cb.setChecked(False)
    rp = win.render_panel

    def wait():
        deadline = time.monotonic() + 30
        while rp._display_jobs.running is not None and time.monotonic() < deadline:
            win._pump()
            time.sleep(0.01)
        APP.processEvents()

    win.scans_panel._ms_choose("scan_a")
    win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0]))
    win.groups_panel._handle_pick(np.array([100.0, 300.0, 100.0]))
    wait()
    _check_group_actors(win)
    win.scans_panel._ms_choose("scan_b")  # scan_b has no groups
    wait()
    _check_group_actors(win)
    win.scans_panel._ms_choose("scan_a")  # the cloud comes back from the RAM cache
    win.scans_panel._ms_choose("scan_b")  # ... and goes away while scan_a's groups are decimated
    wait()
    _check_group_actors(win)
    win.scans_panel._ms_choose("scan_a")
    wait()
    _check_group_actors(win)
    win.model.save_all()
    rp._group_xyz.clear()
    rp._refresh_group_actors()
    worker = rp._display_thread
    assert worker is not None and worker.isRunning()
    win.close()  # waits for every worker thread of the window
    assert not worker.isRunning()
    assert not win.errors, win.errors


def group_display(tmp: Path) -> None:
    """Large groups are decimated in the background: one job at a time, stale results unused."""
    import time

    import cloudet.ui.render_panel as render_panel

    real = render_panel._group_display_xyz

    def slow(points, indices, settings):
        time.sleep(0.4)
        return real(points, indices, settings)

    render_panel._group_display_xyz = slow
    render_panel.SYNC_GROUP_DISPLAY_POINTS = 0  # every group goes to the background
    proj, ply = _single_project(tmp, _floor_and_wall(np.random.default_rng(11)))
    win = _window(proj, ply)
    win.groups_panel._load_cloud()
    win.groups_panel.autofit_cb.setChecked(False)
    rp = win.render_panel
    starts = []
    start = rp._display_jobs._start_fn

    def spy(job):
        assert rp._display_thread is None, "a display job is still running"
        starts.append(job)
        start(job)

    rp._display_jobs._start_fn = spy

    def wait():
        deadline = time.monotonic() + 30
        while rp._display_jobs.running is not None and time.monotonic() < deadline:
            win._pump()
            time.sleep(0.01)
        APP.processEvents()

    win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0]))
    g0 = win.groups[0]["id"]
    assert f"group_{g0:03d}" not in win.plotter.actors  # not drawn yet: the UI did not wait
    win.groups_panel._handle_pick(np.array([100.0, 300.0, 100.0]))  # while G0 is decimated
    g1 = win.groups[1]["id"]
    wait()
    assert {f"group_{g0:03d}", f"group_{g1:03d}"} <= set(win.plotter.actors)
    decimated = [gid for job in starts for gid, _ in job.items]
    assert sorted(decimated) == sorted([g0, g1]), decimated  # each group once, never in parallel (spy)
    _check_group_actors(win)

    # points added to a group while it is decimated: the actor shows the new points
    win.model.select(g1)
    win.append_cb.setChecked(True)
    win.groups_panel._handle_pick(np.array([150.0, 100.0, 0.0]))  # floor points into G1
    win.append_cb.setChecked(False)
    win.model.update_group(g1, name="appended")  # another edit while the job runs
    wait()
    _check_group_actors(win)

    # a group deleted while its points are decimated never gets an actor
    rp._group_xyz.clear()
    rp._refresh_group_actors()
    win.groups_panel._delete_groups([g1])
    wait()
    assert f"group_{g1:03d}" not in win.plotter.actors
    assert f"group_{g0:03d}" in win.plotter.actors
    assert not win.errors, win.errors

    # closing the window while a job runs must not abort the process
    win.model.save()
    rp._group_xyz.clear()
    rp._refresh_group_actors()
    assert rp._display_thread is not None and rp._display_thread.isRunning()
    win.close()
    assert rp._display_thread is None or not rp._display_thread.isRunning()


def render_once(tmp: Path) -> None:
    """A scan switch renders the 3D view a few times, not per actor, and the image is the same."""
    import contextlib
    import time

    root = _multi_project(tmp, np.random.default_rng(1))
    win = _window(root)
    win.show()
    renders = []
    real = win._render_now
    win._render_now = lambda *a, **k: (renders.append(1), real(*a, **k))[1]

    def switch(sid):
        n = len(renders)
        win.scans_panel._ms_choose(sid)
        n = len(renders) - n
        for _ in range(10):
            APP.processEvents()
            time.sleep(0.02)
        return n, win.plotter.screenshot(return_img=True)

    switch("scan_a")
    n_held, held = switch("scan_b")
    win._rendering_held = contextlib.nullcontext  # render every time, as before
    switch("scan_a")
    n_each, each = switch("scan_b")
    # held: one render at the end, plus one per pump that had something to show
    assert n_held <= 3 and n_each >= 3 * n_held, (n_held, n_each)
    assert np.array_equal(held, each)
    assert ((held[..., 0] > 150) & (held[..., 0] < 230)).sum() > 1000  # the grey cloud is there
    assert not win.errors, win.errors


def close_during_edges(tmp: Path) -> None:
    """Closing the window while edges are computed stops the worker after its pair."""
    import time

    import cloudet.ui.registration_panel as registration_panel

    def slow_edges(root, params, *, force=False, progress=None, cancelled=None):
        for k in range(100):  # 100 "pairs" of 0.1 s
            if cancelled is not None and cancelled():
                break
            time.sleep(0.1)
        return registration_panel.EdgeSet()  # as compute_edges does when cancelled (no pair finished)

    registration_panel.compute_edges = slow_edges
    root = _multi_project(tmp, np.random.default_rng(13))
    win = _window(root)
    win.registration_panel._rg_compute()
    worker = win.registration_panel._rg_worker
    time.sleep(0.3)
    assert worker is not None and worker.isRunning()
    t0 = time.perf_counter()
    win.close()
    took = time.perf_counter() - t0
    assert worker.cancel and not worker.isRunning()
    assert took < 1.5, took  # one pair, not the remaining ~9 s


def render_hold(tmp: Path) -> None:
    """An action renders once, a pump inside it shows progress, a background result renders once."""
    import time

    import cloudet.ui.render_panel as render_panel

    proj, ply = _single_project(tmp, _floor_and_wall(np.random.default_rng(14)))
    win = _window(proj, ply)
    win.show()
    win.groups_panel._load_cloud()
    renders = []
    real = win._render_now
    win._render_now = lambda *a, **k: (renders.append(1), real(*a, **k))[1]

    def thrice():
        for _ in range(3):
            win.plotter.render()

    win._guard(thrice)
    assert len(renders) == 1, renders  # one render per action

    seen = {}
    fit = win.groups_panel._fit_group

    def spy(g, **kw):
        seen["renders"] = len(renders)
        seen["actor"] = f"group_{g['id']:03d}" in win.plotter.actors
        return fit(g, **kw)

    win.groups_panel._fit_group = spy
    renders.clear()
    win._guard(lambda: win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0])))
    assert seen["actor"] and seen["renders"] >= 1, seen  # the new group is on screen while it is fitted

    # a background result with two groups renders once
    rp = win.render_panel
    groups = [(g["id"], g["indices"]) for g in win.groups]
    job = render_panel._GroupDisplayJob(win.full_points, groups, rp._group_display_settings())
    out = {gid: render_panel._group_display_xyz(win.full_points, idx, job.settings) for gid, idx in groups}
    rp._group_xyz.clear()
    rp._group_actor_state = {}
    rp._display_jobs.running = job
    renders.clear()
    rp._on_group_display_built(job, out)
    assert len(renders) == 1, renders
    assert not win.errors, win.errors


def group_display_scans(tmp: Path) -> None:
    """Same group ids in two scans: no result of one is drawn in the other; coming back reuses points."""
    import time

    import cloudet.ui.render_panel as render_panel

    real = render_panel._group_display_xyz
    calls = []

    def slow(points, indices, settings):
        calls.append(len(indices))
        time.sleep(0.4)
        return real(points, indices, settings)

    render_panel._group_display_xyz = slow
    render_panel.SYNC_GROUP_DISPLAY_POINTS = 0
    root = _multi_project(tmp, np.random.default_rng(1))
    win = _window(root)
    win.groups_panel.autofit_cb.setChecked(False)
    rp = win.render_panel

    def wait():
        deadline = time.monotonic() + 30
        while rp._display_jobs.running is not None and time.monotonic() < deadline:
            win._pump()
            time.sleep(0.01)
        APP.processEvents()

    win.scans_panel._ms_choose("scan_a")
    win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0]))  # scan_a G0
    win.groups_panel._handle_pick(np.array([100.0, 300.0, 100.0]))  # scan_a G1
    wait()
    _check_group_actors(win)
    win.scans_panel._ms_choose("scan_b")
    win.groups_panel._handle_pick(np.array([50.0, 50.0, 0.0]))  # scan_b G0, decimated in the background
    n = len(calls)
    win.scans_panel._ms_choose("scan_a")  # back before scan_b's job is done (cloud from the RAM cache)
    _check_group_actors(win)  # scan_a's groups come back at once ...
    assert len(calls) == n, "scan_a's groups were decimated again"  # ... from their kept points
    wait()  # scan_b's job finishes while scan_a is open
    _check_group_actors(win)
    win.model.select(0)  # scan_a G0 becomes active (redrawn)
    win.model.set_hidden([1], True)
    win.model.set_hidden([1], False)
    _check_group_actors(win)
    win.scans_panel._ms_choose("scan_b")
    wait()
    _check_group_actors(win)
    win.model.select(0)
    _check_group_actors(win)
    assert not win.errors, win.errors


def group_display_error(tmp: Path) -> None:
    """A failed decimation is reported and does not swallow the request that waited."""
    import time

    import cloudet.ui.render_panel as render_panel

    real = render_panel._group_display_xyz
    n = {"calls": 0, "fail": None}

    def flaky(points, indices, settings):
        n["calls"] += 1
        time.sleep(0.4)
        if n["calls"] == 1 or indices is n["fail"]:
            raise MemoryError("this one fails")
        return real(points, indices, settings)

    render_panel._group_display_xyz = flaky
    render_panel.SYNC_GROUP_DISPLAY_POINTS = 0
    proj, ply = _single_project(tmp, _floor_and_wall(np.random.default_rng(15)))
    win = _window(proj, ply)
    win.groups_panel._load_cloud()
    win.groups_panel.autofit_cb.setChecked(False)
    rp = win.render_panel
    messages = []
    status = win._status
    win._status = lambda msg: (messages.append(str(msg)), status(msg))[1]
    win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0]))  # G0: its job fails
    win.groups_panel._handle_pick(np.array([100.0, 300.0, 100.0]))  # G1: waits meanwhile
    deadline = time.monotonic() + 30
    while rp._display_jobs.running is not None and time.monotonic() < deadline:
        win._pump()
        time.sleep(0.01)
    APP.processEvents()
    g0, g1 = (g["id"] for g in win.groups)
    assert f"group_{g1:03d}" in win.plotter.actors  # the waiting group is drawn
    assert f"group_{g0:03d}" not in win.plotter.actors  # the failed one has no actor ...
    assert any("group display failed" in m for m in messages)  # ... and the failure is shown
    assert rp._display_jobs.running is None  # no retry loop

    # changing the display settings retries it
    from dataclasses import replace

    win.settings.view = replace(win.settings.view, display_voxel_size_mm=0.6)
    rp._refresh_group_actors()
    deadline = time.monotonic() + 30
    while rp._display_jobs.running is not None and time.monotonic() < deadline:
        win._pump()
        time.sleep(0.01)
    APP.processEvents()
    assert f"group_{g0:03d}" in win.plotter.actors
    _check_group_actors(win)

    # one job with both groups, one of them failing: the other one is still drawn
    n["fail"] = win.model.group(g0).indices
    win.settings.view = replace(win.settings.view, display_voxel_size_mm=0.65)
    rp._refresh_group_actors()
    deadline = time.monotonic() + 30
    while rp._display_jobs.running is not None and time.monotonic() < deadline:
        win._pump()
        time.sleep(0.01)
    APP.processEvents()
    assert f"group_{g1:03d}" in win.plotter.actors and f"group_{g0:03d}" not in win.plotter.actors
    n["fail"] = None

    # a group deleted while its new points are pending leaves no actor behind
    win.settings.view = replace(win.settings.view, display_voxel_size_mm=0.7)
    rp._refresh_group_actors()  # both groups pending again
    win.model.delete_groups([g0])
    deadline = time.monotonic() + 30
    while rp._display_jobs.running is not None and time.monotonic() < deadline:
        win._pump()
        time.sleep(0.01)
    APP.processEvents()
    assert {n for n in win.plotter.actors if n.startswith("group_")} == {f"group_{g1:03d}"}
    _check_group_actors(win)


SCENARIOS = {
    f.__name__: f
    for f in (
        single_scan, multi_scan, faces_and_features, cylinder, resources, reduction_per_scan,
        unreadable_group, busy_input, grid_builds, group_display, group_display_switch, render_once,
        close_during_edges, render_hold, group_display_scans, group_display_error,
    )
}


if __name__ == "__main__":
    from cloudet.ui.errors import add_listener

    # An exception the window caught (_guard, workers) fails the scenario, as
    # tests/conftest.py does for the in-process tests.
    caught: list[str] = []
    add_listener(lambda where, exc: caught.append(f"{where}: {type(exc).__name__}: {exc}"))
    with tempfile.TemporaryDirectory() as d:
        SCENARIOS[sys.argv[1]](Path(d).resolve())
    if caught:
        sys.exit("the window caught an exception: " + "; ".join(caught))
    print("ok")
