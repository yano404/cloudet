"""End-to-end scenarios on the real CloudetAppWindow (run by test_app_window_e2e.py).

Each scenario builds the full window (VTK view included), drives it through
the same methods the buttons and the tree call, and asserts on the model and
on disk. Run one directly: ``python tests/app_scenarios.py single_scan``.
The window is never shown: run with ``QT_QPA_PLATFORM=offscreen`` (VTK draws off
screen, cloudet.ui.qt_helpers.make_vtk_view). A scenario is any public function
of ``tmp`` below.
"""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # run directly too: never a window on the screen

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from cloudet.core.plyio import write_ply_xyz
from cloudet.registration import Scan, ScanSet
from support import load_phase_docs
from cloudet.registration.scans import save_scans

from PySide6.QtWidgets import QDialog  # noqa: E402

APP = QApplication.instance() or QApplication([])


def _window(project: Path, cloud: Path | None = None):
    from cloudet.ui.main_window import CloudetAppWindow

    win = CloudetAppWindow(str(project), cloud_path=None if cloud is None else str(cloud))
    errors: list[str] = []
    status = win.status

    def record(msg):
        if str(msg).startswith("error"):
            errors.append(str(msg))
        status(msg)

    win.status = record
    win.errors = errors
    win.groups_panel.autofit_cb.setChecked(True)
    return win


def _floor_and_wall(rng, n=40000):
    floor = np.c_[rng.uniform(0, 200, (n, 2)), rng.normal(0, 0.02, n)]
    wall = np.c_[rng.uniform(0, 200, n), rng.normal(300, 0.02, n), rng.uniform(10, 210, n)]
    return np.vstack([floor, wall])


def _sticker_edge(rng, cx, cy, z, n=1500):
    """A sticker's edge as the scanner sees it: a dense ring (Φ 20.32) on the face z."""
    th = rng.uniform(0, 2 * np.pi, n)
    return np.c_[cx + 10.16 * np.cos(th), cy + 10.16 * np.sin(th), z + rng.normal(0, 0.015, n)]


def _single_project(tmp: Path, pts: np.ndarray) -> tuple[Path, Path]:
    """A project of one scan (every project is a multi-scan project: one scan skips Mark and Register)."""
    ply = tmp / "scan.ply"
    write_ply_xyz(ply, pts)
    proj = tmp / "proj"
    proj.mkdir()
    save_scans(proj, ScanSet([Scan(ONE, str(ply), fixed=True)]))
    return proj, ply


ONE = "scan"  # the scan of _single_project


def _groups_dir(proj: Path) -> Path:
    """Where a project of one scan keeps the open scan's groups (Mark: the Register phase)."""
    from cloudet.project.layout import scan_dir

    return scan_dir(proj, ONE) / "groups"


def _multi_project(tmp: Path, rng) -> Path:
    root = tmp / "proj"
    (root / "ply").mkdir(parents=True)
    for sid in ("scan_a", "scan_b"):
        write_ply_xyz(root / "ply" / f"{sid}.ply", _floor_and_wall(rng, 30000))
    save_scans(root, ScanSet([Scan("scan_a", "ply/scan_a.ply", fixed=True), Scan("scan_b", "ply/scan_b.ply")]))
    return root


def _open_scan_cloud(win) -> None:
    """Read the open scan's cloud as the user does: the scan chosen in the Browser (its PLY read)."""
    sid = win.open_scan
    assert sid is not None, "no scan open"
    win.scans_panel.ms_choose(sid)
    assert len(win.full_points), "the scan's cloud was not read"


def _zoom_note(rp) -> str:
    """The zoomed view's lower-left note, as drawn (the counts, the height grid's spacing)."""
    actor = rp.zoom.actors.get("counts")
    return "" if actor is None else actor.GetText(0)  # vtkCornerAnnotation: 0 is lower left


def _rows(win):
    return list(win.groups_panel._iter_group_tree_items())


def single_scan(tmp: Path) -> None:
    """Pick, tree select / rename / hide, merge, fit, save, delete, save."""
    proj, ply = _single_project(tmp, _floor_and_wall(np.random.default_rng(0)))
    win = _window(proj, ply)
    _open_scan_cloud(win)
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
    assert (_groups_dir(proj) / "group_000.json").is_file()

    win.groups_panel._delete_groups([win.groups[0]["id"]])
    win.groups_panel._save_all()
    assert not list(_groups_dir(proj).iterdir())
    assert not win.errors, win.errors


def multi_scan(tmp: Path) -> None:
    """Switch with unsaved edits, Save All, phases, delete-all, discard, reopen."""
    root = _multi_project(tmp, np.random.default_rng(1))
    win = _window(root)
    # the scan shown as open is open, with its cloud (drawn in the 3D view)
    assert win.open_scan == "scan_a" and len(win.full_points) > 0, len(win.full_points)
    assert win._n_displayed > 0 and "scan_a  (open)" in win.tree.topLevelItem(0).text(0)
    win.scans_panel.ms_choose("scan_a")
    win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0]))
    win.groups_panel._handle_pick(np.array([100.0, 300.0, 100.0]))
    win.model.select(0, "plane", 0)
    win.scans_panel.ms_choose("scan_b")
    win.groups_panel._handle_pick(np.array([50.0, 50.0, 0.0]))
    assert win.model.dirty_sids() == ["scan_a", "scan_b"]
    scan_rows = {
        win.tree.topLevelItem(i).data(0, Qt.UserRole)[1]: win.tree.topLevelItem(i)
        for i in range(win.tree.topLevelItemCount())
    }
    assert scan_rows["scan_a"].childCount() == 2  # closed scan shows its unsaved groups

    win.scans_panel.ms_choose("scan_a")
    assert [g["name"] for g in win.groups] == ["G0", "G1"]
    assert (win.active_group_id, win._tree_focus, win._active_plane_index) == (0, "plane", 0)

    win.groups_panel._save_all()  # writes scan_b too, without switching to it
    assert win.model.dirty_sids() == [] and win.open_scan == "scan_a"
    assert len(load_phase_docs(root, "scan_a", "register")) == 2
    assert len(load_phase_docs(root, "scan_b", "register")) == 1

    n_points = len(win.full_points)
    win.scans_panel.ms_set_phase("measure")
    assert win.project_dir.parent.name == "measure" and win.groups == ()
    assert len(win.full_points) == n_points  # same scan: cloud kept
    win.groups_panel._handle_pick(np.array([120.0, 120.0, 0.0]))
    win.model.save()
    win.scans_panel.ms_set_phase("register")
    assert len(win.groups) == 2 and len(load_phase_docs(root, "scan_a", "measure")) == 1

    win.groups_panel._delete_groups([g["id"] for g in win.groups])
    win.scans_panel.ms_choose("scan_b")
    win.scans_panel.ms_choose("scan_a")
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
    edges = []
    for cx, cy in ((-25, -20), (25, 18)):
        inside = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) < 10.16
        z[inside] += 0.31
        keep &= ~inside | (rng.random(n) < 0.3)
        edges.append(_sticker_edge(rng, cx, cy, 0.0))
    proj, ply = _single_project(tmp, np.vstack([np.c_[xy[keep], z[keep]], *edges]))
    win = _window(proj, ply)
    _open_scan_cloud(win)
    win.groups_panel._handle_pick(np.array([0.0, 0.0, 0.0]))
    gid = win.groups[0]["id"]
    win.model.select(gid, "plane", 0)
    assert win.aux(win.uv_panel.active_plane_entry()).get("uv") is not None

    win.feature_panel._detect_features()
    assert len(win.feature_panel._feat_candidates) == 2
    win.feature_panel._accept_feature_candidates(list(win.feature_panel._feat_candidates))
    assert [c["name"] for c in win.groups[0]["fit"]["circles"]] == ["S001", "S002"]
    assert win._tree_focus == "circle"
    if not win.scans_panel.ms_is_measure():  # Register draws the scan's sticker rings and their names
        win.guard(win.scans_panel._ms_draw_overlays, busy=False)
        drawn = {str(n) for n in win.plotter.actors}
        assert f"ms_overlay_cir_{win.open_scan}" in drawn, sorted(n for n in drawn if n.startswith("ms_"))

    win.model.select(gid, "plane", 0)
    win.uv_panel._apply_uv_rect(-50, 0, -50, 0)
    win.uv_panel._refit_uv_selection()
    assert [p["plane_index"] for p in win.groups[0]["fit"]["planes"]] == [0, 1]
    assert (win._tree_focus, win._active_plane_index) == ("plane", 1)

    win.model.select(gid, "plane", 0)
    win.uv_panel._apply_uv_rect(-37, -13, -32, -8)
    asked = []
    win.feature_panel._ask_replace_marker = lambda text: asked.append(text) or True
    win.uv_panel._fit_circle_uv_selection()  # S002 again, by hand: the same sticker, replaced
    assert len(asked) == 1 and len(win.groups[0]["fit"]["circles"]) == 2
    rim = win.groups[0]["fit"]["circles"][-1]
    assert rim["name"] == "S002" and "uv_selection" in rim["reasons"], (
        [(c["name"], c["reasons"], c["circle_index"]) for c in win.groups[0]["fit"]["circles"]])
    assert [c["circle_index"] for c in win.groups[0]["fit"]["circles"]] == [0, 1]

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
    assert [c["circle_index"] for c in win.groups[0]["fit"]["circles"]] == [1]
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
    _open_scan_cloud(win)
    win.groups_panel.fit_kind_cb.setCurrentIndex(win.groups_panel.fit_kind_cb.findData("cylinder"))
    win.groups_panel._cyl_seed_points = [np.array([radius, 0, 150.0]), np.array([0, radius, 150.0])]
    win.groups_panel._pick_layers = [{"seed": np.array([-radius, 0, 150.0]), "depth_mm": 100.0, "n_points": 100}]
    win.groups_panel._pick_layer_i = 0
    import cloudet.ui.groups_panel as gp_mod

    with _threads_of(gp_mod, "pick_cylinder_region_from_cylinder", "robust_fit_cylinder") as seen:
        win.groups_panel._handle_cylinder_3pt_pick(wall_t0=None, replace_last=False)
    assert seen == {"pick_cylinder_region_from_cylinder": [False], "robust_fit_cylinder": [False]}  # off the UI thread
    g = win.groups[-1]
    assert abs(g["fit"]["cylinders"][0]["diameter_mm"] - 2 * radius) < 0.1
    assert win._tree_focus == "cylinder" and "_fit_cylinder_init" not in g
    win.groups_panel._fit_active()
    win.groups_panel._save_all()
    assert not win.model.is_dirty() and not win.errors, win.errors
    n_groups = len(win.groups)
    # the cylinder grown from one seed (reached by stepping the depth with no 3-point seeds)
    win.groups_panel._pick_layers = [{"seed": np.array([radius, 0, 150.0]), "depth_mm": 0.0, "n_points": 1}]
    win.groups_panel._pick_layer_i, win.groups_panel._pick_raw_hit = 0, None
    with _threads_of(gp_mod, "pick_cylinder_region") as seen:
        win.groups_panel._extract_at_current_layer(replace=False)
    assert seen["pick_cylinder_region"] == [False] and len(win.groups) == n_groups + 1, (seen, win.errors)
    assert not win.errors, win.errors



def pick_without_autofit(tmp: Path) -> None:
    """With Auto-fit off a pick only makes the group (no fit; the pick written in fit.log) and Fit
    fits it; the same for the 3-point cylinder seed."""
    proj, ply = _single_project(tmp, _floor_and_wall(np.random.default_rng(5)))
    win = _window(proj, ply)
    gp = win.groups_panel
    _open_scan_cloud(win)
    gp.autofit_cb.setChecked(False)
    shown = []
    status = win.status
    win.status = lambda msg: (shown.append(str(msg)), status(msg))
    gp._handle_pick(np.array([100.0, 100.0, 0.0]))
    (g,) = win.groups
    assert not g.get("fit") and "coarse mad" in shown[-1] and "fit.log" in shown[-1], shown[-3:]
    gp._fit_active()
    assert win.groups[0]["fit"]["planes"], win.groups[0].get("fit")
    first = (win.project_dir / "fit.log").read_text(encoding="utf-8").splitlines()[-2]
    assert f"  pick  {g['name']}  " in first and "pick=" in first, first  # the pick alone, then Fit's line
    # the 3-point cylinder seed on a cylinder: the group without a fit, "autofit off" said
    rng = np.random.default_rng(4)
    th, zz = rng.uniform(0, 2 * np.pi, 100000), rng.uniform(0, 300, 100000)
    cyl = np.c_[50.0 * np.cos(th), 50.0 * np.sin(th) + 600.0, zz]
    win._set_cloud(np.vstack([win.full_points, cyl]), path=str(ply))
    gp.fit_kind_cb.setCurrentIndex(gp.fit_kind_cb.findData("cylinder"))
    gp._cyl_seed_points = [np.array([50.0, 600.0, 150.0]), np.array([0.0, 650.0, 150.0])]
    gp._pick_layers = [{"seed": np.array([-50.0, 600.0, 150.0]), "depth_mm": 100.0, "n_points": 100}]
    gp._pick_layer_i = 0
    gp._handle_cylinder_3pt_pick(wall_t0=None, replace_last=False)
    assert len(win.groups) == 2 and not win.groups[-1].get("fit") and shown[-1].endswith("autofit off"), shown[-2:]
    gp._fit_active()
    assert abs(win.groups[-1]["fit"]["cylinders"][0]["diameter_mm"] - 100.0) < 0.5
    assert not win.errors, win.errors

def resources(tmp: Path) -> None:
    """Workspaces, settings apply, overlays kept across edits, stale pick index refused."""
    root = _multi_project(tmp, np.random.default_rng(5))
    win = _window(root)
    win.scans_panel.ms_choose("scan_a")
    win.scans_panel._ms_overlay_ids.add("scan_b")
    win.scans_panel._ms_draw_overlays()
    overlay = win.plotter.actors.get("ms_overlay_scan_b")
    win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0]))
    assert overlay is not None and win.plotter.actors.get("ms_overlay_scan_b") is overlay

    win.model.save_all()
    from cloudet.ui.workspace import WORKSPACES

    shown = {"register": "registration_dock", "measure": "reduction_dock"}
    for ws in WORKSPACES:
        win.workspace_panel._ws_set(ws, confirm=False)
        APP.processEvents()
        if ws in shown:  # the workspace finds its docks on the window by name
            assert getattr(win, shown[ws]).isVisibleTo(win), ws
    win.workspace_panel._ws_set("mark", confirm=False)
    assert win.phase == "register" and len(win.groups) == 1
    from dataclasses import replace

    win.settings.view = replace(win.settings.view, cloud_cache_max_points=1_234_567)  # not in the form
    win.settings.detection = replace(win.settings.detection, final_refit_rounds=7, final_refit_tolerance=0.001)
    win.settings_panel.s_maxoverlay.setValue(10_000)
    win.settings_panel.apply()
    assert win.settings.view.cloud_cache_max_points == 1_234_567  # kept by Apply
    assert (win.settings.detection.final_refit_rounds, win.settings.detection.final_refit_tolerance) == (7, 0.001)
    assert win.settings.view.overlay_max_points == 10_000
    overlay = win.plotter.actors.get("ms_overlay_scan_b")
    assert overlay is not None and overlay.GetMapper().GetInput().GetNumberOfPoints() == 10_000
    win.settings_panel.s_ptsize.setValue(win.settings.view.base_point_size + 2.0)
    win.settings_panel.apply()  # point sizes only: the overlay clouds follow the cloud's size
    assert win.plotter.actors["ms_overlay_scan_b"].GetProperty().GetPointSize() == win.settings.view.base_point_size
    assert win.plotter.actors["base"].GetProperty().GetPointSize() == win.settings.view.base_point_size

    pts_a = win.full_points
    win.scans_panel.ms_choose("scan_b")
    assert not win.attach_to_cloud(pts_a, grid=object())
    assert win.grid is None
    win.groups_panel._ensure_grid()
    assert win.grid is not None
    # A background build for scan_b that reports after switching to scan_a is
    # refused by the cloud itself, not only by the worker token.
    pts_b = win.full_points
    win.scans_panel.ms_choose("scan_a")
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
        win.scans_panel.ms_choose(sid)
        APP.processEvents()  # the deferred schedule_grid_build runs
    deadline = time.monotonic() + 120
    while gp._grid_jobs.running is not None and time.monotonic() < deadline:
        win.pump()
        time.sleep(0.02)
    assert gp._grid_jobs.running is None
    assert 1 <= len(starts) <= 2, starts  # the first build, then only the latest wanted one
    assert win.open_scan == "scan_b" and win.grid is not None
    assert gp._ensure_grid() is win.grid
    assert not win.errors, win.errors


def reduction_per_scan(tmp: Path) -> None:
    """The project's one reduction (Measure, D59): steps stay when another scan is opened; saving writes
    reduction/recipe.json and clears "unsaved"; a recipe.json that cannot be read is kept, not overwritten."""
    root = _multi_project(tmp, np.random.default_rng(6))
    win = _window(root)
    win.scans_panel.ms_choose("scan_a")
    win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0]))
    key = f"plane:{win.groups[0]['id']}:0"
    idx = win.reduction_panel.rd_bind_combo.findData(key)
    assert idx >= 0, [win.reduction_panel.rd_bind_combo.itemData(i) for i in range(win.reduction_panel.rd_bind_combo.count())]
    win.reduction_panel.rd_bind_combo.setCurrentIndex(idx)
    win.reduction_panel._reduction_bind_active()
    ids = list(win.reduction.ids())
    unsaved = win.reduction_panel.reduction_unsaved()
    assert ids and [k[0] for k, _s, _f in unsaved] == ["project"] and Path(unsaved[0][2]) == root / "reduction"

    win.scans_panel.ms_choose("scan_b")
    assert list(win.reduction.ids()) == ids  # the project's reduction: another scan opened changes nothing
    # scan_b's own fit cannot join scan_a's (each in its own frame; review 3, D78): refused, nothing added
    win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0]))
    rp_b = win.reduction_panel
    rp_b.rd_bind_combo.setCurrentIndex(rp_b.rd_bind_combo.findData(f"plane:{win.groups[-1]['id']}:0"))
    said = []
    status = win.status
    win.status = lambda m, *a, **k: (said.append(str(m)), status(m, *a, **k))
    win.guard(rp_b._reduction_bind_active)
    win.status = status
    assert list(win.reduction.ids()) == ids and any("scan_a" in m and "own frame" in m for m in said), said
    assert win.reduction.to_recipe()["faces"][ids[0]]["frame_scan"] == "scan_a"
    win.errors.clear()
    win.model.discard("scan_b")

    win.reduction_panel.reduction_save_unsaved()
    assert (root / "reduction" / "recipe.json").is_file() and not (root / "scans" / "scan_a" / "recipe.json").exists()
    assert win.reduction_panel.reduction_unsaved() == []

    # a recipe.json that cannot be read is skipped when the project opens and kept (not overwritten) on save
    import json

    broken = root / "reduction" / "recipe.json"
    broken.write_text("{ not json", encoding="utf-8")
    win = _window(root)
    win.scans_panel.ms_choose("scan_b")
    win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0]))
    rp = win.reduction_panel
    rp.rd_bind_combo.setCurrentIndex(rp.rd_bind_combo.findData(f"plane:{win.groups[-1]['id']}:0"))
    rp._reduction_bind_active()
    rp.reduction_save_unsaved()
    (kept,) = broken.parent.glob("recipe.unreadable-*.json")
    assert kept.read_text(encoding="utf-8") == "{ not json" and json.loads(broken.read_text(encoding="utf-8"))
    assert not win.errors, win.errors


def _choose(combo, data) -> None:
    """Choose the item of ``combo`` whose data is ``data`` (as the user does: the combo's signal runs)."""
    i = combo.findData(data)
    assert i >= 0, (data, [combo.itemData(k) for k in range(combo.count())])
    combo.setCurrentIndex(i)


def _select_rows(tree, ids) -> None:
    tree.clearSelection()
    for i in range(tree.topLevelItemCount()):
        item = tree.topLevelItem(i)
        if item.data(0, Qt.UserRole) in ids:
            item.setSelected(True)


def reduce_panel_actions(tmp: Path) -> None:
    """The per-scan Reduce panel driven through its controls: import two fitted planes, offset one,
    intersect them into an axis, measure an angle, size and hide an overlay, delete, save, load and
    export. Checked on the session, the 3D view's actors and the files written."""
    from PySide6.QtWidgets import QFileDialog

    import cloudet.ui.reduction_panel as rp_mod

    root = _multi_project(tmp, np.random.default_rng(6))
    win = _window(root)
    win.show()
    win.scans_panel.ms_choose("scan_a")
    win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0]))    # the floor
    win.groups_panel._handle_pick(np.array([100.0, 300.0, 100.0]))  # the wall
    floor_g, wall_g = win.groups
    rp, ses = win.reduction_panel, lambda: win.reduction
    mp = win.measure_panel

    # import both planes
    _choose(rp.rd_op_combo, "bind")
    for g in (floor_g, wall_g):
        _choose(rp.rd_bind_combo, f"plane:{g['id']}:0")
        rp.rd_apply_btn.click()
    floor, wall = (f"{g['name']}_p0" for g in (floor_g, wall_g))
    assert list(ses().ids()) == [floor, wall], list(ses().ids())
    assert ses().record_of(floor)["provenance"] == "scanned"
    actors = win.plotter.actors
    assert {f"rd_{floor}", f"rd_{wall}", "rd_labels-labels"} <= set(actors), sorted(map(str, actors))

    assert not win.errors, ('import', win.errors)

    # offset the floor by 50 mm: the preview shows before Apply
    _choose(rp.rd_op_combo, "offset")
    _choose(rp.rd_offset_plane, floor)
    rp.rd_offset_slider.setValue(300)  # the ±500 mm slider: 0.1 mm a tick
    assert rp.rd_offset_spin.value() == 30.0 and "rd_preview_offset" in win.plotter.actors
    rp.rd_offset_spin.setValue(50.0)
    assert rp.rd_offset_slider.value() == 500
    rp.rd_apply_btn.click()
    off = next(e for e in ses().ids() if e not in (floor, wall))
    assert abs(ses().plane(off).signed_distances(np.array([[0.0, 0.0, 50.0]]))[0]) < 0.1
    assert "rd_preview_offset" not in win.plotter.actors and f"rd_{off}" in win.plotter.actors

    assert not win.errors, ('offset', win.errors)

    # the wall and the offset plane meet in an axis along x at y = 300, z = 50
    _choose(rp.rd_op_combo, "intersect_planes")
    _choose(rp.rd_p2_a, wall)
    _choose(rp.rd_p2_b, off)
    rp.rd_id_edit.setText("axis")
    rp.rd_apply_btn.click()
    line = ses().line("axis")
    assert abs(abs(line.direction[0]) - 1.0) < 1e-3 and f"rd_axis" in win.plotter.actors
    # selected in the list: drawn highlighted (the axis' end caps, the floor's ring of edges)
    _select_rows(win.rd_tree, {"axis"})
    assert {"rd_axis_cap0", "rd_axis_cap1"} <= set(map(str, win.plotter.actors))
    _select_rows(win.rd_tree, set())
    assert "rd_axis_cap0" not in win.plotter.actors
    # a point: the floor's normal through its anchor meets the offset plane (50 mm up)
    _choose(rp.rd_op_combo, "intersect_normal_plane")
    _choose(rp.rd_np_src, floor)
    _choose(rp.rd_np_dst, off)
    rp.rd_id_edit.setText("top")
    rp.rd_apply_btn.click()
    assert abs(ses().point("top")[2] - 50.0) < 0.1 and "rd_top" in win.plotter.actors
    # the FRAME from the axis and the point: its triad is drawn
    _choose(win.rd_frame_axis, "axis")
    _choose(win.rd_frame_origin, "top")
    win.rd_frame_align_btn.click()
    assert {"rd_aligned_x", "rd_aligned_x_tip", "rd_aligned_origin"} <= set(map(str, win.plotter.actors)), \
        sorted(str(n) for n in win.plotter.actors if str(n).startswith("rd_aligned"))

    assert not win.errors, ('axis', win.errors)

    # measure the angle between the floor and the wall; add it; delete it
    _choose(mp.rd_measure_op, "angle_planes")
    _choose(mp.rd_measure_a, floor)
    _choose(mp.rd_measure_b, wall)
    assert "90.0" in mp.rd_measure_live.text() and mp.rd_measure_add_btn.isEnabled()
    mp.rd_measure_add_btn.click()
    (m,) = ses().measures
    assert win.rd_measure_tree.topLevelItemCount() == 1
    assert abs(float(ses().evaluate_measure(m)["value"]) - 90.0) < 0.05
    _select_rows(win.rd_measure_tree, {m["id"]})
    mp.rd_measure_del_btn.click()
    assert not ses().measures and win.rd_measure_tree.topLevelItemCount() == 0
    # a distance: its segment is drawn (the one being chosen in green, then the kept one)
    _choose(mp.rd_measure_op, "distance_point_plane")
    _choose(mp.rd_measure_a, "top")
    _choose(mp.rd_measure_b, floor)
    assert "50.0" in mp.rd_measure_live.text() and "rd_meas_live" in win.plotter.actors
    mp.rd_measure_add_btn.click()
    (m,) = ses().measures
    assert f"rd_meas_{m['id']}" in win.plotter.actors

    assert not win.errors, ('measure', win.errors)

    # size the floor's overlay alone; hide the wall's
    _select_rows(win.rd_tree, {floor})
    rp.rd_patch_spin.setValue(500.0)
    assert ses().overlay_mm(floor) == 500.0 and ses().overlay_mm(wall) != 500.0
    _select_rows(win.rd_tree, set())
    for i in range(win.rd_tree.topLevelItemCount()):
        item = win.rd_tree.topLevelItem(i)
        if item.data(0, Qt.UserRole) == wall:
            item.setCheckState(0, Qt.Unchecked)
    assert ses().visible[wall] is False
    assert not any(win.plotter.actors[f"rd_{wall}{s}"].GetVisibility() for s in ("", "_e", "_n"))  # face, edges, normal

    assert not win.errors, ('size', win.errors)

    # delete the offset plane: the axis built from it goes too
    _select_rows(win.rd_tree, {off})
    rp.rd_delete_btn.click()
    assert list(ses().ids()) == [floor, wall]
    assert f"rd_{off}" not in win.plotter.actors and "rd_axis" not in win.plotter.actors

    assert not win.errors, ('delete', win.errors)

    # save, clear, load: the session comes back
    win.guard(rp.reduction_save_unsaved)
    assert (root / "reduction" / "recipe.json").is_file() and rp.reduction_unsaved() == []
    rp_mod.QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (str(root / "reduction" / "recipe.json"), ""))
    win.guard(rp._reduction_clear)
    assert not ses().ids()
    win.guard(rp._reduction_load_recipe)
    assert list(ses().ids()) == [floor, wall]

    assert not win.errors, ('load', win.errors)

    # export geometry (and its recipe beside it)
    rp_mod.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (str(tmp / "geometry.json"), ""))
    win.guard(rp._reduction_export_geometry)
    import json

    geo = json.loads((tmp / "geometry.json").read_text())
    assert set(geo["planes"]) == {floor, wall}, geo.keys()
    assert (tmp / "geometry_recipe.json").is_file()
    assert QFileDialog is not None and not win.errors, win.errors


def marker_overlays(tmp: Path) -> None:
    """Register draws the open scan's markers (cone crosses and points, their names) and those of a scan
    shown with it; Names off drops the names; Measure draws none."""
    from cloudet.registration import MarkerSet, Observation, save_markers

    root = _multi_project(tmp, np.random.default_rng(3))
    save_markers(root, MarkerSet([Observation("scan_a", "T1", (10.0, 10.0, 0.0)),
                                  Observation("scan_a", "T2", (150.0, 10.0, 0.0)),
                                  Observation("scan_b", "T1", (12.0, 10.0, 0.0))]))
    win = _window(root)
    sp = win.scans_panel
    sp.ms_choose("scan_a")
    APP.processEvents()

    def names():
        return {str(n) for n in win.plotter.actors if str(n).startswith("ms_overlay_")}

    mine = {"ms_overlay_cone_scan_a", "ms_overlay_cone_pt_scan_a"}
    assert mine <= names() and any(n.startswith("ms_overlay_lbl_scan_a") for n in names()), sorted(names())
    assert not any("scan_b" in n for n in names())
    sp._ms_overlay_ids.add("scan_b")  # shown with the open scan: its cloud and its markers
    win.guard(sp._ms_draw_overlays, busy=False)
    assert {"ms_overlay_scan_b", "ms_overlay_cone_pt_scan_b"} <= names(), sorted(names())
    sp.sc_names_cb.setChecked(False)
    assert not any(n.startswith("ms_overlay_lbl_") for n in names()), sorted(names())
    sp.ms_set_phase("measure")
    APP.processEvents()
    assert not any(n.startswith("ms_overlay_cone") for n in names()), sorted(names())
    assert not win.errors, win.errors

def active_plane_box(tmp: Path) -> None:
    """The active fitted plane is outlined in the 3D view (its u–v box), and follows the active group."""
    win = _window(_multi_project(tmp, np.random.default_rng(5)))
    win.scans_panel.ms_choose("scan_a")
    win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0]))
    win.groups_panel._handle_pick(np.array([100.0, 300.0, 100.0]))
    APP.processEvents()
    actors = win.plotter.actors
    assert "active_plane_bbox" in actors, sorted(map(str, actors))
    first = np.asarray(actors["active_plane_bbox"].GetMapper().GetInput().GetPoints().GetData()).copy()
    win.model.set_active(0)
    APP.processEvents()
    second = np.asarray(win.plotter.actors["active_plane_bbox"].GetMapper().GetInput().GetPoints().GetData())
    assert not np.allclose(first, second)  # the floor's box, not the wall's
    assert np.ptp(second[:, 2]) < 5.0 and np.ptp(second[:, 0]) > 50.0  # flat, wide: the floor
    assert not win.errors, win.errors


def display_follows_settings(tmp: Path) -> None:
    """A scan kept in RAM while the display settings change is shown with the new settings
    when it is opened again (its display points were made with the old ones)."""
    from cloudet.core.neighbors import display_xyz

    win = _window(_multi_project(tmp, np.random.default_rng(6)))
    gp = win.groups_panel
    win.scans_panel.ms_choose("scan_a")
    n_old = len(win.base_display_xyz)
    win.scans_panel.ms_choose("scan_b")  # scan_a's cloud and display points stay in RAM
    win.settings_panel.s_voxel.setValue(win.settings_panel.s_voxel.value() + 2.0)
    win.settings_panel.apply()
    win.scans_panel.ms_choose("scan_a")
    APP.processEvents()
    v = win.settings.view
    want = len(display_xyz(win.full_points, float(v.display_voxel_size_mm), int(v.display_max_points),
                           backend=v.display_downsample_backend))
    assert want != n_old
    base = win.plotter.actors["base"].GetMapper().GetInput().GetNumberOfPoints()
    assert len(win.base_display_xyz) == want and base == want, (n_old, len(win.base_display_xyz), base, want)
    assert not win.errors, win.errors


def cloud_that_does_not_fit(tmp: Path) -> None:
    """A cloud the open scan's groups do not fit (fewer points than their indices) is never put in
    place: from the PLY or from RAM, the window keeps no cloud and draws no group."""
    from cloudet.ui.errors import UserError

    root = _multi_project(tmp, np.random.default_rng(1))
    win = _window(root)
    win.scans_panel.ms_choose("scan_a")
    win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0]))
    win.model.save_all()
    small = win.full_points[:1000].copy()
    a_points = win.full_points
    try:  # the cloud's owner refuses it before putting it in place: nothing changes
        win._set_cloud(small, path="x.ply")
    except UserError as e:
        assert "mismatch" in str(e) or "indices exceed" in str(e)
    else:
        raise AssertionError("a cloud the groups do not fit was put in place")
    assert win.full_points is a_points
    win.scans_panel.ms_choose("scan_b")
    b_points = win.full_points
    shown = []
    status = win.status
    win.status = lambda msg: (shown.append(str(msg)), status(msg))
    take = win.scans_panel._ms_cloud_cache_take  # from RAM: a cached slot with too few points
    win.scans_panel._ms_cloud_cache_take = lambda sid, cloud=None: (
        {"points": small, "path": str(root / "ply" / "scan_a.ply")} if sid == "scan_a" else take(sid, cloud))
    win.guard(lambda: win.scans_panel.ms_choose("scan_a"))  # as the scan list does
    APP.processEvents()
    win.scans_panel._ms_cloud_cache_take = take
    assert win.full_points is not small and len(win.full_points) != 1000
    assert not [n for n in win.plotter.actors if str(n).startswith("group_")
                and win.plotter.actors[n].GetMapper().GetInput().GetNumberOfPoints() and len(win.full_points) == 0]
    assert any("mismatch" in m or "indices exceed" in m for m in shown), shown[-5:]
    del b_points
    write_ply_xyz(root / "ply" / "scan_a.ply", small)  # the PLY replaced by a smaller one
    fresh = _window(root)
    shown = []
    fresh.status = lambda msg: shown.append(str(msg))
    fresh.guard(lambda: fresh.scans_panel.ms_choose("scan_a"))
    APP.processEvents()
    assert len(fresh.full_points) == 0, len(fresh.full_points)
    assert not [n for n in fresh.plotter.actors if str(n).startswith("group_")]
    assert any("mismatch" in m or "indices exceed" in m for m in shown), shown[-5:]


def groups_that_do_not_fit_the_open_cloud(tmp: Path) -> None:
    """Opening a project while another project's cloud is loaded never puts its groups under that cloud:
    every project is a multi-scan project (D57), so its scan opens with its own cloud and its groups fit
    it; nothing is drawn or saved with the wrong points."""
    (tmp / "b").mkdir()
    (tmp / "a").mkdir()
    proj_b, ply_b = _single_project(tmp / "b", _floor_and_wall(np.random.default_rng(0)))
    win = _window(proj_b, ply_b)
    _open_scan_cloud(win)
    win.groups_panel._handle_pick(np.array([100.0, 300.0, 100.0]))  # the wall: indices up to 79999
    win.groups_panel._save_all()
    proj_a, ply_a = _single_project(tmp / "a", _floor_and_wall(np.random.default_rng(1), n=10000))
    win.groups_panel._set_project_dir(proj_a)
    win._set_cloud_source(str(ply_a))
    _open_scan_cloud(win)
    assert len(win.full_points) == 20000
    shown = []
    status = win.status
    win.status = lambda msg: (shown.append(str(msg)), status(msg))
    win.groups_panel._set_project_dir(proj_b)  # B again, A's cloud loaded: B's scan opens with B's cloud
    APP.processEvents()
    assert len(win.groups) == 1 and len(win.full_points) == 80000, (len(win.groups), len(win.full_points))
    assert int(np.max(win.groups[0]["indices"])) < len(win.full_points)  # its indices are into its own cloud
    assert not any("cloud unloaded" in m for m in shown), shown[-5:]


def _view_dump(win) -> dict:
    """What the 3D view shows: each actor's points (rounded), colour, point size, line width, visibility."""
    from vtkmodules.util.numpy_support import vtk_to_numpy

    out = {}
    for name, actor in win.plotter.actors.items():
        name = str(name)
        if name.startswith(("vtkActor2D", "Actor", "_point_picking")):
            continue
        rec = []
        mapper = actor.GetMapper() if hasattr(actor, "GetMapper") else None
        data = mapper.GetInput() if mapper is not None else None
        if data is not None and data.GetNumberOfPoints():
            rec.append(np.round(vtk_to_numpy(data.GetPoints().GetData()).astype(np.float64), 6).tobytes())
        if hasattr(actor, "GetProperty"):
            prop = actor.GetProperty()
            rec += [tuple(round(c, 4) for c in prop.GetColor()), round(prop.GetPointSize(), 3),
                    round(prop.GetLineWidth(), 3), round(prop.GetOpacity(), 3)]
        rec.append(bool(actor.GetVisibility()) if hasattr(actor, "GetVisibility") else None)
        out[name] = tuple(rec)
    return out


def view_follows_inputs(tmp: Path) -> None:
    """After every change of what the 3D view shows (cloud, scan, frame, display settings, solo,
    selection, overlays), the view equals one drawn from scratch: no redraw is missed. A change
    that changes nothing drawn renders nothing."""
    from cloudet.reduction.frame import RigidFrame

    win = _window(_multi_project(tmp, np.random.default_rng(1)))
    win.show()
    gp, rp, sp = win.groups_panel, win.render_panel, win.scans_panel
    renders = []
    real = win._render_now
    win._render_now = lambda *a, **k: (renders.append(1), real(*a, **k))[1]
    said = []
    status = win.status
    win.status = lambda msg: (said.append(str(msg)), status(msg))

    def check(what):
        for _ in range(3):
            APP.processEvents()
        shown = _view_dump(win)
        rp._base_key, rp._box_key, rp._group_actor_state = None, None, {}  # forget what is drawn
        sp._ms_overlay_drawn = None
        win.view_inputs_changed()
        for _ in range(3):
            APP.processEvents()
        again = _view_dump(win)
        assert shown == again, (what, sorted(set(shown) ^ set(again)) or
                                [k for k in shown if shown[k] != again.get(k)])

    def renders_of(fn):
        n = len(renders)
        fn()
        for _ in range(3):
            APP.processEvents()
        return len(renders) - n

    win.scans_panel.ms_choose("scan_a")
    check("open")
    gp._handle_pick(np.array([100.0, 100.0, 0.0]))
    gp._handle_pick(np.array([100.0, 300.0, 100.0]))
    check("picks")
    win.model.set_active(0)
    check("select")
    win.solo_cb.setChecked(True)
    check("solo on")
    win.solo_cb.setChecked(False)
    check("solo off")
    win.settings_panel.s_ptsize.setValue(win.settings_panel.s_ptsize.value() + 1.0)
    win.settings_panel.s_inactive_pt.setValue(win.settings_panel.s_inactive_pt.value() + 1.0)
    win.settings_panel.apply()
    check("point sizes")
    sp._ms_overlay_ids.add("scan_b")
    sp._ms_draw_overlays()
    check("overlay on")
    win.settings_panel.s_ptsize.setValue(win.settings_panel.s_ptsize.value() + 1.0)
    win.settings_panel.apply()
    check("point sizes with an overlay")
    p = win.uv_panel.active_plane_entry()  # the outline follows the u-v basis it is drawn from
    basis = dict(win.aux(p)["uv_basis"])
    basis["lo"] = list(np.asarray(basis["lo"], dtype=np.float64) - 5.0)
    win.aux(p)["uv_basis"] = basis
    win.uv_panel.show_uv_for_selection()
    check("u-v basis")
    win.settings_panel.s_voxel.setValue(win.settings_panel.s_voxel.value() + 1.0)
    win.settings_panel.apply()
    check("display voxel with an overlay")
    win.settings_panel.s_maxoverlay.setValue(5_000)
    win.settings_panel.apply()
    check("overlay max points")
    frame = RigidFrame.align_z([0.0, 0.3, 1.0], [100.0, 100.0, 0.0], axis_id="ax", origin_id="o")
    win.frame_panel.set_view_frame(frame)
    check("frame on")
    from dataclasses import replace

    assert renders_of(lambda: win.frame_panel.replace_view_frame(replace(frame, axis_id="renamed"))) == 0
    win.frame_panel.set_view_frame(None)
    check("frame off")
    cam = ((300.0, -200.0, 400.0), (100.0, 150.0, 20.0), (0.0, 0.0, 1.0))
    win.plotter.camera_position = cam
    win.scans_panel.ms_choose("scan_b")  # its PLY read: the camera is kept, the counts are the drawn ones
    check("switch")
    def camera():
        c = win.plotter.camera_position
        return np.array([c.position, c.focal_point, c.viewup], dtype=np.float64)

    assert np.allclose(camera(), np.asarray(cam)), camera()
    loaded = [m for m in said if m.startswith("loaded ")]
    assert loaded and f"displaying {win._n_displayed:,}" in loaded[-1], loaded[-1:]
    win.scans_panel.ms_choose("scan_a")
    check("back (from RAM)")
    assert np.allclose(camera(), np.asarray(cam)), camera()
    win.model.delete_groups([1])
    check("delete")
    assert renders_of(win.view_inputs_changed) == 0  # nothing changed: nothing drawn
    assert renders_of(lambda: win.attach_to_cloud(win.full_points, grid=None)) == 0  # the index draws nothing
    assert not win.errors, win.errors


def old_cloud_freed_during_switch(tmp: Path) -> None:
    """A cloud too large for the RAM cache is freed before the next scan's PLY is read: what is
    drawn does not keep it (the peak is one cloud, not two)."""
    import gc
    import weakref
    from dataclasses import replace

    import cloudet.ui.groups_panel as gp_mod

    win = _window(_multi_project(tmp, np.random.default_rng(1)))
    win.settings.view = replace(win.settings.view, cloud_cache_max_points=1)  # nothing fits in RAM
    win.scans_panel.ms_choose("scan_a")
    import time

    deadline = time.monotonic() + 30  # its pick index is built in the background: wait for it
    while win.grid is None and time.monotonic() < deadline:
        APP.processEvents()
        time.sleep(0.02)
    assert win.grid is not None
    old = weakref.ref(win.full_points)
    alive = []
    real = gp_mod.read_ply_xyz

    def read(path):
        gc.collect()
        alive.append(old() is not None)
        return real(path)

    gp_mod.read_ply_xyz = read
    try:
        win.scans_panel.ms_choose("scan_b")
    finally:
        gp_mod.read_ply_xyz = real
    assert alive == [False], alive
    assert not win.errors, win.errors


@contextlib.contextmanager
def _threads_of(module, *names):
    """Record, per function of ``module`` named, whether each call ran on the UI (main) thread."""
    import threading

    seen: dict[str, list[bool]] = {n: [] for n in names}
    real = {n: getattr(module, n) for n in names}

    def recorder(n):
        def call(*a, **k):
            seen[n].append(threading.current_thread() is threading.main_thread())
            return real[n](*a, **k)
        return call

    for n in names:
        setattr(module, n, recorder(n))
    try:
        yield seen
    finally:
        for n in names:
            setattr(module, n, real[n])


def fit_keeps_the_window_painted(tmp: Path) -> None:
    """A slow fit runs off the UI thread: the window keeps repainting (input dropped meanwhile, as in
    any pump) and the result is the same as computed on the UI thread."""
    import threading
    import time

    import cloudet.ui.groups_panel as gp_mod

    win = _window(_multi_project(tmp, np.random.default_rng(1)))
    win.scans_panel.ms_choose("scan_a")
    win.groups_panel.autofit_cb.setChecked(False)
    real_pick, pick_threads = gp_mod.pick_plane_region, []
    gp_mod.pick_plane_region = lambda *a, **k: (
        pick_threads.append(threading.current_thread() is threading.main_thread()), real_pick(*a, **k))[1]
    try:
        win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0]))
    finally:
        gp_mod.pick_plane_region = real_pick
    assert pick_threads == [False]  # the face is extracted off the UI thread too
    assert win.groups[0]["fit"] is None and len(win.groups[0]["indices"]) > 1000
    real = gp_mod.extract_main_plane
    threads, pumps = [], []

    def slow(*a, **k):
        threads.append(threading.current_thread() is threading.main_thread())
        time.sleep(0.6)
        return real(*a, **k)

    pump = win.pump
    win.pump = lambda: (pumps.append(1), pump())[1]
    gp_mod.extract_main_plane = slow
    try:
        win.groups_panel._fit_active()
    finally:
        gp_mod.extract_main_plane = real
        win.pump = pump
    assert threads == [False]  # computed off the UI thread
    assert len(pumps) >= 10, len(pumps)  # the window was painted while it ran
    fitted = win.model.group(0).fit["planes"][0]
    win.groups_panel._fit_active()  # again, unpatched: the same plane
    again = win.model.group(0).fit["planes"][0]
    assert np.allclose(fitted["normal"], again["normal"]) and fitted["d"] == again["d"]
    win.groups_panel.multiplane_cb.setChecked(True)
    with _threads_of(gp_mod, "extract_planes") as seen:
        win.groups_panel._fit_active()
    assert seen["extract_planes"] == [False] and win.model.group(0).fit["planes"]
    win.groups_panel.multiplane_cb.setChecked(False)
    assert win.compute_with_pump(lambda: 7) == 7
    try:  # an error of the computation reaches the caller on the UI thread
        win.compute_with_pump(lambda: 1 / 0)
    except ZeroDivisionError:
        pass
    else:
        raise AssertionError("the computation's error was lost")
    assert not win.errors, win.errors


def settings_controls(tmp: Path) -> None:
    """Every settings control marks the settings unsaved (its help is the HELP card's, not a
    tooltip); every Reduction overlay size spin box moves its slider and back."""
    from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QSpinBox

    win = _window(_multi_project(tmp, np.random.default_rng(4)))
    gp = win.groups_panel
    assert win.settings_panel.controls and win.settings_dirty_label.text() == "Saved"
    for w in win.settings_panel.controls:
        assert w.toolTip() == ""  # the help is the HELP card's, not a native tooltip
        win.set_settings_dirty(False)
        if isinstance(w, (QDoubleSpinBox, QSpinBox)):
            w.setValue(w.value() + w.singleStep() if w.value() < w.maximum() else w.value() - w.singleStep())
        elif isinstance(w, QCheckBox):
            w.setChecked(not w.isChecked())
        elif isinstance(w, QComboBox):
            w.setCurrentIndex((w.currentIndex() + 1) % w.count())
        assert win.settings_dirty_label.text() == "Unsaved changes", w.objectName() or type(w).__name__

    rp = win.reduction_panel  # Reduction DISPLAY: each size spin box and its slider move together
    for spin, slider, per_mm in ((rp.rd_patch_spin, rp.rd_patch_slider, 1), (rp.rd_axis_spin, rp.rd_axis_slider, 1),
                                 (rp.rd_axis_diam_spin, rp.rd_axis_diam_slider, 10),
                                 (rp.rd_point_spin, rp.rd_point_slider, 10)):
        spin.setValue(spin.value() + 1.0)
        assert slider.value() == round(spin.value() * per_mm)
        slider.setValue(slider.value() + 2)
        assert abs(spin.value() - slider.value() / per_mm) < 1e-9
    assert not win.errors, win.errors


def unreadable_markers(tmp: Path) -> None:
    """A markers.json that cannot be read (an older version with stickers) opens the project
    anyway: the markers are empty, the reason (cloudet migrate) is said once."""
    import json

    root = _multi_project(tmp, np.random.default_rng(3))
    (root / "registration").mkdir()
    (root / "registration" / "markers.json").write_text(json.dumps({"version": 2, "observations": [
        {"scan": "scan_a", "marker": "T1", "xyz": [1, 2, 3]},
        {"scan": "scan_a", "marker": "S001", "xyz": [1, 2, 3.3], "class": "sticker", "normal": [0, 0, 1],
         "offset_mm": 0.3}]}))
    win = _window(root)
    win.scans_panel.ms_choose("scan_a")
    win.scans_panel._markers_refresh(reload_disk=True)
    APP.processEvents()
    assert win.open_scan == "scan_a"
    assert win.scans_panel._ms_cone_observations("scan_a") == []
    errors = [e for e in win.errors if "markers.json cannot be read" in e]
    assert errors and all("cloudet migrate" in e for e in errors), win.errors
    if win.scans_panel.mk_table is not None:
        assert "cloudet migrate" in win.scans_panel.mk_summary.text()
    win.scans_panel.ms_marker_count("scan_b")  # a query: no read again, no raise
    assert len([e for e in win.errors if "markers.json" in e]) == len(errors)


def unreadable_group(tmp: Path) -> None:
    """A group that cannot be read is reported once and survives saving the scan."""
    import cloudet.ui.edit_state as edit_state

    root = _multi_project(tmp, np.random.default_rng(1))
    win = _window(root)
    win.scans_panel.ms_choose("scan_a")
    for xyz in ([100.0, 100.0, 0.0], [100.0, 300.0, 100.0]):
        win.groups_panel._handle_pick(np.array(xyz))
    win.groups_panel._save_all()
    gdir = root / "scans" / "scan_a" / "groups"
    import json

    (gdir / json.loads((gdir / "group_000.json").read_text(encoding="utf-8"))["indices_file"]).unlink()

    shown = []
    edit_state.QMessageBox.warning = staticmethod(lambda *a: shown.append(a[2]))
    fresh = _window(root)
    fresh.scans_panel.ms_choose("scan_a")
    APP.processEvents()  # the report is shown after the command
    assert [g["id"] for g in fresh.groups] == [1]
    assert len(shown) == 1 and "G0" in shown[0], shown
    fresh.groups_panel._delete_groups([1])
    fresh.groups_panel._save_all()  # deletes G1 only
    assert (gdir / "group_000.json").exists() and not list(gdir.glob("group_001*"))
    fresh.scans_panel.ms_choose("scan_b")
    fresh.scans_panel.ms_choose("scan_a")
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
    QTimer.singleShot(0, lambda: ran.append(win.guard(lambda: ran.append("ran"))))
    win.pump()
    assert {k: p.keys for k, p in probes.items()} == dict.fromkeys(probes, 0)
    assert other.keys == 1 and ran == [False]
    assert win.statusBar().currentMessage() == BUSY_MESSAGE
    APP.processEvents()
    assert all(p.keys == 0 for p in probes.values())  # dropped, not replayed afterwards

    # an inner pump does not lift the gate of the outer one
    def inner():
        win.pump()
        post_all()
        QApplication.sendPostedEvents()  # delivered now, while the outer pump runs

    QTimer.singleShot(0, inner)
    win.pump()
    assert all(p.keys == 0 for p in probes.values()), {k: p.keys for k, p in probes.items()}

    # releases pass, so nothing is left pressed
    QApplication.postEvent(probes["window"], key(QEvent.KeyRelease))
    win.pump()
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
    win.pump()
    assert modal_probe and modal_probe[0].keys == 1 and probes["window"].keys == 0

    # a refused action redraws the edit-state views from the model afterwards
    redraws = []
    render = win._render_edit_state
    win._render_edit_state = lambda change: (redraws.append(change), render(change))
    QTimer.singleShot(0, lambda: win.guard(lambda: None))
    win.pump()
    for _ in range(20):
        APP.processEvents()
    assert redraws, "no redraw after a refused action"
    win._render_edit_state = render

    # Accept refused while busy: the review dialog stays open with its candidates
    review = QDialog(win)
    review.show()
    win.pumping += 1
    win.feature_panel._accept_feature_review(review, [])
    win.pumping -= 1
    assert review.isVisible()
    win.feature_panel._accept_feature_review(review, [])
    assert not review.isVisible()

    post_all()
    APP.processEvents()
    assert all(p.keys == 1 for p in probes.values())  # outside a long step input is delivered
    assert win.guard(lambda: ran.append("ran")) is True and ran == [False, "ran"]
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
            win.pump()
            time.sleep(0.01)
        APP.processEvents()

    win.scans_panel.ms_choose("scan_a")
    win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0]))
    win.groups_panel._handle_pick(np.array([100.0, 300.0, 100.0]))
    wait()
    _check_group_actors(win)
    win.scans_panel.ms_choose("scan_b")  # scan_b has no groups
    wait()
    _check_group_actors(win)
    win.scans_panel.ms_choose("scan_a")  # the cloud comes back from the RAM cache
    win.scans_panel.ms_choose("scan_b")  # ... and goes away while scan_a's groups are decimated
    wait()
    _check_group_actors(win)
    win.scans_panel.ms_choose("scan_a")
    wait()
    _check_group_actors(win)
    win.model.save_all()
    rp._group_xyz.clear()
    rp._group_actor_state = {}  # forget what is drawn: every group is drawn again
    win.view_inputs_changed()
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
    _open_scan_cloud(win)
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
            win.pump()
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
    rp._group_actor_state = {}  # forget what is drawn: every group is drawn again
    win.view_inputs_changed()
    win.groups_panel._delete_groups([g1])
    wait()
    assert f"group_{g1:03d}" not in win.plotter.actors
    assert f"group_{g0:03d}" in win.plotter.actors
    assert not win.errors, win.errors

    # closing the window while a job runs must not abort the process
    win.model.save()
    rp._group_xyz.clear()
    rp._group_actor_state = {}  # forget what is drawn: every group is drawn again
    win.view_inputs_changed()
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
        win.scans_panel.ms_choose(sid)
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
    assert n_held <= 3 and n_each >= 2 * n_held, (n_held, n_each)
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
    _open_scan_cloud(win)
    renders = []
    real = win._render_now
    win._render_now = lambda *a, **k: (renders.append(1), real(*a, **k))[1]

    def thrice():
        for _ in range(3):
            win.plotter.render()

    win.guard(thrice)
    assert len(renders) == 1, renders  # one render per action

    seen = {}
    fit = win.groups_panel._fit_group

    def spy(g, **kw):
        seen["renders"] = len(renders)
        seen["actor"] = f"group_{g['id']:03d}" in win.plotter.actors
        return fit(g, **kw)

    win.groups_panel._fit_group = spy
    renders.clear()
    win.guard(lambda: win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0])))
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
            win.pump()
            time.sleep(0.01)
        APP.processEvents()

    win.scans_panel.ms_choose("scan_a")
    win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0]))  # scan_a G0
    win.groups_panel._handle_pick(np.array([100.0, 300.0, 100.0]))  # scan_a G1
    wait()
    _check_group_actors(win)
    win.scans_panel.ms_choose("scan_b")
    win.groups_panel._handle_pick(np.array([50.0, 50.0, 0.0]))  # scan_b G0, decimated in the background
    n = len(calls)
    win.scans_panel.ms_choose("scan_a")  # back before scan_b's job is done (cloud from the RAM cache)
    _check_group_actors(win)  # scan_a's groups come back at once ...
    assert len(calls) == n, "scan_a's groups were decimated again"  # ... from their kept points
    wait()  # scan_b's job finishes while scan_a is open
    _check_group_actors(win)
    win.model.select(0)  # scan_a G0 becomes active (redrawn)
    win.model.set_hidden([1], True)
    win.model.set_hidden([1], False)
    _check_group_actors(win)
    win.scans_panel.ms_choose("scan_b")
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
    _open_scan_cloud(win)
    win.groups_panel.autofit_cb.setChecked(False)
    rp = win.render_panel
    messages = []
    status = win.status
    win.status = lambda msg: (messages.append(str(msg)), status(msg))[1]
    win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0]))  # G0: its job fails
    win.groups_panel._handle_pick(np.array([100.0, 300.0, 100.0]))  # G1: waits meanwhile
    deadline = time.monotonic() + 30
    while rp._display_jobs.running is not None and time.monotonic() < deadline:
        win.pump()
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
    win.view_inputs_changed()  # the display settings written above
    deadline = time.monotonic() + 30
    while rp._display_jobs.running is not None and time.monotonic() < deadline:
        win.pump()
        time.sleep(0.01)
    APP.processEvents()
    assert f"group_{g0:03d}" in win.plotter.actors
    _check_group_actors(win)

    # one job with both groups, one of them failing: the other one is still drawn
    n["fail"] = win.model.group(g0).indices
    win.settings.view = replace(win.settings.view, display_voxel_size_mm=0.65)
    win.view_inputs_changed()  # the display settings written above
    deadline = time.monotonic() + 30
    while rp._display_jobs.running is not None and time.monotonic() < deadline:
        win.pump()
        time.sleep(0.01)
    APP.processEvents()
    assert f"group_{g1:03d}" in win.plotter.actors and f"group_{g0:03d}" not in win.plotter.actors
    n["fail"] = None

    # a group deleted while its new points are pending leaves no actor behind
    win.settings.view = replace(win.settings.view, display_voxel_size_mm=0.7)
    win.view_inputs_changed()  # both groups pending again (settings written above)
    win.model.delete_groups([g0])
    deadline = time.monotonic() + 30
    while rp._display_jobs.running is not None and time.monotonic() < deadline:
        win.pump()
        time.sleep(0.01)
    APP.processEvents()
    assert {n for n in win.plotter.actors if n.startswith("group_")} == {f"group_{g1:03d}"}
    _check_group_actors(win)


# ---------------------------------------------------------------- every button

# Pressed first: they show what the others change (Fit clears a face's circles).
_PRESS_FIRST = ("Warnings",)
# Pressed last in a stage, in this order: they remove what the other buttons work on.
_PRESS_LAST = ("Clear refit", "Clear selection", "Merge", "Delete", "Clear session")


# A dialog's buttons that close it: not pressed (the dialog is cancelled instead).
_DIALOG_CLOSERS = ("OK", "Ok", "Save", "Cancel", "Close", "Apply")


class _AutoAnswer:
    """Answers every modal dialog the buttons open, so none waits for a user:
    a confirmation (QMessageBox) with its default button (else its first
    accept / yes button); any other dialog gets its own buttons pressed and is
    then cancelled. File and item choosers never open (see :func:`_no_choosers`)."""

    def __init__(self):
        from PySide6.QtCore import QTimer

        self.answered: list[str] = []
        self.busy: set[int] = set()
        self.timer = QTimer()
        self.timer.timeout.connect(self._answer)
        self.timer.start(20)

    def _answer(self) -> None:
        from PySide6.QtWidgets import QDialog, QMessageBox

        w = QApplication.activeModalWidget()
        if w is None:
            return
        if isinstance(w, QMessageBox):
            b = w.defaultButton() or next(
                (b for b in w.buttons() if w.buttonRole(b) in (QMessageBox.AcceptRole, QMessageBox.YesRole)),
                None,
            )
            self.answered.append(f"{w.windowTitle()}: {b.text() if b else 'Esc'}")
            if b is not None:
                b.click()
            else:
                w.reject()
        elif isinstance(w, QDialog) and id(w) not in self.busy:
            # its own buttons first (Add row, Paste, …), then cancel it; each
            # from the event loop, so a confirmation they open is answered too
            from PySide6.QtCore import QTimer
            from PySide6.QtWidgets import QPushButton

            self.busy.add(id(w))
            own = [x for x in w.findChildren(QPushButton)
                   if x.isVisible() and x.isEnabled() and x.text().replace("&", "") not in _DIALOG_CLOSERS]
            for k, x in enumerate(own):
                QTimer.singleShot(40 * k, x.click)
            self.answered.append(f"{w.windowTitle()}: pressed {[x.text() for x in own]}, cancelled")
            QTimer.singleShot(40 * len(own) + 40, w.reject)


def _no_choosers(tmp: Path) -> list[str]:
    """File / folder / item choosers return at once: opening is cancelled,
    saving goes to ``tmp`` (nothing outside the temporary folder is chosen)."""
    from PySide6.QtWidgets import QFileDialog, QInputDialog

    asked: list[str] = []

    def cancel(kind):
        def f(*a, **k):
            asked.append(kind)
            return ("", "") if kind in ("open", "save-") else ([], "") if kind == "opens" else ""
        return f

    def save(*a, **k):
        asked.append("save")
        out = tmp / "saved"
        out.mkdir(exist_ok=True)
        return str(out / f"file_{len(asked)}.json"), ""

    QFileDialog.getOpenFileName = staticmethod(cancel("open"))
    QFileDialog.getOpenFileNames = staticmethod(cancel("opens"))
    QFileDialog.getExistingDirectory = staticmethod(cancel("dir"))
    QFileDialog.getSaveFileName = staticmethod(save)
    QInputDialog.getItem = staticmethod(lambda *a, **k: (asked.append("item"), ("", False))[1])
    QInputDialog.getText = staticmethod(lambda *a, **k: (asked.append("text"), ("", False))[1])
    return asked


def _sticker_world(rng, n=30000):
    """Floor and wall, and a shelf at z=50 with two raised Φ20.32 stickers."""
    m = 100 * 100 * 10
    xy = rng.uniform(-50, 50, (m, 2))
    z = rng.normal(0, 0.015, m)
    edges = []
    for cx, cy in ((-20, -15), (20, 15)):
        z[np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) < 10.16] += 0.31
        edges.append(_sticker_edge(rng, cx + 100.0, cy + 150.0, 50.0))
    shelf = np.c_[xy + [100.0, 150.0], z + 50.0]
    return np.vstack([_floor_and_wall(rng, n), shelf, *edges])


def _wait_idle(win, seconds=60.0) -> None:
    import time

    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        APP.processEvents()
        if win.registration_panel._rg_worker is None and not win.pumping:
            return
        time.sleep(0.02)
    raise AssertionError("still busy")


def _buttons(win):
    from PySide6.QtWidgets import QAbstractButton, QPushButton, QToolButton

    out = [b for b in win.findChildren(QAbstractButton)
           if isinstance(b, (QPushButton, QToolButton)) and b.isVisibleTo(win)]
    def order(b):
        if b.text().startswith(_PRESS_FIRST):
            return -1
        return _PRESS_LAST.index(b.text()) + 1 if b.text() in _PRESS_LAST else 0

    return sorted(out, key=order)


def _label(b) -> str:
    return b.text() or b.toolTip()[:30] or b.objectName() or type(b).__name__


def _press_all(win, workspace: str, setup) -> tuple[set[str], set[str]]:
    """Press every enabled button of ``workspace`` once; ``setup()`` before
    each pass makes the state that enables more of them. Returns (pressed,
    never enabled)."""
    from shiboken6 import isValid

    pressed_ids: set[int] = set()
    pressed: set[str] = set()
    for n in range(4):
        if win.workspace != workspace:
            win.workspace_panel._ws_set(workspace, confirm=False)
        setup(n)
        APP.processEvents()
        for b in _buttons(win):
            if id(b) in pressed_ids or not isValid(b) or not b.isVisibleTo(win) or not b.isEnabled():
                continue
            if win.workspace != workspace:  # a button switched the workspace
                break
            pressed_ids.add(id(b))
            pressed.add(_label(b))
            was = b.isChecked()
            if b.menu() is not None:  # a button that opens a menu: each of its entries
                for act in b.menu().actions():
                    if not act.isSeparator() and act.isEnabled():
                        pressed.add(f"{_label(b)} > {act.text()}")
                        act.trigger()
                        _wait_idle(win)
            else:
                b.click()
            _wait_idle(win)
            if isValid(b) and b.isCheckable() and b.isChecked() != was:
                b.click()  # a mode or a section: back as it was, for the next buttons
                _wait_idle(win)
    left = {_label(b) for b in _buttons(win) if id(b) not in pressed_ids}
    return pressed, left


def every_button(tmp: Path) -> None:
    """Press every button of every workspace (Mark, Register, Measure, Reduce)
    on a small project in a temporary folder; dialogs are answered, choosers
    cancelled. Nothing outside ``tmp`` is opened or written."""
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QMenu

    from cloudet.ui.workspace import WORKSPACES

    QCoreApplication.setAttribute(Qt.AA_DontUseNativeDialogs, True)
    asked = _no_choosers(tmp)
    auto = _AutoAnswer()

    rng = np.random.default_rng(21)
    root = tmp / "proj"
    (root / "ply").mkdir(parents=True)
    for sid in ("scan_a", "scan_b"):
        write_ply_xyz(root / "ply" / f"{sid}.ply", _sticker_world(rng))
    save_scans(root, ScanSet([Scan("scan_a", "ply/scan_a.ply", fixed=True), Scan("scan_b", "ply/scan_b.ply")]))
    win = _window(root)
    win.scans_panel.ms_choose("scan_a")

    def groups(n=0):
        """Floor, wall and the shelf, each fitted; the shelf selected with a
        u–v box (later passes: also two groups selected, for Merge)."""
        if len(win.full_points) == 0:
            return
        if len(win.groups) < 3:
            if win.groups:
                win.groups_panel._delete_groups([g["id"] for g in win.groups])
            for seed in ((100.0, 100.0, 0.0), (100.0, 300.0, 100.0), (100.0, 150.0, 50.0)):
                win.groups_panel._handle_pick(np.array(seed))
        for g in win.groups:  # Merge leaves a group unfitted
            if not (g["fit"] or {}).get("planes"):
                win.model.select(g["id"])
                win.groups_panel._fit_active()
        shelf = win.groups[-1]["id"]
        if win.active_group_id != shelf or win._tree_focus != "plane":
            win.model.select(shelf, "plane", 0)
        if win.uv_panel.active_plane_entry() is not None:
            win.uv_panel._apply_uv_rect(-35, -5, -30, 0)
            if n == 1:  # a refit plane, for Clear refit
                win.uv_panel._refit_uv_selection()
        if n == 1 and not (win.groups[-1]["fit"] or {}).get("circles"):
            # stickers on the shelf, and an older circle whose centre is Detect's only (not
            # exported): the markers then have a warning (Warnings… is enabled)
            fp = win.feature_panel
            fp._detect_features()
            fp._accept_feature_candidates(list(fp._feat_candidates))
            shelf = win.groups[-1]
            old = dict(shelf["fit"]["circles"][0])
            old.update(center=[float(old["center"][0]) + 300.0, *old["center"][1:]],
                       reasons=["circular_feature", "detect"], name="OLD", name_auto=False)
            old.pop("circle_index", None)
            win._append_entity(shelf["id"], "circle", old)
            win.scans_panel._markers_refresh()
        if n >= 2:
            rows = _rows(win)
            for row in rows[:2]:
                row.setSelected(True)
            APP.processEvents()

    def choose(combo, k=0):
        """The k-th real entry of a reduction combo (entry 0 may be '—')."""
        real = [i for i in range(combo.count()) if combo.itemData(i)]
        if len(real) > k and combo.currentIndex() != real[k]:
            combo.setCurrentIndex(real[k])

    def first_working(combos, button) -> None:
        """Try the entries of ``combos`` until ``button`` is enabled."""
        import itertools

        options = [[i for i in range(c.count()) if c.itemData(i)] for c in combos]
        for pick in itertools.product(*options):
            if button.isEnabled():
                return
            for c, i in zip(combos, pick):
                c.setCurrentIndex(i)
            APP.processEvents()

    def reduction(n=0):
        """Floor, wall and a sticker centre bound; a measurement and a frame
        chosen; an entity and a measurement selected."""
        groups(n)
        rp, fp = win.reduction_panel, win.feature_panel
        shelf = win.groups[-1]
        if not (shelf["fit"] or {}).get("circles"):
            win.model.select(shelf["id"], "plane", 0)
            fp._detect_features()
            fp._accept_feature_candidates(list(fp._feat_candidates))
        if len(win.reduction.bound_faces) < 3:
            keys = [rp.rd_bind_combo.itemData(i) for i in range(rp.rd_bind_combo.count())]
            for key in [k for k in keys if k and k.startswith("plane:")][:2] + [k for k in keys if k and k.startswith("circle:")][:1]:
                rp.rd_bind_combo.setCurrentIndex(keys.index(key))
                rp._reduction_bind_active()
        mp = win.measure_panel
        first_working([mp.rd_measure_op, mp.rd_measure_a, mp.rd_measure_b], mp.rd_measure_add_btn)
        first_working([win.rd_frame_axis, win.rd_frame_origin], win.rd_frame_align_btn)
        for tree in (win.rd_tree, win.rd_measure_tree):
            if tree.topLevelItemCount() and not tree.selectedItems():
                tree.topLevelItem(0).setSelected(True)
        APP.processEvents()

    def measure(n=0):
        groups(n)
        reduction(n)

    setups = {"mark": groups, "register": groups, "measure": measure}
    menus = []
    for menu in win.menuBar().findChildren(QMenu):  # the menu bar's entries, once
        for act in menu.actions():
            if not act.isSeparator() and act.menu() is None and act.isEnabled():
                menus.append(f"{menu.title()} > {act.text()}")
                act.trigger()
                _wait_idle(win)
    report = {}
    for ws in WORKSPACES:
        report[ws] = _press_all(win, ws, setups[ws])
    auto.timer.stop()
    for ws, (pressed, left) in report.items():
        print(f"{ws}: pressed {len(pressed)}: {sorted(pressed)}; never enabled: {sorted(left)}")
    print("menu bar:", menus)
    print("dialogs:", auto.answered, "choosers:", asked)
    # Buttons this project cannot enable, and why. Everything else was pressed.
    cannot = {
        "Align Z": "needs an axis line, built by a reduction step",
        "Survey": "follows Align Z",
        "<": "needs a nearer surface on the view ray than the picked one",
        "ScrollLeftButton": "a tab bar's scroll arrow (Qt's own): there only when the tabs do not fit (Qt "
                            "offscreen's fonts are wider), and the left one is disabled at the first tab",
    }
    in_register = {">": "Review's next candidate: needs a pick in Register (review_register presses it)",
                   "Restore previous": "needs an adjustment before the one Adjust made here "
                                       "(test_registration_run's dock test presses it)"}
    in_measure = {">": "Review's next candidate: needs a pick (as in Register)",
                  "Delete": "the Browser's group Delete: Measure makes groups by naming a picked face, not by hand"}
    for ws, (_pressed, left) in report.items():
        allowed = cannot.keys() | (in_register.keys() if ws == "register" else set()) | (
            in_measure.keys() if ws == "measure" else set())
        assert left <= allowed, (ws, left - allowed)
    assert not win.errors, win.errors


def unguarded_slot(tmp: Path) -> None:
    """Fails on purpose (tests/test_app_window_e2e.py checks that it does): a
    button whose slot is not run by guard raises."""
    from PySide6.QtWidgets import QPushButton

    b = QPushButton("x")
    b.clicked.connect(lambda: [][1])
    b.click()


def layout_saved_on_close(tmp: Path) -> None:
    """Closing the window keeps the current workspace's dock layout, written to disk at once (the
    process ends right after the window closes)."""
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QDockWidget

    from cloudet.ui.workspace import WS_LAYOUT_KEY

    win = _window(_multi_project(tmp, np.random.default_rng(1)))
    win.show()
    APP.processEvents()
    dock = next(d for d in win.findChildren(QDockWidget) if d.isVisible())
    dock.setFloating(True)  # a layout no workspace switch has saved
    APP.processEvents()
    from cloudet.ui.workspace import LAYOUT_VERSION

    want = bytes(win.saveState(LAYOUT_VERSION))
    ws = win.workspace
    layout = tmp / "layout.ini"
    before = layout.read_bytes() if layout.exists() else b""
    win.close()
    assert win.isHidden(), "the window did not close"
    assert layout.exists() and layout.read_bytes() != before  # on disk, not only in QSettings' memory
    got = QSettings(str(layout), QSettings.IniFormat).value(WS_LAYOUT_KEY.format(workspace=ws))
    assert got is not None and bytes(got) == want
    assert not win.errors, win.errors


def reduce_across_scans(tmp: Path) -> None:
    """The Reduction dock's ACROSS SCANS card in a multi-scan project: the faces' scans (merged ones
    with their χ²), each result's 1σ and parts, and the warning of faces in an accepted ICP overlap."""
    import test_reduction_multiscan as trm

    import cloudet.reduction.multiscan as ms

    root = trm._project(tmp / "proj")
    ms._accepted_edge_pairs = lambda _root, _params: {frozenset(("a", "b"))}
    win = _window(root)
    panel = win.across_scans_panel
    assert panel.card is not None and not panel.card.isHidden()  # a multi-scan project
    panel.set_recipe(trm._recipe())
    win.guard(panel.run)
    t = panel.table
    rows = {t.item(i, 0).text(): [t.item(i, j).text() for j in range(t.columnCount())] for i in range(t.rowCount())}
    assert "a/M_a + b/M_b + c/M_c" in rows["Z"][2] and "merged 3" in rows["Z"][2]
    assert rows["X"][2] == "b/X_b" and float(rows["P"][3]) > 0 and float(rows["d"][4]) >= 0
    assert not panel.warn_label.isHidden() and "faces.Z" in panel.warn_label.text()
    assert "registration of" in panel.info_label.text()
    win.show()
    win.workspace_panel._ws_set("measure", confirm=False)
    APP.processEvents()
    assert win.reduction_dock.isVisible() and panel.table.isVisibleTo(win) and panel.warn_label.isVisibleTo(win)
    assert panel.stale_label.isHidden()

    # a new registration: the result is marked stale and is not exported
    from cloudet.registration.run import EdgeSet, adjust_project

    adjust_project(root, trm.tf.PARAMS, EdgeSet())
    win.workspace_panel._ws_set("measure", confirm=False)  # what the user sees next
    assert not panel.stale_label.isHidden() and "registration changed" in panel.stale_label.text()
    exported = []
    from PySide6.QtWidgets import QFileDialog

    QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (exported.append(1), (str(tmp / "g.json"), ""))[1])
    win.guard(panel.export_geometry)
    assert exported == [] and not (tmp / "g.json").exists()
    win.guard(panel.run)
    assert panel.stale_label.isHidden()

    # unsaved edits of a scan the recipe reads: refused (the reduction reads the saved fits)
    import numpy as np

    phase = win.model.phase
    panel.phase_combo.setCurrentIndex(panel.phase_combo.findData(phase))
    r = trm._recipe()
    r["faces"]["X"] = {"from": "group", "kind": "plane", "scan": win.open_scan, "name": "G_new"}
    panel.set_recipe(r)
    win.model.add_group(np.arange(10))
    assert win.model.dirty_sids(phase=phase)
    before, said = panel.result, []
    status = win.status
    win.status = lambda m: (said.append(str(m)), status(m))[1]
    win.guard(panel.run)
    win.status = status
    assert panel.result is before and any("save" in m.lower() for m in said), said
    win.model.discard_all()

    # another project: its recipe and result are not this one's
    other = trm._project(tmp / "other")
    win.scans_panel.ms_setup(other)
    assert panel.recipe is None and panel.result is None and panel.table.rowCount() == 0


def layout_rules(tmp: Path) -> None:
    """Every workspace's docks: the right ones tabbed together (not stacked), the bottom ones tabbed,
    every dock's content scrollable; a layout saved for another dock composition (or garbage) is not
    restored; Reset layout gives the workspace's own."""
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QScrollArea

    import cloudet.ui.workspace_panel as wsp
    from cloudet.ui.workspace import WORKSPACE_INFO

    root = _multi_project(tmp, np.random.default_rng(1))
    settings = wsp.QSettings("x", "x")
    settings.setValue("workspace_layout/register", b"old layout of the docks before")  # an older key
    settings.setValue(wsp.WS_LAYOUT_KEY.format(workspace="measure"), b"garbage")
    settings.sync()
    win = _window(root)
    win.resize(1240, 700)
    win.show()
    for ws, info in WORKSPACE_INFO.items():
        win.workspace_panel._ws_set(ws, confirm=False)
        APP.processEvents()
        for group in (info.docks, info.bottom_docks):
            docks = [getattr(win, a) for a in group if getattr(win, a, None) is not None]
            for d in docks:
                assert d.isVisible() and not d.isFloating(), (ws, d.objectName())
                # every dock scrolls; the Pair dock scrolls its controls itself (its plots keep the dock's size)
                if d.objectName() == "dockReview":  # its plots keep the band's size: they fit at the smallest size
                    rp = win.review_panel
                    assert rp.proj_plot.height() >= 100 and rp.section_plot.height() >= 80 and rp.zoom.height() >= 120
                    assert rp.vsection_plot.width() >= 100 and rp.legend_list.height() >= 60
                else:
                    assert isinstance(d.widget(), QScrollArea), (ws, d.objectName())
            for d in docks[1:]:
                assert d in win.tabifiedDockWidgets(docks[0]), (ws, d.objectName(), "stacked, not tabbed")
    # Measure: the user moves a dock out; Reset layout puts it back
    win.workspace_panel._ws_set("measure", confirm=False)
    docks = [getattr(win, a) for a in WORKSPACE_INFO["measure"].docks]
    win.addDockWidget(Qt.LeftDockWidgetArea, docks[-1])
    APP.processEvents()
    assert docks[-1] not in win.tabifiedDockWidgets(docks[0])
    win.workspace_panel.reset_layout_action.trigger()
    APP.processEvents()
    assert docks[-1] in win.tabifiedDockWidgets(docks[0])
    assert QSettings is not None and not win.errors, win.errors


def _pair_project(tmp: Path, dz_b: float = 0.4, lower: bool = False) -> Path:
    """A registered project (scans a, b, c) where a and b see one face z = 700 (registered frame): a's
    source cloud holds it with a Mark plane of it (its inliers are source-cloud indices), b's holds it
    0.4 mm higher. ``lower``: every scan also sees a smaller face z = 600 under it (a second surface on a
    view ray from above)."""
    import test_registration_faces as tf

    from cloudet.core.plyio import write_ply_xyz
    from support import save_group
    from cloudet.registration.multiscan import scan_dir
    from cloudet.registration.propagate import load_pose_covariance
    from cloudet.registration.scans import load_scans, resolve_cloud_path

    root = tf._project(tmp / "proj")
    T = load_pose_covariance(root).transforms
    rng = np.random.default_rng(8)
    for sid, dz in (("a", 0.0), ("b", dz_b), ("c", 0.0)):
        xy = rng.uniform(-150, 150, (150_000, 2))
        world = np.c_[xy, 700.0 + dz + rng.normal(0, 0.01, len(xy))] + [1000.0, 1000.0, 0.0]
        if lower:
            xy2 = rng.uniform(-100, 100, (60_000, 2))
            world = np.r_[world, np.c_[xy2, 600.0 + rng.normal(0, 0.01, len(xy2))] + [1000.0, 1000.0, 0.0]]
        local = (world - T[sid][:3, 3]) @ T[sid][:3, :3]
        scan = next(x for x in load_scans(root).scans if x.id == sid)
        path = resolve_cloud_path(root, scan)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_ply_xyz(path, local)
        if sid == "a":
            n = T["a"][:3, :3].T @ np.array([0, 0, 1.0])
            c = local.mean(axis=0)
            plane = {"plane_index": 0, "normal": n.tolist(), "d": float(-n @ c), "n_points": len(local), "status": "ok",
                     "mad_sigma_mm": 0.01, "threshold_mm": 0.1, "inlier_local": np.arange(len(local))}
            save_group(scan_dir(root, "a"), 0, "G0", points=local, indices=np.arange(len(local)), coarse_plane=None,
                       clicked=None, fit_summary={"planes": [plane]})
    return root


def review_register(tmp: Path) -> None:
    """Register: the Browser is a scan list; checked scans are drawn in the registered
    frame and nothing else; P picks a face (no group is made), < > step to another scan's face, each
    shown scan's gap comes with its sign from the camera; every scan's points (S's too) are drawn with
    their heights from the plane; the projection moves the section; row / column, ▲ ▼, band, bins, ×k
    work; Mark is as before."""
    root = _pair_project(tmp)
    win = _window(root)
    win.resize(1440, 900)
    win.show()
    gp, rp = win.groups_panel, win.review_panel
    APP.processEvents()
    groups_before = sorted(str(p.relative_to(root)) for p in (root / "scans").glob("*/groups/**/*") if p.is_file())
    if win.groups:  # an active group: Backspace would delete it, F would fit it
        win.model.select(win.groups[0]["id"], "plane", 0)
    model_groups = [(g["id"], len(g["indices"])) for g in win.groups]
    mark_shown = {n for n, act in win.plotter.actors.items() if hasattr(act, "GetVisibility") and act.GetVisibility()}
    mark_camera = tuple(win.plotter.camera.position)
    win.workspace_panel._ws_set("register", confirm=False)
    APP.processEvents()
    assert rp.scan_list.isVisible() and not gp.pick_card.isVisible() and not gp.depth_card.isVisible()
    assert not gp.group_list_box.isVisible()
    assert win.review_dock.isVisible() and win.dockWidgetArea(win.review_dock) == Qt.BottomDockWidgetArea
    t = rp.scan_list
    for k in range(t.topLevelItemCount()):
        t.topLevelItem(k).setCheckState(0, Qt.Checked)
    APP.processEvents()
    assert rp.shown() == ["a", "b", "c"]
    visible = {n for n, act in win.plotter.actors.items() if hasattr(act, "GetVisibility") and act.GetVisibility()}
    assert {"rv_scan_a", "rv_scan_b", "rv_scan_c"} <= visible and all(n.startswith("rv_") for n in visible), visible
    # the registered frame: a's display points placed by its transform
    T = win.scans_panel.ms_transforms["a"]
    np.testing.assert_allclose(rp._display("a"), win.scans_panel.display_points("a") @ T[:3, :3].T + T[:3, 3])
    cam = win.plotter.camera
    cam.focal_point, cam.position, cam.up = (1000.0, 1000.0, 700.0), (1000.0, 1000.0, 2500.0), (0.0, 1.0, 0.0)
    gp._on_pick(np.array([1000.0, 1000.0, 700.0]))
    assert rp.face is not None and rp.face.n @ np.array([0, 0, 1.0]) > 0.99
    # one candidate per surface on the ray: a, b (0.4 mm off) and c are one surface, whichever seeds it
    first = rp.candidates[rp.cand_i]
    assert set(first["scans"]) == {"a", "b", "c"} and first["scan"] == rp.face.scan
    # every scan alike (v2.6): each one's d is its height minus the median of the others' (b is 400 µm off a and c)
    ga, gb, gc = rp.gaps["a"].summary, rp.gaps["b"].summary, rp.gaps["c"].summary
    assert abs(gb["median_um"] - 400.0) < 15.0 and gb["words"] == "in front (nearer)", gb
    assert abs(ga["median_um"] + 200.0) < 15.0 and abs(gc["median_um"] + 200.0) < 15.0  # the median of two: their mean
    assert abs(gb["pairs"]["a"]["median_um"] - 400.0) < 15.0 and abs(gc["pairs"]["a"]["median_um"]) < 15.0
    assert gb["times_sigma"] > ga["times_sigma"] and gb["sigma_with_surface_um"] > gb["sigma_um"]
    legend = {rp.legend_list.item(i).data(Qt.UserRole): rp.legend_list.item(i) for i in range(rp.legend_list.count())}
    assert set(legend) == {None, "a", "b", "c"}  # which plane P is, then one row per scan that sees the face
    assert legend[None].text() == "P: the common plane of 3 scans"  # short; the weights on hovering
    assert "weighted by area (" in legend[None].toolTip()
    assert "Face: " in rp.pick_label.text() and "P = the common plane of 3 scans" in rp.pick_label.text()
    assert "reference" not in rp.pick_label.text() and not any("reference" in v.text() for v in legend.values())
    assert legend["b"].text().startswith(f"b  {gb['median_um']:+.0f} µm in front · ") and " 1σ " in legend["b"].text()
    assert "minus the median of the other scans' heights" in legend["b"].toolTip() and "vs a: +" in legend["b"].toolTip()
    assert sorted(str(p.relative_to(root)) for p in (root / "scans").glob("*/groups/**/*") if p.is_file()) == groups_before  # no group was made
    # each scan's points: its own pick (a's too)
    assert ga["points"] == "pick" and ga["n_points"] > 50_000 and ga["region"]["bins"] > 1000
    assert len(rp.face.owners) > 1, rp.face.refused  # b and c picked the face too: the range is the union of the picks
    w = dict(zip(rp.face.datum, rp.face.datum_weights))  # P: each scan's plane weighted by the range bins it covers
    assert set(w) == {"a", "b", "c"} and abs(sum(w.values()) - 1.0) < 1e-9
    # a scan hidden in the list leaves the range (its pick no longer widens it); shown again, it comes back
    union_bins, owners = len(rp.face.bins_i), set(rp.face.owners)
    for k in range(t.topLevelItemCount()):
        if t.topLevelItem(k).data(0, Qt.UserRole) in ("b", "c"):
            t.topLevelItem(k).setCheckState(0, Qt.Unchecked)
    APP.processEvents()
    assert set(rp.face.owners) == {"a"} and len(rp.face.bins_i) <= union_bins, (rp.face.owners.keys(), rp.shown())
    for k in range(t.topLevelItemCount()):
        t.topLevelItem(k).setCheckState(0, Qt.Checked)
    APP.processEvents()
    assert set(rp.face.owners) == owners and len(rp.face.bins_i) == union_bins
    # the zoomed view draws every scan; a legend row draws that scan strong (the others faint) and its d on the map
    assert {"p_a", "p_b", "p_c"} == {n for n in rp.zoom.actors if n.startswith("p_")}
    # every legend row shows its one-to-one gaps (second line), without hovering
    legend = {rp.legend_list.item(i).data(Qt.UserRole): rp.legend_list.item(i) for i in range(rp.legend_list.count())}
    assert "vs a +4" in legend["b"].text() and "vs b -4" in legend["a"].text() and "vs c" in legend["b"].text()

    def section_now():
        sec = rp.current_section("u")
        return (rp.cross_u, rp.cross_v, {k: v[0].tolist() for k, v in sec.points.items()})

    # the 2D map: "scans" (default) where each scan's picks are; "gaps": the spread, or the chosen scan's d
    before = section_now()
    assert rp.map_mode == "scans" and rp.map_drawn[0] == "scans"
    assert rp.map_drawn[1] == {s: int(rp.face.owners[s].sum()) for s in "abc"}
    assert rp._proj_bar is None or not rp._proj_bar.isVisible()
    rp.map_combo.setCurrentIndex(rp.map_combo.findData("gaps"))
    assert rp.map_mode == "gaps" and rp.map_drawn[:2] == ("gaps", None) and rp._proj_bar.isVisible()
    from cloudet.registration.face_gap import spread_per_bin

    np.testing.assert_array_equal(rp.map_drawn[2], spread_per_bin(rp.drawn_gaps()) * 1e3)
    assert "max − min" in rp._proj_bar.axis.labelText, rp._proj_bar.axis.labelText
    assert section_now()[:2] == before[:2] and section_now()[2] == before[2], (section_now()[:2], before[:2])
    rp.choose("b")
    op = {s: rp.zoom.actors[f"p_{s}"].GetProperty().GetOpacity() for s in "abc"}
    assert rp.focus == "b" and op["b"] == 1.0 and op["a"] < 0.5 and op["c"] < 0.5, op
    assert rp.map_drawn[1] == "b" and "b: d" in rp._proj_bar.axis.labelText
    np.testing.assert_array_equal(rp.map_drawn[2], rp.gaps["b"].d * 1e3)
    rp.set_map_mode("scans")  # the chosen scan strong on the scans' map; the cross and the sections stay
    assert rp.map_drawn[0] == "scans" and not rp._proj_bar.isVisible() and section_now() == before
    assert rp.map_combo.currentData() == "scans"
    rp.choose("b")  # again: every scan alike
    assert rp.focus is None and all(rp.zoom.actors[f"p_{s}"].GetProperty().GetOpacity() == 1.0 for s in "abc")
    rp.choose("b")
    # the planes parallel to P: 0 and round heights reaching b's height, labelled; switched off
    step = rp.plane_step()
    assert step in (50.0, 100.0, 200.0) and "plane_0" in rp.zoom.actors and f"plane_{step:g}" in rp.zoom.actors
    hb = float(np.nanmedian(rp.gaps["b"].h)) * 1e3  # b's height above P (P: the common plane, b 400 µm above a, c)
    assert 200.0 < hb < 330.0, hb
    assert any(n.startswith("plane_") and not n.startswith("plane_labels") and float(n[6:]) >= hb - step
               for n in rp.zoom.actors), sorted(rp.zoom.actors)
    assert rp.zoom.camera.parallel_projection and rp.zoom.camera.up == (0.0, 0.0, 1.0)
    cam_z = rp.zoom.camera  # the camera kept within 0–30° looking down, the normal up
    cam_z.elevation = 70
    rp._clamp_zoom_camera()
    d = np.asarray(cam_z.position) - np.asarray(cam_z.focal_point)
    assert abs(np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1]))) - 30.0) < 1e-6 and cam_z.up == (0.0, 0.0, 1.0)
    assert _zoom_note(rp).endswith(f"height grid every {step:g} µm")
    # the zoomed view draws the picks' points (S's, and b's / c's own picks), and says so
    note = _zoom_note(rp)
    assert f"a: " in note and "pick points" in note and "band points" not in note, note
    assert any(n.startswith("a: ") and str(f"{len(rp.face.uvh):,}") in n for n in note.splitlines()), note
    # the height grid's spacing chosen ("every"): the planes drawn and the note follow
    def grid():
        return sorted(float(n[6:]) for n in rp.zoom.actors if n.startswith("plane_") and not n.startswith("plane_labels"))
    for chosen in (50.0, 200.0):
        rp.step_combo.setCurrentIndex(rp.step_combo.findData(chosen))
        hs = grid()
        assert rp.plane_step() == chosen and len(hs) >= 2 and set(np.diff(hs)) == {chosen}, (chosen, hs)
        assert _zoom_note(rp).endswith(f"height grid every {chosen:g} µm")
    assert rp.planes_cb.text() == "height grid" and rp.step_combo.itemText(0) == "auto"
    rp.step_combo.setCurrentIndex(rp.step_combo.findData(50.0))
    assert rp.plane_step() == 50.0 and "plane_50" in rp.zoom.actors
    # heights ×k: the zoomed view's points stand k × their height above P
    assert rp.k_combo.currentText() == "×100"
    z100 = np.asarray(rp.zoom.actors["p_b"].GetMapper().GetInput().points)[:, 2]
    rp.k_combo.setCurrentIndex(rp.k_combo.findData(300))
    assert rp.k_combo.currentText() == "×300"
    z300 = np.asarray(rp.zoom.actors["p_b"].GetMapper().GetInput().points)[:, 2]
    assert rp.k == 300 and abs(np.median(z300) - 3.0 * np.median(z100)) < 1e-6 * abs(np.median(z100))
    assert abs(np.median(z100) - hb / 1000 * 100) < 5.0  # b drawn at its height above P × 100 (µm → mm)
    rp.k_combo.setCurrentIndex(rp.k_combo.findData(100))
    rp.planes_cb.setChecked(False)
    assert not any(n.startswith(("plane_", "rim_")) for n in rp.zoom.actors)
    rp.planes_cb.setChecked(True)
    rp.step_combo.setCurrentIndex(0)
    # the cross: both sections at once; the projection's click; ▲ ▼ ◀ ▶; band
    # the map | the vertical section over the horizontal section | the legend, at splitters (v2.6)
    assert [rp.map_split_top.widget(k) for k in (0, 1)] == [rp.proj_plot, rp.vsection_plot]
    assert [rp.map_split_bottom.widget(k) for k in (0, 1)] == [rp.section_plot, rp.legend_list]
    assert [rp.map_split_v.widget(k) for k in (0, 1)] == [rp.map_split_top, rp.map_split_bottom]
    from cloudet.ui.widgets import SEPARATOR_PX

    assert rp.body_split.count() == 2 and rp.body_split.widget(0).isAncestorOf(rp.zoom)
    assert all(sp.handleWidth() == SEPARATOR_PX for sp in (rp.body_split, rp.map_split_top, rp.map_split_bottom,
                                                            rp.map_split_v))

    def aligned():
        APP.processEvents()
        (x0, x1), (y0, y1) = rp.proj_plot.getViewBox().viewRange()
        sx, sy = rp.section_plot.getViewBox().viewRange()[0], rp.vsection_plot.getViewBox().viewRange()[1]
        return (rp.proj_plot.width() == rp.section_plot.width() and rp.proj_plot.height() == rp.vsection_plot.height()
                and np.allclose(sx, (x0, x1)) and np.allclose(sy, (y0, y1))), (
            rp.proj_plot.size(), rp.section_plot.size(), rp.vsection_plot.size(), sx, (x0, x1), sy, (y0, y1))

    ok, why = aligned()
    assert ok, why
    w0 = sum(rp.map_split_top.sizes())
    for sp, sizes in ((rp.map_split_top, [int(w0 * 0.45), w0 - int(w0 * 0.45)]),   # drag the map narrower
                      (rp.map_split_bottom, [int(w0 * 0.8), w0 - int(w0 * 0.8)]),  # the lower one: the upper follows
                      (rp.map_split_v, [100, 300]),                                 # the rows
                      (rp.body_split, [300, 900])):                                 # the zoomed view | the rest
        sp.setSizes(sizes)
        assert rp.map_split_top.sizes() == rp.map_split_bottom.sizes()
        ok, why = aligned()
        assert ok, (sp, why)
    # the rows of controls above the views: the controls at their own height (never cut), the rows 1 px apart:
    # no taller than before (59 px at 2cb0704, offscreen)
    top = rp.pick_row.mapTo(win.review_dock, rp.pick_row.rect().topLeft()).y()
    views = rp.zoom.mapTo(win.review_dock, rp.zoom.rect().topLeft()).y()
    maps = rp.proj_plot.mapTo(win.review_dock, rp.proj_plot.rect().topLeft()).y()
    assert max(views, maps) - top <= 59, (top, views, maps)
    for w in (rp.k_combo, rp.step_combo, rp.map_combo, rp.band_spin, rp.smooth_spin, rp.prev_btn):
        assert w.height() >= w.minimumSizeHint().height(), (w, w.height(), w.minimumSizeHint())  # not squeezed
    for spin in (rp.band_spin, rp.smooth_spin):
        assert spin.minimumWidth() >= spin.sizeHint().width() and spin.width() >= spin.sizeHint().width(), (
            spin, spin.width(), spin.sizeHint())  # "1.0 mm" whole, at any width of the window
    assert rp.proj_plot.getViewBox().state["aspectLocked"]
    # the 2D map shares u with the horizontal section and v with the vertical one, also after a zoom
    for vr in (None, ((-30.0, 40.0), (-20.0, 25.0))):
        if vr is not None:
            rp.proj_plot.setRange(xRange=vr[0], yRange=vr[1], padding=0)
        APP.processEvents()
        (x0, x1), (y0, y1) = rp.proj_plot.getViewBox().viewRange()
        np.testing.assert_allclose(rp.section_plot.getViewBox().viewRange()[0], (x0, x1), atol=1e-9)
        np.testing.assert_allclose(rp.vsection_plot.getViewBox().viewRange()[1], (y0, y1), atol=1e-9)
    u0, v0 = rp.cross_u, rp.cross_v
    rp.select_at(u0 + 10.0, v0 + 25.0)
    assert (rp.cross_u, rp.cross_v) == (u0 + 10.0, v0 + 25.0)
    sec, vsec = rp.current_section("u"), rp.current_section("v")
    assert set(sec.points) == set(vsec.points) == {"a", "b", "c"}
    hb = rp.gaps["b"].uvh
    m = np.abs(hb[:, 1] - (v0 + 25.0)) <= rp.band_mm
    np.testing.assert_array_equal(sec.points["b"][1], hb[m, 2] * 1e3)  # the same points as the zoomed view
    m = np.abs(hb[:, 0] - (u0 + 10.0)) <= rp.band_mm
    np.testing.assert_array_equal(vsec.points["b"][1], hb[m, 2] * 1e3)
    assert abs(np.nanmedian(sec.smooth["b"][1]) - np.nanmedian(sec.smooth["a"][1]) - 400.0) < 20.0
    assert {"rv_line_u", "rv_line_v"} <= set(win.plotter.actors) and {"line_u", "line_v"} <= set(rp.zoom.actors)
    rp.step("v", +1)
    assert abs(rp.cross_v - (v0 + 30.0)) < 1e-9 and abs(rp.cross_u - (u0 + 10.0)) < 1e-9  # a bin a press
    rp.step("u", -1)
    assert abs(rp.cross_u - (u0 + 5.0)) < 1e-9, (rp.cross_u, u0)
    n1 = len(rp.current_section().points["a"][0])
    rp.band_spin.setValue(3.0)
    assert rp.band_mm == 3.0 and len(rp.current_section().points["a"][0]) > 2 * n1
    rp.bins_cb.setChecked(True)
    assert rp.show_bins and "s_a" in rp.zoom.actors
    rp.k_combo.setCurrentIndex(rp.k_combo.findData(1000))
    assert rp.k == 1000
    assert not hasattr(rp, "swap_btn") and not hasattr(rp, "set_swapped")  # ⤢ is gone (v2.6)
    # the docks' borders: 7 px to grab (macOS's own style gives 1–2 px), the line itself transparent until hovered
    from PySide6.QtWidgets import QStyle

    from cloudet.ui.widgets import SEPARATOR_PX

    assert "QMainWindow::separator" in win.styleSheet()
    assert win.style().pixelMetric(QStyle.PM_DockWidgetSeparatorExtent, None, win) == SEPARATOR_PX >= 6
    gap = win.review_dock.geometry().top() - win.centralWidget().geometry().bottom() - 1
    assert gap == SEPARATOR_PX, gap  # the separator between the main view and the Review dock below it
    assert rp.zoom.parentWidget() is rp.zoom_host and win.centralWidget().layout().indexOf(win.plotter) >= 0
    # P on the same face moves the section only
    face = rp.face
    gp._on_pick(np.array([1000.0, 1040.0, 700.0]))
    assert rp.face is face
    # the camera turned below: P on the face keeps it; < > only steps to another surface on the ray (here none:
    # the scans on this face are one candidate)
    cam.position, cam.up = (1000.0, 1000.0, -1100.0), (0.0, 1.0, 0.0)
    gp._on_pick(np.array([1000.0, 1000.0, 700.0]))
    assert rp.face is face and len(rp.candidates) == 1
    from cloudet.ui.errors import UserError

    for step in (+1, -1):
        try:
            rp.cycle(step)
        except UserError as e:
            assert "candidate (1)" in str(e)
        else:
            raise AssertionError("< > moved with one surface on the ray")
    assert rp.face is face
    # the clouds were read whole: their block caches are built in the background, one at a time; the next
    # pick reads only the blocks it needs, and only the clouds whose shown points see the face
    import time as _time

    from cloudet.registration.block_cache import load_blocks
    from cloudet.registration.scans import scan_cloud_path

    t_end = _time.time() + 60
    while (rp._blocks_worker is not None or rp._blocks_queue) and _time.time() < t_end:
        APP.processEvents()
        _time.sleep(0.02)
    assert rp._blocks_worker is None and not rp._blocks_queue
    for sid in ("a", "b", "c"):
        assert load_blocks(root, sid, scan_cloud_path(root, sid)) is not None, sid
    assert set(rp.last_info["screen"]) == {"a", "b", "c"} - {rp.face.scan}
    rp._cache.clear()  # nothing held: the pick reads again
    rp.on_registration_changed()
    APP.processEvents()
    assert rp.face is not None and set(rp.last_info["read"].values()) == {"blocks"}, rp.last_info["read"]
    # a scan the adjustment left out: listed so, not drawn, not compared, counted in the legend
    left = "b" if rp.face.scan != "b" else "c"
    kept = ({"a", "b", "c"} - {left, rp.face.scan}).pop()
    original = win.registration_doc
    win.registration_doc = {**original, "excluded_scans": [left],
                   "transforms": {k: v for k, v in original["transforms"].items() if k != left}}
    win.scans_panel.ms_on_transforms_changed()
    t_end = _time.time() + 60
    while (rp.face is None or rp._recompute_queued) and _time.time() < t_end:
        APP.processEvents()
        _time.sleep(0.02)
    row = {t.topLevelItem(k).data(0, Qt.UserRole): t.topLevelItem(k) for k in range(t.topLevelItemCount())}
    assert row[left].text(3) == "left out (no position)"
    assert f"rv_scan_{left}" not in win.plotter.actors and f"rv_scan_{kept}" in win.plotter.actors
    assert rp.face is not None and left not in rp.gaps
    lines = [rp.legend_list.item(i).text() for i in range(rp.legend_list.count())]
    assert "no position (not compared): 1 scan" in lines and not any(x.startswith(f"{left}  ") for x in lines), lines
    win.registration_doc = original
    win.scans_panel.ms_on_transforms_changed()
    APP.processEvents()
    # a Registration row shows where it is (v2.3 B): its scans only, the camera on them; nothing selected: back
    reg = win.registration_panel
    cam_before = (tuple(cam.position), tuple(cam.focal_point))
    reg.rg_tabs.setCurrentIndex(0)
    st = reg.rg_scan_table
    row_c = next(i for i in range(st.rowCount()) if st.item(i, 0).data(Qt.UserRole) == "c")
    st.selectRow(row_c)
    APP.processEvents()
    shown_now = {n for n, act in win.plotter.actors.items() if n.startswith("rv_scan_")}
    assert shown_now == {"rv_scan_c"} and "rv_focus_note" in win.plotter.actors, shown_now
    assert (tuple(cam.position), tuple(cam.focal_point)) != cam_before
    st.clearSelection()
    APP.processEvents()
    assert {n for n in win.plotter.actors if n.startswith("rv_scan_")} == {"rv_scan_a", "rv_scan_b", "rv_scan_c"}
    assert "rv_focus_note" not in win.plotter.actors
    np.testing.assert_allclose(cam.position, cam_before[0]) and np.testing.assert_allclose(cam.focal_point, cam_before[1])
    reg.rg_tabs.setCurrentIndex(1)  # a cone: its point marked, its scans shown
    ct = reg.rg_cone_tree
    if ct.topLevelItemCount():
        ct.setCurrentItem(ct.topLevelItem(0))
        APP.processEvents()
        assert "rv_focus_pt0" in win.plotter.actors
        ct.clearSelection()
        APP.processEvents()
        assert "rv_focus_pt0" not in win.plotter.actors
    reg.rg_tabs.setCurrentIndex(0)
    # group keys do nothing in Register
    from PySide6.QtGui import QKeySequence, QShortcut

    keys = {QKeySequence("F"), QKeySequence("Backspace"), QKeySequence("M"), QKeySequence("V")}
    fired = [sc for sc in win.findChildren(QShortcut) if sc.key() in keys and sc.parent() is win]
    assert len(fired) == 4
    append, solo = win.append_cb.isChecked(), win.solo_cb.isChecked()
    for sc in fired:  # as the keys would (a window-level shortcut needs the window active)
        sc.activated.emit()
    APP.processEvents()
    assert (win.append_cb.isChecked(), win.solo_cb.isChecked()) == (append, solo)
    assert sorted(str(p.relative_to(root)) for p in (root / "scans").glob("*/groups/**/*") if p.is_file()) == groups_before
    assert [(g["id"], len(g["indices"])) for g in win.groups] == model_groups  # nor in the model
    # Register's layout (v2.3): the Registration dock runs the full height, Review lies under the view
    win.workspace_panel.reset_layout()
    APP.processEvents()
    assert win.corner(Qt.BottomRightCorner) == Qt.RightDockWidgetArea
    assert win.registration_dock.height() > 0.8 * win.centralWidget().height() + win.review_dock.height() * 0.8
    assert win.width() <= 1440 or win.review_dock.x() + win.review_dock.width() <= win.registration_dock.x() + 2
    # 40 % of the width for the tables, as far as Review keeps its minimum (1240 px: about 490 px)
    room = win.width() - win.review_dock.minimumSizeHint().width() - 8
    assert win.registration_dock.width() >= min(int(win.width() * 0.4), room) - 6
    # (whether Review's controls fit beside the tables at 1240 px is judged on a Mac, in a real window: Qt
    # offscreen's fonts are wider, docs/getting-started.md)
    # Mark as before
    win.workspace_panel._ws_set("mark", confirm=False)
    APP.processEvents()
    assert win.corner(Qt.BottomRightCorner) == Qt.BottomDockWidgetArea
    assert gp.pick_card.isVisible() and gp.group_list_box.isVisible() and not rp.scan_list.isVisible()
    assert not any(str(n).startswith("rv_") for n in win.plotter.actors)
    shown = {n for n, act in win.plotter.actors.items() if hasattr(act, "GetVisibility") and act.GetVisibility()}
    assert mark_shown <= shown, mark_shown - shown  # what Register hid is shown again
    assert np.allclose(win.plotter.camera.position, mark_camera)  # and the camera is back
    assert not win.errors, win.errors


def pytest_approx(value, tol):
    class _Near:
        def __eq__(self, other):
            return abs(other - value) <= tol

        def __repr__(self):
            return f"{value} ± {tol}"
    return _Near()


def measure_named_face(tmp: Path) -> None:
    """Measure (stage 1, §2–§3): P on the overlaid scans picks the face on every scan, whichever scan's point
    is pressed; saved under a name it becomes a group of that name in measure/<scan>/ (a fitted plane) and
    faces.json maps the name to them; the name is a choice of the steps, merged over its scans with the
    registration's covariance, saved in the recipe by name; picked and saved again, the steps using it are
    recomputed; renamed and deleted, its groups follow."""
    import json

    from cloudet.registration.named_faces import load_faces

    root = _pair_project(tmp, dz_b=0.0)
    before = sorted((root / "measure").glob("*/groups/*.json"))
    win = _window(root)
    win.show()
    gp, rv, fp, rp = win.groups_panel, win.review_panel, win.faces_panel, win.reduction_panel
    win.workspace_panel._ws_set("measure", confirm=False)
    APP.processEvents()
    assert win.workspace == "measure" and win.phase == "measure" and rv.active()
    t = rv.scan_list
    for k in range(t.topLevelItemCount()):
        t.topLevelItem(k).setCheckState(0, Qt.Checked)
    APP.processEvents()
    assert rv.shown() == ["a", "b", "c"] and {"rv_scan_a", "rv_scan_b", "rv_scan_c"} <= set(win.plotter.actors)
    cam = win.plotter.camera
    cam.focal_point, cam.position, cam.up = (1000.0, 1000.0, 700.0), (1000.0, 1000.0, 2500.0), (0.0, 1.0, 0.0)
    gp._on_pick(np.array([1000.0, 1000.0, 700.0]))  # P: no group is made by the pick itself
    assert rv.face is not None and set([rv.face.scan, *rv.face.regions]) == {"a", "b", "c"}
    assert sorted((root / "measure").glob("*/groups/*.json")) == before

    assert list(fp.pending) == ["G0"]  # P made a face, not saved yet (as Mark's P makes a group)
    fp.tree.topLevelItem(0).setText(0, "Top")  # renamed in the tree (double-click), as in Mark
    assert list(fp.pending) == ["Top"]
    win.groups_panel._save_all()  # Ctrl+S
    APP.processEvents()
    assert not win.errors, win.errors
    faces = load_faces(root)
    assert [(m.scan, m.phase, m.group) for m in faces.faces["Top"]] == [(s, "measure", "Top") for s in "abc"] or \
        sorted((m.scan, m.phase, m.group) for m in faces.faces["Top"]) == [(s, "measure", "Top") for s in "abc"]
    for sid in "abc":
        docs = [json.loads(f.read_text()) for f in (root / "measure" / sid / "groups").glob("group_*.json")]
        (doc,) = [d for d in docs if d["name"] == "Top"]
        pl = doc["fit"]["planes"][0]
        assert pl["n_points"] > 1000 and pl["mad_sigma_mm"] < 0.05, pl
    assert not win.model.dirty_sids(phase="measure")
    names = [fp.tree.topLevelItem(i).text(0) for i in range(fp.tree.topLevelItemCount())]
    assert names == ["Top"], names

    # the name is a choice of the steps; bound, it is the GLS merge over a, b and c
    _choose(rp.rd_bind_combo, "face:Top:0")
    rp._reduction_bind_active()
    assert "Top_p0" in win.reduction.ids()  # group_plane, as f1682aa (D94)
    spec = win.reduction.to_recipe()["faces"]["Top_p0"]
    assert spec["face"] == "Top" and sorted(o["scan"] for o in spec["scans"]) == ["a", "b", "c"]
    plane = win.reduction.plane("Top_p0")
    assert abs(abs(plane.normal[2]) - 1.0) < 1e-3 and abs(abs(plane.d) - 700.0) < 0.05
    win.across_scans_panel.run_steps()
    rows = {win.across_scans_panel.table.item(i, 0).text(): win.across_scans_panel.table.item(i, 2).text()
            for i in range(win.across_scans_panel.table.rowCount())}
    assert "merged 3" in rows["Top_p0"], rows
    rp.reduction_save_unsaved()
    saved = json.loads((root / "reduction" / "recipe.json").read_text())
    assert saved["version"] == 3 and saved["faces"]["Top_p0"]["face"] == "Top"

    # picked and saved again (b only now, a and c unchecked): the steps using it are recomputed
    for k in range(t.topLevelItemCount()):
        if t.topLevelItem(k).data(0, Qt.UserRole) != "b":
            t.topLevelItem(k).setCheckState(0, Qt.Unchecked)
    APP.processEvents()
    rv._set_face(None, {})
    gp._on_pick(np.array([1000.0, 1000.0, 700.0]))
    assert rv.face is not None and rv.face.scan == "b" and not rv.face.regions
    fp.save_pick("Top")
    assert [m.scan for m in load_faces(root).faces["Top"]] == ["b"]
    assert not any(json.loads(f.read_text())["name"] == "Top" for f in (root / "measure" / "a" / "groups").glob("group_*.json"))
    assert [o["scan"] for o in win.reduction.to_recipe()["faces"]["Top_p0"]["scans"]] == ["b"]
    assert win.across_scans_panel.result is None  # the 1σ table was of the old face

    # renamed: faces.json, the group and the steps follow; deleted: the name and its group go
    fp.rename("Top", "Upper")
    assert load_faces(root).names() == ["Upper"] and win.reduction.to_recipe()["faces"]["Top_p0"]["face"] == "Upper"
    assert any(json.loads(f.read_text())["name"] == "Upper" for f in (root / "measure" / "b" / "groups").glob("group_*.json"))
    fp.delete("Upper")
    assert load_faces(root).names() == []
    assert sorted((root / "measure").glob("*/groups/*.json")) == before
    assert not win.errors, win.errors


def measure_like_mark(tmp: Path) -> None:
    """Stage 3: Measure's Browser and keys are Mark's. The Faces tree has Mark's columns, the PICK (Mode, Show
    only active) and DEPTH cards are there, the Scans tab holds the scans to overlay. With the keys (the
    window's shortcuts): P makes a face not saved yet (*), Ctrl+S saves it, the tree renames it; M then P adds
    a scan's pick to it; F merges it (1σ, χ²); V shows only it; selecting it shows its scans' differences in
    Review; Backspace deletes it."""
    from PySide6.QtGui import QShortcut

    from cloudet.registration.named_faces import load_faces

    root = _pair_project(tmp, dz_b=0.0)
    win = _window(root)
    win.show()
    gp, rv, fp = win.groups_panel, win.review_panel, win.faces_panel
    win.workspace_panel._ws_set("measure", confirm=False)
    APP.processEvents()

    def key(seq):
        hit = [k for k in win.findChildren(QShortcut) if k.key().toString() == seq]
        assert hit, seq
        hit[0].activated.emit()
        APP.processEvents()

    # the Browser as Mark's
    mark_cols = [win.tree.headerItem().text(i) for i in range(win.tree.columnCount())]
    assert [fp.tree.headerItem().text(i) for i in range(fp.tree.columnCount())] == mark_cols
    # stage 5: Mark's PICK and DEPTH cards as one row (Mode, Show only active, < depth >)
    assert not gp.pick_card.isVisibleTo(win) and not gp.depth_card.isVisibleTo(win) and not gp.group_list_box.isVisibleTo(win)
    assert fp.pick_row.isVisibleTo(win) and fp.new_cb.isVisibleTo(win) and fp.solo_cb.isVisibleTo(win)
    assert fp.depth_prev.isVisibleTo(win) and fp.depth_next.isVisibleTo(win)
    shown = [fp.tabs.tabText(i) for i in range(fp.tabs.count()) if fp.tabs.isTabVisible(i)]
    assert fp.tabs.currentIndex() == 0 and shown == ["Groups", "Scans"]  # Register's Objects, Reference points hidden
    assert fp.scans_page.isAncestorOf(rv.scan_list)
    texts = {b.text() for b in fp.box.findChildren(__import__("PySide6.QtWidgets", fromlist=["QPushButton"]).QPushButton)}
    assert {"Fit", "Fit All", "From stickers…", "Delete", "Save All"} <= texts

    t = rv.scan_list
    for k in range(t.topLevelItemCount()):  # a and b overlaid (Scans tab); c later
        t.topLevelItem(k).setCheckState(0, Qt.Checked if t.topLevelItem(k).data(0, Qt.UserRole) in ("a", "b") else Qt.Unchecked)
    APP.processEvents()
    cam = win.plotter.camera
    cam.focal_point, cam.position, cam.up = (1000.0, 1000.0, 700.0), (1000.0, 1000.0, 2500.0), (0.0, 1.0, 0.0)
    gp._on_pick(np.array([1000.0, 1000.0, 700.0]))  # P
    assert list(fp.pending) == ["G0"] and set(fp.pending["G0"]) == {"a", "b"}
    assert fp.tree.topLevelItem(0).text(0) == "G0 *" and fp.tree.topLevelItem(0).text(3) == "not saved"
    assert win.plotter.actors.get("faces_layer") is not None  # the face picked, drawn over the view
    key("Ctrl+S")
    assert load_faces(root).names() == ["G0"] and not fp.pending
    fp.tree.topLevelItem(0).setText(0, "Top")  # double-click rename: kept until Save All (as Mark's, D87)
    assert load_faces(root).names() == ["G0"] and fp.tree.topLevelItem(0).text(0) == "Top *"
    key("Ctrl+S")
    assert load_faces(root).names() == ["Top"]

    # M: the next pick joins the selected face (here: scan c's pick, c now overlaid)
    for k in range(t.topLevelItemCount()):
        t.topLevelItem(k).setCheckState(0, Qt.Checked)
    APP.processEvents()
    fp.tree.setCurrentItem(fp.tree.topLevelItem(0))
    assert fp.selected_name == "Top"
    key("M")
    assert win.append_cb.isChecked()
    rv._set_face(None, {})
    gp._on_pick(np.array([1000.0, 1000.0, 700.0]))
    assert list(fp.pending) == ["Top"] and set(fp.pending["Top"]) == {"a", "b", "c"}
    key("M")
    key("Ctrl+S")
    assert sorted(m.scan for m in load_faces(root).faces["Top"]) == ["a", "b", "c"]

    # F: merged over a, b, c; V: only the selected face; selecting it: its differences in Review
    fp.tree.setCurrentItem(fp.tree.topLevelItem(0))
    key("F")
    row = fp.tree.topLevelItem(0)
    p0 = row.child(0)  # the group's planes are its children (f1682aa): p0 the merge over a, b, c
    assert row.childCount() == 1 and p0.text(0) == "p0" and "1σ" in p0.text(3) and "χ²" in p0.text(3), p0.text(3)
    assert p0.text(1).startswith("n=(") and "d=" in p0.text(1)
    assert rv.face is not None and set(rv.gaps) >= {"a", "b", "c"}  # shown in Review
    key("V")
    assert win.solo_cb.isChecked() and not any(n.startswith("rv_scan_") for n in win.plotter.actors)
    assert win.plotter.actors.get("faces_layer") is not None
    key("V")
    assert "rv_scan_a" in win.plotter.actors

    # < >: the last pick replaced (as Mark's)
    rv._set_face(None, {})
    gp._on_pick(np.array([1000.0, 1000.0, 700.0]))
    assert "G0" in fp.pending
    before = fp.pending["G0"]
    if len(rv.candidates) > 1:
        gp._cycle_pick_depth(+1)
        assert "G0" in fp.pending and fp.pending["G0"] is not before and "G1" not in fp.pending
    fp.tree.setCurrentItem(next(fp.tree.topLevelItem(i) for i in range(fp.tree.topLevelItemCount())
                                if fp.tree.topLevelItem(i).text(0) == "G0 *"))
    key("Backspace")  # a face not saved: dropped
    assert "G0" not in fp.pending

    fp.tree.setCurrentItem(fp.tree.topLevelItem(0))
    key("Backspace")  # the saved face: marked deleted, written at Save All (D87)
    assert load_faces(root).names() == ["Top"] and "deleted" in fp.tree.topLevelItem(0).text(3)
    key("Ctrl+S")
    assert load_faces(root).names() == [] and fp.tree.topLevelItemCount() == 0
    assert not win.errors, win.errors


def measure_holds_until_save(tmp: Path) -> None:
    """Stage 3 follow-up (D87, review): a saved face's deletion and renaming are kept until Save All, as Mark's;
    M then P on the face shown in Review adds the scan (no reset needed); the join keeps the face's other
    planes (a Mark plane); a rename with a join pending saves one face, not two; Add scans (project_changed in
    the same project) keeps the unsaved faces; closing asks."""
    from PySide6.QtWidgets import QMessageBox

    import cloudet.ui.scans_panel as sp
    from cloudet.registration.named_faces import FaceMember, load_faces, save_faces

    root = _pair_project(tmp, dz_b=0.0)
    win = _window(root)
    win.show()
    gp, rv, fp = win.groups_panel, win.review_panel, win.faces_panel
    win.workspace_panel._ws_set("measure", confirm=False)
    APP.processEvents()
    t = rv.scan_list
    for k in range(t.topLevelItemCount()):
        t.topLevelItem(k).setCheckState(0, Qt.Checked if t.topLevelItem(k).data(0, Qt.UserRole) in ("a", "b") else Qt.Unchecked)
    APP.processEvents()
    cam = win.plotter.camera
    cam.focal_point, cam.position, cam.up = (1000.0, 1000.0, 700.0), (1000.0, 1000.0, 2500.0), (0.0, 1.0, 0.0)
    gp._on_pick(np.array([1000.0, 1000.0, 700.0]))
    fp.tree.topLevelItem(0).setText(0, "Top")
    win.groups_panel._save_all()
    # the face also holds Mark's plane of a (as a stage-2 name could)
    save_faces(root, load_faces(root).with_member("Top", FaceMember("a", "register", "G0", 0, "")))
    fp.refresh()
    win.signals.notify(win.signals.project_changed)  # Add scans: the same project, nothing unsaved lost
    for k in range(t.topLevelItemCount()):
        t.topLevelItem(k).setCheckState(0, Qt.Checked)
    APP.processEvents()
    fp.tree.setCurrentItem(fp.tree.topLevelItem(0))  # Top shown in Review
    APP.processEvents()
    win.append_cb.setChecked(True)
    gp._on_pick(np.array([1000.0, 1000.0, 700.0]))  # M + P on the face shown (no reset)
    win.append_cb.setChecked(False)
    assert set(fp.pending.get("Top", {})) == {"a", "b", "c"}, fp.pending
    win.signals.notify(win.signals.project_changed)
    assert "Top" in fp.pending  # kept
    fp.tree.topLevelItem(0).setText(0, "Top2")  # renamed with the join pending: nothing written yet
    assert load_faces(root).names() == ["Top"] and fp.tree.topLevelItem(0).text(0) == "Top2 *"
    asked = []
    sp.QMessageBox.exec = lambda self: (asked.append(self.text()), QMessageBox.Cancel)[1]
    assert not win.scans_panel.confirm_close() and asked and "Top2" in asked[0]  # closing asks
    win.groups_panel._save_all()
    faces = load_faces(root)
    assert faces.names() == ["Top2"]  # one face, renamed and joined
    assert sorted(m.key for m in faces.faces["Top2"]) == sorted(
        [("a", "measure", "Top2", 0), ("b", "measure", "Top2", 0), ("c", "measure", "Top2", 0), ("a", "register", "G0", 0)])
    # deleted: kept until Save All, Backspace again keeps it
    fp.tree.setCurrentItem(fp.tree.topLevelItem(0))
    gp._delete_active()
    assert load_faces(root).names() == ["Top2"] and "deleted" in fp.tree.topLevelItem(0).text(3)
    gp._delete_active()
    assert fp.unsaved() == []
    gp._delete_active()
    assert fp.unsaved() == ["Top2 (deleted)"]
    win.groups_panel._save_all()
    assert load_faces(root).names() == [] and fp.tree.topLevelItemCount() == 0
    assert win.scans_panel.confirm_close()  # nothing unsaved: no question
    assert not win.errors, win.errors


def measure_cycle_after_save(tmp: Path) -> None:
    """< > after Save All replace the last face made, as Mark's < > replace the last group made even when it
    is saved: the face is not saved again until the next Save All, no second face is made; a join (M) saved
    and then replaced is the face before the join with the new pick (not the joined face)."""
    from cloudet.registration.named_faces import load_faces
    from cloudet.registration.propagate import load_pose_covariance

    root = _pair_project(tmp, dz_b=0.0, lower=True)
    T = load_pose_covariance(root).transforms
    win = _window(root)
    win.show()
    gp, rv, fp = win.groups_panel, win.review_panel, win.faces_panel
    win.workspace_panel._ws_set("measure", confirm=False)
    APP.processEvents()

    def heights(name):  # each scan's saved group of the face: the median height of its points (registered)
        out = {}
        for sid, m in fp._saved_members(name).items():
            out[sid] = round(float(np.median((m.points @ T[sid][:3, :3].T + T[sid][:3, 3])[:, 2])))
        return out

    t = rv.scan_list

    def show(scans):
        for k in range(t.topLevelItemCount()):
            t.topLevelItem(k).setCheckState(0, Qt.Checked if t.topLevelItem(k).data(0, Qt.UserRole) in scans else Qt.Unchecked)
        APP.processEvents()

    show("ab")
    cam = win.plotter.camera
    cam.focal_point, cam.position, cam.up = (1000.0, 1000.0, 700.0), (1000.0, 1000.0, 2500.0), (0.0, 1.0, 0.0)
    gp._on_pick(np.array([1000.0, 1000.0, 700.0]))  # P: the nearest surface, z = 700
    assert len(rv.candidates) == 2, rv.candidates
    win.groups_panel._save_all()
    assert load_faces(root).names() == ["G0"] and heights("G0") == {"a": 700, "b": 700}

    gp._cycle_pick_depth(+1)  # > after the save: G0 replaced by the face under it, not saved yet, no G1
    assert list(fp.pending) == ["G0"] and fp.unsaved() == ["G0 (picked)"]
    assert heights("G0") == {"a": 700, "b": 700}  # nothing written until Save All
    win.groups_panel._save_all()
    assert load_faces(root).names() == ["G0"] and heights("G0") == {"a": 600, "b": 600}
    gp._cycle_pick_depth(-1)  # < : back to z = 700, again after a save
    win.groups_panel._save_all()
    assert load_faces(root).names() == ["G0"] and heights("G0") == {"a": 700, "b": 700}

    # a join saved, then replaced: the face before the join (a, b at 700) with the new pick (c at 600)
    show("c")
    fp.tree.setCurrentItem(fp.tree.topLevelItem(0))
    APP.processEvents()
    win.append_cb.setChecked(True)
    rv._set_face(None, {})
    gp._on_pick(np.array([1000.0, 1000.0, 700.0]))  # M + P: c's pick at 700 joins G0
    win.groups_panel._save_all()
    assert heights("G0") == {"a": 700, "b": 700, "c": 700}
    gp._cycle_pick_depth(+1)
    win.groups_panel._save_all()
    win.append_cb.setChecked(False)
    assert load_faces(root).names() == ["G0"]
    assert heights("G0") == {"a": 700, "b": 700, "c": 600}  # the join undone, then made again with c at 600

    # a face deleted after the save: < > make a new face (as Mark's, the group gone)
    fp.tree.setCurrentItem(fp.tree.topLevelItem(0))
    gp._delete_active()
    win.groups_panel._save_all()
    assert load_faces(root).names() == []
    show("ab")
    rv._set_face(None, {})
    gp._on_pick(np.array([1000.0, 1000.0, 700.0]))
    gp._cycle_pick_depth(+1)
    assert list(fp.pending) == ["G0"]
    assert not win.errors, win.errors


def _measure_window(root: Path, scans="ab"):
    win = _window(root)
    win.show()
    win.workspace_panel._ws_set("measure", confirm=False)
    APP.processEvents()
    _show_scans(win, scans)
    cam = win.plotter.camera
    cam.focal_point, cam.position, cam.up = (1000.0, 1000.0, 700.0), (1000.0, 1000.0, 2500.0), (0.0, 1.0, 0.0)
    return win


def _show_scans(win, scans) -> None:
    t = win.review_panel.scan_list
    for k in range(t.topLevelItemCount()):
        t.topLevelItem(k).setCheckState(0, Qt.Checked if t.topLevelItem(k).data(0, Qt.UserRole) in scans else Qt.Unchecked)
    APP.processEvents()


def _group_rows(fp) -> dict:
    """The Groups tree: shown name → [its plane rows' names]."""
    t = fp.tree
    return {t.topLevelItem(i).text(0): [t.topLevelItem(i).child(j).text(0) for j in range(t.topLevelItem(i).childCount())]
            for i in range(t.topLevelItemCount())}


def _select(fp, shown: str, plane: int | None = None):
    t = fp.tree
    top = next(t.topLevelItem(i) for i in range(t.topLevelItemCount()) if t.topLevelItem(i).text(0) == shown)
    item = top if plane is None else next(top.child(j) for j in range(top.childCount()) if top.child(j).text(0) == f"p{plane}")
    t.setCurrentItem(item)
    APP.processEvents()
    return item


def measure_groups_browser(tmp: Path) -> None:
    """Stage 4: Measure's Browser is the single-scan one's (f1682aa): the Groups tab (the GROUPS tree's columns,
    its buttons in f1682aa's order and From stickers… last, Mark's keys), the Scans tab; Residuals is the first
    right dock. P → G0 over two scans, renamed, saved, read again in a new window; a second group merged into
    it; a scan left out in the detail row (kept until Save All, recorded in faces.json, its group kept);
    Register's names not shown; the Residuals map of p0 after Fit; a rectangle on it gives p1, saved as each
    scan's plane 1 and imported into the steps as Top_p1; the Review dock shows the scans' differences; the
    Scans tab shows and hides a scan."""
    import json

    from PySide6.QtGui import QShortcut

    from cloudet.registration.named_faces import FaceMember, face_spec, load_faces, save_faces

    root = _pair_project(tmp, dz_b=0.0)
    # a Register name (Mark's plane of a only): Measure's tree does not show it, the file keeps it
    save_faces(root, load_faces(root).with_member("floor28", FaceMember("a", "register", "G0", 0, "")))
    win = _measure_window(root, "ab")
    gp, rv, fp, rp = win.groups_panel, win.review_panel, win.faces_panel, win.reduction_panel

    # the Browser as f1682aa's
    shown = [fp.tabs.tabText(i) for i in range(fp.tabs.count()) if fp.tabs.isTabVisible(i)]
    assert shown == ["Groups", "Scans"] and fp.tabs.currentIndex() == 0
    assert [fp.tree.headerItem().text(i) for i in range(fp.tree.columnCount())] == ["name", "geometry", "points", "quality"]
    assert [b.text() for b in fp.buttons] == ["Fit", "Fit All", "Merge", "Delete", "Load All", "Clear", "From stickers…",
                                             "Save All"]
    grid = fp.fit_btn.parentWidget().layout().itemAt(2).layout()  # header, tree, the buttons' grid
    pos = {grid.itemAt(i).widget().text(): grid.getItemPosition(i)[:2] for i in range(grid.count())}
    assert pos == {"Fit": (0, 0), "Fit All": (0, 1), "Merge": (0, 2), "Delete": (0, 3), "Load All": (1, 0),
                   "Clear": (1, 1), "From stickers…": (1, 2), "Save All": (1, 3)}, pos  # two rows (stage 5)
    keys = {k.key().toString() for k in win.findChildren(QShortcut)}  # Mark's keys (P: VTK's point picking)
    assert {"M", "F", "V", "Backspace", "Ctrl+S"} <= keys, keys
    assert {"<", ">"} <= set(win.plotter.iren._key_press_event_callbacks)  # < > ride VTK's key path
    assert fp.pick_row.isVisibleTo(win) and not gp.pick_card.isVisibleTo(win) and not gp.depth_card.isVisibleTo(win)
    assert win.measure_uv_dock.isVisibleTo(win) and win.measure_uv_dock.windowTitle() == "Residuals"
    assert "floor28" not in _group_rows(fp)

    # P → G0 over a and b; renamed; Save All; read again in a new window
    gp._on_pick(np.array([1000.0, 1000.0, 700.0]))
    assert _group_rows(fp) == {"G0 *": ["p0"]} and set(fp.pending["G0"]) == {"a", "b"}
    assert fp.tree.topLevelItem(0).text(1) == "2 scans"
    fp.tree.topLevelItem(0).setText(0, "Top")
    win.groups_panel._save_all()
    assert load_faces(root).names() == ["Top", "floor28"] and _group_rows(fp) == {"Top": ["p0"]}
    win.close()
    APP.processEvents()
    win = _measure_window(root, "c")
    gp, rv, fp, rp = win.groups_panel, win.review_panel, win.faces_panel, win.reduction_panel
    assert _group_rows(fp) == {"Top": ["p0"]}
    # a second group (c only), then Merge: one group over a, b, c (written at Save All)
    gp._on_pick(np.array([1000.0, 1000.0, 700.0]))
    assert set(fp.pending["G0"]) == {"c"}  # one past the highest G number in use (Top's G0 was renamed; D90)
    gp._on_pick(np.array([1000.0, 1000.0, 700.0]))  # another P, not saved: the next number
    assert list(fp.pending) == ["G0", "G1"]
    fp.tree.setCurrentItem(fp.tree.topLevelItem(2))
    fp.delete_selected()  # not saved: dropped
    assert list(fp.pending) == ["G0"]
    win.groups_panel._save_all()
    _select(fp, "Top")  # the current row: its group keeps its name
    for i in range(fp.tree.topLevelItemCount()):
        fp.tree.topLevelItem(i).setSelected(True)
    fp.merge_selected()
    assert fp.unsaved() == ["Top (picked)", "G0 (deleted)"], fp.unsaved()
    win.groups_panel._save_all()
    faces = load_faces(root)
    assert faces.names() == ["Top", "floor28"] and sorted(m.scan for m in faces.faces["Top"]) == ["a", "b", "c"]
    assert faces.faces["floor28"][0].phase == "register"  # Register's name kept in the file

    # the detail row: Top's scans, checked; c left out (kept until Save All), recorded, its group kept
    _show_scans(win, "abc")
    _select(fp, "Top")
    assert fp.fit_card.isVisibleTo(win) and fp.scan_checks.isEnabled() and not fp.fit_reason.isVisibleTo(win)
    items = {fp.scan_checks.item(i).data(Qt.UserRole): fp.scan_checks.item(i) for i in range(fp.scan_checks.count())}
    assert set(items) == {"a", "b", "c"} and all(it.checkState() == Qt.Checked for it in items.values())
    items["c"].setCheckState(Qt.Unchecked)
    assert fp.unsaved() == ["Top (scans left out)"] and load_faces(root).setting("Top", "excluded_scans") is None
    assert fp.tree.topLevelItem(0).text(1) == "2 scans (1 left out)"
    win.groups_panel._save_all()
    faces = load_faces(root)
    assert faces.setting("Top", "excluded_scans") == ["c"] and "c" in {m.scan for m in faces.faces["Top"]}
    assert [o["scan"] for o in face_spec(faces, "Top")["scans"]] == ["a", "b"]
    assert any(json.loads(f.read_text())["name"] == "Top" for f in (root / "measure" / "c" / "groups").glob("group_*.json"))

    # Fit: p0 merged over a and b; its Residuals map over their points
    _select(fp, "Top")
    fp.fit_selected()
    _select(fp, "Top", 0)
    p0 = fp.tree.topLevelItem(0).child(0)
    assert "1σ" in p0.text(3) and p0.text(1).startswith("n=("), p0.text(3)
    mr = win.residuals_panel
    assert mr.data is not None and mr.data["scans"] == ["a", "b"] and mr.data["uv"]["n_used"] > 1000, mr.message
    assert mr._img.image is not None and "Top/p0" in mr.meta_label.text()
    # the Review dock: the scans' differences on the selected group
    assert rv.face is not None and len(rv.gaps) >= 2, (rv.message, list(rv.gaps))

    # a rectangle on the map (u < centre): p1, kept until Save All; saved as each scan's plane 1
    lo, hi = mr.data["uv_basis"]["lo"], mr.data["uv_basis"]["hi"]
    k = mr.refit_rect(float(lo[0]), float((lo[0] + hi[0]) / 2), float(lo[1]), float(hi[1]))
    assert k == 1 and _group_rows(fp) == {"Top *": ["p0", "p1"]} and fp.unsaved() == ["Top/p1 (new plane)"]
    win.groups_panel._save_all()
    faces = load_faces(root)
    assert faces.setting("Top", "planes") == {"1": {"scans": ["a", "b"], "stickers": []}}
    for sid in "ab":
        (doc,) = [d for d in (json.loads(f.read_text()) for f in (root / "measure" / sid / "groups").glob("group_*.json"))
                  if d["name"] == "Top"]
        assert sorted(p["plane_index"] for p in doc["fit"]["planes"]) == [0, 1], doc["fit"]["planes"]
        p1 = next(p for p in doc["fit"]["planes"] if p["plane_index"] == 1)
        assert 0.3 < p1["n_points"] / next(p for p in doc["fit"]["planes"] if p["plane_index"] == 0)["n_points"] < 0.7
    assert _group_rows(fp) == {"Top": ["p0", "p1"]}
    _select(fp, "Top")
    fp.fit_selected()
    assert "1σ" in fp.tree.topLevelItem(0).child(1).text(3)
    # the steps: Top's planes as Top_p0, Top_p1 (f1682aa's G6_p1)
    keys = [rp.rd_bind_combo.itemData(i) for i in range(rp.rd_bind_combo.count())]
    assert "face:Top:0" in keys and "face:Top:1" in keys, keys
    _choose(rp.rd_bind_combo, "face:Top:1")
    rp._reduction_bind_active()
    assert "Top_p1" in win.reduction.ids()
    plane = win.reduction.plane("Top_p1")
    assert abs(abs(plane.normal[2]) - 1.0) < 1e-3 and abs(abs(plane.d) - 700.0) < 0.05
    assert win.reduction.to_recipe()["faces"]["Top_p1"]["plane"] == 1
    # deleting p1 (Backspace on its row): written at Save All, the steps keep their face as it was
    _select(fp, "Top", 1)
    fp.delete_selected()
    assert fp.unsaved() == ["Top/p1 (deleted)"]
    win.groups_panel._save_all()
    assert load_faces(root).setting("Top", "planes") is None and _group_rows(fp) == {"Top": ["p0"]}

    # the Scans tab: c shown and hidden
    _show_scans(win, "ab")
    assert "rv_scan_c" not in win.plotter.actors and "rv_scan_a" in win.plotter.actors
    _show_scans(win, "abc")
    assert "rv_scan_c" in win.plotter.actors
    # Clear empties the tree (nothing deleted), Load All reads it again
    fp.clear_all()
    assert _group_rows(fp) == {} and load_faces(root).names() == ["Top", "floor28"]
    fp.load_all()
    assert _group_rows(fp) == {"Top": ["p0"]}
    assert not win.errors, win.errors


def measure_groups_one_scan(tmp: Path) -> None:
    """Stage 4 on a project of one scan, never registered: P → G0, Save All, Fit, its Residuals map, a rectangle
    → p1, saved, fitted, imported into the steps as G0_p1."""
    from cloudet.registration.named_faces import load_faces

    proj, ply = _single_project(tmp, _floor_and_wall(np.random.default_rng(5)))
    win = _window(proj, ply)
    win.show()
    gp, rv, fp, rp = win.groups_panel, win.review_panel, win.faces_panel, win.reduction_panel
    win.workspace_panel._ws_set("measure", confirm=False)
    APP.processEvents()
    _show_scans(win, [ONE])
    cam = win.plotter.camera
    cam.focal_point, cam.position, cam.up = (100.0, 100.0, 0.0), (100.0, 100.0, 1500.0), (0.0, 1.0, 0.0)
    gp._on_pick(np.array([100.0, 100.0, 0.0]))
    assert _group_rows(fp) == {"G0 *": ["p0"]}, _group_rows(fp)
    win.groups_panel._save_all()
    _select(fp, "G0")
    fp.fit_selected()
    _select(fp, "G0", 0)
    mr = win.residuals_panel
    assert mr.data is not None and mr.data["scans"] == [ONE], mr.message
    lo, hi = mr.data["uv_basis"]["lo"], mr.data["uv_basis"]["hi"]
    mr.refit_rect(float(lo[0]), float(hi[0]), float(lo[1]), float((lo[1] + hi[1]) / 2))
    win.groups_panel._save_all()
    assert load_faces(proj).setting("G0", "planes") == {"1": {"scans": [ONE], "stickers": []}}
    _select(fp, "G0")
    fp.fit_selected()
    _choose(rp.rd_bind_combo, "face:G0:1")
    rp._reduction_bind_active()
    assert "G0_p1" in win.reduction.ids() and abs(abs(win.reduction.plane("G0_p1").normal[2]) - 1.0) < 1e-3
    assert not win.errors, win.errors


def measure_layout_and_colours(tmp: Path) -> None:
    """Stage 5: in Measure, Review is a tab of the right docks (Residuals first; no bottom dock), in Register it
    stays the bottom band; Add scans is Mark's only. The view coloured by plane (each group's planes in their
    colours, the tree's swatches; the clouds grey) or by scan (the Scans tab's colours). The FIT card sets what
    Fit uses on a group not saved yet (greyed, with its reason, when nothing is selected or the group is
    deleted). P → F: the plane fitted and its Residuals map shown without Save All; the same fit after Save All."""
    from PySide6.QtWidgets import QDockWidget

    from cloudet.registration.named_faces import load_faces
    from cloudet.ui.faces_panel import CLOUD_GREY, COLOUR_SCANS, LAYER_ACTOR, SELECTED_COLOUR

    root = _pair_project(tmp, dz_b=0.0)
    win = _measure_window(root, "ab")
    gp, rv, fp, mr = win.groups_panel, win.review_panel, win.faces_panel, win.residuals_panel
    ws = win.workspace_panel

    # the docks: Measure's right tabs, no bottom dock; Register's Review band at the bottom
    right = [win.measure_uv_dock, win.review_dock, win.reduction_dock, win.measure_dock]
    assert all(win.dockWidgetArea(d) == Qt.RightDockWidgetArea and d.isVisibleTo(win) for d in right)
    assert set(win.tabifiedDockWidgets(win.measure_uv_dock)) >= set(right[1:])
    assert not [d for d in win.findChildren(QDockWidget)
                if d.isVisibleTo(win) and win.dockWidgetArea(d) == Qt.BottomDockWidgetArea]
    assert rv.body_split.orientation() == Qt.Vertical  # the zoomed view above the map in a tall dock
    assert not ws.ws_add_btn.isVisibleTo(win) and not ws.ws_bar.isVisibleTo(win)  # Add scans: Mark's only
    ws._ws_set("register", confirm=False)
    APP.processEvents()
    assert win.dockWidgetArea(win.review_dock) == Qt.BottomDockWidgetArea and win.review_dock.isVisibleTo(win)
    assert rv.body_split.orientation() == Qt.Horizontal and not ws.ws_add_btn.isVisibleTo(win)
    ws._ws_set("mark", confirm=False)
    APP.processEvents()
    assert ws.ws_add_btn.isVisibleTo(win) and win.scans_panel.ms_add_files_act.isVisible()
    ws._ws_set("measure", confirm=False)
    APP.processEvents()
    assert not win.scans_panel.ms_add_files_act.isVisible()
    assert win.dockWidgetArea(win.review_dock) == Qt.RightDockWidgetArea
    _show_scans(win, "ab")

    # the FIT card with nothing selected: greyed, with its reason
    assert fp.fit_card.isVisibleTo(win) and fp.fit_reason.isVisibleTo(win) and not fp.delta_spin.isEnabled()
    # P → G0 (not saved); its FIT card set: surface error 120 µm; F fits it as it is, the map shown, nothing written
    gp._on_pick(np.array([1000.0, 1000.0, 700.0]))
    assert _group_rows(fp) == {"G0 *": ["p0"]} and not load_faces(root).names()
    assert fp.delta_spin.isEnabled() and fp.scan_checks.isEnabled() and not fp.fit_reason.isVisibleTo(win)
    fp.delta_spin.setValue(120.0)
    assert fp.edits == {"G0": {"face_sigma_mm": 0.12, "llp": "position"}}
    fp.fit_selected()
    unsaved = fp.fits[("G0", 0)]
    assert unsaved.get("unsaved") and unsaved["face_sigma_mm"] == 0.12 and "error" not in unsaved, unsaved
    _select(fp, "G0 *", 0)
    assert mr.data is not None and sorted(mr.data["scans"]) == ["a", "b"], mr.message  # without Save All
    assert "not saved" in fp.tree.topLevelItem(0).child(0).text(3)
    assert not load_faces(root).names()
    # saved, then fitted again: the same plane and 1σ (Fit before Save All is the same computation)
    win.groups_panel._save_all()
    assert load_faces(root).setting("G0", "face_sigma_mm") == 0.12
    _select(fp, "G0")
    fp.fit_selected()
    saved = fp.fits[("G0", 0)]
    assert not saved.get("unsaved")
    assert np.allclose(saved["normal"], unsaved["normal"], atol=1e-9) and abs(saved["d"] - unsaved["d"]) < 1e-6
    assert abs(saved["sigma"]["total_mm"] - unsaved["sigma"]["total_mm"]) < 1e-9
    # a fit is of the group as it was fitted (review of stage 5): surface error set, fitted, then Load All → no fit, no map
    win.scans_panel.confirm_drop_faces = lambda *_a: True
    fp.delta_spin.setValue(300.0)
    assert fp.fit_of("G0") is None  # surface error changed: F again
    fp.fit_selected()
    assert fp.fit_of("G0")["face_sigma_mm"] == 0.3
    fp.load_all()
    _select(fp, "G0", 0)
    assert fp.fit_of("G0") is None and mr.data is None and fp.delta_spin.value() == 120.0
    fp.fit_selected()
    _select(fp, "G0", 0)
    assert mr.data is not None
    # a new plane p1 fitted, dropped, made again from another rectangle (the same number): its old fit not shown
    lo, hi = mr.data["uv_basis"]["lo"], mr.data["uv_basis"]["hi"]
    k = mr.refit_rect(float(lo[0]), float((lo[0] + hi[0]) / 2), float(lo[1]), float(hi[1]))
    fp.fit_selected()
    assert fp.fit_of("G0", k) is not None
    _select(fp, "G0 *", k)
    fp.delete_selected()
    _select(fp, "G0", 0)  # (the new p1 dropped: nothing left to save)
    assert mr.refit_rect(float((lo[0] + hi[0]) / 2), float(hi[0]), float(lo[1]), float(hi[1])) == k
    assert fp.fit_of("G0", k) is None and "F: fit" in fp.tree.topLevelItem(0).child(1).text(3)
    _select(fp, "G0 *", k)
    fp.delete_selected()
    # an unsaved group selected, then Clear: nothing stays selected (V would hide every cloud)
    gp._on_pick(np.array([1000.0, 1000.0, 700.0]))
    fp.clear_all()
    assert fp.selected_name is None and not fp.solo()
    fp.load_all()
    _select(fp, "G0")
    # deleted: greyed with its reason, its map gone
    fp.delete_selected()
    assert fp.fit_reason.isVisibleTo(win) and "deleted" in fp.fit_reason.text() and not fp.delta_spin.isEnabled()
    fp.delete_selected()  # kept
    assert not fp.fit_reason.isVisibleTo(win)

    # a second group: colour by plane — two colours over the view (as the tree's swatches), the clouds grey
    gp._on_pick(np.array([1000.0, 1000.0, 700.0]))
    assert list(_group_rows(fp)) == ["G0", "G1 *"]
    APP.processEvents()
    actor = win.plotter.actors[LAYER_ACTOR]
    rgb = np.asarray(actor.mapper.dataset.point_data["rgb"])  # (the mesh drawn: the mapper's input may be a filter's)
    swatches = {fp.tree.topLevelItem(i).child(0).background(0).color().name() for i in range(2)}
    assert {"#%02x%02x%02x" % tuple(c) for c in np.unique(rgb, axis=0)} == swatches and len(swatches) == 2
    assert {c.name() for c in fp.plane_colours.values()} == swatches
    scans = [a for n, a in win.plotter.actors.items() if str(n).startswith("rv_scan_")]
    grey = tuple(int(CLOUD_GREY[i:i + 2], 16) / 255 for i in (1, 3, 5))
    assert scans and all(np.allclose(a.GetProperty().GetColor(), grey, atol=1e-3) for a in scans)
    # colour by scan: the clouds in their scans' colours, the selected group in one colour, no swatches
    fp.set_colour_mode(COLOUR_SCANS)
    APP.processEvents()
    for sid in "ab":
        a = win.plotter.actors[f"rv_scan_{sid}"]
        c = rv.colour(sid)
        assert np.allclose(a.GetProperty().GetColor(), tuple(int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)), atol=1e-3)
    rgb = np.asarray(win.plotter.actors[LAYER_ACTOR].mapper.dataset.point_data["rgb"])
    assert {"#%02x%02x%02x" % tuple(c) for c in np.unique(rgb, axis=0)} == {SELECTED_COLOUR}
    assert fp.tree.topLevelItem(0).child(0).background(0).style() == Qt.NoBrush
    assert not win.errors, win.errors


def faces_from_stickers(tmp: Path) -> None:
    """Stage 2: stickers ZTT11–14 on the face z = 700 (registered = photogrammetry frame) and a plate ZTX
    100 mm off it: "Extract all" makes face T_T from every scan that sees it (seeds around its stickers) with
    the stickers in its settings; imported into the steps its plane is the GLS of the scans' planes and the
    photogrammetry plane (less the sticker thickness)."""
    import json

    from cloudet.registration.named_faces import load_faces

    root = _pair_project(tmp, dz_b=0.0)
    pts = [{"name": f"ZTT{11 + i}", "xyz": [1000.0 + x, 1000.0 + y, 700.285], "covariance": (0.01 * np.eye(3)).tolist()}
           for i, (x, y) in enumerate([(-100, -100), (100, -100), (100, 100), (-100, 100)])]
    (root / "registration" / "photogrammetry.json").write_text(json.dumps({"version": 1, "units": "mm", "points": pts}))
    tpath = root / "registration" / "transforms.json"
    doc = json.loads(tpath.read_text())
    doc["photogrammetry"] = {"similarity": {"rotation": np.eye(3).tolist(), "translation": [0, 0, 0], "scale": 1.0}}
    doc["reference"] = {"kind": "photogrammetry"}  # photogrammetry planes need its frame (D77)
    tpath.write_text(json.dumps(doc))
    import cloudet.registration.sticker_faces as sf  # this project has no sticker observations: the side by hand

    sf.outward_normal = lambda *_a, **_k: np.array([0.0, 0.0, 1.0])
    win = _window(root)
    win.show()
    fp, rp, rv = win.faces_panel, win.reduction_panel, win.review_panel
    win.workspace_panel._ws_set("measure", confirm=False)
    APP.processEvents()
    t = rv.scan_list
    for k in range(t.topLevelItemCount()):
        t.topLevelItem(k).setCheckState(0, Qt.Checked)
    APP.processEvents()
    fp.open_stickers()  # From stickers… (under the Groups tree)
    assert fp.stickers_dialog.isVisible()
    assert fp.sticker_tree.topLevelItemCount() == 1 and fp.sticker_tree.topLevelItem(0).text(1) == "T_T"
    fp.extract_all()
    fp.stickers_dialog.hide()
    assert not win.errors, win.errors
    faces = load_faces(root)
    assert faces.names() == ["T_T"] and sorted(m.scan for m in faces.faces["T_T"]) == ["a", "b", "c"]
    assert faces.setting("T_T", "stickers") == [f"ZTT{11 + i}" for i in range(4)] and faces.setting("T_T", "group") == "ZTT"
    assert "a" in fp.sticker_tree.topLevelItem(0).text(2)
    _choose(rp.rd_bind_combo, "face:T_T:0")
    rp._reduction_bind_active()
    win.across_scans_panel.run_steps()
    res = win.across_scans_panel.result
    rec = res.planes["T_T_p0"]
    assert rec["photogrammetry"]["points"] == [f"ZTT{11 + i}" for i in range(4)] and rec["face_sigma_mm"] == 0.085
    assert set(rec["merge"]["by_kind"]) == {"llp:a", "llp:b", "llp:c", "photogrammetry"} and rec["merge"]["one_face"]
    plane = win.reduction.plane("T_T_p0")
    assert abs(abs(plane.d) - 700.0) < 0.05
    assert any("taken as independent" in n for n in res.uncertainty["notes"])  # this covariance.npz has no cross
    # surface error and the LLP use per name (§3): set in the dock, the steps' face follows (recomputed), the result says so
    names = [fp.tree.topLevelItem(i) for i in range(fp.tree.topLevelItemCount())]
    fp.tree.setCurrentItem(names[0])
    names[0].setSelected(True)
    fp.delta_spin.setValue(120.0)
    fp.llp_combo.setCurrentIndex(fp.llp_combo.findData("position"))
    assert fp.unsaved() == ["T_T (surface error, LLP)"], fp.unsaved()  # set in the FIT card: written at Save All (D96)
    fp.save_pending()
    spec = win.reduction.to_recipe()["faces"]["T_T_p0"]
    assert spec["face_sigma_mm"] == 0.12 and spec["llp"] == "position"
    win.across_scans_panel.run_steps()
    rec = win.across_scans_panel.result.planes["T_T_p0"]
    assert rec["llp"] == "position" and rec["face_sigma_mm"] == 0.12 and rec["merge"]["mode"] == "position"
    assert rec["merge"]["dof"] == 3 + 3 - 3  # three positions and the photogrammetry plane, three parameters
    # stage 4 (D91): a rectangle on T_T's Residuals map → its next plane, with the stickers inside it (3 or more;
    # fewer: no photogrammetry plane for that part)
    _select(fp, "T_T")
    fp.fit_selected()
    _select(fp, "T_T", 0)
    mr = win.residuals_panel
    assert mr.data is not None, mr.message
    lo, hi = mr.data["uv_basis"]["lo"], mr.data["uv_basis"]["hi"]
    k1 = mr.refit_rect(float(lo[0]) - 1, float(hi[0]) + 1, float(lo[1]) - 1, float(hi[1]) + 1)  # the whole map: 4
    assert fp.new_planes["T_T"][k1]["stickers"] == [f"ZTT{11 + i}" for i in range(4)]
    k2 = mr.refit_rect(float(lo[0]), float((lo[0] + hi[0]) / 2), float(lo[1]), float(hi[1]))  # half: 2 → none
    assert fp.new_planes["T_T"][k2]["stickers"] == []
    win.groups_panel._save_all()
    planes = load_faces(root).setting("T_T", "planes")
    assert planes[str(k1)]["stickers"] == [f"ZTT{11 + i}" for i in range(4)] and planes[str(k2)]["stickers"] == []
    _select(fp, "T_T")
    fp.fit_selected()
    f1, f2 = fp.fits[("T_T", k1)], fp.fits[("T_T", k2)]
    assert "error" not in f1 and "error" not in f2, (f1.get("error"), f2.get("error"))
    assert f1["photogrammetry"]["points"] == [f"ZTT{11 + i}" for i in range(4)] and not f2.get("photogrammetry")
    # a Measure group made by hand with a face's name is not overwritten: the save is refused, nothing changes
    from cloudet.registration.measure_pick import PickMember
    from cloudet.ui.errors import UserError

    win.model.add_group(np.arange(50), name="Hand", sid="b")
    win.model.save("b", phase="measure")
    before = sorted((root / "measure" / "b" / "groups").glob("*.json"))
    member = PickMember("b", np.arange(100, 200), {"plane_index": 0, "normal": [0, 0, 1.0], "d": -700.0, "n_points": 100})
    try:
        fp._save_many({"Hand": ({"b": member}, None)})
        raise AssertionError("a hand-made group was overwritten")
    except UserError as e:
        assert "b/Hand" in str(e)
    assert sorted((root / "measure" / "b" / "groups").glob("*.json")) == before and "Hand" not in load_faces(root).faces
    assert not win.errors, win.errors


def one_scan_named_faces(tmp: Path) -> None:
    """A project of one scan, never registered (acceptance of Measure stage 1): in Measure, P on the floor and
    on the wall, each saved under a name, both imported into the steps and their angle built: 90° with a 1σ,
    "no registration" said; the names are groups of measure/<scan>/ and faces.json maps them."""
    from cloudet.registration.named_faces import load_faces

    proj, ply = _single_project(tmp, _floor_and_wall(np.random.default_rng(5)))
    win = _window(proj, ply)
    win.show()
    gp, rv, fp, rp = win.groups_panel, win.review_panel, win.faces_panel, win.reduction_panel
    win.workspace_panel._ws_set("measure", confirm=False)
    APP.processEvents()
    assert not (proj / "registration" / "transforms.json").exists() and rv.active()
    t = rv.scan_list
    for k in range(t.topLevelItemCount()):
        t.topLevelItem(k).setCheckState(0, Qt.Checked)
    APP.processEvents()
    assert rv.shown() == [ONE]
    cam = win.plotter.camera
    for name, at, eye, up in (("floor", (100.0, 100.0, 0.0), (100.0, 100.0, 1500.0), (0.0, 1.0, 0.0)),
                              ("wall", (100.0, 300.0, 100.0), (100.0, -1200.0, 100.0), (0.0, 0.0, 1.0))):
        cam.focal_point, cam.position, cam.up = at, eye, up
        rv._set_face(None, {})
        gp._on_pick(np.array(at))
        assert rv.face is not None and rv.face.scan == ONE, (name, rv.message, win.errors)
        new = next(fp.tree.topLevelItem(i) for i in range(fp.tree.topLevelItemCount())
                   if fp.tree.topLevelItem(i).text(0).endswith("*"))
        new.setText(0, name)  # the face P made, renamed in the tree
        win.groups_panel._save_all()  # Ctrl+S
    faces = load_faces(proj)
    assert faces.names() == ["floor", "wall"] and all(m.scan == ONE for n in faces.names() for m in faces.faces[n])
    for name in ("floor", "wall"):
        _choose(rp.rd_bind_combo, f"face:{name}:0")
        rp._reduction_bind_active()
    win.reduction.add_measure({"id": "ang", "op": "angle_planes", "plane_a": "floor_p0", "plane_b": "wall_p0"})
    win.across_scans_panel.run_steps()
    res = win.across_scans_panel.result
    ang = next(m for m in res.measures if m["id"] == "ang")
    assert abs(float(ang["value"]) - 90.0) < 0.05 and ang["sigma"]["total_deg"] > 0, ang
    assert "no registration" in win.across_scans_panel.info_label.text()
    assert not win.errors, win.errors


def one_scan_measure_reduce(tmp: Path) -> None:
    """A project of one scan (D57): Mark and Register skipped, straight to Measure — pick and fit the
    floor and the wall, save — then Reduce across scans with a recipe naming the scan: it runs with no
    registration (the scan held fixed), the angle comes out at 90° and nothing is stale."""
    proj, ply = _single_project(tmp, _floor_and_wall(np.random.default_rng(5)))
    win = _window(proj, ply)
    win.show()
    win.workspace_panel._ws_set("measure", confirm=False)
    APP.processEvents()
    assert win.scans_panel.ms_is_measure() and win.open_scan == ONE
    # Measure shows the checked scans in the registered frame; a lone scan without one: its own frame (D60)
    rv = win.review_panel
    assert rv.active() and set(rv.registered()) == {ONE} and np.allclose(rv.registered()[ONE], np.eye(4))
    win.view_inputs_changed()
    APP.processEvents()
    assert f"rv_scan_{ONE}" in win.plotter.actors
    _open_scan_cloud(win)
    win.groups_panel._handle_pick(np.array([100.0, 100.0, 0.0]))    # the floor
    win.groups_panel._handle_pick(np.array([100.0, 300.0, 100.0]))  # the wall
    names = [g["name"] for g in win.groups]
    assert len(names) == 2 and all(g["fit"] and g["fit"]["planes"] for g in win.groups)
    win.groups_panel._save_all()
    assert not win.model.is_dirty()
    from cloudet.project.layout import measure_dir

    assert sorted(p.name for p in (measure_dir(proj, ONE) / "groups").glob("group_*.json"))
    assert not (proj / "registration" / "transforms.json").exists()  # never registered
    win.workspace_panel._ws_set("measure", confirm=False)
    APP.processEvents()
    panel = win.across_scans_panel
    assert panel.card is not None and panel.card.isVisibleTo(win)
    panel.set_recipe({"version": 3, "units": "mm",
                      "faces": {"floor": {"from": "group", "kind": "plane", "scan": ONE, "name": names[0]},
                                "wall": {"from": "group", "kind": "plane", "scan": ONE, "name": names[1]}},
                      "measures": [{"id": "ang", "op": "angle_planes", "plane_a": "floor", "plane_b": "wall"}]})
    assert win.guard(panel.run)
    t = panel.table
    rows = {t.item(i, 0).text(): [t.item(i, j).text() for j in range(t.columnCount())] for i in range(t.rowCount())}
    assert "ang" in rows and "floor" in rows and "wall" in rows, rows
    ang = next(m for m in panel.result.measures if m["id"] == "ang")
    assert abs(float(ang["value"]) - 90.0) < 0.05, ang
    assert "no registration" in panel.info_label.text(), panel.info_label.text()
    assert panel.stale_label.isHidden(), panel.stale_label.text()
    assert not win.errors, win.errors


def register_reference_points_and_objects(tmp: Path) -> None:
    """Register's Browser (layout design R1, R1b, R1c/R1d): the Objects and Reference points tabs beside Scans (Scans
    raised, as before; Measure shows Groups and Scans only). Reference points: the cones of markers.json, each
    scan's observation under its point; selecting one shows every scan's observation registered (the selected
    one orange); Import… of a cones_import.csv-like file and the table's Save write markers.json (stickers kept)
    and references.json, each hand edit kept with the value before. Objects: read off the UI thread."""
    from cloudet.objects.references import load_references
    from cloudet.registration import load_markers

    root = _pair_project(tmp)
    stickers = [o for o in load_markers(root).observations if o.kind == "sticker"]
    win = _window(root)
    win.resize(1240, 700)
    win.show()
    APP.processEvents()
    fp, rb, rv = win.faces_panel, win.register_browser_panel, win.review_panel
    win.workspace_panel._ws_set("register", confirm=False)
    APP.processEvents()
    shown = [fp.tabs.tabText(i) for i in range(fp.tabs.count()) if fp.tabs.isTabVisible(i)]
    assert shown == ["Objects", "Reference points", "Scans"] and fp.tabs.currentWidget() is fp.scans_page, shown

    fp.tabs.setCurrentWidget(rb.refs_page)
    APP.processEvents()
    t = rb.ref_tree
    names = [t.topLevelItem(i).text(0) for i in range(t.topLevelItemCount())]
    assert names == ["T0", "T1", "T2", "T3"], names
    t1 = t.topLevelItem(1)
    assert [t1.child(k).text(0) for k in range(t1.childCount())] == ["a · cone", "b · cone", "c · cone"]
    s_a = next(o.sigma_mm for o in load_markers(root).observations if (o.scan, o.marker) == ("a", "T1"))
    assert t1.child(0).text(1) == ("σ not given" if s_a is None else f"σ {s_a:g}")  # not in the file: not "0"
    t.setCurrentItem(t1.child(1))
    APP.processEvents()
    spec = rv._focus
    assert spec is not None and spec["scans"] == ["a", "b", "c"] and len(spec["points"]) == 3
    assert [c for _p, c, _l in spec["points"]].count("#ea580c") == 1 and spec["points"][1][2] == "T1 · b"
    visible = {n for n, act in win.plotter.actors.items() if hasattr(act, "GetVisibility") and act.GetVisibility()}
    assert {"rv_focus_pt0", "rv_focus_pt1", "rv_focus_pt2"} <= visible, visible

    # Import… (cones_import.csv's columns): a row on an unknown scan is not taken, the rest replace the same scan/ID
    rb._run = lambda dlg: QDialog.Accepted
    a_t1 = next(o for o in load_markers(root).observations if o.scan == "a" and o.marker == "T1")
    text = ("scan,marker,x,y,z,use,class,note\n"
            f"a,T1,{a_t1.xyz[0]:.4f},{a_t1.xyz[1]:.4f},{a_t1.xyz[2] + 0.05:.4f},true,cone,re-probed\n"
            "zz,T9,1,2,3,true,cone,unknown scan\n"
            "b,T9,1,2,3,true,cone,\n")
    win.guard(lambda: rb.import_text(text, "cones_import.csv"))
    APP.processEvents()
    m = load_markers(root)
    kept = [o for o in m.observations if o.kind == "sticker"]  # the stickers as they were (a normal read back
    assert [(o.scan, o.marker, o.xyz) for o in kept] == [(o.scan, o.marker, o.xyz) for o in stickers]  # is
    assert all(np.allclose(a.normal, b.normal, rtol=0, atol=1e-15) for a, b in zip(kept, stickers))  # normalised)
    new_t1 = next(o for o in m.observations if o.scan == "a" and o.marker == "T1")
    assert abs(new_t1.xyz[2] - a_t1.xyz[2] - 0.05) < 1e-4 and new_t1.note == "re-probed"  # 4 decimals in the file
    assert ("b", "T9") in {(o.scan, o.marker) for o in m.observations} and "zz" not in {o.scan for o in m.observations}
    refs = load_references(root)
    assert refs.point("T1").observations[0].source == "cones_import.csv:2"
    assert [e["target"] for e in refs.edits if e["op"] == "set observation"] == ["T1@a", "T9@b"]

    # Edit table…: a value typed; the row's source becomes typed, the value before is kept
    dlg = rb._dialog()
    row = next(i for i, r in enumerate(dlg.rows()) if (r["scan"], r["id"]) == ("c", "T2"))
    dlg.table.item(row, 4).setText("123.5")
    assert dlg.table.item(row, 9).text() == "typed (edited)", dlg.table.item(row, 9).text()
    dlg.table.item(row, 2).setText("x")  # not a number: refused, the table stays open
    assert dlg.save_btn.text() == "Save (1 to fix)" and "not a number" in dlg.table.item(row, 10).text()
    dlg.table.item(row, 2).setText(next(r["x"] for r in rb._dialog().rows() if (r["scan"], r["id"]) == ("c", "T2")))
    dlg._run = lambda d: QDialog.Accepted  # the notices (no σ, ties nothing): saved anyway
    dlg.save()
    assert dlg.result() == QDialog.Accepted
    m = load_markers(root)
    assert next(o for o in m.observations if o.scan == "c" and o.marker == "T2").xyz[2] == 123.5
    e = [e for e in load_references(root).edits if e["target"] == "T2@c"][-1]
    assert e["before"]["source"] == "markers.json" and e["after"]["source"] == "typed"

    # Objects (read only, made off the UI thread)
    fp.tabs.setCurrentWidget(rb.objects_page)
    first = rb._obj_jobs.running
    assert first is not None
    # the project set again while it reads (a project switch): that read's result is dropped, the new read runs
    # after it (review: the tree was left empty)
    rb.sync_project()
    assert rb._obj_jobs.wanted is not None and rb._obj_jobs.wanted != first
    for _ in range(400):
        APP.processEvents()
        if rb._obj_worker is None and rb._obj_for is not None:
            break
        __import__("time").sleep(0.02)
    assert rb._obj_for == root and rb.obj_summary.text().startswith("Photogrammetry:"), rb.obj_summary.text()
    assert rv._focus is None  # leaving the Reference points tab gives the view back

    win.workspace_panel._ws_set("measure", confirm=False)
    APP.processEvents()
    shown = [fp.tabs.tabText(i) for i in range(fp.tabs.count()) if fp.tabs.isTabVisible(i)]
    assert shown == ["Groups", "Scans"], shown
    assert not win.errors, win.errors


from scenario_names import scenario_names  # noqa: E402 (tests/ is on the path: this file's folder)

SCENARIOS = {name: globals()[name] for name in scenario_names()}

if __name__ == "__main__":
    from ui_test_hooks import catch_gui_exceptions, isolate_user_state

    # As tests/conftest.py does for the in-process tests: an exception the
    # window caught, or one in a slot outside guard or a thread, fails the
    # scenario; the user's preferences, clipboard and CLOUDET_* stay out.
    caught: list[str] = []
    catch_gui_exceptions(lambda where, exc: caught.append(f"{where or 'excepthook'}: {type(exc).__name__}: {exc}"))
    with tempfile.TemporaryDirectory() as d:
        isolate_user_state(Path(d))
        SCENARIOS[sys.argv[1]](Path(d).resolve())
    if caught:
        sys.exit("the window caught an exception: " + "; ".join(caught))
    print("ok")
    from cloudet.ui.main_window import exit_without_qt_teardown

    exit_without_qt_teardown(0)  # as the app does after its window closed
