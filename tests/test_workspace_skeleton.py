"""Workspace chrome skeleton: dock visibility and Mark/Register share data phase."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDockWidget, QMainWindow, QVBoxLayout, QWidget

from cloudet.core.plyio import write_ply_xyz
from cloudet.registration import Scan, ScanSet
from cloudet.registration.multiscan import PHASE_MEASURE, PHASE_REGISTER
from cloudet.registration.scans import save_scans
from cloudet.ui.app_common import AppCommonMixin
from cloudet.ui.edit_state import EditStateMixin
from cloudet.ui.scans_panel import MultiScanPanel
from cloudet.ui.workspace import (
    WORKSPACE_INFO,
    WS_MARK,
    WS_MEASURE,
    WORKSPACES,
    WS_REGISTER,
)
from cloudet.ui.workspace_panel import WorkspacePanel
from panel_stubs import (
    AcrossScansStandIn,
    FacesStandIn,
    ReviewStandIn,
    GroupsStandIn,
    ReductionStandIn,
    RegistrationStandIn,
    RenderStandIn,
    UvStandIn,
)


class _Scans(MultiScanPanel):
    def _ms_draw_overlays(self, **_kw):
        pass

    def _markers_refresh(self, **_kw):
        pass


class _Groups(GroupsStandIn):
    """A Browser tree with scan rows and the open scan's groups."""

    def load_cloud(self, *, ensure_grid=None):
        pass

    def _save_all(self):
        pass

    def refresh_tree(self):
        from PySide6.QtWidgets import QTreeWidgetItem

        win = self.win
        win.tree.clear()
        for sid in win.scans_panel.project_scan_ids():
            open_ = sid == win.open_scan
            row = QTreeWidgetItem([f"{sid}  (open)" if open_ else sid, ""])
            row.setData(0, Qt.UserRole, ("scan", sid))
            if open_:
                for g in win.groups:
                    child = QTreeWidgetItem([g.get("name") or "G", ""])
                    child.setData(0, Qt.UserRole, ("group", g.get("id")))
                    row.addChild(child)
                row.setExpanded(True)
            win.tree.addTopLevelItem(row)


class _Harness(QMainWindow, EditStateMixin, AppCommonMixin):
    def __init__(self, root: Path):
        super().__init__()
        self.workspace_panel = WorkspacePanel(self)
        self.scans_panel = _Scans(self)
        self.groups_panel = _Groups(self)
        self.render_panel = RenderStandIn(self)
        self.uv_panel = UvStandIn(self)
        self.reduction_panel = ReductionStandIn(self)
        self.registration_panel = RegistrationStandIn(self)
        self.across_scans_panel = AcrossScansStandIn(self)
        self.review_panel = ReviewStandIn(self)
        self.faces_panel = FacesStandIn(self)
        self.project_dir = root
        self._status_default = "Ready"
        self._settings_help_targets = {}

        from PySide6.QtWidgets import QTreeWidget

        self.tree = QTreeWidget()
        central = QWidget()
        self.setCentralWidget(central)
        lay = QVBoxLayout(central)
        self.scans_panel.build_scan_row(lay)

        for attr, title, area in (
            ("groups_dock", "Groups", Qt.LeftDockWidgetArea),
            ("uv_dock", "Face", Qt.RightDockWidgetArea),
            ("markers_dock", "Markers", Qt.RightDockWidgetArea),
            ("registration_dock", "Registration", Qt.RightDockWidgetArea),
            ("measure_dock", "Dimensions", Qt.RightDockWidgetArea),
            ("reduction_dock", "Reduction", Qt.RightDockWidgetArea),
        ):
            dock = QDockWidget(title, self)
            setattr(self, attr, dock)
            self.addDockWidget(area, dock)
        self.groups_dock.setWidget(self.tree)

        self.scans_panel.ms_setup(root)
        self.workspace_panel._build_workspace_chrome()

    def status(self, msg):
        pass

    def guard(self, fn, *, busy=True):
        return fn()

    def _update_source_meta(self):
        pass

    def sync_action_states(self):
        pass


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    (root / "ply").mkdir(parents=True)
    scans = []
    for k, sid in enumerate(("scan_5", "scan_6")):
        write_ply_xyz(
            root / "ply" / f"{sid}.ply",
            np.random.default_rng(k).normal(size=(20, 3)),
        )
        scans.append(Scan(sid, f"ply/{sid}.ply", fixed=k == 0))
    save_scans(root, ScanSet(scans))
    return root


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def ws_win(qapp, tmp_path):
    w = _Harness(_root(tmp_path))
    w.show()
    qapp.processEvents()
    return w


def test_workspace_dock_matrix(ws_win, qapp):
    ws_win.workspace_panel._ws_set(WS_MARK, confirm=False)
    qapp.processEvents()
    assert ws_win.uv_dock.isVisibleTo(ws_win) and ws_win.markers_dock.isVisibleTo(ws_win)
    assert not ws_win.registration_dock.isVisibleTo(ws_win)
    assert not ws_win.reduction_dock.isVisibleTo(ws_win)

    ws_win.workspace_panel._ws_set(WS_REGISTER, confirm=False)
    qapp.processEvents()
    assert ws_win.phase == PHASE_REGISTER  # same data folder as Mark
    assert ws_win.registration_dock.isVisibleTo(ws_win)
    assert not ws_win.markers_dock.isVisibleTo(ws_win)
    assert not ws_win.uv_dock.isVisibleTo(ws_win)

    ws_win.workspace_panel._ws_set(WS_MEASURE, confirm=False)  # Measure holds what Reduce was (D59)
    qapp.processEvents()
    assert ws_win.phase == PHASE_MEASURE
    assert ws_win.reduction_dock.isVisibleTo(ws_win) and ws_win.measure_dock.isVisibleTo(ws_win)
    assert not ws_win.markers_dock.isVisibleTo(ws_win) and not ws_win.uv_dock.isVisibleTo(ws_win)
    assert ws_win.measure_dock.windowTitle() == "Dimensions"
    assert WORKSPACES == (WS_MARK, WS_REGISTER, WS_MEASURE)


def test_workspace_toolbar_actions_swap(ws_win, qapp):
    ws_win.workspace_panel._ws_set(WS_MARK, confirm=False)
    qapp.processEvents()
    labels = {a.text() for a in ws_win.workspace_panel.ws_toolbar.actions() if a.text()}
    assert "Detect on face" in labels and "Export markers" in labels
    ws_win.workspace_panel._ws_set(WS_REGISTER, confirm=False)
    qapp.processEvents()
    labels = {a.text() for a in ws_win.workspace_panel.ws_toolbar.actions() if a.text()}
    assert "Compute edges" in labels and "Adjust" in labels
    assert "Detect on face" not in labels


def test_browser_lists_scans(ws_win, qapp):
    ws_win.model.add_group(np.arange(3), name="G0")
    ws_win.workspace_panel._ws_set(WS_MARK, confirm=False)
    qapp.processEvents()
    assert ws_win.tree.topLevelItemCount() == 2
    names = {ws_win.tree.topLevelItem(i).text(0) for i in range(2)}
    assert any("scan_5" in n for n in names)
    open_row = next(
        ws_win.tree.topLevelItem(i)
        for i in range(2)
        if "open" in ws_win.tree.topLevelItem(i).text(0)
    )
    assert open_row.childCount() == 1
    assert open_row.child(0).data(0, Qt.UserRole)[0] == "group"
    assert not ws_win.ms_row.isVisibleTo(ws_win)
    assert ws_win.browser_dock is ws_win.groups_dock

def test_mark_and_register_share_folder_hint():
    assert WORKSPACE_INFO[WS_MARK].data_phase == PHASE_REGISTER
    assert WORKSPACE_INFO[WS_REGISTER].data_phase == PHASE_REGISTER
    assert WORKSPACE_INFO[WS_MEASURE].data_phase == PHASE_MEASURE
    assert set(WORKSPACE_INFO) == {WS_MARK, WS_REGISTER, WS_MEASURE}  # no Reduce (it is in Measure)
