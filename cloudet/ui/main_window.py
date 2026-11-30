"""cloudet desktop main window (PySide6 + PyVista/VTK).

Usage: ``cloudet [project_dir] [--cloud <cloud>]``

Layout: 3D view (pyvistaqt QtInteractor) + left dock with a group/plane
tree and a settings form + right docks for residual u–v map and interactive
geometry reduction (offset / intersect → recipe + geometry.json). A FRAME
card can align the 3D view so a chosen axis is global +Z; survey data is
unchanged. Data model: 1 group = N planes; fitting a group (multi-plane
extraction) populates plane children in the tree.

The project / output folder can be chosen from the CLI or from the GUI
(PROJECT card → Browse...). Groups, settings, and the VTK log are written
there.

Interaction:
    P            pick a plane region at the mouse position (PyVista picking)
    append mode  checkbox: picks add to the active group instead
    Fit          runs multi-plane extraction, shows per-plane QC
    Save All     writes groups/ + manifest (fits computed if missing)
    Cmd/Ctrl+drag on the residual u–v map: select a rectangle for hist/refit

Picking is done on the *displayed* (decimated) cloud to find the click
position, but region extraction, fitting and saving always use the
full-resolution cloud.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path


from PySide6.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget


from cloudet.core.array_backend import set_default_backend
from cloudet.reduction.frame import RigidFrame
from cloudet.project import load_manifest, load_settings
from cloudet.reduction import ReductionSession
from cloudet.ui.app_common import AppCommonMixin
from cloudet.ui.workers import Worker
from cloudet.ui.widgets import SEPARATOR_STYLE
from cloudet.ui.edit_state import EditStateMixin
from cloudet.ui.feature_panel import CircularFeaturePanel
from cloudet.ui.across_scans_panel import AcrossScansPanel
from cloudet.ui.frame_panel import FramePanel
from cloudet.ui.faces_panel import FacesPanel
from cloudet.ui.review_panel import ReviewPanel
from cloudet.ui.groups_panel import GroupsPanel
from cloudet.ui.icons import app_icon
from cloudet.ui.qt_helpers import install_qt_message_filter, make_vtk_view
from cloudet.ui.measure_panel import MeasurePanel
from cloudet.ui.measure_residuals import ResidualsPanel
from cloudet.ui.reduction_panel import ReductionPanel
from cloudet.ui.settings_panel import SettingsPanel
from cloudet.ui.registration_panel import RegistrationPanel
from cloudet.ui.register_browser import RegisterBrowserPanel
from cloudet.ui.render_panel import RenderPanel
from cloudet.ui.scans_panel import MultiScanPanel
from cloudet.ui.uv_panel import UvPanel
from cloudet.registration.scans import ScanSet, load_scans
from cloudet.ui.workspace_panel import WorkspacePanel


class CloudetAppWindow(EditStateMixin, AppCommonMixin, QMainWindow):
    """Main application window for cloudet.

    The window holds the state every part shares (``WindowState``: project,
    settings, the edit model, the open cloud, shared widgets) and the common
    services (status, guard, shortcuts). Each dock / feature is a panel object
    that reaches the window through ``panel.win`` and other panels through
    ``win.<name>_panel``; panels share nothing else.
    """

    def __init__(self, project_dir: str, cloud_path: str | None = None):
        super().__init__()
        self.groups_panel = GroupsPanel(self)
        self.settings_panel = SettingsPanel(self)
        self.render_panel = RenderPanel(self)
        self.frame_panel = FramePanel(self)
        self.reduction_panel = ReductionPanel(self)
        self.measure_panel = MeasurePanel(self)
        self.across_scans_panel = AcrossScansPanel(self)
        self.uv_panel = UvPanel(self)
        self.feature_panel = CircularFeaturePanel(self)
        self.scans_panel = MultiScanPanel(self)
        self.registration_panel = RegistrationPanel(self)
        self.review_panel = ReviewPanel(self)
        self.register_browser_panel = RegisterBrowserPanel(self)  # before the Browser is built (it adds its tabs)
        self.faces_panel = FacesPanel(self)
        self.residuals_panel = ResidualsPanel(self)
        self.workspace_panel = WorkspacePanel(self)
        Path(project_dir).mkdir(parents=True, exist_ok=True)
        self._set_work_dir(Path(project_dir))
        # the project from the start (every project is a multi-scan project; ms_setup opens it below)
        self.project_root = Path(project_dir)
        self.scans = load_scans(project_dir) or ScanSet()
        self.settings = load_settings(self.project_dir, warn=self.status)
        set_default_backend(self.settings.detection.compute_backend)

        # The open cloud is WindowState._cloud (_set_cloud / attach_to_cloud).
        self._n_displayed = 0

        # Edit state (groups, active group, tree focus) is ``self.model``
        # (EditStateMixin); it is created per project in ms_setup.
        self._settings_dirty: bool = False
        self._settings_help_targets: dict = {}
        self._status_default: str = "Ready"
        self._uv_plot = None
        self._uv_view: dict | None = None
        self.reduction = ReductionSession()
        self.view_frame: RigidFrame | None = None

        self.setWindowTitle(f"cloudet - {self.project_dir.name}")
        self.setStyleSheet(SEPARATOR_STYLE)  # the docks' borders: easier to grab and drag
        self.resize(1760, 980)

        # --- 3D view -----------------------------------------------------
        central = QWidget()
        vlay = QVBoxLayout(central)
        vlay.setContentsMargins(0, 0, 0, 0)
        self.plotter = make_vtk_view(central)
        self._install_render_hold()
        vlay.addWidget(self.plotter)
        self.setCentralWidget(central)
        self.plotter.set_background("white")
        self.frame_panel._axes_widget = self.plotter.add_axes()
        self.frame_panel._place_orientation_axes()
        self.plotter.enable_point_picking(
            callback=self.groups_panel._on_pick,
            show_message="P : Pick",
            use_picker=True,
            show_point=False,
            tolerance=0.01,
        )

        # --- docks -------------------------------------------------------
        self.groups_panel._build_dock()
        self.uv_panel._build_uv_dock()
        self.reduction_panel._build_reduction_dock()
        self.measure_panel.build_dock()
        self.scans_panel._build_markers_dock()
        self.registration_panel._build_registration_dock()
        self.review_panel.build_dock()
        self.residuals_panel.build_dock()
        self.workspace_panel._build_workspace_chrome()
        self._build_shortcuts()
        self._rebuild_status_default()
        self.frame_panel._refresh_frame_overlay()
        self.statusBar().showMessage(self._status_default)
        # the 3D view follows its inputs from here on (design notes)
        self._view_prepare = self._prepare_view_inputs
        self._view_sync = self._sync_view_listeners

        manifest = load_manifest(self.project_dir) or {}
        self._set_cloud_source(cloud_path or manifest.get("source", {}).get("path", ""))
        self._update_source_meta()
        self.scans_panel.ms_setup(self.project_dir)
        if cloud_path:
            self.guard(lambda: self.scans_panel._ms_open_cloud(cloud_path))
        self.groups_panel.update_project_labels()
        self.signals.notify(self.signals.project_changed)

    def _prepare_view_inputs(self) -> None:
        """Derived data the 3D view draws: the open cloud's display points for the current settings
        (read from the cache or made; may pump)."""
        if len(self.full_points) and self.base_display_xyz is None:
            self.groups_panel._ensure_base_display_xyz()

    def _sync_view_listeners(self) -> None:
        """The parts of the 3D view, each made to match its inputs; one render at most."""
        with self._rendering_held():
            self.render_panel.sync_view()
            self.scans_panel.sync_overlays()
            self.faces_panel.sync_layer()
            self.review_panel.sync_review_view()  # last: in Register it hides what the others drew

    def closeEvent(self, event):  # noqa: N802
        if self.scans_panel.confirm_close():
            self.closed = True  # deferred work queued by timers (the u-v map) does nothing now
            self.workspace_panel.save_current_layout()  # as when switching workspaces; on disk now
            # A QThread destroyed while running aborts the process. Stop
            # wanting results, ask every worker of the window to stop, then
            # wait (workers are its children and have stop(); test_window_state).
            workers = self.findChildren(Worker)
            for thread in workers:  # all of them first, so the waits overlap
                thread.stop()
            self.groups_panel._finish_background()
            self.render_panel._finish_background()
            for thread in workers:
                thread.wait()
            super().closeEvent(event)
        else:
            event.ignore()


def run_cloudet_qt(project_dir: str, cloud_path: str | None = None) -> None:
    """Launch the cloudet Qt application."""
    install_qt_message_filter()
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("cloudet")
    app.setApplicationDisplayName("cloudet")
    icon = app_icon()
    app.setWindowIcon(icon)
    win = CloudetAppWindow(project_dir, cloud_path=cloud_path)
    win.setWindowIcon(icon)
    win.show()
    exit_without_qt_teardown(app.exec())


def exit_without_qt_teardown(code: int = 0) -> None:
    """End the process now, without the libraries' teardown of the Qt objects still alive.

    At exit, pyvista's and pyqtgraph's atexit handlers (closing plotters,
    releasing views) make Qt deliver events to widgets being torn down; a
    pyqtgraph item's Python ``resizeEvent`` then fails and shiboken crashes
    while reporting it (SIGSEGV after the window closed: about 1 run in 5 of a
    real-window scenario; a crash report on the user's screen). pyqtgraph
    documents these exit crashes and offers the same remedy (``pyqtgraph.exit``).
    Nothing is lost: ``closeEvent`` has confirmed or saved the edits and waited
    for every worker, and files are closed by the code that writes them.
    Streams and log handlers are flushed first.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    logging.shutdown()
    os._exit(int(code or 0))
