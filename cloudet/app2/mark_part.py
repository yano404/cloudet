"""The old Mark panels in their own window inside the new workspace stack."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QLabel, QMainWindow, QMenuBar, QTreeWidget, QVBoxLayout, QWidget

from cloudet.app2.render_visibility import make_embedded_vtk_view, render_while_visible
from cloudet.core.array_backend import set_default_backend
from cloudet.project import load_manifest, load_settings
from cloudet.registration.files import load_registration
from cloudet.registration.scans import ScanSet, load_scans
from cloudet.ui.app_common import AppCommonMixin, _InputGate
from cloudet.ui.edit_state import EditStateMixin
from cloudet.ui.feature_panel import CircularFeaturePanel
from cloudet.ui.frame_panel import FramePanel
from cloudet.ui.groups_panel import GroupsPanel
from cloudet.ui.render_panel import RenderPanel
from cloudet.ui.scans_panel import MARKER_COLUMNS, MultiScanPanel
from cloudet.ui.settings_panel import SettingsPanel
from cloudet.ui.uv_panel import UvPanel
from cloudet.ui.workspace import WS_MARK
from cloudet.ui.workspace_panel import WorkspacePanel

__all__ = ["MarkHost"]


def _ignore(self, *args, **kwargs):
    """An old panel can notify a workspace the Mark host does not provide."""


def _no_unsaved(self):
    return []


class _Reduction:
    fill_bind_combo = enter_project = reduction_forget_sessions = _ignore
    reduction_save_unsaved = refresh_reduction_tree = refresh_reduction_actors = _ignore
    reduction_update_live_preview = reduction_fill_combo = clear_reduction_preview = _ignore
    clear_reduction_actors = reduction_delete_selected = _ignore
    reduction_unsaved = _no_unsaved


class _Measure:
    clear_overlays = delete_selected = _ignore


class _Review:
    cycle = pick_at = on_workspace = sync_stale = sync_review_view = _ignore
    fill_scan_list = on_registration_changed = _ignore

    def active(self):
        return False

    def registered(self):
        return {}


class _Faces:
    unsaved = _no_unsaved
    save_pending = sync_layer = on_workspace = sync_project = _ignore
    build_browser = fit_selected = delete_selected = _ignore


class _Registration:
    def __init__(self, host):
        self.host = host

    def reload_registration(self):
        host = self.host
        try:
            host.registration_doc = load_registration(host.project_root)
        except (OSError, ValueError) as error:
            host.registration_doc = None
            host.status(f"the registration cannot be read: {error}")
        host.signals.notify(host.signals.registration_changed)


class _ProjectListener:
    sync_project = _ignore


class _MarkScans(MultiScanPanel):
    def _markers_build_filter_row(self):
        row = super()._markers_build_filter_row()
        self.all_scans = QCheckBox("all scans")
        self.all_scans.toggled.connect(self._filter_scan_rows)
        row.addWidget(self.all_scans)
        return row

    def _build_markers_dock(self):
        super()._build_markers_dock()
        dock = self.win.markers_dock
        dock.setWindowTitle("MARKERS OF THIS SCAN")
        dock.widget().findChild(QLabel, "sectionTitle").hide()  # the dock title identifies the table
        self.mk_table.model().layoutChanged.connect(self._filter_scan_rows)

    def _markers_fill(self) -> None:
        super()._markers_fill()
        self._filter_scan_rows()

    def _filter_scan_rows(self) -> None:
        if self.mk_table is None:
            return
        sid = self.win.open_scan
        show_all = self.all_scans.isChecked()
        column = MARKER_COLUMNS.index("Scan")
        for row in range(self.mk_table.rowCount()):
            item = self.mk_table.item(row, column)
            self.mk_table.setRowHidden(row, not show_all and (item is None or item.text() != sid))


class MarkWorkspace(WorkspacePanel):
    def _build_workspace_chrome(self) -> None:
        self._name_docks()
        self._build_browser_dock()
        self.make_docks_scrollable()
        self._ws_arrange()

    def _ws_arrange(self) -> None:
        win = self.win
        # Face keeps the full height for the u–v map and histogram. The table
        # can use the width under the Browser as well as the central view.
        win.setCorner(Qt.BottomLeftCorner, Qt.BottomDockWidgetArea)
        win.setCorner(Qt.BottomRightCorner, Qt.RightDockWidgetArea)
        for area, dock in ((Qt.LeftDockWidgetArea, win.browser_dock), (Qt.RightDockWidgetArea, win.uv_dock),
                           (Qt.BottomDockWidgetArea, win.markers_dock)):
            dock.setFloating(False)
            win.addDockWidget(area, dock)
        self.ws_apply_docks()
        self.apply_sizes()

    def apply_sizes(self):
        win = self.win
        win.resizeDocks([win.markers_dock], [round(win.height() * 0.30)], Qt.Vertical)

    def _ws_set(self, workspace: str) -> None:
        """Workspace buttons and shortcuts belong to the outer window."""


class MarkHost(EditStateMixin, AppCommonMixin, QMainWindow):
    """Provide the state and widgets the seven Mark panels use."""

    def __init__(self, outer):
        super().__init__(outer.pages, Qt.Widget)
        self.outer = outer
        self.workspace = WS_MARK
        self._input_gate = _InputGate(outer)
        self._project_menubar = QMenuBar(self)
        self._project_menubar.setNativeMenuBar(False)
        self._project_menubar.hide()
        self.groups_panel = GroupsPanel(self)
        self.settings_panel = SettingsPanel(self)
        self.render_panel = RenderPanel(self)
        self.frame_panel = FramePanel(self)
        self.uv_panel = UvPanel(self)
        self.feature_panel = CircularFeaturePanel(self)
        self.scans_panel = _MarkScans(self)
        self.reduction_panel = _Reduction()
        self.measure_panel = _Measure()
        self.review_panel = _Review()
        self.faces_panel = _Faces()
        self.registration_panel = _Registration(self)
        self.across_scans_panel = _ProjectListener()
        self.register_browser_panel = _ProjectListener()
        self.residuals_panel = _ProjectListener()
        self.workspace_panel = MarkWorkspace(self)

        self.project_root = outer.project_root
        self._set_work_dir(self.project_root)
        self.scans = load_scans(self.project_root) or ScanSet()
        self.settings = load_settings(self.project_dir, warn=self.status)
        set_default_backend(self.settings.detection.compute_backend)
        self._n_displayed = 0
        self._settings_dirty = False
        self._settings_help_targets = {}
        self._status_default = "Ready"
        self._uv_plot = None
        self._uv_view = None
        self.closed = False

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        self.plotter = make_embedded_vtk_view(central)
        render_while_visible(self.plotter)
        self._install_render_hold()
        layout.addWidget(self.plotter)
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

        self.groups_panel._build_dock()
        self.uv_panel._build_uv_dock()
        self.scans_panel._build_markers_dock()
        self.workspace_panel._build_workspace_chrome()
        self.rd_tree = QTreeWidget(self)
        self.rd_tree.hide()
        self._build_shortcuts()
        self._rebuild_status_default()
        self.frame_panel._refresh_frame_overlay()
        self._view_prepare = self._prepare_view_inputs
        self._view_sync = self._sync_view_listeners

        self.project_menu = self.scans_panel.ms_add_files_act.parent()
        open_project, separator = self.project_menu.actions()[:2]
        self.project_menu.removeAction(open_project)
        self.project_menu.removeAction(separator)

    def start_project(self) -> None:
        self.status(self._status_default)
        manifest = load_manifest(self.project_dir) or {}
        self._set_cloud_source(manifest.get("source", {}).get("path", ""))
        self._update_source_meta()
        self.scans_panel.ms_setup(self.project_dir)
        self.groups_panel.update_project_labels()
        self.signals.notify(self.signals.project_changed)

    def _prepare_view_inputs(self) -> None:
        if not self.closed and len(self.full_points) and self.base_display_xyz is None:
            self.groups_panel._ensure_base_display_xyz()

    def _sync_view_listeners(self) -> None:
        if self.closed:
            return  # a queued display result can arrive after the VTK view has closed
        with self._rendering_held():
            self.render_panel.sync_view()
            self.scans_panel.sync_overlays()

    def menuBar(self):  # noqa: N802 (Qt)
        return self._project_menubar

    def statusBar(self):  # noqa: N802 (Qt)
        return self.outer.statusBar()

    def status(self, msg):
        if not self.closed and self.outer.workspace == WS_MARK:
            super().status(msg)

    def finish_background(self) -> None:
        self.closed = True
        self.groups_panel._finish_background()
        self.render_panel._finish_background()
