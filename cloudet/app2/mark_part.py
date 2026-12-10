"""The old Mark panels in their own window inside the new workspace stack."""

from __future__ import annotations

from pathlib import Path
import os
from uuid import uuid4

from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtGui import QFont, QGuiApplication, QShortcut
from PySide6.QtWidgets import (
    QCheckBox, QDockWidget, QGridLayout, QLabel, QMainWindow, QMenuBar, QMessageBox,
    QPushButton, QSizePolicy, QTreeWidget, QVBoxLayout, QWidget,
)

from cloudet.data.files import project_writer
from cloudet.app2 import docks
from cloudet.app2.button_colours import follow_button_colours
from cloudet.app2.mark_display import MarkDisplay
from cloudet.app2.mark_face import MarkFace, MarkFeatures
from cloudet.gui.common.render_surface import make_embedded_vtk_view, render_while_visible
from cloudet.gui.mark.operations import MarkInputs, MarkOperations
from cloudet.core.array_backend import set_default_backend
from cloudet.data.store import load_manifest, load_settings
from cloudet.data.group_files import scan_group_docs
from cloudet.data.layout import scan_dir
from cloudet.data.registration_files import load_registration
from cloudet.data.spatial_cache import display_key
from cloudet.gui.mark.cloud_access import read_cloud_for_browser
from cloudet.data.markers import markers_path
from cloudet.mark.sticker_table import sticker_table
from cloudet.mark.sticker_export import pending_export_message, pending_scans, save_pending_scans
from cloudet.data.scans import ScanSet, load_scans
from cloudet.ui.app_common import AppCommonMixin, BUSY_MESSAGE, InputGate
from cloudet.ui.edit_state import EditStateMixin
from cloudet.ui.errors import UserError
from cloudet.ui.frame_panel import FramePanel
from cloudet.gui.mark.browser import Browser
from cloudet.ui.render_panel import RenderPanel
from cloudet.ui.scans_panel import MARKER_COLUMNS, MultiScanPanel
from cloudet.ui.workspace import WORKSPACE_INFO, WS_MARK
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
    def __init__(self, win):
        super().__init__(win)
        self._scan_cameras = {}
        self._default_view_angle = None
        self.export_pending = False
        self._prepared_export = {}

    def ms_setup(self, path):
        self.export_pending = bool(pending_export_message(path))
        super().ms_setup(path)

    def _sticker_export_lock(self):
        return project_writer(self.win.project_root)

    def choose_browser_scan(self, sid):
        if sid == self.win.open_scan and len(self.win.full_points):
            return
        if self.win.operations is None:
            return super().choose_browser_scan(sid)
        source = self.scan_cloud_path(sid)
        if not source.is_file() or self.has_cached_cloud(sid, source):
            return super().choose_browser_scan(sid)
        self.win.groups_panel.run_steps(self._open_scan_steps(sid, source))

    def _open_scan_steps(self, sid, source):
        host = self.win
        host.status(f"Opening {sid} …")
        cache = scan_dir(host.project_root, sid)
        configuration = display_key(host.settings.view)
        radius = host.settings.detection.local_radius_mm
        try:
            prepared = yield lambda: read_cloud_for_browser(source, cache, configuration, radius)
        except (OSError, ValueError) as error:
            prepared = error
        self.open_prepared_scan(sid, prepared)

    def _ms_switch_now(self, sid, *, load_cloud, prepared=None):
        host = self.win
        host.status_now(f"Opening {sid} …")
        previous = host.open_scan
        if previous is not None and previous != sid:
            camera = self._ms_camera()
            if camera is not None:
                vtk_camera = host.plotter.camera
                self._scan_cameras[previous] = (camera, vtk_camera.GetViewAngle(), vtk_camera.GetParallelScale())
        super()._ms_switch_now(sid, load_cloud=load_cloud, prepared=prepared)

    def _ms_set_camera(self, _previous_camera):
        host = self.win
        if not len(host.full_points):
            return
        plotter = host.plotter
        vtk_camera = plotter.camera
        if self._default_view_angle is None:
            self._default_view_angle = vtk_camera.GetViewAngle()
        saved = self._scan_cameras.get(host.open_scan)
        if saved is not None:
            position, angle, scale = saved
            vtk_camera.SetViewAngle(angle)
            vtk_camera.SetParallelScale(scale)
            super()._ms_set_camera(position)
        elif (base := plotter.actors.get("base")) is not None:
            vtk_camera.SetViewAngle(self._default_view_angle)
            plotter.camera_position = plotter.get_default_cam_pos()
            plotter.renderer.reset_camera(bounds=base.GetBounds())

    def _markers_build_filter_row(self):
        row = super()._markers_build_filter_row()
        self.all_scans = QCheckBox("all scans")
        self.all_scans.toggled.connect(self._filter_scan_rows)
        row.addWidget(self.all_scans)
        return row

    def _build_markers_dock(self):
        super()._build_markers_dock()
        dock = self.win.markers_dock
        dock.setWindowTitle("Markers of this scan")
        self.mk_manual_btn.hide()
        self.mk_table.setToolTip("Double-click a sticker to open its scan and circle.")
        self.mk_export_btn.setToolTip(
            "Write the stickers from all scans to registration/markers.json and keep the cones. "
            "This button previews the export and lists what cannot be written.")
        dock.widget().findChild(QLabel, "sectionTitle").hide()  # the dock title identifies the table
        self.mk_table.model().layoutChanged.connect(self._filter_scan_rows)

    def _markers_edit_manual(self, select=None) -> None:
        # The shared table still routes a double click on a cone here.
        return

    def _markers_fill(self) -> None:
        super()._markers_fill()
        self._filter_scan_rows()

    def _markers_run_dialog(self, dlg) -> int:
        writes = ()
        if dlg.windowTitle() == "Export stickers":
            writes = tuple(b for b in dlg.findChildren(QPushButton) if b.text() == "Save")
        follow_button_colours(dlg, writes=writes)
        return super()._markers_run_dialog(dlg)

    def _markers_refresh(self, *, reload_disk=False, clouds=True):
        super()._markers_refresh(reload_disk=reload_disk, clouds=clouds)
        self.win.uv_panel.refresh_markers()

    def ms_save_all_scans(self, *, markers=True):
        root = self.win.project_root
        model = self.win.model
        dirty = model.dirty_sids()
        saved = []
        if dirty:
            with self._sticker_export_lock():
                pending = pending_scans(root)
                for sid in dirty:
                    # Record the risk before the first group file for this scan can change.
                    pending[sid] = uuid4().hex
                    save_pending_scans(root, pending)
                    self.export_pending = True
                    try:
                        if model.save(sid):
                            saved.append(sid)
                    finally:
                        self.win.sync_action_states()
        self.export_pending = bool(pending_export_message(root))
        if markers and (self.export_pending or self.markers_unexported()):
            try:
                note = self._markers_write()
            except (OSError, ValueError) as error:
                raise UserError(f"Sticker export still pending (registration/markers.json): {error}") from error
            if message := pending_export_message(root):
                raise UserError(message)
            self.win.status(note)
        elif saved:
            self.win.status(f"saved scans: {', '.join(saved)}")
        else:
            self.win.status("nothing to save")

    def _sticker_export_snapshot(self):
        path = markers_path(self.win.project_root)
        try:
            markers = path.read_bytes()
        except FileNotFoundError:
            markers = None
        return pending_scans(self.win.project_root), markers

    def _markers_export_table(self):
        root = self.win.project_root
        with self._sticker_export_lock():
            self._prepared_export = self._sticker_export_snapshot()
            # Export from disk, including repairs made since the group browser loaded.
            scan_ids = self.project_scan_ids()
            groups = {sid: scan_group_docs(scan_dir(root, sid), editable=True) for sid in scan_ids}
            return sticker_table(
                root, scan_ids, {sid: docs for sid, (docs, _) in groups.items()},
                unreadable={sid: bad for sid, (_, bad) in groups.items()},
                diameter_mm=float(self.mk_diam_spin.value()) or None,
                include_warned=self.mk_warned_cb.isChecked(),
                sigma_mm=float(self.mk_sigma_spin.value()),
                manual=self._mk_manual_pending,
            )

    def _markers_export_checked(self, merged):
        root = self.win.project_root
        with self._sticker_export_lock():
            snapshot = self._sticker_export_snapshot()
            if snapshot != self._prepared_export:
                raise UserError("Mark groups or markers changed while preparing the sticker export. Retry the export.")
            pending, _ = snapshot
            path = super()._markers_export_checked(merged)
            remaining = {sid: generation for sid, generation in pending.items() if sid not in merged.replaced_scans}
            if remaining != pending:
                save_pending_scans(root, remaining)
            self.export_pending = bool(remaining)
        self.win.sync_action_states()
        return path

    def _filter_scan_rows(self) -> None:
        if self.mk_table is None:
            return
        sid = self.win.open_scan
        show_all = self.all_scans.isChecked()
        column = MARKER_COLUMNS.index("Scan")
        for row in range(self.mk_table.rowCount()):
            item = self.mk_table.item(row, column)
            self.mk_table.setRowHidden(row, not show_all and (item is None or item.text() != sid))


class _FacePane(QWidget):
    """Give remaining space to the plots after placing the Face controls."""

    _PLOTS_MIN_HEIGHT = 250
    _MAP_PREFERRED_HEIGHT = 220  # includes the title and x axis
    _HISTOGRAM_MIN_HEIGHT = 64
    _HISTOGRAM_PREFERRED_HEIGHT = 155
    _PLOT_MARGINS = 6

    def __init__(self, panel, controls):
        super().__init__()
        body = controls.layout()
        plot, caption = panel.plot_widget, panel.uv_meta_label
        body.removeWidget(plot)
        body.removeWidget(caption)
        controls.findChild(QLabel, "sectionTitle").hide()
        panel.add_display_settings(controls)
        panel.add_marker_controls(controls)

        plots = QWidget(self)
        plot_layout = QVBoxLayout(plots)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        plot_layout.setSpacing(2)
        plot_layout.addWidget(plot, 1)
        caption.setWordWrap(False)
        caption.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        plot_layout.addWidget(caption)
        plots.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        controls.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        plot.setMinimumHeight(self._PLOTS_MIN_HEIGHT)
        plot.setMinimumWidth(230)
        panel.win.face_map_plot.getViewBox().setMinimumHeight(120)
        panel.histogram_plot.getViewBox().setMinimumHeight(15)
        tick_font = QFont(plot.font())
        tick_font.setPixelSize(11)
        for item in (panel.win.face_map_plot, panel.histogram_plot):
            axis = item.getAxis("bottom")
            axis.label.document().setDocumentMargin(0)
            axis.setStyle(tickFont=tick_font, tickTextHeight=13, autoExpandTextSpace=False,
                          tickTextOffset=2)
        plot.ci.layout.setContentsMargins(2, 2, 2, 2)
        plot.ci.layout.setSpacing(2)
        self.plot = plot
        self.plot_caption = caption
        self.table = panel.face_markers
        plot.installEventFilter(self)

        self.controls = controls
        self.dock = panel.win.uv_dock
        self.wide = False
        self.body = QGridLayout(self)
        self.body.setContentsMargins(6, 2, 6, 2)
        self.body.setSpacing(2)
        self.body.addWidget(plots, 0, 0)
        self.body.addWidget(controls, 1, 0)
        self.body.setRowStretch(0, 1)
        self.body.setColumnStretch(0, 1)
        self.dock.topLevelChanged.connect(self._orient_plots)
        self.dock.dockLocationChanged.connect(self._orient_plots)

    def resizeEvent(self, event):  # noqa: N802 (Qt)
        self._orient_plots()
        super().resizeEvent(event)

    def eventFilter(self, watched, event):  # noqa: N802 (Qt)
        if watched is self.plot and event.type() == QEvent.Resize:
            extra = event.size().height() - self._MAP_PREFERRED_HEIGHT - self._PLOT_MARGINS
            histogram_height = min(max(extra, self._HISTOGRAM_MIN_HEIGHT), self._HISTOGRAM_PREFERRED_HEIGHT)
            self.plot.ci.layout.setRowFixedHeight(1, histogram_height)
        return super().eventFilter(watched, event)

    def _size_table(self):
        if self.wide:
            self.table.set_height_budget(None)
            return
        margins = self.body.contentsMargins()
        other_controls = self.controls.layout().minimumSize().height() - self.table.minimumHeight()
        caption_height = self.plot_caption.sizeHint().height() + self.plot_caption.parentWidget().layout().spacing()
        available = (self.height() - margins.top() - margins.bottom() - self.body.spacing()
                     - other_controls - caption_height)
        # Preserve the map's preferred height and the compact histogram while
        # the table gives up rows. Once it has three rows, the map can shrink.
        reserved = self._MAP_PREFERRED_HEIGHT + self._HISTOGRAM_MIN_HEIGHT + self._PLOT_MARGINS
        self.table.set_height_budget(available - reserved)

    def _orient_plots(self):
        area = self.dock.parentWidget().dockWidgetArea(self.dock)
        across = self.dock.isFloating() or area in (Qt.TopDockWidgetArea, Qt.BottomDockWidgetArea)
        wide = across and self.width() >= max(700, self.height())
        if wide != self.wide:
            self.wide = wide
            self.body.removeWidget(self.controls)
            row, column = (0, 1) if wide else (1, 0)
            self.body.addWidget(self.controls, row, column, Qt.AlignTop if wide else Qt.Alignment())
            self.updateGeometry()
            # Floating QDockWidget's layout can install a minimum size on
            # the dock itself. Its old width would outlive the wide pane.
            self.dock.setMinimumSize(0, 0)
            self.dock.updateGeometry()
        self._size_table()


class MarkWorkspace(WorkspacePanel):
    @property
    def docks(self):
        return self.win.browser_dock, self.win.uv_dock, self.win.markers_dock

    def _build_workspace_chrome(self) -> None:
        self.name_docks()
        self.build_browser_dock()
        for dock in self.docks:
            # The Face and Markers docks contain Qt plots and tables. The
            # native VTK view is in the centre and stays there when they close.
            dock.setFeatures(dock.features() | QDockWidget.DockWidgetClosable)
        face = self.win.uv_dock
        panel = self.win.uv_panel
        if panel.plot_widget is not None:
            controls = face.widget()
            face.setWidget(_FacePane(panel, controls))
            face.dockLocationChanged.connect(panel.display_settings.popup.hide)
            face.topLevelChanged.connect(panel.display_settings.popup.hide)
            controls.show()
        # Face has its own sizing rules. Only wrap the Browser in a scroll area.
        from PySide6.QtWidgets import QFrame, QScrollArea

        browser = self.win.browser_dock
        scroll = QScrollArea()
        scroll.setWidget(browser.widget())
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        browser.setWidget(scroll)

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
        # Redocking a wide floating Face can leave the horizontal minimum
        # width in the main window's layout until Qt processes the change.
        if isinstance(pane := win.uv_dock.widget(), _FacePane):
            pane._orient_plots()
            QCoreApplication.sendPostedEvents(None, QEvent.LayoutRequest)
        win.resizeDocks([win.browser_dock, win.uv_dock], [380, 390], Qt.Horizontal)
        win.resizeDocks([win.markers_dock], [round(win.height() * 0.30)], Qt.Vertical)

    def settle_layout(self, *, restore: bool) -> None:
        """Size or restore the docks once Qt has placed the newly shown page."""
        win = self.win
        QCoreApplication.sendPostedEvents(None, QEvent.LayoutRequest)
        if restore and self.restore_workspace_layout(WS_MARK):
            self.bring_back_lost()
            win.layout().activate()
            # A layout saved on another screen can crowd out the 3D pane.
            side_docks = (win.browser_dock, win.uv_dock)
            if win.centralWidget().width() < 300 and all(not dock.isFloating() for dock in side_docks):
                self.apply_sizes()
        else:
            self.apply_sizes()
        win.layout().activate()

    def _ws_save_layout(self, workspace: str) -> None:
        settings = docks.layout_settings()
        settings.setValue(docks.KEY.format(workspace=workspace), self.win.saveState(docks.LAYOUT_VERSION))
        settings.sync()

    def _ws_restore_layout(self, workspace: str) -> bool:
        state = docks.layout_settings().value(docks.KEY.format(workspace=workspace))
        return bool(state is not None and self.win.restoreState(state, docks.LAYOUT_VERSION))

    def reset_layout(self) -> None:
        settings = docks.layout_settings()
        settings.remove(docks.KEY.format(workspace=WS_MARK))
        settings.sync()
        self._ws_arrange()
        self.settle_layout(restore=False)

    def hide_floating(self) -> None:
        for dock in self.docks:
            if dock.isFloating():
                dock.hide()

    def bring_back_lost(self) -> None:
        screens = [screen.availableGeometry() for screen in QGuiApplication.screens()]
        for dock in self.docks:
            if dock.isFloating() and not any(dock.frameGeometry().intersects(area) for area in screens):
                dock.setFloating(False)

    def _ws_set(self, workspace: str) -> None:
        """Workspace buttons and shortcuts belong to the outer window."""


class MarkHost(EditStateMixin, AppCommonMixin, QMainWindow):
    @property
    def model(self):
        return self.outer.project_state.mark

    @model.setter
    def model(self, value):
        self.outer.project_state.bind_mark(value)

    def guard(self, fn, *, busy=True):
        """Keep completed background results outside the current Mark edit."""
        if self.background_operation_pending():
            self.status_now(BUSY_MESSAGE)
            return False
        with self.outer.mark_command():
            return super().guard(fn, busy=busy)

    def background_operation_pending(self) -> bool:
        return self.operations is not None and self.operations.busy

    def notice_mark_input(self) -> None:
        """Show why input delivered during a Mark worker was dropped."""
        if self.background_operation_pending():
            self.status_now(BUSY_MESSAGE)

    def mark_operation_snapshot(self) -> MarkInputs:
        """Identify the scan, settings and edit state a worker read."""
        model = self.model
        parameters = (
            self.settings.detection, self.settings.features, self.settings.markers,
            display_key(self.settings.view), self.uv_diameter_mm_spin.value(),
            self.groups_panel.autofit_cb.isChecked(), self.groups_panel.snap_front_cb.isChecked(),
            self.groups_panel.multiplane_cb.isChecked(), self.append_cb.isChecked(),
        )
        return MarkInputs(self.open_scan, self.full_points, model.doc() if model else None, parameters)

    def finish_mark_step(self, apply):
        """Apply a finished step through the ordinary Mark error and render scope."""
        with self.outer.mark_command():
            super().guard(apply, busy=False)

    def pump(self):
        """Keep callbacks deferred until the delivered events have finished."""
        if self.background_operation_pending():
            return
        with self.outer.mark_command():
            return super().pump()

    def add_cloud_at_startup(self, path: Path) -> None:
        self.scans_panel.open_startup_cloud(path)

    """Provide the state and widgets the seven Mark panels use."""

    use_wait_cursor = False

    def _register_settings_help(self, widget, html):
        widget.setToolTip(html)

    def __init__(self, outer):
        super().__init__(outer.pages, Qt.Widget)
        # QMainWindow adds Qt.Window even with a parent.
        self.setWindowFlags(Qt.Widget)
        self.outer = outer

    def build(self) -> None:
        # The stack has already allocated this page's geometry. In particular,
        # the VTK interactor creates its native surface in its constructor.
        outer = self.outer
        self.workspace = WS_MARK
        self._input_gate = InputGate(outer, self.notice_mark_input)
        self.operations = None
        if os.environ.get("CLOUDET_MARK_BROWSER") != "reference":
            self.operations = MarkOperations(
                self, outer.project_state, self.mark_operation_snapshot, self.finish_mark_step, self._input_gate,
            )
            self.operations.finished.connect(outer.flush_completed_jobs)
        self._project_menubar = QMenuBar(self)
        self._project_menubar.setNativeMenuBar(False)
        self._project_menubar.hide()
        self.groups_panel = Browser(
            self, on_grid_cache_read=lambda: self.status_now("Checking for a cached spatial index …"),
            save_pending_export=self._save_pending_sticker_export, operations=self.operations,
            scan_accent=WORKSPACE_INFO[WS_MARK].color,
        )
        self.settings_panel = MarkDisplay(self)
        self.render_panel = RenderPanel(self)
        self.frame_panel = FramePanel(self, show_frame_overlay=False)
        self.uv_panel = MarkFace(self)
        self.feature_panel = MarkFeatures(self, execute_steps=self.groups_panel.run_steps)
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
        self.set_work_dir(self.project_root)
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

        central = QWidget(self)
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        self.plotter = make_embedded_vtk_view(central)
        render_while_visible(self.plotter)
        self.install_render_hold()
        plot_header = QWidget()
        layout.addWidget(plot_header)
        layout.addWidget(self.plotter, 1)
        self.plotter.set_background("white")
        self.frame_panel.install_axes()
        self.plotter.enable_point_picking(
            callback=self.groups_panel.pick_point,
            show_message=False,
            use_picker=True,
            show_point=False,
            tolerance=0.01,
        )

        self.groups_panel.build_dock()
        self.settings_panel.move_point_sizes(plot_header)
        self.uv_panel.build_uv_dock()
        uv = self.uv_panel.plot_widget
        self._face_key_targets = (uv, uv.viewport()) if uv is not None else ()
        for widget in self._face_key_targets:
            widget.installEventFilter(self)
        self.scans_panel.build_markers_dock()
        self.workspace_panel.build_workspace_chrome()
        follow_button_colours(self, writes=(
            self.save_all_btn, self.scans_panel.mk_export_btn, self.apply_btn))
        self.rd_tree = QTreeWidget(self)
        self.rd_tree.hide()
        self.build_shortcuts()
        # Qt resolves WindowShortcut against the outer top-level window.
        self.shortcuts = self.findChildren(QShortcut, options=Qt.FindDirectChildrenOnly)
        for shortcut in self.shortcuts:
            shortcut.setParent(outer)
        self.refresh_status_default()
        self._view_prepare = self._prepare_view_inputs
        self._view_sync = self._sync_view_listeners

        self.project_menu = self.scans_panel.ms_add_files_act.parent()
        open_project, separator = self.project_menu.actions()[:2]
        self.project_menu.removeAction(open_project)
        self.project_menu.removeAction(separator)

    def start_project(self) -> None:
        self.status(self._status_default)
        manifest = load_manifest(self.project_dir) or {}
        self.set_cloud_source(manifest.get("source", {}).get("path", ""))
        self.refresh_source_metadata()
        self.scans_panel.ms_setup(self.project_dir)
        self.groups_panel.update_project_labels()
        self.signals.notify(self.signals.project_changed)

    def _prepare_view_inputs(self) -> None:
        if not self.closed and len(self.full_points) and self.base_display_xyz is None:
            self.groups_panel.prepare_display_points()

    def _sync_view_listeners(self) -> None:
        if self.closed:
            return  # a queued display result can arrive after the VTK view has closed
        with self.rendering_held():
            self.render_panel.sync_view()
            self.scans_panel.sync_overlays()

    def menuBar(self):  # noqa: N802 (Qt)
        return self._project_menubar

    def statusBar(self):  # noqa: N802 (Qt)
        return self.outer.statusBar()

    def status(self, msg):
        if not self.closed and self.outer.workspace == WS_MARK:
            super().status(msg)

    def sync_action_states(self):
        super().sync_action_states()
        if self.scans_panel.export_pending:
            self.save_all_btn.setEnabled(True)

    def activate_shortcuts(self, active: bool) -> None:
        for shortcut in self.shortcuts:
            shortcut.setEnabled(active)
    def set_settings_dirty(self, dirty):
        self._settings_dirty = bool(dirty)
        if self.settings_dirty_label is None:
            return
        count = sum(map(len, self.settings_panel.changed_fields())) if dirty else 0
        self._settings_dirty = bool(count)
        self.settings_dirty_label.setText(f"{count} changed, not applied" if count else "")
        self.apply_btn.setEnabled(bool(count))

    def eventFilter(self, watched, event):  # noqa: N802 (Qt)
        if self.uv_panel.display_key(watched, event):
            return True
        if (watched in getattr(self, "_face_key_targets", ()) and self.outer.workspace == WS_MARK
                and self.uv_panel.uv_fit_circle_btn.isChecked()
                and event.type() in (QEvent.ShortcutOverride, QEvent.KeyPress) and event.key() == Qt.Key_Escape):
            # A graphics view inside a nested dock may accept the shortcut
            # override before Qt invokes the dock's own shortcut.
            if event.type() == QEvent.KeyPress:
                self.uv_panel.uv_fit_circle_btn.setChecked(False)
            event.accept()
            return True
        return super().eventFilter(watched, event)

    def confirm_leave(self, *, closing=False) -> bool:
        scans = self.scans_panel
        if not (scans.ms_dirty() or scans.markers_unexported() or scans.export_pending):
            return True
        action = "closing" if closing else "leaving"
        message = f"Save Mark changes before {action}?"
        buttons = QMessageBox.Save | QMessageBox.Cancel
        if scans.export_pending:
            message = f"Sticker export is still pending. Save and export before {action}?"
        else:
            buttons |= QMessageBox.Discard
        box = QMessageBox(QMessageBox.Question, "Unsaved Mark changes", message, buttons, self.outer)
        box.setDefaultButton(QMessageBox.Save)
        follow_button_colours(box, writes=(box.button(QMessageBox.Save),))
        answer = self.outer.run_dialog(box)
        if answer == QMessageBox.Save:
            scans.ms_save_all_scans()
            return True
        if answer == QMessageBox.Discard:
            scans.discard_pending_marker_edits()
            return True
        return False

    def _save_pending_sticker_export(self):
        scans = self.scans_panel
        if not scans.export_pending or scans.ms_dirty():
            return False
        # A retry uses the groups already committed to disk.
        scans.ms_save_all_scans()
        return True

    @property
    def face_map_plot(self):
        return self._uv_plot

    @property
    def face_map_data(self):
        return self._uv_view

    @property
    def active_circle_for_face(self):
        return self._active_circle_index if self._tree_focus == "circle" else None

    def finish_background(self) -> None:
        self.closed = True
        self.activate_shortcuts(False)
        if self.operations is not None:
            self.operations.close()
        self.uv_panel.stop_background()
        self.groups_panel.finish_background()
        self.render_panel.finish_background()
