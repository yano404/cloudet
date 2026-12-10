"""Coordinate a project’s Mark Browser, cloud, Face and Markers."""

from __future__ import annotations

from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QMessageBox, QVBoxLayout, QWidget

from cloudet.gui.common.button_colours import follow_button_colours
from cloudet.gui.mark.settings_panel import MarkSettings
from cloudet.gui.mark.face import Face
from cloudet.gui.mark.marker_tools import MarkerTools
from cloudet.gui.common.render_surface import make_embedded_vtk_view, render_while_visible
from cloudet.gui.mark.operations import MarkInputs, MarkOperations
from cloudet.core.array_backend import set_default_backend
from cloudet.data.store import load_manifest
from cloudet.data.spatial_cache import display_key
from cloudet.gui.mark.session_ui import MarkPresentation, BUSY_MESSAGE, InputGate
from cloudet.gui.mark.edit_state import EditStateMixin
from cloudet.gui.mark.browser import Browser
from cloudet.gui.mark.constants import OPEN_SCAN_ACCENT
from cloudet.gui.mark.render_panel import RenderPanel
from cloudet.gui.mark.scans import MarkScans
from cloudet.gui.mark.scan_import import ScanImport
from cloudet.gui.mark.scan_markers import ScanMarkers
from cloudet.gui.mark.sticker_panel import StickerPanel
from cloudet.gui.mark.browser_controls import BrowserControls

__all__ = ["MarkPage"]


class MarkPage(EditStateMixin, MarkPresentation, QWidget):
    """Keep the Mark widgets attached to the window's shared project."""

    @property
    def scans(self):
        return self.outer.project_state.view.scans

    @property
    def registration_doc(self):
        return self.outer.project_state.view.registration

    def scans_added(self, scans):
        """Publish the catalog produced by adding scans."""
        self.outer.reload_registration(scans=scans)

    @property
    def model(self):
        return self.outer.project_state.mark

    @model.setter
    def model(self, value):
        self.outer.project_state.bind_mark(value)

    def background_operation_pending(self) -> bool:
        return hasattr(self, "operations") and self.operations.busy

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
            self.uv_panel.display_values(), self.uv_panel.region_bounds,
            self.groups_panel.autofit_cb.isChecked(), self.groups_panel.snap_front_cb.isChecked(),
            self.groups_panel.multiplane_cb.isChecked(), self.append_cb.isChecked(),
        )
        return MarkInputs(self.open_scan, self.full_points, model.doc() if model else None, parameters)

    def run_mark_operation(self, steps):
        """Submit a work sequence through the Mark edit boundary."""
        self.operations.start(steps)

    def finish_mark_step(self, apply):
        """Apply a finished step through the ordinary Mark error and render scope."""
        self.outer.guard(apply, workspace="mark", completing=True)

    def add_cloud_at_startup(self, path: Path) -> None:
        self.scan_import.open_startup_cloud(path)

    def __init__(self, outer):
        super().__init__(outer.pages)
        self.outer = outer
        self.guard = partial(outer.guard, workspace="mark")
        self.status = partial(outer.status, workspace="mark")
        self.status_now = partial(outer.status_now, workspace="mark")
        self.status_message = partial(outer.status_message, workspace="mark")
        self._input_widgets = ()

    def ensure_scan_docks(self):
        """Restore the Mark tools when opening a scan."""
        self.outer.dockset.show_required("mark")

    def build(self) -> None:
        # The stack has already allocated this page's geometry. In particular,
        # the VTK interactor creates its native surface in its constructor.
        outer = self.outer
        self.workspace = "mark"
        self._input_gate = InputGate(outer, self.notice_mark_input)
        self.operations = MarkOperations(
            self, outer.project_state, self.mark_operation_snapshot, self.finish_mark_step, self._input_gate,
        )
        self.operations.finished.connect(outer.job_queue.flush)
        self.groups_panel = Browser(
            self, on_grid_cache_read=lambda: self.status_now("Checking for a cached spatial index …"),
            save_pending_export=self._save_pending_sticker_export,
            scan_accent=OPEN_SCAN_ACCENT,
        )
        self.settings_panel = MarkSettings(self)
        self.render_panel = RenderPanel(self)
        self.uv_panel = Face(self, self.run_mark_operation)
        self.feature_panel = MarkerTools(self, execute_steps=self.run_mark_operation,
                                         refresh_markers=self.uv_panel.refresh_markers)
        self.scan_markers = ScanMarkers(self)
        self.scans_panel = MarkScans(self)
        self.scan_import = ScanImport(self)
        self.stickers = StickerPanel(self)
        self.browser_controls = BrowserControls(self)

        self.project_root = outer.project_root
        self.set_work_dir(self.project_root)
        self.settings = deepcopy(outer.settings)
        set_default_backend(self.settings.detection.compute_backend)
        self._n_displayed = 0
        self._settings_dirty = False
        self._status_default = "Ready"
        self.closed = False

        plot_header = self._build_plotter()

        self.groups_panel.build_dock()
        self.settings_panel.move_point_sizes(plot_header)
        self.uv_panel.build_uv_dock()
        self.stickers.build_markers_dock()
        self.browser_controls.build()
        self._bind_widget_input()
        for pane in (self, self.browser_dock, self.uv_dock, self.markers_dock):
            follow_button_colours(pane, writes=(self.save_all_btn, self.stickers.export_button, self.apply_btn))
        self._bind_keys(outer.keys)
        self.refresh_status_default()
        self._view_prepare = self._prepare_view_inputs
        self._view_sync = self._sync_view_listeners

    def _build_plotter(self):
        """Create the viewport after its page has a place in the window."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.plotter = make_embedded_vtk_view(self)
        render_while_visible(self.plotter)
        self.install_render_hold()
        plot_header = QWidget()
        layout.addWidget(plot_header)
        layout.addWidget(self.plotter, 1)
        self.plotter.set_background("white")
        self.plotter.add_axes()
        self.plotter.enable_point_picking(
            callback=self.groups_panel.pick_point,
            show_message=False,
            use_picker=True,
            show_point=False,
            tolerance=0.01,
        )
        return plot_header

    def _bind_keys(self, keys):
        keys.add("mark", {
            "Ctrl+S": lambda: self.guard(self.groups_panel.save_all_groups),
            "F": lambda: self.guard(self.groups_panel.fit_active_group),
            "Backspace": lambda: self.guard(self.groups_panel.delete_active_selection),
            "M": self.append_cb.toggle,
            "V": self.solo_cb.toggle,
        })
        # The VTK interactor handles depth keys even while its canvas has focus.
        keys.add_view_keys("mark", self.plotter, {
            key: lambda delta=delta: self.guard(lambda: self.groups_panel.cycle_pick_depth(delta))
            for key, delta in (("greater", 1), (">", 1), ("less", -1), ("<", -1))
        })

    def _bind_widget_input(self):
        plot = self.uv_panel.plot_widget
        bin_editor = self.uv_panel.uv_bin_mm_spin
        self._face_key_targets = (plot, plot.viewport())
        self._input_widgets = (*self._face_key_targets, bin_editor, bin_editor.lineEdit(), self.tree.viewport())
        for widget in self._input_widgets:
            widget.installEventFilter(self)

    def registration_changed(self):
        """Update the Markers table from the registration already in memory."""
        self.stickers.fill_rows()

    def start_project(self) -> None:
        self.status(self._status_default)
        manifest = load_manifest(self.project_dir) or {}
        self.set_cloud_source(manifest.get("source", {}).get("path", ""))
        self.scans_panel.start_project(self.project_dir)
        self.signals.notify(self.signals.project_changed)

    def _prepare_view_inputs(self) -> None:
        if not self.closed and len(self.full_points) and self.base_display_xyz is None:
            self.groups_panel.prepare_display_points()

    def _sync_view_listeners(self) -> None:
        if self.closed:
            return  # a queued display result can arrive after the VTK view has closed
        with self.rendering_held():
            self.render_panel.sync_view()
            self.scan_markers.sync_overlays()

    def sync_action_states(self):
        super().sync_action_states()
        if self.stickers.export_pending:
            self.save_all_btn.setEnabled(True)

    def set_settings_dirty(self, dirty):
        self._settings_dirty = bool(dirty)
        if self.settings_dirty_label is None:
            return
        count = sum(map(len, self.settings_panel.changed_fields())) if dirty else 0
        self._settings_dirty = bool(count)
        self.settings_dirty_label.setText(f"{count} changed, not applied" if count else "")
        self.apply_btn.setEnabled(bool(count))

    def eventFilter(self, watched, event):  # noqa: N802 (Qt)
        if self.closed:
            return False
        if self.uv_panel.display_key(watched, event):
            return True
        if (watched in getattr(self, "_face_key_targets", ()) and self.outer.workspace == "mark"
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
        """Apply the user's decision when leaving the Mark workspace."""
        complete = self.prepare_leave(closing=closing)
        if complete is None:
            return False
        complete()
        return True

    def prepare_leave(self, *, closing=False) -> Callable[[], None] | None:
        """Ask how to handle Mark changes and return the action to apply later."""
        stickers = self.stickers
        if not (self.scans_panel.has_dirty_groups() or stickers.export_pending):
            return lambda: None
        action = "closing" if closing else "leaving"
        message = f"Save Mark changes before {action}?"
        buttons = QMessageBox.Save | QMessageBox.Cancel
        if stickers.export_pending:
            message = f"Sticker export is still pending. Save and export before {action}?"
        else:
            buttons |= QMessageBox.Discard
        box = QMessageBox(QMessageBox.Question, "Unsaved Mark changes", message, buttons, self.outer)
        box.setDefaultButton(QMessageBox.Save)
        follow_button_colours(box, writes=(box.button(QMessageBox.Save),))
        answer = self.outer.run_dialog(box)
        if answer == QMessageBox.Save:
            return stickers.save_all_scans
        if answer == QMessageBox.Discard:
            return stickers.discard_pending_marker_edits
        return None

    def _save_pending_sticker_export(self):
        stickers = self.stickers
        if not stickers.export_pending or self.scans_panel.has_dirty_groups():
            return False
        # A retry uses the groups already committed to disk.
        stickers.save_all_scans()
        return True

    @property
    def face_map_plot(self):
        return self.uv_panel.map_plot

    @property
    def face_map_data(self):
        return self.uv_panel.data

    @property
    def active_circle_for_face(self):
        return self._active_circle_index if self._tree_focus == "circle" else None

    def finish_background(self) -> None:
        self.closed = True
        # A dock and its handlers now live on different branches of the window.
        for widget in self._input_widgets:
            widget.removeEventFilter(self)
        self.operations.close()
        self.feature_panel.close_review()
        self.uv_panel.stop_background()
        self.groups_panel.finish_background()
        self.render_panel.finish_background()
