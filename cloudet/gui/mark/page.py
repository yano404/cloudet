"""Coordinate a project’s Mark Browser, cloud, Face and Markers."""

from __future__ import annotations

from copy import deepcopy
from typing import Callable

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtWidgets import QMessageBox, QVBoxLayout, QWidget

from cloudet.gui.common.button_colours import follow_button_colours
from cloudet.gui.mark.settings_panel import MarkSettings
from cloudet.gui.mark.face import Face
from cloudet.gui.common.scene_content import CameraFit, SceneContent
from cloudet.gui.mark.job_inputs import MarkInputs
from cloudet.core.array_backend import set_default_backend
from cloudet.data.manifest import load_manifest
from cloudet.data.spatial_cache import display_key
from cloudet.gui.mark.feedback import MarkFeedback
from cloudet.gui.mark.state import MarkState
from cloudet.gui.mark.edit_state import MarkEdits
from cloudet.gui.mark.browser import Browser
from cloudet.gui.mark.render_panel import RenderPanel
from cloudet.gui.mark.scans import MarkScans
from cloudet.gui.mark.scan_import import ScanImport
from cloudet.gui.mark.scan_markers import ScanMarkers
from cloudet.gui.mark.sticker_panel import StickerPanel
from cloudet.mark.sticker_export import StickerRecording

__all__ = ["MarkPage"]


class MarkPage(QWidget):
    """Coordinate the Mark controls with the shared project and view."""

    def mark_operation_snapshot(self) -> MarkInputs:
        """Identify the scan, settings and edit state a worker read."""
        model = self.window().project_state.mark
        parameters = (
            self.state.settings.detection, self.state.settings.features, self.state.settings.markers,
            display_key(self.state.settings.view), self.uv_panel.controls.diameter.value(),
            self.uv_panel.display_values(), self.uv_panel.region_bounds,
            self.groups_panel.autofit_cb.isChecked(), self.groups_panel.snap_front_cb.isChecked(),
            self.groups_panel.multiplane_cb.isChecked(), self.groups_panel.append_cb.isChecked(),
        )
        return MarkInputs(self.state.open_scan, self.state.full_points, model.doc() if model else None, parameters)

    def run_mark_operation(self, steps):
        """Submit a work sequence through the Mark edit boundary."""
        self.window().run_steps("mark operation", steps, workspace="mark", snapshot=self.mark_operation_snapshot)

    def __init__(self, window):
        super().__init__(window.pages)
        self.state = MarkState(window.project_state)
        self.edits = MarkEdits(window.project_state, changed=self._edit_changed, unreadable=self._warn_unreadable)
        self.feedback = MarkFeedback(self.state)
        self.closed = False
        self._input_widgets = ()

    def build(self) -> None:
        # The stack has already allocated this page's geometry. In particular,
        # the VTK interactor creates its native surface in its constructor.
        window = self.window()
        self.state.set_work_dir(window.project_state.view.root)
        self.state.settings = deepcopy(window.project_state.view.settings)
        set_default_backend(self.state.settings.detection.compute_backend)

        self.settings_panel = MarkSettings(self)
        self.render_panel = RenderPanel(self)
        self.uv_panel = Face(self, self.run_mark_operation)
        self.scan_markers = ScanMarkers(self)
        self.scans_panel = MarkScans(self)
        self.scan_import = ScanImport(self)
        self.sticker_recording = StickerRecording(window.project_state.view.root)
        self.stickers = StickerPanel(self)
        self.groups_panel = Browser(
            self, self.settings_panel.widget,
            on_grid_cache_read=lambda: window.status_now("Checking for a cached spatial index …", workspace="mark"),
            save_pending_export=self._save_pending_sticker_export,
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        plot_header = QWidget()
        layout.addWidget(plot_header)

        self.settings_panel.move_point_sizes(plot_header)
        self.groups_panel.groups.refresh_tree()
        self._bind_widget_input()
        writes = (self.groups_panel.save_all_btn, self.stickers.export_button, self.settings_panel.apply_btn)
        for pane in (self, self.groups_panel.dock, self.uv_panel.dock, self.stickers.dock):
            follow_button_colours(pane, writes=writes)
        self._bind_keys(window.keys)
        window.view_sessions.attach_controls(window.mark_view.presentation, self, self.groups_panel.planes.pick_point)
        self.state.set_view_listener(prepare=self._prepare_view_inputs, sync=self.publish_view)
        self._unsubscribe_project = window.project_state.subscribe(self._project_changed)

    def _project_changed(self, fields):
        if self.window().workspace == "mark" and "registration" in fields:
            self.stickers.fill_rows()


    def _bind_keys(self, keys):
        keys.add("mark", {
            "Ctrl+S": lambda: self.window().guard(self.groups_panel.planes.save_all_groups, workspace="mark"),
            "F": lambda: self.window().guard(self.groups_panel.planes.fit_active_group, workspace="mark"),
            "Backspace": lambda: self.window().guard(self.groups_panel.groups.delete_active_selection, workspace="mark"),
            "M": self.groups_panel.append_cb.toggle,
            "V": self.groups_panel.solo_cb.toggle,
        })
        # The VTK interactor handles depth keys even while its canvas has focus.
        keys.add_view_keys("mark", self.window().view3d.plotter, {
            key: lambda delta=delta: self.window().guard(lambda: self.groups_panel.planes.cycle_pick_depth(delta), workspace="mark")
            for key, delta in (("greater", 1), (">", 1), ("less", -1), ("<", -1))
        })

    def _bind_widget_input(self):
        plot = self.uv_panel.plot_widget
        bin_editor = self.uv_panel.uv_bin_mm_spin
        self._face_key_targets = (plot, plot.viewport())
        self._input_widgets = (*self._face_key_targets, bin_editor, bin_editor.lineEdit(), self.groups_panel.tree.viewport())
        for widget in self._input_widgets:
            widget.installEventFilter(self)

    def start_project(self) -> None:
        self.window().status(self.feedback.ready_text(), workspace="mark")
        manifest = load_manifest(self.state.project_dir) or {}
        self.state.set_cloud_source(manifest.get("source", {}).get("path", ""))
        self.scans_panel.start_project(self.state.project_dir)

    def _prepare_view_inputs(self) -> None:
        if not self.closed and len(self.state.full_points) and self.state.base_display_xyz is None:
            self.groups_panel.cloud.prepare_display_points()

    def publish_view(self, camera=None) -> None:
        """Publish the prepared Mark geometry and optional scan viewpoint together."""
        if self.closed:
            return  # a queued display result can arrive after the VTK view has closed
        clouds, outlines = self.render_panel.scene_geometry()
        contacts, marks, labels = self.scan_markers.scene_geometry()
        self.window().mark_view.update(SceneContent(
            clouds=clouds + contacts, meshes=outlines + marks, labels=labels, fit=CameraFit.KEEP,
        ), camera=camera)

    def _edit_changed(self, change):
        with self.window().view3d.rendering_held():
            self.groups_panel.groups.refresh_tree()
            self.uv_panel.show_uv_for_selection()
            self.state.view_inputs_changed()
            self.groups_panel.sync_action_states()
            self.stickers.edit_changed(change)

    def _warn_unreadable(self, count, message):
        self.window().status(f"{count} unreadable group(s) kept on disk", workspace="mark")
        QTimer.singleShot(0, self, lambda: QMessageBox.warning(self, "Unreadable groups", message))

    def eventFilter(self, watched, event):  # noqa: N802 (Qt)
        if self.closed:
            return False
        if self.groups_panel.tooltip_event(watched, event) or self.uv_panel.display_key(watched, event):
            return True
        if (watched in getattr(self, "_face_key_targets", ()) and self.window().workspace == "mark"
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
        if not (self.scans_panel.has_dirty_groups() or self.sticker_recording.export_pending):
            return lambda: None
        action = "closing" if closing else "leaving"
        message = f"Save Mark changes before {action}?"
        buttons = QMessageBox.Save | QMessageBox.Cancel
        if self.sticker_recording.export_pending:
            message = f"Sticker export is still pending. Save and export before {action}?"
        else:
            buttons |= QMessageBox.Discard
        box = QMessageBox(QMessageBox.Question, "Unsaved Mark changes", message, buttons, self.window())
        box.setDefaultButton(QMessageBox.Save)
        follow_button_colours(box, writes=(box.button(QMessageBox.Save),))
        answer = self.window().run_dialog(box)
        if answer == QMessageBox.Save:
            return stickers.save_all_scans
        if answer == QMessageBox.Discard:
            return stickers.discard_pending_marker_edits
        return None

    def _save_pending_sticker_export(self):
        stickers = self.stickers
        if not self.sticker_recording.export_pending or self.scans_panel.has_dirty_groups():
            return False
        # A retry uses the groups already committed to disk.
        stickers.save_all_scans()
        return True

    def finish_background(self) -> None:
        self.closed = True
        self._unsubscribe_project()
        # A dock and its handlers now live on different branches of the window.
        for widget in self._input_widgets:
            widget.removeEventFilter(self)
        self.uv_panel.features.close_review()
        self.uv_panel.stop_background()
        self.groups_panel.cloud.finish_background()
        self.render_panel.finish_background()
