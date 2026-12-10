"""Coordinate a project’s Mark Browser, cloud, Face and Markers."""

from __future__ import annotations

from copy import deepcopy
from functools import partial
from typing import Callable

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtWidgets import QMessageBox, QVBoxLayout, QWidget

from cloudet.gui.common.button_colours import follow_button_colours
from cloudet.gui.mark.settings_panel import MarkSettings
from cloudet.gui.mark.face import Face
from cloudet.gui.mark.marker_tools import MarkerTools
from cloudet.gui.common.scene_content import CameraFit, SceneContent
from cloudet.gui.mark.job_inputs import MarkInputs
from cloudet.core.array_backend import set_default_backend
from cloudet.data.store import load_manifest
from cloudet.data.spatial_cache import display_key
from cloudet.gui.mark.feedback import MarkFeedback
from cloudet.gui.mark.state import MarkState
from cloudet.gui.mark.edit_state import MarkEdits
from cloudet.gui.mark.browser import Browser
from cloudet.gui.mark.constants import OPEN_SCAN_ACCENT
from cloudet.gui.mark.render_panel import RenderPanel
from cloudet.gui.mark.scans import MarkScans
from cloudet.gui.mark.scan_import import ScanImport
from cloudet.gui.mark.scan_markers import ScanMarkers
from cloudet.gui.mark.sticker_panel import StickerPanel
from cloudet.gui.mark.browser_controls import BrowserControls

__all__ = ["MarkPage"]


class MarkPage(QWidget):
    """Coordinate the Mark controls with the shared project and view."""

    def mark_operation_snapshot(self) -> MarkInputs:
        """Identify the scan, settings and edit state a worker read."""
        model = self.outer.project_state.mark
        parameters = (
            self.state.settings.detection, self.state.settings.features, self.state.settings.markers,
            display_key(self.state.settings.view), self.uv_diameter_mm_spin.value(),
            self.uv_panel.display_values(), self.uv_panel.region_bounds,
            self.groups_panel.autofit_cb.isChecked(), self.groups_panel.snap_front_cb.isChecked(),
            self.groups_panel.multiplane_cb.isChecked(), self.append_cb.isChecked(),
        )
        return MarkInputs(self.state.open_scan, self.state.full_points, model.doc() if model else None, parameters)

    def run_mark_operation(self, steps):
        """Submit a work sequence through the Mark edit boundary."""
        self.outer.job_queue.sequence.start(
            "mark operation", steps, snapshot=self.mark_operation_snapshot,
            apply=partial(self.outer.guard, workspace="mark", completing=True),
        )

    def __init__(self, outer):
        super().__init__(outer.pages)
        self.outer = outer
        self.state = MarkState(outer.project_state)
        self.edits = MarkEdits(outer.project_state, changed=self._edit_changed, unreadable=self._warn_unreadable)
        self.feedback = MarkFeedback(self.state)
        self.closed = False
        self.tree = None
        self.fit_btn = None
        self.settings_dirty_label = None
        self._input_widgets = ()

    def build(self) -> None:
        # The stack has already allocated this page's geometry. In particular,
        # the VTK interactor creates its native surface in its constructor.
        outer = self.outer
        self.groups_panel = Browser(
            self, on_grid_cache_read=lambda: self.outer.status_now("Checking for a cached spatial index …", workspace="mark"),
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

        self.state.set_work_dir(outer.project_state.view.root)
        self.state.settings = deepcopy(outer.project_state.view.settings)
        set_default_backend(self.state.settings.detection.compute_backend)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        plot_header = QWidget()
        layout.addWidget(plot_header)

        self.groups_panel.build_dock()
        self.settings_panel.move_point_sizes(plot_header)
        self.uv_panel.build_uv_dock()
        self.stickers.build_markers_dock()
        self.browser_controls.build()
        self._bind_widget_input()
        for pane in (self, self.browser_dock, self.uv_dock, self.markers_dock):
            follow_button_colours(pane, writes=(self.save_all_btn, self.stickers.export_button, self.apply_btn))
        self._bind_keys(outer.keys)
        outer.view_sessions.attach_controls(outer.mark_view.presentation, self, self.groups_panel.pick_point)
        self.state.set_view_listener(prepare=self._prepare_view_inputs, sync=self._sync_view_listeners)
        self._unsubscribe_project = outer.project_state.subscribe(self._project_changed)

    def _project_changed(self, fields):
        if self.outer.workspace == "mark" and "registration" in fields:
            self.stickers.fill_rows()


    def _bind_keys(self, keys):
        keys.add("mark", {
            "Ctrl+S": lambda: self.outer.guard(self.groups_panel.save_all_groups, workspace="mark"),
            "F": lambda: self.outer.guard(self.groups_panel.fit_active_group, workspace="mark"),
            "Backspace": lambda: self.outer.guard(self.groups_panel.delete_active_selection, workspace="mark"),
            "M": self.append_cb.toggle,
            "V": self.solo_cb.toggle,
        })
        # The VTK interactor handles depth keys even while its canvas has focus.
        keys.add_view_keys("mark", self.outer.view3d.plotter, {
            key: lambda delta=delta: self.outer.guard(lambda: self.groups_panel.cycle_pick_depth(delta), workspace="mark")
            for key, delta in (("greater", 1), (">", 1), ("less", -1), ("<", -1))
        })

    def _bind_widget_input(self):
        plot = self.uv_panel.plot_widget
        bin_editor = self.uv_panel.uv_bin_mm_spin
        self._face_key_targets = (plot, plot.viewport())
        self._input_widgets = (*self._face_key_targets, bin_editor, bin_editor.lineEdit(), self.tree.viewport())
        for widget in self._input_widgets:
            widget.installEventFilter(self)

    def start_project(self) -> None:
        self.outer.status(self.feedback.ready_text(), workspace="mark")
        manifest = load_manifest(self.state.project_dir) or {}
        self.state.set_cloud_source(manifest.get("source", {}).get("path", ""))
        self.scans_panel.start_project(self.state.project_dir)

    def _prepare_view_inputs(self) -> None:
        if not self.closed and len(self.state.full_points) and self.state.base_display_xyz is None:
            self.groups_panel.prepare_display_points()

    def _sync_view_listeners(self) -> None:
        if self.closed:
            return  # a queued display result can arrive after the VTK view has closed
        clouds, outlines = self.render_panel.scene_geometry()
        contacts, marks, labels = self.scan_markers.scene_geometry()
        self.outer.mark_view.update(SceneContent(
            clouds=clouds + contacts, meshes=outlines + marks, labels=labels, fit=CameraFit.KEEP,
        ))

    def _edit_changed(self, change):
        with self.outer.view3d.rendering_held():
            self.groups_panel.refresh_tree()
            self.uv_panel.show_uv_for_selection()
            self.state.view_inputs_changed()
            self.sync_action_states()
            self.stickers.edit_changed(change)

    def _warn_unreadable(self, count, message):
        self.outer.status(f"{count} unreadable group(s) kept on disk", workspace="mark")
        QTimer.singleShot(0, self, lambda: QMessageBox.warning(self, "Unreadable groups", message))

    def sync_action_states(self):
        """Update the Browser commands for the current selection."""
        if self.fit_btn is None:
            return
        group_count = len(self.edits.groups)
        has_cloud = len(self.state.full_points) > 0
        active = self.edits.active_group() is not None
        selected = len(self.groups_panel.selected_group_ids()) if self.tree is not None else 0
        self.fit_btn.setEnabled(active and has_cloud)
        self.fit_all_btn.setEnabled(bool(group_count) and has_cloud)
        self.merge_btn.setEnabled(selected >= 2 and has_cloud)
        self.delete_btn.setEnabled(active)
        self.save_all_btn.setEnabled((bool(group_count) and has_cloud) or self.stickers.export_pending)
        self.group_count_label.setText(f"{group_count} groups")

    def set_settings_dirty(self, dirty):
        if self.settings_dirty_label is None:
            return
        count = sum(map(len, self.settings_panel.changed_fields())) if dirty else 0
        self.settings_dirty_label.setText(f"{count} changed, not applied" if count else "")
        self.apply_btn.setEnabled(bool(count))

    def eventFilter(self, watched, event):  # noqa: N802 (Qt)
        if self.closed:
            return False
        if self.browser_controls.tooltip_event(watched, event) or self.uv_panel.display_key(watched, event):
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

    def finish_background(self) -> None:
        self.closed = True
        self._unsubscribe_project()
        # A dock and its handlers now live on different branches of the window.
        for widget in self._input_widgets:
            widget.removeEventFilter(self)
        self.feature_panel.close_review()
        self.uv_panel.stop_background()
        self.groups_panel.finish_background()
        self.render_panel.finish_background()
