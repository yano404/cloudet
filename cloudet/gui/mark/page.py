"""Coordinate a project’s Mark Browser, cloud, Plane and Markers."""

from __future__ import annotations

from collections import deque
from contextlib import ExitStack
from copy import deepcopy
from typing import Callable

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMessageBox, QVBoxLayout, QWidget

from cloudet.gui.common.button_colours import follow_button_colours
from cloudet.gui.common.plot_settings import PlotSettings
from cloudet.gui.common.point_sizes import PointSizes
from cloudet.gui.common.preferences import CACHE_FIELD, COMPUTE_FIELD, DISPLAY_FIELDS, POINT_SIZE_FIELDS
from cloudet.gui.mark.duplicate_stickers import DuplicateStickers
from cloudet.gui.mark.merge_preview import MergePreview
from cloudet.gui.mark.settings_panel import MarkSettings
from cloudet.gui.mark.plane_view import PlaneView
from cloudet.gui.common.scene_content import CameraFit, SceneContent
from cloudet.gui.mark.job_inputs import MarkInputs
from cloudet.core.array_backend import resolve_compute_backend
from cloudet.data.manifest import load_manifest
from cloudet.data.spatial_cache import display_key
from cloudet.gui.mark.feedback import MarkFeedback
from cloudet.gui.mark.state import MarkState
from cloudet.gui.mark.edit_state import MarkEdits
from cloudet.gui.mark.browser import Browser
from cloudet.gui.mark.render_panel import RenderPanel
from cloudet.gui.mark.scans import MarkScans
from cloudet.gui.mark.scan_import import ScanImport
from cloudet.gui.mark.scan_markers import ScanMarkers, StickerTarget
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
            self.state.settings.rules.mark_merge_opening_mm,
            self.window().preferences.compute_backend,
            display_key(self.state.view_settings), self.face.controls.diameter.value(),
            self.face.display_values(), self.face.region_bounds,
            self.browser.autofit_cb.isChecked(), self.browser.snap_front_cb.isChecked(),
            self.browser.multiplane_cb.isChecked(), self.browser.append_cb.isChecked(),
        )
        return MarkInputs(self.state.open_scan, self.state.full_points, model.doc() if model else None, parameters)

    def run_mark_operation(self, steps):
        """Submit a work sequence through the Mark edit boundary."""
        self.window().run_steps("mark operation", steps, workspace="mark", snapshot=self.mark_operation_snapshot)

    def __init__(self, window):
        super().__init__(window.pages)
        self.state = MarkState(window.project_state, view_preferences=lambda: window.preferences.view)
        self.edits = MarkEdits(window.project_state, saved=window.files.adopt_mark_planes,
                               changed=self._edit_changed, unreadable=self._warn_unreadable)
        self.feedback = MarkFeedback(self.state, lambda: window.preferences.compute_backend)
        self.closed = False
        self._input_widgets = ()
        self._plane_warnings = deque()
        self._work = ExitStack()
        self._work.callback(self._plane_warnings.clear)
        self._work.callback(self.edits.close)
        self._work.callback(self.state.set_view_listener, prepare=None, sync=None)

    def show_workspace_caption(self):
        """Show the scan being marked and its coordinate frame in the window."""
        scan = self.state.open_scan
        window = self.window()
        window.context_label.setText(f"Scan: {scan}" if scan is not None else "Add scans to begin")
        window.context_label.setToolTip(f"scans/{scan}/\nregistration/markers.json" if scan is not None else "")
        window.frame_label.setText("frame: the scan's own (as exported)")
        window.context_label.show()
        window.frame_label.show()
        self._update_pane_prompt()

    def build(self) -> None:
        # The stack has already allocated this page's geometry. In particular,
        # the VTK interactor creates its native surface in its constructor.
        window = self.window()
        self.state.set_work_dir(window.project_state.view.root)
        self.state.settings = deepcopy(window.project_state.view.settings)

        self.settings_panel = MarkSettings(self)
        self.render_panel = RenderPanel(self)
        self._work.callback(self.render_panel.finish_background)
        self.face = PlaneView(self, self.run_mark_operation)
        self._work.callback(self.face.stop_background)
        self._work.callback(self.face.features.close_review)
        self.scan_markers = ScanMarkers(self)
        self.scans = MarkScans(self)
        window.mark_plane_requests.subscribe(self.show_requested_plane)
        self._work.callback(window.mark_plane_requests.close)
        window.lifetime.views.callback(self.scans.release_clouds)
        self.scan_import = ScanImport(self)
        self.sticker_recording = StickerRecording(window.project_state.view.root)
        self.duplicate_stickers = DuplicateStickers(self)
        self.stickers = StickerPanel(self)
        self.merge_preview = MergePreview(self)
        self._work.callback(self.merge_preview.close)
        self.browser = Browser(
            self, self.settings_panel.widget,
            on_grid_cache_read=lambda: window.status_now("Checking for a cached spatial index …", workspace="mark"),
            save_pending_export=self._save_pending_sticker_export,
        )
        self._work.callback(self.browser.cloud.finish_background)
        self._work.callback(self._unbind_widget_input)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        plot_header = QWidget()
        layout.addWidget(plot_header)

        self._build_point_sizes(plot_header)
        self.browser.plane_tree.refresh_tree()
        self._bind_widget_input()
        writes = (self.browser.save_all_btn, self.stickers.export_button, self.settings_panel.apply_btn)
        for pane in (self, self.browser.dock, self.face.dock, self.stickers.dock):
            follow_button_colours(pane, writes=writes)
        self._bind_keys(window.keys)
        window.view_sessions.attach_controls(window.mark_view.presentation, self, self.browser.plane_actions.pick_point)
        self._mount_pane_prompt()
        self.state.set_view_listener(prepare=self._prepare_view_inputs, sync=self.publish_view)
        window.project_state.subscribe(self._project_changed)

    def _mount_pane_prompt(self):
        window = self.window()
        prompt = QLabel("Use the View menu to reopen a pane.")
        prompt.setObjectName("card")
        prompt.setAutoFillBackground(True)
        prompt.setAttribute(Qt.WA_TransparentForMouseEvents)
        window.view_sessions.attach_prompt(window.mark_view.presentation, prompt)
        for name in window.dockset.names_of("mark"):
            window.dockset.docks[name].visibilityChanged.connect(self._update_pane_prompt)
        self._update_pane_prompt()

    def _update_pane_prompt(self):
        window = self.window()
        presentation = window.mark_view.presentation
        panes = window.dockset.names_of("mark")
        presentation.prompt.widget.setVisible(
            window.view_sessions.active is presentation and all(window.dockset.docks[name].isHidden() for name in panes)
        )

    def show_requested_plane(self, scan, plane):
        """Select the requested plane after its scan has been opened."""
        self.scans.open_scan(scan, on_open=lambda: self.window().project_state.mark.select(plane))

    def _build_point_sizes(self, header):
        self.point_sizes = PointSizes(self.state.view_settings, self.state.set_point_sizes)
        self.plot_settings = PlotSettings(header, "3D point sizes", self.point_sizes.form, overlay=False)
        layout = QHBoxLayout(header)
        layout.setContentsMargins(0, 0, 4, 0)
        hint = QLabel("P : Pick")
        hint.setContentsMargins(6, 0, 0, 0)
        layout.addWidget(hint)
        layout.addStretch()
        layout.addWidget(self.plot_settings)

    def reset_point_sizes(self):
        """Use local default point sizes when opening another scan."""
        self.state.reset_point_sizes()
        self.point_sizes.show_values(self.state.view_settings)

    def preferences_changed(self, changed):
        """Update the current view and its memory limit from the shared preferences."""
        sizes = changed.intersection(POINT_SIZE_FIELDS)
        if sizes:
            self.state.reset_point_sizes(sizes)
            self.point_sizes.show_values(self.state.view_settings)
        if changed.intersection(DISPLAY_FIELDS):
            self.browser.cloud.refresh_display()
        elif sizes:
            self.state.view_inputs_changed()
        if CACHE_FIELD in changed:
            self.scans.refresh_cache_budget()
        if COMPUTE_FIELD in changed and self.window().workspace == "mark":
            self.face.show_uv_for_selection()

    def detection_for_work(self, count):
        """Capture plane detection parameters and resolve the device for this job."""
        return self.state.settings.detection.on_device(self.compute_for_work(count))

    def compute_for_work(self, count):
        """Resolve the shared preference for an operation that supports GPU execution."""
        return resolve_compute_backend(self.window().preferences.compute_backend, n_points=count)

    def _project_changed(self, fields):
        if self.window().workspace == "mark" and "registration" in fields:
            self.stickers.fill_rows()


    def _bind_keys(self, keys):
        keys.add("mark", {
            "Ctrl+S": lambda: self.window().guard(self.browser.plane_actions.save_all_planes, workspace="mark"),
            "F": lambda: self.window().guard(self.browser.plane_actions.fit_active_plane, workspace="mark"),
            "Backspace": lambda: self.window().guard(self.browser.plane_tree.edits.delete_active_selection, workspace="mark"),
            "M": self.browser.append_cb.toggle,
            "V": self.browser.solo_cb.toggle,
        })
        # The VTK interactor handles depth keys even while its canvas has focus.
        keys.add_view_keys("mark", self.window().view3d.plotter, {
            key: lambda delta=delta: self.window().guard(lambda: self.browser.plane_actions.cycle_pick_depth(delta), workspace="mark")
            for key, delta in (("greater", 1), (">", 1), ("less", -1), ("<", -1))
        })

    def _bind_widget_input(self):
        plot = self.face.plot_widget
        bin_editor = self.face.uv_bin_mm_spin
        self._face_key_targets = (plot, plot.viewport())
        self._input_widgets = (*self._face_key_targets, bin_editor, bin_editor.lineEdit(), self.browser.tree.viewport())
        for widget in self._input_widgets:
            widget.installEventFilter(self)

    def _unbind_widget_input(self):
        for widget in self._input_widgets:
            widget.removeEventFilter(self)

    def start_project(self) -> None:
        self.window().status(self.feedback.ready_text(), workspace="mark")
        manifest = load_manifest(self.state.project_dir) or {}
        self.state.set_cloud_source(manifest.get("source", {}).get("path", ""))
        self.scans.start_project(self.state.project_dir)

    def _prepare_view_inputs(self) -> None:
        if not self.closed and len(self.state.full_points) and self.state.base_display_xyz is None:
            self.browser.cloud.prepare_display_points()

    def publish_view(self, camera=None) -> None:
        """Publish the prepared Mark geometry and optional scan viewpoint together."""
        if self.closed:
            return  # a queued display result can arrive after the VTK view has closed
        clouds, outlines = self.render_panel.scene_geometry()
        strokes, regions, targets = self.render_panel.selectable_planes()
        contacts, marks, labels, centres = self.scan_markers.scene_geometry()
        warnings, distances, duplicates = self.duplicate_stickers.scene()
        self.window().mark_view.update(SceneContent(
            clouds=clouds + contacts, meshes=outlines + regions + marks, labels=labels,
            strokes=strokes + warnings, points=centres + distances, targets=targets + duplicates + self.scan_markers.targets(centres),
            on_pick=self._pick_scene_mark, on_region=self._pick_scene_region, on_escape=self._escape_scene,
            fit=CameraFit.KEEP,
        ), camera=camera)

    def _pick_scene_mark(self, identity, modifiers):
        if isinstance(identity, int):
            self.browser.plane_tree.pick_planes((identity,), modifiers)
        elif isinstance(identity, StickerTarget):
            self.edits.select_marker(identity.marker)
        else:
            self.duplicate_stickers.rename(identity)

    def _pick_scene_region(self, identities, modifiers):
        self.browser.plane_tree.pick_planes(identities, modifiers, rectangle=True)

    def _escape_scene(self):
        if self.face.uv_fit_circle_btn.isChecked():
            self.face.uv_fit_circle_btn.setChecked(False)
            return
        self.window().project_state.mark.select_planes(())

    def _edit_changed(self, change):
        with self.window().view3d.rendering_held():
            if change.kinds == {"view"}:
                self.browser.plane_tree.reflect_view()
            else:
                self.browser.plane_tree.refresh_tree()
            self.face.show_uv_for_selection()
            self.browser.sync_action_states()
            if change.kinds == {"view"}:
                self.state.view_inputs_changed()
            else:
                self.stickers.edit_changed(change)

    def _warn_unreadable(self, count, message):
        window = self.window()
        window.status(f"{count} unreadable plane(s) kept on disk", workspace="mark")
        self._plane_warnings.append(message)
        self.show_plane_warnings()

    def show_plane_warnings(self):
        """Deliver pending warnings outside the edit, when Mark can show them."""
        if self._plane_warnings:
            self.window().lifetime.defer(self._deliver_plane_warnings)

    def _deliver_plane_warnings(self):
        while self._plane_warnings and not self.closed and self.window().workspace == "mark":
            QMessageBox.warning(self, "Unreadable planes", self._plane_warnings.popleft())

    def eventFilter(self, watched, event):  # noqa: N802 (Qt)
        if self.closed:
            return False
        kind = event.type()
        if kind in (QEvent.ToolTip, QEvent.Leave):
            return self.browser.tooltip_event(watched, event)
        if kind not in (QEvent.ShortcutOverride, QEvent.KeyPress):
            return False
        if self.face.display_key(watched, event):
            return True
        if (watched in self._face_key_targets and self.window().workspace == "mark"
                and self.face.uv_fit_circle_btn.isChecked() and event.key() == Qt.Key_Escape):
            # The graphics view can consume Escape before the dock's shortcut.
            if kind == QEvent.KeyPress:
                self.face.uv_fit_circle_btn.setChecked(False)
            event.accept()
            return True
        return False

    def confirm_leave(self) -> bool:
        """Apply the user's decision when leaving the Mark workspace."""
        complete = self._prepare_save("leaving")
        if complete is None:
            return False
        complete()
        return True

    def prepare_close(self) -> Callable[[], None] | None:
        """Ask how to handle Mark changes before the window closes."""
        return self._prepare_save("closing")

    def _prepare_save(self, action):
        stickers = self.stickers
        if not (self.scans.has_dirty_planes() or self.sticker_recording.export_pending):
            return lambda: None
        message = f"Save Mark changes before {action}?"
        buttons = QMessageBox.Save | QMessageBox.Cancel
        if self.sticker_recording.export_pending:
            message = f"Sticker export is still pending. Save and export before {action}?"
        else:
            buttons |= QMessageBox.Discard
        box = QMessageBox(QMessageBox.Question, "Unsaved Mark changes", message, buttons, self.window())
        box.setDefaultButton(QMessageBox.Save)
        follow_button_colours(box, writes=(box.button(QMessageBox.Save),))
        answer = self.window().dialogs.run(box)
        if answer == QMessageBox.Save:
            return stickers.save_all_scans
        if answer == QMessageBox.Discard:
            return stickers.discard_pending_marker_edits
        return None

    def _save_pending_sticker_export(self):
        stickers = self.stickers
        if not self.sticker_recording.export_pending or self.scans.has_dirty_planes():
            return False
        # A retry uses the planes already committed to disk.
        stickers.save_all_scans()
        return True

    def finish_background(self) -> None:
        """Disconnect the Mark page and release its requested work."""
        self.closed = True
        self._work.close()
