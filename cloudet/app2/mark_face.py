"""Adapters for the reused Face map and marker controls in the Mark workspace."""

from dataclasses import dataclass, field

from PySide6.QtCore import QEvent, QTimer, Qt
from PySide6.QtWidgets import QFormLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QToolButton
from shiboken6 import isValid

from cloudet.app2.button_colours import follow_button_colours
from cloudet.app2.face_markers import FaceMarkers, FaceViewLegend
from cloudet.app2.plot_settings import PlotSettings
from cloudet.ui.edit_state import entity_signature
from cloudet.ui.feature_panel import CircularFeaturePanel
from cloudet.ui.one_at_a_time import OneAtATime
from cloudet.ui.uv_panel import UvPanel, NO_CLOUD, PLANE_NO_MAP, SameObject
from cloudet.ui.widgets import make_collapsible_card
from cloudet.ui.workers import ComputeWorker

__all__ = ["MarkFace", "MarkFeatures"]

_READING_MAP = "Building the residual map …"


@dataclass(frozen=True)
class _MapRequest:
    key: tuple
    compute: object = field(compare=False, repr=False)


class MarkFeatures(CircularFeaturePanel):
    def _on_feature_height_changed(self, value):
        super()._on_feature_height_changed(value)
        self.win.uv_panel.refresh_markers()

    def _open_feature_review(self):
        super()._open_feature_review()
        if self._feat_review is not None:
            follow_button_colours(self._feat_review)

    def _accept_feature_review(self, dialog, keep):
        # An accepted edit can close and delete the candidate dialog during a pump.
        if self.win.guard(lambda: self._accept_feature_candidates(keep)) and isValid(dialog):
            dialog.close()


class MarkFace(UvPanel):
    region_hint = None
    face_markers = None

    def __init__(self, win):
        super().__init__(win)
        self._map_jobs = OneAtATime(self._start_map)

    def _plane_map_key(self, group, plane):
        return (self.win.open_scan, group["id"], SameObject(group["indices"]), entity_signature(plane),
                self.map_key(group, plane, "plane"))

    def _on_uv_timer(self):
        if self.win.closed:
            self._uv_scheduled = False
            return
        target = self.current_target()
        if isinstance(target, str) or target[2] != "plane" or self.win.pumping:
            super()._on_uv_timer()
            return
        self._uv_scheduled = False
        group, plane, kind = target
        if self.map_state(group, plane, kind) != "missing":
            return
        key = self._plane_map_key(group, plane)
        wanted = self._map_jobs.wanted
        if wanted is not None and wanted.key == key:
            return
        compute = self.map_computation(group, plane, kind)
        if compute is None:
            self.store_map(plane, key[-1], None, NO_CLOUD)
            self.show_uv_for_selection()
            return
        self._map_jobs.request(_MapRequest(key, compute))

    def _start_map(self, request):
        self.win.status(_READING_MAP)
        worker = ComputeWorker(request.compute, self.win)
        worker.finished.connect(lambda: self.win.outer.finish_job(worker, lambda: self._map_finished(request, worker)))
        worker.start()

    def _map_finished(self, request, worker):
        if not self._map_jobs.done(request):
            if self._map_jobs.running is None and self.win.statusBar().currentMessage() == _READING_MAP:
                self.win.status("Residual map cancelled")
            return
        target = self.current_target()
        if isinstance(target, str):
            return
        group, plane, kind = target
        if kind != "plane" or self._plane_map_key(group, plane) != request.key:
            return
        if self.map_state(group, plane, kind) != "missing":
            return  # an explicit fit or display operation has already made this map
        error = worker.error
        if error is None:
            self.store_map(plane, request.key[-1], worker.result)
            message = "Residual map ready"
        else:
            reason = PLANE_NO_MAP if isinstance(error, ValueError) else f"Residual map failed: {error}"
            self.store_map(plane, request.key[-1], None, reason)
            message = reason
        if self.win.statusBar().currentMessage() == _READING_MAP:
            self.win.status(message)
        self.show_uv_for_selection()

    def stop_background(self):
        self._map_jobs.cancel()
        if self.face_markers is not None:
            self.face_markers.stop_views()

    def add_display_settings(self, content):
        display = next(b.parentWidget() for b in content.findChildren(QToolButton, "sectionTitle")
                       if b.text() == "DISPLAY")
        self._display_bin = self.uv_bin_mm_spin.value()
        self.uv_bin_mm_spin.setKeyboardTracking(False)
        self.uv_bin_mm_spin.installEventFilter(self.win)
        self.uv_bin_mm_spin.lineEdit().installEventFilter(self.win)
        form = QFormLayout()
        form.addRow("Bin size", self.uv_bin_mm_spin)
        form.addRow("Range ±", self.uv_range_spin)
        self.uv_apply_display_btn.hide()
        self.uv_apply_display_btn.deleteLater()
        display.hide()
        display.deleteLater()
        self.plot_widget.setToolTip("Wheel: zoom. Drag: pan. Cmd/Ctrl+drag: select a region.")
        self.display_settings = PlotSettings(self.plot_widget, "Map display", form)
        self.display_settings.popup.dismissed.connect(self.commit_bin)
        self._display_timer = QTimer(self.win)
        self._display_timer.setSingleShot(True)
        self._display_timer.timeout.connect(self._apply_display_when_idle)
        self.uv_range_spin.valueChanged.connect(self._range_changed)

    def add_marker_controls(self, content):
        title = next(b for b in content.findChildren(QToolButton, "sectionTitle") if b.text() == "SELECTION")
        fit_card = title.parentWidget()
        self._compact_card(fit_card, "FIT")
        fit_card.setStyleSheet("""
            QPushButton#secondaryBtn:hover:enabled {
                border-color: palette(dark);
            }
            QPushButton#secondaryBtn:checked:enabled {
                background: palette(highlight);
                border-color: palette(highlight);
                color: palette(highlighted-text);
            }
        """)
        body = self.uv_refit_btn.parentWidget().layout()
        hint = body.takeAt(0).widget()
        hint.hide()
        hint.deleteLater()
        old_actions = body.takeAt(0)
        settings = QHBoxLayout()
        settings.addItem(body.takeAt(0))  # Φ
        settings.addItem(body.takeAt(0))  # step h
        marker_actions = body.itemAt(0).layout()
        detect = self.win.feature_panel.feat_detect_btn
        marker_actions.removeWidget(detect)
        marker_actions.insertWidget(0, detect)
        body.insertLayout(0, settings)
        body.setSpacing(3)

        self.uv_fit_circle_btn.setToolTip("Press, then click near a marker centre on the map. Esc cancels.")
        self.uv_refit_btn.setText("Fit plane in region")
        self.uv_refit_btn.setToolTip("Fit a plane to the points in the region. The original plane is kept.")
        self.uv_clear_rect_btn.setText("Clear region")
        self.uv_clear_rect_btn.setToolTip("Clear the selected region.")
        self.uv_clear_refit_btn.setText("Undo plane in region")
        self.uv_clear_refit_btn.setToolTip("Remove the last plane fitted in a region and return to the previous plane.")

        self.region_hint = QLabel()
        self.region_hint.setObjectName("muted")
        self.region_hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        body.addWidget(self.region_hint)
        self.fit_region_btn = QPushButton("Fit marker in region")
        self.fit_region_btn.setToolTip("Fit the marker rim using only points in the selected region.")
        self.fit_region_btn.clicked.connect(lambda: self.win.guard(self._fit_circle_uv_selection))
        for button in (self.uv_refit_btn, self.uv_clear_rect_btn, self.uv_clear_refit_btn):
            old_actions.removeWidget(button)
        old_actions.setContentsMargins(0, 0, 0, 0)
        old_actions.addWidget(self.fit_region_btn)
        old_actions.addWidget(self.uv_refit_btn)
        body.addLayout(old_actions)
        clear_actions = QHBoxLayout()
        clear_actions.setContentsMargins(0, 0, 0, 0)
        clear_actions.addWidget(self.uv_clear_rect_btn)
        clear_actions.addWidget(self.uv_clear_refit_btn)
        clear_actions.addStretch()
        body.addLayout(clear_actions)

        for button in (detect, self.uv_fit_circle_btn, self.fit_region_btn, self.uv_refit_btn,
                       self.uv_clear_rect_btn, self.uv_clear_refit_btn):
            button.setObjectName("secondaryBtn")

        card, marker_controls = make_collapsible_card("MARKERS ON THIS FACE")
        self._compact_card(card, "MARKERS ON THIS FACE")
        self.face_markers = FaceMarkers(self)
        marker_controls.addWidget(self.face_markers)
        marker_controls.addWidget(FaceViewLegend())
        content.layout().addWidget(card)
        content.layout().setContentsMargins(0, 0, 0, 0)
        content.layout().setSpacing(4)
        self._sync_fit_controls()

    @staticmethod
    def _compact_card(card, heading):
        layout = card.layout()
        toggle = layout.takeAt(0).widget()
        toggle.hide()
        toggle.deleteLater()
        title = QLabel(heading)
        title.setObjectName("sectionTitle")
        layout.insertWidget(0, title)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(3)

    def show_uv_for_selection(self):
        if (wanted := self._map_jobs.wanted) is not None:
            target = self.current_target()
            if isinstance(target, str) or target[2] != "plane" or self._plane_map_key(*target[:2]) != wanted.key:
                self._map_jobs.cancel()
        super().show_uv_for_selection()
        self.refresh_markers()

    def refresh_markers(self):
        if self.face_markers is not None:
            self.face_markers.refresh()

    def _on_uv_click(self, u, v):
        if super()._on_uv_click(u, v):
            return True
        return bool(self._uv_current and self.face_markers is not None and self.face_markers.choose_at(u, v))

    def _clear_uv_plot(self, *args, **kwargs):
        super()._clear_uv_plot(*args, **kwargs)
        self._compact_plot_title(self.win.face_map_plot)
        self._compact_plot_title(self.histogram_plot)
        self._sync_uv_action_buttons()
        self.refresh_markers()

    @staticmethod
    def _compact_plot_title(plot):
        if plot is not None:
            plot.titleLabel.item.document().setDocumentMargin(0)
            plot.titleLabel.setText(plot.titleLabel.text, size="9pt")
            plot.layout.setRowFixedHeight(0, 18)

    def _redraw_uv_view(self, **kwargs):
        super()._redraw_uv_view(**kwargs)
        self._compact_plot_title(self.win.face_map_plot)

    def _draw_hist(self, *args, **kwargs):
        super()._draw_hist(*args, **kwargs)
        self._compact_plot_title(self.histogram_plot)

    def _sync_uv_action_buttons(self):
        waiting = self.uv_fit_circle_btn.isChecked()
        super()._sync_uv_action_buttons()
        if waiting and self.uv_fit_circle_btn.isEnabled():
            self.uv_fit_circle_btn.setChecked(True)
        self._sync_fit_controls()

    def _sync_fit_controls(self):
        if self.region_hint is None:
            return
        selected = self._uv_current and self._uv_rect is not None
        self.fit_region_btn.setEnabled(self.uv_refit_btn.isEnabled())
        if selected:
            u0, u1, v0, v1 = self._uv_rect
            hist = (self.win.face_map_data or {}).get("hist")
            count = int(hist["n_used"]) if hist else 0
            text = f"region: {abs(u1-u0):.1f} × {abs(v1-v0):.1f} mm · {count:,} points"
        else:
            text = "region: none · Cmd/Ctrl+drag on the map"
        self.region_hint.setText(text)

    def _refresh_uv_hist_panel(self):
        super()._refresh_uv_hist_panel()
        self._sync_fit_controls()

    def _uv_meta_text(self, *, title, uv, mad_um, status, hist, plane_entry=None):
        return f"{uv['n_used']:,} pts · base MAD {mad_um:.0f} µm · {status}"

    def _on_fit_marker_pressed(self):
        if self.uv_fit_circle_btn.isChecked():
            self.win.status("Fit marker: click a sticker on the u–v map (Esc to cancel)")
        else:
            self.win.status("Fit marker cancelled")

    def _refit_uv_selection(self):
        previous = self.active_plane_entry()
        region = self._uv_rect
        super()._refit_uv_selection()
        current = self.active_plane_entry()
        if current is not None and previous is not None and region is not None:
            if current["plane_index"] != previous["plane_index"]:
                self.win.aux(current)["uv_rect"] = region
                self._apply_uv_rect(*region)

    def _clear_uv_rect(self):
        plane = self.active_plane_entry()
        if plane is not None and "selection_refit" in (plane.get("reasons") or ()):
            source = self.find_plane(self.win.active_group(), plane.get("source_plane_index", 0))
            if source is not None and self.win.aux_peek(source).get("uv_rect") == self._uv_rect:
                self.win.aux(source)["uv_rect"] = None
        super()._clear_uv_rect()

    def _uv_bin_mm_value(self):
        if hasattr(self, "_display_bin"):
            return self._display_bin
        return super()._uv_bin_mm_value()

    def commit_bin(self):
        self.uv_bin_mm_spin.interpretText()
        value = self.uv_bin_mm_spin.value()
        if value != self._display_bin:
            self._display_bin = value
            self.request_display()

    def display_key(self, watched, event):
        if (event.type() == QEvent.KeyPress and event.key() in (Qt.Key_Return, Qt.Key_Enter)
                and hasattr(self, "display_settings") and self.display_settings.popup.isVisible()
                and watched in (self.uv_bin_mm_spin, self.uv_bin_mm_spin.lineEdit())):
            self.commit_bin()
            return True
        return False

    def _range_changed(self):
        target = self.current_target()
        if self._uv_current and not isinstance(target, str):
            _, entry, kind = target
            limit = self._cylinder_vlim_mm(entry) if kind == "cylinder" else self._uv_vlim_mm()
            self._uv_img.setLevels((-limit * 1000, limit * 1000))
            self._uv_cbar.setLevels((-limit * 1000, limit * 1000))
        self.request_display()

    def request_display(self):
        self._display_timer.start(0)

    def _apply_display_when_idle(self):
        if self.win.closed:
            return
        if self.win.pumping:
            self._display_timer.start(30)
            return
        if not isinstance(self.current_target(), str):
            self.win.guard(self._apply_uv_display_settings)
