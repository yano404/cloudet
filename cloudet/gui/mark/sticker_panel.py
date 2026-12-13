"""Display, measure and export the project's sticker observations."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout

from cloudet.data.markers import STICKER_CLASS, ChangedMeanwhile
from cloudet.gui.common.button_colours import follow_button_colours
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.long_message import LongMessage
from cloudet.gui.common.widgets import UI_STYLE
from cloudet.mark.sticker_export import ExportPreviewChanged, StickerExportOptions
from cloudet.data.sticker_export_status import pending_export_message
from cloudet.mark.sticker_table import build_sticker_panel_rows, sticker_table

from .marker_measurements import measure_points
from .sticker_controls import MarkerActions, StickerControls


class StickerPanel:
    """Coordinate the Markers table and explicitly requested sticker saves."""

    def __init__(self, page):
        self.page = page
        self.scans = page.scans
        self.overlays = page.scan_markers
        self._rows = None
        self._warnings = ()
        self.table = None
        self.dock = page.window().dockset.add("mark_markers", self._build_pane)

    def _write_markers(self, approved=()) -> str:
        """Publish the saved sticker measurements after showing any changed pairs."""
        self.refresh_marker_rows(reload_disk=True)
        preview = self._export_preview()
        changes = preview.merged.pair_changes
        if changes != approved:
            self._confirm_pair_changes(changes)
        self._publish_export(preview)
        rows, merged = preview.rows, preview.merged
        self.refresh_marker_rows(reload_disk=True)
        n_manual = sum(1 for o in merged.markers.observations if o.kind != STICKER_CLASS)
        not_written = sum(1 for r in rows if r.selected and not r.used)
        saved = sum(row.used for row in rows)
        sticker = "sticker" if saved == 1 else "stickers"
        entered = "observation" if n_manual == 1 else "observations"
        text = f"Saved {saved} {sticker} and {n_manual} hand-entered {entered}"
        if not_written:
            action = "circle needs" if not_written == 1 else "circles need"
            text += f" · {not_written} {action} attention (Markers › Status)"
        return text

    def edit_changed(self, change) -> None:
        """Previews that show planes of all scans (marker counts, rings, table)."""
        if change.kinds - {"view"}:
            self.refresh_marker_rows()

    def _build_pane(self, dock):
        page = self.page
        actions = MarkerActions(
            open_row=lambda row: page.window().guard(lambda: self._open_row(row), workspace="mark"),
            refresh=lambda: page.window().guard(lambda: self._refresh(reload_disk=True), workspace="mark"),
            measure=lambda: page.window().guard(self.measure_marker_points, workspace="mark"),
            export=lambda: page.window().guard(self._export, workspace="mark"),
            options_changed=lambda: page.window().guard(self._refresh, workspace="mark"),
            class_changed=lambda: page.window().guard(self.fill_rows, workspace="mark"),
            show_warnings=lambda: page.window().guard(self._show_warnings, workspace="mark"),
            scan_filter_changed=self._filter_marker_scan,
        )
        dock.setStyleSheet(UI_STYLE)
        dock.setMinimumWidth(340)
        controls = StickerControls(dock, actions)
        self.table, self.summary, self.warnings_button = controls.table, controls.summary, controls.warnings
        self.diameter, self.sigma, self.include_warned = controls.diameter, controls.sigma, controls.include_warned
        self.classes, self.measure_button, self.export_button = controls.classes, controls.measure, controls.export
        self.all_scans = controls.all_scans
        return controls

    def _filter_marker_scan(self):
        if self.table is not None:
            self.table.show_scan(None if self.all_scans.isChecked() else self.page.state.open_scan)

    def _build_rows(self):
        sids = self.scans.project_scan_ids()
        docs = {
            sid: [g.doc() for g in self.page.window().project_state.mark.summaries(sid)] for sid in sids
        }
        d = float(self.diameter.value())
        view = self.page.window().project_state.view
        return sticker_table(
            view.root, sids, docs,
            existing=view.catalogue.markers, matches=view.catalogue.matches, settings=view.settings,
            diameter_mm=d if d > 0 else None,
            include_warned=self.include_warned.isChecked(),
            sigma_mm=float(self.sigma.value()),
            unreadable={sid: self.page.window().project_state.mark.unreadable(sid) for sid in sids},
        )

    def refresh_marker_rows(self, *, reload_disk=False):
        self._refresh(reload_disk=reload_disk)
        self.page.face.refresh_markers()

    @property
    def sticker_panel_rows(self):
        """Sticker measurements behind the displayed panel rows."""
        return self._rows[0] if self._rows is not None else ()

    def sticker_usage(self):
        """Return preview measurements and use decisions indexed by circle."""
        if self._rows is None:
            return {}
        rows, merged = self._rows
        return {row.circle_key: (row, bool((observation := merged.by_circle.get(row.circle_key)) and observation.use))
                for row in rows}

    def discard_pending_marker_edits(self):
        self.scans.discard_dirty_planes()
        self.refresh_marker_rows(reload_disk=True)

    def _refresh(self, *, reload_disk: bool = False) -> None:
        """Refresh the sticker rows and observations in the scan view."""
        self._refresh_rows(reload_disk)
        self.page.browser.plane_tree.refresh_sticker_rows()

    def _refresh_rows(self, reload_disk):
        if reload_disk:
            self.overlays.reload_observations()
        else:
            self.overlays.ensure_observations()
        if self.overlays.error is not None:  # nothing to build the table from: say why
            self._rows, self._warnings = None, []
            self.page.duplicate_stickers.refresh(())
            if self.table is not None:
                self.table.setRowCount(0)
                self.summary.setText(f"markers.json cannot be read: {self.overlays.error}")
                self.warnings_button.setText("Warnings…")
                self.warnings_button.setEnabled(False)
            self.overlays.observations_changed()
            return
        if self.table is None:
            self.overlays.observations_changed()
            return
        rows, merged = self._build_rows()
        self._rows = (rows, merged)
        self.page.duplicate_stickers.refresh(rows)
        self.fill_rows()
        used = [r for r in rows if r.used]
        multi = sum(1 for r in merged.rows if len(r["scans"]) >= 2)
        # Counts only: the warnings can list hundreds of circles (each row's
        # Status has its own); they open from the Warnings button.
        others: dict[str, int] = {}
        for o in merged.markers.observations:
            if o.kind != STICKER_CLASS:
                others[o.kind] = others.get(o.kind, 0) + 1
        parts = [
            f"{len(rows)} circles in {len(self.scans.project_scan_ids())} scans",
            f"{len(used)} exported as {len(merged.rows)} stickers ({multi} in 2+ scans)",
        ]
        parts += [f"{n} {kind}s" for kind, n in sorted(others.items())]
        n_warn = len(merged.pair_changes) + len(merged.warnings) + len(merged.notes)
        if n_warn:
            parts.append(f"{n_warn} warning(s)")
        self.summary.setText("; ".join(parts) + ".")
        self._warnings = [*merged.pair_changes, *merged.warnings, *merged.notes]
        self.warnings_button.setText(f"Warnings ({n_warn})…" if n_warn else "Warnings…")
        self.warnings_button.setEnabled(bool(n_warn))
        self.overlays.observations_changed()

    def _show_warnings(self) -> None:
        """The export's warnings in full, one per paragraph (read only)."""
        dlg = QDialog(self.page)
        dlg.setWindowTitle(f"Marker warnings ({len(self._warnings)})")
        lay = QVBoxLayout(dlg)
        text = QPlainTextEdit("\n\n".join(self._warnings))  # as written; long ones wrap
        text.setReadOnly(True)
        lay.addWidget(text)
        box = QDialogButtonBox(QDialogButtonBox.Close)
        box.rejected.connect(dlg.reject)
        lay.addWidget(box)
        dlg.resize(760, 480)
        self._run_dialog(dlg)

    def fill_rows(self) -> None:
        """Fill the table with preview rows and the last adjustment's residuals."""
        if self.table is not None and self._rows is not None:
            rows = build_sticker_panel_rows(*self._rows, self.page.window().project_state.view.registration)
            self.table.set_observations(rows, self.classes)
            self._filter_marker_scan()

    def _open_row(self, row: int) -> None:
        """Open the scan and circle behind the selected sticker."""
        item = self.table.item(row, 0) if self.table is not None else None
        m = None if item is None else item.data(Qt.UserRole)
        if m is None:
            return
        if m.sticker is not None:
            self.open_sticker_observation(m.sticker)

    def open_sticker_observation(self, row):
        """Select the sticker once its scan is ready."""
        if row.plane_id is None or row.circle_index is None:
            raise UserError(f"{row.scan} {row.source}: not found in the scan's planes")
        self.scans.open_scan(row.scan, lambda: self.select_sticker(row))

    def select_sticker(self, row):
        """Select the sticker after its scan has been opened."""
        if self.page.edits.get_plane(row.plane_id) is None:
            raise UserError(f"{row.scan} {row.source}: the circle is gone (Refresh)")
        self.page.window().project_state.mark.select(row.plane_id, "circle", row.circle_index)

    def _export(self) -> None:
        if self.scans.has_dirty_planes():
            box = QMessageBox(self.page)
            box.setWindowTitle("Unsaved planes")
            dirty = self.scans.dirty_scan_ids()
            listed = ", ".join(dirty[:8]) + ("…" if len(dirty) > 8 else "")
            box.setText(
                f"Unsaved planes in {len(dirty)} scan(s): {listed}\n\n"
                "Save all before export? The export reads the saved planes."
            )
            box.setStandardButtons(QMessageBox.Save | QMessageBox.Cancel)
            if box.exec() != QMessageBox.Save:
                return
            self._show_saved_planes(self._save_planes())
        self.refresh_marker_rows(reload_disk=True)
        preview = self._export_preview()
        rows, merged = preview.rows, preview.merged
        if not self._confirm_export(rows, merged):
            return
        path = self._publish_export(preview)
        self.refresh_marker_rows(reload_disk=True)
        n_manual = sum(1 for o in merged.markers.observations if o.kind != STICKER_CLASS)
        self.page.window().status(f"wrote {sum(1 for r in rows if r.used)} sticker and {n_manual} hand-entered "
                         f"observation(s) to {path}", workspace="mark")

    def _publish_export(self, preview):
        try:
            path = self.page.sticker_recording.publish(preview)
        except ExportPreviewChanged as error:
            raise UserError(str(error)) from error
        except ChangedMeanwhile as error:
            self.refresh_marker_rows(reload_disk=True)
            raise UserError(f"{error}; the table shows markers.json as it is now.") from error
        state = self.page.window().project_state
        state.publish_catalogue(state.view.catalogue.with_sticker_export(preview.merged.markers))
        self.page.browser.sync_action_states()
        return path

    def _confirm_export(self, rows, merged) -> bool:
        """Ask before the export. Only what changes it or can break the
        adjustment is listed (circles not exported, names fitted twice or far
        apart); what the table already shows (quality warnings, the stickers
        themselves) is counted in the summary."""
        multi = sum(1 for r in merged.rows if len(r["scans"]) >= 2)
        used = [r for r in rows if r.used]
        warned = sum(1 for r in used if r.warnings)
        n_manual = sum(1 for o in merged.markers.observations if o.kind != STICKER_CLASS)
        summary = (f"{len(merged.rows)} stickers ({multi} in 2+ scans) and {n_manual} hand-entered "
                   "observation(s) → registration/markers.json.")
        counted = [f"{n} with quality warnings" for n in (warned,) if n]
        if counted:
            summary += f" Exported: {', '.join(counted)} (Status in the table)."
        warnings = [*merged.pair_changes, *merged.warnings]
        if warnings:
            summary += f" {len(warnings)} warning(s) below."
        dlg = LongMessage(self.page, "Export stickers", summary + " Save?", "\n\n".join(warnings), ok="Save")
        return self._run_dialog(dlg) == QDialog.Accepted

    def measure_marker_points(self):
        """Measure the current scan's stickers without holding up the window."""
        self.page.run_mark_operation(measure_points(self.page, lambda: self.refresh_marker_rows()))

    def _confirm_pair_changes(self, changes):
        if not changes:
            return
        summary = "Some sticker names or their measurements will change. Check the affected pairs before saving."
        dialog = LongMessage(self.page, "Review sticker name changes", summary, "\n\n".join(changes), ok="Save")
        if self._run_dialog(dialog) != QDialog.Accepted:
            raise UserError("Sticker export cancelled. Saved photo pairs were kept.")

    def save_all_scans(self):
        """Save the planes and publish any pending sticker observations."""
        approved = self._rows[1].pair_changes if self._rows is not None else ()
        if self.scans.has_dirty_planes():
            self._confirm_pair_changes(approved)
        else:
            approved = ()
        saved = self._save_planes()
        recording = self.page.sticker_recording
        if not recording.export_pending:
            self._show_saved_planes(saved)
            return
        try:
            note = self._write_markers(approved)
        except (OSError, ValueError) as error:
            raise UserError(f"Sticker export still pending (registration/markers.json): {error}") from error
        if message := pending_export_message(recording.root):
            raise UserError(message)
        self.page.window().status(note, workspace="mark")

    def _save_planes(self):
        try:
            return self.page.sticker_recording.save_planes(self.page.window().project_state.mark)
        finally:
            self.page.browser.sync_action_states()

    def _show_saved_planes(self, saved):
        message = f"saved scans: {', '.join(saved)}" if saved else "nothing to save"
        self.page.window().status(message, workspace="mark")

    def _export_preview(self):
        options = StickerExportOptions(
            diameter_mm=float(self.diameter.value()) or None,
            include_warned=self.include_warned.isChecked(),
            sigma_mm=float(self.sigma.value()),
        )
        return self.page.sticker_recording.preview(self.scans.project_scan_ids(), options)

    def _run_dialog(self, dlg) -> int:
        writes = ()
        if dlg.windowTitle() in ("Export stickers", "Review sticker name changes"):
            writes = tuple(b for b in dlg.findChildren(QPushButton) if b.text() == "Save")
        follow_button_colours(dlg, writes=writes)
        return self.page.window().dialogs.run(dlg)
