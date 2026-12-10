"""Display, measure and export the project's sticker observations."""

from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout

from cloudet.data.files import project_writer
from cloudet.data.group_files import scan_group_docs
from cloudet.data.layout import PHASE_REGISTER, scan_dir
from cloudet.data.markers import STICKER_CLASS, markers_path
from cloudet.gui.common.button_colours import follow_button_colours
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.long_message import LongMessage
from cloudet.mark.sticker_export import pending_export_message, pending_scans, save_pending_scans
from cloudet.mark.sticker_table import export_markers, marker_rows, sticker_table

from .marker_measurements import measure_points
from .markers_dock import MarkerActions, MarkersDock


class StickerPanel:
    """Coordinate the Markers table and explicitly requested sticker saves."""

    _mk_rows = None
    _mk_warnings = ()
    mk_table = None

    def _markers_write(self) -> str:
        """Gather every scan's saved stickers (with the hand-entered markers, as Export markers… does) and write
        markers.json without asking; what is not written stays in the Markers table with why. Returns what it
        says."""
        self.refresh_marker_rows(reload_disk=True)
        rows, merged = self._markers_export_table()
        path = self._markers_export_checked(merged)
        self.refresh_marker_rows(reload_disk=True)
        n_manual = sum(1 for o in merged.markers.observations if o.kind != STICKER_CLASS)
        not_written = sum(1 for r in rows if r.selected and not r.used)
        text = (f"{path.name}: {sum(1 for r in rows if r.used)} sticker(s), {n_manual} hand-entered observation(s)"
               )
        if not_written:
            text += f"; {not_written} circle(s) not written (Markers table, Status)"
        return text

    def _ms_on_edit_state_changed(self, change) -> None:
        """Previews that show groups of all scans (marker counts, rings, table)."""
        if change.kinds - {"view"}:
            self.refresh_marker_rows(clouds=False)

    def _build_markers_dock(self):
        host = self.win
        actions = MarkerActions(
            open_row=lambda row: host.guard(lambda: self._markers_open_row(row)),
            refresh=lambda: host.guard(lambda: self._markers_refresh(reload_disk=True), busy=False),
            measure=lambda: host.guard(self.measure_marker_points),
            export=lambda: host.guard(self._markers_export),
            options_changed=lambda: host.guard(self._markers_refresh, busy=False),
            class_changed=lambda: host.guard(self._markers_fill, busy=False),
            show_warnings=lambda: host.guard(self._markers_show_warnings, busy=False),
            scan_filter_changed=self._filter_marker_scan,
        )
        dock = MarkersDock(host, actions)
        self.mk_table, self.mk_summary, self.mk_warn_btn = dock.table, dock.summary, dock.warnings
        self.mk_diam_spin, self.mk_sigma_spin, self.mk_warned_cb = dock.diameter, dock.sigma, dock.include_warned
        self.mk_class_combo, self.mk_measure_btn, self.mk_export_btn = dock.classes, dock.measure, dock.export
        self.all_scans = dock.all_scans
        host.addDockWidget(Qt.RightDockWidgetArea, dock)
        host.markers_dock = dock
        if host.uv_dock is not None:
            host.tabifyDockWidget(host.uv_dock, dock)
        dock.setVisible(False)

    def _filter_marker_scan(self):
        if self.mk_table is not None:
            self.mk_table.show_scan(None if self.all_scans.isChecked() else self.win.open_scan)

    def _markers_table(self):
        sids = self.project_scan_ids()
        docs = {
            sid: [g.doc() for g in self.win.model.summaries(sid, phase=PHASE_REGISTER)] for sid in sids
        }
        d = float(self.mk_diam_spin.value())
        return sticker_table(
            self.win.project_root, sids, docs,
            diameter_mm=d if d > 0 else None,
            include_warned=self.mk_warned_cb.isChecked(),
            sigma_mm=float(self.mk_sigma_spin.value()),
            unreadable={sid: self.win.model.unreadable(sid, phase=PHASE_REGISTER) for sid in sids},
        )

    def build_markers_dock(self):
        self._build_markers_dock()

    def refresh_marker_rows(self, *, reload_disk=False, clouds=True):
        self._markers_refresh(reload_disk=reload_disk, clouds=clouds)
        self.win.uv_panel.refresh_markers()

    @property
    def marker_rows(self):
        return self._mk_rows[0] if self._mk_rows is not None else ()

    def discard_pending_marker_edits(self):
        self._ms_discard_dirty()
        self.refresh_marker_rows(reload_disk=True, clouds=False)

    def _markers_refresh(self, *, reload_disk: bool = False, clouds: bool = True) -> None:
        """Marker table, scan list and marker overlays (``reload_disk``: re-read markers.json).

        ``clouds=False`` keeps the overlay clouds and redraws only the markers.
        """
        if reload_disk or (self._ms_marker_set is None and self._ms_marker_error is None):
            self._ms_reload_marker_set()
        if self._ms_marker_error is not None:  # nothing to build the table from: say why
            self._mk_rows, self._mk_warnings = None, []
            if self.mk_table is not None:
                self.mk_table.setRowCount(0)
                self.mk_summary.setText(f"markers.json cannot be read: {self._ms_marker_error}")
                self.mk_warn_btn.setText("Warnings…")
                self.mk_warn_btn.setEnabled(False)
            self._ms_draw_overlays(render=True, clouds=clouds)
            return
        if self.mk_table is None:
            self._ms_draw_overlays(render=True, clouds=clouds)
            return
        rows, merged = self._markers_table()
        self._mk_rows = (rows, merged)
        self._markers_fill()
        used = [r for r in rows if r.used]
        multi = sum(1 for r in merged.rows if len(r["scans"]) >= 2)
        # Counts only: the warnings can list hundreds of circles (each row's
        # Status has its own); they open from the Warnings button.
        others: dict[str, int] = {}
        for o in merged.markers.observations:
            if o.kind != STICKER_CLASS:
                others[o.kind] = others.get(o.kind, 0) + 1
        parts = [
            f"{len(rows)} circles in {len(self.project_scan_ids())} scans",
            f"{len(used)} exported as {len(merged.rows)} stickers ({multi} in 2+ scans)",
        ]
        parts += [f"{n} {kind}s" for kind, n in sorted(others.items())]
        n_warn = len(merged.warnings) + len(merged.notes)
        if n_warn:
            parts.append(f"{n_warn} warning(s)")
        self.mk_summary.setText("; ".join(parts) + ".")
        self._mk_warnings = list(merged.warnings) + list(merged.notes)
        self.mk_warn_btn.setText(f"Warnings ({n_warn})…" if n_warn else "Warnings…")
        self.mk_warn_btn.setEnabled(bool(n_warn))
        self._ms_draw_overlays(render=True, clouds=clouds)

    def _markers_show_warnings(self) -> None:
        """The export's warnings in full, one per paragraph (read only)."""
        dlg = QDialog(self.win)
        dlg.setWindowTitle(f"Marker warnings ({len(self._mk_warnings)})")
        lay = QVBoxLayout(dlg)
        text = QPlainTextEdit("\n\n".join(self._mk_warnings))  # as written; long ones wrap
        text.setReadOnly(True)
        lay.addWidget(text)
        box = QDialogButtonBox(QDialogButtonBox.Close)
        box.rejected.connect(dlg.reject)
        lay.addWidget(box)
        dlg.resize(760, 480)
        self._markers_run_dialog(dlg)

    def _markers_fill(self) -> None:
        """Fill the table with preview rows and the last adjustment's residuals."""
        if self.mk_table is not None and self._mk_rows is not None:
            rows = marker_rows(*self._mk_rows, self.win.registration_doc)
            self.mk_table.set_observations(rows, self.mk_class_combo)
            self._filter_marker_scan()

    def _markers_open_row(self, row: int) -> None:
        """Open the scan and circle behind the selected sticker."""
        item = self.mk_table.item(row, 0) if self.mk_table is not None else None
        m = None if item is None else item.data(Qt.UserRole)
        if m is None:
            return
        if m.sticker is not None:
            self.open_sticker_observation(m.sticker)

    def open_sticker_observation(self, row):
        """Select the sticker once its scan is ready."""
        if row.group_id is None or row.circle_index is None:
            raise UserError(f"{row.scan} {row.source}: not found in the scan's groups")
        self._open_scan(row.scan, lambda: self.select_sticker(row))

    def select_sticker(self, row):
        """Select the sticker after its scan has been opened."""
        if self.win.get_group(row.group_id) is None:
            raise UserError(f"{row.scan} {row.source}: the circle is gone (Refresh)")
        self.win.model.select(row.group_id, "circle", row.circle_index)

    def _markers_export(self) -> None:
        if self.ms_dirty():
            box = QMessageBox(self.win)
            box.setWindowTitle("Unsaved groups")
            dirty = self._ms_dirty_sids()
            listed = ", ".join(dirty[:8]) + ("…" if len(dirty) > 8 else "")
            box.setText(
                f"Unsaved groups in {len(dirty)} scan(s): {listed}\n\n"
                "Save all before export? The export reads the saved groups."
            )
            box.setStandardButtons(QMessageBox.Save | QMessageBox.Cancel)
            if box.exec() != QMessageBox.Save:
                return
            self.ms_save_all_scans(markers=False)  # the export writes them below, after asking
        self.refresh_marker_rows(reload_disk=True)
        rows, merged = self._markers_export_table()
        if not self._markers_confirm(rows, merged):
            return
        path = self._markers_export_checked(merged)
        self.refresh_marker_rows(reload_disk=True)
        n_manual = sum(1 for o in merged.markers.observations if o.kind != STICKER_CLASS)
        self.win.status(f"wrote {sum(1 for r in rows if r.used)} sticker and {n_manual} hand-entered "
                         f"observation(s) to {path}")

    def _markers_export_checked(self, merged):
        root = self.win.project_root
        with self._sticker_export_lock():
            snapshot = self._sticker_export_snapshot()
            if snapshot != self._prepared_export:
                raise UserError("Mark groups or markers changed while preparing the sticker export. Retry the export.")
            pending, _ = snapshot
            path = self._write_sticker_file(merged)
            remaining = {sid: generation for sid, generation in pending.items() if sid not in merged.replaced_scans}
            if remaining != pending:
                save_pending_scans(root, remaining)
            self.export_pending = bool(remaining)
        self.win.sync_action_states()
        return path

    def _write_sticker_file(self, merged) -> Path:
        """Write sticker observations over the set of cones used to prepare them."""
        from cloudet.data.markers import ChangedMeanwhile, manual_digest

        based_on = manual_digest([o for o in merged.markers.observations if o.kind != STICKER_CLASS])
        try:
            return export_markers(self.win.project_root, merged, based_on=based_on)
        except ChangedMeanwhile as error:
            self.refresh_marker_rows(reload_disk=True)
            raise UserError(f"{error}; the table shows markers.json as it is now.") from error

    def _markers_confirm(self, rows, merged) -> bool:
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
        if merged.warnings:
            summary += f" {len(merged.warnings)} warning(s) below."
        dlg = LongMessage(self.win, "Export stickers", summary + " Save?", "\n\n".join(merged.warnings), ok="Save")
        return self._markers_run_dialog(dlg) == QDialog.Accepted

    def measure_marker_points(self):
        """Measure the current scan's stickers without holding up the window."""
        self.win.run_mark_operation(measure_points(self.win, lambda: self.refresh_marker_rows(clouds=False)))

    def _sticker_export_lock(self):
        return project_writer(self.win.project_root)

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
        if markers and self.export_pending:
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
            )

    def _markers_run_dialog(self, dlg) -> int:
        writes = ()
        if dlg.windowTitle() == "Export stickers":
            writes = tuple(b for b in dlg.findChildren(QPushButton) if b.text() == "Save")
        follow_button_colours(dlg, writes=writes)
        return dlg.exec()
