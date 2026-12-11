"""Display, measure and export the project's sticker observations."""

from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout

from cloudet.data.files import project_writer
from cloudet.data.group_files import scan_group_docs
from cloudet.data.layout import scan_dir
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

    def __init__(self, window):
        self.page = window
        self.scans = window.scans_panel
        self.overlays = window.scan_markers
        self._rows = None
        self._warnings = ()
        self.table = None
        self.export_pending = False
        self._prepared_export = None
        self.dock = self._build_dock()

    def begin_project(self, root):
        """Read whether the saved groups still require a sticker export."""
        self.export_pending = bool(pending_export_message(root))

    def _write_markers(self) -> str:
        """Gather every scan's saved stickers (with the hand-entered markers, as Export markers… does) and write
        markers.json without asking; what is not written stays in the Markers table with why. Returns what it
        says."""
        self.refresh_marker_rows(reload_disk=True)
        rows, merged = self._prepare_export()
        path = self._publish_export(merged)
        self.refresh_marker_rows(reload_disk=True)
        n_manual = sum(1 for o in merged.markers.observations if o.kind != STICKER_CLASS)
        not_written = sum(1 for r in rows if r.selected and not r.used)
        text = (f"{path.name}: {sum(1 for r in rows if r.used)} sticker(s), {n_manual} hand-entered observation(s)"
               )
        if not_written:
            text += f"; {not_written} circle(s) not written (Markers table, Status)"
        return text

    def edit_changed(self, change) -> None:
        """Previews that show groups of all scans (marker counts, rings, table)."""
        if change.kinds - {"view"}:
            self.refresh_marker_rows()

    def _build_dock(self):
        host = self.page
        actions = MarkerActions(
            open_row=lambda row: host.window().guard(lambda: self._open_row(row), workspace="mark"),
            refresh=lambda: host.window().guard(lambda: self._refresh(reload_disk=True), workspace="mark"),
            measure=lambda: host.window().guard(self.measure_marker_points, workspace="mark"),
            export=lambda: host.window().guard(self._export, workspace="mark"),
            options_changed=lambda: host.window().guard(self._refresh, workspace="mark"),
            class_changed=lambda: host.window().guard(self.fill_rows, workspace="mark"),
            show_warnings=lambda: host.window().guard(self._show_warnings, workspace="mark"),
            scan_filter_changed=self._filter_marker_scan,
        )
        dock = MarkersDock(host.window(), actions)
        self.table, self.summary, self.warnings_button = dock.table, dock.summary, dock.warnings
        self.diameter, self.sigma, self.include_warned = dock.diameter, dock.sigma, dock.include_warned
        self.classes, self.measure_button, self.export_button = dock.classes, dock.measure, dock.export
        self.all_scans = dock.all_scans
        return dock

    def _filter_marker_scan(self):
        if self.table is not None:
            self.table.show_scan(None if self.all_scans.isChecked() else self.page.state.open_scan)

    def _build_rows(self):
        sids = self.scans.project_scan_ids()
        docs = {
            sid: [g.doc() for g in self.page.window().project_state.mark.summaries(sid)] for sid in sids
        }
        d = float(self.diameter.value())
        return sticker_table(
            self.page.window().project_state.view.root, sids, docs,
            diameter_mm=d if d > 0 else None,
            include_warned=self.include_warned.isChecked(),
            sigma_mm=float(self.sigma.value()),
            unreadable={sid: self.page.window().project_state.mark.unreadable(sid) for sid in sids},
        )

    def refresh_marker_rows(self, *, reload_disk=False):
        self._refresh(reload_disk=reload_disk)
        self.page.uv_panel.refresh_markers()

    @property
    def marker_rows(self):
        return self._rows[0] if self._rows is not None else ()

    def discard_pending_marker_edits(self):
        self.scans.discard_dirty_groups()
        self.refresh_marker_rows(reload_disk=True)

    def _refresh(self, *, reload_disk: bool = False) -> None:
        """Refresh the sticker rows and observations in the scan view."""
        if reload_disk:
            self.overlays.reload_observations()
        else:
            self.overlays.ensure_observations()
        if self.overlays.error is not None:  # nothing to build the table from: say why
            self._rows, self._warnings = None, []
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
        n_warn = len(merged.warnings) + len(merged.notes)
        if n_warn:
            parts.append(f"{n_warn} warning(s)")
        self.summary.setText("; ".join(parts) + ".")
        self._warnings = list(merged.warnings) + list(merged.notes)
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
            rows = marker_rows(*self._rows, self.page.window().project_state.view.registration)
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
        if row.group_id is None or row.circle_index is None:
            raise UserError(f"{row.scan} {row.source}: not found in the scan's groups")
        self.scans.open_scan(row.scan, lambda: self.select_sticker(row))

    def select_sticker(self, row):
        """Select the sticker after its scan has been opened."""
        if self.page.edits.get_group(row.group_id) is None:
            raise UserError(f"{row.scan} {row.source}: the circle is gone (Refresh)")
        self.page.window().project_state.mark.select(row.group_id, "circle", row.circle_index)

    def _export(self) -> None:
        if self.scans.has_dirty_groups():
            box = QMessageBox(self.page)
            box.setWindowTitle("Unsaved groups")
            dirty = self.scans.dirty_scan_ids()
            listed = ", ".join(dirty[:8]) + ("…" if len(dirty) > 8 else "")
            box.setText(
                f"Unsaved groups in {len(dirty)} scan(s): {listed}\n\n"
                "Save all before export? The export reads the saved groups."
            )
            box.setStandardButtons(QMessageBox.Save | QMessageBox.Cancel)
            if box.exec() != QMessageBox.Save:
                return
            self.save_all_scans(markers=False)  # the export writes them below, after asking
        self.refresh_marker_rows(reload_disk=True)
        rows, merged = self._prepare_export()
        if not self._confirm_export(rows, merged):
            return
        path = self._publish_export(merged)
        self.refresh_marker_rows(reload_disk=True)
        n_manual = sum(1 for o in merged.markers.observations if o.kind != STICKER_CLASS)
        self.page.window().status(f"wrote {sum(1 for r in rows if r.used)} sticker and {n_manual} hand-entered "
                         f"observation(s) to {path}", workspace="mark")

    def _publish_export(self, merged):
        root = self.page.window().project_state.view.root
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
        self.page.groups_panel.sync_action_states()
        return path

    def _write_sticker_file(self, merged) -> Path:
        """Write sticker observations over the set of cones used to prepare them."""
        from cloudet.data.markers import ChangedMeanwhile, manual_digest

        based_on = manual_digest([o for o in merged.markers.observations if o.kind != STICKER_CLASS])
        try:
            return export_markers(self.page.window().project_state.view.root, merged, based_on=based_on)
        except ChangedMeanwhile as error:
            self.refresh_marker_rows(reload_disk=True)
            raise UserError(f"{error}; the table shows markers.json as it is now.") from error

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
        if merged.warnings:
            summary += f" {len(merged.warnings)} warning(s) below."
        dlg = LongMessage(self.page, "Export stickers", summary + " Save?", "\n\n".join(merged.warnings), ok="Save")
        return self._run_dialog(dlg) == QDialog.Accepted

    def measure_marker_points(self):
        """Measure the current scan's stickers without holding up the window."""
        self.page.run_mark_operation(measure_points(self.page, lambda: self.refresh_marker_rows()))

    def _sticker_export_lock(self):
        return project_writer(self.page.window().project_state.view.root)

    def save_all_scans(self, *, markers=True):
        root = self.page.window().project_state.view.root
        model = self.page.window().project_state.mark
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
                        self.page.groups_panel.sync_action_states()
        self.export_pending = bool(pending_export_message(root))
        if markers and self.export_pending:
            try:
                note = self._write_markers()
            except (OSError, ValueError) as error:
                raise UserError(f"Sticker export still pending (registration/markers.json): {error}") from error
            if message := pending_export_message(root):
                raise UserError(message)
            self.page.window().status(note, workspace="mark")
        elif saved:
            self.page.window().status(f"saved scans: {', '.join(saved)}", workspace="mark")
        else:
            self.page.window().status("nothing to save", workspace="mark")

    def _sticker_export_snapshot(self):
        path = markers_path(self.page.window().project_state.view.root)
        try:
            markers = path.read_bytes()
        except FileNotFoundError:
            markers = None
        return pending_scans(self.page.window().project_state.view.root), markers

    def _prepare_export(self):
        root = self.page.window().project_state.view.root
        with self._sticker_export_lock():
            self._prepared_export = self._sticker_export_snapshot()
            # Export from disk, including repairs made since the group browser loaded.
            scan_ids = self.scans.project_scan_ids()
            groups = {sid: scan_group_docs(scan_dir(root, sid), editable=True) for sid in scan_ids}
            return sticker_table(
                root, scan_ids, {sid: docs for sid, (docs, _) in groups.items()},
                unreadable={sid: bad for sid, (_, bad) in groups.items()},
                diameter_mm=float(self.diameter.value()) or None,
                include_warned=self.include_warned.isChecked(),
                sigma_mm=float(self.sigma.value()),
            )

    def _run_dialog(self, dlg) -> int:
        writes = ()
        if dlg.windowTitle() == "Export stickers":
            writes = tuple(b for b in dlg.findChildren(QPushButton) if b.text() == "Save")
        follow_button_colours(dlg, writes=writes)
        return dlg.exec()
