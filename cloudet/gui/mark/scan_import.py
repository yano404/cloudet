"""Add point-cloud files to the project."""

from dataclasses import replace
from pathlib import Path

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFileDialog, QHeaderView, QLabel, QMessageBox, QVBoxLayout

from cloudet.core.text import counted
from cloudet.data.scan_projects import add_scans, ply_files_in, propose_scans
from cloudet.data.scans import ScanSet, resolve_cloud_path
from cloudet.gui.common.record_items import RecordCell, RecordRow, RecordTable, RecordTableModel
from cloudet.gui.common.errors import UserError


class ScanImport:
    """Collect scan additions and validate their names before writing them."""

    def __init__(self, page):
        self.page = page
        self.scans = page.scans

    def open_startup_cloud(self, path: Path) -> None:
        """Open the given point cloud, adding it to this project when necessary."""
        target = path.resolve()
        for scan in self.page.window().project_state.view.scans:
            if resolve_cloud_path(self.page.window().project_state.view.root, scan).resolve() == target:
                self.scans.switch_scan(scan.id)
                return
        if not target.is_file():
            raise UserError(f"no such point cloud: {path}")
        self.add_clouds([target], confirm=False)

    def add_files(self) -> None:
        """Ask for individual point-cloud files and preview the scan additions."""
        files, _ = QFileDialog.getOpenFileNames(
            self.page, "Add scan files", str(self.page.window().project_state.view.root), "Point clouds (*.ply);;All files (*)"
        )
        if files:
            self.add_clouds([Path(f) for f in files])

    def add_folder(self) -> None:
        """Ask for a folder and preview additions for the point clouds inside it."""
        folder = QFileDialog.getExistingDirectory(self.page, "Add scans from a folder", str(self.page.window().project_state.view.root))
        if not folder:
            return
        files = ply_files_in(folder)
        if not files:
            raise UserError(f"no .ply files in {folder}")
        self.add_clouds(files)

    def add_clouds(self, files: list[Path], *, confirm: bool = True) -> list[str]:
        """Add ``files`` as scans; open the first one when no scan is open. Returns the new ids."""
        proposed = propose_scans(self.page.window().project_state.view.root, files, self.page.window().project_state.view.scans)
        if not proposed:
            self.page.window().status("These files are already scans in this project.", workspace="mark")
            return []
        if confirm:
            proposed = self._edit_scans(proposed)
            if not proposed:
                return []
        self.page.window().files.reload_registration(scans=add_scans(self.page.window().project_state.view.root, proposed))
        self.page.state.old_single_project = False  # it is a multi-scan project now (the user added scans)
        self.page.stickers.refresh_marker_rows(reload_disk=True)
        ids = [s.id for s in proposed]
        self.page.window().status(f"Added {counted(len(ids), 'scan')}: {', '.join(ids)}", workspace="mark")
        if self.page.state.open_scan is None:
            self.scans.switch_scan(ids[0])
        else:
            self.page.browser.plane_tree.refresh_tree()
        return ids

    def _edit_scans(self, proposed):
        """Dialog to check the new scans and edit their ids; None if cancelled."""
        dlg = QDialog(self.page)
        dlg.setWindowTitle("Add scans")
        lay = QVBoxLayout(dlg)
        note = QLabel(
            ("Adding scans makes this folder a multi-scan project.\n"
             if self.page.state.old_single_project else "")
            + "The clouds stay in their current folders. Double-click a scan name to edit it."
        )
        note.setWordWrap(True)
        lay.addWidget(note)
        table = RecordTable(RecordTableModel(("Scan id", "Cloud", "Points")))
        table.records.edited.connect(table.records.adopt_draft_edit)
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        table.records.present_records(
            RecordRow(index, (RecordCell(scan.id, editable=True), RecordCell(scan.cloud),
                              RecordCell(f"{scan.n_points:,}" if scan.n_points is not None else "")))
            for index, scan in enumerate(proposed)
        )
        lay.addWidget(table)
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.accepted.connect(dlg.accept)
        box.rejected.connect(dlg.reject)
        lay.addWidget(box)
        dlg.resize(720, min(160 + 30 * len(proposed), 640))
        while self.page.window().dialogs.run(dlg) == QDialog.Accepted:
            try:
                edited = [replace(scan, id=table.index_for_row(index).data().strip()) for index, scan in enumerate(proposed)]
                ScanSet(list(self.page.window().project_state.view.scans.scans) + edited)
                return edited
            except ValueError as e:
                QMessageBox.warning(self.page, "Add scans", str(e))
        return None
