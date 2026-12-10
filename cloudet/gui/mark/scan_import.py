"""Add clouds to the project and import saved groups."""

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFileDialog, QHeaderView, QInputDialog, QLabel, QMessageBox, QTableWidget, QTableWidgetItem, QVBoxLayout

from cloudet.core.plyio import read_ply_count
from cloudet.data.scan_projects import add_scans, import_single_project, ply_files_in, propose_scans
from cloudet.data.scans import ScanSet, resolve_cloud_path
from cloudet.gui.common.errors import UserError


class ScanImport:
    """Collect scan additions and validate their names before writing them."""

    def build_project_menu(self) -> None:
        menu = self.win.menuBar().addMenu("Project")
        self.ms_add_files_act = menu.addAction("Add scans (PLY files)…", lambda: self.win.guard(self.ms_add_files))
        self.ms_add_folder_act = menu.addAction(
            "Add scans (all PLY files in a folder)…", lambda: self.win.guard(self.ms_add_folder)
        )
        menu.addSeparator()
        self.ms_import_act = menu.addAction(
            "Import single-scan project into a scan…", lambda: self.win.guard(self._ms_import)
        )
        self.ms_import_act.setToolTip(
            "Copy the groups of an older single-scan Cloudet project into a scan of this project."
        )
        self._ms_sync_actions()

    def _ms_sync_actions(self) -> None:
        for name in ("ms_add_files_act", "ms_add_folder_act"):
            if hasattr(self, name):
                getattr(self, name).setEnabled(True)
        if self.ms_import_act is not None:
            self.ms_import_act.setEnabled(bool(self.project_scan_ids()))

    def _ms_import(self) -> None:
        ids = self.project_scan_ids()
        start = ids.index(self.win.open_scan) if self.win.open_scan in ids else 0
        sid, ok = QInputDialog.getItem(self.win, "Import project", "into scan:", ids, start, False)
        if not ok:
            return
        src = QFileDialog.getExistingDirectory(self.win, f"Single-scan project for {sid}", str(self.win.project_root))
        if not src:
            return
        self._ms_import_into(sid, Path(src))

    def _ms_import_into(self, sid: str, src: Path) -> None:
        if sid == self.win.open_scan and len(self.win.full_points):
            n = len(self.win.full_points)
        else:
            n = read_ply_count(resolve_cloud_path(self.win.project_root, self.win.scans.get(sid)))
        if self.win.model.groups(sid) or self.win.model.is_dirty(sid):
            raise FileExistsError(f"{sid} already has groups open; import into a scan without groups")
        dest = import_single_project(self.win.project_root, sid, src, expected_n_points=n)
        if self.win.model.is_loaded(sid):
            self.win.model.discard(sid)  # read the imported groups
        self.refresh_marker_rows(reload_disk=True)
        self.win.status(f"imported {src} into {dest}")

    def open_startup_cloud(self, path: Path) -> None:
        """Open the given point cloud, adding it to this project when necessary."""
        target = path.resolve()
        for scan in self.win.scans:
            if resolve_cloud_path(self.win.project_root, scan).resolve() == target:
                self._ms_switch(scan.id)
                return
        if not target.is_file():
            raise UserError(f"no such point cloud: {path}")
        self._ms_add([target], confirm=False)

    def ms_add_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self.win, "Add scans: point clouds", str(self.win.project_root), "Point clouds (*.ply);;All files (*)"
        )
        if files:
            self._ms_add([Path(f) for f in files])

    def ms_add_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self.win, "Add scans: folder of PLY files", str(self.win.project_root))
        if not folder:
            return
        files = ply_files_in(folder)
        if not files:
            raise UserError(f"no .ply files in {folder}")
        self._ms_add(files)

    def _ms_add(self, files: list[Path], *, confirm: bool = True) -> list[str]:
        """Add ``files`` as scans; open the first one when no scan is open. Returns the new ids."""
        proposed = propose_scans(self.win.project_root, files, self.win.scans)
        if not proposed:
            self.win.status("those clouds are already scans of this project")
            return []
        if confirm:
            proposed = self._ms_edit_scans(proposed)
            if not proposed:
                return []
        self.win.scans = add_scans(self.win.project_root, proposed)
        self.win.old_single_project = False  # it is a multi-scan project now (the user added scans)
        self._ms_sync_actions()
        self.win.reload_registration()
        self.refresh_marker_rows(reload_disk=True)
        ids = [s.id for s in proposed]
        self.win.status(f"added {len(ids)} scans: {', '.join(ids)}")
        if self.win.open_scan is None:
            self._ms_switch(ids[0])
        else:
            self.win.groups_panel.refresh_tree()
        self.win.signals.notify(self.win.signals.project_changed)  # its scans changed
        return ids

    def _ms_edit_scans(self, proposed):
        """Dialog to check the new scans and edit their ids; None if cancelled."""
        dlg = QDialog(self.win)
        dlg.setWindowTitle("Add scans")
        lay = QVBoxLayout(dlg)
        note = QLabel(
            ("This folder is an older single-scan project: adding scans makes it a multi-scan project "
             "(its groups/ stay where they are and are not read; Import copies them into a scan).\n"
             if self.win.old_single_project else "")
            + "The clouds are referenced where they are (paths relative to the project folder "
            "are written to scans.json). Edit an id by double-clicking it."
        )
        note.setWordWrap(True)
        lay.addWidget(note)
        table = QTableWidget(len(proposed), 3)
        table.setHorizontalHeaderLabels(["Scan id", "Cloud", "Points"])
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        for i, s in enumerate(proposed):
            table.setItem(i, 0, QTableWidgetItem(s.id))
            for j, text in ((1, s.cloud), (2, f"{s.n_points:,}" if s.n_points is not None else "")):
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                table.setItem(i, j, item)
        lay.addWidget(table)
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.accepted.connect(dlg.accept)
        box.rejected.connect(dlg.reject)
        lay.addWidget(box)
        dlg.resize(720, min(160 + 30 * len(proposed), 640))
        while dlg.exec() == QDialog.Accepted:
            try:
                edited = [replace(s, id=table.item(i, 0).text().strip()) for i, s in enumerate(proposed)]
                ScanSet(list(self.win.scans.scans) + edited)
                return edited
            except ValueError as e:
                QMessageBox.warning(self.win, "Add scans", str(e))
        return None
