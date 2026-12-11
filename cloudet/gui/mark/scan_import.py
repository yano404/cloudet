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

    def __init__(self, window):
        self.page = window
        self.scans = window.scans_panel
        self.import_action = None

    def add_project_actions(self, menu):
        """Attach the scan commands to the project window's menu."""
        self.add_files_action = menu.addAction("Add scans (PLY files)…", lambda: self.page.window().guard(self.add_files, workspace="mark"))
        self.add_folder_action = menu.addAction(
            "Add scans (all PLY files in a folder)…", lambda: self.page.window().guard(self.add_folder, workspace="mark")
        )
        separator = menu.addSeparator()
        self.import_action = menu.addAction(
            "Import single-scan project into a scan…", lambda: self.page.window().guard(self._import_groups, workspace="mark")
        )
        self.import_action.setToolTip(
            "Copy the groups of an older single-scan Cloudet project into a scan of this project."
        )
        self.sync_actions()
        return self.add_files_action, self.add_folder_action, separator, self.import_action

    def sync_actions(self) -> None:
        if self.import_action is not None:
            self.import_action.setEnabled(bool(self.scans.project_scan_ids()))

    def _import_groups(self) -> None:
        ids = self.scans.project_scan_ids()
        start = ids.index(self.page.state.open_scan) if self.page.state.open_scan in ids else 0
        sid, ok = QInputDialog.getItem(self.page, "Import project", "into scan:", ids, start, False)
        if not ok:
            return
        src = QFileDialog.getExistingDirectory(self.page, f"Single-scan project for {sid}", str(self.page.window().project_state.view.root))
        if not src:
            return
        self._import_into(sid, Path(src))

    def _import_into(self, sid: str, src: Path) -> None:
        if sid == self.page.state.open_scan and len(self.page.state.full_points):
            n = len(self.page.state.full_points)
        else:
            n = read_ply_count(resolve_cloud_path(self.page.window().project_state.view.root, self.page.window().project_state.view.scans.get(sid)))
        if self.page.window().project_state.mark.groups(sid) or self.page.window().project_state.mark.is_dirty(sid):
            raise FileExistsError(f"{sid} already has groups open; import into a scan without groups")
        dest = import_single_project(self.page.window().project_state.view.root, sid, src, expected_n_points=n)
        if self.page.window().project_state.mark.is_loaded(sid):
            self.page.window().project_state.mark.discard(sid)  # read the imported groups
        self.page.stickers.refresh_marker_rows(reload_disk=True)
        self.page.window().status(f"imported {src} into {dest}", workspace="mark")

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
        files, _ = QFileDialog.getOpenFileNames(
            self.page, "Add scans: point clouds", str(self.page.window().project_state.view.root), "Point clouds (*.ply);;All files (*)"
        )
        if files:
            self.add_clouds([Path(f) for f in files])

    def add_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self.page, "Add scans: folder of PLY files", str(self.page.window().project_state.view.root))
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
            self.page.window().status("those clouds are already scans of this project", workspace="mark")
            return []
        if confirm:
            proposed = self._edit_scans(proposed)
            if not proposed:
                return []
        self.page.window().files.reload_registration(scans=add_scans(self.page.window().project_state.view.root, proposed))
        self.page.state.old_single_project = False  # it is a multi-scan project now (the user added scans)
        self.sync_actions()
        self.page.stickers.refresh_marker_rows(reload_disk=True)
        ids = [s.id for s in proposed]
        self.page.window().status(f"added {len(ids)} scans: {', '.join(ids)}", workspace="mark")
        if self.page.state.open_scan is None:
            self.scans.switch_scan(ids[0])
        else:
            self.page.groups_panel.groups.refresh_tree()
        return ids

    def _edit_scans(self, proposed):
        """Dialog to check the new scans and edit their ids; None if cancelled."""
        dlg = QDialog(self.page)
        dlg.setWindowTitle("Add scans")
        lay = QVBoxLayout(dlg)
        note = QLabel(
            ("This folder is an older single-scan project: adding scans makes it a multi-scan project "
             "(its groups/ stay where they are and are not read; Import copies them into a scan).\n"
             if self.page.state.old_single_project else "")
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
                ScanSet(list(self.page.window().project_state.view.scans.scans) + edited)
                return edited
            except ValueError as e:
                QMessageBox.warning(self.page, "Add scans", str(e))
        return None
