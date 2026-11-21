"""Multi-scan projects: scan switcher (PROJECT card) and the Markers dock.

A project folder with ``scans.json``, or a new folder, is a multi-scan
project: clouds are added with Add scans (files or a folder; they are
referenced, not copied). Phase **Register** keeps groups in
``scans/<scan_id>/`` (markers / stickers); phase **Measure** in
``measure/<scan_id>/`` (detector faces). Display and pick caches always live
in ``scans/<id>/cache/``. Only one scan's cloud is in memory. Switching
saves or discards the open scan's groups (asked when they differ from disk),
then loads the chosen scan's cloud and the phase's saved groups. The Markers
and Registration docks are Register-only. Checked scans are drawn with the
open one, as exported or (Registered / Measure) placed by the last
registration.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pyvista as pv

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QFont, QIcon, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.core.plyio import read_ply_count
from cloudet.project.store import prune_groups
from cloudet.registration.multiscan import (
    PHASE_MEASURE,
    PHASE_REGISTER,
    add_scans,
    groups_fingerprint,
    import_single_project,
    is_multiscan,
    is_new_project,
    live_group_docs,
    load_phase_docs,
    load_scan_docs,
    phase_dir,
    ply_files_in,
    propose_scans,
    scan_dir,
    scan_display_xyz,
    sticker_table,
    write_stickers,
)
from cloudet.project.schema import circle_from_json
from cloudet.registration.scans import ScanSet, load_scans, resolve_cloud_path
from cloudet.ui.feature_mixin import sigma_text
from cloudet.ui.qt_helpers import route_vtk_messages_to_file
from cloudet.ui.widgets import UI_STYLE

MARKER_COLUMNS = ("Scan", "Name", "Export as", "Scans", "x", "y", "z", "h µm", "σ µm", "mis %", "Status")
OVERLAY_COLORS = ("#e07b39", "#3a8fd6", "#4f9e4f", "#a85aa8", "#c9a227", "#d65a7a", "#3fa8a0", "#8a6d3b")
OPEN_SCAN_COLOR = "#d1d1d1"  # the base cloud's grey


def _rings(circles: list[dict], n: int = 64):
    """Polylines of circle rims and their centers / names, from saved circle JSON."""
    pts, lines, centers, names = [], [], [], []
    for c in circles:
        try:
            cir = circle_from_json(c)
        except (KeyError, TypeError, ValueError):
            continue
        nrm = np.asarray(cir.normal, dtype=np.float64)
        nrm = nrm / max(float(np.linalg.norm(nrm)), 1e-12)
        tmp = np.array([1.0, 0.0, 0.0]) if abs(nrm[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(nrm, tmp)
        u /= np.linalg.norm(u)
        v = np.cross(nrm, u)
        t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        ring = np.asarray(cir.center) + 0.5 * float(cir.diameter_mm) * (
            np.cos(t)[:, None] * u + np.sin(t)[:, None] * v
        )
        k = sum(len(p) for p in pts)
        pts.append(ring)
        lines.extend([n + 1, *range(k, k + n), k])
        centers.append(np.asarray(cir.center, dtype=np.float64))
        names.append(str(c.get("name") or f"cir{int(c.get('circle_index', 0))}"))
    if not pts:
        return None, None, None, []
    return np.vstack(pts), np.asarray(lines, dtype=np.int64), np.vstack(centers), names


class MultiScanMixin:
    _ms_root: Path | None = None
    _ms_scans = None
    _ms_current: str | None = None
    _ms_saved_fp: str | None = None
    _ms_phase: str = PHASE_REGISTER

    # ------------------------------------------------------------------
    # PROJECT card: scan row
    # ------------------------------------------------------------------

    def _build_scan_row(self, lay) -> None:
        self.ms_row = QWidget()
        col = QVBoxLayout(self.ms_row)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(4)
        phase_row = QHBoxLayout()
        phase_row.setContentsMargins(0, 0, 0, 0)
        phase_row.addWidget(QLabel("Phase"))
        self.ms_phase_group = QButtonGroup(self.ms_row)
        self.ms_register_btn = QPushButton("Register")
        self.ms_measure_btn = QPushButton("Measure")
        for btn, tip in (
            (self.ms_register_btn, "Markers / stickers per scan (scans/<id>/). Markers and Registration docks."),
            (
                self.ms_measure_btn,
                "Detector faces per scan (measure/<id>/). Overlays use the last registration; "
                "display / pick cache stays in scans/<id>/cache/.",
            ),
        ):
            btn.setCheckable(True)
            btn.setObjectName("secondaryBtn")
            btn.setToolTip(tip)
            phase_row.addWidget(btn)
        self.ms_phase_group.addButton(self.ms_register_btn)
        self.ms_phase_group.addButton(self.ms_measure_btn)
        self.ms_register_btn.setChecked(True)
        self.ms_phase_group.buttonClicked.connect(
            lambda btn: self._guard(lambda: self._ms_set_phase(
                PHASE_MEASURE if btn is self.ms_measure_btn else PHASE_REGISTER
            ))
        )
        phase_row.addStretch(1)
        col.addLayout(phase_row)
        self.sc_tree = QTreeWidget()
        self.sc_tree.setHeaderLabels(["Scan", "Points", "Circles"])
        self.sc_tree.setRootIsDecorated(False)
        self.sc_tree.header().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.sc_tree.setMinimumHeight(110)
        self.sc_tree.setMaximumHeight(170)
        self.sc_tree.setToolTip(
            "Scans of this project. Check a scan to show its cloud and saved circles with the "
            "open one (view only; picking stays on the open scan). Double-click (or Open) to "
            "open a scan: the open scan's groups are saved or discarded first."
        )
        self.sc_tree.itemChanged.connect(lambda item, c: self._guard(lambda: self._on_scan_item_changed(item)))
        self.sc_tree.itemDoubleClicked.connect(
            lambda item, c: self._guard(lambda: self._ms_choose(item.data(0, Qt.UserRole)))
        )
        self.sc_tree.itemSelectionChanged.connect(self._ms_sync_open_btn)
        col.addWidget(self.sc_tree)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        self.ms_open_btn = QPushButton("Open")
        self.ms_open_btn.setObjectName("secondaryBtn")
        self.ms_open_btn.setToolTip("Open the selected scan (same as double-click).")
        self.ms_open_btn.clicked.connect(lambda: self._guard(self._ms_open_selected))
        row.addWidget(self.ms_open_btn)
        self.sc_names_cb = QCheckBox("Names")
        self.sc_names_cb.setChecked(True)
        self.sc_names_cb.setToolTip("Show the names of the circles of checked scans.")
        self.sc_names_cb.toggled.connect(lambda _=None: self._guard(self._ms_draw_overlays, busy=False))
        row.addWidget(self.sc_names_cb)
        self.sc_reg_cb = QCheckBox("Registered")
        self.sc_reg_cb.setToolTip(
            "Show the checked scans placed by the last registration (relative to the open scan), "
            "instead of in their exported coordinates."
        )
        self.sc_reg_cb.setEnabled(False)
        self.sc_reg_cb.toggled.connect(lambda _=None: self._guard(self._ms_draw_overlays, busy=False))
        row.addWidget(self.sc_reg_cb)
        row.addStretch(1)
        self.ms_add_btn = QPushButton("Add scans")
        self.ms_add_btn.setObjectName("secondaryBtn")
        self.ms_add_btn.setToolTip(
            "Add point clouds (PLY) as scans of this project. The files are referenced "
            "where they are, not copied."
        )
        menu = QMenu(self.ms_add_btn)
        menu.addAction("PLY files…", lambda: self._guard(self._ms_add_files))
        menu.addAction("All PLY files in a folder…", lambda: self._guard(self._ms_add_folder))
        self.ms_add_btn.setMenu(menu)
        row.addWidget(self.ms_add_btn)
        col.addLayout(row)
        lay.addWidget(self.ms_row)
        self.ms_row.hide()
        self._build_project_menu()

    def _ms_selected_sid(self) -> str | None:
        items = self.sc_tree.selectedItems() if hasattr(self, "sc_tree") else []
        return items[0].data(0, Qt.UserRole) if items else None

    def _ms_sync_open_btn(self) -> None:
        if hasattr(self, "ms_open_btn"):
            sid = self._ms_selected_sid()
            self.ms_open_btn.setEnabled(sid is not None and sid != self._ms_current)

    def _ms_open_selected(self) -> None:
        self._ms_choose(self._ms_selected_sid())

    def _build_project_menu(self) -> None:
        menu = self.menuBar().addMenu("Project")
        menu.addAction("Open or create project folder…", lambda: self._guard(self._browse_project, busy=False))
        menu.addSeparator()
        self.ms_add_files_act = menu.addAction("Add scans (PLY files)…", lambda: self._guard(self._ms_add_files))
        self.ms_add_folder_act = menu.addAction(
            "Add scans (all PLY files in a folder)…", lambda: self._guard(self._ms_add_folder)
        )
        menu.addSeparator()
        self.ms_import_act = menu.addAction(
            "Import single-scan project into a scan…", lambda: self._guard(self._ms_import)
        )
        self.ms_import_act.setToolTip(
            "Copy the groups of an older single-scan Cloudet project into a scan of this project."
        )
        self._ms_sync_actions()

    def _ms_sync_actions(self) -> None:
        multi = self._ms_root is not None
        for name in ("ms_add_files_act", "ms_add_folder_act"):
            if hasattr(self, name):
                getattr(self, name).setEnabled(multi)
        if hasattr(self, "ms_import_act"):
            self.ms_import_act.setEnabled(
                multi and not self._ms_is_measure() and bool(self._ms_scan_ids())
            )

    def _ms_setup(self, path: Path) -> None:
        """Multi-scan mode for a folder with scans.json or a new folder, else single-scan."""
        self._ms_current = None
        self._ms_saved_fp = None
        self._ms_phase = PHASE_REGISTER
        self._ms_overlay_ids = set()
        self._ms_overlay_cache = {}
        self._ms_point_counts = {}
        if is_multiscan(path) or is_new_project(path):
            self._ms_root = Path(path)
            self._ms_scans = load_scans(path) or ScanSet()
        else:
            self._ms_root = None
            self._ms_scans = None
        multi = self._ms_root is not None
        if hasattr(self, "ms_row"):
            self.ms_row.setVisible(multi)
        if hasattr(self, "ms_register_btn"):
            self.ms_register_btn.setChecked(True)
        self._ms_fill_scan_list()
        self._ms_sync_actions()
        self._ms_sync_phase_ui()
        for name in ("open_cloud_btn", "load_cloud_btn"):
            if hasattr(self, name):
                getattr(self, name).setEnabled(not multi)
        if hasattr(self, "source_card"):
            self.source_card.setVisible(not multi)
        self._ms_draw_overlays()
        if multi:
            n = len(self._ms_scan_ids())
            if n:
                self._status(f"multi-scan project: {n} scans; open one in the PROJECT list (double-click)")
            else:
                self._status("new project: add point clouds under PROJECT → Add scans")
            self._markers_refresh(reload_disk=True)
        if hasattr(self, "_rg_reload"):
            self._rg_reload()

    def _ms_scan_ids(self) -> list[str]:
        return [s.id for s in self._ms_scans.enabled()] if self._ms_scans is not None else []

    def _ms_is_measure(self) -> bool:
        return getattr(self, "_ms_phase", PHASE_REGISTER) == PHASE_MEASURE

    def _ms_phase_dir(self, sid: str) -> Path:
        return phase_dir(self._ms_root, sid, self._ms_phase)

    def _ms_cache_dir(self) -> Path:
        """Folder whose ``cache/`` display and pick indexes use (always Register's)."""
        if self._ms_root is not None and self._ms_current is not None:
            return scan_dir(self._ms_root, self._ms_current)
        return self.project_dir

    def _ms_load_docs(self, sid: str) -> list[dict]:
        return load_phase_docs(self._ms_root, sid, self._ms_phase)

    def _ms_saved_circles(self, sid: str) -> list[dict]:
        """Sticker rings for overlays (Register only)."""
        if self._ms_is_measure():
            return []
        return [
            c for d in load_scan_docs(self._ms_root, sid) for c in (d.get("fit") or {}).get("circles") or []
        ]

    def _ms_sync_phase_ui(self) -> None:
        multi = self._ms_root is not None
        register = multi and not self._ms_is_measure()
        if hasattr(self, "markers_dock"):
            self.markers_dock.setVisible(register)
        if hasattr(self, "registration_dock"):
            self.registration_dock.setVisible(register)
        if hasattr(self, "sc_tree"):
            self.sc_tree.setHeaderLabels(
                ["Scan", "Points", "Groups" if self._ms_is_measure() else "Circles"]
            )
        if hasattr(self, "sc_reg_cb"):
            has_tf = bool(getattr(self, "_ms_transforms", {}))
            if self._ms_is_measure() and has_tf:
                self.sc_reg_cb.setChecked(True)
                self.sc_reg_cb.setEnabled(False)
            else:
                self.sc_reg_cb.setEnabled(multi and has_tf)
                if not has_tf:
                    self.sc_reg_cb.setChecked(False)
        if hasattr(self, "ms_import_act"):
            self.ms_import_act.setEnabled(register and bool(self._ms_scan_ids()))

    def _ms_set_phase(self, phase: str) -> None:
        if self._ms_root is None or phase == self._ms_phase:
            if hasattr(self, "ms_register_btn"):
                (self.ms_measure_btn if self._ms_is_measure() else self.ms_register_btn).setChecked(True)
            return
        if not self._ms_confirm_leave(f"Save before switching to {phase}?"):
            if hasattr(self, "ms_register_btn"):
                (self.ms_measure_btn if self._ms_is_measure() else self.ms_register_btn).setChecked(True)
            return
        self._ms_phase = phase
        if hasattr(self, "ms_register_btn"):
            (self.ms_measure_btn if phase == PHASE_MEASURE else self.ms_register_btn).setChecked(True)
        self._ms_sync_phase_ui()
        if self._ms_current is not None:
            self._ms_switch(self._ms_current)
        else:
            self._ms_fill_scan_list()
            self._ms_draw_overlays()
        label = "Measure" if phase == PHASE_MEASURE else "Register"
        note = ""
        if phase == PHASE_MEASURE and not getattr(self, "_ms_transforms", {}):
            note = " (no registration yet: overlays stay as exported; Adjust in Register first)"
        self._status(f"{label} phase{note}")

    def _ms_dirty(self) -> bool:
        if self._ms_root is None or self._ms_current is None or self._ms_saved_fp is None:
            return False
        return groups_fingerprint(self.groups) != self._ms_saved_fp

    def _ms_ask_unsaved(self, action: str) -> str:
        """'save' | 'discard' | 'cancel' for unsaved groups of the open scan."""
        box = QMessageBox(self)
        box.setWindowTitle("Unsaved groups")
        box.setText(f"{self._ms_current}: the groups differ from the saved ones.\n\n{action}")
        box.setStandardButtons(QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        box.setDefaultButton(QMessageBox.Save)
        ans = box.exec()
        return {QMessageBox.Save: "save", QMessageBox.Discard: "discard"}.get(ans, "cancel")

    def _ms_save_current(self) -> None:
        if self.groups:
            self._save_all()
        elif getattr(self, "_groups_synced_dir", None) == self.project_dir:
            prune_groups(self.project_dir, [])
            self._ms_mark_saved()

    def _ms_mark_saved(self) -> None:
        """Called after the open scan's groups were saved or loaded."""
        if self._ms_root is not None and self._ms_current is not None:
            self._ms_saved_fp = groups_fingerprint(self.groups)
            self._markers_refresh(reload_disk=True)
            self._ms_fill_scan_list()

    def _ms_confirm_leave(self, action: str) -> bool:
        if not self._ms_dirty():
            return True
        ans = self._ms_ask_unsaved(action)
        if ans == "cancel":
            return False
        if ans == "save":
            self._ms_save_current()
        return True

    def _ms_choose(self, sid: str | None) -> None:
        """Open scan ``sid`` (asking about unsaved groups of the open one)."""
        if sid is None or sid == self._ms_current:
            return
        if not self._ms_confirm_leave(f"Save before switching to {sid}?"):
            return
        self._ms_switch(sid)

    def _ms_switch(self, sid: str) -> None:
        scan = next(s for s in self._ms_scans.scans if s.id == sid)
        cloud = resolve_cloud_path(self._ms_root, scan)
        if not cloud.is_file():
            raise FileNotFoundError(f"{sid}: cloud not found: {cloud}")
        cam = self._ms_camera()
        self._clear_all()
        self.full_points = np.zeros((0, 3))
        self.grid = None
        self._base_display_xyz = None
        d = self._ms_phase_dir(sid)
        d.mkdir(parents=True, exist_ok=True)
        scan_dir(self._ms_root, sid).mkdir(parents=True, exist_ok=True)  # shared cache parent
        self.project_dir = d
        self._vtk_log_path = route_vtk_messages_to_file(d / "vtk.log")
        self._fit_log_path = d / "fit.log"
        self._ms_current = sid
        self._ms_saved_fp = None
        self._groups_synced_dir = None
        self.cloud_edit_path = str(cloud)
        self._load_cloud()
        self._update_project_labels()
        if self._ms_load_docs(sid):
            self._load_all()
        self._groups_synced_dir = d
        self._ms_set_camera(cam)
        self._ms_mark_saved()
        phase = "measure" if self._ms_is_measure() else "register"
        self._status(
            f"{sid} ({phase}): {len(self.full_points):,} points, {len(self.groups)} groups"
        )

    def _ms_camera(self):
        if getattr(self, "_view_frame", None) is not None or not len(self.full_points):
            return None
        try:
            return self.plotter.camera_position
        except Exception:
            return None

    def _ms_set_camera(self, cam) -> None:
        if cam is None:
            return
        try:
            self.plotter.camera_position = cam
            self.plotter.render()
        except Exception:
            pass

    def _ms_import(self) -> None:
        if self._ms_root is None:
            raise ValueError("not a multi-scan project")
        if self._ms_is_measure():
            raise ValueError("import into Register phase only (switch Phase → Register)")
        ids = self._ms_scan_ids()
        start = ids.index(self._ms_current) if self._ms_current in ids else 0
        sid, ok = QInputDialog.getItem(self, "Import project", "into scan:", ids, start, False)
        if not ok:
            return
        src = QFileDialog.getExistingDirectory(self, f"Single-scan project for {sid}", str(self._ms_root))
        if not src:
            return
        self._ms_import_into(sid, Path(src))

    def _ms_import_into(self, sid: str, src: Path) -> None:
        if sid == self._ms_current and len(self.full_points):
            n = len(self.full_points)
        else:
            n = read_ply_count(resolve_cloud_path(self._ms_root, self._ms_scans.get(sid)))
        if sid == self._ms_current and self.groups:
            raise FileExistsError(f"{sid} already has groups open; import into a scan without groups")
        dest = import_single_project(self._ms_root, sid, src, expected_n_points=n)
        if sid == self._ms_current:
            self._load_all()
        self._ms_mark_saved()
        self._ms_fill_scan_list()
        self._markers_refresh(reload_disk=True)
        self._status(f"imported {src} into {dest}")

    def _ms_add_files(self) -> None:
        if self._ms_root is None:
            raise ValueError("not a multi-scan project")
        files, _ = QFileDialog.getOpenFileNames(
            self, "Add scans: point clouds", str(self._ms_root), "Point clouds (*.ply);;All files (*)"
        )
        if files:
            self._ms_add([Path(f) for f in files])

    def _ms_add_folder(self) -> None:
        if self._ms_root is None:
            raise ValueError("not a multi-scan project")
        folder = QFileDialog.getExistingDirectory(self, "Add scans: folder of PLY files", str(self._ms_root))
        if not folder:
            return
        files = ply_files_in(folder)
        if not files:
            raise ValueError(f"no .ply files in {folder}")
        self._ms_add(files)

    def _ms_add(self, files: list[Path], *, confirm: bool = True) -> list[str]:
        """Add ``files`` as scans; open the first one when no scan is open. Returns the new ids."""
        proposed = propose_scans(self._ms_root, files, self._ms_scans)
        if not proposed:
            self._status("those clouds are already scans of this project")
            return []
        if confirm:
            proposed = self._ms_edit_scans(proposed)
            if not proposed:
                return []
        self._ms_scans = add_scans(self._ms_root, proposed)
        self._ms_fill_scan_list()
        self._ms_sync_actions()
        if hasattr(self, "_rg_reload"):
            self._rg_reload()
        self._markers_refresh(reload_disk=True)
        ids = [s.id for s in proposed]
        self._status(f"added {len(ids)} scans: {', '.join(ids)}")
        if self._ms_current is None:
            self._ms_switch(ids[0])
        return ids

    def _ms_edit_scans(self, proposed):
        """Dialog to check the new scans and edit their ids; None if cancelled."""
        dlg = QDialog(self)
        dlg.setWindowTitle("Add scans")
        lay = QVBoxLayout(dlg)
        note = QLabel(
            "The clouds are referenced where they are (paths relative to the project folder "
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
                ScanSet(list(self._ms_scans.scans) + edited)
                return edited
            except ValueError as e:
                QMessageBox.warning(self, "Add scans", str(e))
        return None

    def _ms_open_cloud(self, cloud: str | Path) -> None:
        """Startup ``--cloud`` in a multi-scan project: open its scan, adding it if new."""
        if self._ms_root is None:
            return
        target = Path(cloud).expanduser().resolve()
        sid = next(
            (s.id for s in self._ms_scans if resolve_cloud_path(self._ms_root, s).resolve() == target), None
        )
        if sid is None:
            (sid,) = self._ms_add([target], confirm=False)
        if sid != self._ms_current:
            self._ms_switch(sid)

    def _ms_project_label(self) -> str | None:
        if self._ms_root is None:
            return None
        phase = "Measure" if self._ms_is_measure() else "Register"
        return f"{self._ms_root.name} / {self._ms_current or '(no scan)'} [{phase}]"

    def closeEvent(self, event):  # noqa: N802
        if self._ms_dirty() and not self._ms_confirm_leave("Save before closing?"):
            event.ignore()
            return
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Scan list (PROJECT card): open a scan, other scans as view-only overlays
    # ------------------------------------------------------------------

    def _ms_scan_color(self, sid: str) -> str:
        if sid == self._ms_current:
            return OPEN_SCAN_COLOR
        ids = self._ms_scan_ids()
        return OVERLAY_COLORS[ids.index(sid) % len(OVERLAY_COLORS)] if sid in ids else "#888888"

    def _ms_scan_points(self, scan) -> int | None:
        """``n_points`` from scans.json, else from the PLY header (remembered)."""
        if scan.n_points is not None:
            return scan.n_points
        counts = self.__dict__.setdefault("_ms_point_counts", {})
        if scan.id not in counts:
            try:
                counts[scan.id] = read_ply_count(resolve_cloud_path(self._ms_root, scan))
            except (OSError, ValueError, KeyError):
                counts[scan.id] = None
        return counts[scan.id]

    def _ms_fill_scan_list(self) -> None:
        if not hasattr(self, "sc_tree"):
            return
        t = self.sc_tree
        selected = self._ms_selected_sid()
        t.blockSignals(True)
        t.clear()
        shown = getattr(self, "_ms_overlay_ids", set())
        sids = self._ms_scan_ids() if self._ms_root is not None else []
        if self._ms_root is not None and not sids:
            item = QTreeWidgetItem(["No scans yet: Add scans →", "", ""])
            item.setFlags(Qt.NoItemFlags)
            t.addTopLevelItem(item)
        for sid in sids:
            scan = self._ms_scans.get(sid)
            is_open = sid == self._ms_current
            if self._ms_is_measure():
                docs = live_group_docs(self.groups) if is_open else self._ms_load_docs(sid)
                n_feat = len(docs)
            else:
                docs = live_group_docs(self.groups) if is_open else getattr(self, "_mk_disk_docs", {}).get(sid)
                if docs is None:
                    docs = load_scan_docs(self._ms_root, sid)
                n_feat = sum(len((d.get("fit") or {}).get("circles") or []) for d in docs)
            n_pts = self._ms_scan_points(scan)
            item = QTreeWidgetItem([
                f"{sid}  (open)" if is_open else sid,
                f"{n_pts:,}" if n_pts is not None else "?",
                str(n_feat),
            ])
            item.setData(0, Qt.UserRole, sid)
            pix = QPixmap(12, 12)
            pix.fill(QColor(self._ms_scan_color(sid)))
            item.setIcon(0, QIcon(pix))
            if is_open:
                font = QFont(item.font(0))
                font.setBold(True)
                item.setFont(0, font)
                item.setCheckState(0, Qt.Checked)
                item.setFlags(item.flags() & ~Qt.ItemIsUserCheckable)
                item.setToolTip(0, "The open scan (always shown; picking works on it).")
            else:
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(0, Qt.Checked if sid in shown else Qt.Unchecked)
            t.addTopLevelItem(item)
            if sid == selected:
                item.setSelected(True)
        t.blockSignals(False)
        self._ms_sync_open_btn()

    def _on_scan_item_changed(self, item) -> None:
        sid = item.data(0, Qt.UserRole)
        if sid is None or sid == self._ms_current:
            return
        if item.checkState(0) == Qt.Checked:
            self._ms_overlay_ids.add(sid)
        else:
            self._ms_overlay_ids.discard(sid)
            for key in [k for k in self._ms_overlay_cache if k[0] == sid]:
                del self._ms_overlay_cache[key]
        self._ms_draw_overlays()

    def _ms_on_transforms_changed(self) -> None:
        """Take the transforms of the last saved registration (Registration dock)."""
        doc = getattr(self, "_rg_doc", None)
        self._ms_transforms = (
            {sid: np.asarray(T, dtype=np.float64) for sid, T in doc["transforms"].items()} if doc else {}
        )
        self._ms_sync_phase_ui()
        self._ms_draw_overlays()

    def _ms_overlay_matrix(self, sid: str) -> np.ndarray | None:
        """Exported coordinates of ``sid`` → the open scan's, from the registration (None: as exported)."""
        if not (hasattr(self, "sc_reg_cb") and self.sc_reg_cb.isChecked()):
            return None
        tf = getattr(self, "_ms_transforms", {})
        if sid not in tf:
            return None
        if self._ms_current is None:
            return tf[sid]
        if self._ms_current not in tf:
            return None
        return np.linalg.inv(tf[self._ms_current]) @ tf[sid]

    def _ms_overlay_points(self, sid: str) -> np.ndarray:
        v = self.settings.view
        key = (sid, float(v.display_voxel_size_mm), int(v.display_max_points), str(v.display_downsample_backend))
        if key not in self._ms_overlay_cache:

            def note(n):
                self._status(f"{sid}: decimating {n:,} points for display (once; cached in the scan's folder) ...")
                QApplication.processEvents()

            self._ms_overlay_cache[key] = scan_display_xyz(
                self._ms_root, self._ms_scans.get(sid),
                voxel_size=key[1], max_points=key[2], backend=key[3], on_decimate=note,
            )
        return self._ms_overlay_cache[key]

    def _ms_draw_overlays(self, *, render: bool = True) -> None:
        """(Re)draw the checked scans other than the open one, in the current view frame."""
        if not hasattr(self, "plotter"):
            return
        old = getattr(self, "_ms_overlay_actors", [])
        for name in old:
            self.plotter.remove_actor(name, render=False)
        self._ms_overlay_actors = []
        sids = [
            s for s in self._ms_scan_ids()
            if s in getattr(self, "_ms_overlay_ids", set()) and s != self._ms_current
        ] if self._ms_root is not None else []
        v = self.settings.view
        names_on = not hasattr(self, "sc_names_cb") or self.sc_names_cb.isChecked()
        unplaced = []
        for sid in sids:
            color = self._ms_scan_color(sid)
            M = self._ms_overlay_matrix(sid)
            if M is None and self.sc_reg_cb.isChecked():
                unplaced.append(sid)

            def place(xyz, M=M):
                return self._to_view_points(xyz if M is None else xyz @ M[:3, :3].T + M[:3, 3])

            name = f"ms_overlay_{sid}"
            self.plotter.add_points(
                place(self._ms_overlay_points(sid)),
                name=name, color=color, point_size=v.base_point_size,
                render_points_as_spheres=False, reset_camera=False, pickable=False,
            )
            self._ms_overlay_actors.append(name)
            pts, lines, centers, labels = _rings(self._ms_saved_circles(sid))
            if pts is None:
                continue
            ring = pv.PolyData(place(pts))
            ring.lines = lines
            name = f"ms_overlay_cir_{sid}"
            self.plotter.add_mesh(ring, name=name, color=color, line_width=2.0, reset_camera=False, pickable=False)
            self._ms_overlay_actors.append(name)
            if names_on:
                name = f"ms_overlay_lbl_{sid}"
                self.plotter.add_point_labels(
                    place(centers), [f"{sid}:{s}" for s in labels], name=name,
                    font_size=11, text_color=color, show_points=False, shape=None,
                    always_visible=True, reset_camera=False,
                )
                self._ms_overlay_actors.append(name)
        if unplaced:
            self._status(f"not in the last registration (shown as exported): {', '.join(unplaced)}")
        if sids and not old and not len(self.full_points):
            self.plotter.reset_camera()
        if render:
            self.plotter.render()

    # ------------------------------------------------------------------
    # Markers dock
    # ------------------------------------------------------------------

    def _build_markers_dock(self) -> None:
        dock = QDockWidget("Markers", self)
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        dock.setStyleSheet(UI_STYLE)
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(8)
        title = QLabel("MARKERS")
        title.setObjectName("sectionTitle")
        lay.addWidget(title)
        self.mk_summary = QLabel("")
        self.mk_summary.setObjectName("muted")
        self.mk_summary.setWordWrap(True)
        lay.addWidget(self.mk_summary)

        row = QHBoxLayout()
        row.addWidget(QLabel("Φ (mm)"))
        self.mk_diam_spin = QDoubleSpinBox()
        self.mk_diam_spin.setRange(0.0, 500.0)
        self.mk_diam_spin.setDecimals(2)
        self.mk_diam_spin.setValue(20.32)
        self.mk_diam_spin.setToolTip("Only circular features of this diameter are exported (0 = any).")
        row.addWidget(self.mk_diam_spin)
        row.addWidget(QLabel("σ (mm)"))
        self.mk_sigma_spin = QDoubleSpinBox()
        self.mk_sigma_spin.setRange(0.001, 10.0)
        self.mk_sigma_spin.setDecimals(3)
        self.mk_sigma_spin.setSingleStep(0.01)
        self.mk_sigma_spin.setValue(0.1)
        self.mk_sigma_spin.setToolTip("A-priori sticker noise per coordinate written to markers.json.")
        row.addWidget(self.mk_sigma_spin)
        self.mk_warned_cb = QCheckBox("include warned")
        self.mk_warned_cb.setToolTip("Also export circles whose fit has quality warnings.")
        row.addWidget(self.mk_warned_cb)
        row.addStretch()
        lay.addLayout(row)
        for wdg in (self.mk_diam_spin, self.mk_sigma_spin):
            wdg.valueChanged.connect(lambda _=None: self._guard(lambda: self._markers_refresh(), busy=False))
        self.mk_warned_cb.toggled.connect(lambda _=None: self._guard(lambda: self._markers_refresh(), busy=False))

        self.mk_table = QTableWidget(0, len(MARKER_COLUMNS))
        self.mk_table.setHorizontalHeaderLabels(list(MARKER_COLUMNS))
        self.mk_table.verticalHeader().setVisible(False)
        self.mk_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.mk_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.mk_table.setSortingEnabled(True)
        self.mk_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        lay.addWidget(self.mk_table, stretch=1)

        btns = QHBoxLayout()
        refresh = QPushButton("Refresh")
        refresh.setObjectName("secondaryBtn")
        refresh.clicked.connect(lambda: self._guard(lambda: self._markers_refresh(reload_disk=True), busy=False))
        btns.addWidget(refresh)
        self.mk_export_btn = QPushButton("Export to markers.json…")
        self.mk_export_btn.setObjectName("primaryBtn")
        self.mk_export_btn.setToolTip(
            "Write the exported circles of all scans as class 'sticker' observations to "
            "registration/markers.json (cones and other observations are kept; previous file → .bak)."
        )
        self.mk_export_btn.clicked.connect(lambda: self._guard(self._markers_export))
        btns.addWidget(self.mk_export_btn)
        lay.addLayout(btns)

        dock.setWidget(w)
        dock.setMinimumWidth(340)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.markers_dock = dock
        if hasattr(self, "uv_dock"):
            self.tabifyDockWidget(self.uv_dock, dock)
        dock.setVisible(False)
        self._mk_disk_docs: dict[str, list[dict]] = {}

    def _markers_table(self):
        sids = self._ms_scan_ids()
        docs = dict(self._mk_disk_docs)
        if self._ms_current is not None:
            docs[self._ms_current] = live_group_docs(self.groups)
        d = float(self.mk_diam_spin.value())
        return sticker_table(
            self._ms_root, sids, docs,
            diameter_mm=d if d > 0 else None,
            include_warned=self.mk_warned_cb.isChecked(),
            sigma_mm=float(self.mk_sigma_spin.value()),
        )

    def _markers_refresh(self, *, reload_disk: bool = False) -> None:
        if self._ms_root is None or not hasattr(self, "mk_table"):
            return
        if reload_disk or not self._mk_disk_docs:
            self._mk_disk_docs = {
                sid: load_scan_docs(self._ms_root, sid)
                for sid in self._ms_scan_ids() if sid != self._ms_current
            }
        rows, merged = self._markers_table()
        t = self.mk_table
        t.setSortingEnabled(False)
        t.setRowCount(len(rows))

        def num(v, fmt):
            return "" if v is None else fmt.format(v)

        for i, r in enumerate(rows):
            status = r.status or ""
            if r.warnings:
                status = f"{status}: " + "; ".join(r.warnings)
            name = (r.name or "") + (" (auto)" if r.name_auto else "")
            cells = (
                r.scan, name, r.export_name or ("—" if not r.used else ""),
                str(r.n_scans) if r.used else "",
                f"{r.center[0]:.2f}", f"{r.center[1]:.2f}", f"{r.center[2]:.2f}",
                num(None if r.height_mm is None else r.height_mm * 1e3, "{:+.0f}"),
                sigma_text(r.sigma_mm), num(None if r.mismatch is None else r.mismatch * 100, "{:.0f}"),
                status,
            )
            for j, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setToolTip(f"{r.scan} {r.source}")
                if not r.used:
                    item.setForeground(QBrush(QColor(140, 140, 140)))
                t.setItem(i, j, item)
        t.setSortingEnabled(True)
        used = [r for r in rows if r.used]
        multi = sum(1 for r in merged.rows if len(r["scans"]) >= 2)
        text = (
            f"{len(rows)} circles in {len(self._ms_scan_ids())} scans; {len(used)} exported "
            f"as {len(merged.rows)} stickers, {multi} seen in 2+ scans."
        )
        if merged.warnings:
            text += f"  {len(merged.warnings)} warning(s): " + " | ".join(merged.warnings[:3])
            if len(merged.warnings) > 3:
                text += " …"
        self.mk_summary.setText(text)
        self._ms_fill_scan_list()

    def _markers_export(self) -> None:
        if self._ms_root is None:
            raise ValueError("not a multi-scan project")
        if self._ms_dirty():
            box = QMessageBox(self)
            box.setWindowTitle("Unsaved groups")
            box.setText(f"{self._ms_current}: save the groups first? The export reads the saved groups.")
            box.setStandardButtons(QMessageBox.Save | QMessageBox.Cancel)
            if box.exec() != QMessageBox.Save:
                return
            self._ms_save_current()
        self._markers_refresh(reload_disk=True)
        rows, merged = self._markers_table()
        if not self._markers_confirm(merged):
            return
        path = write_stickers(self._ms_root, merged)
        self._status(f"wrote {sum(1 for r in rows if r.used)} sticker observations to {path}")

    def _markers_confirm(self, merged) -> bool:
        lines = [
            f"{r['name']:8s} {', '.join(r['scans'])}" + (f"   spread {r['spread_mm']:.2f} mm" if len(r["scans"]) > 1 else "")
            for r in merged.rows
        ]
        box = QMessageBox(self)
        box.setWindowTitle("Export stickers")
        multi = sum(1 for r in merged.rows if len(r["scans"]) >= 2)
        text = f"{len(merged.rows)} stickers ({multi} in 2+ scans) → registration/markers.json"
        if merged.warnings:
            text += "\n\nWarnings:\n" + "\n".join(merged.warnings)
        box.setText(text)
        box.setDetailedText("\n".join(lines))
        box.setStandardButtons(QMessageBox.Save | QMessageBox.Cancel)
        return box.exec() == QMessageBox.Save
