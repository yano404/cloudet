"""Multi-scan projects: scan switcher (PROJECT card) and the Markers dock.

A project folder with ``scans.json`` is a multi-scan project: each scan's
groups live in ``scans/<scan_id>/`` (an ordinary single-scan project) and
only one scan's cloud is in memory. Switching saves or discards the open
scan's groups (asked when they differ from disk), then loads the chosen
scan's cloud (from ``scans.json``) and saved groups. The Markers dock lists
the circles of every scan from the group JSON and exports the stickers to
``registration/markers.json``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.core.plyio import read_ply_xyz
from cloudet.project.store import prune_groups
from cloudet.registration.multiscan import (
    groups_fingerprint,
    import_single_project,
    is_multiscan,
    live_group_docs,
    load_scan_docs,
    scan_dir,
    sticker_table,
    write_stickers,
)
from cloudet.registration.scans import load_scans, resolve_cloud_path
from cloudet.ui.feature_mixin import sigma_text
from cloudet.ui.qt_helpers import route_vtk_messages_to_file
from cloudet.ui.widgets import UI_STYLE

MARKER_COLUMNS = ("Scan", "Name", "Export as", "Scans", "x", "y", "z", "h µm", "σ µm", "mis %", "Status")


class MultiScanMixin:
    _ms_root: Path | None = None
    _ms_scans = None
    _ms_current: str | None = None
    _ms_saved_fp: str | None = None

    # ------------------------------------------------------------------
    # PROJECT card: scan row
    # ------------------------------------------------------------------

    def _build_scan_row(self, lay) -> None:
        self.ms_row = QWidget()
        row = QHBoxLayout(self.ms_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Scan"))
        self.scan_combo = QComboBox()
        self.scan_combo.setToolTip(
            "Scans of this project (scans.json). Choosing one saves or discards the "
            "open scan's groups, then loads the chosen scan's cloud and groups."
        )
        self.scan_combo.activated.connect(lambda i: self._guard(lambda: self._on_scan_chosen(i)))
        row.addWidget(self.scan_combo, stretch=1)
        self.ms_import_btn = QPushButton("Import…")
        self.ms_import_btn.setObjectName("secondaryBtn")
        self.ms_import_btn.setToolTip(
            "Copy an existing single-scan Cloudet project (groups, manifest) into a scan of this project."
        )
        self.ms_import_btn.clicked.connect(lambda: self._guard(self._ms_import))
        row.addWidget(self.ms_import_btn)
        lay.addWidget(self.ms_row)
        self.ms_row.hide()

    def _ms_setup(self, path: Path) -> None:
        """Enter multi-scan mode if ``path`` has scans.json, else leave it."""
        self._ms_current = None
        self._ms_saved_fp = None
        if is_multiscan(path):
            self._ms_root = Path(path)
            self._ms_scans = load_scans(path)
        else:
            self._ms_root = None
            self._ms_scans = None
        multi = self._ms_root is not None
        if hasattr(self, "ms_row"):
            self.ms_row.setVisible(multi)
            self._ms_fill_combo()
        for name in ("open_cloud_btn", "load_cloud_btn"):
            if hasattr(self, name):
                getattr(self, name).setEnabled(not multi)
        if hasattr(self, "markers_dock"):
            self.markers_dock.setVisible(multi)
        if multi:
            self._status(f"multi-scan project: {len(self._ms_scan_ids())} scans; choose one under PROJECT → Scan")
            self._markers_refresh(reload_disk=True)

    def _ms_scan_ids(self) -> list[str]:
        return [s.id for s in self._ms_scans.enabled()] if self._ms_scans is not None else []

    def _ms_fill_combo(self) -> None:
        if not hasattr(self, "scan_combo"):
            return
        self.scan_combo.blockSignals(True)
        self.scan_combo.clear()
        if self._ms_root is not None:
            self.scan_combo.addItem("— choose a scan —", None)
            for sid in self._ms_scan_ids():
                n = sum(
                    len((d.get("fit") or {}).get("circles") or [])
                    for d in load_scan_docs(self._ms_root, sid)
                )
                self.scan_combo.addItem(f"{sid}   ({n} circles)" if n else sid, sid)
            k = self.scan_combo.findData(self._ms_current)
            self.scan_combo.setCurrentIndex(max(k, 0))
        self.scan_combo.blockSignals(False)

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
            self._ms_fill_combo()

    def _ms_confirm_leave(self, action: str) -> bool:
        if not self._ms_dirty():
            return True
        ans = self._ms_ask_unsaved(action)
        if ans == "cancel":
            return False
        if ans == "save":
            self._ms_save_current()
        return True

    def _on_scan_chosen(self, index: int) -> None:
        sid = self.scan_combo.itemData(index)
        if sid is None or sid == self._ms_current:
            self._ms_fill_combo()
            return
        if not self._ms_confirm_leave(f"Save before switching to {sid}?"):
            self._ms_fill_combo()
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
        d = scan_dir(self._ms_root, sid)
        d.mkdir(parents=True, exist_ok=True)
        self.project_dir = d
        self._vtk_log_path = route_vtk_messages_to_file(d / "vtk.log")
        self._fit_log_path = d / "fit.log"
        self._ms_current = sid
        self._ms_saved_fp = None
        self._groups_synced_dir = None
        self.cloud_edit_path = str(cloud)
        self._load_cloud()
        self._update_project_labels()
        if load_scan_docs(self._ms_root, sid):
            self._load_all()
        self._groups_synced_dir = d
        self._ms_set_camera(cam)
        self._ms_mark_saved()
        self._status(f"{sid}: {len(self.full_points):,} points, {len(self.groups)} groups")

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
            scan = next(s for s in self._ms_scans.scans if s.id == sid)
            n = len(read_ply_xyz(resolve_cloud_path(self._ms_root, scan)))
        if sid == self._ms_current and self.groups:
            raise FileExistsError(f"{sid} already has groups open; import into a scan without groups")
        dest = import_single_project(self._ms_root, sid, src, expected_n_points=n)
        if sid == self._ms_current:
            self._load_all()
        self._ms_mark_saved()
        self._ms_fill_combo()
        self._markers_refresh(reload_disk=True)
        self._status(f"imported {src} into {dest}")

    def _ms_project_label(self) -> str | None:
        if self._ms_root is None:
            return None
        return f"{self._ms_root.name} / {self._ms_current or '(no scan)'}"

    def closeEvent(self, event):  # noqa: N802
        if self._ms_dirty() and not self._ms_confirm_leave("Save before closing?"):
            event.ignore()
            return
        super().closeEvent(event)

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
