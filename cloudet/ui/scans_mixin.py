"""Multi-scan projects: scan switcher (PROJECT card) and the Markers dock.

A project folder with ``scans.json``, or a new folder, is a multi-scan
project: clouds are added with Add scans (files or a folder; they are
referenced, not copied). Phase **Register** keeps groups in
``scans/<scan_id>/`` (markers / stickers); phase **Measure** in
``measure/<scan_id>/`` (detector faces). Display and pick caches always live
in ``scans/<id>/cache/``. Only one scan's cloud is in memory; group edits for
visited scans stay in a per-phase :class:`~cloudet.project.session.ScanSessionStore`
when switching. **Save All** writes every dirty scan in the current phase to
disk (loading each cloud as needed). Closing the project or changing phase
asks when any scan is dirty.
The Markers and Registration docks are Register-only. Checked scans are drawn
with the open one, as exported or (Registered / Measure) placed by the last
registration.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pyvista as pv

from PySide6.QtCore import Qt, QTimer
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
from cloudet.project.session import CloudRamCache, ScanSessionStore, cloud_cache_key
from cloudet.project.store import prune_groups
from cloudet.registration.markers import load_markers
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


def _cone_axes(centers: np.ndarray, half_mm: float = 6.0):
    """Axis-aligned cross hairs at each cone centre (mm)."""
    if len(centers) == 0:
        return None, None
    arms = np.array(
        [
            [-half_mm, 0.0, 0.0],
            [half_mm, 0.0, 0.0],
            [0.0, -half_mm, 0.0],
            [0.0, half_mm, 0.0],
            [0.0, 0.0, -half_mm],
            [0.0, 0.0, half_mm],
        ],
        dtype=np.float64,
    )
    pts, lines = [], []
    for c in centers:
        k = len(pts)
        for a in arms:
            pts.append(c + a)
        # three segments: x, y, z
        lines.extend([2, k + 0, k + 1, 2, k + 2, k + 3, 2, k + 4, k + 5])
    return np.asarray(pts, dtype=np.float64), np.asarray(lines, dtype=np.int64)


class MultiScanMixin:
    _ms_root: Path | None = None
    _ms_scans = None
    _ms_current: str | None = None
    _ms_saved_fp: str | None = None
    _ms_phase: str = PHASE_REGISTER
    _ms_store: ScanSessionStore
    # At most one decoded cloud besides the open scan (point-budget capped).
    _ms_cloud_ram: CloudRamCache
    _MS_CLOUD_CACHE_MAX = 1

    # ------------------------------------------------------------------
    # PROJECT card: scan row
    # ------------------------------------------------------------------

    def _build_scan_row(self, lay) -> None:
        self.ms_row = QWidget()
        col = QVBoxLayout(self.ms_row)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(4)
        # Phase Mark/Register/Measure/Reduce lives in the top Workspace bar.
        # Keep hidden Register/Measure buttons so older harnesses that toggle
        # them still compile; they are not shown in the PROJECT card.
        phase_row = QHBoxLayout()
        phase_row.setContentsMargins(0, 0, 0, 0)
        self.ms_phase_group = QButtonGroup(self.ms_row)
        self.ms_register_btn = QPushButton("Register")
        self.ms_measure_btn = QPushButton("Measure")
        for btn in (self.ms_register_btn, self.ms_measure_btn):
            btn.setCheckable(True)
            btn.setObjectName("secondaryBtn")
            btn.hide()
            phase_row.addWidget(btn)
        self.ms_phase_group.addButton(self.ms_register_btn)
        self.ms_phase_group.addButton(self.ms_measure_btn)
        self.ms_register_btn.setChecked(True)
        self.ms_phase_group.buttonClicked.connect(
            lambda btn: self._guard(lambda: self._ms_set_phase(
                PHASE_MEASURE if btn is self.ms_measure_btn else PHASE_REGISTER
            ))
        )
        phase_wrap = QWidget()
        phase_wrap.setLayout(phase_row)
        phase_wrap.hide()
        col.addWidget(phase_wrap)
        self.ms_phase_banner = QLabel()
        self.ms_phase_banner.setWordWrap(True)
        self.ms_phase_banner.hide()
        col.addWidget(self.ms_phase_banner)
        self.sc_tree = QTreeWidget()
        self.sc_tree.setHeaderLabels(["Scan", "Points", "Markers"])
        self.sc_tree.setRootIsDecorated(False)
        self.sc_tree.header().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.sc_tree.setMinimumHeight(110)
        self.sc_tree.setMaximumHeight(170)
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
        self.ms_open_btn.setToolTip(
            "Load the selected scan's point cloud (same as double-click). "
            "Groups / markers are already indexed when the project opens."
        )
        self.ms_open_btn.clicked.connect(lambda: self._guard(self._ms_open_selected))
        row.addWidget(self.ms_open_btn)
        self.sc_names_cb = QCheckBox("Names")
        self.sc_names_cb.setChecked(True)
        self.sc_names_cb.setToolTip(
            "Show marker names (stickers and cones) on the open scan and checked scans."
        )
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
        self._ms_sync_phase_ui()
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
        self._ms_store = ScanSessionStore(phase=PHASE_REGISTER)
        self._ms_overlay_ids = set()
        self._ms_overlay_cache = {}
        self._ms_point_counts = {}
        self._ms_marker_set = None
        max_pts = 20_000_000
        if hasattr(self, "settings") and getattr(self.settings, "view", None) is not None:
            max_pts = int(getattr(self.settings.view, "cloud_cache_max_points", max_pts))
        self._ms_cloud_ram = CloudRamCache(
            max_entries=int(getattr(self, "_MS_CLOUD_CACHE_MAX", 1)),
            max_points=max_pts,
        )
        if is_multiscan(path) or is_new_project(path):
            self._ms_root = Path(path)
            self._ms_scans = load_scans(path) or ScanSet()
        else:
            self._ms_root = None
            self._ms_scans = None
        multi = self._ms_root is not None
        if hasattr(self, "ms_row"):
            # Workspace Browser replaces this list; keep it only for harnesses
            # without a Browser dock (and even then only when multi-scan).
            self.ms_row.setVisible(multi and not hasattr(self, "browser_dock"))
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
                # Index (groups / markers) without reading PLYs; Open loads a cloud.
                fixed = [s.id for s in self._ms_scans.enabled() if s.fixed]
                self._ms_switch(fixed[0] if fixed else self._ms_scan_ids()[0], load_cloud=False)
                self._status(
                    f"multi-scan project: {n} scans; groups loaded for "
                    f"{self._ms_current} (Open a scan to load its point cloud)"
                )
            else:
                self._status("new project: add point clouds under PROJECT → Add scans")
            self._markers_refresh(reload_disk=True)
        if hasattr(self, "_rg_reload"):
            self._rg_reload()
        if hasattr(self, "_ws_on_project_changed"):
            self._ws_on_project_changed()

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

    def _ms_sticker_circles(self, sid: str) -> list[dict]:
        """Sticker / circular-feature rings for 3D markers (Register only)."""
        if self._ms_is_measure():
            return []
        session = self._ms_groups_for(sid)
        if session is not None:
            return [
                c
                for g in session
                for c in ((g.get("fit") or {}).get("circles") or [])
            ]
        docs = getattr(self, "_mk_disk_docs", {}).get(sid)
        if docs is None:
            docs = load_scan_docs(self._ms_root, sid)
        return [
            c for d in docs for c in (d.get("fit") or {}).get("circles") or []
        ]

    def _ms_saved_circles(self, sid: str) -> list[dict]:
        """Alias kept for older call sites."""
        return self._ms_sticker_circles(sid)

    def _ms_reload_marker_set(self) -> None:
        self._ms_marker_set = (
            load_markers(self._ms_root) if self._ms_root is not None else None
        )

    def _ms_cone_observations(self, sid: str) -> list:
        """Cone (contact) marker observations for ``sid`` from markers.json."""
        if self._ms_is_measure() or self._ms_root is None:
            return []
        if getattr(self, "_ms_marker_set", None) is None:
            self._ms_reload_marker_set()
        ms = self._ms_marker_set
        if ms is None:
            return []
        return [o for o in ms.observations if o.scan == sid and o.kind == "cone"]

    def _ms_disk_docs(self, sid: str, *, refresh: bool = False) -> list[dict]:
        """Register-phase group docs for a non-open scan (cached)."""
        cache = self.__dict__.setdefault("_mk_disk_docs", {})
        if refresh or sid not in cache:
            if self._ms_root is None:
                cache[sid] = []
            else:
                cache[sid] = load_scan_docs(self._ms_root, sid)
        return cache[sid]

    def _ms_marker_count(self, sid: str, *, docs: list[dict] | None = None) -> int:
        """Stickers in groups + cone observations in markers.json."""
        session = self._ms_groups_for(sid)
        if self._ms_is_measure():
            if docs is None:
                if session is not None:
                    docs = live_group_docs(session)
                else:
                    docs = self._ms_load_docs(sid)
            return len(docs)
        if session is not None:
            n_stickers = sum(
                len((g.get("fit") or {}).get("circles") or []) for g in session
            )
        else:
            if docs is None:
                # Important: empty list [] is a valid cache miss trap if we used
                # ``.get(sid) is None`` — only reload when the key is absent.
                docs = self._ms_disk_docs(sid)
            n_stickers = sum(
                len((d.get("fit") or {}).get("circles") or []) for d in docs
            )
        return n_stickers + len(self._ms_cone_observations(sid))

    def _ms_sync_phase_ui(self) -> None:
        multi = self._ms_root is not None
        measure = multi and self._ms_is_measure()
        register = multi and not measure
        # Dock visibility: WorkspaceMixin owns it when present. Harnesses
        # without a workspace keep the old Register-shows-Markers rule.
        if hasattr(self, "_ws_apply_docks"):
            self._ws_apply_docks()
        else:
            if hasattr(self, "markers_dock"):
                self.markers_dock.setVisible(register)
            if hasattr(self, "registration_dock"):
                self.registration_dock.setVisible(register)
        if hasattr(self, "project_card") and hasattr(self.project_card, "_section_toggle"):
            self.project_card._section_toggle.setText("PROJECT")
        if hasattr(self, "groups_title"):
            self.groups_title.setText("GROUPS")
        if hasattr(self, "sc_tree"):
            self.sc_tree.setHeaderLabels(
                ["Scan", "Points", "Groups" if measure else "Markers"]
            )
            self.sc_tree.setToolTip(
                "Check a scan to overlay it with the open one. "
                "Double-click or Open loads that scan's cloud."
            )
        if hasattr(self, "sc_names_cb"):
            # Marker name labels only apply while editing scans/<id>/.
            self.sc_names_cb.setVisible(register or not multi)
        if hasattr(self, "sc_reg_cb"):
            has_tf = bool(getattr(self, "_ms_transforms", {}))
            if measure and has_tf:
                self.sc_reg_cb.setChecked(True)
                self.sc_reg_cb.setEnabled(False)
                self.sc_reg_cb.setText("Aligned")
                self.sc_reg_cb.setToolTip(
                    "Always on in Measure — checked scans stay placed by the last "
                    "registration."
                )
            else:
                self.sc_reg_cb.setText("Registered")
                self.sc_reg_cb.setToolTip(
                    "Show the checked scans placed by the last registration "
                    "(relative to the open scan), instead of in their exported coordinates."
                )
                self.sc_reg_cb.setEnabled(multi and has_tf)
                if not has_tf:
                    self.sc_reg_cb.setChecked(False)
        if hasattr(self, "ms_import_act"):
            self.ms_import_act.setEnabled(register and bool(self._ms_scan_ids()))
        if hasattr(self, "_ws_fill_browser"):
            self._ws_fill_browser()
        if hasattr(self, "_update_project_labels"):
            self._update_project_labels()

    def _ms_set_phase(self, phase: str) -> None:
        if self._ms_root is None or phase == self._ms_phase:
            if hasattr(self, "ms_register_btn"):
                (self.ms_measure_btn if self._ms_is_measure() else self.ms_register_btn).setChecked(True)
            return
        if not self._ms_confirm_leave(f"Save all dirty scans before switching to {phase}?"):
            if hasattr(self, "ms_register_btn"):
                (self.ms_measure_btn if self._ms_is_measure() else self.ms_register_btn).setChecked(True)
            return
        self._ms_commit_current()
        self._ms_phase = phase
        self._ms_store.set_phase(phase)
        if hasattr(self, "ms_register_btn"):
            (self.ms_measure_btn if phase == PHASE_MEASURE else self.ms_register_btn).setChecked(True)
        self._ms_sync_phase_ui()
        cur = self._ms_current
        had_cloud = len(self.full_points) > 0
        # Live groups belong to the previous phase; do not commit them into the
        # new phase when _ms_switch runs.
        self._ms_current = None
        self._ms_saved_fp = None
        self.groups = []
        if cur is not None:
            self._ms_switch(cur, load_cloud=had_cloud)
        else:
            self._ms_fill_scan_list()
            self._ms_draw_overlays()
        if phase == PHASE_MEASURE:
            if not getattr(self, "_ms_transforms", {}):
                self._status(
                    "Measure — no registration yet; overlays stay as exported. "
                    "Align in Register first."
                )
            else:
                self._status(
                    "Measure — detector faces; checked scans stay aligned. "
                    "Markers dock is hidden."
                )
        else:
            self._status("Register — stickers & cones, then Align. Switch to Measure after Export.")

    def _ms_commit_current(self) -> None:
        """Write the open scan's live groups into the session store (explicit only)."""
        if self._ms_root is None or self._ms_current is None:
            return
        disk_fp = self._ms_saved_fp
        if disk_fp is None:
            disk_fp = groups_fingerprint([])
        self._ms_store.put(self._ms_current, self.groups, disk_fp=disk_fp)

    def _ms_apply_edit_state(self, sid: str) -> bool:
        """Restore groups from the session store. Returns True if an entry existed."""
        entry = self._ms_store.get(sid)
        if entry is None:
            return False
        self.groups = entry.groups
        self._ms_saved_fp = entry.disk_fp
        if self.groups:
            ids = sorted(int(g["id"]) for g in self.groups)
            self.active_group_id = ids[0]
            self.next_group_id = ids[-1] + 1
        else:
            self.active_group_id = None
            self.next_group_id = 0
        if hasattr(self, "_refresh_tree"):
            self._refresh_tree()
        if hasattr(self, "_refresh_group_actors"):
            self._refresh_group_actors()
        if hasattr(self, "_sync_action_states"):
            self._sync_action_states()
        if hasattr(self, "_show_uv_for_selection"):
            try:
                self._show_uv_for_selection()
            except Exception:
                pass
        return True

    def _ms_groups_for(self, sid: str) -> list[dict] | None:
        """Live / session groups for ``sid``, or None if that scan was never opened."""
        if sid == self._ms_current:
            return self.groups
        store = getattr(self, "_ms_store", None)
        if store is None:
            return None
        entry = store.get(sid)
        return None if entry is None else entry.groups

    def _ms_sid_dirty(self, sid: str) -> bool:
        if sid == self._ms_current:
            return self._ms_store.is_dirty(
                sid,
                live_groups=self.groups,
                live_disk_fp=self._ms_saved_fp,
            )
        return self._ms_store.is_dirty(sid)

    def _ms_dirty_sids(self) -> list[str]:
        """Scan ids in the current phase with groups that differ from disk.

        Read-only: never writes the session store.
        """
        if self._ms_root is None:
            return []
        return self._ms_store.dirty_sids(
            live_sid=self._ms_current,
            live_groups=self.groups if self._ms_current is not None else None,
            live_disk_fp=self._ms_saved_fp,
        )

    def _ms_dirty(self) -> bool:
        if self._ms_root is None:
            return False
        return bool(self._ms_dirty_sids())

    def _ms_ask_unsaved(self, action: str) -> str:
        """'save' | 'discard' | 'cancel' when any scan in the phase is dirty."""
        dirty = self._ms_dirty_sids()
        box = QMessageBox(self)
        box.setWindowTitle("Unsaved groups")
        listed = ", ".join(dirty[:8]) + ("…" if len(dirty) > 8 else "")
        box.setText(
            f"Unsaved groups in {len(dirty)} scan(s): {listed}\n\n{action}"
        )
        box.setStandardButtons(QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        box.setDefaultButton(QMessageBox.Save)
        ans = box.exec()
        return {QMessageBox.Save: "save", QMessageBox.Discard: "discard"}.get(ans, "cancel")

    def _ms_discard_dirty(self) -> None:
        """Drop session edits for dirty scans (reload open scan from disk)."""
        self._ms_store.discard_dirty()
        if self._ms_current is not None:
            # Open scan may still hold live dirty groups; force unread then reload.
            self._ms_store.discard(self._ms_current)
            had_cloud = len(self.full_points) > 0
            self._ms_switch(self._ms_current, load_cloud=had_cloud)

    def _ms_save_current(self) -> None:
        """Write every dirty scan in the current phase (same as Save All)."""
        self._ms_save_all_scans()

    def _ms_save_all_scans(self) -> None:
        """Write dirty session scans in this phase to disk (loads each cloud)."""
        if self._ms_root is None:
            raise ValueError("not a multi-scan project")
        if self._ms_current is None:
            raise ValueError("multi-scan project: open a scan first (PROJECT scan list)")
        dirty = self._ms_dirty_sids()
        if not dirty:
            if self.groups:
                dirty = [self._ms_current]
            elif getattr(self, "_groups_synced_dir", None) == self.project_dir:
                prune_groups(self.project_dir, [])
                self._ms_mark_saved()
                self._status(f"saved 0 groups to {self.project_dir / 'groups'}")
                return
            else:
                raise ValueError("no groups to save")
        cur = self._ms_current
        had_cloud = len(self.full_points) > 0
        notes: list[str] = []
        try:
            for sid in dirty:
                if sid != self._ms_current or len(self.full_points) == 0:
                    self._ms_switch(sid, load_cloud=True)
                if len(self.full_points) == 0:
                    raise ValueError(f"{sid}: cloud not loaded")
                if not self.groups:
                    if getattr(self, "_groups_synced_dir", None) == self.project_dir:
                        prune_groups(self.project_dir, [])
                    self._ms_mark_saved()
                    notes.append(f"{sid} (0)")
                    continue
                self._save_groups_to_disk()
                notes.append(f"{sid} ({len(self.groups)})")
        finally:
            if self._ms_current != cur or (had_cloud and len(self.full_points) == 0):
                self._ms_switch(cur, load_cloud=had_cloud)
        self._status(f"saved scans: {', '.join(notes)}")

    def _ms_mark_saved(self) -> None:
        """Called after the open scan's groups were saved or loaded."""
        if self._ms_root is not None and self._ms_current is not None:
            self._ms_store.mark_saved(self._ms_current, self.groups)
            self._ms_saved_fp = groups_fingerprint(self.groups)
            self._markers_refresh(reload_disk=True)
            self._ms_fill_scan_list()

    def _ms_confirm_leave(self, action: str) -> bool:
        """Ask when any scan in the phase is dirty (phase change / close)."""
        if not self._ms_dirty():
            return True
        ans = self._ms_ask_unsaved(action)
        if ans == "cancel":
            return False
        if ans == "save":
            self._ms_save_all_scans()
        else:
            self._ms_discard_dirty()
        return True

    def _ms_cloud_cache_budget(self) -> int:
        if hasattr(self, "settings") and getattr(self.settings, "view", None) is not None:
            return int(getattr(self.settings.view, "cloud_cache_max_points", 20_000_000))
        return 20_000_000

    def _ms_cloud_cache_put(self, sid: str | None) -> None:
        """Remember the open cloud so switching back skips the PLY read."""
        if sid is None or len(getattr(self, "full_points", ())) == 0:
            return
        path = str(
            getattr(self, "cloud_path", "")
            or getattr(self, "cloud_edit_path", "")
            or ""
        )
        key = cloud_cache_key(path)
        if key is None:
            return
        ram = getattr(self, "_ms_cloud_ram", None)
        if ram is None:
            self._ms_cloud_ram = CloudRamCache(
                max_entries=int(getattr(self, "_MS_CLOUD_CACHE_MAX", 1)),
                max_points=self._ms_cloud_cache_budget(),
            )
            ram = self._ms_cloud_ram
        ram.max_entries = int(getattr(self, "_MS_CLOUD_CACHE_MAX", 1))
        ram.max_points = self._ms_cloud_cache_budget()
        ram.put(
            sid,
            {
                "points": self.full_points,
                "display": getattr(self, "_base_display_xyz", None),
                "grid": getattr(self, "grid", None),
                "path": path,
                "n_points": len(self.full_points),
            },
            key=key,
        )

    def _ms_cloud_cache_take(self, sid: str, cloud: Path | None = None) -> dict | None:
        ram = getattr(self, "_ms_cloud_ram", None)
        if ram is None:
            return None
        key = cloud_cache_key(cloud) if cloud is not None else None
        return ram.take(sid, key=key)

    def _ms_apply_cloud_slot(self, slot: dict, cloud: Path) -> None:
        """Restore a cached cloud into the viewer (no PLY read)."""
        self.full_points = slot["points"]
        self._base_display_xyz = slot.get("display")
        self.grid = slot.get("grid")
        self.cloud_path = slot.get("path") or str(cloud)
        self.cloud_edit_path = str(cloud)
        if hasattr(self, "cloud_label"):
            self.cloud_label.setText(cloud.name)
            self.cloud_label.setToolTip(str(cloud))
        if hasattr(self, "_refresh_base_actor"):
            self._refresh_base_actor()
        if hasattr(self, "_update_source_meta"):
            self._update_source_meta()
        if hasattr(self, "_sync_action_states"):
            self._sync_action_states()
        n = len(self.full_points)
        cached = " + index" if self.grid is not None else ""
        self._status(f"restored {n:,} points from memory{cached}")

    def _ms_choose(self, sid: str | None) -> None:
        """Open scan ``sid`` and load its point cloud (keeps other scans in session)."""
        if sid is None:
            return
        # Same scan with no cloud yet: Open loads the PLY without re-asking.
        if sid == self._ms_current and len(self.full_points):
            return
        self._ms_switch(sid, load_cloud=True)

    def _ms_switch(self, sid: str, *, load_cloud: bool = True) -> None:
        """Make ``sid`` the active scan; optionally read its PLY.

        Group edits of the previous scan are committed to
        :class:`~cloudet.project.session.ScanSessionStore`. The new scan
        restores from the store when present (including an intentional empty
        edit), otherwise from disk. Without ``load_cloud``, the Groups tree is
        available for browsing; pick / Fit / Save need the cloud
        (Open / double-click). Recently opened clouds stay in a small RAM
        cache so switching back does not re-read the PLY.
        """
        scan = next(s for s in self._ms_scans.scans if s.id == sid)
        cloud = resolve_cloud_path(self._ms_root, scan)
        if load_cloud and not cloud.is_file():
            raise FileNotFoundError(f"{sid}: cloud not found: {cloud}")
        cam = self._ms_camera() if load_cloud else None
        # Take the target before caching the current scan so a 1-slot cache
        # does not evict the cloud we are about to restore.
        cached = self._ms_cloud_cache_take(sid, cloud) if load_cloud else None
        if self._ms_current is not None:
            # Always commit live edits before clearing (including same-scan
            # Open that reloads the PLY).
            self._ms_commit_current()
            if self._ms_current != sid and load_cloud and len(self.full_points):
                self._ms_cloud_cache_put(self._ms_current)
        if hasattr(self, "_cancel_grid_worker"):
            self._cancel_grid_worker()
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
        if load_cloud:
            if cached is not None:
                self._ms_apply_cloud_slot(cached, cloud)
            else:
                # Defer pick-index build until first P — switching is for viewing
                # groups/markers most of the time.
                self._load_cloud(ensure_grid=False)
        else:
            if hasattr(self, "cloud_label"):
                self.cloud_label.setText(cloud.name + " (not loaded)")
                self.cloud_label.setToolTip(str(cloud))
            if hasattr(self, "_update_source_meta"):
                self._update_source_meta()
            if hasattr(self, "plotter"):
                try:
                    self.plotter.remove_actor("base", render=False)
                except Exception:
                    pass
        self._update_project_labels()
        if self._ms_apply_edit_state(sid):
            # Store entry wins, including intentional empty (unsaved clear-all).
            pass
        elif self._ms_load_docs(sid):
            self._load_all()
        else:
            if hasattr(self, "_refresh_tree"):
                self._refresh_tree()
            if hasattr(self, "_sync_action_states"):
                self._sync_action_states()
            self._ms_saved_fp = groups_fingerprint(self.groups)
            self._ms_store.put(sid, self.groups, disk_fp=self._ms_saved_fp)
        self._groups_synced_dir = d
        self._ms_set_camera(cam)
        # One marker/doc refresh after the tree is settled (avoid double disk walk).
        if hasattr(self, "_markers_refresh"):
            self._markers_refresh(reload_disk=False)
        self._ms_fill_scan_list()
        phase = "measure" if self._ms_is_measure() else "register"
        if load_cloud:
            self._status(
                f"{sid} ({phase}): {len(self.full_points):,} points, {len(self.groups)} groups"
            )
            # Build the pick index in the background when missing (RAM restore
            # may already include a grid).
            if (
                self.grid is None
                and len(self.full_points)
                and hasattr(self, "_schedule_grid_build")
            ):
                QTimer.singleShot(0, self._schedule_grid_build)
        else:
            self._status(
                f"{sid} ({phase}): {len(self.groups)} groups (index only; "
                f"Open to load {cloud.name})"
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
        suffix = ""
        if hasattr(self, "_ws_title_suffix"):
            suffix = self._ws_title_suffix()
        else:
            suffix = " [Measure]" if self._ms_is_measure() else " [Register]"
        return f"{self._ms_root.name} / {self._ms_current or '(no scan)'}{suffix}"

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
                n_feat = self._ms_marker_count(sid, docs=docs)
            else:
                docs = (
                    live_group_docs(self.groups)
                    if is_open
                    else self._ms_disk_docs(sid)
                )
                n_feat = self._ms_marker_count(sid, docs=docs)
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
        """Draw checked overlay clouds and always-on markers (stickers + cones)."""
        if not hasattr(self, "plotter"):
            return
        old = getattr(self, "_ms_overlay_actors", [])
        for name in old:
            self.plotter.remove_actor(name, render=False)
        self._ms_overlay_actors = []
        if self._ms_root is None:
            if render:
                self.plotter.render()
            return
        checked = getattr(self, "_ms_overlay_ids", set())
        cloud_sids = [
            s for s in self._ms_scan_ids()
            if s in checked and s != self._ms_current
        ]
        # Markers: open scan always, plus every checked overlay scan.
        marker_sids = [
            s for s in self._ms_scan_ids()
            if s == self._ms_current or s in checked
        ]
        v = self.settings.view
        names_on = not hasattr(self, "sc_names_cb") or self.sc_names_cb.isChecked()
        register = not self._ms_is_measure()
        unplaced = []

        for sid in cloud_sids:
            color = self._ms_scan_color(sid)
            M = self._ms_overlay_matrix(sid)
            if M is None and self.sc_reg_cb.isChecked():
                unplaced.append(sid)

            def place(xyz, M=M):
                return self._to_view_points(
                    xyz if M is None else xyz @ M[:3, :3].T + M[:3, 3]
                )

            name = f"ms_overlay_{sid}"
            self.plotter.add_points(
                place(self._ms_overlay_points(sid)),
                name=name, color=color, point_size=v.base_point_size,
                render_points_as_spheres=False, reset_camera=False, pickable=False,
            )
            self._ms_overlay_actors.append(name)

        if register:
            for sid in marker_sids:
                color = self._ms_scan_color(sid)
                M = self._ms_overlay_matrix(sid)
                if M is None and self.sc_reg_cb.isChecked() and sid != self._ms_current:
                    if sid not in unplaced:
                        unplaced.append(sid)

                def place(xyz, M=M):
                    return self._to_view_points(
                        xyz if M is None else xyz @ M[:3, :3].T + M[:3, 3]
                    )

                label_pts: list[np.ndarray] = []
                label_txt: list[str] = []

                pts, lines, centers, labels = _rings(self._ms_sticker_circles(sid))
                if pts is not None:
                    ring = pv.PolyData(place(pts))
                    ring.lines = lines
                    name = f"ms_overlay_cir_{sid}"
                    self.plotter.add_mesh(
                        ring, name=name, color=color, line_width=2.0,
                        reset_camera=False, pickable=False,
                    )
                    self._ms_overlay_actors.append(name)
                    for c, lab in zip(centers, labels):
                        label_pts.append(c)
                        label_txt.append(f"{sid}:{lab}")

                cones = self._ms_cone_observations(sid)
                if cones:
                    cxyz = np.asarray([o.xyz for o in cones], dtype=np.float64)
                    cross_pts, cross_lines = _cone_axes(cxyz)
                    if cross_pts is not None:
                        cross = pv.PolyData(place(cross_pts))
                        cross.lines = cross_lines
                        name = f"ms_overlay_cone_{sid}"
                        self.plotter.add_mesh(
                            cross, name=name, color=color, line_width=2.5,
                            reset_camera=False, pickable=False,
                        )
                        self._ms_overlay_actors.append(name)
                    name = f"ms_overlay_cone_pt_{sid}"
                    self.plotter.add_points(
                        place(cxyz),
                        name=name, color=color,
                        point_size=max(10.0, float(v.active_point_size) * 2.0),
                        render_points_as_spheres=True,
                        reset_camera=False, pickable=False,
                    )
                    self._ms_overlay_actors.append(name)
                    for o in cones:
                        label_pts.append(np.asarray(o.xyz, dtype=np.float64))
                        label_txt.append(f"{sid}:{o.marker}")

                if names_on and label_pts:
                    name = f"ms_overlay_lbl_{sid}"
                    self.plotter.add_point_labels(
                        place(np.vstack(label_pts)),
                        label_txt,
                        name=name,
                        # Black on light clouds; scan tint is for rings/points only.
                        font_size=11, text_color="black", show_points=False, shape=None,
                        always_visible=True, reset_camera=False,
                    )
                    self._ms_overlay_actors.append(name)

        if unplaced:
            self._status(f"not in the last registration (shown as exported): {', '.join(unplaced)}")
        if cloud_sids and not old and not len(self.full_points):
            self.plotter.reset_camera()
        if render:
            self.plotter.render()

    # ------------------------------------------------------------------
    # Markers dock
    # ------------------------------------------------------------------

    def _build_markers_dock(self) -> None:
        dock = QDockWidget("Markers", self)
        dock.setObjectName("dockMarkers")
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
        if self._ms_root is None:
            return
        if reload_disk or not getattr(self, "_mk_disk_docs", None):
            self._mk_disk_docs = {}
        for sid in self._ms_scan_ids():
            if sid == self._ms_current:
                self._mk_disk_docs.pop(sid, None)
            elif reload_disk or sid not in self._mk_disk_docs:
                self._ms_disk_docs(sid, refresh=reload_disk)
        if reload_disk or getattr(self, "_ms_marker_set", None) is None:
            self._ms_reload_marker_set()
        if not hasattr(self, "mk_table"):
            self._ms_fill_scan_list()
            if hasattr(self, "_ms_draw_overlays"):
                self._ms_draw_overlays(render=True)
            return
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
        if hasattr(self, "_ms_draw_overlays"):
            self._ms_draw_overlays(render=True)

    def _markers_export(self) -> None:
        if self._ms_root is None:
            raise ValueError("not a multi-scan project")
        if self._ms_dirty():
            box = QMessageBox(self)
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
            self._ms_save_all_scans()
        self._markers_refresh(reload_disk=True)
        rows, merged = self._markers_table()
        if not self._markers_confirm(merged):
            return
        path = write_stickers(self._ms_root, merged)
        self._ms_reload_marker_set()
        if hasattr(self, "_ms_draw_overlays"):
            self._ms_draw_overlays(render=True)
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
