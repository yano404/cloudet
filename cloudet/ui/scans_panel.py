"""Multi-scan projects: scan switcher (PROJECT card) and the Markers dock.

A project folder with ``scans.json``, or a new folder, is a multi-scan
project: clouds are added with Add scans (files or a folder; they are
referenced, not copied). Phase **Register** keeps groups in
``scans/<scan_id>/`` (markers / stickers); phase **Measure** in
``measure/<scan_id>/`` (detector faces). Display and pick caches always live
in ``scans/<id>/cache/``. Only one scan's cloud is in memory. Group edits of
every scan and phase live in :class:`~cloudet.project.model.ProjectModel`
(``self.model``); switching scans only changes which one is open. **Save All**
writes every dirty scan in the current phase (reading each cloud as needed).
Closing the project or changing phase asks when any scan is dirty.
The Markers and Registration docks are Register-only. Checked scans are drawn
with the open one, as exported or (Registered / Measure) placed by the last
registration.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pyvista as pv

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QFont, QIcon, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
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
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.core.se3 import transform_rows
from cloudet.core.plyio import read_ply_count, read_ply_xyz
from cloudet.mark.group_model import PHASES, DiskGroupRepository
from cloudet.mark.stickers import measure_scan_markers
from cloudet.data.cloud_memory_cache import CloudRamCache, cloud_cache_key
from cloudet.data.store import SourceInfo
from cloudet.data.markers import load_markers
from cloudet.data.layout import PHASE_MEASURE, PHASE_REGISTER, phase_dir, scan_dir
from cloudet.data.scan_projects import (
    add_scans,
    import_single_project,
    is_multiscan,
    is_new_project,
    ply_files_in,
    propose_scans,
    scan_display_xyz,
)
from cloudet.data.marker_checks import check_manual_markers
from cloudet.data.markers import manual_observations
from cloudet.mark.sticker_table import (
    marker_rows,
    sticker_table,
    export_markers,
    manual_changes,
)
from cloudet.data.schema import circle_from_json
from cloudet.data.scans import ScanSet, load_scans, resolve_cloud_path
from cloudet.data.markers import STICKER_CLASS
from cloudet.ui.errors import UserError, report_exception
from cloudet.ui.feature_panel import sigma_text
from cloudet.ui.long_message import LongMessage
from cloudet.ui.markers_dialog import ManualMarkersDialog
from cloudet.gui.common.widgets import UI_STYLE
from cloudet.gui.common.coordinates import to_view_points
from cloudet.ui.window_state import display_key, frame_key

# Stickers (circles of the scans) and the other classes of markers.json (cones,
# …) in one table. dot h: the silver dot above the local face (the marker
# point); print h: the black print above the ring (reads high; a quality
# value). res: the last adjustment's residual (stickers along the normal and
# in the face; |res| 3-D, the one for isotropic classes).
MARKER_COLUMNS = ("Class", "Scan", "Name", "Export as", "Scans", "Use", "x", "y", "z", "dot h µm", "dot n",
                  "print h µm", "σ µm", "mis %", "res n µm", "res t µm", "|res| µm", "Status", "Note")
ALL_CLASSES = "All"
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


class MultiScanPanel:
    """Multi-scan projects: scan switching, overlays and the Markers dock."""

    _ms_cloud_ram: Any = None
    _ms_marker_set: Any = None
    _ms_marker_error: str | None = None  # why markers.json could not be read (until it is read again)
    _ms_overlay_actors: tuple = ()
    _ms_overlay_ids: frozenset = frozenset()
    _scan_colours: dict = {}  # replaced, never changed in place (set_scan_colour)
    ms_transforms: MappingProxyType = MappingProxyType({})
    mk_table = None
    mk_class_combo = None
    ms_import_act = None
    ms_open_btn = None
    ms_register_btn = None
    sc_names_cb = None
    sc_reg_cb = None
    sc_tree = None

    def __init__(self, win):
        self.win = win  # the main window: shared state and services
        win.signals.listen(win.signals.registration_changed, self.ms_on_transforms_changed)
        win.signals.listen(win.signals.edit_state_changed, self._ms_on_edit_state_changed)

    # At most one decoded cloud besides the open scan (point-budget capped).
    _MS_CLOUD_CACHE_MAX = 1


    # ------------------------------------------------------------------
    # PROJECT card: scan row
    # ------------------------------------------------------------------

    def build_scan_row(self, lay) -> None:
        self.win.ms_row = QWidget()
        col = QVBoxLayout(self.win.ms_row)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(4)
        # Phase Mark/Register/Measure/Reduce lives in the top Workspace bar.
        # Keep hidden Register/Measure buttons so older harnesses that toggle
        # them still compile; they are not shown in the PROJECT card.
        phase_row = QHBoxLayout()
        phase_row.setContentsMargins(0, 0, 0, 0)
        self.ms_phase_group = QButtonGroup(self.win.ms_row)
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
            lambda btn: self.win.guard(lambda: self.ms_set_phase(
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
        self.sc_tree.itemChanged.connect(lambda item, c: self.win.guard(lambda: self._on_scan_item_changed(item)))
        self.sc_tree.itemDoubleClicked.connect(
            lambda item, c: self.win.guard(lambda: self.ms_choose(item.data(0, Qt.UserRole)))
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
        self.ms_open_btn.clicked.connect(lambda: self.win.guard(self._ms_open_selected))
        row.addWidget(self.ms_open_btn)
        self.sc_names_cb = QCheckBox("Names")
        self.sc_names_cb.setChecked(True)
        self.sc_names_cb.setToolTip(
            "Show marker names (stickers and cones) on the open scan and checked scans."
        )
        self.sc_names_cb.toggled.connect(lambda _=None: self.win.guard(self._ms_draw_overlays, busy=False))
        row.addWidget(self.sc_names_cb)
        self.sc_reg_cb = QCheckBox("Registered")
        self.sc_reg_cb.setToolTip(
            "Show the checked scans placed by the last registration (relative to the open scan), "
            "instead of in their exported coordinates."
        )
        self.sc_reg_cb.setEnabled(False)
        self.sc_reg_cb.toggled.connect(lambda _=None: self.win.guard(self._ms_draw_overlays, busy=False))
        row.addWidget(self.sc_reg_cb)
        row.addStretch(1)
        self.ms_add_btn = QPushButton("Add scans")
        self.ms_add_btn.setObjectName("secondaryBtn")
        self.ms_add_btn.setToolTip(
            "Add point clouds (PLY) as scans of this project. The files are referenced "
            "where they are, not copied."
        )
        menu = QMenu(self.ms_add_btn)
        menu.addAction("PLY files…", lambda: self.win.guard(self.ms_add_files))
        menu.addAction("All PLY files in a folder…", lambda: self.win.guard(self.ms_add_folder))
        self.ms_add_btn.setMenu(menu)
        row.addWidget(self.ms_add_btn)
        col.addLayout(row)
        lay.addWidget(self.win.ms_row)
        self.win.ms_row.hide()
        self._ms_sync_phase_ui()
        self._build_project_menu()

    def _ms_selected_sid(self) -> str | None:
        items = self.sc_tree.selectedItems() if self.sc_tree is not None else []
        return items[0].data(0, Qt.UserRole) if items else None

    def _ms_sync_open_btn(self) -> None:
        if self.ms_open_btn is not None:
            sid = self._ms_selected_sid()
            self.ms_open_btn.setEnabled(sid is not None and sid != self.win.open_scan)

    def _ms_open_selected(self) -> None:
        self.ms_choose(self._ms_selected_sid())

    def _build_project_menu(self) -> None:
        menu = self.win.menuBar().addMenu("Project")
        menu.addAction("Open or create project folder…", lambda: self.win.guard(self.win.groups_panel.browse_project, busy=False))
        menu.addSeparator()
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
            self.ms_import_act.setEnabled(not self.ms_is_measure() and bool(self.project_scan_ids()))

    def ms_setup(self, path: Path) -> None:
        """Open the project at ``path`` (a folder with scans.json, or a new one: every project is a
        multi-scan project; one scan is one that skips Mark and Register).

        Starts a fresh edit model for the project and opens a scan (index only).
        """
        self.win.reduction_panel.reduction_forget_sessions()
        self._ms_overlay_ids = set()
        self._scan_colours = {}
        self._ms_overlay_cache = {}
        self._ms_point_counts = {}
        self._ms_marker_set = None
        self._ms_marker_error = None
        self._ms_cloud_ram = CloudRamCache(
            max_entries=int(self._MS_CLOUD_CACHE_MAX),
            max_points=self._ms_cloud_cache_budget(),
        )
        detection = lambda: self.win.settings.detection  # noqa: E731
        old_single = not (is_multiscan(path) or is_new_project(path))  # an older single-scan project: not read
        self.win.old_single_project = old_single
        self.win.project_root = Path(path)
        self.win.scans = load_scans(path) or ScanSet()
        repo = DiskGroupRepository(
            root=self.win.project_root,
            points_for=self._ms_points_for,
            source_for=self._ms_source_for,
            detection_for=detection,
        )
        self.win._init_edit_state(repo)
        if self.win.ms_row is not None:
            # Workspace Browser replaces this list; keep it only for harnesses without a Browser dock.
            self.win.ms_row.setVisible(self.win.browser_dock is None)
        if self.ms_register_btn is not None:
            self.ms_register_btn.setChecked(True)
        self._ms_fill_scan_list()
        self._ms_sync_actions()
        self._ms_sync_phase_ui()
        for name in ("open_cloud_btn", "load_cloud_btn"):
            if hasattr(self, name):
                getattr(self, name).setEnabled(False)
        if self.win.source_card is not None:
            self.win.source_card.setVisible(False)
        self._ms_draw_overlays()
        n = len(self.project_scan_ids())
        if n:
            self._ms_open_first_scan(n)
        elif old_single:
            self.win.status("an older single-scan project: its groups are not read; add its cloud under "
                            "Add scans in Mark (Import copies its groups into a scan)")
        else:
            self.win.status("new project: add point clouds in Mark with Add scans (the top of its Browser)")
        self._markers_refresh(reload_disk=True)
        self.win.registration_panel.reload_registration()
        self.win.signals.notify(self.win.signals.project_changed)

    def _ms_open_first_scan(self, n: int) -> None:
        """Open the project's first fixed scan (else its first) with its cloud, so the scan shown
        as open is. Its cloud missing (a disk not mounted) or unreadable: its groups and markers
        only, and the status says why (Open loads the cloud later)."""
        fixed = [s.id for s in self.win.scans.enabled() if s.fixed]
        sid = fixed[0] if fixed else self.project_scan_ids()[0]
        scan = next(s for s in self.win.scans.scans if s.id == sid)
        cloud = resolve_cloud_path(self.win.project_root, scan)
        why = None
        if cloud.is_file():
            try:
                self._ms_switch(sid, load_cloud=True)
            except Exception as e:  # unreadable PLY: the project still opens
                why = f"could not read its cloud ({e})"
        else:
            why = f"its cloud is not found ({cloud})"
        if why is not None:
            self._ms_switch(sid, load_cloud=False)
            self.win.status(f"multi-scan project: {n} scans; {sid}: groups only, {why}")
            return
        self.win.status(f"multi-scan project: {n} scans; {sid} open "
                         f"({len(self.win.full_points):,} points)")

    def _ms_points_for(self, sid: str) -> np.ndarray:
        """Source cloud of ``sid`` for saving its groups (open scan, RAM cache, else the PLY)."""
        if sid == self.win.open_scan and len(self.win.full_points):
            return self.win.full_points
        cloud = resolve_cloud_path(self.win.project_root, self.win.scans.get(sid))
        slot = self._ms_cloud_ram.peek(sid, key=cloud_cache_key(cloud))
        if slot is not None:
            return slot["points"]
        # runs inside ProjectModel.save: show progress without running the event loop
        self.win.status_now(f"{sid}: reading {cloud.name} to save its groups ...")
        return read_ply_xyz(cloud)

    def _ms_source_for(self, sid: str) -> SourceInfo:
        cloud = resolve_cloud_path(self.win.project_root, self.win.scans.get(sid))
        return SourceInfo(
            path=str(cloud),
            n_points=int(read_ply_count(cloud)),
            size_bytes=cloud.stat().st_size if cloud.is_file() else None,
        )

    def project_scan_ids(self) -> list[str]:
        """Ids of the project's enabled scans, in scans.json order ([] outside a multi-scan project)."""
        return [s.id for s in self.win.scans.enabled()] if self.win.scans is not None else []

    def ms_is_measure(self) -> bool:
        return self.win.phase == PHASE_MEASURE

    def _ms_phase_dir(self, sid: str) -> Path:
        return phase_dir(self.win.project_root, sid, self.win.phase)

    def scan_cache_dir(self) -> Path:
        """Folder whose ``cache/`` display and pick indexes use (always Register's)."""
        if self.win.open_scan is not None:
            return scan_dir(self.win.project_root, self.win.open_scan)
        return self.win.project_dir

    def _ms_sticker_circles(self, sid: str) -> list:
        """Sticker / circular-feature rings for 3D markers (Register only)."""
        if self.ms_is_measure():
            return []
        return [c for g in self.win.model.summaries(sid, phase=PHASE_REGISTER) for c in g.entities("circle")]

    def _ms_reload_marker_set(self) -> None:
        """Read markers.json: the window's one read of it. A file that cannot be read (malformed,
        or an older version with stickers: ``cloudet migrate``) is said once and leaves the
        markers empty; the project still opens and the queries never raise."""
        self._ms_marker_set, self._ms_marker_error = None, None
        try:
            self._ms_marker_set = load_markers(self.win.project_root)
        except ValueError as e:
            self._ms_marker_error = str(e)
            self.win.status(f"error: markers.json cannot be read: {e}")

    def _ms_cone_observations(self, sid: str) -> list:
        """Cone (contact) marker observations for ``sid`` from markers.json."""
        if self.ms_is_measure():
            return []
        if self._mk_manual_pending is not None:  # entered, not exported yet: shown as the table shows them
            return [o for o in self._mk_manual_pending if o.scan == sid and o.kind == "cone"]
        if self._ms_marker_set is None and self._ms_marker_error is None:
            self._ms_reload_marker_set()
        ms = self._ms_marker_set
        if ms is None:
            return []
        return [o for o in ms.observations if o.scan == sid and o.kind == "cone"]

    def ms_marker_count(self, sid: str) -> int:
        """Register: stickers in groups + cones in markers.json. Measure: groups."""
        summaries = self.win.model.summaries(sid)
        if self.ms_is_measure():
            return len(summaries)
        n_stickers = sum(len(g.entities("circle")) for g in summaries)
        return n_stickers + len(self._ms_cone_observations(sid))

    def _ms_sync_phase_ui(self) -> None:
        measure = self.ms_is_measure()
        register = not measure
        self.win.workspace_panel.ws_apply_docks()  # dock visibility is the workspace's
        if self.win.project_card is not None and hasattr(self.win.project_card, "_section_toggle"):
            self.win.project_card._section_toggle.setText("PROJECT")
        if self.win.groups_title is not None:
            self.win.groups_title.setText("GROUPS")
        if self.sc_tree is not None:
            self.sc_tree.setHeaderLabels(
                ["Scan", "Points", "Groups" if measure else "Markers"]
            )
            self.sc_tree.setToolTip(
                "Check a scan to overlay it with the open one. "
                "Double-click or Open loads that scan's cloud."
            )
        if self.sc_names_cb is not None:
            # Marker name labels only apply while editing scans/<id>/.
            self.sc_names_cb.setVisible(register)
        if self.sc_reg_cb is not None:
            has_tf = bool(self.ms_transforms)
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
                self.sc_reg_cb.setEnabled(has_tf)
                if not has_tf:
                    self.sc_reg_cb.setChecked(False)
        if self.ms_import_act is not None:
            self.ms_import_act.setEnabled(register and bool(self.project_scan_ids()))
        self.win.workspace_panel.ws_fill_browser()
        self.win.groups_panel.update_project_labels()

    def ms_set_phase(self, phase: str) -> None:
        if phase == self.win.phase:
            if self.ms_register_btn is not None:
                (self.ms_measure_btn if self.ms_is_measure() else self.ms_register_btn).setChecked(True)
            return
        if not self._ms_confirm_leave(f"Save all dirty scans before switching to {phase}?"):
            if self.ms_register_btn is not None:
                (self.ms_measure_btn if self.ms_is_measure() else self.ms_register_btn).setChecked(True)
            return
        cur = self.win.open_scan
        had_cloud = len(self.win.full_points) > 0
        with self._markers_once():  # the model's notices and the open scan's refresh: one marker table
            # Each phase has its own groups for the same scan; the model keeps both.
            self.win.model.set_phase(phase)
            if self.ms_register_btn is not None:
                (self.ms_measure_btn if phase == PHASE_MEASURE else self.ms_register_btn).setChecked(True)
            self._ms_sync_phase_ui()
            if cur is not None:
                self._ms_switch(cur, load_cloud=had_cloud)
            else:
                self._ms_fill_scan_list()
                self._ms_draw_overlays()
        if phase == PHASE_MEASURE:
            if not self.ms_transforms and len(self.project_scan_ids()) == 1:
                self.win.status("Measure — one scan: it is the frame (no registration needed)")
            elif not self.ms_transforms:
                self.win.status(
                    "Measure — no registration yet; overlays stay as exported. "
                    "Align in Register first."
                )
            else:
                self.win.status(
                    "Measure — detector faces; checked scans stay aligned. "
                    "Markers dock is hidden."
                )
        else:
            self.win.status("Register — stickers & cones, then Align. Switch to Measure after Export.")

    def _ms_dirty_sids(self) -> list[str]:
        """Scan ids in the current phase with groups that differ from disk."""
        if self.win.model is None:
            return []
        return self.win.model.dirty_sids()

    def ms_dirty(self) -> bool:
        return bool(self._ms_dirty_sids())

    def _ms_ask_unsaved(self, action: str, dirty: list[str] | None = None) -> str:
        """'save' | 'discard' | 'cancel' when scans are dirty."""
        dirty = self._ms_dirty_sids() if dirty is None else dirty
        box = QMessageBox(self.win)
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
        """Drop the edits of every dirty scan in the phase (the open scan reloads)."""
        self.win.model.discard_all()

    def ms_save_all_scans(self, *, markers: bool = True) -> None:
        """Write every dirty scan in this phase (closed scans read their cloud to save); in Mark's phase, then
        the stickers of every scan gathered again into registration/markers.json (what Export markers… writes:
        layout design K6). ``markers=False``: the scans only (the export itself writes the markers after)."""
        saved = self.win.model.save_all()
        write = markers and self.win.phase == PHASE_REGISTER
        # something to save: a dirty scan, or (Mark) hand-entered markers entered but not written yet
        if not saved and not (write and self._mk_manual_pending is not None):
            self.win.status("nothing to save")
            return
        notes = [f"{sid} ({len(self.win.model.groups(sid))})" for sid in saved]
        head = f"saved scans: {', '.join(notes)}" if saved else "no scan to save"
        self.win.status(head)
        if write:
            try:
                self.win.status(f"{head}; " + self._markers_write())
            except (OSError, ValueError) as e:  # the scans are saved; the markers are not
                raise UserError(f"scans saved ({', '.join(saved) or 'none'}); registration/markers.json not written: "
                                f"{e}") from e

    def _markers_export_table(self):
        return self._markers_table()

    def _markers_write(self) -> str:
        """Gather every scan's saved stickers (with the hand-entered markers, as Export markers… does) and write
        markers.json without asking; what is not written stays in the Markers table with why. Returns what it
        says."""
        self._markers_refresh(reload_disk=True)
        rows, merged = self._markers_export_table()
        path = self._markers_export_checked(merged)
        manual_written = self._mk_manual_pending is not None
        self._mk_manual_pending = None  # written
        self._markers_refresh(reload_disk=True)
        n_manual = sum(1 for o in merged.markers.observations if o.kind != STICKER_CLASS)
        not_written = sum(1 for r in rows if r.selected and not r.used)
        text = (f"{path.name}: {sum(1 for r in rows if r.used)} sticker(s), {n_manual} hand-entered observation(s)"
                + (" (the ones entered, not exported before, written too)" if manual_written else ""))
        if not_written:
            text += f"; {not_written} circle(s) not written (Markers table, Status)"
        return text

    def _ms_confirm_leave(self, action: str) -> bool:
        """Ask when any scan in the phase is dirty (phase change)."""
        if not self.ms_dirty():
            return True
        ans = self._ms_ask_unsaved(action)
        if ans == "cancel":
            return False
        if ans == "save":
            self.ms_save_all_scans()
        else:
            self._ms_discard_dirty()
        return True

    def _ms_on_edit_state_changed(self, change) -> None:
        """Previews that show groups of all scans (marker counts, rings, table)."""
        if change.kinds - {"view"}:
            self._markers_refresh(clouds=False)

    def _ms_cloud_cache_budget(self) -> int:
        if self.win.settings is not None and getattr(self.win.settings, "view", None) is not None:
            return int(getattr(self.win.settings.view, "cloud_cache_max_points", 20_000_000))
        return 20_000_000

    def _ms_cloud_cache_put(self, sid: str | None) -> None:
        """Remember the open cloud so switching back skips the PLY read."""
        if sid is None or len(self.win.full_points) == 0:
            return
        path = str(
            self.win.cloud_path
            or self.win.cloud_edit_path
            or ""
        )
        key = cloud_cache_key(path)
        if key is None:
            return
        ram = self._ms_cloud_ram
        if ram is None:
            self._ms_cloud_ram = CloudRamCache(
                max_entries=int(self._MS_CLOUD_CACHE_MAX),
                max_points=self._ms_cloud_cache_budget(),
            )
            ram = self._ms_cloud_ram
        ram.max_entries = int(self._MS_CLOUD_CACHE_MAX)
        ram.max_points = self._ms_cloud_cache_budget()
        ram.put(
            sid,
            {
                "points": self.win.full_points,
                "display": self.win.base_display_xyz,
                "display_key": display_key(self.win.settings.view),
                "grid": self.win.grid,
                "path": path,
                "n_points": len(self.win.full_points),
            },
            key=key,
        )

    def _ms_cloud_cache_take(self, sid: str, cloud: Path | None = None) -> dict | None:
        ram = self._ms_cloud_ram
        if ram is None:
            return None
        key = cloud_cache_key(cloud) if cloud is not None else None
        return ram.take(sid, key=key)

    def _ms_apply_cloud_slot(self, slot: dict, cloud: Path) -> None:
        """Restore a cached cloud into the viewer (no PLY read)."""
        self.win._set_cloud(
            slot["points"],
            path=slot.get("path") or str(cloud),
            display=slot.get("display"),
            display_key=slot.get("display_key") if slot.get("display") is not None else None,
            grid=slot.get("grid"),
        )
        self.win._set_cloud_source(str(cloud))
        self.win.uv_panel.show_uv_for_selection()
        self.win.after_view_sync(self.win._update_source_meta)  # counts what is drawn
        self.win.sync_action_states()
        n = len(self.win.full_points)
        cached = " + index" if self.win.grid is not None else ""
        self.win.status(f"restored {n:,} points from memory{cached}")

    def ms_choose(self, sid: str | None) -> None:
        """Open scan ``sid`` and load its point cloud (other scans keep their edits)."""
        if sid is None:
            return
        # Same scan with no cloud yet: Open loads the PLY without re-asking.
        if sid == self.win.open_scan and len(self.win.full_points):
            return
        self._ms_switch(sid, load_cloud=True)

    def choose_browser_scan(self, sid: str) -> None:
        """Open the scan activated in the Browser."""
        self.ms_choose(sid)

    def scan_cloud_path(self, sid: str) -> Path:
        """Resolve the source point cloud of one project scan."""
        scan = next(scan for scan in self.win.scans.scans if scan.id == sid)
        return resolve_cloud_path(self.win.project_root, scan)

    def has_cached_cloud(self, sid: str, cloud: Path) -> bool:
        """Whether the requested cloud can be restored from RAM."""
        ram = self._ms_cloud_ram
        return ram is not None and ram.peek(sid, key=cloud_cache_key(cloud)) is not None

    def open_prepared_scan(self, sid: str, prepared) -> None:
        """Open a scan using the result of prepared cloud loading."""
        self._ms_switch(sid, prepared=prepared)

    def _ms_switch(self, sid: str, *, load_cloud: bool = True, prepared=None) -> None:
        """Make ``sid`` the open scan; optionally read its PLY.

        Edit state is the model's: opening a scan only changes which scan is
        shown. What happens here is resource handling (clouds, caches, the pick
        index) and per-scan view state. The 3D view is rendered once, at the end.
        """
        with self.win._rendering_held(), self.win._view_batch():  # the old scan stays shown until then
            if prepared is None:
                self._ms_switch_now(sid, load_cloud=load_cloud)
            else:
                self._ms_switch_now(sid, load_cloud=load_cloud, prepared=prepared)

    def _ms_switch_now(self, sid: str, *, load_cloud: bool, prepared=None) -> None:
        cloud = self.scan_cloud_path(sid)
        if load_cloud and not cloud.is_file():
            raise FileNotFoundError(f"{sid}: cloud not found: {cloud}")
        prev = self.win.open_scan
        keep_cloud = load_cloud and sid == prev and len(self.win.full_points) > 0
        cam = self._ms_camera() if load_cloud else None
        cached = None
        if load_cloud and not keep_cloud:
            # Take the target before caching the current scan so a 1-slot cache
            # does not evict the cloud we are about to restore.
            cached = self._ms_cloud_cache_take(sid, cloud)
            if prev is not None and prev != sid and len(self.win.full_points):
                self._ms_cloud_cache_put(prev)
        if not keep_cloud:
            self.win.groups_panel.cancel_grid_build()
            self.win._set_cloud(None)
        self.win.groups_panel.reset_scan_view()
        d = self._ms_phase_dir(sid)
        d.mkdir(parents=True, exist_ok=True)
        scan_dir(self.win.project_root, sid).mkdir(parents=True, exist_ok=True)  # shared cache parent
        self.win._set_work_dir(d)
        self.win._set_cloud_source(str(cloud))
        self.win.model.open_scan(sid)
        if keep_cloud:
            pass  # the same cloud: the groups follow the model's notification
        elif load_cloud:
            if cached is not None:
                self._ms_apply_cloud_slot(cached, cloud)
            elif prepared is None:
                # Defer pick-index build until first P — switching is for viewing
                # groups/markers most of the time.
                self.win.groups_panel.load_cloud(ensure_grid=False)
            else:
                self.win.groups_panel.load_cloud(ensure_grid=False, prepared=prepared)
        else:
            self.win._set_cloud_source(str(cloud), note=" (not loaded)")
            self.win._update_source_meta()  # the base goes with the cloud (the batch's sync)
        self.win.after_view_sync(self.win.groups_panel.update_project_labels)  # counts what is drawn
        self.win.reduction_panel.enter_project()  # one reduction for the project (Measure), whichever scan is open
        self.win.after_view_sync(lambda: self._ms_set_camera(cam))  # after load_cloud's reset
        self._markers_refresh(reload_disk=False)
        phase = "measure" if self.ms_is_measure() else "register"
        if load_cloud:
            self.win.status(
                f"{sid} ({phase}): {len(self.win.full_points):,} points, {len(self.win.groups)} groups"
            )
            # Build the pick index in the background when missing (RAM restore
            # may already include a grid).
            if (
                self.win.grid is None
                and len(self.win.full_points)
            ):
                self.win.after_view_sync(self.win.groups_panel.schedule_grid_build)
        else:
            self.win.status(
                f"{sid} ({phase}): {len(self.win.groups)} groups (index only; "
                f"Open to load {cloud.name})"
            )
        self.win.signals.notify(self.win.signals.open_scan_changed)

    def _ms_camera(self):
        if self.win.view_frame is not None or not len(self.win.full_points):
            return None
        try:
            return self.win.plotter.camera_position
        except Exception:
            return None

    def _ms_set_camera(self, cam) -> None:
        if cam is None:
            return
        try:
            self.win.plotter.camera_position = cam
            self.win.plotter.render()
        except Exception:
            pass

    def _ms_import(self) -> None:
        if self.ms_is_measure():
            raise UserError("import into Register phase only (switch Phase → Register)")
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
        self._ms_fill_scan_list()
        self._markers_refresh(reload_disk=True)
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
        self._ms_fill_scan_list()
        self._ms_sync_actions()
        self.win.registration_panel.reload_registration()
        self._markers_refresh(reload_disk=True)
        ids = [s.id for s in proposed]
        self.win.status(f"added {len(ids)} scans: {', '.join(ids)}")
        if self.win.open_scan is None:
            self._ms_switch(ids[0])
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

    def _ms_open_cloud(self, cloud: str | Path) -> None:
        """Startup ``--cloud``: open its scan, adding it if new. Not in an older single-scan project's
        folder: that would make it a multi-scan project unasked (Add scans asks)."""
        if self.win.old_single_project:
            self.win.status(f"{Path(cloud).name} not added: this folder is an older single-scan project (its groups "
                            "are not read); open another folder, or add the cloud with Add scans in Mark")
            return
        target = Path(cloud).expanduser().resolve()
        sid = next(
            (s.id for s in self.win.scans if resolve_cloud_path(self.win.project_root, s).resolve() == target), None
        )
        if sid is None:
            (sid,) = self._ms_add([target], confirm=False)
        if sid != self.win.open_scan:
            self._ms_switch(sid)

    def ms_project_label(self) -> str | None:
        return f"{self.win.project_root.name} / {self.win.open_scan or '(no scan)'}{self.win.workspace_panel.title_suffix()}"

    def confirm_close(self) -> bool:
        """Ask about unsaved groups / reduction steps before the window closes; False = keep it open."""
        if not self.confirm_drop_faces("Save them before closing?"):
            return False
        if not self.confirm_drop_reduction("Save the reduction steps before closing?"):
            return False
        if not self.confirm_drop_markers("Export them before closing?"):
            return False
        unsaved = self.win._unsaved_scans()
        if unsaved:
            ans = self._ms_ask_unsaved("Save before closing?", unsaved)
            if ans == "cancel":
                return False
            if ans == "save":
                try:
                    for ph in PHASES:
                        self.win.model.save_all(phase=ph)
                except Exception as e:
                    report_exception(e, "saving before closing")  # OSError: shown only
                    QMessageBox.warning(self.win, "Save failed", f"Nothing was closed: {e}")
                    return False
        return True

    # ------------------------------------------------------------------
    # Scan list (PROJECT card): open a scan, other scans as view-only overlays
    # ------------------------------------------------------------------

    def confirm_drop_faces(self, action: str) -> bool:
        """Ask before Measure's unsaved faces (picked, deleted, renamed) are lost; False = cancel (D87)."""
        unsaved = self.win.faces_panel.unsaved()
        if not unsaved:
            return True
        box = QMessageBox(self.win)
        box.setWindowTitle("Unsaved faces")
        box.setText(f"Faces not saved: {', '.join(unsaved[:8])}\n\n{action}")
        box.setStandardButtons(QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        box.setDefaultButton(QMessageBox.Save)
        ans = box.exec()
        if ans == QMessageBox.Save:
            try:
                self.win.faces_panel.save_pending()
            except Exception as e:
                report_exception(e, "saving faces")  # OSError: shown only
                QMessageBox.warning(self.win, "Save failed", f"Nothing was closed: {e}")
                return False
        return ans in (QMessageBox.Save, QMessageBox.Discard)

    def confirm_drop_reduction(self, action: str) -> bool:
        """Ask before unsaved reduction steps (of any scan) are lost; False = cancel."""
        unsaved = self.win.reduction_panel.reduction_unsaved()
        if not unsaved:
            return True
        box = QMessageBox(self.win)
        box.setWindowTitle("Unsaved reduction steps")
        listed = ", ".join(str(key[1]) for key, _s, _f in unsaved[:8])
        box.setText(f"Reduction steps not in recipe.json: {listed}\n\n{action}")
        box.setStandardButtons(QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        box.setDefaultButton(QMessageBox.Save)
        ans = box.exec()
        if ans == QMessageBox.Save:
            try:
                self.win.reduction_panel.reduction_save_unsaved()
            except Exception as e:
                report_exception(e, "saving reduction steps")  # OSError: shown only
                QMessageBox.warning(self.win, "Save failed", f"Nothing was closed: {e}")
                return False
        return ans in (QMessageBox.Save, QMessageBox.Discard)

    def set_overlay(self, sid: str, shown: bool) -> None:
        """Show or hide another scan's cloud over the open one (the scan list's checkbox)."""
        if sid == self.win.open_scan:
            return
        if shown:
            self._ms_overlay_ids.add(sid)
        else:
            self._ms_overlay_ids.discard(sid)
        self._ms_fill_scan_list()
        self.win.view_inputs_changed()

    def overlay_shown(self, sid: str) -> bool:
        return sid in self._ms_overlay_ids

    def set_scan_colour(self, sid: str, colour: str | None) -> None:
        """The colour a scan's overlay is drawn with (None: its own)."""
        colours = {k: v for k, v in self._scan_colours.items() if k != sid}
        if colour is not None:
            colours[sid] = str(colour)
        self._scan_colours = colours
        self.win.view_inputs_changed()

    def display_points(self, sid: str) -> np.ndarray:
        """A scan's display points (exported frame; decimated, capped as overlays are); none when its cloud is
        not found (moved, or a project of results only)."""
        try:
            return self._ms_overlay_points(sid)
        except FileNotFoundError:
            return np.zeros((0, 3))

    def preload_overlay(self, sid: str) -> None:
        """Read (or decimate once) a scan's display points off the UI thread, before it is shown."""
        v = self.win.settings.view
        cap = int(v.overlay_max_points)
        key = (sid, float(v.display_voxel_size_mm), int(v.display_max_points), str(v.display_downsample_backend), cap)
        if key in self._ms_overlay_cache:
            return
        root, scan = self.win.project_root, self.win.scans.get(sid)

        def read():
            xyz = scan_display_xyz(root, scan, voxel_size=key[1], max_points=key[2], backend=key[3])
            if len(xyz) > cap:
                keep = np.sort(np.random.default_rng(0).choice(len(xyz), size=cap, replace=False))
                xyz = xyz[keep]
            return xyz

        self.win.status(f"{sid}: reading its display points ...")
        try:
            self._ms_overlay_cache[key] = self.win.compute_with_pump(read)
        except FileNotFoundError as e:  # its cloud is not there (moved, or a project of results only): not drawn
            self._ms_overlay_cache[key] = np.zeros((0, 3))
            self.win.status(f"{sid}: its cloud is not found ({Path(e.filename or '').name or e}); not drawn")

    def ms_scan_color(self, sid: str) -> str:
        if sid in self._scan_colours:
            return self._scan_colours[sid]
        if sid == self.win.open_scan:
            return OPEN_SCAN_COLOR
        ids = self.project_scan_ids()
        return OVERLAY_COLORS[ids.index(sid) % len(OVERLAY_COLORS)] if sid in ids else "#888888"

    def _ms_scan_points(self, scan) -> int | None:
        """``n_points`` from scans.json, else from the PLY header (remembered)."""
        if scan.n_points is not None:
            return scan.n_points
        counts = self.win.__dict__.setdefault("_ms_point_counts", {})
        if scan.id not in counts:
            try:
                counts[scan.id] = read_ply_count(resolve_cloud_path(self.win.project_root, scan))
            except (OSError, ValueError, KeyError):
                counts[scan.id] = None
        return counts[scan.id]

    def _ms_fill_scan_list(self) -> None:
        if self.sc_tree is None:
            return
        t = self.sc_tree
        selected = self._ms_selected_sid()
        t.blockSignals(True)
        t.clear()
        shown = self._ms_overlay_ids
        sids = self.project_scan_ids()
        left_out = set((self.win.registration_doc or {}).get("excluded_scans") or [])
        if not sids:
            item = QTreeWidgetItem(["No scans yet: Add scans (Mark) →", "", ""])
            item.setFlags(Qt.NoItemFlags)
            t.addTopLevelItem(item)
        for sid in sids:
            scan = self.win.scans.get(sid)
            is_open = sid == self.win.open_scan
            n_feat = self.ms_marker_count(sid)
            n_pts = self._ms_scan_points(scan)
            item = QTreeWidgetItem([
                f"{sid}  (open)" if is_open else sid,
                f"{n_pts:,}" if n_pts is not None else "?",
                str(n_feat),
            ])
            item.setData(0, Qt.UserRole, sid)
            pix = QPixmap(12, 12)
            pix.fill(QColor(self.ms_scan_color(sid)))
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
            if sid in left_out:
                item.setText(0, item.text(0) + "  (no position)")
                item.setForeground(0, QColor("#b45309"))
                item.setToolTip(0, "The last adjustment left this scan out: the observations it used do not "
                                   "determine its position (Registration dock).")
            t.addTopLevelItem(item)
            if sid == selected:
                item.setSelected(True)
        t.blockSignals(False)
        self._ms_sync_open_btn()

    def _on_scan_item_changed(self, item) -> None:
        sid = item.data(0, Qt.UserRole)
        if sid is None or sid == self.win.open_scan:
            return
        if item.checkState(0) == Qt.Checked:
            self._ms_overlay_ids.add(sid)
        else:
            self._ms_overlay_ids.discard(sid)
            for key in [k for k in self._ms_overlay_cache if k[0] == sid]:
                del self._ms_overlay_cache[key]
        self._ms_draw_overlays()

    def ms_on_transforms_changed(self) -> None:
        """Take the transforms of the last saved registration (Registration dock)."""
        doc = self.win.registration_doc
        self.ms_transforms = (
            {sid: np.asarray(T, dtype=np.float64) for sid, T in doc["transforms"].items()} if doc else {}
        )
        self._ms_sync_phase_ui()
        self._ms_fill_scan_list()  # scans the adjustment left out are marked
        self._ms_draw_overlays()
        self._markers_fill()  # the residual columns
        self.win.review_panel.on_registration_changed()

    def _ms_overlay_matrix(self, sid: str) -> np.ndarray | None:
        """Exported coordinates of ``sid`` → the open scan's, from the registration (None: as exported)."""
        if not (self.sc_reg_cb is not None and self.sc_reg_cb.isChecked()):
            return None
        tf = self.ms_transforms
        if sid not in tf:
            return None
        if self.win.open_scan is None:
            return tf[sid]
        if self.win.open_scan not in tf:
            return None
        return np.linalg.inv(tf[self.win.open_scan]) @ tf[sid]

    def _ms_overlay_points(self, sid: str) -> np.ndarray:
        """Display points of another scan, capped at ``view.overlay_max_points``."""
        v = self.win.settings.view
        cap = int(getattr(v, "overlay_max_points", v.display_max_points))
        key = (sid, float(v.display_voxel_size_mm), int(v.display_max_points), str(v.display_downsample_backend), cap)
        if key not in self._ms_overlay_cache:

            def note(n):
                self.win.status(f"{sid}: decimating {n:,} points for display (once; cached in the scan's folder) ...")
                self.win.pump()

            xyz = scan_display_xyz(
                self.win.project_root, self.win.scans.get(sid),
                voxel_size=key[1], max_points=key[2], backend=key[3], on_decimate=note,
            )
            if len(xyz) > cap:  # the scan's own display cache stays full; thin the copy shown here
                keep = np.sort(np.random.default_rng(0).choice(len(xyz), size=cap, replace=False))
                xyz = xyz[keep]
            self._ms_overlay_cache[key] = xyz
        return self._ms_overlay_cache[key]

    def apply_overlay_point_sizes(self) -> None:
        """Give the drawn overlay clouds and cone points the current point sizes (no point re-upload):
        clouds the open cloud's size, cone points twice the active group's (at least 10 px)."""
        v = self.win.settings.view
        actors = getattr(self.win.plotter, "actors", None) or {}
        clouds = {f"ms_overlay_{sid}" for sid in self.project_scan_ids()}
        for name in self._ms_overlay_actors:
            actor = actors.get(name)
            if actor is None:
                continue
            if name in clouds:
                actor.GetProperty().SetPointSize(float(v.base_point_size))
            elif name.startswith("ms_overlay_cone_pt_"):
                actor.GetProperty().SetPointSize(max(10.0, float(v.active_point_size) * 2.0))

    _ms_overlay_drawn: tuple | None = None  # (inputs, point sizes) the overlay clouds were drawn with

    def _ms_overlay_inputs(self) -> tuple:
        """What the overlay clouds (and their markers' placement) are drawn from (besides point sizes)."""
        v = self.win.settings.view
        reg = self.sc_reg_cb is not None and self.sc_reg_cb.isChecked()
        return (tuple(self.project_scan_ids()), self.win.open_scan,
                self.win.phase, frozenset(self._ms_overlay_ids), tuple(sorted(self._scan_colours.items())), reg,
                int(v.overlay_max_points),
                display_key(v), frame_key(self.win.view_frame), self.win.registration_doc)

    def _ms_overlay_sizes(self) -> tuple:
        v = self.win.settings.view
        return (float(v.base_point_size), float(v.active_point_size))

    def sync_overlays(self) -> None:
        """Make the overlay clouds match their inputs (a listener of win.view_inputs_changed): redrawn
        when the inputs changed, point sizes only when only they did. Their markers are redrawn here
        with them, and on their own triggers (edits, markers.json) by this panel."""
        if self.win.plotter is None:
            return
        inputs, sizes = self._ms_overlay_inputs(), self._ms_overlay_sizes()
        old = self._ms_overlay_drawn
        if old is not None and old[0][:-1] == inputs[:-1] and old[0][-1] is inputs[-1]:
            if old[1] != sizes:
                self.apply_overlay_point_sizes()
                self._ms_overlay_drawn = (inputs, sizes)
            return
        self._ms_draw_overlays(render=False)

    def _ms_draw_overlays(self, *, render: bool = True, clouds: bool = True) -> None:
        """Draw checked overlay clouds and always-on markers (stickers + cones).

        ``clouds=False`` redraws the markers only and keeps the overlay clouds (whose drawn inputs
        stay as recorded: :meth:`sync_overlays` redraws them when those change).
        """
        self._ms_draw_overlays_now(render=render, clouds=clouds)
        if clouds:
            self._ms_overlay_drawn = (self._ms_overlay_inputs(), self._ms_overlay_sizes())

    def _ms_draw_overlays_now(self, *, render: bool = True, clouds: bool = True) -> None:
        """Draw checked overlay clouds and always-on markers (stickers + cones).

        ``clouds=False`` redraws the markers only and keeps the overlay clouds.
        """
        if self.win.plotter is None:
            return
        old = self._ms_overlay_actors
        cloud_names = {f"ms_overlay_{sid}" for sid in self.project_scan_ids()}
        kept = [] if clouds else [n for n in old if n in cloud_names]
        for name in old:
            if name not in kept:
                self.win.plotter.remove_actor(name, render=False)
        self._ms_overlay_actors = list(kept)
        checked = self._ms_overlay_ids
        cloud_sids = [
            s for s in self.project_scan_ids()
            if s in checked and s != self.win.open_scan
        ]
        # Markers: open scan always, plus every checked overlay scan.
        marker_sids = [
            s for s in self.project_scan_ids()
            if s == self.win.open_scan or s in checked
        ]
        v = self.win.settings.view
        names_on = self.sc_names_cb is None or self.sc_names_cb.isChecked()
        register = not self.ms_is_measure()
        unplaced = []

        for sid in cloud_sids:
            color = self.ms_scan_color(sid)
            M = self._ms_overlay_matrix(sid)
            if M is None and self.sc_reg_cb.isChecked():
                unplaced.append(sid)
            if not clouds:
                continue

            def place(xyz, M=M):
                return to_view_points(self.win.view_frame, 
                    xyz if M is None else transform_rows(M, xyz)
                )

            name = f"ms_overlay_{sid}"
            self.win.plotter.add_points(
                place(self._ms_overlay_points(sid)),
                name=name, color=color, point_size=v.base_point_size,
                render_points_as_spheres=False, reset_camera=False, pickable=False,
            )
            self._ms_overlay_actors.append(name)

        if register:
            for sid in marker_sids:
                M = self._ms_overlay_matrix(sid)
                if M is None and self.sc_reg_cb.isChecked() and sid != self.win.open_scan and sid not in unplaced:
                    unplaced.append(sid)
                self._ms_draw_scan_markers(sid, M, names_on=names_on)

        if unplaced:
            self.win.status(f"not in the last registration (shown as exported): {', '.join(unplaced)}")
        if cloud_sids and not old and not len(self.win.full_points):
            self.win.plotter.reset_camera()
        if render:
            self.win.plotter.render()

    def _ms_draw_scan_markers(self, sid: str, M, *, names_on: bool) -> None:
        """Scan ``sid``'s sticker rings, cone crosses and points, and their names, in its colour
        (``M``: the scan's registration, None: shown as exported)."""
        color = self.ms_scan_color(sid)
        v = self.win.settings.view

        def place(xyz):
            return to_view_points(self.win.view_frame, xyz if M is None else transform_rows(M, xyz))

        def add(kind, mesh, **kw):
            name = f"ms_overlay_{kind}_{sid}"
            if kind == "cone_pt":
                self.win.plotter.add_points(mesh, name=name, reset_camera=False, pickable=False, **kw)
            else:
                self.win.plotter.add_mesh(mesh, name=name, reset_camera=False, pickable=False, **kw)
            self._ms_overlay_actors.append(name)

        label_pts: list[np.ndarray] = []
        label_txt: list[str] = []
        pts, lines, centers, labels = _rings(self._ms_sticker_circles(sid))
        if pts is not None:
            ring = pv.PolyData(place(pts))
            ring.lines = lines
            add("cir", ring, color=color, line_width=2.0)
            label_pts += list(centers)
            label_txt += [f"{sid}:{lab}" for lab in labels]
        cones = self._ms_cone_observations(sid)
        if cones:
            cxyz = np.asarray([o.xyz for o in cones], dtype=np.float64)
            cross_pts, cross_lines = _cone_axes(cxyz)
            if cross_pts is not None:
                cross = pv.PolyData(place(cross_pts))
                cross.lines = cross_lines
                add("cone", cross, color=color, line_width=2.5)
            add("cone_pt", place(cxyz), color=color, point_size=max(10.0, float(v.active_point_size) * 2.0),
                render_points_as_spheres=True)
            label_pts += [np.asarray(o.xyz, dtype=np.float64) for o in cones]
            label_txt += [f"{sid}:{o.marker}" for o in cones]
        if names_on and label_pts:
            name = f"ms_overlay_lbl_{sid}"
            self.win.plotter.add_point_labels(  # black on light clouds; the scan's tint is for rings and points
                place(np.vstack(label_pts)), label_txt, name=name, font_size=11, text_color="black",
                show_points=False, shape=None, always_visible=True, reset_camera=False)
            self._ms_overlay_actors.append(name)

    # ------------------------------------------------------------------
    # Markers dock
    # ------------------------------------------------------------------

    def _build_markers_dock(self) -> None:
        dock = QDockWidget("Markers", self.win)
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
        self.mk_warn_btn = QPushButton("Warnings…")
        self.mk_warn_btn.setObjectName("secondaryBtn")
        self.mk_warn_btn.setEnabled(False)
        self.mk_warn_btn.setToolTip("The export's warnings (stickers fitted twice, names that disagree, circles not "
                                    "exported or exported with warnings). Each row's Status has its own.")
        self.mk_warn_btn.clicked.connect(lambda: self.win.guard(self._markers_show_warnings, busy=False))
        summary_row = QHBoxLayout()
        summary_row.addWidget(self.mk_summary, stretch=1)
        summary_row.addWidget(self.mk_warn_btn)
        lay.addLayout(summary_row)
        lay.addLayout(self._markers_build_filter_row())
        self.mk_table = QTableWidget(0, len(MARKER_COLUMNS))
        self.mk_table.setHorizontalHeaderLabels(list(MARKER_COLUMNS))
        self.mk_table.verticalHeader().setVisible(False)
        self.mk_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.mk_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.mk_table.setSortingEnabled(True)
        self.mk_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.mk_table.setToolTip("Double-click: a sticker opens its scan and circle; "
                                 "another class opens Enter markers… at that row.")
        self.mk_table.cellDoubleClicked.connect(
            lambda r, _c: self.win.guard(lambda: self._markers_open_row(r)))
        lay.addWidget(self.mk_table, stretch=1)
        lay.addLayout(self._markers_build_buttons())

        dock.setWidget(w)
        dock.setMinimumWidth(340)
        self.win.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.win.markers_dock = dock
        if self.win.uv_dock is not None:
            self.win.tabifyDockWidget(self.win.uv_dock, dock)
        dock.setVisible(False)

    def _markers_build_filter_row(self) -> QHBoxLayout:
        """Φ, σ, include warned (what is exported) and Class (what is shown)."""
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
        row.addWidget(QLabel("Class"))
        self.mk_class_combo = QComboBox()
        self.mk_class_combo.addItem(ALL_CLASSES)
        self.mk_class_combo.setToolTip("Show the markers of one class (sticker, cone, …) or all.")
        self.mk_class_combo.currentIndexChanged.connect(
            lambda _=None: self.win.guard(self._markers_fill, busy=False))
        row.addWidget(self.mk_class_combo)
        for wdg in (self.mk_diam_spin, self.mk_sigma_spin):
            wdg.valueChanged.connect(lambda _=None: self.win.guard(lambda: self._markers_refresh(), busy=False))
        self.mk_warned_cb.toggled.connect(lambda _=None: self.win.guard(lambda: self._markers_refresh(), busy=False))
        return row

    def _markers_build_buttons(self) -> QHBoxLayout:
        """Refresh, Enter markers…, Measure marker points, Export markers…"""
        btns = QHBoxLayout()
        refresh = QPushButton("Refresh")
        refresh.setObjectName("secondaryBtn")
        refresh.clicked.connect(lambda: self.win.guard(lambda: self._markers_refresh(reload_disk=True), busy=False))
        btns.addWidget(refresh)
        self.mk_manual_btn = QPushButton("Enter markers…")
        self.mk_manual_btn.setObjectName("secondaryBtn")
        self.mk_manual_btn.setToolTip(
            "Type, paste or read (CSV) marker observations measured outside the point clouds, "
            "e.g. contact-probe cones, in each scan's frame. Saved to registration/markers.json "
            "(stickers are kept; previous file → .bak)."
        )
        self.mk_manual_btn.clicked.connect(lambda: self.win.guard(self._markers_edit_manual, busy=False))
        btns.addWidget(self.mk_manual_btn)
        self.mk_measure_btn = QPushButton("Measure marker points")
        self.mk_measure_btn.setObjectName("secondaryBtn")
        self.mk_measure_btn.setToolTip(
            "Open scan: measure every sticker's marker point from the scan's points: the local face "
            "around it (ring 1.3–2.1 R) and the height of its silver dot above it (within 3 mm). "
            "Circles made before that have none and are not exported. Save the scan to keep it."
        )
        self.mk_measure_btn.clicked.connect(lambda: self.win.guard(self._markers_measure_points))
        btns.addWidget(self.mk_measure_btn)
        self.mk_export_btn = QPushButton("Export markers…")
        self.mk_export_btn.setObjectName("primaryBtn")
        self.mk_export_btn.setToolTip(
            "Write the markers to registration/markers.json: the exported circles of all scans as "
            "stickers, and the hand-entered markers (Enter markers…) as they are in the table "
            "(previous file → .bak). Saving the scans (Ctrl+S) writes the same, without asking; this button "
            "asks first and lists what is not written."
        )
        self.mk_export_btn.clicked.connect(lambda: self.win.guard(self._markers_export))
        btns.addWidget(self.mk_export_btn)
        return btns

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
            manual=self._mk_manual_pending,
            unreadable={sid: self.win.model.unreadable(sid, phase=PHASE_REGISTER) for sid in sids},
        )

    _markers_held: int = 0
    _markers_asked: tuple | None = None  # (reload_disk, clouds) asked while held

    @contextmanager
    def _markers_once(self):
        """The marker refreshes asked inside are made once, at the end (what any of them asked: re-read,
        clouds): a phase change notifies the model's phase and open scan and opens the scan again, each of
        which refreshed the table (switch_timing.md)."""
        self._markers_held += 1
        try:
            yield
        finally:
            self._markers_held -= 1
            if not self._markers_held and self._markers_asked is not None:
                (reload_disk, clouds), self._markers_asked = self._markers_asked, None
                self._markers_refresh(reload_disk=reload_disk, clouds=clouds)

    def build_markers_dock(self):
        self._build_markers_dock()

    def refresh_marker_rows(self, *, reload_disk=False, clouds=True):
        self._markers_refresh(reload_disk=reload_disk, clouds=clouds)

    @property
    def marker_rows(self):
        return self._mk_rows[0] if self._mk_rows is not None else ()

    def discard_pending_marker_edits(self):
        self._mk_manual_pending = self._mk_manual_based_on = None
        self._ms_discard_dirty()
        self.refresh_marker_rows(reload_disk=True, clouds=False)

    def _markers_refresh(self, *, reload_disk: bool = False, clouds: bool = True) -> None:
        """Marker table, scan list and marker overlays (``reload_disk``: re-read markers.json).

        ``clouds=False`` keeps the overlay clouds and redraws only the markers.
        """
        if self._markers_held:
            r, c = self._markers_asked or (False, False)
            self._markers_asked = (r or reload_disk, c or clouds)
            return
        if reload_disk or (self._ms_marker_set is None and self._ms_marker_error is None):
            self._ms_reload_marker_set()
        if self._ms_marker_error is not None:  # nothing to build the table from: say why
            self._mk_rows, self._mk_warnings = None, []
            if self.mk_table is not None:
                self.mk_table.setRowCount(0)
                self.mk_summary.setText(f"markers.json cannot be read: {self._ms_marker_error}")
                self.mk_warn_btn.setText("Warnings…")
                self.mk_warn_btn.setEnabled(False)
            self._ms_fill_scan_list()
            self._ms_draw_overlays(render=True, clouds=clouds)
            return
        if self.mk_table is None:
            self._ms_fill_scan_list()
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
        if self._mk_manual_pending is not None:
            parts.append("hand-entered markers not exported yet")
        n_warn = len(merged.warnings) + len(merged.notes)
        if n_warn:
            parts.append(f"{n_warn} warning(s)")
        self.mk_summary.setText("; ".join(parts) + ".")
        self._mk_warnings = list(merged.warnings) + list(merged.notes)
        self.mk_warn_btn.setText(f"Warnings ({n_warn})…" if n_warn else "Warnings…")
        self.mk_warn_btn.setEnabled(bool(n_warn))
        self._ms_fill_scan_list()
        self._ms_draw_overlays(render=True, clouds=clouds)

    _mk_rows: tuple | None = None  # (sticker rows, merge) of the last refresh
    _mk_warnings: list = []
    mk_warn_btn = None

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
        """Fill the table from the last refresh's rows, the last adjustment's
        residuals and the class filter. A table to look at: nothing is edited."""
        if self.mk_table is None or self._mk_rows is None:
            return
        rows = marker_rows(*self._mk_rows, self.win.registration_doc)
        combo = self.mk_class_combo
        want = combo.currentText() or ALL_CLASSES
        kinds = [ALL_CLASSES] + sorted({r.kind for r in rows})
        if [combo.itemText(i) for i in range(combo.count())] != kinds:
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(kinds)
            combo.setCurrentText(want if want in kinds else ALL_CLASSES)
            combo.blockSignals(False)
        show = combo.currentText()
        rows = [r for r in rows if show == ALL_CLASSES or r.kind == show]
        t = self.mk_table
        # Columns fit their contents, but measuring every row after every
        # setItem made a refill quadratic (seconds for ~100 markers): measure
        # once, after the fill.
        header = t.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Interactive)
        t.setUpdatesEnabled(False)
        try:
            t.setSortingEnabled(False)
            t.setRowCount(len(rows))

            def num(v, fmt):
                return "" if v is None else fmt.format(v)

            def um(v, fmt):
                return "" if v is None else fmt.format(v * 1e3)

            for i, m in enumerate(rows):
                r = m.sticker
                if r is not None:
                    status = r.status or ""
                    if r.warnings:
                        status = f"{status}: " + "; ".join(r.warnings)
                    name = (r.name or "") + (" (auto)" if r.name_auto else "")
                    sticker_cells = (
                        um(r.dot_height_mm, "{:+.0f}"), num(r.dot_n, "{:d}"), um(r.height_mm, "{:+.0f}"),
                        sigma_text(r.sigma_mm), num(None if r.mismatch is None else r.mismatch * 100, "{:.0f}"),
                    )
                    export = r.export_name or ("—" if not r.used else "")
                    scans = str(m.n_scans) if r.used else ""
                    tip = f"{r.scan} {r.source}"
                else:
                    status, name, sticker_cells, export, scans = "", m.name, ("",) * 5, "", str(m.n_scans)
                    tip = f"{m.scan} {m.name} ({m.kind}, markers.json)"
                cells = (
                    m.kind, m.scan, name, export, scans, "yes" if m.use else "no",
                    *(("", "", "") if m.xyz is None else (f"{m.xyz[0]:.2f}", f"{m.xyz[1]:.2f}", f"{m.xyz[2]:.2f}")),
                    *sticker_cells,
                    um(m.residual_normal_mm, "{:+.0f}"), um(m.residual_tangent_mm, "{:.0f}"),
                    um(m.residual_mm, "{:.0f}"), status, m.note,
                )
                for j, text in enumerate(cells):
                    item = QTableWidgetItem(text)
                    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                    item.setToolTip(tip)
                    if j == 0:
                        item.setData(Qt.UserRole, m)
                    if not m.use:
                        item.setForeground(QBrush(QColor(140, 140, 140)))
                    t.setItem(i, j, item)
        finally:
            t.setSortingEnabled(True)
            header.setSectionResizeMode(QHeaderView.ResizeToContents)
            t.setUpdatesEnabled(True)

    def _markers_open_row(self, row: int) -> None:
        """Open what a row comes from: a sticker's scan with its circle
        selected, or Enter markers… with that observation's row selected."""
        item = self.mk_table.item(row, 0) if self.mk_table is not None else None
        m = None if item is None else item.data(Qt.UserRole)
        if m is None:
            return
        if m.sticker is None:
            self._markers_edit_manual(select=(m.scan, m.name, m.kind))
            return
        r = m.sticker
        if r.group_id is None or r.circle_index is None:
            raise UserError(f"{r.scan} {r.source}: not found in the scan's groups")
        if self.win.open_scan != r.scan:
            self.ms_choose(r.scan)
        if self.win.get_group(r.group_id) is None:
            raise UserError(f"{r.scan} {r.source}: the circle is gone (Refresh)")
        self.win.model.select(r.group_id, "circle", r.circle_index)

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
        self._markers_refresh(reload_disk=True)
        rows, merged = self._markers_export_table()
        if not self._markers_confirm(rows, merged):
            return
        path = self._markers_export_checked(merged)
        self._mk_manual_pending = None  # written
        self._markers_refresh(reload_disk=True)
        n_manual = sum(1 for o in merged.markers.observations if o.kind != STICKER_CLASS)
        self.win.status(f"wrote {sum(1 for r in rows if r.used)} sticker and {n_manual} hand-entered "
                         f"observation(s) to {path}")

    def _markers_measure_points(self) -> None:
        """Measure the marker point (``dot``) of every circular feature of the open scan,
        and the rim fits' checks (``rim_check``: scan lines, an independent centre).

        One model command (all or nothing); circles whose record would not
        change are left alone, so measuring again on the same points edits
        nothing.
        """
        win = self.win
        sid = win.open_scan
        if sid is None or len(win.full_points) == 0:
            raise UserError("open a scan (with its cloud) first")
        edits, unmeasurable = measure_scan_markers(win.model.groups(), win.full_points, win.settings.features)
        if edits:
            with win.model.transaction():
                for gid, index, changes in edits:
                    win._set_entity(gid, "circle", index, **changes)
            self._markers_refresh(clouds=False)
        n = sum(1 for g in win.model.groups() for c in g.entities("circle")
                if "circular_feature" in (c.get("reasons") or ()))
        msg = f"{sid}: measured {n} marker point(s), {len(edits)} changed (save the scan to keep them)"
        if unmeasurable:
            msg += f"; no marker point for {', '.join(unmeasurable)} (see the Markers table)"
        win.status(msg)

    def _markers_export_checked(self, merged) -> Path:
        """Write markers.json only over the cones Mark's table was made from (the new window may have saved
        reference points meanwhile: they are not overwritten). Refused: nothing written, the table read again,
        the hand-entered markers not written yet dropped and said (enter them again)."""
        from cloudet.data.markers import ChangedMeanwhile, manual_digest

        if self._mk_manual_pending is not None:
            based_on = self._mk_manual_based_on
        else:  # the cones of the table: markers.json's when the table was made
            based_on = manual_digest([o for o in merged.markers.observations if o.kind != STICKER_CLASS])
        try:
            return export_markers(self.win.project_root, merged, based_on=based_on)
        except ChangedMeanwhile as e:
            dropped = self._mk_manual_pending
            self._mk_manual_pending = self._mk_manual_based_on = None
            self._markers_refresh(reload_disk=True)
            lost = (f" The hand-entered markers not written yet ({len(dropped)} rows) were based on the cones "
                    "before: enter the change again (Enter markers…)." if dropped is not None else "")
            raise UserError(f"{e}; the table shows markers.json as it is now.{lost}") from e

    # the fingerprint of markers.json's hand-entered observations the rows being entered were read from
    _mk_manual_based_on: str | None = None

    def _markers_edit_manual(self, select: tuple[str, str, str] | None = None) -> None:
        """Open the dialog for hand-entered markers (cones, …) of this project
        (``select``: the (scan, marker, class) row to select)."""
        from cloudet.data.markers import manual_digest

        if self._mk_manual_pending is None:  # read from markers.json now: its fingerprint goes with them
            self._mk_manual_based_on = manual_digest(manual_observations(self.win.project_root))
        all_ids = [s.id for s in self.win.scans.scans] if self.win.scans is not None else []
        dlg = ManualMarkersDialog(self.win, all_ids, self._markers_manual(), self._markers_save_manual)
        if select is not None:
            dlg.select_observation(*select)
        if self._markers_run_dialog(dlg) == QDialog.Accepted:
            self._markers_refresh()

    # Hand-entered markers entered but not exported yet (None: as in markers.json).
    # They are the table's and the 3D view's until Export markers… writes them.
    _mk_manual_pending: list | None = None

    def _markers_manual(self) -> list:
        """The hand-entered observations as the table shows them."""
        if self._mk_manual_pending is not None:
            return list(self._mk_manual_pending)
        return manual_observations(self.win.project_root)

    def _markers_ask_unexported(self, action: str) -> str:
        """"export" / "discard" / "cancel" for hand-entered markers not exported."""
        box = QMessageBox(self.win)
        box.setWindowTitle("Markers not exported")
        box.setText(f"Hand-entered markers are not in markers.json yet.\n\n{action}")
        export = box.addButton("Export…", QMessageBox.AcceptRole)
        discard = box.addButton(QMessageBox.Discard)
        box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(export)
        box.exec()
        return {export: "export", discard: "discard"}.get(box.clickedButton(), "cancel")

    def confirm_drop_markers(self, action: str) -> bool:
        """Ask before hand-entered markers not exported are lost; False = cancel."""
        if self._mk_manual_pending is None:
            return True
        ans = self._markers_ask_unexported(action)
        if ans == "export":
            self._markers_export()
            return self._mk_manual_pending is None  # cancelled in the export: keep everything
        if ans == "discard":
            self._mk_manual_pending = None
            if self.mk_table is not None:
                self._markers_refresh()
            return True
        return False

    def markers_unexported(self) -> bool:
        return self._mk_manual_pending is not None

    def _markers_run_dialog(self, dlg) -> int:
        return dlg.exec()

    def _markers_save_manual(self, observations) -> bool:
        """Check the hand-entered markers and put them in the table (written
        by Export markers…); False keeps the dialog open.

        Only checks and keeps (see :mod:`cloudet.ui.markers_dialog`): the
        caller redraws once the dialog has closed.
        """
        errors, warnings = check_manual_markers(self.win.project_root, observations)
        if not self._markers_confirm_manual(errors, warnings):
            return False
        saved = manual_observations(self.win.project_root)
        self._mk_manual_pending = None if list(observations) == saved else list(observations)
        self.win.status(f"{len(observations)} hand-entered marker observation(s) in the table"
                         + ("; Save (Ctrl+S) or Export markers… writes them" if self._mk_manual_pending is not None else ""))
        return True

    def _markers_confirm_manual(self, errors: list[str], warnings: list[str]) -> bool:
        """Errors refuse the save; warnings ask first (the lists scroll: see LongMessage)."""
        if errors:
            self._markers_run_dialog(LongMessage(self.win, "Markers not saved",
                                                 f"{len(errors)} problem(s) to fix first:", "\n\n".join(errors)))
            return False
        if warnings:
            dlg = LongMessage(self.win, "Save markers?", f"{len(warnings)} warning(s). Save anyway?",
                              "\n\n".join(warnings), ok="Save")
            return self._markers_run_dialog(dlg) == QDialog.Accepted
        return True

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
        if self._mk_manual_pending is not None:
            added, changed, removed = manual_changes(manual_observations(self.win.project_root), self._mk_manual_pending)
            summary += f" Hand-entered markers: {added} added, {changed} changed, {removed} removed."
        if merged.warnings:
            summary += f" {len(merged.warnings)} warning(s) below."
        dlg = LongMessage(self.win, "Export stickers", summary + " Save?", "\n\n".join(merged.warnings), ok="Save")
        return self._markers_run_dialog(dlg) == QDialog.Accepted
