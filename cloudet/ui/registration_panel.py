"""Registration dock (multi-scan projects): what Adjust uses, the reference, and the result by kind.

Top (always shown): the kinds of observation Adjust uses, the reference (a scan, or the
photogrammetry frame), Compute edges / Adjust / Restore previous, and the last adjustment in one
line (when, reference, kinds, scans left out, √VF per kind). Below, one tab per kind, each with
its own settings and a table taking the rest of the height:

1. Scans — the result per scan (links, how far Adjust moved it, its 1σ) and the observations tying it;
2. Cones — each cone's residual per scan;
3. Stickers · photogrammetry — one row per sticker: its residual per scan, its photogrammetry point
   (matching and residual after Adjust), and the leave-one-out judgement; the points matched to no
   sticker at the end; the sticker and photogrammetry settings, Import CSV / Match above;
4. ICP edges — the ICP settings and the pairs.

Every column's header says what it holds on hovering; every table sorts. Selecting a row shows
where it is in the main 3D view (the Register view: :meth:`ReviewPanel.show_focus`); selecting
nothing gives the view back.

Compute edges runs :func:`cloudet.registration.run.compute_edges` in a worker thread (cached pairs
are skipped; cancellable); Adjust runs :func:`adjust_project`. The settings are ``registration`` in
the project's ``settings.json``, saved as they change.
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QFileDialog,
    QMessageBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMenu,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.project.store import RegistrationParams
from cloudet.ui.errors import UserError, report_exception
from cloudet.ui.workers import Worker
from cloudet.registration.run import (
    EDGE_KEYS,
    OBSERVATION_KINDS,
    PHOTO_REFERENCE,
    EdgeSet,
    UndeterminedScans,
    adjust_project,
    compute_edges,
    edge_acceptance,
    kinds_text,
    leave_one_out,
    load_edges,
    load_leave_one_out,
    load_previous,
    load_registration,
    observation_kinds,
    pending_previous,
    photogrammetry_reference_problem,
    recover_previous,
    reference_text,
    restore_previous,
)
from cloudet.registration.photogrammetry import (
    UNITS,
    PhotoSet,
    describe_photogrammetry,
    load_matches,
    load_photogrammetry,
    match_project,
    read_photogrammetry_csv,
    save_matches,
    save_photogrammetry,
)
from cloudet.registration import tables
from cloudet.registration.edge_exclusions import (
    add_edge_exclusion, load_edge_exclusions, pair_text, remove_edge_exclusion,
)
from cloudet.ui.widgets import UI_STYLE

# (header, what it holds: the header's tooltip)
SCAN_COLUMNS = (
    ("Scan", "The scan. ★ marks the reference scan (held fixed; in the photogrammetry frame none is)."),
    ("Links", "Links from the reference (a fixed scan, or the photogrammetry) to this scan through the observations."),
    ("Moved by Adjust mm", "How far Adjust moved the scan's centre from its exported position (in the photogrammetry "
                           "frame: apart from the change of frame)."),
    ("Position 1σ µm", "The largest axis of the 1σ of the scan's position at its centre, against the reference."),
    ("Rotation 1σ µrad", "The largest axis of the 1σ of the scan's rotation, against the reference."),
    ("Cones", "This scan's observations of cones (and other markers that are not stickers) in the adjustment."),
    ("Stickers", "This scan's observations of stickers in the adjustment."),
    ("ICP edges", "Used ICP edges between this scan and another."),
    ("Photogrammetry", "This scan's stickers that have a photogrammetry point in the adjustment."),
    ("Note", "Why a scan has no result."),
)
CONE_COLUMNS = (
    ("Cone", "The cone (markers.json; every marker that is not a sticker). Open the row for each scan's observation."),
    ("Judgement", "Leave-one-out test: the observation left out, the others predict it; suspect when its gap to "
                  "that prediction is unlikely (p < 1 %), strongly suspect below 0.1 %. The cone's row shows its most "
                  "suspect observation. Nothing is excluded by it."),
    ("Residual µm", "An observation's distance from the cone's estimated position; on the cone's row the largest."),
    ("Residual / σ", "The residual over the noise it was weighted with; on the cone's row the largest."),
    ("Seen by", "The scans that observe it (one per opened row)."),
)
STICKER_COLUMNS = (
    ("Sticker", "The sticker (markers.json). Open the row for each scan's observation of it."),
    ("Judgement", "Leave-one-out test of the photogrammetry point (on a scan's row: of that observation): left "
                  "out, the others predict it; suspect when its gap to that prediction is unlikely (p < 1 %), "
                  "strongly suspect below 0.1 %. The prediction's error counts the point's σ (times its variance "
                  "factor) and the sticker's. Nothing is excluded by it: double-click to exclude."),
    ("Photogrammetry point", "The photogrammetry point matched to this sticker."),
    ("|Residual| µm", "The size of the residual. On a sticker's row: its photogrammetry point moved into the common "
                      "frame minus the sticker's estimated position (after Adjust); on a scan's row: that scan's "
                      "observation minus the sticker's estimated position."),
    ("Photogrammetry residual normal µm", "After Adjust: the point moved into the common frame minus the sticker's "
                                          "estimated position, along the face normal."),
    ("Photogrammetry residual in face µm", "The same in the sticker's face."),
    ("Residual normal µm", "Observation minus the sticker's estimated position, along the sticker's face normal; "
                           "on the sticker's row the largest in size."),
    ("Residual in face µm", "The same in the sticker's face; on the sticker's row the largest."),
    ("Distance at match µm", "The point's distance from the sticker when Match paired them (after the similarity)."),
    ("State", "auto: paired by Match; by hand: given in Match from pairs; excluded: not used. Double-click the "
              "row to exclude the pair or use it again."),
    ("Seen by", "The scans that observe it (one per opened row)."),
)
EDGE_COLUMNS = (
    ("Source scan", "ICP moved this scan onto the target."),
    ("Target scan", "The scan the source was moved onto."),
    ("Judgement", "Leave-one-out test of the edge: left out, the other observations predict the two scans' "
                  "relative pose; suspect when the edge's gap to that prediction is unlikely (p < 1 %), strongly "
                  "suspect below 0.1 %. Its 6 numbers (rotation, translation) are judged together, only in the "
                  "directions the edge observes. Nothing is excluded by it."),
    ("Test χ²", "The leave-one-out test's χ² (its dof in the tooltip): the gap to the prediction over its "
                "predicted error."),
    ("Used", "Whether Adjust uses this edge with the settings above; \u201cexcluded\u201d: left out by a decision "
             "(registration/excluded_edges.json; Leave out… / Use again below), kept when the ICP is computed again."),
    ("χ²/dof", "The edge's misfit in the adjustment in use: χ² over its degrees of freedom (≈ 1 when its stated "
               "noise is right)."),
    ("RMS µm", "ICP's point-to-plane RMS of the inliers."),
    ("Inliers", "ICP correspondences within the radius at its end."),
    ("Blocks", "Cubes of Block mm holding inliers (residuals within one are taken as correlated)."),
    ("Overlap points", "Thinned source points within the ICP radius of the target (an estimate)."),
    ("Note", "Why an edge is not used (for an overlap left out by a decision: when, and why), or ICP's message."),
)
# the headers as shown: short enough for the dock at 1240 px (the full name heads each header's tooltip)
SHORT_HEADERS = {
    "Moved by Adjust mm": "Moved mm", "Position 1σ µm": "Pos. 1σ µm", "Rotation 1σ µrad": "Rot. 1σ µrad",
    "Photogrammetry": "Photo", "Photogrammetry point": "Photo point",
    "Photogrammetry residual normal µm": "Photo normal µm", "Photogrammetry residual in face µm": "Photo in face µm",
    "Residual normal µm": "Obs. normal µm", "Residual in face µm": "Obs. in face µm",
    "Distance at match µm": "Match dist. µm", "Source scan": "Source", "Target scan": "Target",
    "Overlap points": "Overlap",
}

# (field, label, decimals (None = integer), minimum, maximum, tooltip)
ICP_FIELDS = (
    ("voxel_mm", "Thinning mm", 2, 0.1, 50.0, "Each scan is thinned to one point per cube of this size before ICP."),
    ("overlap_mm", "ICP radius mm", 2, 0.1, 50.0, "ICP correspondence radius; also the overlap test."),
    ("min_overlap_points", "Min overlap", None, 0, 10**8, "Pairs with fewer overlapping (thinned) points are not tried."),
    ("icp_block_mm", "Block mm", 1, 1.0, 10000.0, "Residuals within cubes of this size are correlated."),
    ("max_iterations", "ICP iterations", None, 1, 1000, "ICP iterations per pair."),
    ("icp_shared_sigma_mm", "Error shared by a whole overlap (1σ)", 3, 0.0, 10.0,
     "Error shared by a whole overlap, added to every edge (0 = none)."),
    ("min_blocks", "Min blocks", None, 0, 10**6, "Edges with fewer blocks are not used."),
    ("min_inliers", "Min inliers", None, 0, 10**8, "Edges with fewer inlier correspondences are not used."),
)
STICKER_FIELDS = (
    ("sticker_sigma_normal_mm", "Sticker σ normal mm", 3, 0.001, 10.0,
     "A-priori sticker noise along its face normal (every sticker); variance components start from it."),
    ("sticker_sigma_tangent_mm", "Sticker σ in face mm", 3, 0.001, 10.0,
     "A-priori sticker noise in its face; variance components start from it."),
)
PHOTO_NUMBER_FIELDS = (
    ("photogrammetry_sigma_mm", "Photo σ mm", 3, 0.001, 100.0,
     "Photogrammetry noise per coordinate for points without a sigma of their own; "
     "variance components start from it."),
    ("photogrammetry_match_mm", "Match within mm", 2, 0.01, 1000.0,
     "A photogrammetry point and a sticker farther apart than this (after the similarity) are not paired."),
)
# The kinds of observation Adjust uses (the "Use" row): field -> tooltip.
USE_TIPS = {
    "use_cones": "Adjust with the cones (and other markers that are not stickers).",
    "use_stickers": "Adjust with the stickers. The photogrammetry is tied to the scans through them: "
                    "without stickers it has nothing to hold on to.",
    "use_edges": "Adjust with the used ICP edges.",
    "use_photogrammetry": "Adjust with the matched photogrammetry points (when there are any).",
}
STICKER_CHECK_FIELDS = (
    ("hold_sticker_normal", "Hold σ normal",
     "Variance components leave the sticker noise along the normal as given "
     "(with few stickers seen by several scans it cannot be estimated)."),
    ("hold_sticker_tangent", "Hold σ in face", "Variance components leave the sticker noise in the face as given."),
)
PHOTO_CHECK_FIELDS = (
    ("photogrammetry_fixed_scale", "Hold scale",
     "Hold the photogrammetry scale at 1 (same units as the scans); otherwise it is estimated. "
     "The photogrammetry frame as the reference needs it."),
    ("hold_photogrammetry", "Hold photo σ", "Variance components leave the photogrammetry noise as given."),
)
# Apply when matching / importing, not at Adjust.
NOT_AT_ADJUST = frozenset({"photogrammetry_match_mm", "photogrammetry_units",
                          "face_gap_surface_sigma_mm", "face_gap_block_mm", "face_sigma_mm"})
CLASS_WORDS = {
    "markers": "cones", "markers:sticker": "stickers", "markers:sticker:normal": "stickers normal",
    "markers:sticker:tangent": "stickers in face", "edges": "ICP edges", "photogrammetry": "photogrammetry",
}
CC = {name: i for i, (name, _tip) in enumerate(CONE_COLUMNS)}  # a column by its (full) name
SC = {name: i for i, (name, _tip) in enumerate(STICKER_COLUMNS)}
EC = {name: i for i, (name, _tip) in enumerate(EDGE_COLUMNS)}


def _header(name: str, tip: str) -> tuple[str, str]:
    """A column's header text and tooltip (the full name first when the header is shortened)."""
    short = SHORT_HEADERS.get(name)
    return (name, tip) if short is None else (short, f"{name}: {tip}")
SORT_ROLE = Qt.UserRole + 1
LAST_ROLE = Qt.UserRole + 2  # a tree row kept last whatever the sorting (the points matched to no sticker)
PHOTO_ROLE = Qt.UserRole + 3  # a sticker row's photogrammetry point (double-click: exclude / use again)
LEVEL_COLOURS = {"strong": QColor("#b91c1c"), "suspect": QColor("#b45309")}
# the 3D view: where a row is (colours of the marks)
STICKER_COLOUR, PHOTO_COLOUR, CONE_COLOUR = "#ea580c", "#c026d3", "#0f766e"


class _PairsDialog(QDialog):
    """Three or more (sticker, photogrammetry point) pairs typed by hand."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Match from pairs")
        lay = QVBoxLayout(self)
        info = QLabel("At least 3 pairs, far apart and not in a line: the sticker name (S012) and "
                      "the photogrammetry point name. The rest is matched from their similarity.")
        info.setWordWrap(True)
        lay.addWidget(info)
        self.table = QTableWidget(3, 2, self)
        self.table.setHorizontalHeaderLabels(["Sticker", "Photogrammetry point"])
        for r in range(3):
            for c in range(2):
                self.table.setItem(r, c, QTableWidgetItem(""))
        lay.addWidget(self.table)
        add = QPushButton("Add row")
        add.clicked.connect(lambda *_: self._add_row())
        lay.addWidget(add)
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        lay.addWidget(box)

    def _add_row(self) -> None:
        r = self.table.rowCount()
        self.table.insertRow(r)
        for c in range(2):
            self.table.setItem(r, c, QTableWidgetItem(""))

    def pairs(self) -> list[tuple[str, str]]:
        out = []
        for r in range(self.table.rowCount()):
            m, p = (self.table.item(r, c).text().strip() if self.table.item(r, c) else "" for c in range(2))
            if m or p:
                if not (m and p):
                    raise UserError(f"row {r + 1}: give both the sticker and the point")
                out.append((m, p))
        return out


class _EdgeWorker(Worker):
    progress = Signal(str, float)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, root, params, force, parent=None):
        super().__init__(parent)
        self.root, self.params, self.force = root, params, force
        self.cancel = False

    def stop(self) -> None:
        """Stop after the pair being computed (finished pairs are kept)."""
        self.cancel = True

    def run(self):  # noqa: D401 - QThread entry point
        try:
            edges = compute_edges(
                self.root, self.params, force=self.force,
                progress=lambda msg, frac: self.progress.emit(msg, frac),
                cancelled=lambda: self.cancel,
            )
        except Exception as e:  # reported in the dock
            report_exception(e, "compute edges")
            self.failed.emit(f"{type(e).__name__}: {e}")
            return
        self.finished_ok.emit(edges)


class _CheckWorker(Worker):
    """The exact leave-one-out check (:func:`leave_one_out`) off the UI thread; cancellable."""

    progress = Signal(str, float)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, root, params, parent=None):
        super().__init__(parent)
        self.root, self.params = root, params
        self.cancel = False

    def stop(self) -> None:
        self.cancel = True

    def run(self):  # noqa: D401 - QThread entry point
        try:
            res = leave_one_out(self.root, self.params, progress=lambda m, f: self.progress.emit(m, f),
                                cancelled=lambda: self.cancel)
        except Exception as e:  # reported in the dock
            report_exception(e, "check observations")
            self.failed.emit(f"{type(e).__name__}: {e}")
            return
        self.finished_ok.emit(res)


def _sort_key(v):
    """Numbers sort as numbers, the empty first when ascending."""
    if v is None:
        return (0, -float("inf"))
    if isinstance(v, tuple):
        return (1,) + v
    return (1, v) if isinstance(v, (int, float)) else (2, str(v).lower())


class _Item(QTableWidgetItem):
    """A table cell sorting by its value (numbers as numbers)."""

    def __lt__(self, other):
        return _sort_key(self.data(SORT_ROLE)) < _sort_key(other.data(SORT_ROLE))


class _TreeItem(QTreeWidgetItem):
    """A tree row sorting by its values; one marked LAST_ROLE stays last both ways."""

    def __lt__(self, other):
        tree = self.treeWidget()
        col = tree.sortColumn() if tree is not None else 0
        asc = tree is None or tree.header().sortIndicatorOrder() == Qt.AscendingOrder
        a_last, b_last = bool(self.data(0, LAST_ROLE)), bool(other.data(0, LAST_ROLE))
        if a_last != b_last:  # Qt sorts descending by asking b < a: keep it last either way
            return (not a_last) if asc else a_last
        return _sort_key(self.data(col, SORT_ROLE)) < _sort_key(other.data(col, SORT_ROLE))


def _num(v, fmt: str):
    return "" if v is None else fmt.format(v)


def _set(item, col: int, text: str, sort=None, *, tip: str = "", grey: bool = False, right: bool = False,
         colour: QColor | None = None) -> None:
    """Fill one cell of a tree row (``sort``: its value for sorting; the text otherwise)."""
    item.setText(col, text)
    item.setData(col, SORT_ROLE, text if sort is None else sort)
    if tip:
        item.setToolTip(col, tip)
    if grey:
        item.setForeground(col, QBrush(QColor(140, 140, 140)))
    elif colour is not None:
        item.setForeground(col, QBrush(colour))
    if right:
        item.setTextAlignment(col, Qt.AlignRight | Qt.AlignVCenter)


def _cell(text: str, sort=None, *, tip: str = "", grey: bool = False, right: bool = False,
          bold: bool = False) -> _Item:
    it = _Item(text)
    it.setData(SORT_ROLE, text if sort is None else sort)
    if tip:
        it.setToolTip(tip)
    if grey:
        it.setForeground(QBrush(QColor(140, 140, 140)))
    if right:
        it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
    if bold:
        f = QFont()
        f.setBold(True)
        it.setFont(f)
    return it


COLUMN_CAP = 150  # px: a column sized to its contents is no wider (a long cell elides; the others stay in view)


def _fit_columns(view) -> None:
    """Each column as wide as its contents, at most COLUMN_CAP (the user can still drag it wider); a
    tree's first column as wide as its widest row, opened or not (a scan's name under its marker)."""
    header = view.header() if isinstance(view, QTreeWidget) else view.horizontalHeader()
    n = header.count()
    for c in range(n):
        view.resizeColumnToContents(c)
        if c < n - 1 and header.sectionSize(c) > COLUMN_CAP:
            header.resizeSection(c, COLUMN_CAP)
    if isinstance(view, QTreeWidget):
        fm = view.fontMetrics()
        widest = fm.horizontalAdvance(view.headerItem().text(0)) + 16
        stack = [(view.topLevelItem(k), 1) for k in range(view.topLevelItemCount())]
        while stack:
            item, depth = stack.pop()
            widest = max(widest, fm.horizontalAdvance(item.text(0)) + depth * view.indentation() + 12)
            stack += [(item.child(k), depth + 1) for k in range(item.childCount())]
        header.resizeSection(0, min(max(widest, header.sectionSize(0)), COLUMN_CAP))


def column_menu(view) -> QMenu:
    """The header's context menu: show or hide each column (the first stays)."""
    header = view.header() if isinstance(view, QTreeWidget) else view.horizontalHeader()
    model = view.model()
    menu = QMenu(view)
    for c in range(1, header.count()):
        act = menu.addAction(str(model.headerData(c, Qt.Horizontal)))
        act.setCheckable(True)
        act.setChecked(not header.isSectionHidden(c))
        act.toggled.connect(lambda on, c=c: header.setSectionHidden(c, not on))
    return menu


def _columns_choosable(view) -> None:
    header = view.header() if isinstance(view, QTreeWidget) else view.horizontalHeader()
    header.setContextMenuPolicy(Qt.CustomContextMenu)
    header.customContextMenuRequested.connect(lambda pos: column_menu(view).exec(header.mapToGlobal(pos)))


def _judge(item, col: int, test: dict | None) -> None:
    words, tip, key = tables.judgement(test)
    old = bool((test or {}).get("stale"))  # a Check of an earlier adjustment: greyed, "(old)"
    _set(item, col, words, key, tip=tip, grey=old, colour=LEVEL_COLOURS.get((test or {}).get("level")))
    if old:
        f = item.font(col)
        f.setItalic(True)
        item.setFont(col, f)


def _largest(values):
    v = [x for x in values if x is not None]
    return max(v, key=abs) if v else None


class RegistrationPanel:
    """Registration dock."""

    rg_inputs = None
    rg_photo_group_row = None
    rg_photo_group_checks: dict = {}

    def __init__(self, win):
        self.win = win  # the main window: shared state and services

    _rg_worker: _EdgeWorker | _CheckWorker | None = None
    _rg_edges: EdgeSet | None = None
    _rg_exclusions: list = []  # the overlaps left out by a decision (registration/excluded_edges.json)
    _rg_exclusions_error: str = ""
    _rg_loo: dict | None = None  # the saved exact check (leave_one_out.json); "stale" when another adjustment's
    rg_photo_tree = None
    rg_tabs = None

    # ------------------------------------------------------------------ building

    def _build_registration_dock(self) -> None:
        dock = QDockWidget("Registration", self.win)
        dock.setObjectName("dockRegistration")
        dock.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        dock.setStyleSheet(UI_STYLE)
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(5)
        title = QLabel("REGISTRATION")
        title.setObjectName("sectionTitle")
        lay.addWidget(title)
        self.rg_inputs: dict[str, QWidget] = {}
        lay.addLayout(self._rg_build_use_row())
        lay.addLayout(self._rg_build_reference_row())
        lay.addLayout(self._rg_build_buttons())
        self.rg_progress = QProgressBar()
        self.rg_progress.setRange(0, 1000)
        self.rg_progress.setTextVisible(True)
        self.rg_progress.hide()
        lay.addWidget(self.rg_progress)
        self.rg_summary = QLabel("")
        self.rg_summary.setObjectName("muted")
        self.rg_summary.setWordWrap(True)
        self.rg_summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.rg_summary)

        self.rg_tabs = QTabWidget()
        self.rg_tabs.setDocumentMode(True)
        self.rg_tabs.addTab(self._rg_build_scans_tab(), "Scans")
        self.rg_tabs.addTab(self._rg_build_cones_tab(), "Cones")
        self.rg_tabs.addTab(self._rg_build_stickers_tab(), "Stickers · photogrammetry")
        self.rg_tabs.addTab(self._rg_build_edges_tab(), "ICP edges")
        self.rg_tabs.currentChanged.connect(lambda _i: self.win.guard(self._rg_tab_changed, busy=False))
        lay.addWidget(self.rg_tabs, 1)

        dock.setWidget(w)
        dock.setMinimumWidth(320)
        self.win.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.win.registration_dock = dock
        if self.win.markers_dock is not None:
            self.win.tabifyDockWidget(self.win.markers_dock, dock)
        dock.setVisible(False)

    def _rg_build_use_row(self) -> QHBoxLayout:
        """Use: a check box per kind of observation."""
        use = QHBoxLayout()
        use.setSpacing(8)
        lab = QLabel("Use")
        lab.setToolTip("The kinds of observation Adjust uses: leave one out to see what it pulls. "
                       "A kind left out gets no variance factor.")
        use.addWidget(lab)
        for _key, name, label in OBSERVATION_KINDS:
            cb = QCheckBox(label[0].upper() + label[1:])
            cb.setToolTip(USE_TIPS[name])
            cb.toggled.connect(lambda _=None: self._rg_on_form_changed())
            use.addWidget(cb)
            self.rg_inputs[name] = cb
        use.addStretch(1)
        return use

    def _rg_build_reference_row(self) -> QHBoxLayout:
        """Reference (a scan, or the photogrammetry frame) and Variance components."""
        ref = QHBoxLayout()
        lab = QLabel("Reference")
        self._rg_ref_tip = (
            "The frame the scans are placed in. A scan: that scan is held fixed. The photogrammetry frame: no scan is "
            "fixed and the photogrammetry's transform to the scans is held at none (no rotation, no shift, scale 1): "
            "every scan sits on the photogrammetry's coordinates. The scans' positions relative to each other, and "
            "their errors, do not depend on it; each scan's own 1σ does.")
        lab.setToolTip(self._rg_ref_tip)
        ref.addWidget(lab)
        combo = QComboBox()
        combo.setToolTip(self._rg_ref_tip)
        combo.currentIndexChanged.connect(lambda _=None: self._rg_on_form_changed())
        ref.addWidget(combo, 1)
        self.rg_inputs["reference"] = combo
        vc = QCheckBox("Variance components")
        vc.setToolTip("Re-weight each kind of observation by variance component estimation.")
        vc.toggled.connect(lambda _=None: self._rg_on_form_changed())
        self.rg_inputs["variance_components"] = vc
        ref.addWidget(vc)
        return ref

    def _rg_build_buttons(self) -> QHBoxLayout:
        """Compute edges, Cancel, Adjust, Restore previous, Check."""
        btns = QHBoxLayout()
        self.rg_edges_btn = QPushButton("Compute edges")
        self.rg_edges_btn.setObjectName("primaryBtn")
        self.rg_edges_btn.setToolTip(
            "ICP between every overlapping pair of enabled scans (reads the clouds; minutes). "
            "Pairs whose clouds and * settings are unchanged are reused."
        )
        self.rg_edges_btn.clicked.connect(lambda: self.win.guard(self._rg_compute, busy=False))
        btns.addWidget(self.rg_edges_btn)
        self.rg_cancel_btn = QPushButton("Cancel")
        self.rg_cancel_btn.setObjectName("secondaryBtn")
        self.rg_cancel_btn.setToolTip("Stop: Compute edges after the current pair (finished pairs are kept); "
                                      "Check at once (nothing saved).")
        self.rg_cancel_btn.clicked.connect(self._rg_cancel)
        self.rg_cancel_btn.hide()
        btns.addWidget(self.rg_cancel_btn)
        self.rg_adjust_btn = QPushButton("Adjust")
        self.rg_adjust_btn.setObjectName("primaryBtn")
        self.rg_adjust_btn.setToolTip(
            "Joint adjustment of the scans from the kinds checked in Use: registration/markers.json (export the "
            "stickers in the Markers dock first), the used edges and the matched photogrammetry. Writes "
            "transforms.json and covariance.npz."
        )
        self.rg_adjust_btn.clicked.connect(lambda: self.win.guard(self._rg_adjust))
        btns.addWidget(self.rg_adjust_btn)
        self.rg_restore_btn = QPushButton("Restore previous")
        self.rg_restore_btn.setObjectName("secondaryBtn")
        self.rg_restore_btn.clicked.connect(lambda: self.win.guard(self._rg_restore))
        btns.addWidget(self.rg_restore_btn)
        self.rg_check_btn = QPushButton("Check")
        self.rg_check_btn.setObjectName("secondaryBtn")
        self.rg_check_btn.setToolTip(
            "The leave-one-out test, exactly: adjust again without each photogrammetry point, each marker "
            "observation and each used ICP edge (variance components estimated again) and judge it against that prediction (a minute or "
            "two, in the background). Adjust's own judgements (marked quick) keep every weight as it was.")
        self.rg_check_btn.clicked.connect(lambda: self.win.guard(self._rg_check, busy=False))
        btns.addWidget(self.rg_check_btn)
        btns.addStretch(1)
        return btns

    def _rg_table(self, columns) -> QTableWidget:
        t = QTableWidget(0, len(columns))
        for i, (name, tip) in enumerate(columns):
            text, tip = _header(name, tip)
            h = QTableWidgetItem(text)
            h.setToolTip(tip)
            t.setHorizontalHeaderItem(i, h)
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QTableWidget.NoEditTriggers)
        t.setSelectionBehavior(QTableWidget.SelectRows)
        t.setSelectionMode(QAbstractItemView.SingleSelection)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        t.horizontalHeader().setStretchLastSection(True)
        t.setTextElideMode(Qt.ElideRight)
        t.setSortingEnabled(True)
        t.itemSelectionChanged.connect(lambda: self.win.guard(self._rg_selection_changed, busy=False))
        _columns_choosable(t)
        return t

    def _rg_tree(self, columns) -> QTreeWidget:
        t = QTreeWidget()
        t.setColumnCount(len(columns))
        t.setHeaderLabels([_header(name, tip)[0] for name, tip in columns])
        for i, (name, tip) in enumerate(columns):
            t.headerItem().setToolTip(i, _header(name, tip)[1])
        t.setSelectionMode(QAbstractItemView.SingleSelection)
        t.setUniformRowHeights(True)
        t.header().setSectionResizeMode(QHeaderView.Interactive)
        t.header().setStretchLastSection(True)
        t.setTextElideMode(Qt.ElideRight)
        t.setSortingEnabled(True)
        t.sortByColumn(0, Qt.AscendingOrder)
        t.itemSelectionChanged.connect(lambda: self.win.guard(self._rg_selection_changed, busy=False))
        _columns_choosable(t)
        return t

    def _rg_number_grid(self, specs, columns: int = 2) -> QGridLayout:
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(3)
        for k, (name, label, dec, lo, hi, tip) in enumerate(specs):
            if dec is None:
                box = QSpinBox()
                box.setRange(int(lo), int(hi))
                box.setGroupSeparatorShown(True)
            else:
                box = QDoubleSpinBox()
                box.setDecimals(dec)
                box.setRange(lo, hi)
                box.setSingleStep(10 ** -dec if dec else 1.0)
            box.setToolTip(tip + (" Changing it recomputes the edges." if name in EDGE_KEYS else ""))
            lab = QLabel(label + (" *" if name in EDGE_KEYS else ""))
            lab.setToolTip(box.toolTip())
            r, c = k // columns, k % columns
            grid.addWidget(lab, r, 2 * c)
            grid.addWidget(box, r, 2 * c + 1)
            box.valueChanged.connect(lambda _=None: self._rg_on_form_changed())
            self.rg_inputs[name] = box
        return grid

    def _rg_photo_groups_row(self) -> QHBoxLayout:
        """Use photogrammetry of: one check per detector (the stored setting is the excluded list; D88)."""
        from PySide6.QtWidgets import QLineEdit

        row = QHBoxLayout()
        lab = QLabel("Photo of")
        lab.setToolTip("The photogrammetry points of each detector used at Adjust (uncheck to leave a detector's "
                       "points out of the adjustment, e.g. one that may have moved). Recorded with the result.")
        row.addWidget(lab)
        self.rg_photo_group_row = row
        self.rg_photo_group_checks = {}
        hidden = QLineEdit()
        hidden.setVisible(False)
        hidden.textChanged.connect(lambda _=None: self._rg_on_form_changed())
        self.rg_inputs["photogrammetry_exclude"] = hidden
        row.addWidget(hidden)
        row.addStretch(1)
        return row

    def _rg_fill_photo_groups(self) -> None:
        """One check per detector of the project's photogrammetry, checked unless excluded."""
        from cloudet.registration.photogrammetry import excluded_groups, load_photogrammetry, photo_groups

        row = self.rg_photo_group_row
        if row is None or self.win.project_root is None:
            return
        for cb in self.rg_photo_group_checks.values():
            row.removeWidget(cb)
            cb.deleteLater()
        self.rg_photo_group_checks = {}
        try:
            groups = photo_groups(load_photogrammetry(self.win.project_root))
        except (OSError, ValueError):
            groups = []
        hidden = self.rg_inputs["photogrammetry_exclude"]
        out = excluded_groups(hidden.text())
        for k, g in enumerate(groups + sorted(out - set(groups))):
            cb = QCheckBox(g)
            cb.setChecked(g not in out)
            cb.setToolTip(f"Adjust with the photogrammetry points of {g}")
            cb.toggled.connect(lambda _=None: self._rg_sync_photo_exclude())
            row.insertWidget(1 + k, cb)
            self.rg_photo_group_checks[g] = cb

    def _rg_sync_photo_exclude(self) -> None:
        self.rg_inputs["photogrammetry_exclude"].setText(
            ",".join(g for g, cb in self.rg_photo_group_checks.items() if not cb.isChecked()))

    def _rg_checks(self, specs) -> QHBoxLayout:
        row = QHBoxLayout()
        for name, label, tip in specs:
            cb = QCheckBox(label)
            cb.setToolTip(tip)
            cb.toggled.connect(lambda _=None: self._rg_on_form_changed())
            row.addWidget(cb)
            self.rg_inputs[name] = cb
        row.addStretch(1)
        return row

    @staticmethod
    def _rg_page() -> tuple[QWidget, QVBoxLayout]:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(2, 6, 2, 2)
        lay.setSpacing(4)
        return page, lay

    @staticmethod
    def _rg_note() -> QLabel:
        lab = QLabel("")
        lab.setObjectName("muted")
        lab.setWordWrap(True)
        lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
        return lab

    def _rg_build_scans_tab(self) -> QWidget:
        page, lay = self._rg_page()
        self.rg_scan_note = self._rg_note()
        lay.addWidget(self.rg_scan_note)
        self.rg_scan_table = self._rg_table(SCAN_COLUMNS)
        lay.addWidget(self.rg_scan_table, 1)
        return page

    def _rg_build_cones_tab(self) -> QWidget:
        page, lay = self._rg_page()
        self.rg_cone_note = self._rg_note()
        lay.addWidget(self.rg_cone_note)
        self.rg_cone_tree = self._rg_tree(CONE_COLUMNS)
        lay.addWidget(self.rg_cone_tree, 1)
        return page

    def _rg_build_stickers_tab(self) -> QWidget:
        page, lay = self._rg_page()
        grid = self._rg_number_grid(STICKER_FIELDS + PHOTO_NUMBER_FIELDS)
        units = QComboBox()
        units.addItems(list(UNITS))
        units.setToolTip("Units of the coordinates in an imported CSV (read in mm).")
        units.currentIndexChanged.connect(lambda _=None: self._rg_on_form_changed())
        grid.addWidget(QLabel("CSV units"), 2, 0)
        grid.addWidget(units, 2, 1)
        self.rg_inputs["photogrammetry_units"] = units
        lay.addLayout(grid)
        lay.addLayout(self._rg_checks(STICKER_CHECK_FIELDS + PHOTO_CHECK_FIELDS))
        lay.addLayout(self._rg_photo_groups_row())
        btns = QHBoxLayout()
        imp = QPushButton("Import CSV…")
        imp.setObjectName("secondaryBtn")
        imp.setToolTip("Read the photogrammetry points (name, x, y, z[, sigma_mm | sx, sy, sz][, use][, note]) "
                       "into registration/photogrammetry.json.")
        imp.clicked.connect(lambda: self.win.guard(lambda: self._rg_photo_import()))
        match = QPushButton("Match")
        match.setObjectName("secondaryBtn")
        match.setToolTip("Find which point is which sticker from the layout alone (the frames share nothing), "
                         "in the last adjustment's frame. Fixed and excluded pairs are kept.")
        match.clicked.connect(lambda: self.win.guard(lambda: self._rg_photo_match()))
        hand = QPushButton("Match from pairs…")
        hand.setObjectName("secondaryBtn")
        hand.setToolTip("Give 3 or more pairs by hand; the rest is matched from them.")
        hand.clicked.connect(lambda: self.win.guard(self._rg_photo_match_by_hand))
        for b in (imp, match, hand):
            btns.addWidget(b)
        btns.addStretch(1)
        lay.addLayout(btns)
        self.rg_photo_summary = self._rg_note()
        lay.addWidget(self.rg_photo_summary)
        self.rg_photo_tree = self._rg_tree(STICKER_COLUMNS)
        self.rg_photo_tree.itemDoubleClicked.connect(
            lambda item, _c: self.win.guard(lambda: self._rg_photo_toggle_item(item)))
        lay.addWidget(self.rg_photo_tree, 1)
        return page

    def _rg_build_edges_tab(self) -> QWidget:
        page, lay = self._rg_page()
        lay.addLayout(self._rg_number_grid(ICP_FIELDS))
        note = QLabel("* recomputes the ICP edges; the others apply at Adjust.")
        note.setObjectName("muted")
        lay.addWidget(note)
        self.rg_edge_summary = self._rg_note()
        lay.addWidget(self.rg_edge_summary)
        self.rg_edge_table = self._rg_table(EDGE_COLUMNS)
        lay.addWidget(self.rg_edge_table, 1)
        row = QHBoxLayout()
        self.rg_edge_exclude_btn = QPushButton("Leave out…")
        self.rg_edge_exclude_btn.setToolTip(
            "Leave the selected overlap out of Adjust and Check by a decision, with why (asked; recorded with "
            "today's date in registration/excluded_edges.json). Computing the ICP again keeps it out.")
        self.rg_edge_exclude_btn.clicked.connect(lambda: self.win.guard(self._rg_edge_exclude_selected))
        self.rg_edge_include_btn = QPushButton("Use again")
        self.rg_edge_include_btn.setToolTip("Take the selected overlap out of the record: Adjust uses it again.")
        self.rg_edge_include_btn.clicked.connect(lambda: self.win.guard(self._rg_edge_include_selected))
        row.addWidget(self.rg_edge_exclude_btn)
        row.addWidget(self.rg_edge_include_btn)
        row.addStretch(1)
        lay.addLayout(row)
        return page

    def _rg_selected_edge(self) -> tuple[str, str]:
        t = self.rg_edge_table
        rows = t.selectionModel().selectedRows() if t.selectionModel() else []
        if not rows:
            raise UserError("select an overlap in the table first")
        return tuple(t.item(rows[0].row(), 0).data(Qt.UserRole))

    def _rg_ask_reason(self, pair) -> str | None:
        """Why the overlap is left out (None: cancelled)."""
        dlg = QInputDialog(self.win)
        dlg.setWindowTitle("Leave out an overlap")
        dlg.setLabelText(f"Why is the overlap {pair_text(pair)} left out of the adjustment?\n"
                         "(recorded with today's date; it applies at the next Adjust)")
        dlg.setTextValue("")
        if self._rg_run_dialog(dlg) != QDialog.Accepted:
            return None
        return dlg.textValue()

    def _rg_edge_exclude_selected(self) -> None:
        pair = self._rg_selected_edge()
        reason = self._rg_ask_reason(pair)
        if reason is None:
            return
        self.rg_edge_exclude(pair, reason)

    def _rg_edge_include_selected(self) -> None:
        self.rg_edge_include(self._rg_selected_edge())

    def rg_edge_exclude(self, pair, reason: str) -> None:
        """Record the overlap ``pair`` as left out, with ``reason`` (required)."""
        if not str(reason or "").strip():
            raise UserError("say why the overlap is left out: nothing was recorded")
        try:
            e = add_edge_exclusion(self.win.project_root, *pair, reason)
        except (OSError, ValueError) as err:
            raise UserError(f"overlap {pair_text(pair)} not left out: {err}") from err
        self._rg_reload_exclusions()
        self._rg_fill_edges()
        self.win.status(f"overlap {pair_text(e.pair)} left out ({e.reason}) — press Adjust")

    def rg_edge_include(self, pair) -> None:
        """Use the overlap ``pair`` again (out of the record)."""
        try:
            e = remove_edge_exclusion(self.win.project_root, *pair)
        except (OSError, ValueError) as err:
            raise UserError(f"overlap {pair_text(pair)} not used again: {err}") from err
        self._rg_reload_exclusions()
        self._rg_fill_edges()
        self.win.status(f"overlap {pair_text(e.pair)} used again — press Adjust")

    def _rg_reload_exclusions(self) -> None:
        try:
            self._rg_exclusions, self._rg_exclusions_error = load_edge_exclusions(self.win.project_root), ""
        except (OSError, ValueError) as e:
            self._rg_exclusions, self._rg_exclusions_error = [], str(e)
            self.win.status(f"registration: the overlaps left out cannot be read: {e}")

    # ------------------------------------------------------------------ photogrammetry

    def _rg_run_dialog(self, dlg) -> int:
        return dlg.exec()

    def _rg_photo_import(self, path=None) -> None:
        root = self.win.project_root
        if root is None:
            raise UserError("not a multi-scan project")
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self.win, "Photogrammetry points", str(root),
                                                  "CSV / TSV (*.csv *.tsv *.txt);;All files (*)")
            if not path:
                return
        params = self._rg_save_params(self._rg_params())  # what is saved is what is used
        points = read_photogrammetry_csv(path, units=params.photogrammetry_units)
        old = load_photogrammetry(root)
        if old is not None and old.points:
            ans = QMessageBox.question(self.win, "Photogrammetry points",
                                       f"Replace the {len(old.points)} photogrammetry points with {len(points)}?")
            if ans != QMessageBox.Yes:
                return
        # no file-wide sigma: points without one take the dock's Photo σ
        save_photogrammetry(root, PhotoSet(points))
        self._rg_fill_stickers()
        self._rg_sync_reference()
        stale = load_matches(root) is not None
        lines = describe_photogrammetry(points, units=params.photogrammetry_units,
                                        default_sigma_mm=params.photogrammetry_sigma_mm)
        n_warn = len(lines) - 1
        self.win.status(f"photogrammetry: {lines[0]} read" + (f"; {n_warn} warning(s)" if n_warn else "")
                         + "; press Match" + (" (pairs of points that changed stop Adjust until then)" if stale else ""))

    def _rg_photo_match(self, pairs=None) -> None:
        root = self.win.project_root
        if root is None:
            raise UserError("not a multi-scan project")
        params = self._rg_save_params(self._rg_params())  # what is saved is what is used
        try:
            res = match_project(root, params, pairs=pairs)
        except ValueError as e:
            raise UserError(f"photogrammetry not matched: {e}") from e
        self._rg_fill_stickers()
        self._rg_sync_reference()
        self.win.status(f"photogrammetry: {len(res.used_pairs())} matched, RMS {res.rms_mm * 1e3:.0f} µm"
                         + (f"; {len(res.warnings)} warning(s)" if res.warnings else "") + " — press Adjust")

    def _rg_photo_match_by_hand(self) -> None:
        dlg = _PairsDialog(self.win)
        if self._rg_run_dialog(dlg) != QDialog.Accepted:
            return
        self._rg_photo_match(pairs=dlg.pairs())

    def _rg_photo_toggle_item(self, item) -> None:
        photo = item.data(0, PHOTO_ROLE) if item is not None else None
        if photo:
            self._rg_photo_toggle(photo)

    def _rg_photo_toggle(self, photo: str) -> None:
        """Exclude a pair, or use an excluded one again (saved at once)."""
        res = load_matches(self.win.project_root)
        if res is None or not any(p.photo == photo for p in res.pairs):
            return
        from dataclasses import replace as dc_replace

        pairs = [dc_replace(p, excluded=not p.excluded) if p.photo == photo else p for p in res.pairs]
        try:  # one point, one sticker: a pair whose point or sticker is paired again is refused
            res = dc_replace(res, pairs=pairs)
        except ValueError as e:
            raise UserError(f"{photo}: not used again: {e}") from e
        save_matches(self.win.project_root, res)
        self._rg_fill_stickers()
        self.win.status(f"photogrammetry {photo}: "
                         f"{next(p.state for p in pairs if p.photo == photo)} — press Adjust")

    # ------------------------------------------------------------------ settings form

    def _rg_write_form(self, params: RegistrationParams) -> None:
        self._rg_form_base = params  # what a save measures the user's changes from
        for name, box in self.rg_inputs.items():
            box.blockSignals(True)
            v = getattr(params, name)
            if name == "reference":
                self._rg_fill_reference(v)
            elif name == "photogrammetry_exclude":
                box.setText(str(v or ""))
            elif isinstance(box, QCheckBox):
                box.setChecked(bool(v))
            elif isinstance(box, QComboBox):
                box.setCurrentText(str(v))
            else:
                box.setValue(v)
            box.blockSignals(False)
        self._rg_fill_photo_groups()
        self._rg_sync_holds()
        self._rg_sync_reference()

    def _rg_fill_reference(self, value: str) -> None:
        """The reference's choices: scans.json's fixed scan, each enabled scan, the photogrammetry frame
        (selectable only when it can be: said on hovering otherwise)."""
        combo = self.rg_inputs["reference"]
        combo.blockSignals(True)
        combo.clear()
        scans = self.win.scans
        enabled = list(scans.enabled()) if scans is not None else []
        fixed = next((s.id for s in enabled if s.fixed), None)
        combo.addItem(f"{fixed} fixed (scans.json)" if fixed else "scans.json's fixed scan", "")
        for s in enabled:
            combo.addItem(f"{s.id} fixed", s.id)
        combo.addItem("Photogrammetry frame", PHOTO_REFERENCE)
        i = combo.findData(value)
        if i < 0:  # a scan no longer in the project: shown, Adjust says so
            combo.addItem(f"{value} (not in the project)", value)
            i = combo.count() - 1
        combo.setCurrentIndex(i)
        combo.blockSignals(False)

    def _rg_sync_reference(self) -> None:
        """The photogrammetry frame offered only when the settings and files allow it."""
        combo = (self.rg_inputs or {}).get("reference")
        if combo is None:
            return
        i = combo.findData(PHOTO_REFERENCE)
        why = photogrammetry_reference_problem(self.win.project_root, self._rg_params(reference=""))
        item = combo.model().item(i) if i >= 0 else None
        if item is not None:
            item.setEnabled(not why or combo.currentIndex() == i)  # chosen before: shown, Adjust says why not
            item.setToolTip(f"Not available: {why}." if why else
                            "No scan fixed: the scans sit on the photogrammetry's coordinates.")
        combo.setToolTip(self._rg_ref_tip + (f"\n\nThe photogrammetry frame is not available now: {why}." if why else ""))

    def _rg_params(self, **override) -> RegistrationParams:
        vals = {}
        for name, box in self.rg_inputs.items():
            if name == "reference":
                vals[name] = box.currentData() or ""
            elif name == "photogrammetry_exclude":
                vals[name] = box.text()
            elif isinstance(box, QCheckBox):
                vals[name] = box.isChecked()
            elif isinstance(box, QComboBox):
                vals[name] = box.currentText()
            else:
                vals[name] = box.value()
        vals.update(override)
        base = self._rg_form_base or self.win.settings.registration
        kept = {k: getattr(base, k) for k in NOT_AT_ADJUST if k not in vals}
        return RegistrationParams(**kept, **vals)

    def _rg_changed_since(self, used: dict) -> bool:
        """Settings that apply at Adjust differ from those of the adjustment
        ``used`` (keys only one of them has do not count)."""
        from cloudet.project.store import registration_fields

        now = asdict(self._rg_params())
        used = registration_fields(used)
        return any(used[k] != now[k] for k in used.keys() & now.keys() if k not in NOT_AT_ADJUST)

    # the registration settings the form was last filled with or saved: what the user changed is measured from it
    _rg_form_base: RegistrationParams | None = None

    def _rg_save_params(self, params: RegistrationParams) -> RegistrationParams:
        """Save the form's settings and return the settings in force (what the action then uses): settings.json
        is read again first; only the fields changed in the form go on it (the new window may have saved others,
        e.g. its Use / Hold / Frame row: they are kept), and the form shows the file's values after. The file,
        the window's settings and the form say one thing."""
        from dataclasses import replace as dc_replace

        from cloudet.project.store import load_settings, save_settings_changes

        base = self._rg_form_base or self.win.settings.registration
        if params == base:
            merged = load_settings(self.win.project_root, warn=self.win.status)
        else:
            merged = save_settings_changes(self.win.project_root, dc_replace(self.win.settings, registration=base),
                                           dc_replace(self.win.settings, registration=params), warn=self.win.status)
        self.win.settings.registration = merged.registration
        if merged.registration != params:
            self._rg_write_form(merged.registration)  # what the other window saved, shown
        else:
            self._rg_form_base = params
        return merged.registration

    def _rg_on_form_changed(self) -> None:
        # The settings live in one place: the form commits them as they change.
        self._rg_sync_holds()
        self._rg_save_params(self._rg_params())
        self._rg_sync_reference()
        self._rg_fill_edges()
        self._rg_fill_summary()

    def _rg_sync_holds(self) -> None:
        """Holding a part of a noise means something only under variance component estimation."""
        on = self.rg_inputs["variance_components"].isChecked()
        for name in ("hold_sticker_normal", "hold_sticker_tangent", "hold_photogrammetry"):
            self.rg_inputs[name].setEnabled(on)

    # ------------------------------------------------------------------ state

    def reload_registration(self) -> None:
        """Re-read the cached edges and the last adjustment of the project."""
        if self.rg_inputs is None:
            return
        register = not self.win.scans_panel.ms_is_measure()
        if self.win.registration_dock is not None:
            self.win.registration_dock.setVisible(register)
        self._rg_edges, self.win.registration_doc = None, None
        if pending_previous(self.win.project_root):  # a keep / restore cut short: made whole before reading
            try:
                recover_previous(self.win.project_root)
            except OSError as e:
                self.win.status(f"registration: could not finish the last Adjust / Restore: {e}")
        self._rg_write_form(self.win.settings.registration)
        self._rg_edges = load_edges(self.win.project_root, self.win.scans)
        self._rg_reload_exclusions()
        try:
            self.win.registration_doc = load_registration(self.win.project_root)
        except (OSError, ValueError) as e:
            self.win.status(f"registration: {e}")
        self._rg_loo = load_leave_one_out(self.win.project_root, self.win.registration_doc, old=True)
        self._rg_unfocus()
        self._rg_fill_edges()
        self._rg_fill_scans()
        self._rg_fill_cones()
        self._rg_fill_stickers()
        self._rg_fill_summary()
        self._rg_sync_buttons()
        self.win.signals.notify(self.win.signals.registration_changed)

    def _rg_sync_buttons(self) -> None:
        running = self._rg_worker is not None
        n = len(self.win.scans_panel.project_scan_ids())
        self.rg_edges_btn.setEnabled(not running and n >= 2)
        self.rg_adjust_btn.setEnabled(not running and n >= 1)
        self.rg_check_btn.setEnabled(not running and self.win.registration_doc is not None)
        self.rg_check_btn.setText({"exact": "Check ✓", "old": "Check (old)"}.get(self._rg_check_state(), "Check"))
        prev, problem = None, ""
        try:
            prev = load_previous(self.win.project_root)
        except (OSError, ValueError) as e:
            problem = f"\n{e}"
        self.rg_restore_btn.setEnabled(not running and prev is not None)
        self.rg_restore_btn.setToolTip(
            "Swap the adjustment in use and the one before the last Adjust (the one replaced is kept: "
            "press again to swap back)." + problem + ("" if prev is None else
                                                      f"\nPrevious: {_when(prev)}, {reference_text(prev)}, "
                                                      f"{kinds_text(prev)}" + _left_out(prev)))
        self.rg_cancel_btn.setVisible(running)
        self.rg_progress.setVisible(running)

    def _rg_markers(self):
        from cloudet.registration.markers import load_markers

        try:
            return load_markers(self.win.project_root)
        except (OSError, ValueError):
            return None

    def _rg_fill_edges(self) -> None:
        t = self.rg_edge_table
        edges = self._rg_edges
        params = self._rg_params()
        recs = [r for r in edges.records.values() if r.status != "no_overlap"] if edges else []
        used_doc = {(e["source"], e["target"]): e for e in (self._rg_tested_doc() or {}).get("edges", [])}
        t.setSortingEnabled(False)
        t.clearContents()
        t.setRowCount(len(recs))
        n_ok = 0
        excluded = {e.pair for e in self._rg_exclusions}
        in_use = {(e["source"], e["target"]): e for e in (self.win.registration_doc or {}).get("edges", [])}
        n_differ = 0
        for i, rec in enumerate(recs):
            ok, why = edge_acceptance(rec, params, self._rg_exclusions)
            left_out = frozenset((rec.source, rec.target)) in excluded
            n_ok += bool(ok)
            # the adjustment in use decided by itself (its own record of the edge): said where it differs from
            # what the next Adjust will do, so the table never claims a pair is used, or left out, when it is not
            then = in_use.get((rec.source, rec.target))
            differ = then is not None and bool(then.get("used")) != bool(ok)
            n_differ += differ
            if differ:
                why = ((why or rec.message) + "; " if (why or rec.message) else "") + (
                    "the adjustment in use used it (press Adjust)" if then.get("used") else
                    f"the adjustment in use left it out ({then.get('reason') or 'not used'}; press Adjust)")
            r = rec.result
            d = used_doc.get((rec.source, rec.target), {})
            chi = d["chi2"] / d["dof"] if d.get("dof") else None
            g = not ok
            cells = {
                "Source scan": _cell(rec.source, grey=g), "Target scan": _cell(rec.target, grey=g),
                "Used": _cell(("yes" if ok else "excluded" if left_out else "no") + (" *" if differ else ""), grey=g,
                              tip="* the adjustment in use differs: see Note" if differ else ""),
                "Overlap points": _cell(f"{rec.overlap_points:,}", rec.overlap_points, grey=g, right=True),
                "Inliers": _cell(f"{r.n_inliers:,}" if r else "", r.n_inliers if r else None, grey=g, right=True),
                "Blocks": _cell(str(r.n_blocks) if r else "", r.n_blocks if r else None, grey=g, right=True),
                "RMS µm": _cell(f"{r.rmse_mm * 1e3:.0f}" if r else "", r.rmse_mm if r else None, grey=g, right=True),
                "χ²/dof": _cell(_num(chi, "{:.2f}"), chi, grey=g, right=True),
                "Note": _cell(why or rec.message, grey=g),
            }
            test = d.get("test") if d.get("used") else None
            words, tip, key = tables.judgement(test) if d.get("used") else ("", "", (-2, 0.0))
            judge = _cell(words, key, tip=tip, grey=g or bool((test or {}).get("stale")))
            if test and not g and not test.get("stale") and test.get("level") in LEVEL_COLOURS:
                judge.setForeground(QBrush(LEVEL_COLOURS[test["level"]]))
            if test and test.get("stale"):
                f = judge.font()
                f.setItalic(True)
                judge.setFont(f)
            cells["Judgement"] = judge
            x2 = None if not test else float(test["chi2"])
            cells["Test χ²"] = _cell(_num(x2, "{:.1f}"), x2, grey=g, right=True,
                                     tip="" if not test else f"χ² {x2:.1f} with {test['dof']} dof, p = {test['p']:.2g}")
            if left_out:  # a decision, not a failure: marked so it is not read as one
                for name in ("Used", "Note"):
                    f = cells[name].font()
                    f.setItalic(True)
                    cells[name].setFont(f)
                cells["Used"].setForeground(QBrush(QColor("#b26a00")))
            cells["Source scan"].setData(Qt.UserRole, (rec.source, rec.target))
            for name, it in cells.items():
                t.setItem(i, EC[name], it)
        t.setSortingEnabled(True)
        _fit_columns(t)
        if edges is None or not edges.records:
            self.rg_edge_summary.setText("No edges yet (Compute edges).")
        else:
            n_ov = sum(1 for r in edges.records.values() if r.status != "no_overlap")
            c = tables.test_counts(self._rg_tested_doc())["edges"]
            judged = (f" Leave-one-out ({self._rg_check_words()}): {_suspects(c)} of {c['tested']} used edges."
                      if c["tested"] else "")
            n_ex = sum(1 for r in recs if frozenset((r.source, r.target)) in excluded)
            left = f" {n_ex} left out by a decision (Note says why)." if n_ex else ""
            if n_differ:
                left += f" {n_differ} not as the adjustment in use has them (*): press Adjust."
            bad = (f" The overlaps left out cannot be read ({self._rg_exclusions_error}): Adjust will refuse."
                   if self._rg_exclusions_error else "")
            self.rg_edge_summary.setText(f"{len(edges.records)} pairs: {n_ov} overlap, {n_ok} used with these "
                                         f"settings.{left}{judged}{bad} Select a row to see the two scans and their "
                                         "overlap.")
        self.rg_tabs.setTabText(3, f"ICP edges ({n_ok} used)" if edges and edges.records else "ICP edges")

    def _rg_fill_scans(self) -> None:
        t = self.rg_scan_table
        doc = self.win.registration_doc
        sids = self.win.scans_panel.project_scan_ids()
        rows = tables.scan_rows(doc, sids)
        t.setSortingEnabled(False)
        t.clearContents()
        t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            g = bool(r.status)
            note = ("left out: not determined by the observations used" if r.status == "left out"
                    else "not in the last adjustment" if r.status else "")
            ref = r.reference
            cells = (
                _cell(r.scan + ("  ★" if ref else ""), r.scan, bold=ref, grey=g,
                      tip="The reference: held fixed." if ref else ""),
                _cell(_num(r.hops, "{}"), r.hops, grey=g, right=True),
                _cell(_num(r.moved_mm, "{:.3f}"), r.moved_mm, grey=g, right=True),
                _cell("0 (fixed)" if ref else _num(r.position_um, "{:.0f}"), r.position_um, grey=g, right=True),
                _cell("0 (fixed)" if ref else _num(r.rotation_urad, "{:.0f}"), r.rotation_urad, grey=g, right=True),
                _cell(str(r.cones), r.cones, grey=g, right=True),
                _cell(str(r.stickers), r.stickers, grey=g, right=True),
                _cell(str(r.edges), r.edges, grey=g, right=True),
                _cell(str(r.photogrammetry), r.photogrammetry, grey=g, right=True),
                _cell(note, grey=g),
            )
            cells[0].setData(Qt.UserRole, r.scan)
            for j, it in enumerate(cells):
                t.setItem(i, j, it)
        t.setSortingEnabled(True)
        _fit_columns(t)
        self.rg_scan_note.setText((f"Reference: {reference_text(doc)}." if doc else "Not adjusted yet.")
                                  + " Select a row to see the scan.")
        self.rg_tabs.setTabText(0, f"Scans ({len(rows)})")

    def _rg_check_state(self) -> str:
        """"exact" (the saved Check is the adjustment's own), "old" (another adjustment's), "quick" (none)."""
        if self._rg_loo is None:
            return "quick"
        return "old" if self._rg_loo.get("stale") else "exact"

    def _rg_check_words(self) -> str:
        """How the judgements shown were made, for the notes."""
        return {"exact": "exact: Check",
                "old": "OLD Check: made for an earlier adjustment, press Check again",
                "quick": "quick: press Check for the exact test"}[self._rg_check_state()]

    def _rg_tested_doc(self) -> dict | None:
        """The adjustment's document with the exact check's judgements where it has them."""
        return tables.with_exact(self.win.registration_doc, self._rg_loo)

    def _rg_fill_cones(self) -> None:
        t = self.rg_cone_tree
        doc = self._rg_tested_doc()
        rows = tables.cone_rows(doc, self._rg_markers())
        t.setSortingEnabled(False)
        t.clear()
        for row in rows:
            top = _TreeItem(t)
            top.setData(0, Qt.UserRole, ("cone", row.name, None))
            used = [o for o in row.obs if o.used]
            _set(top, CC["Cone"], row.name)
            _set(top, CC["Seen by"], ", ".join(o.scan for o in row.obs), len(row.obs))
            r = _largest(o.residual_um for o in used)
            _set(top, CC["Residual µm"], _num(r, "{:.0f}"), r, right=True)
            z = _largest(o.normalized for o in used)
            _set(top, CC["Residual / σ"], _num(z, "{:.2f}"), z, right=True)
            _judge(top, CC["Judgement"], row.test)
            for o in row.obs:
                ch = _TreeItem(top)
                ch.setData(0, Qt.UserRole, ("cone", row.name, o.scan))
                _set(ch, CC["Cone"], o.scan, grey=not o.used, tip="This scan's observation of the cone")
                _set(ch, CC["Seen by"], o.scan + ("" if o.used else " (not used)"), grey=not o.used)
                _set(ch, CC["Residual µm"], _num(o.residual_um, "{:.0f}"), o.residual_um, right=True)
                _set(ch, CC["Residual / σ"], _num(o.normalized, "{:.2f}"), o.normalized, right=True)
                if o.used:
                    _judge(ch, CC["Judgement"], o.test)
        t.setSortingEnabled(True)
        _fit_columns(t)
        c = tables.test_counts(doc)["cones"]
        self.rg_cone_note.setText(f"{len(rows)} cones."
                                  + (f" Leave-one-out ({self._rg_check_words()}): {_suspects(c)} of {c['tested']} "
                                     "observations tested."
                                     if c["tested"] else "") + " Select a row to see where it is.")
        self.rg_tabs.setTabText(1, f"Cones ({len(rows)})")

    def _rg_fill_stickers(self) -> None:
        if self.rg_photo_tree is None:
            return
        root = self.win.project_root
        points = res = None
        parts = []
        if root is not None:
            try:
                points, res = load_photogrammetry(root), load_matches(root)
            except (OSError, ValueError) as e:
                parts.append(f"photogrammetry: {e}")
        doc = self._rg_tested_doc() or {}
        markers = self._rg_markers()
        rows, unmatched = tables.sticker_rows(doc, markers, points, res, tables.marker_positions(doc, markers))
        self.rg_photo_summary.setText("  ".join(parts + self._rg_stickers_summary(doc, points, res, bool(parts))))
        t = self.rg_photo_tree
        t.setSortingEnabled(False)
        t.clear()
        for row in rows:
            self._rg_sticker_item(t, row)
        if unmatched:
            self._rg_unmatched_items(t, unmatched)
        t.setSortingEnabled(True)
        _fit_columns(t)
        n_match = 0 if res is None else len(res.used_pairs())
        self.rg_tabs.setTabText(2, f"Stickers · photogrammetry ({len(rows)}, {n_match} matched)")

    def _rg_stickers_summary(self, doc: dict, points, res, failed: bool) -> list[str]:
        """The Stickers tab's summary: the photogrammetry points, the matches, how the adjustment used them,
        the leave-one-out tests. ``failed``: reading the photogrammetry failed (already said)."""
        parts = []
        if points is None and not failed:
            parts.append("No photogrammetry points (Import CSV…).")
        elif points is not None:
            # the same lines as `cloudet photogrammetry import` prints, from the saved points
            box = (self.rg_inputs or {}).get("photogrammetry_sigma_mm")
            lines = describe_photogrammetry(points.points, default_sigma_mm=None if box is None else box.value())
            parts.append(lines[0] + ".")
            parts += [f"⚠ {w.removeprefix('warning: ')}" for w in lines[1:]]
        if res is not None:
            used = res.used_pairs()
            parts.append(f"{len(used)} matched (RMS {res.rms_mm * 1e3:.0f} µm, max {res.max_mm * 1e3:.0f} µm; "
                         f"{len(res.unmatched_photo)} points and {len(res.unmatched_markers)} stickers not matched).")
            parts += [f"⚠ {w}" for w in res.warnings[:4]]
            if len(res.warnings) > 4:
                parts.append(f"… {len(res.warnings) - 4} more warning(s)")
        ph = doc.get("photogrammetry") or {}
        if ph.get("unused") and not ph.get("points"):
            parts.append(f"Adjusted without photogrammetry: none of its {len(ph['unused'])} matched points is on "
                         "a sticker a scan observes.")
        elif ph:
            std = ph.get("std", {})
            sim = ph.get("similarity", {})
            if (doc.get("reference") or {}).get("kind") == PHOTO_REFERENCE:
                parts.append("Adjusted in the photogrammetry frame: its transform held at none.")
            else:
                parts.append(f"Adjusted: scale {sim.get('scale', 1.0):.6f}"
                             + (f" ±{std['scale_ppm']:.0f} ppm" if std.get("scale_ppm") is not None else " (held)")
                             + f", rotation ±{std.get('rotation_urad', 0):.0f} µrad, translation "
                               f"±{std.get('translation_mm', 0) * 1e3:.0f} µm.")
        counts = tables.test_counts(doc)
        cp, cs = counts["photogrammetry"], counts["stickers"]
        if cp["tested"] or cs["tested"]:
            parts.append(f"Leave-one-out ({self._rg_check_words()}): "
                         f"{_suspects(cp)} of {cp['tested']} photogrammetry points"
                         + (f"; sticker observations: {_suspects(cs)} of {cs['tested']} tested" if cs["tested"] else "")
                         + " (sort by Judgement; double-click a row to exclude its pair).")
        return parts

    def _rg_sticker_item(self, t, row) -> None:
        """A sticker's row (its photogrammetry point, the largest residuals) and one child per scan seeing it."""
        top = _TreeItem(t)
        top.setData(0, Qt.UserRole, ("sticker", row.name, None))
        used = [o for o in row.obs if o.used]
        p = row.photo
        excluded = p is not None and p.state == "excluded"
        _set(top, SC["Sticker"], row.name)
        _set(top, SC["Seen by"], ", ".join(o.scan for o in row.obs), len(row.obs))
        n = _largest(o.normal_um for o in used)
        tg = _largest(o.tangent_um for o in used)
        _set(top, SC["Residual normal µm"], _num(n, "{:+.0f}"), n, right=True)
        _set(top, SC["Residual in face µm"], _num(tg, "{:.0f}"), tg, right=True)
        if p is not None:
            top.setData(0, PHOTO_ROLE, p.name)
            _set(top, SC["Photogrammetry point"], p.name, grey=excluded)
            _set(top, SC["Distance at match µm"], _num(p.distance_um, "{:.0f}"), p.distance_um, grey=excluded, right=True)
            _set(top, SC["Photogrammetry residual normal µm"], _num(p.normal_um, "{:+.0f}"), p.normal_um, grey=excluded, right=True)
            _set(top, SC["Photogrammetry residual in face µm"], _num(p.tangent_um, "{:.0f}"), p.tangent_um, grey=excluded, right=True)
            _set(top, SC["State"], p.state, grey=excluded)
            size = (None if p.normal_um is None or p.tangent_um is None
                    else float(np.hypot(p.normal_um, p.tangent_um)))
            _set(top, SC["|Residual| µm"], _num(size, "{:.0f}"), size, grey=excluded, right=True)
            if not excluded:
                _judge(top, SC["Judgement"], p.test)
        for o in row.obs:
            ch = _TreeItem(top)
            ch.setData(0, Qt.UserRole, ("sticker", row.name, o.scan))
            _set(ch, SC["Sticker"], o.scan, grey=not o.used, tip="This scan's observation of the sticker")
            if p is not None:
                ch.setData(0, PHOTO_ROLE, p.name)
            _set(ch, SC["Seen by"], o.scan + ("" if o.used else " (not used)"), grey=not o.used)
            _set(ch, SC["Residual normal µm"], _num(o.normal_um, "{:+.0f}"), o.normal_um, right=True)
            _set(ch, SC["Residual in face µm"], _num(o.tangent_um, "{:.0f}"), o.tangent_um, right=True)
            _set(ch, SC["|Residual| µm"], _num(o.residual_um if o.used else None, "{:.0f}"), o.residual_um,
                 right=True)
            if o.used:
                _judge(ch, SC["Judgement"], o.test)

    def _rg_unmatched_items(self, t, unmatched) -> None:
        """The photogrammetry points no sticker was paired with, under one "Unmatched" row."""
        grp = _TreeItem(t)
        grp.setData(0, LAST_ROLE, True)
        grp.setData(0, Qt.UserRole, ("unmatched", None, None))
        tip = (f"{len(unmatched)} photogrammetry points no sticker was paired with (open: each point under "
               "Photo point, the nearest sticker under Sticker, their distance under Match dist.).")
        _set(grp, SC["Sticker"], "Unmatched", tip=tip)  # short: the first column stays narrow at 1240 px
        _set(grp, SC["Photogrammetry point"], f"{len(unmatched)} point{'' if len(unmatched) == 1 else 's'}", len(unmatched), tip=tip)
        f = QFont()
        f.setItalic(True)
        grp.setFont(0, f)
        for u in unmatched:
            ch = _TreeItem(grp)
            ch.setData(0, Qt.UserRole, ("unmatched", u.nearest, u.name))
            _set(ch, SC["Sticker"], u.nearest or "", tip="The nearest sticker")
            _set(ch, SC["Photogrammetry point"], u.name)
            d = None if u.distance_mm is None else u.distance_mm * 1e3
            _set(ch, SC["Distance at match µm"], _num(d, "{:.0f}"), d, right=True, tip="Distance to the nearest sticker")

    def _rg_fill_summary(self) -> None:
        doc = self.win.registration_doc
        if doc is None:
            self.rg_summary.setText("Not adjusted yet.")
            return
        cls = " · ".join(
            f"{CLASS_WORDS.get(k, k)} {np.sqrt(c['variance_factor']):.2f}"
            for k, c in doc.get("classes", {}).items() if np.isfinite(c.get("variance_factor", np.nan))
        )
        conv = "  NOT CONVERGED" if not doc.get("converged", True) else ""
        text = (f"Last adjustment {_when(doc)} ({reference_text(doc)}) with {kinds_text(doc)}{_left_out(doc)}: "
                f"√VF {cls}{conv}")
        if doc.get("params") and self._rg_changed_since(doc["params"]):
            text += "  (settings changed since; Adjust again)"
        state = self._rg_check_state()
        if state == "old":
            made = (self._rg_loo.get("adjustment_created") or "").replace("T", " ")[:16]
            text += (f"  Check: OLD, made for an earlier adjustment{f' ({made})' if made else ''}; "
                     "the judgements marked (old) are its. Press Check again.")
        elif state == "exact":
            text += "  Check: done for this adjustment."
        self.rg_summary.setText(text)
        self.rg_summary.setToolTip("√VF: the factor each kind's stated noise would need (1 = as stated).")

    # ------------------------------------------------------------------ rows → the 3D view

    def _rg_tab_changed(self) -> None:
        for w in (self.rg_scan_table, self.rg_cone_tree, self.rg_photo_tree, self.rg_edge_table):
            w.blockSignals(True)
            w.clearSelection()
            w.blockSignals(False)
        self._rg_unfocus()

    def _rg_unfocus(self) -> None:
        self.win.review_panel.show_focus(None)

    def _rg_selection_changed(self) -> None:
        """A row selected: where it is, in the main 3D view; nothing selected: the view as it was."""
        self.win.review_panel.show_focus(self.focus_of_selection())

    def focus_of_selection(self) -> dict | None:
        """What the selected row of the current tab shows in 3D (``ReviewPanel.show_focus``'s spec), or None:
        ``scans`` to show, ``points`` [(xyz, colour, label)], ``lines`` [(a, b)], ``fit`` ("scans", "overlap"
        or "points": what the camera takes in), ``label``."""
        page = self.rg_tabs.currentIndex() if self.rg_tabs is not None else -1
        doc = self.win.registration_doc or {}
        if page in (0, 3):
            t = self.rg_scan_table if page == 0 else self.rg_edge_table
            rows = t.selectionModel().selectedRows() if t.selectionModel() else []
            if not rows:
                return None
            key = t.item(rows[0].row(), 0).data(Qt.UserRole)
            if page == 0:
                return {"scans": [key], "points": [], "lines": [], "fit": "scans", "label": key}
            return {"scans": list(key), "points": [], "lines": [], "fit": "overlap", "label": f"{key[0]} – {key[1]}"}
        t = self.rg_cone_tree if page == 1 else self.rg_photo_tree
        items = t.selectedItems()
        if not items:
            return None
        kind, name, scan = items[0].data(0, Qt.UserRole) or (None, None, None)
        if kind == "unmatched" and scan is None:
            return None  # the group's row
        markers = self._rg_markers()
        pos = tables.marker_positions(doc, markers)
        seen = sorted({o.scan for o in (markers.used() if markers is not None else []) if o.marker == name})
        scans = [scan] if scan and kind != "unmatched" else seen
        if kind == "cone":
            pts = [(pos[name], CONE_COLOUR, name)] if name in pos else []
            return {"scans": scans, "points": pts, "lines": [], "fit": "points", "label": name}
        photo_name = scan if kind == "unmatched" else items[0].data(0, PHOTO_ROLE)
        pts, lines = [], []
        if name in pos:
            pts.append((pos[name], STICKER_COLOUR, name))
        if photo_name:
            try:
                points, res = load_photogrammetry(self.win.project_root), load_matches(self.win.project_root)
            except (OSError, ValueError):
                points = res = None
            ppos = tables.photo_positions(doc, points, res)
            if photo_name in ppos:
                pts.append((ppos[photo_name], PHOTO_COLOUR, photo_name))
                if name in pos:
                    lines.append((pos[name], ppos[photo_name]))
        return {"scans": scans, "points": pts, "lines": lines, "fit": "points", "label": name or photo_name}

    # ------------------------------------------------------------------ actions

    def _rg_compute(self, *, force: bool = False, wait: bool = False) -> None:
        if self._rg_worker is not None:
            return
        params = self._rg_save_params(self._rg_params())  # what is saved is what is used
        worker = _EdgeWorker(self.win.project_root, params, force, self.win)
        worker.progress.connect(self._rg_on_progress)
        worker.finished_ok.connect(self._rg_on_edges)
        worker.failed.connect(self._rg_on_failed)
        self._rg_worker = worker
        self.rg_progress.setValue(0)
        self.rg_progress.setFormat("starting …")
        self._rg_sync_buttons()
        worker.start()
        if wait:
            worker.wait()

    def _rg_cancel(self) -> None:
        if self._rg_worker is not None:
            self._rg_worker.stop()
            self.rg_progress.setFormat("cancelling …")

    def _rg_on_progress(self, msg: str, frac: float) -> None:
        self.rg_progress.setValue(int(1000 * max(0.0, min(1.0, frac))))
        self.rg_progress.setFormat(f"{msg}  (%p%)")

    def _rg_done(self) -> None:
        if self._rg_worker is not None:
            self._rg_worker.wait()
            self._rg_worker.deleteLater()
        self._rg_worker = None
        self._rg_sync_buttons()

    def _rg_finish_later(self, fn, *args) -> bool:
        """A worker's end arriving inside another action's pump (its processEvents) waits until that
        action is over: the handlers reload state the action is in the middle of."""
        if self.win.pumping:
            QTimer.singleShot(50, self.win, lambda: fn(*args))
            return True
        return False

    def _rg_finish(self) -> bool:
        """End the worker; False when its project is no longer the one open (its result is dropped:
        it was saved, if at all, in its own project)."""
        w = self._rg_worker
        same = w is None or w.root == self.win.project_root
        self._rg_done()
        if not same:
            self.win.status("a computation of the project closed meanwhile ended: its result is not shown here")
        return same

    def _rg_on_edges(self, edges: EdgeSet) -> None:
        if self._rg_finish_later(self._rg_on_edges, edges):
            return
        cancelled = self._rg_worker is not None and self._rg_worker.cancel
        if not self._rg_finish():
            return
        self._rg_edges = edges
        self._rg_fill_edges()
        params = self._rg_params()
        n_ok = sum(1 for r in edges.records.values() if edge_acceptance(r, params, self._rg_exclusions)[0])
        self.win.status(
            f"edges {'cancelled; kept' if cancelled else 'done:'} {len(edges.records)} pairs, "
            f"{n_ok} usable — press Adjust"
        )

    def _rg_on_failed(self, msg: str) -> None:
        if self._rg_finish_later(self._rg_on_failed, msg):
            return
        what = "Check" if isinstance(self._rg_worker, _CheckWorker) else "Compute edges"
        if not self._rg_finish():
            return
        self.rg_summary.setText(f"{what} failed: {msg}")
        self.win.status(f"error: {msg}")

    def _rg_check(self, *, wait: bool = False) -> None:
        if self._rg_worker is not None or self.win.registration_doc is None:
            return
        worker = _CheckWorker(self.win.project_root, self._rg_params(), self.win)
        worker.progress.connect(self._rg_on_progress)
        worker.finished_ok.connect(self._rg_on_checked)
        worker.failed.connect(self._rg_on_failed)
        self._rg_worker = worker
        self.rg_progress.setValue(0)
        self.rg_progress.setFormat("checking …")
        self._rg_sync_buttons()
        worker.start()
        if wait:
            worker.wait()

    def _rg_on_checked(self, res) -> None:
        if self._rg_finish_later(self._rg_on_checked, res):
            return
        if not self._rg_finish():
            return
        if res is None:
            self.win.status("check cancelled: nothing saved")
            return
        # the adjustment is unchanged: only its judgements are new
        self._rg_loo = load_leave_one_out(self.win.project_root, self.win.registration_doc, old=True)
        self._rg_fill_cones()
        self._rg_fill_stickers()
        self._rg_fill_edges()
        self._rg_fill_summary()
        self._rg_sync_buttons()
        c = tables.test_counts(self._rg_tested_doc())
        self.win.status("checked (each observation left out, adjusted again): photogrammetry "
                         f"{_suspects(c['photogrammetry'])}, cones {_suspects(c['cones'])}, "
                         f"stickers {_suspects(c['stickers'])}, ICP edges {_suspects(c['edges'])}")

    def _rg_adjust(self) -> None:
        params = self._rg_save_params(self._rg_params())  # what is saved is what is used
        edges = self._rg_edges if self._rg_edges is not None else EdgeSet()
        try:
            try:
                res = adjust_project(self.win.project_root, params, edges)
            except UndeterminedScans as e:
                if not self._rg_ask_leave_out(e.scans, params):
                    self.rg_summary.setText(f"Not adjusted: with {kinds_text({'used_observations': observation_kinds(params)})} "
                                            f"the positions of {', '.join(e.scans)} are not determined.")
                    self.win.status("not adjusted: some scans are not determined by the observations used")
                    return
                res = adjust_project(self.win.project_root, params, edges, exclude=e.scans)
        except (ValueError, OSError) as e:
            self.reload_registration()  # what is on the disk now (a failed save was undone)
            self.rg_summary.setText(f"Adjustment failed: {e}")
            self.win.status(f"adjustment failed: {e}")
            return
        self.reload_registration()
        n_used = sum(1 for ok, _ in res.edge_status.values() if ok)
        n_obs = len(res.adjustment.observations)
        note = ("; hand-entered markers not exported yet are not used (Export markers…)"
                if self.win.scans_panel.markers_unexported() else "")
        left = f"; left out (no position): {', '.join(res.excluded)}" if res.excluded else ""
        counts = tables.test_counts(self.win.registration_doc)
        c, ce = counts["photogrammetry"], counts["edges"]
        sus = f"; photogrammetry: {_suspects(c)}" if c["tested"] else ""
        sus += f"; ICP edges: {_suspects(ce)}" if ce["tested"] else ""
        sus += " (quick; Check for the exact test)" if sus else ""
        self.win.status(f"adjusted {len(res.adjustment.scans)} scans from {n_obs} marker observations "
                         f"and {n_used} edges{left}{sus}{note}")

    def _rg_ask_leave_out(self, scans, params) -> bool:
        """Ask whether to adjust without the scans the observations used leave undetermined."""
        box = QMessageBox(self.win)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Scans not determined")
        box.setText(f"With {kinds_text({'used_observations': observation_kinds(params)})}, the positions of "
                    f"{', '.join(scans)} are not determined (nothing links them to the reference, "
                    "or too weakly).")
        box.setInformativeText("Adjust without them? They get no position in this result "
                               "(the scan table and Review say so). Nothing has been written yet.")
        go = box.addButton("Adjust without them", QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(go)
        box.exec()
        return box.clickedButton() is go

    def _rg_restore(self) -> None:
        try:
            doc = restore_previous(self.win.project_root)
        finally:
            self.reload_registration()  # what is on the disk, restored or not
        self.win.status(f"restored the adjustment of {_when(doc)} ({kinds_text(doc)}); "
                         "the one replaced is kept as previous")


def _suspects(c: dict) -> str:
    n = c["strong"] + c["suspect"]
    if not n:
        return "none suspect"
    return f"{n} suspect" + (f" ({c['strong']} strongly)" if c["strong"] else "")


def _when(doc: dict) -> str:
    return doc.get("created", "").replace("T", " ")[:16]


def _left_out(doc: dict) -> str:
    left = doc.get("excluded_scans") or []
    return f"; left out: {', '.join(left)}" if left else ""
