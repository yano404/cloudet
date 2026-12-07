"""Measure's Browser (stage 4): the groups as the single-scan Browser had them (f1682aa), for groups taken on
every registered scan at once.

* Above the tabs, Mark's PICK and DEPTH cards as one row (Mode New / Append, Only active, < depth >; stage 5).
* Tab **Groups** (first): the GROUPS tree with the columns name, geometry, points, quality. A row per group G0, G1… (numbered through the project; a group is
  one face over the scans P picked it on); its children are its planes p0, p1…: p0 the group's scan planes
  (and its photogrammetry plane) merged, p1, p2… made by refitting a part of it (a rectangle on the Residuals
  map). After Fit, a plane's row has its merged plane (n, d in the registered frame) and its 1σ, the χ²
  verdict and the pick warnings (⚠). Changes are kept until Save All (*): picks, merges, deletions, renames
  (double-click), scans left out, new planes, surface error and LLP; Fit uses them before (D95). Under the tree f1682aa's
  buttons in two rows: Fit, Fit All, Merge, Delete / Load All, Clear, From stickers…, Save All. Then the FIT
  card: the selected group's scans (uncheck one to leave its pick out of this group), surface error and the LLP use, the
  stickers of its photogrammetry plane (D96).
* The view coloured by plane (each plane in its colour, the tree's swatches; the clouds grey) or by scan (the
  Scans tab's colours): the choice in the tabs' corner.
* Tab **Scans**: the scans overlaid in the registered frame (Register's list).

Register's names (faces.json names whose planes are all Mark's, e.g. floor28) are not shown here; the file
keeps them. Keys as in Mark: P, < >, F, M, V, Backspace, Ctrl+S. Storage: each scan's Measure group of the
name (its planes p0, p1… as the group's planes) and :mod:`cloudet.registration.named_faces` (the names,
their scans left out and their planes p1…: settings "excluded_scans", "planes"; D91).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.ui.constants import GROUP_COLORS
from cloudet.ui.errors import UserError

LAYER_ACTOR = "faces_layer"
SELECTED_COLOUR = "#e6194b"
MAX_LAYER_POINTS = 60_000  # the selected group, drawn
WARN_COLOUR = "#b45309"
_G_NAME = re.compile(r"^G(\d+)$")
COLOUR_PLANES = "planes"  # the view: each plane's points in its colour (f1682aa), the clouds grey
COLOUR_SCANS = "scans"  # the view: each scan in its colour (the Scans tab)
CLOUD_GREY = "#b8b8b8"
SHOWN_PLANE_POINTS = 20_000  # each saved plane's points read to be shown (thinned; Fit reads all of them)
MAX_PLANES_POINTS = 240_000  # every plane's points drawn (colour by plane): thinned to this many in all
# the planes' colours (f1682aa's group colours, without their grey: the clouds are grey), then a few more
PLANE_COLOURS = tuple(c for c in GROUP_COLORS if len(set(c)) > 1) + ((0.55, 0.34, 0.29), (0.89, 0.47, 0.76),
                                                                      (0.50, 0.70, 0.10))


def plane_colour(i: int) -> QColor:
    c = PLANE_COLOURS[i % len(PLANE_COLOURS)]
    return QColor.fromRgbF(float(c[0]), float(c[1]), float(c[2]))


def _rgb(hex_colour: str) -> np.ndarray:
    h = hex_colour.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.uint8)


def _group_signature(root: Path, scan: str) -> tuple:
    """The scan's group files in both phases (names, sizes, mtimes): what its planes are read from."""
    from cloudet.project.osfiles import glob_files
    from cloudet.registration.multiscan import phase_dir

    sig = []
    for ph in ("register", "measure"):
        d = phase_dir(root, scan, ph) / "groups"
        if d.is_dir():
            for f in sorted(glob_files(d, "group_*.json")):  # OS files (._*) left out
                st = f.stat()
                sig.append((ph, f.name, st.st_size, st.st_mtime_ns))
    return tuple(sig)


class FacesPanel:
    """Measure's Browser: the groups over the scans (Groups tab), the overlaid scans (Scans tab), f1682aa's
    actions."""

    box = None
    tabs = None
    tree = None
    count_label = None
    delta_spin = None
    llp_combo = None
    scan_checks = None
    stickers_label = None
    stickers_dialog = None
    sticker_tree = None
    sticker_label = None
    fit_btn = None
    fit_all_btn = None
    merge_btn = None
    delete_btn = None
    load_all_btn = None
    clear_btn = None
    stickers_btn = None
    save_all_btn = None
    buttons = ()  # the buttons under the tree, in their order (f1682aa's, then Stickers…, Save All)
    fit_card = None
    fit_reason = None
    colour_combo = None
    pick_row = None
    depth_text = None

    def __init__(self, win):
        self.win = win
        self.faces = None  # NamedFaces as on disk
        self.planes: dict = {}  # (scan, phase, group, plane_index) -> (FacePlane, quality with points)
        self._signatures: dict = {}
        self._read_keys: dict = {}  # scan -> the planes read for it (refresh reads again when the names need others)
        self.pending: dict = {}  # name -> {scan: PickMember}: picked, joined or merged, not saved yet
        self.pending_settings: dict = {}  # name -> settings a merge gives it (its stickers), written at Save All
        self.deleted: set = set()  # saved groups deleted, not written until Save All (as Mark's groups; D87)
        self.renames: dict = {}  # saved name -> its new name, written at Save All
        self.excluded: dict = {}  # name -> the scans left out of it (as it will be saved), written at Save All
        self.new_planes: dict = {}  # name -> {k: {"members": {scan: plane entry}, "stickers": [...]}} (p1, p2…)
        self.dropped_planes: dict = {}  # name -> saved planes k ≥ 1 deleted, written at Save All
        self.edits: dict = {}  # name -> its surface error / LLP set in the FIT card, written at Save All (Fit uses them; D96)
        self.fits: dict = {}  # (name, k) -> the merged plane's record (after Fit), with the inputs it was of;
        # read through fit_of: a fit of other inputs than the group's now is not shown nor used (review of stage 5)
        # (name, its members before the last P — None for a new group —, "new" | "join"): what < > replace; kept
        # past Save All, as Mark's < > replace the last group made even when it is saved
        self._undo = None
        self.selected_name = None
        self.selected_plane = 0
        self.cleared = False  # Clear: the saved groups not shown until Load All (nothing written)
        self._layer_key = None
        self._layer_refs: list = []  # what the layer's key refers to (kept alive with it)
        self._layer_parts: dict = {}  # (scan, token ids, thinned to, pose id) -> (token, registered points)
        self._filling = False
        self._project = None  # the project the unsaved groups belong to (Add scans keeps them; review 3)
        self._points_cache: dict = {}  # (scan, name, signature) -> (local points, source indices)
        self.plane_colours: dict = {}  # (name, k) -> QColor: each plane's colour in the view and the tree

    # ------------------------------------------------------------------ the Browser

    def build_browser(self, layout) -> None:
        """Measure's (and Register's) part of the Browser: one row for the pick (Mode, Show only active, < depth >),
        the Groups and Scans tabs (Register shows Scans only), the colouring of the view in the tabs' corner."""
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(self._build_pick_row())
        tabs = QTabWidget()
        groups = QWidget()
        fl = QVBoxLayout(groups)
        fl.setContentsMargins(0, 4, 0, 0)
        fl.setSpacing(4)
        hdr = QHBoxLayout()
        title = QLabel("GROUPS")
        title.setObjectName("sectionTitle")
        hdr.addWidget(title)
        hdr.addStretch()
        self.count_label = QLabel("0")
        self.count_label.setObjectName("muted")
        hdr.addWidget(self.count_label)
        fl.addLayout(hdr)
        t = QTreeWidget()
        t.setHeaderLabels(["name", "geometry", "points", "quality"])  # f1682aa's GROUPS columns
        t.setColumnWidth(0, 100)
        t.setColumnWidth(1, 220)
        t.setAlternatingRowColors(True)
        t.setSelectionMode(QAbstractItemView.ExtendedSelection)  # Merge: Ctrl/Shift+click
        t.setToolTip("Groups over the scans (* not saved yet); their planes p0 (merged), p1… (refitted parts), each "
                     "in its colour in the view. Planes: n, d (registered frame) after Fit. Double-click a name to "
                     "rename")
        t.itemChanged.connect(lambda item, col: self.win.guard(lambda: self._item_renamed(item, col), busy=False))
        t.currentItemChanged.connect(lambda cur, _prev: self.win.guard(lambda: self._on_select(cur), busy=False))
        fl.addWidget(t, stretch=1)
        self.tree = t
        grid = QGridLayout()
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(4)
        specs = (  # f1682aa's order: Fit, Fit All, Merge, Delete / Load All, Clear; then From stickers…, Save All
            ("fit_btn", "Fit", "primaryBtn", self.fit_selected,
             "The selected group's planes merged over its scans (and its photogrammetry): 1σ and χ² (key F; "
             "saved or not)", True),
            ("fit_all_btn", "Fit All", "secondaryBtn", self.fit_all, "Every group's planes merged", True),
            ("merge_btn", "Merge", "secondaryBtn", self.merge_selected,
             "Two or more selected groups (Ctrl/Shift+click) made one group: one face (written at Save All)", True),
            ("delete_btn", "Delete", "dangerBtn", self.delete_selected,
             "Delete the selected plane (p1…), or the group if its row (or p0) is selected — written at Save All. "
             "Backspace does the same. Double-click a name to rename", True),
            ("load_all_btn", "Load All", "secondaryBtn", self.load_all,
             "Read the saved groups again (changes not saved are dropped, asked first)", True),
            ("clear_btn", "Clear", "dangerBtn", self.clear_all,
             "Empty the tree (nothing is deleted from the project; Load All shows the saved groups again)", True),
            ("stickers_btn", "From stickers…", "secondaryBtn", self.open_stickers,
             "From stickers: groups from the photogrammetry's sticker groups (Extract / Extract all)", False),
            ("save_all_btn", "Save All", "primaryBtn", self.save_pending, "Write the changes not saved yet (Ctrl+S)",
             True),
        )
        btns = []
        for k, (attr, text, obj, fn, tip, busy) in enumerate(specs):
            b = QPushButton(text)
            b.setObjectName(obj)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, f=fn, bz=busy: self.win.guard(f, busy=bz))
            grid.addWidget(b, k // 4, k % 4)
            setattr(self, attr, b)
            btns.append(b)
        fl.addLayout(grid)
        self.buttons = tuple(btns)
        fl.addWidget(self._build_fit_card())
        tabs.addTab(groups, "Groups")
        scans = QWidget()
        sl = QVBoxLayout(scans)
        sl.setContentsMargins(0, 4, 0, 0)
        tabs.addTab(scans, "Scans")
        self.win.review_panel.build_scan_list(sl)
        # Register's Objects and Reference points, before Scans (layout design R1)
        self.win.register_browser_panel.build_tabs(tabs, tabs.indexOf(scans))
        self.scans_page = scans
        tabs.setCornerWidget(self._build_colour_choice(), Qt.TopRightCorner)
        lay.addWidget(tabs, 1)
        layout.addWidget(box, 1)
        box.setVisible(False)
        self.box, self.tabs = box, tabs
        self._build_stickers_dialog()

    def _build_pick_row(self) -> QWidget:
        """Mark's PICK and DEPTH cards in one row (Measure): Mode New / Append (M), Show only active (V), < depth >
        (the face pick's surfaces on the view ray). The window's controls stay the cards' (Mark's); these follow
        them."""
        from PySide6.QtWidgets import QButtonGroup, QCheckBox

        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(4)
        badge = QLabel(" P ")
        badge.setStyleSheet("border: 1px solid palette(mid); border-radius: 4px; font-weight: 600;")
        badge.setToolTip("Hover the 3D view and press P on a face: a group over the shown scans")
        rl.addWidget(badge)
        self.new_cb = QCheckBox("New")
        self.append_cb = QCheckBox("Append")
        grp = QButtonGroup(row)
        grp.setExclusive(True)
        grp.addButton(self.new_cb)
        grp.addButton(self.append_cb)
        self.new_cb.setChecked(not self.win.append_cb.isChecked())
        self.append_cb.setChecked(self.win.append_cb.isChecked())
        self.new_cb.setToolTip("P makes a new group (key M toggles)")
        self.append_cb.setToolTip("P adds the pick to the selected group (key M toggles)")
        self.append_cb.toggled.connect(lambda on: self.win.append_cb.setChecked(on))
        self.win.append_cb.toggled.connect(lambda on: (self.append_cb.setChecked(on), self.new_cb.setChecked(not on)))
        rl.addWidget(self.new_cb)
        rl.addWidget(self.append_cb)
        self.solo_cb = QCheckBox("Only active")
        self.solo_cb.setToolTip("Show only the selected group (key V)")
        self.solo_cb.setChecked(self.win.solo_cb.isChecked())
        self.solo_cb.toggled.connect(lambda on: self.win.solo_cb.setChecked(on))
        self.win.solo_cb.toggled.connect(lambda on: self.solo_cb.setChecked(on))
        rl.addWidget(self.solo_cb)
        rl.addStretch(1)
        self.depth_prev = QPushButton("<")
        self.depth_next = QPushButton(">")
        self.depth_text = QLabel("— / —")
        self.depth_text.setAlignment(Qt.AlignCenter)
        self.depth_text.setMinimumWidth(40)
        self.depth_text.setToolTip("The face pick's surface on the view ray (nearer <, farther >)")
        for b, d, tip in ((self.depth_prev, -1, "Nearer surface on the view ray (key <)"),
                          (self.depth_next, +1, "Farther surface on the view ray (key >)")):
            b.setObjectName("depthArrow")
            b.setFixedWidth(28)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, dd=d: self.win.guard(lambda: self.win.review_panel.cycle(dd), busy=False))
        rl.addWidget(self.depth_prev)
        rl.addWidget(self.depth_text)
        rl.addWidget(self.depth_next)
        self.pick_row = row
        self.sync_depth(0, 0)
        return row

    def sync_depth(self, n: int, i: int) -> None:
        """The pick row's < depth > as the face pick's candidates are (``n`` surfaces, the ``i``-th taken)."""
        if self.depth_text is None:
            return
        self.depth_text.setText(f"{i + 1} / {n}" if n else "— / —")
        self.depth_prev.setEnabled(n > 1 and i > 0)
        self.depth_next.setEnabled(n > 1 and i < n - 1)

    def _build_colour_choice(self) -> QWidget:
        """The view's colouring: by plane (each group's planes p0, p1… in their colours, as f1682aa's groups;
        the default) or by scan (the Scans tab's colours)."""
        combo = QComboBox()
        combo.addItem("Colour: planes", COLOUR_PLANES)
        combo.addItem("Colour: scans", COLOUR_SCANS)
        combo.setToolTip("The 3D view's colours: each plane's points in its colour (the tree's swatches), the "
                         "clouds grey; or each scan in its colour (the Scans tab)")
        combo.currentIndexChanged.connect(lambda _i: self.win.guard(self._colour_changed, busy=False))
        self.colour_combo = combo
        return combo

    def colour_mode(self) -> str:
        return COLOUR_PLANES if self.colour_combo is None else str(self.colour_combo.currentData())

    def set_colour_mode(self, mode: str) -> None:
        self.colour_combo.setCurrentIndex(max(self.colour_combo.findData(mode), 0))

    def _colour_changed(self) -> None:
        self.fill_tree()
        self.win.view_inputs_changed()

    def _build_fit_card(self) -> QWidget:
        """FIT: what Fit uses for the selected group (as f1682aa's PICK card held the fit kind): its scans (checked:
        in it), surface error and the LLP use, its plane's photogrammetry (the stickers). Changes kept until Save All; Fit uses
        them before (D96). Greyed with the reason when there is nothing to set."""
        from cloudet.ui.widgets import make_collapsible_card

        card, rl = make_collapsible_card("FIT")
        rl.setSpacing(3)
        self.fit_reason = QLabel("Select a group to set what its Fit uses.")
        self.fit_reason.setObjectName("muted")
        self.fit_reason.setWordWrap(True)
        rl.addWidget(self.fit_reason)
        lst = QListWidget()
        lst.setMaximumHeight(52)  # three rows; it scrolls (the tree keeps its height at 700 px)
        lst.setToolTip("The group's scans: uncheck one to leave its pick out of this group (Fit uses it at once; "
                       "written at Save All; the other groups keep theirs)")
        lst.itemChanged.connect(lambda item: self.win.guard(lambda: self._scan_checked(item), busy=False))
        rl.addWidget(lst)
        self.scan_checks = lst
        sr = QHBoxLayout()
        sr.addWidget(QLabel("Error of the face (1σ) µm"))
        self.delta_spin = QDoubleSpinBox()
        self.delta_spin.setRange(0.0, 1000.0)
        self.delta_spin.setDecimals(0)
        self.delta_spin.setValue(85.0)
        self.delta_spin.setKeyboardTracking(False)
        self.delta_spin.setToolTip("The selected group's LLP offset error (1σ); Fit uses it at once, "
                                   "Save All writes it")
        self.delta_spin.setMinimumWidth(self.delta_spin.sizeHint().width())
        self.delta_spin.valueChanged.connect(lambda _v: self.win.guard(self._settings_edited, busy=False))
        sr.addWidget(self.delta_spin)
        sr.addWidget(QLabel("LLP"))
        self.llp_combo = QComboBox()
        self.llp_combo.addItem("position only", "position")
        self.llp_combo.addItem("full", "full")
        self.llp_combo.setToolTip("position only: each LLP plane's position at its centre (the direction from the "
                                  "photogrammetry plane); full: also its direction. Fit uses it at once, Save All "
                                  "writes it")
        self.llp_combo.currentIndexChanged.connect(lambda _i: self.win.guard(self._settings_edited, busy=False))
        sr.addWidget(self.llp_combo)
        sr.addStretch(1)
        rl.addLayout(sr)
        self.stickers_label = QLabel("")
        self.stickers_label.setObjectName("muted")
        self.stickers_label.setWordWrap(True)
        rl.addWidget(self.stickers_label)
        self.fit_card = card
        return card

    def _build_stickers_dialog(self) -> None:
        dlg = QDialog(self.win)
        dlg.setWindowTitle("Faces from stickers")
        lay = QVBoxLayout(dlg)
        self.sticker_tree = QTreeWidget()
        self.sticker_tree.setColumnCount(3)
        self.sticker_tree.setHeaderLabels(["group / sticker", "face name", "scans"])
        self.sticker_tree.header().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.sticker_tree.setToolTip("Each group's stickers (uncheck one to leave it out); the face name can be "
                                     "edited (double-click). Extract picks the face on every scan from seeds "
                                     "around its stickers and adds their photogrammetry plane to it")
        self.sticker_tree.setMinimumSize(420, 240)
        lay.addWidget(self.sticker_tree)
        row = QHBoxLayout()
        for text, fn, tip in (("Groups", self.fill_sticker_groups, "Read the photogrammetry's sticker groups again"),
                              ("Extract", self.extract_selected, "The selected group's face(s)"),
                              ("Extract all", self.extract_all, "Every group's face(s)")):
            b = QPushButton(text)
            b.setObjectName("primaryBtn" if text == "Extract" else "secondaryBtn")
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, f=fn: self.win.guard(f))
            row.addWidget(b)
        close = QPushButton("Close")
        close.clicked.connect(dlg.hide)
        row.addWidget(close)
        lay.addLayout(row)
        self.sticker_label = QLabel("")
        self.sticker_label.setObjectName("muted")
        self.sticker_label.setWordWrap(True)
        lay.addWidget(self.sticker_label)
        self.stickers_dialog = dlg

    def open_stickers(self) -> None:
        """From stickers…: the sticker groups (read when empty) in their dialog (not modal: the view stays usable)."""
        if not self.sticker_tree.topLevelItemCount():
            self.fill_sticker_groups()
        self.stickers_dialog.show()


    def on_workspace(self, workspace: str) -> None:
        """Measure: the Groups and Scans tabs (Groups first); Register: Objects, Reference points and Scans (Scans
        first, as before); Mark: none."""
        if self.box is None:
            return
        self.box.setVisible(workspace in ("register", "measure"))
        self.pick_row.setVisible(workspace == "measure")
        self.colour_combo.setVisible(workspace == "measure")
        self.tabs.setTabVisible(0, workspace == "measure")
        rb = self.win.register_browser_panel
        for page in (rb.objects_page, rb.refs_page):
            self.tabs.setTabVisible(self.tabs.indexOf(page), workspace == "register")
        self.tabs.setCurrentIndex(0 if workspace == "measure" else self.tabs.indexOf(self.scans_page))
        rb.on_workspace(workspace)
        if workspace == "measure":
            try:
                self.refresh()
            except ValueError as e:  # faces.json unreadable: said, the workspace still switches (review 6)
                self.win.status(f"measure/faces.json cannot be read: {e}")
        elif self.stickers_dialog is not None:
            self.stickers_dialog.hide()

    # ------------------------------------------------------------------ project

    def _drop_unsaved(self) -> None:
        self.pending, self.pending_settings, self.deleted, self.renames = {}, {}, set(), {}
        self.excluded, self.new_planes, self.dropped_planes, self.edits = {}, {}, {}, {}
        self._undo = None

    def sync_project(self) -> None:
        """A project opened or changed: its names; nothing pending carries over."""
        from cloudet.registration.named_faces import NamedFaces, load_faces

        same = self.win.project_root is not None and self._project == Path(self.win.project_root).resolve()
        self.planes, self._signatures, self._points_cache, self._read_keys = {}, {}, {}, {}
        if not same:  # another project (switching asked first): its unsaved groups are not this one's
            self._drop_unsaved()
            self.fits, self.selected_name, self.selected_plane, self.cleared = {}, None, 0, False
        self._project = None if self.win.project_root is None else Path(self.win.project_root).resolve()
        if self.win.project_root is None:
            return
        try:
            self.faces = load_faces(self.win.project_root)
        except ValueError as e:
            self.faces = NamedFaces()
            self.win.status(f"measure/faces.json cannot be read: {e}")
        if self.sticker_tree is not None:
            self.sticker_tree.clear()
        self.fill_tree()
        self.win.view_inputs_changed()

    def refresh(self) -> None:
        """The named faces again from disk, and the planes of their scans whose groups changed (off the UI
        thread); the tree redrawn."""
        from cloudet.registration.named_faces import load_faces, current_planes

        if self.win.project_root is None:
            return
        root = self._root()
        self.faces = load_faces(root)
        keys = self._shown_keys()
        scans = sorted({k[0] for k in keys})
        stale = [s for s in scans if self._signatures.get(s) != _group_signature(root, s)
                 or not {k for k in keys if k[0] == s} <= self._read_keys.get(s, set())]
        if stale:
            self.win.status(f"reading the groups' planes in {', '.join(stale)} ...")
            want = {k for k in keys if k[0] in stale}
            got = self.win.compute_with_pump(lambda: current_planes(root, scans=set(stale), with_points=True,
                                                                    keys=want, thin=SHOWN_PLANE_POINTS))
            self.planes = {k: v for k, v in self.planes.items() if k[0] not in stale}
            self.planes.update(got)
            for s in stale:
                self._signatures[s] = _group_signature(root, s)
                self._read_keys[s] = {k for k in want if k[0] == s}
        self.fill_tree()
        self.win.view_inputs_changed()

    def _shown_keys(self) -> set:
        """The planes the names use (faces.json): their members and the planes p1… of their Measure groups —
        the only planes Measure shows (not every plane of every Mark group; switch_timing.md)."""
        from cloudet.registration.named_faces import face_planes

        keys = set()
        for name, ms in self.faces.faces.items():
            keys |= {m.key for m in ms}
            for k in face_planes(self.faces, name)[1:]:
                rec = (self.faces.setting(name, "planes") or {}).get(str(k)) or {}
                keys |= {(sid, "measure", name, k) for sid in rec.get("scans") or ()}
        return keys

    def _after_names_changed(self, sids, names) -> None:
        for sid in sids:
            self._signatures.pop(sid, None)
        for n in names:
            for key in [k for k in self.fits if k[0] == n]:
                self.fits.pop(key)
        self.refresh()
        self.win.reduction_panel.faces_changed(set(names))

    # ------------------------------------------------------------------ what is shown

    def is_measure_name(self, name: str) -> bool:
        """A name of Measure's tree: one with a Measure plane or stickers (Register's names, all of whose planes
        are Mark's — floor28, rail… — are not shown; D92)."""
        if self.faces is None or name not in self.faces.faces:
            return name in self.pending
        return bool(self.faces.setting(name, "stickers")) or any(m.phase == "measure" for m in self.faces.faces[name])

    def names(self) -> list[str]:
        """The groups' stored names: saved ones (deleted or renamed included; not after Clear), then picked and
        not saved."""
        saved = [] if self.faces is None or self.cleared else [n for n in self.faces.names() if self.is_measure_name(n)]
        return [*saved, *[n for n in self.pending if n not in saved]]

    def shown_name(self, name: str) -> str:
        return self.renames.get(name, name)

    def _saved(self, name: str) -> bool:
        return self.faces is not None and name in self.faces.faces

    def _saved_excluded(self, name: str) -> set:
        return set(self.faces.setting(name, "excluded_scans") or ()) if self._saved(name) else set()

    def excluded_scans(self, name: str) -> set:
        """The scans left out of ``name`` (as Save All will write it)."""
        return set(self.excluded.get(name, self._saved_excluded(name)))

    def changed(self, name: str) -> bool:
        """Whether ``name`` has changes not saved yet."""
        return (name in self.pending or name in self.deleted or name in self.renames or name in self.excluded
                or bool(self.new_planes.get(name)) or bool(self.dropped_planes.get(name))
                or name in self.pending_settings or name in self.edits)

    def unsaved(self) -> list[str]:
        """What Save All would write: groups picked, joined or merged, deleted, renamed, scans left out, planes."""
        out = [f"{self.shown_name(n)} (picked)" for n in self.pending]
        out += [f"{n} (deleted)" for n in sorted(self.deleted)]
        out += [f"{o} → {n} (renamed)" for o, n in self.renames.items() if o not in self.deleted]
        out += [f"{self.shown_name(n)} (scans left out)" for n in self.excluded if n not in self.deleted]
        out += [f"{self.shown_name(n)}/p{k} (new plane)" for n, ps in self.new_planes.items() for k in sorted(ps)]
        out += [f"{self.shown_name(n)}/p{k} (deleted)" for n, ks in self.dropped_planes.items() for k in sorted(ks)]
        out += [f"{self.shown_name(n)} (surface error, LLP)" for n in self.edits if n not in self.deleted and n not in self.pending]
        return out

    def plane_numbers(self, name: str) -> list[int]:
        """The group's planes: p0, the saved p1… (less those deleted), the new ones."""
        from cloudet.registration.named_faces import face_planes

        ks = face_planes(self.faces, name) if self._saved(name) and name not in self.pending else [0]
        ks = [k for k in ks if k not in self.dropped_planes.get(name, ())]
        return sorted(set(ks) | set(self.new_planes.get(name, {})))

    def group_scans(self, name: str) -> list[str]:
        """The scans the group was picked on (left out or not)."""
        if name in self.pending:
            scans = list(self.pending[name])
        elif self._saved(name):
            scans = [m.scan for m in self.faces.faces[name]]
        else:
            scans = []
        return sorted(set(scans))

    def _member_quality(self, name: str, scan: str, k: int = 0) -> dict:
        """One scan's plane k of the group: n_points, mad (µm), its group's point count."""
        if name in self.pending and k == 0:
            pm = self.pending[name].get(scan)
            if pm is None:
                return {}
            return {"n_points": int(pm.plane.get("n_points") or 0), "mad_um": float(pm.plane.get("mad_sigma_mm", 0)) * 1e3,
                    "n_group": len(pm.indices)}
        new = (self.new_planes.get(name, {}).get(k) or {}).get("members", {}).get(scan)
        if new is not None:
            return {"n_points": int(new.get("n_points") or 0), "mad_um": float(new.get("mad_sigma_mm", 0)) * 1e3}
        if not self._saved(name):
            return {}
        if k == 0:
            m = next((m for m in self.faces.faces[name] if m.scan == scan), None)
            key = None if m is None else m.key
        else:
            key = (scan, "measure", name, k)
        q = (self.planes.get(key) or (None, {}))[1]
        if not q:
            return {}
        n = int(q.get("n_points") or 0)
        frac = q.get("inlier_fraction")
        return {"n_points": n, "mad_um": float(q.get("mad_um") or 0), "n_group": int(round(n / frac)) if frac else n}

    def _plane_scans(self, name: str, k: int) -> list[str]:
        """The scans whose plane k is in the group's plane pk (left-out scans excluded)."""
        out = self.excluded_scans(name)
        if k == 0:
            return [s for s in self.group_scans(name) if s not in out]
        new = self.new_planes.get(name, {}).get(k)
        if new is not None:
            return [s for s in sorted(new["members"]) if s not in out]
        rec = (self.faces.setting(name, "planes") or {}).get(str(k)) if self._saved(name) else None
        return [s for s in (rec or {}).get("scans", []) if s not in out]

    def _quality(self, name: str, k: int = 0) -> str:
        fit = self.fit_of(name, k)
        if not fit:
            return "F: fit" + (" · not saved" if self.changed(name) else "")
        if "error" in fit:
            return f"refused: {fit['error']}"[:80]
        sig = (fit.get("sigma") or {}).get("total_mm")
        m = fit.get("merge") or {}
        txt = "" if sig is None else f"1σ {sig * 1e3:.0f} µm"
        if m.get("dof"):
            ok = m.get("one_face", m.get("chi2", 0) <= (m.get("chi2_limit") or float("inf")))
            txt += f" · χ² {m['chi2']:.1f}/{m['dof']} {'PASS' if ok else 'WARN'}"
        txt = txt or "ok"
        return txt + (" · not saved" if fit.get("unsaved") else "")

    def fit_inputs(self, name: str, k: int = 0) -> tuple:
        """What a Fit of ``name``'s plane pk is computed from, by content: its picks not saved, its saved members
        and settings, the files of its scans' groups, its scans left out, surface error / LLP set, its stickers, its planes
        p1… (made or deleted). A fit is shown and used only while these are the same (fit_of)."""
        def plane(e) -> tuple:
            return (int(e.get("n_points") or 0), float(e["d"]), tuple(float(x) for x in e["normal"]))

        pend = self.pending.get(name)
        new = (self.new_planes.get(name) or {}).get(k)
        saved = self._saved(name)
        return (
            None if pend is None else tuple(sorted((sid, len(pm.indices), plane(pm.plane)) for sid, pm in pend.items())),
            repr(self.faces.faces.get(name)) if saved else None,
            repr(sorted((self.faces.settings.get(name) or {}).items())) if saved else None,
            tuple((sid, self._signatures.get(sid)) for sid in self.group_scans(name)),
            tuple(sorted(self.excluded_scans(name))),
            repr(sorted(self.face_settings(name).items())),
            repr(self.pending_settings.get(name)),
            None if new is None else (tuple(sorted((sid, plane(e)) for sid, e in new["members"].items())),
                                      tuple(new.get("stickers") or ())),
            k in self.dropped_planes.get(name, ()),
        )

    def fit_of(self, name: str, k: int = 0) -> dict | None:
        """The fit of ``name``'s plane pk if it is of the group as it is now (else None: F again)."""
        fit = self.fits.get((name, k))
        if fit is None or name in self.deleted or fit.get("inputs") != self.fit_inputs(name, k):
            return None
        return fit

    def _pick_warnings(self, name: str, k: int = 0) -> dict:
        return {s: pc["why"] for s, pc in ((self.fit_of(name, k) or {}).get("pick_check") or {}).items()
                if pc.get("warn")}

    def fill_tree(self) -> None:
        """One row per group (saved, then picked and not saved: *), f1682aa's columns; children: its planes p0,
        p1… (n, d after Fit; their quality)."""
        t = self.tree
        if t is None:
            return
        from cloudet.project.schema import plane_from_json

        self._filling = True
        t.blockSignals(True)
        t.clear()
        select = None
        self.plane_colours = {}
        by_plane = self.colour_mode() == COLOUR_PLANES
        if self.selected_name is not None and self.selected_name not in self.names():  # gone (Load All, Clear…)
            self.selected_name, self.selected_plane = None, 0
        for name in self.names():
            gone = name in self.deleted
            scans = self.group_scans(name)
            out = self.excluded_scans(name)
            used = [s for s in scans if s not in out]
            total = sum(self._member_quality(name, s).get("n_group", 0) for s in used)
            geo = f"{len(used)} scan{'s' if len(used) != 1 else ''}" + (f" ({len(out)} left out)" if out else "")
            mark = " *" if self.changed(name) else ""
            top = QTreeWidgetItem([self.shown_name(name) + mark, geo, f"{total:,}" if total else "",
                                   "deleted (Save All writes it)" if gone else ("not saved" if not self._saved(name)
                                                                                 else "")])
            top.setData(0, Qt.UserRole, ("face", name))
            top.setFlags(top.flags() | Qt.ItemIsEditable)
            if gone:
                f = top.font(0)
                f.setStrikeOut(True)
                top.setFont(0, f)
                for col in range(4):
                    top.setForeground(col, QBrush(QColor("#9e9e9e")))
            if name == self.selected_name:
                f = top.font(0)
                f.setBold(True)
                top.setFont(0, f)
            chosen = top
            for k in self.plane_numbers(name):
                fit = self.fit_of(name, k) or {}
                if fit and "error" not in fit and fit.get("normal") is not None:
                    pl = plane_from_json(fit)
                    n, d = pl.normal, float(pl.d)
                    geom = f"n=({n[0]:+.4f}, {n[1]:+.4f}, {n[2]:+.4f})  d={d:+.3f}"
                else:
                    geom = "Fit (F) for n, d"
                pts = sum(self._member_quality(name, s, k).get("n_points", 0) for s in self._plane_scans(name, k))
                quality = self._quality(name, k)
                warns = self._pick_warnings(name, k)
                if k and k in self.new_planes.get(name, {}) and not fit:
                    quality = "new · F: fit"
                if k in self.dropped_planes.get(name, ()):
                    quality = "deleted (Save All writes it)"
                if warns:
                    quality = "⚠ " + quality
                ch = QTreeWidgetItem([f"p{k}", geom, f"{pts:,}" if pts else "", quality])
                ch.setData(0, Qt.UserRole, ("plane", name, k))
                if not gone:  # its colour in the view (f1682aa's coloured name cell)
                    c = self.plane_colours[(name, k)] = plane_colour(len(self.plane_colours))
                    if by_plane:
                        ch.setBackground(0, QBrush(c))
                        lum = 0.299 * c.redF() + 0.587 * c.greenF() + 0.114 * c.blueF()
                        ch.setForeground(0, QBrush(QColor(0, 0, 0) if lum > 0.55 else QColor(255, 255, 255)))
                ch.setFlags(ch.flags() & ~Qt.ItemIsEditable)
                ch.setToolTip(1, geom)
                if warns:  # the reason under the pointer (D85)
                    ch.setToolTip(3, "\n".join(f"{s}: {why}" for s, why in warns.items()))
                if warns or "WARN" in quality or quality.startswith("refused"):
                    ch.setForeground(3, QBrush(QColor(WARN_COLOUR)))
                elif "PASS" in quality:
                    ch.setForeground(3, QBrush(QColor(31, 122, 31)))
                top.addChild(ch)
                if name == self.selected_name and k == self.selected_plane and k:
                    chosen = ch
            t.addTopLevelItem(top)
            top.setExpanded(True)  # as f1682aa's tree
            if name == self.selected_name:
                select = chosen
        if select is not None:
            t.setCurrentItem(select)
        t.blockSignals(False)
        self._filling = False
        self.count_label.setText(str(t.topLevelItemCount()))
        self._fill_fit_card()
        self.win.residuals_panel.show_selected()

    # ------------------------------------------------------------------ the detail row

    def face_settings(self, name: str) -> dict:
        """surface error (mm) and the LLP use of ``name`` as Fit uses them: set in the FIT card (not saved yet), else saved, else
        the defaults."""
        from cloudet.registration.named_faces import DEFAULT_FACE_SIGMA_MM, DEFAULT_LLP

        saved = self._saved(name)
        out = {"face_sigma_mm": float(self.faces.setting(name, "face_sigma_mm", DEFAULT_FACE_SIGMA_MM) if saved
                                 else DEFAULT_FACE_SIGMA_MM),
               "llp": str(self.faces.setting(name, "llp", DEFAULT_LLP) if saved else DEFAULT_LLP)}
        out.update(self.pending_settings.get(name) or {})
        out.update(self.edits.get(name) or {})
        return {k: out[k] for k in ("face_sigma_mm", "llp")}

    def _fill_fit_card(self) -> None:
        """FIT: the selected group's scans (checked: in it), surface error, LLP use, stickers; greyed with the reason when
        there is nothing to set (no group selected, or a group marked deleted)."""
        name = self.selected_name if self.selected_name in self.names() else None
        why = ("Select a group to set what its Fit uses." if name is None else
               f"{self.shown_name(name)} is deleted (Save All writes it; Delete again keeps it)." if name in self.deleted
               else "")
        self.fit_reason.setText(why)
        self.fit_reason.setVisible(bool(why))
        for w in (self.scan_checks, self.delta_spin, self.llp_combo):
            w.setEnabled(not why)
        self._filling = True
        lst = self.scan_checks
        lst.blockSignals(True)
        lst.clear()
        try:
            if name is None:
                self.stickers_label.setText("")
                return
            out = self.excluded_scans(name)
            warns = self._pick_warnings(name)
            for s in self.group_scans(name):
                q = self._member_quality(name, s)
                text = s + (f"  ·  {q['n_points']:,} pts  ·  mad {q['mad_um']:.0f} µm" if q else "")
                if s in warns:
                    text = "⚠ " + text
                it = QListWidgetItem(text)
                it.setData(Qt.UserRole, s)
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(Qt.Unchecked if s in out else Qt.Checked)
                if s in warns:
                    it.setToolTip(warns[s])
                    it.setForeground(QBrush(QColor(WARN_COLOUR)))
                lst.addItem(it)
            st = self.face_settings(name)
            self.delta_spin.blockSignals(True)
            self.llp_combo.blockSignals(True)
            self.delta_spin.setValue(st["face_sigma_mm"] * 1e3)
            self.llp_combo.setCurrentIndex(max(self.llp_combo.findData(st["llp"]), 0))
            self.delta_spin.blockSignals(False)
            self.llp_combo.blockSignals(False)
            stickers = self._stickers(name, self.selected_plane)
            self.stickers_label.setText(
                (f"p{self.selected_plane} photogrammetry: " + ", ".join(stickers)) if stickers
                else f"p{self.selected_plane}: no photogrammetry plane (no stickers)")
        finally:
            lst.blockSignals(False)
            self._filling = False

    def _commit_typing(self) -> None:
        """A surface error typed and not yet confirmed (the field still has the focus: F, Ctrl+S and a click do not take it)
        taken before Fit or Save All."""
        if self.delta_spin is not None:
            self.delta_spin.interpretText()

    def _settings_edited(self) -> None:
        """surface error or the LLP use changed in the FIT card: kept until Save All, used by Fit at once; the group's fits
        are of the old settings (dropped)."""
        name = self.selected_name
        if self._filling or name is None or name not in self.names() or name in self.deleted:
            return
        st = {"face_sigma_mm": float(self.delta_spin.value()) / 1e3, "llp": str(self.llp_combo.currentData())}
        if st == self.face_settings(name):
            return
        self.edits.pop(name, None)
        if st != self.face_settings(name):  # (as saved, or as picked)
            self.edits[name] = st
        for key in [k for k in self.fits if k[0] == name]:
            self.fits.pop(key)
        self.fill_tree()
        self.win.status(f"{self.shown_name(name)}: surface error {st['face_sigma_mm'] * 1e3:.0f} µm, LLP {st['llp']} — Fit (F) uses "
                        "them, Save All writes them")

    def _stickers(self, name: str, k: int = 0) -> list[str]:
        """The stickers of the group's plane pk (as Save All will write them)."""
        if k == 0:
            st = (self.pending_settings.get(name) or {}).get("stickers")
            if st is None and self._saved(name):
                st = self.faces.setting(name, "stickers")
            return list(st or [])
        new = self.new_planes.get(name, {}).get(k)
        if new is not None:
            return list(new.get("stickers") or [])
        rec = (self.faces.setting(name, "planes") or {}).get(str(k)) if self._saved(name) else None
        return list((rec or {}).get("stickers") or [])

    def _scan_checked(self, item) -> None:
        """A scan unchecked (left out of the selected group) or checked again: kept until Save All (D91)."""
        name = self.selected_name
        if self._filling or name is None:
            return
        out = self.excluded_scans(name)
        s = item.data(Qt.UserRole)
        if item.checkState() == Qt.Checked:
            out.discard(s)
        else:
            out.add(s)
        if len(out) >= len(self.group_scans(name)) and not self._stickers(name):
            self.fill_tree()
            raise UserError(f"{self.shown_name(name)} needs a scan (or stickers): delete the group instead")
        if out == self._saved_excluded(name):
            self.excluded.pop(name, None)
        else:
            self.excluded[name] = out
        for key in [k for k in self.fits if k[0] == name]:
            self.fits.pop(key)  # its merge was of other scans
        self.fill_tree()
        self.win.view_inputs_changed()
        self.win.status(f"{self.shown_name(name)}: " + (f"{', '.join(sorted(out))} left out" if out else "every scan in")
                        + " (Save All writes it)")

    def _item_renamed(self, item, col: int) -> None:
        """A name edited in the tree: kept until Save All (as Mark's renames; D87)."""
        data = item.data(0, Qt.UserRole)
        if self._filling or col != 0 or not data or data[0] != "face":
            return
        stored = data[1]
        new = item.text(0).replace(" *", "").strip()
        if new == self.shown_name(stored):
            return
        taken = {self.shown_name(n) for n in self.names() if n != stored} | (
            set(self.faces.faces) - {stored} if self.faces is not None else set())  # hidden names too
        if not new or new in taken:
            self.fill_tree()
            raise UserError(f"cannot rename {self.shown_name(stored)!r} to {new!r}")
        if stored in self.pending and not self._saved(stored):
            for d in (self.pending, self.pending_settings, self.excluded, self.new_planes, self.edits):
                if stored in d:
                    d[new] = d.pop(stored)
            if self._undo is not None and self._undo[0] == stored:
                self._undo = (new, *self._undo[1:])
            self.selected_name = new
        elif new == stored:
            self.renames.pop(stored, None)
        else:
            self.renames[stored] = new
        self.fill_tree()

    def _on_select(self, item) -> None:
        if self._filling:
            return
        data = None if item is None else item.data(0, Qt.UserRole)
        prev = self.selected_name
        if data is None:
            self.selected_name, self.selected_plane = None, 0
        elif data[0] == "plane":
            self.selected_name, self.selected_plane = data[1], int(data[2])
        else:
            self.selected_name, self.selected_plane = data[1], 0
        self._fill_fit_card()
        name = self.selected_name
        if name is not None and name != prev and self._saved(name) and name not in self.pending:
            self._review_selected()
        self.win.residuals_panel.show_selected()
        self.win.view_inputs_changed()

    def _review_selected(self) -> None:
        """The selected saved group in the Review dock: picked at its first scan's plane centre, seen along its
        normal (the camera is not moved)."""
        name = self.selected_name
        T = self.win.review_panel.registered()
        out = self.excluded_scans(name)
        for m in self.faces.faces.get(name, ()):
            hit = self.planes.get(m.key)
            if hit is None or m.scan not in T or m.scan in out:
                continue
            p = hit[0]
            Ts = T[m.scan]
            x = Ts[:3, :3] @ p.center + Ts[:3, 3]
            self.win.review_panel.show_face_at(x, Ts[:3, :3] @ p.normal, m.scan)
            return

    def selected(self) -> str:
        if self.selected_name is None or self.selected_name not in self.names():
            raise UserError("select a group in the Groups tab")
        return self.selected_name

    def _selected_names(self) -> list[str]:
        """The groups selected in the tree (a plane row counts as its group), in the tree's order."""
        chosen = set()
        for item in self.tree.selectedItems():
            data = item.data(0, Qt.UserRole)
            if data:
                chosen.add(data[1])
        return [n for n in self.names() if n in chosen]

    # ------------------------------------------------------------------ f1682aa's actions

    def face_picked(self, replace: bool) -> None:
        """P made a group on the shown scans: a new group G…, not saved yet (as Mark's P makes a group); with M
        (Append) on, the pick joins the selected group instead. < > (``replace``) undo the last P's change and
        make it again with the face now chosen (as Mark's < > replace the last pick, saved or not: a saved group
        is replaced at the next Save All)."""
        from cloudet.registration.measure_pick import pick_members

        rv = self.win.review_panel
        face = rv.face
        if face is None:
            return
        T = rv.registered()
        members = self.win.compute_with_pump(lambda: pick_members(face, T))
        if not members:
            raise UserError("no scan's pick has enough points for a plane")
        undo = self._undo if replace and self._undo is not None and self._undo[0] in self.names() \
            and self._undo[0] not in self.deleted else None  # a group gone or deleted: P makes a new one (as Mark)
        if undo is not None:
            name, before, mode = undo
        elif self.win.append_cb.isChecked() and self.selected_name is not None:
            name, before, mode = self.selected_name, self._members(self.selected_name), "join"
        else:
            name, before, mode = self._new_name(), None, "new"
        self.pending[name] = self._join(before, members) if mode == "join" else members
        self._repicked(name)
        self._undo = (name, before, mode)
        self.selected_name, self.selected_plane = name, 0
        self.fill_tree()
        self.win.view_inputs_changed()
        self.win.status(f"group {self.shown_name(name)} (not saved: Ctrl+S): " + ", ".join(
            f"{sid} {m.plane['n_points']:,} pts" for sid, m in self.pending[name].items()))

    def _repicked(self, name: str) -> None:
        """The group's picks replaced: its merges and its planes p1… (refitted on the old points) go with them."""
        for key in [k for k in self.fits if k[0] == name]:
            self.fits.pop(key)
        self.new_planes.pop(name, None)
        self.dropped_planes.pop(name, None)

    def _new_name(self) -> str:
        """G0, G1… numbered through the project: one more than the highest G number in use (as f1682aa's ids,
        a number is not reused while its group exists; D90)."""
        taken = set(self.names()) | set(self.renames.values()) | (set(self.faces.faces) if self.faces else set())
        nums = [int(m.group(1)) for m in map(_G_NAME.match, taken) if m]
        k = max(nums) + 1 if nums else 0
        while f"G{k}" in taken:
            k += 1
        return f"G{k}"

    def _members(self, name: str) -> dict:
        """The group's members now: as picked (not saved), else as saved."""
        base = dict(self.pending.get(name) or {})
        if not base and self._saved(name):
            base = self._saved_members(name)
        return base

    @staticmethod
    def _join(base: dict, members: dict) -> dict:
        """M: the pick's members joined to the group's (``base``): per scan the points together and the plane
        fitted again; the scans only in the group kept."""
        from cloudet.registration.measure_pick import merged_member

        out = dict(base)
        for sid, m in members.items():
            out[sid] = merged_member(base.get(sid), m)
        return out

    def _other_members(self, name: str) -> tuple:
        """The saved group's members that are not its own Measure groups (Mark's planes, other groups)."""
        if not self._saved(name):
            return ()
        return tuple(m for m in self.faces.faces[name] if not (m.phase == "measure" and m.group == name))

    def _group_files(self, scan: str, name: str):
        from cloudet.project.group_files import scan_group_files

        found, _bad = scan_group_files(self._root() / "measure" / scan)
        g = next((g for g in found if g.doc.get("name") == name), None)
        if g is None or g.ply is None or g.indices is None:  # not on disk (a save cut short): not dropped silently
            raise UserError(f"{scan}'s group {name!r} is not saved on disk: Save All first")
        return g

    def group_points(self, name: str) -> dict:
        """The saved group's points per scan (left-out scans excluded): scan -> (points in the scan's frame,
        source indices); read once per saved state."""
        from cloudet.core.plyio import read_ply_xyz

        out = {}
        root = self._root()
        drop = self.excluded_scans(name)
        for m in self._measure_groups(name):
            if m.scan in drop:
                continue
            key = (m.scan, name, _group_signature(root, m.scan))
            hit = self._points_cache.get(key)
            if hit is None:
                g = self._group_files(m.scan, name)
                hit = (read_ply_xyz(g.ply), np.load(g.indices).astype(np.int64))
                self._points_cache = {k: v for k, v in self._points_cache.items() if k[:2] != key[:2]}
                self._points_cache[key] = hit
            out[m.scan] = hit
        return out

    def member_points(self, name: str) -> dict:
        """The group's points per scan as they are now (left-out scans excluded): its picks not saved, else its
        saved groups' (:meth:`group_points`)."""
        if name in self.pending:
            drop = self.excluded_scans(name)
            return {sid: (pm.points, pm.indices) for sid, pm in self.pending[name].items()
                    if sid not in drop and pm.points is not None}
        return self.group_points(name)

    def _saved_members(self, name: str) -> dict:
        """The saved group's own Measure groups as picks (indices, points, plane fitted again from them)."""
        from cloudet.registration.measure_pick import PickMember, fit_member_plane

        out = {}
        for m in self._measure_groups(name):
            g = self._group_files(m.scan, name)
            from cloudet.core.plyio import read_ply_xyz

            idx = np.load(g.indices).astype(np.int64)
            pts = read_ply_xyz(g.ply)
            planes = (g.doc.get("fit") or {}).get("planes") or [{}]
            toward = np.asarray(planes[0].get("normal", [0.0, 0.0, 1.0]), dtype=np.float64)
            out[m.scan] = PickMember(m.scan, idx, fit_member_plane(pts, toward), pts)
        return out

    def merge_selected(self) -> None:
        """Merge: the selected groups (two or more) made one — the current row's group's name (else the first's),
        per scan the picks together and the plane fitted again, the stickers together; the others deleted.
        Written at Save All (as f1682aa's Merge, then Fit)."""
        names = [n for n in self._selected_names() if n not in self.deleted]
        if len(names) < 2:
            raise UserError("select two or more groups in the tree (Ctrl/Shift+click) to merge")
        target = self.selected_name if self.selected_name in names else names[0]  # the current row's group
        others = [n for n in names if n != target]
        merged = self._members(target)
        stickers = self._stickers(target)
        for o in others:
            merged = self._join(merged, self._members(o))
            stickers += [s for s in self._stickers(o) if s not in stickers]
        self.pending[target] = merged
        if stickers:
            self.pending_settings[target] = {**self.pending_settings.get(target, {}), "stickers": stickers}
        self._repicked(target)
        for o in others:
            if self._saved(o):
                self.deleted.add(o)
            else:
                for d in (self.pending, self.pending_settings, self.excluded, self.new_planes, self.edits):
                    d.pop(o, None)
        self._undo = None
        self.selected_name, self.selected_plane = target, 0
        self.fill_tree()
        self.win.view_inputs_changed()
        self.win.status(f"merged {', '.join(self.shown_name(n) for n in names)} into {self.shown_name(target)} "
                        f"({sum(len(m.indices) for m in merged.values()):,} pts) — Save All, then Fit")

    def load_all(self) -> None:
        """Load All: the saved groups read again (changes not saved are dropped; asked first)."""
        if self.unsaved() and not self.win.scans_panel.confirm_drop_faces("Load All reads the saved groups again."):
            return
        self._drop_unsaved()
        self.cleared = False
        self._signatures = {}
        self.refresh()
        self.win.status(f"loaded {len(self.names())} groups")

    def clear_all(self) -> None:
        """Clear: the tree emptied (nothing deleted from the project: Load All shows the saved groups again;
        changes not saved are dropped, asked first; D93)."""
        if self.unsaved() and not self.win.scans_panel.confirm_drop_faces("Clear empties the tree."):
            return
        self._drop_unsaved()
        self.cleared = True
        self.selected_name, self.selected_plane = None, 0
        self.fill_tree()
        self.win.view_inputs_changed()
        self.win.status("groups cleared from the tree (the project keeps them: Load All)")

    def save_pending(self) -> None:
        """Ctrl+S / Save All: the deletions, the renames, the groups picked, joined or merged (each a group of its
        name per scan and the name in measure/faces.json), the scans left out, the planes p1… new or deleted."""
        self._commit_typing()
        if not self.unsaved():
            self.win.status("no group to save")
            return
        done = []
        for name in sorted(self.deleted):
            for d in (self.pending, self.pending_settings, self.renames, self.excluded, self.new_planes,
                      self.dropped_planes, self.edits):
                d.pop(name, None)
            if self._undo is not None and self._undo[0] == name:
                self._undo = None
            if self._saved(name):
                self.delete(name)
                done.append(f"{name} deleted")
        self.deleted = set()
        for old, new in list(self.renames.items()):
            self.rename(old, new)
            for d in (self.pending, self.pending_settings, self.excluded, self.new_planes, self.dropped_planes,
                      self.edits):
                if old in d:
                    d[new] = d.pop(old)
            if self.selected_name == old:
                self.selected_name = new
            if self._undo is not None and self._undo[0] == old:
                self._undo = (new, *self._undo[1:])
            self.renames.pop(old)
            done.append(f"{old} → {new}")
        if self.pending:
            # a saved group joined (M): its other planes (Mark's, other groups) are kept (review 1); its planes
            # p1… were of the old picks: gone with them
            entries = {}
            for name, members in self.pending.items():
                st = {**(self.pending_settings.get(name) or {}), **self.edits.pop(name, {})}
                if self._saved(name) and self.faces.setting(name, "planes"):
                    st["planes"] = None
                entries[name] = (members, st or None, self._other_members(name))
            self._save_many(entries)
            done += list(entries)
        self.pending, self.pending_settings = {}, {}  # the last P's record kept: < > replace it (as Mark's)
        if self.new_planes or self.dropped_planes:
            done += self._save_planes()
        if self.excluded or self.edits:
            done += self._save_excluded()
        self.fill_tree()
        self.win.status(f"saved: {', '.join(done)}")

    def _save_excluded(self) -> list[str]:
        from cloudet.registration.named_faces import load_faces, save_faces

        faces = load_faces(self._root())
        done = []
        for name, out in self.excluded.items():
            if name in faces.faces:
                faces = faces.with_settings(name, excluded_scans=sorted(out) or None)
                done.append(f"{name}: " + (f"{', '.join(sorted(out))} left out" if out else "every scan"))
        for name, st in self.edits.items():
            if name in faces.faces:
                faces = faces.with_settings(name, **st)
                done.append(f"{name}: surface error {st['face_sigma_mm'] * 1e3:.0f} µm, LLP {st['llp']}")
        save_faces(self._root(), faces)
        self.faces = faces
        names = set(self.excluded) | set(self.edits)
        self.excluded, self.edits = {}, {}
        self._after_names_changed(set(), names)
        return done

    def _save_planes(self) -> list[str]:
        """The planes p1… made (each scan's group of the name gets plane k, its inliers with it) or deleted, and
        the names' "planes" settings (D91)."""
        from cloudet.project.model import thaw
        from cloudet.registration.named_faces import load_faces, save_faces

        if self.win.phase != "measure":
            raise UserError("save the groups' planes in Measure")
        root = self._root()
        faces = load_faces(root)
        model = self.win.model
        touched, done = set(), []
        names = set(self.new_planes) | set(self.dropped_planes)
        with model.transaction():
            for name in sorted(names):
                if name not in faces.faces:
                    continue
                rec = {str(k): dict(v) for k, v in (faces.setting(name, "planes") or {}).items()}
                drop = set(self.dropped_planes.get(name, ()))
                new = self.new_planes.get(name, {})
                scans = set().union(*[set(r.get("scans") or ()) for k, r in rec.items() if int(k) in drop],
                                    *[set(p["members"]) for p in new.values()])
                for sid in sorted(scans):
                    gids = self._gids(sid, name)
                    if not gids:
                        continue
                    g = next(x for x in model.loaded_groups(sid) if x.id == gids[0])
                    fit = thaw(g.fit) if g.fit else {"planes": []}
                    planes = [p for p in fit.get("planes") or [] if int(p.get("plane_index", 0)) not in drop | set(new)]
                    planes += [dict(p["members"][sid]) for k, p in sorted(new.items()) if sid in p["members"]]
                    model.update_group(gids[0], sid=sid, fit={**fit, "planes": planes})
                    touched.add(sid)
                for k in drop:
                    rec.pop(str(k), None)
                    done.append(f"{name}/p{k} deleted")
                for k, p in new.items():
                    rec[str(k)] = {"scans": sorted(p["members"]), "stickers": list(p.get("stickers") or [])}
                    done.append(f"{name}/p{k}")
                faces = faces.with_settings(name, planes=rec or None)
        save_faces(root, faces)  # faces.json first, then the groups (D76)
        self.faces = faces
        self._save_scans(touched)
        self.new_planes, self.dropped_planes = {}, {}
        self._after_names_changed(touched, names)
        return done

    def add_plane(self, name: str, source: int, basis: dict, rect: tuple) -> int:
        """A rectangle (u0, u1, v0, v1 in ``basis``, the Residuals map's axes of plane p``source``) refitted as
        the group's next plane pk: each scan's points of the group in it, a plane fitted to them (Mark's robust
        fit) — merged as p0 is (over the scans, with the group's stickers inside the rectangle) once saved and
        fitted. Kept until Save All (as f1682aa's selection refit adds p1, p2…; D91)."""
        from cloudet.registration.measure_pick import MIN_PICK_POINTS, fit_member_plane

        if name in self.pending or name in self.deleted or not self._saved(name):
            raise UserError(f"{self.shown_name(name)} has picks not saved: Save All first, then select a part")
        u0, u1, v0, v1 = (float(x) for x in rect)
        e_u, e_v = np.asarray(basis["u"], dtype=np.float64), np.asarray(basis["v"], dtype=np.float64)
        c = np.asarray(basis["center"], dtype=np.float64)
        n_src = np.cross(e_u, e_v)
        fit = self.fit_of(name, source) or {}
        if fit.get("normal") is not None and np.dot(n_src, fit["normal"]) < 0:
            n_src = -n_src
        T = self.win.review_panel.registered()
        k = max(self.plane_numbers(name) + [max((int(x) for x in (self.faces.setting(name, "planes") or {})), default=0)]) + 1
        members, short = {}, []
        for sid, (local, _idx) in self.group_points(name).items():
            if sid not in T:
                continue
            R, t = T[sid][:3, :3], T[sid][:3, 3]
            r = local @ R.T + t - c
            pu, pv = r @ e_u, r @ e_v
            sub = np.flatnonzero((pu >= u0) & (pu <= u1) & (pv >= v0) & (pv <= v1))
            if len(sub) < MIN_PICK_POINTS:
                short.append(sid)
                continue
            entry = fit_member_plane(local[sub], R.T @ n_src, "selection_refit")
            entry["plane_index"] = k
            entry["inlier_local"] = sub[np.asarray(entry["inlier_local"], dtype=np.int64)]
            entry["source_plane_index"] = int(source)
            members[sid] = entry
        if not members:
            raise UserError(f"no scan has {MIN_PICK_POINTS} points of {self.shown_name(name)} in the rectangle")
        stickers = []
        if self._stickers(name, source):
            try:
                from cloudet.registration.sticker_faces import photo_points

                pts = photo_points(self._root(), self._registration_doc())
            except (UserError, ValueError):
                pts = {}
            for s in self._stickers(name, source):
                if s in pts:
                    r = np.asarray(pts[s][0], dtype=np.float64) - c
                    if u0 <= r @ e_u <= u1 and v0 <= r @ e_v <= v1:
                        stickers.append(s)
            if len(stickers) < 3:
                stickers = []  # fewer than three: no photogrammetry plane for this part
        self.new_planes.setdefault(name, {})[k] = {"members": members, "stickers": stickers}
        self.fill_tree()  # the source plane stays selected: its map stays up for another rectangle
        self.win.status(f"{self.shown_name(name)}/p{k}: " + ", ".join(
            f"{sid} {e['n_points']:,} pts, mad {e['mad_sigma_mm'] * 1e3:.0f} µm" for sid, e in members.items())
            + (f"; stickers {', '.join(stickers)}" if stickers else "")
            + (f"; too few points in {', '.join(short)}" if short else "") + " — Save All, then Fit")
        return k

    def fit_selected(self) -> None:
        """F: the selected group's planes, each merged over its scans (and its photogrammetry plane): their 1σ
        and χ² — saved or not (changes not saved are used as they are: D95)."""
        self._commit_typing()
        name = self.selected()
        if name in self.deleted:
            raise UserError(f"{self.shown_name(name)} is deleted (Save All writes it; Delete again keeps it)")
        for k in self.plane_numbers(name):
            self._fit(name, k)
        self.fill_tree()

    def fit_all(self) -> None:
        self._commit_typing()
        for name in self.names():
            if name not in self.deleted:
                for k in self.plane_numbers(name):
                    self._fit(name, k)
        self.fill_tree()

    def _unsaved_spec(self, name: str, k: int) -> tuple[dict, dict]:
        """The recipe face of ``name``'s plane pk as Save All would write it, and the planes not saved yet it uses
        ((scan, "measure", name, plane) → (FacePlane, inlier points); :func:`run_multiscan_reduction`'s
        ``unsaved``): its picks, its scans left out, its stickers, surface error and LLP, its new planes. Not followed by
        name (it is not the saved face)."""
        from cloudet.registration.faces import entry_face_plane
        from cloudet.registration.measure_pick import faces_with_pick
        from cloudet.registration.named_faces import NamedFaces, face_spec

        def mask(n: int, local) -> np.ndarray:
            m = np.zeros(n, dtype=bool)
            m[np.asarray(local, dtype=np.int64)] = True
            return m

        faces = self.faces if self.faces is not None else NamedFaces()
        unsaved = {}
        settings = {**(self.pending_settings.get(name) or {}), **self.face_settings(name)}
        if name in self.pending:
            members = self.pending[name]
            faces = faces_with_pick(faces, name, members, allow_empty=bool(settings.get("stickers")),
                                    keep=self._other_members(name))
            for sid, pm in members.items():
                if pm.points is None:
                    raise ValueError(f"{sid}'s pick has no points")
                face, inl, _known = entry_face_plane(sid, name, pm.plane, pm.points,
                                                     mask(len(pm.points), pm.plane["inlier_local"]))
                unsaved[(sid, "measure", name, 0)] = (face, inl)
        if name in self.excluded:
            settings["excluded_scans"] = sorted(self.excluded[name]) or None
        new = self.new_planes.get(name, {})
        if new or self.dropped_planes.get(name):
            rec = {kk: v for kk, v in (faces.setting(name, "planes") or {}).items()
                   if int(kk) not in self.dropped_planes.get(name, ())}
            rec.update({str(kk): {"scans": sorted(p["members"]), "stickers": list(p.get("stickers") or [])}
                        for kk, p in new.items()})
            settings["planes"] = rec or None
        if k in new:
            pts = self.group_points(name)
            for sid, e in new[k]["members"].items():
                if sid in pts:
                    local = pts[sid][0]
                    face, inl, _known = entry_face_plane(sid, name, e, local, mask(len(local), e["inlier_local"]))
                    unsaved[(sid, "measure", name, k)] = (face, inl)
        faces = faces.with_settings(name, **settings)
        spec = face_spec(faces, name, k)
        spec.pop("face", None)
        return spec, unsaved

    def _fit(self, name: str, k: int = 0) -> None:
        from cloudet.reduction.multiscan import run_multiscan_reduction
        from cloudet.registration.named_faces import face_spec

        root = self._root()
        models = []
        inputs = self.fit_inputs(name, k)
        try:
            if self._saved(name) and not self.changed(name):
                spec, unsaved = face_spec(self.faces, name, k), None
            else:  # changes not saved: Fit uses them as they are (D95)
                spec, unsaved = self._unsaved_spec(name, k)
            recipe = {"version": 3, "units": "mm", "faces": {name: spec}, "construct": [], "export": [name]}
            res = self.win.compute_with_pump(lambda: run_multiscan_reduction(root, recipe, model_out=models,
                                                                             unsaved=unsaved))
        except (KeyError, ValueError, FileNotFoundError) as e:
            self.fits[(name, k)] = {"error": str(e), "inputs": inputs}
            self.win.status(f"{self.shown_name(name)}/p{k}: {e}")
            return
        rec = dict(res.planes[name])
        m = models[0]
        if name in m.gls and name in m.photo:
            g, ph = m.gls[name], m.photo[name]
            c = ph.points.mean(axis=0)
            L = np.array([1.0, float((c - g["a"]) @ g["eu"]), float((c - g["a"]) @ g["ev"])])
            rec["merge"] = {**(rec.get("merge") or {}), "photo_sigma_um": float(np.sqrt(L @ g["Cy"][-3:, -3:] @ L)) * 1e3}
        rec["unsaved"] = unsaved is not None
        rec["inputs"] = inputs
        self.fits[(name, k)] = rec
        self.win.status(f"{self.shown_name(name)}/p{k}: {self._quality(name, k)}")

    def delete_selected(self) -> None:
        """Backspace / Delete: the selected plane p1… (new: dropped; saved: deleted at Save All), or the selected
        group — not saved: dropped; saved: marked deleted, written at Save All (pressed again: kept; D87)."""
        name = self.selected()
        k = self.selected_plane
        if k:
            if k in self.new_planes.get(name, {}):
                self.new_planes[name].pop(k)
                if not self.new_planes[name]:
                    self.new_planes.pop(name)
                self.win.status(f"{self.shown_name(name)}/p{k} dropped (it was not saved)")
            elif k in self.dropped_planes.get(name, ()):
                self.dropped_planes[name].discard(k)
                if not self.dropped_planes[name]:
                    self.dropped_planes.pop(name)
                self.win.status(f"{self.shown_name(name)}/p{k} kept")
            else:
                self.dropped_planes.setdefault(name, set()).add(k)
                self.win.status(f"{self.shown_name(name)}/p{k} deleted: Save All (Ctrl+S) writes it")
            self.selected_plane = 0
            self.fill_tree()
            return
        if name in self.pending and not self._saved(name):
            for d in (self.pending, self.pending_settings, self.excluded, self.new_planes, self.edits):
                d.pop(name, None)
            self._undo = None
            self.selected_name = None
            self.fill_tree()
            self.win.status(f"{name} dropped (it was not saved)")
            return
        if name in self.deleted:
            self.deleted.discard(name)
            self.win.status(f"{self.shown_name(name)} kept")
        else:
            self.deleted.add(name)
            self.win.status(f"{self.shown_name(name)} deleted: Save All (Ctrl+S) writes it")
        self.fill_tree()

    # ------------------------------------------------------------------ the selected group over the view

    def _plane_sources(self, name: str, k: int) -> list[tuple]:
        """The points of the group's plane pk per scan, not read yet: (scan, token, weight, read) — ``token`` says
        what they are of (same token, same points), ``weight`` how many points the plane has (the thinned saved
        planes count all their inliers), ``read()`` gives them (scan frame). As picked (not saved), as refitted
        (a new plane), else as saved (read thinned at refresh)."""
        drop = self.excluded_scans(name)
        out = []
        new = self.new_planes.get(name, {}).get(k)
        if k == 0 and name in self.pending:
            for sid, pm in self.pending[name].items():
                if sid not in drop and pm.points is not None:
                    loc = pm.plane["inlier_local"]
                    out.append((sid, ("pick", pm), len(loc),
                                lambda pm=pm: pm.points[np.asarray(pm.plane["inlier_local"], dtype=np.int64)]))
        elif new is not None:
            for sid, e in new["members"].items():
                if sid not in drop:
                    out.append((sid, ("new", e, self._signatures.get(sid)), len(e["inlier_local"]),
                                lambda sid=sid, e=e: self._new_plane_points(name, sid, e)))
        elif self._saved(name):
            keys = ([m.key for m in self.faces.faces[name]] if k == 0 else
                    [(s, "measure", name, k) for s in self._plane_scans(name, k)])
            for key in keys:
                hit = self.planes.get(key)
                if hit is not None and key[0] not in drop and "points" in hit[1]:
                    P = hit[1]["points"]
                    out.append((key[0], ("saved", P), int(hit[1].get("n_inliers") or len(P)), lambda P=P: np.asarray(P)))
        return out

    def _new_plane_points(self, name: str, sid: str, e: dict) -> np.ndarray:
        pts = self.group_points(name)
        if sid not in pts:
            return np.zeros((0, 3))
        return pts[sid][0][np.asarray(e["inlier_local"], dtype=np.int64)]

    def plane_points(self, name: str, k: int) -> dict:
        """The points of the group's plane pk per scan (its inliers, scan frame; left-out scans excluded): as
        picked (not saved), as refitted (a new plane), else as saved (thinned: SHOWN_PLANE_POINTS)."""
        return {sid: read() for sid, _token, _w, read in self._plane_sources(name, k)}

    def sync_layer(self) -> None:
        """The groups over the view (registered frame, as Measure's view). Colour by plane (the default): every
        plane of every group (p0, p1…) in its colour (the tree's), the clouds grey (the Review listener); with V
        only the selected group's. Colour by scan: the clouds in their scans' colours and the selected group's
        points (its planes' inliers, or its picks) in one colour.

        What is drawn is decided from its inputs (which points, their colours, the poses) before any point is
        moved: nothing changed, nothing is done. Each part is thinned first, then put in the registered frame,
        and kept for the next time (switch_timing.md)."""
        plotter = self.win.plotter
        if plotter is None:
            return
        measure = self.win.workspace == "measure"
        T = self.win.review_panel.registered()
        by_plane = self.colour_mode() == COLOUR_PLANES
        if not measure:
            names = []
        elif by_plane:
            names = [n for n in self.names() if n not in self.deleted
                     and (not self.solo() or n == self.selected_name)]
        else:
            names = [self.selected_name] if self.selected_name is not None else []
        sources = []  # (scan, token, weight, read, colour)
        for name in names:
            for k in self.plane_numbers(name):
                colour = (self.plane_colours.get((name, k), QColor(SELECTED_COLOUR)) if by_plane
                          else QColor(SELECTED_COLOUR))
                for sid, token, w, read in self._plane_sources(name, k):
                    if sid in T and w:
                        sources.append((sid, token, w, read, colour))
        cap = MAX_PLANES_POINTS if by_plane else MAX_LAYER_POINTS
        total = sum(w for _s, _t, w, _r, _c in sources)
        plan = [(sid, token, max(1, int(round(w * cap / total))) if total > cap else None, read, c)
                for sid, token, w, read, c in sources]
        # the key holds the tokens' objects (arrays, picks), so their ids stay theirs while it is kept
        key = None
        if plan:
            key = (by_plane, tuple(names), id(T),
                   tuple((sid, tuple(map(id, token)), m, c.name()) for sid, token, m, _r, c in plan))
        if key == self._layer_key:
            return
        self._layer_key, self._layer_refs = key, [T, *(token for _s, token, _m, _r, _c in plan)]
        plotter.remove_actor(LAYER_ACTOR, render=False)
        if key is None:  # the parts stay kept (back in Measure, they are drawn again as they are)
            return
        import pyvista as pv

        parts, pts, rgb = {}, [], []
        for sid, token, m, read, c in plan:
            pk = (sid, tuple(map(id, token)), m, id(T))
            P = (self._layer_parts.get(pk) or (None, None))[1]
            if P is None:
                P = np.asarray(read())
                if m is not None and len(P) > m:  # thinned, then moved (each part alike)
                    P = P[np.sort(np.random.default_rng(0).choice(len(P), m, replace=False))]
                P = P @ T[sid][:3, :3].T + T[sid][:3, 3]
            parts[pk] = (token, P)
            if len(P):
                pts.append(P)
                rgb.append(np.tile(np.array([c.red(), c.green(), c.blue()], dtype=np.uint8), (len(P), 1)))
        self._layer_parts = parts  # the parts drawn now (kept with their tokens)
        if not pts:
            return
        cloud = pv.PolyData(np.vstack(pts))
        cloud["rgb"] = np.vstack(rgb)
        v = self.win.settings.view
        plotter.add_mesh(cloud, scalars="rgb", rgb=True, name=LAYER_ACTOR, point_size=float(v.base_point_size) + 2,
                         render_points_as_spheres=False, reset_camera=False, pickable=False, render=False)

    def solo(self) -> bool:
        """V in Measure: only the selected face is drawn (the scans' clouds hidden)."""
        return bool(self.win.workspace == "measure" and self.win.solo_cb is not None and self.win.solo_cb.isChecked()
                    and self.selected_name is not None)

    def _root(self) -> Path:
        return Path(self.win.project_root)

    def _measure_groups(self, name: str) -> list:
        """The Measure groups saved under ``name`` (the name's members in Measure whose group is the name)."""
        ms = () if self.faces is None else self.faces.faces.get(name, ())
        return [m for m in ms if m.phase == "measure" and m.group == name]

    def _gids(self, sid: str, group: str) -> list[int]:
        return [g.id for g in self.win.model.summaries(sid, phase="measure") if g.name == group]

    def _save_scans(self, sids) -> None:
        for sid in sorted(set(sids)):
            self.win.status(f"{sid}: saving its Measure groups ...")
            self.win.model.save(sid, phase="measure")

    def save_pick(self, name: str) -> None:
        """The face P picked (Measure): each scan's pick a group ``name`` of ``measure/<scan>/`` (a fitted
        plane, through the model), and ``name`` → those groups in ``measure/faces.json``. Saved again under
        the same name, it replaces them (the groups of scans no longer in the pick are deleted)."""
        from cloudet.registration.measure_pick import pick_members

        name = str(name).strip()
        if not name:
            raise UserError("give the face a name")
        if self.win.workspace != "measure" or self.win.phase != "measure":
            raise UserError("save a picked face in Measure")
        rv = self.win.review_panel
        face = rv.face
        if face is None:
            raise UserError("press P on a face first")
        T = rv.registered()
        members = self.win.compute_with_pump(lambda: pick_members(face, T))
        if not members:
            raise UserError("no scan's pick has enough points for a plane")
        self._save_many({name: (members, None)})

    def _save_many(self, entries: dict) -> None:
        """Save faces: name → (scan → PickMember, its settings or None): each scan's member a group of that
        name in measure/<scan>/ (through the model; a scan's groups saved once for all the names), the name
        mapped to them in faces.json (its earlier members replaced; a name with stickers may have none)."""
        from cloudet.registration.measure_pick import faces_with_pick
        from cloudet.registration.named_faces import load_faces, save_faces

        root = self._root()
        self.faces = load_faces(root)
        clash = []  # a group of that name that is not this face's (made by hand, or another face's): not touched
        for name, (members, _settings, *_keep) in entries.items():
            mine = {m.scan for m in self._measure_groups(name)}
            clash += [f"{sid}/{name}" for sid in members if sid not in mine and self._gids(sid, name)]
        if clash:
            raise UserError("these Measure groups have the face's name but are not its own: "
                            + ", ".join(clash) + " (rename the face, or the groups)")
        model = self.win.model
        touched = set()
        with model.transaction():
            for name, (members, _settings, *_keep) in entries.items():
                old = self._measure_groups(name)
                for sid, m in members.items():
                    fit = {"planes": [m.plane]}
                    gids = self._gids(sid, name)
                    if gids:
                        model.update_group(gids[0], sid=sid, indices=m.indices, fit=fit, clicked=None,
                                           coarse_plane=None)
                    else:
                        model.add_group(m.indices, name=name, fit=fit, sid=sid)
                for m in old:
                    if m.scan not in members and self._gids(m.scan, name):
                        model.delete_groups(self._gids(m.scan, name), sid=m.scan)
                touched |= set(members) | {m.scan for m in old}
        # faces.json first, then the groups: a scan whose save fails stays unsaved in the model with the
        # name already its face's (saved again, or by Save All, it is not taken for a foreign group; D76)
        faces = self.faces
        for name, (members, settings, *keep) in entries.items():
            faces = faces_with_pick(faces, name, members, allow_empty=bool((settings or {}).get("stickers")),
                                    keep=keep[0] if keep else ())
            if settings:
                faces = faces.with_settings(name, **settings)
        save_faces(root, faces)
        self.faces = faces
        self._save_scans(touched)
        self._after_names_changed(touched, set(entries))
        if len(entries) == 1:
            (name, (members, *_rest)), = entries.items()
            self.win.status(f"face {name!r}: " + (", ".join(
                f"{sid} {m.plane['n_points']:,} pts, mad {m.plane['mad_sigma_mm'] * 1e3:.0f} µm"
                for sid, m in members.items()) or "no scan's pick (its photogrammetry only)"))

    def _registration_doc(self) -> dict:
        import json

        path = self._root() / "registration" / "transforms.json"
        if not path.is_file():
            raise UserError("faces from stickers need a registration with the photogrammetry (adjust first)")
        return json.loads(path.read_text(encoding="utf-8"))

    def fill_sticker_groups(self) -> None:
        """The photogrammetry's sticker groups (name head → stickers), each with its face name."""
        from cloudet.registration.photogrammetry import load_photogrammetry
        from cloudet.registration.sticker_faces import face_name, sticker_groups

        t = self.sticker_tree
        if t is None:
            return
        pts = load_photogrammetry(self._root()) if self.win.project_root is not None else None
        t.clear()
        if pts is None:
            self.sticker_label.setText("no photogrammetry in this project")
            return
        faces = self.faces
        for head, names in sticker_groups([p.name for p in pts.points]).items():
            top = QTreeWidgetItem([f"{head} ({len(names)})", face_name(head), ""])
            top.setData(0, Qt.UserRole, ("group", head))
            top.setFlags(top.flags() | Qt.ItemIsEditable)
            used = None
            if faces is not None:
                hit = [n for n in faces.names() if faces.setting(n, "group") == head]
                if hit:
                    used = set().union(*(set(faces.setting(n, "stickers") or []) for n in hit))
                    top.setText(2, "; ".join(f"{n}: {', '.join(sorted({m.scan for m in faces.faces[n]})) or '—'}"
                                             for n in hit))
            for n in names:
                ch = QTreeWidgetItem([n, "", ""])
                ch.setData(0, Qt.UserRole, ("sticker", n))
                ch.setFlags(ch.flags() | Qt.ItemIsUserCheckable)
                ch.setCheckState(0, Qt.Checked if used is None or n in used else Qt.Unchecked)
                top.addChild(ch)
            t.addTopLevelItem(top)
        self.sticker_label.setText(f"{t.topLevelItemCount()} group(s) of stickers")

    def _group_items(self) -> list:
        t = self.sticker_tree
        return [t.topLevelItem(i) for i in range(t.topLevelItemCount())]

    def extract_selected(self) -> None:
        item = self.sticker_tree.currentItem()
        if item is not None and item.parent() is not None:
            item = item.parent()
        if item is None:
            raise UserError("select a sticker group")
        self.extract([item])

    def extract_all(self) -> None:
        if not self.sticker_tree.topLevelItemCount():
            self.fill_sticker_groups()
        self.extract(self._group_items())

    def extract(self, items: list) -> None:
        """Each group's face(s): picked on every scan from seeds around its checked stickers, saved with
        the stickers (their photogrammetry plane joins the face); a group on several levels is several faces."""
        from cloudet.registration.sticker_faces import extract_group, photo_points

        if self.win.workspace != "measure" or self.win.phase != "measure":
            raise UserError("extract faces in Measure")
        dirty = self.win.model.dirty_sids(phase="measure")
        if dirty:
            raise UserError(f"save the Measure groups of {', '.join(dirty)} first")
        root = self._root()
        points = photo_points(root, self._registration_doc())
        rv = self.win.review_panel
        T = rv.registered()
        shown = [s for s in rv.shown() if s in T] or list(T)
        display = {s: rv._display(s) for s in shown}
        det = self.win.settings.detection
        entries, notes, rows = {}, [], {}
        for item in items:
            head = item.data(0, Qt.UserRole)[1]
            names = [item.child(k).data(0, Qt.UserRole)[1] for k in range(item.childCount())
                     if item.child(k).checkState(0) == Qt.Checked]
            base = item.text(1).strip() or None
            step = {"text": ""}
            res = self.win.compute_with_pump(
                lambda: extract_group(root, head, names, transforms=T, points=points, detection=det, scans=shown,
                                      display=display, name=base, progress=lambda t: step.__setitem__("text", t)),
                progress=lambda: step["text"])
            if res.note:
                notes.append(res.note)
            for part in res.parts:
                entries[part.name] = (part.members, {"stickers": list(part.stickers), "group": head})
            rows[head] = "; ".join(f"{p.name}: {', '.join(sorted(p.members)) or '—'}" for p in res.parts)
        if entries:
            self._save_many(entries)
        for item in items:
            item.setText(2, rows.get(item.data(0, Qt.UserRole)[1], ""))
        self.sticker_label.setText("\n".join([f"{len(entries)} face(s) from {len(items)} group(s)", *notes]))
        self.win.status(f"faces from stickers: {', '.join(entries) or 'none'}"
                        + (f" — split: {'; '.join(notes)}" if notes else ""))

    def set_face_settings(self, name: str, *, face_sigma_mm: float | None = None, llp: str | None = None) -> None:
        """A name's surface error and LLP use (faces.json settings); the steps using it are recomputed."""
        from cloudet.registration.named_faces import load_faces, save_faces

        faces = load_faces(self._root())
        if name not in faces.faces:
            raise UserError(f"no face named {name!r}")
        if llp is not None and llp not in ("full", "position"):
            raise UserError(f"LLP use must be full or position, not {llp!r}")
        faces = faces.with_settings(name, face_sigma_mm=None if face_sigma_mm is None else float(face_sigma_mm), llp=llp)
        save_faces(self._root(), faces)
        self.faces = faces
        self.fill_tree()
        self.win.reduction_panel.faces_changed({name})
        self.win.status(f"face {name!r}: surface error {faces.setting(name, 'face_sigma_mm', 0.085) * 1e3:.0f} µm, "
                        f"LLP {faces.setting(name, 'llp', 'position')}")

    def rename(self, old: str, new: str) -> None:
        """``old`` → ``new`` in faces.json (its settings with it), and its Measure groups renamed with it.
        faces.json is written first (its new member names), then the groups (D76)."""
        from cloudet.registration.named_faces import load_faces, save_faces

        self.faces = load_faces(self._root())
        new = str(new).strip()
        if old not in self.faces.faces:
            raise UserError(f"no face named {old!r}")
        if not new or new == old or new in self.faces.faces:
            raise UserError(f"cannot rename {old!r} to {new!r}")
        mine = self._measure_groups(old)
        clash = [m.scan for m in mine if self._gids(m.scan, new)]
        if clash:
            raise UserError(f"{', '.join(clash)} already has a group {new!r}")
        model = self.win.model
        with model.transaction():
            for m in mine:
                for gid in self._gids(m.scan, old):
                    model.update_group(gid, sid=m.scan, name=new)
        self.faces = self.faces.renamed(old, new, groups=True)
        save_faces(self._root(), self.faces)
        self._save_scans(m.scan for m in mine)
        self.win.reduction_panel.face_renamed(old, new)
        self._after_names_changed({m.scan for m in mine}, set())
        self.win.status(f"face {old!r} is now {new!r}")

    def delete(self, name: str) -> None:
        """``name`` out of faces.json (the others and their settings kept), and its Measure groups deleted."""
        from cloudet.registration.named_faces import load_faces, save_faces

        self.faces = load_faces(self._root())
        if name not in self.faces.faces:
            raise UserError(f"no face named {name!r}")
        mine = self._measure_groups(name)
        model = self.win.model
        with model.transaction():
            for m in mine:
                gids = self._gids(m.scan, name)
                if gids:
                    model.delete_groups(gids, sid=m.scan)
        self.faces = self.faces.without_name(name)
        save_faces(self._root(), self.faces)
        self._save_scans(m.scan for m in mine)
        self._after_names_changed({m.scan for m in mine}, {name})
        self.win.status(f"face {name!r} deleted")
