"""Measure's Browser (stage 4): the groups as the single-scan Browser had them (f1682aa), for groups taken on
every registered scan at once.

* Tab **Groups** (first): Mark's PICK and DEPTH cards stay above (the window's); the GROUPS tree with the
  columns name, geometry, points, quality. A row per group G0, G1… (numbered through the project; a group is
  one face over the scans P picked it on); its children are its planes p0, p1…: p0 the group's scan planes
  (and its photogrammetry plane) merged, p1, p2… made by refitting a part of it (a rectangle on the Residuals
  map). After Fit, a plane's row has its merged plane (n, d in the registered frame) and its 1σ, the χ²
  verdict and the pick warnings (⚠). Changes are kept until Save All (*): picks, merges, deletions, renames
  (double-click), scans left out, new planes. Under the tree f1682aa's buttons: Fit, Fit All, Merge, Delete,
  Load All, Clear, then From stickers…, and Save All. Selecting a group shows its detail row: its scans
  (uncheck one to leave its pick out of this group), δ and the LLP use, the stickers of its photogrammetry
  plane.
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

from cloudet.ui.errors import UserError

LAYER_ACTOR = "faces_layer"
SELECTED_COLOUR = "#e6194b"
MAX_LAYER_POINTS = 60_000  # the selected group, drawn
WARN_COLOUR = "#b45309"
_G_NAME = re.compile(r"^G(\d+)$")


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
    apply_btn = None
    detail_row = None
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
    buttons = ()  # the buttons under the tree, in their order (f1682aa's, then From stickers…)

    def __init__(self, win):
        self.win = win
        self.faces = None  # NamedFaces as on disk
        self.planes: dict = {}  # (scan, phase, group, plane_index) -> (FacePlane, quality with points)
        self._signatures: dict = {}
        self.pending: dict = {}  # name -> {scan: PickMember}: picked, joined or merged, not saved yet
        self.pending_settings: dict = {}  # name -> settings a merge gives it (its stickers), written at Save All
        self.deleted: set = set()  # saved groups deleted, not written until Save All (as Mark's groups; D87)
        self.renames: dict = {}  # saved name -> its new name, written at Save All
        self.excluded: dict = {}  # name -> the scans left out of it (as it will be saved), written at Save All
        self.new_planes: dict = {}  # name -> {k: {"members": {scan: plane entry}, "stickers": [...]}} (p1, p2…)
        self.dropped_planes: dict = {}  # name -> saved planes k ≥ 1 deleted, written at Save All
        self.fits: dict = {}  # (name, k) -> the merged plane's record (after Fit)
        # (name, its members before the last P — None for a new group —, "new" | "join"): what < > replace; kept
        # past Save All, as Mark's < > replace the last group made even when it is saved
        self._undo = None
        self.selected_name = None
        self.selected_plane = 0
        self.cleared = False  # Clear: the saved groups not shown until Load All (nothing written)
        self._layer_key = None
        self._filling = False
        self._project = None  # the project the unsaved groups belong to (Add scans keeps them; review 3)
        self._points_cache: dict = {}  # (scan, name, signature) -> (local points, source indices)

    # ------------------------------------------------------------------ the Browser

    def build_browser(self, layout) -> None:
        """Measure's (and Register's) part of the Browser: the Groups and Scans tabs (Register shows Scans only)."""
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        tabs = QTabWidget()
        groups = QWidget()
        fl = QVBoxLayout(groups)
        fl.setContentsMargins(0, 4, 0, 0)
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
        t.setToolTip("Groups over the scans (* not saved yet); their planes p0 (merged), p1… (refitted parts). "
                     "Planes: n, d (registered frame) after Fit. Double-click a name to rename")
        t.itemChanged.connect(lambda item, col: self.win.guard(lambda: self._item_renamed(item, col), busy=False))
        t.currentItemChanged.connect(lambda cur, _prev: self.win.guard(lambda: self._on_select(cur), busy=False))
        fl.addWidget(t, stretch=1)
        self.tree = t
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        specs = (  # f1682aa's order: Fit, Fit All, Merge, Delete / Load All, Clear; then From stickers…
            ("fit_btn", "Fit", "primaryBtn", self.fit_selected,
             "The selected group's planes merged over its scans (and its photogrammetry): 1σ and χ² (key F)", True),
            ("fit_all_btn", "Fit All", "secondaryBtn", self.fit_all, "Every saved group's planes merged", True),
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
             "Groups from the photogrammetry's sticker groups (Extract / Extract all)", False),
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
        save = QPushButton("Save All")
        save.setObjectName("primaryBtn")
        save.setToolTip("Write the changes not saved yet (Ctrl+S)")
        save.clicked.connect(lambda: self.win.guard(self.save_pending))
        fl.addWidget(save)
        self.save_all_btn = save
        self.buttons = (*btns, save)
        fl.addWidget(self._build_detail_row())
        tabs.addTab(groups, "Groups")
        scans = QWidget()
        sl = QVBoxLayout(scans)
        sl.setContentsMargins(0, 4, 0, 0)
        tabs.addTab(scans, "Scans")
        self.win.review_panel.build_scan_list(sl)
        lay.addWidget(tabs)
        layout.addWidget(box, 1)
        box.setVisible(False)
        self.box, self.tabs = box, tabs
        self._build_stickers_dialog()

    def _build_detail_row(self) -> QWidget:
        """The selected group's detail (shown only with a group selected): its scans (checked: in the group),
        δ and the LLP use, the stickers of its photogrammetry plane."""
        row = QWidget()
        rl = QVBoxLayout(row)
        rl.setContentsMargins(0, 2, 0, 0)
        rl.setSpacing(3)
        lst = QListWidget()
        lst.setMaximumHeight(92)
        lst.setToolTip("The group's scans: uncheck one to leave its pick out of this group (written at Save All; "
                       "the other groups keep theirs)")
        lst.itemChanged.connect(lambda item: self.win.guard(lambda: self._scan_checked(item), busy=False))
        rl.addWidget(lst)
        self.scan_checks = lst
        sr = QHBoxLayout()
        sr.addWidget(QLabel("δ µm"))
        self.delta_spin = QDoubleSpinBox()
        self.delta_spin.setRange(0.0, 1000.0)
        self.delta_spin.setDecimals(0)
        self.delta_spin.setValue(85.0)
        self.delta_spin.setToolTip("The selected group's LLP offset error δ (mirror bias)")
        self.delta_spin.setMinimumWidth(self.delta_spin.sizeHint().width())
        sr.addWidget(self.delta_spin)
        sr.addWidget(QLabel("LLP"))
        self.llp_combo = QComboBox()
        self.llp_combo.addItem("position only", "position")
        self.llp_combo.addItem("full", "full")
        self.llp_combo.setToolTip("position only: each LLP plane's position at its centre (the direction from the "
                                  "photogrammetry plane); full: also its direction")
        sr.addWidget(self.llp_combo)
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.setObjectName("secondaryBtn")
        self.apply_btn.setToolTip("Set δ and the LLP use of the selected group (a saved group)")
        self.apply_btn.clicked.connect(lambda: self.win.guard(self._apply_settings))
        sr.addWidget(self.apply_btn)
        sr.addStretch(1)
        rl.addLayout(sr)
        self.stickers_label = QLabel("")
        self.stickers_label.setObjectName("muted")
        self.stickers_label.setWordWrap(True)
        rl.addWidget(self.stickers_label)
        row.setVisible(False)
        self.detail_row = row
        return row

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
        """Measure: the Groups and Scans tabs (Groups first); Register: the Scans tab only; Mark: none."""
        if self.box is None:
            return
        self.box.setVisible(workspace in ("register", "measure"))
        self.tabs.setTabVisible(0, workspace == "measure")
        self.tabs.setCurrentIndex(0 if workspace == "measure" else 1)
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
        self.excluded, self.new_planes, self.dropped_planes = {}, {}, {}
        self._undo = None

    def sync_project(self) -> None:
        """A project opened or changed: its names; nothing pending carries over."""
        from cloudet.registration.named_faces import NamedFaces, load_faces

        same = self.win.project_root is not None and self._project == Path(self.win.project_root).resolve()
        self.planes, self._signatures, self._points_cache = {}, {}, {}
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
        scans = sorted({m.scan for ms in self.faces.faces.values() for m in ms})
        stale = [s for s in scans if self._signatures.get(s) != _group_signature(root, s)]
        if stale:
            self.win.status(f"reading the groups' planes in {', '.join(stale)} ...")
            got = self.win.compute_with_pump(lambda: current_planes(root, scans=set(stale), with_points=True))
            self.planes = {k: v for k, v in self.planes.items() if k[0] not in stale}
            self.planes.update(got)
            for s in stale:
                self._signatures[s] = _group_signature(root, s)
        self.fill_tree()
        self.win.view_inputs_changed()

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
                or name in self.pending_settings)

    def points_changed(self, name: str) -> bool:
        """Whether the group's points (its picks, its scans) have changes not saved: its merges and its map wait."""
        return name in self.pending or name in self.excluded or name in self.deleted

    def unsaved(self) -> list[str]:
        """What Save All would write: groups picked, joined or merged, deleted, renamed, scans left out, planes."""
        out = [f"{self.shown_name(n)} (picked)" for n in self.pending]
        out += [f"{n} (deleted)" for n in sorted(self.deleted)]
        out += [f"{o} → {n} (renamed)" for o, n in self.renames.items() if o not in self.deleted]
        out += [f"{self.shown_name(n)} (scans left out)" for n in self.excluded if n not in self.deleted]
        out += [f"{self.shown_name(n)}/p{k} (new plane)" for n, ps in self.new_planes.items() for k in sorted(ps)]
        out += [f"{self.shown_name(n)}/p{k} (deleted)" for n, ks in self.dropped_planes.items() for k in sorted(ks)]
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
        fit = self.fits.get((name, k))
        if not fit:
            return "not saved" if not self._saved(name) else ("—" if not self.changed(name) else "not saved (Save All)")
        if "error" in fit:
            return f"refused: {fit['error']}"[:80]
        sig = (fit.get("sigma") or {}).get("total_mm")
        m = fit.get("merge") or {}
        txt = "" if sig is None else f"1σ {sig * 1e3:.0f} µm"
        if m.get("dof"):
            ok = m.get("one_face", m.get("chi2", 0) <= (m.get("chi2_limit") or float("inf")))
            txt += f" · χ² {m['chi2']:.1f}/{m['dof']} {'PASS' if ok else 'WARN'}"
        return txt or "ok"

    def _pick_warnings(self, name: str, k: int = 0) -> dict:
        return {s: pc["why"] for s, pc in ((self.fits.get((name, k)) or {}).get("pick_check") or {}).items()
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
                fit = self.fits.get((name, k)) or {}
                if fit and "error" not in fit and fit.get("normal") is not None:
                    pl = plane_from_json(fit)
                    n, d = pl.normal, float(pl.d)
                    geom = f"n=({n[0]:+.4f}, {n[1]:+.4f}, {n[2]:+.4f})  d={d:+.3f}"
                else:
                    geom = "Fit (F) for n, d"
                pts = sum(self._member_quality(name, s, k).get("n_points", 0) for s in self._plane_scans(name, k))
                quality = self._quality(name, k)
                warns = self._pick_warnings(name, k)
                if k and k in self.new_planes.get(name, {}):
                    quality = "new (Save All, then Fit)"
                if k in self.dropped_planes.get(name, ()):
                    quality = "deleted (Save All writes it)"
                if warns:
                    quality = "⚠ " + quality
                ch = QTreeWidgetItem([f"p{k}", geom, f"{pts:,}" if pts else "", quality])
                ch.setData(0, Qt.UserRole, ("plane", name, k))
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
        self._fill_detail()
        self.win.residuals_panel.show_selected()

    # ------------------------------------------------------------------ the detail row

    def _fill_detail(self) -> None:
        """The selected group's scans (checked: in it), δ, LLP use, stickers."""
        from cloudet.registration.named_faces import DEFAULT_FACE_DELTA_MM, DEFAULT_LLP

        name = self.selected_name if self.selected_name in self.names() else None
        self.detail_row.setVisible(name is not None)
        if name is None:
            return
        lst = self.scan_checks
        lst.blockSignals(True)
        lst.clear()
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
        lst.blockSignals(False)
        saved = self._saved(name)
        self.delta_spin.setValue(float(self.faces.setting(name, "delta_mm", DEFAULT_FACE_DELTA_MM) if saved
                                       else DEFAULT_FACE_DELTA_MM) * 1e3)
        llp = self.faces.setting(name, "llp", DEFAULT_LLP) if saved else DEFAULT_LLP
        self.llp_combo.setCurrentIndex(max(self.llp_combo.findData(llp), 0))
        for w in (self.delta_spin, self.llp_combo, self.apply_btn):
            w.setEnabled(saved)
        stickers = self._stickers(name, self.selected_plane)
        self.stickers_label.setText(
            (f"p{self.selected_plane} photogrammetry: " + ", ".join(stickers)) if stickers
            else f"p{self.selected_plane}: no photogrammetry plane (no stickers)")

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
            for d in (self.pending, self.pending_settings, self.excluded, self.new_planes):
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
        self._fill_detail()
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
                for d in (self.pending, self.pending_settings, self.excluded, self.new_planes):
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
        if not self.unsaved():
            self.win.status("no group to save")
            return
        done = []
        for name in sorted(self.deleted):
            for d in (self.pending, self.pending_settings, self.renames, self.excluded, self.new_planes,
                      self.dropped_planes):
                d.pop(name, None)
            if self._undo is not None and self._undo[0] == name:
                self._undo = None
            if self._saved(name):
                self.delete(name)
                done.append(f"{name} deleted")
        self.deleted = set()
        for old, new in list(self.renames.items()):
            self.rename(old, new)
            for d in (self.pending, self.pending_settings, self.excluded, self.new_planes, self.dropped_planes):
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
                st = dict(self.pending_settings.get(name) or {})
                if self._saved(name) and self.faces.setting(name, "planes"):
                    st["planes"] = None
                entries[name] = (members, st or None, self._other_members(name))
            self._save_many(entries)
            done += list(entries)
        self.pending, self.pending_settings = {}, {}  # the last P's record kept: < > replace it (as Mark's)
        if self.new_planes or self.dropped_planes:
            done += self._save_planes()
        if self.excluded:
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
        save_faces(self._root(), faces)
        self.faces = faces
        names = set(self.excluded)
        self.excluded = {}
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
        fit = self.fits.get((name, source)) or {}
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
        and χ²."""
        name = self.selected()
        if not self._saved(name) or self.changed(name):
            raise UserError(f"{self.shown_name(name)} is not saved yet: Save All (Ctrl+S) first")
        for k in self.plane_numbers(name):
            self._fit(name, k)
        self.fill_tree()

    def fit_all(self) -> None:
        for name in self.names():
            if self._saved(name) and not self.changed(name):
                for k in self.plane_numbers(name):
                    self._fit(name, k)
        self.fill_tree()

    def _fit(self, name: str, k: int = 0) -> None:
        from cloudet.reduction.multiscan import run_multiscan_reduction
        from cloudet.registration.named_faces import face_spec

        root = self._root()
        models = []
        try:
            spec = face_spec(self.faces, name, k)
            recipe = {"version": 3, "units": "mm", "faces": {name: spec}, "construct": [], "export": [name]}
            res = self.win.compute_with_pump(lambda: run_multiscan_reduction(root, recipe, model_out=models))
        except (KeyError, ValueError, FileNotFoundError) as e:
            self.fits[(name, k)] = {"error": str(e)}
            self.win.status(f"{name}/p{k}: {e}")
            return
        rec = dict(res.planes[name])
        m = models[0]
        if name in m.gls and name in m.photo:
            g, ph = m.gls[name], m.photo[name]
            c = ph.points.mean(axis=0)
            L = np.array([1.0, float((c - g["a"]) @ g["eu"]), float((c - g["a"]) @ g["ev"])])
            rec["merge"] = {**(rec.get("merge") or {}), "photo_sigma_um": float(np.sqrt(L @ g["Cy"][-3:, -3:] @ L)) * 1e3}
        self.fits[(name, k)] = rec
        self.win.status(f"{name}/p{k}: {self._quality(name, k)}")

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
            for d in (self.pending, self.pending_settings, self.excluded, self.new_planes):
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

    def _apply_settings(self) -> None:
        self.set_face_settings(self.selected(), delta_mm=self.delta_spin.value() / 1e3,
                               llp=str(self.llp_combo.currentData()))

    # ------------------------------------------------------------------ the selected group over the view

    def sync_layer(self) -> None:
        """The selected face (its scans' saved planes' inliers, or its picks) drawn over the view (registered
        frame, as Measure's view); with V (only the selected), the scans' clouds are left out by the Review
        listener."""
        plotter = self.win.plotter
        if plotter is None:
            return
        name = self.selected_name if self.win.workspace == "measure" else None
        T = self.win.review_panel.registered()
        key = None
        pts = []
        if name is not None:
            drop = self.excluded_scans(name)
            if name in self.pending:
                for sid, pm in self.pending[name].items():
                    if sid in drop:
                        continue
                    if pm.points is not None and sid in T:
                        pts.append(pm.points @ T[sid][:3, :3].T + T[sid][:3, 3])
            elif self.faces is not None and name in self.faces.faces:
                for m in self.faces.faces[name]:
                    if m.scan in drop:
                        continue
                    hit = self.planes.get(m.key)
                    if hit is not None and m.scan in T:
                        pts.append(np.asarray(hit[1]["points"]) @ T[m.scan][:3, :3].T + T[m.scan][:3, 3])
            if pts:
                key = (name, id(self.pending.get(name)), id(self.faces), sum(len(p) for p in pts), id(T),
                       frozenset(drop))
        if key == self._layer_key:
            return
        self._layer_key = key
        plotter.remove_actor(LAYER_ACTOR, render=False)
        if key is None:
            return
        import pyvista as pv

        P = np.vstack(pts)
        if len(P) > MAX_LAYER_POINTS:
            P = P[np.sort(np.random.default_rng(0).choice(len(P), MAX_LAYER_POINTS, replace=False))]
        v = self.win.settings.view
        plotter.add_mesh(pv.PolyData(P), color=SELECTED_COLOUR, name=LAYER_ACTOR, point_size=float(v.base_point_size) + 2,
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

    def set_face_settings(self, name: str, *, delta_mm: float | None = None, llp: str | None = None) -> None:
        """A name's δ and LLP use (faces.json settings); the steps using it are recomputed."""
        from cloudet.registration.named_faces import load_faces, save_faces

        faces = load_faces(self._root())
        if name not in faces.faces:
            raise UserError(f"no face named {name!r}")
        if llp is not None and llp not in ("full", "position"):
            raise UserError(f"LLP use must be full or position, not {llp!r}")
        faces = faces.with_settings(name, delta_mm=None if delta_mm is None else float(delta_mm), llp=llp)
        save_faces(self._root(), faces)
        self.faces = faces
        self.fill_tree()
        self.win.reduction_panel.faces_changed({name})
        self.win.status(f"face {name!r}: δ {faces.setting(name, 'delta_mm', 0.085) * 1e3:.0f} µm, "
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
