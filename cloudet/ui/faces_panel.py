"""Measure's Browser (stage 3): the named faces as Mark's group tree, the scans to overlay, and the actions
of Mark's group list, for faces taken on every registered scan at once.

* Tab **Faces**: one row per named face (across the scans) with Mark's columns — name, geometry (plane, δ,
  LLP use, stickers), points, quality (after Fit: the merged plane's 1σ and its GLS χ²: ok / warn); its
  children (closed) each scan's LLP plane (points, mad) and the photogrammetry plane (stickers). A face P
  picked and not saved yet is a row marked with *; Ctrl+S saves it (a group of its name per scan and
  measure/faces.json). Double-click renames. The selected face is drawn over the view and its scans'
  differences come in the Review dock.
* Tab **Scans**: the scans overlaid in the registered frame (Register's list).
* Under the tree, Mark's buttons: Fit, Fit All, From stickers…, Delete, Save All; the selected face's δ and
  LLP use. Keys as in Mark: P, < >, F, M (add the next pick to the selected face), V (only the selected
  face), Backspace, Ctrl+S.

The named faces' storage is :mod:`cloudet.registration.named_faces`; the picks become Measure groups through
the model (:meth:`_save_many`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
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
MAX_LAYER_POINTS = 60_000  # the selected face, drawn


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
    """Measure's Browser: the named faces (Faces tab), the overlaid scans (Scans tab), Mark's actions."""

    box = None
    tabs = None
    tree = None
    count_label = None
    delta_spin = None
    llp_combo = None
    detail_row = None
    stickers_dialog = None
    sticker_tree = None
    sticker_label = None
    fit_btn = None
    delete_btn = None

    def __init__(self, win):
        self.win = win
        self.faces = None  # NamedFaces as on disk
        self.planes: dict = {}  # (scan, phase, group, plane_index) -> (FacePlane, quality with points)
        self._signatures: dict = {}
        self.pending: dict = {}  # name -> {scan: PickMember}: picked, not saved yet (Ctrl+S saves)
        self.deleted: set = set()  # saved faces deleted, not written until Save All (as Mark's groups; D87)
        self.renames: dict = {}  # saved name -> its new name, written at Save All
        self.fits: dict = {}  # name -> the merged plane's record (after Fit)
        # (name, its members before the last P — None for a new face —, "new" | "join"): what < > replace; kept
        # past Save All, as Mark's < > replace the last group made even when it is saved
        self._undo = None
        self.selected_name = None
        self._layer_key = None
        self._filling = False
        self._project = None  # the project the unsaved faces belong to (Add scans keeps them; review 3)

    # ------------------------------------------------------------------ the Browser

    def build_browser(self, layout) -> None:
        """Measure's (and Register's) part of the Browser: the Faces and Scans tabs (Register shows Scans only)."""
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        tabs = QTabWidget()
        faces = QWidget()
        fl = QVBoxLayout(faces)
        fl.setContentsMargins(0, 4, 0, 0)
        hdr = QHBoxLayout()
        title = QLabel("FACES")
        title.setObjectName("sectionTitle")
        hdr.addWidget(title)
        hdr.addStretch()
        self.count_label = QLabel("0")
        self.count_label.setObjectName("muted")
        hdr.addWidget(self.count_label)
        fl.addLayout(hdr)
        t = QTreeWidget()
        t.setHeaderLabels(["name", "geometry", "points", "quality"])  # Mark's group tree's columns
        t.setColumnWidth(0, 110)
        t.setColumnWidth(1, 220)
        t.setAlternatingRowColors(True)
        t.setToolTip("Named faces across the scans (* not saved yet). Double-click a name to rename; the scans' "
                     "planes and the photogrammetry plane are its children")
        t.itemChanged.connect(lambda item, col: self.win.guard(lambda: self._item_renamed(item, col), busy=False))
        t.currentItemChanged.connect(lambda cur, _prev: self.win.guard(lambda: self._on_select(cur), busy=False))
        fl.addWidget(t, stretch=1)
        self.tree = t
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        self.fit_btn = QPushButton("Fit")
        self.fit_btn.setObjectName("primaryBtn")
        self.fit_btn.setToolTip("The selected face merged over its scans (and its photogrammetry): 1σ and χ² (key F)")
        self.fit_btn.clicked.connect(lambda: self.win.guard(self.fit_selected))
        grid.addWidget(self.fit_btn, 0, 0)
        fit_all = QPushButton("Fit All")
        fit_all.setObjectName("secondaryBtn")
        fit_all.setToolTip("Every saved face merged")
        fit_all.clicked.connect(lambda: self.win.guard(self.fit_all))
        grid.addWidget(fit_all, 0, 1)
        stick = QPushButton("From stickers…")
        stick.setObjectName("secondaryBtn")
        stick.setToolTip("Faces from the photogrammetry's sticker groups (Extract / Extract all)")
        stick.clicked.connect(lambda: self.win.guard(self.open_stickers, busy=False))
        grid.addWidget(stick, 0, 2)
        self.delete_btn = QPushButton("Delete")
        self.delete_btn.setObjectName("dangerBtn")
        self.delete_btn.setToolTip("Delete the selected face (its groups too). Backspace does the same")
        self.delete_btn.clicked.connect(lambda: self.win.guard(self.delete_selected))
        grid.addWidget(self.delete_btn, 0, 3)
        fl.addLayout(grid)
        save = QPushButton("Save All")
        save.setObjectName("primaryBtn")
        save.setToolTip("Save the faces picked and not saved yet (Ctrl+S)")
        save.clicked.connect(lambda: self.win.guard(self.save_pending))
        fl.addWidget(save)
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(QLabel("δ µm"))
        self.delta_spin = QDoubleSpinBox()
        self.delta_spin.setRange(0.0, 1000.0)
        self.delta_spin.setDecimals(0)
        self.delta_spin.setValue(85.0)
        self.delta_spin.setToolTip("The selected face's LLP offset error δ (mirror bias)")
        self.delta_spin.setMinimumWidth(self.delta_spin.sizeHint().width())
        rl.addWidget(self.delta_spin)
        rl.addWidget(QLabel("LLP"))
        self.llp_combo = QComboBox()
        self.llp_combo.addItem("position only", "position")
        self.llp_combo.addItem("full", "full")
        self.llp_combo.setToolTip("position only: each LLP plane's position at its centre (the direction from the "
                                  "photogrammetry plane); full: also its direction")
        rl.addWidget(self.llp_combo)
        apply = QPushButton("Apply")
        apply.setObjectName("secondaryBtn")
        apply.setToolTip("Set δ and the LLP use of the selected face")
        apply.clicked.connect(lambda: self.win.guard(self._apply_settings))
        rl.addWidget(apply)
        rl.addStretch(1)
        row.setVisible(False)
        fl.addWidget(row)
        self.detail_row = row
        tabs.addTab(faces, "Faces")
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
        """Measure: the Faces and Scans tabs (Faces first); Register: the Scans tab only; Mark: none."""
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

    def sync_project(self) -> None:
        """A project opened or changed: its names; nothing pending carries over."""
        from cloudet.registration.named_faces import NamedFaces, load_faces

        same = self.win.project_root is not None and self._project == Path(self.win.project_root).resolve()
        self.planes, self._signatures = {}, {}
        if not same:  # another project (switching asked first): its unsaved faces are not this one's
            self.pending, self.fits, self.deleted, self.renames = {}, {}, set(), {}
            self._undo = self.selected_name = None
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
            self.win.status(f"reading the faces' planes in {', '.join(stale)} ...")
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
            self.fits.pop(n, None)
        self.refresh()
        self.win.reduction_panel.faces_changed(set(names))

    # ------------------------------------------------------------------ the tree

    def names(self) -> list[str]:
        """The faces' stored names: saved ones (deleted or renamed included), then picked and not saved."""
        saved = self.faces.names() if self.faces is not None else []
        return [*saved, *[n for n in self.pending if n not in saved]]

    def shown_name(self, name: str) -> str:
        return self.renames.get(name, name)

    def unsaved(self) -> list[str]:
        """What Save All would write: faces picked or joined, deleted, renamed."""
        return ([f"{self.shown_name(n)} (picked)" for n in self.pending]
                + [f"{n} (deleted)" for n in sorted(self.deleted)]
                + [f"{o} → {n} (renamed)" for o, n in self.renames.items() if o not in self.deleted])

    def fill_tree(self) -> None:
        """One row per face (saved, then picked and not saved: *), Mark's columns; children: each scan's LLP
        plane and the photogrammetry plane (closed)."""
        t = self.tree
        if t is None:
            return
        from cloudet.registration.named_faces import DEFAULT_FACE_DELTA_MM, DEFAULT_LLP

        self._filling = True
        t.blockSignals(True)
        t.clear()
        faces = self.faces
        select = None
        for name in self.names():
            saved = faces is not None and name in faces.faces
            members = faces.faces[name] if saved else ()
            pend = self.pending.get(name)
            delta = faces.setting(name, "delta_mm", DEFAULT_FACE_DELTA_MM) if saved else DEFAULT_FACE_DELTA_MM
            llp = faces.setting(name, "llp", DEFAULT_LLP) if saved else DEFAULT_LLP
            stickers = (faces.setting(name, "stickers") or []) if saved else []
            geo = f"plane · δ {delta * 1e3:.0f} µm · LLP {'position only' if llp == 'position' else 'full'}"
            if stickers:
                geo += f" · {len(stickers)} stickers"
            rows, total = [], 0
            for m in members:
                q = (self.planes.get(m.key) or (None, {}))[1]
                n = int(q.get("n_points") or 0)
                total += n
                rows.append((m.scan, f"LLP plane ({m.group}/p{m.plane_index})", f"{n:,}" if n else "",
                             f"mad {q['mad_um']:.0f} µm" if q else "not read", ("member", name, m.key)))
            for sid, pm in (pend or {}).items():
                n = int(pm.plane.get("n_points") or 0)
                total += n
                rows.append((sid, "LLP plane (picked)", f"{n:,}", f"mad {pm.plane.get('mad_sigma_mm', 0) * 1e3:.0f} µm",
                             ("picked", name, sid)))
            if stickers:
                fit = self.fits.get(name) or {}
                ph = (fit.get("merge") or {}).get("photo_sigma_um")
                rows.append(("photogrammetry", f"{len(stickers)} stickers", "",
                             "" if ph is None else f"1σ {ph:.0f} µm", ("photo", name)))
            quality = self._quality(name)
            gone = name in self.deleted
            if gone:
                quality = "deleted (Save All writes it)"
            warns = [f"{s}: {pc['why']}" for s, pc in ((self.fits.get(name) or {}).get("pick_check") or {}).items()
                     if pc.get("warn")]
            if warns:
                quality = "⚠ " + quality
            mark = " *" if (pend or gone or name in self.renames) else ""
            top = QTreeWidgetItem([self.shown_name(name) + mark, geo, f"{total:,}" if total else "", quality])
            if gone:
                f = top.font(0)
                f.setStrikeOut(True)
                top.setFont(0, f)
                for col in range(4):
                    top.setForeground(col, QBrush(QColor("#9e9e9e")))
            if warns:  # the reason under the pointer (D85)
                top.setToolTip(3, "\n".join(warns))
                top.setForeground(3, QBrush(QColor("#b45309")))
            top.setData(0, Qt.UserRole, ("face", name))
            top.setFlags(top.flags() | Qt.ItemIsEditable)
            if "warn" in quality:
                top.setForeground(3, QBrush(QColor("#b45309")))
            checks = (self.fits.get(name) or {}).get("pick_check") or {}
            for r in rows:
                ch = QTreeWidgetItem(list(r[:4]))
                pc = checks.get(r[0]) if r[4][0] == "member" else None
                if pc and pc.get("warn"):
                    ch.setText(3, "⚠ " + r[3])
                    ch.setToolTip(3, pc["why"])
                    ch.setForeground(3, QBrush(QColor("#b45309")))
                ch.setData(0, Qt.UserRole, r[4])
                ch.setFlags(ch.flags() & ~Qt.ItemIsEditable)
                top.addChild(ch)
            t.addTopLevelItem(top)
            top.setExpanded(False)
            if name == self.selected_name:
                select = top
        if select is not None:
            t.setCurrentItem(select)
        t.blockSignals(False)
        self._filling = False
        self.count_label.setText(str(t.topLevelItemCount()))
        self.detail_row.setVisible(self.selected_name is not None and faces is not None
                                   and self.selected_name in faces.faces)

    def _quality(self, name: str) -> str:
        fit = self.fits.get(name)
        if not fit:
            return "not saved" if name in self.pending and (self.faces is None or name not in self.faces.faces) else "—"
        if "error" in fit:
            return f"refused: {fit['error']}"[:80]
        sig = (fit.get("sigma") or {}).get("total_mm")
        m = fit.get("merge") or {}
        txt = "" if sig is None else f"1σ {sig * 1e3:.0f} µm"
        if m.get("dof"):
            ok = m.get("one_face", m.get("chi2", 0) <= (m.get("chi2_limit") or float("inf")))
            txt += f" · χ² {m['chi2']:.1f}/{m['dof']} {'ok' if ok else 'warn'}"
        return txt or "ok"

    def _item_renamed(self, item, col: int) -> None:
        """A name edited in the tree: kept until Save All (as Mark's renames; D87)."""
        data = item.data(0, Qt.UserRole)
        if self._filling or col != 0 or not data or data[0] != "face":
            return
        stored = data[1]
        new = item.text(0).replace(" *", "").strip()
        if new == self.shown_name(stored):
            return
        taken = {self.shown_name(n) for n in self.names() if n != stored}
        if not new or new in taken:
            self.fill_tree()
            raise UserError(f"cannot rename {self.shown_name(stored)!r} to {new!r}")
        if stored in self.pending and (self.faces is None or stored not in self.faces.faces):
            self.pending[new] = self.pending.pop(stored)  # a face not saved: its name is just its key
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
        while item is not None and item.parent() is not None:
            item = item.parent()
        data = None if item is None else item.data(0, Qt.UserRole)
        self.selected_name = data[1] if data else None
        name = self.selected_name
        saved = name is not None and self.faces is not None and name in self.faces.faces
        self.detail_row.setVisible(saved)
        if saved:
            from cloudet.registration.named_faces import DEFAULT_FACE_DELTA_MM, DEFAULT_LLP

            self.delta_spin.setValue(float(self.faces.setting(name, "delta_mm", DEFAULT_FACE_DELTA_MM)) * 1e3)
            self.llp_combo.setCurrentIndex(max(self.llp_combo.findData(self.faces.setting(name, "llp", DEFAULT_LLP)), 0))
            self._review_selected()
        self.win.view_inputs_changed()

    def _review_selected(self) -> None:
        """The selected saved face in the Review dock: picked at its first scan's plane centre, seen along its
        normal (the camera is not moved)."""
        name = self.selected_name
        T = self.win.review_panel.registered()
        for m in self.faces.faces.get(name, ()):
            hit = self.planes.get(m.key)
            if hit is None or m.scan not in T:
                continue
            p = hit[0]
            Ts = T[m.scan]
            x = Ts[:3, :3] @ p.center + Ts[:3, 3]
            self.win.review_panel.show_face_at(x, Ts[:3, :3] @ p.normal, m.scan)
            return

    def selected(self) -> str:
        if self.selected_name is None or self.selected_name not in self.names():
            raise UserError("select a face in the Faces tab")
        return self.selected_name

    # ------------------------------------------------------------------ Mark's actions

    def face_picked(self, replace: bool) -> None:
        """P made a face on the shown scans: a new face, not saved yet (as Mark's P makes a group); with M
        (Append) on, the pick joins the selected face instead. < > (``replace``) undo the last P's change and
        make it again with the face now chosen (as Mark's < > replace the last pick, saved or not: a saved face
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
            and self._undo[0] not in self.deleted else None  # a face gone or deleted: P makes a new one (as Mark)
        if undo is not None:
            name, before, mode = undo
        elif self.win.append_cb.isChecked() and self.selected_name is not None:
            name, before, mode = self.selected_name, self._members(self.selected_name), "join"
        else:
            name, before, mode = self._new_name(), None, "new"
        self.pending[name] = self._join(before, members) if mode == "join" else members
        self.fits.pop(name, None)  # its merge is of the planes before
        self._undo = (name, before, mode)
        self.selected_name = name
        self.fill_tree()
        self.win.view_inputs_changed()
        self.win.status(f"face {name} (not saved: Ctrl+S): " + ", ".join(
            f"{sid} {m.plane['n_points']:,} pts" for sid, m in self.pending[name].items()))

    def _new_name(self) -> str:
        taken = set(self.names()) | set(self.renames.values())
        k = 1
        while f"F{k}" in taken:
            k += 1
        return f"F{k}"

    def _members(self, name: str) -> dict:
        """The face's members now: as picked (not saved), else as saved."""
        base = dict(self.pending.get(name) or {})
        if not base and self.faces is not None and name in self.faces.faces:
            base = self._saved_members(name)
        return base

    @staticmethod
    def _join(base: dict, members: dict) -> dict:
        """M: the pick's members joined to the face's (``base``): per scan the points together and the plane
        fitted again; the scans only in the face kept."""
        from cloudet.registration.measure_pick import merged_member

        out = dict(base)
        for sid, m in members.items():
            out[sid] = merged_member(base.get(sid), m)
        return out

    def _other_members(self, name: str) -> tuple:
        """The saved face's members that are not its own Measure groups (Mark's planes, other groups)."""
        if self.faces is None or name not in self.faces.faces:
            return ()
        return tuple(m for m in self.faces.faces[name] if not (m.phase == "measure" and m.group == name))

    def _saved_members(self, name: str) -> dict:
        """The saved face's groups as picks (indices, points, plane fitted again from them)."""
        from cloudet.core.plyio import read_ply_xyz
        from cloudet.project.group_files import scan_group_files
        from cloudet.registration.measure_pick import PickMember, fit_member_plane

        out = {}
        for m in self._measure_groups(name):
            found, _bad = scan_group_files(self._root() / "measure" / m.scan)
            g = next((g for g in found if g.doc.get("name") == name), None)
            if g is None or g.ply is None or g.indices is None:  # not on disk (a save cut short): not dropped silently
                raise UserError(f"{m.scan}'s group {name!r} is not saved on disk: Save All first, then add the pick")
            idx = np.load(g.indices).astype(np.int64)
            pts = read_ply_xyz(g.ply)
            planes = (g.doc.get("fit") or {}).get("planes") or [{}]
            toward = np.asarray(planes[0].get("normal", [0.0, 0.0, 1.0]), dtype=np.float64)
            out[m.scan] = PickMember(m.scan, idx, fit_member_plane(pts, toward), pts)
        return out

    def save_pending(self) -> None:
        """Ctrl+S / Save All: the deletions, then the renames, then the faces picked or joined (each a group of
        its name per scan and the name in measure/faces.json)."""
        if not (self.pending or self.deleted or self.renames):
            self.win.status("no face to save")
            return
        done = []
        for name in sorted(self.deleted):
            self.pending.pop(name, None)
            self.renames.pop(name, None)
            if self._undo is not None and self._undo[0] == name:
                self._undo = None
            if self.faces is not None and name in self.faces.faces:
                self.delete(name)
                done.append(f"{name} deleted")
        self.deleted = set()
        for old, new in list(self.renames.items()):
            self.rename(old, new)
            if old in self.pending:
                self.pending[new] = self.pending.pop(old)
            if self.selected_name == old:
                self.selected_name = new
            if self._undo is not None and self._undo[0] == old:
                self._undo = (new, *self._undo[1:])
            self.renames.pop(old)
            done.append(f"{old} → {new}")
        if self.pending:
            # a saved face joined (M): its other planes (Mark's, other groups) are kept (review 1)
            entries = {name: (members, None, self._other_members(name)) for name, members in self.pending.items()}
            self._save_many(entries)
            done += list(entries)
        self.pending = {}  # the last P's record kept: < > replace the face now saved (as Mark's)
        self.fill_tree()
        self.win.status(f"saved: {', '.join(done)}")

    def fit_selected(self) -> None:
        """F: the selected face merged over its scans (and its photogrammetry plane): its 1σ and χ²."""
        name = self.selected()
        if name in self.pending:
            raise UserError(f"{name} is not saved yet: Save All (Ctrl+S) first")
        self._fit(name)
        self.fill_tree()

    def fit_all(self) -> None:
        for name in (self.faces.names() if self.faces is not None else []):
            if name not in self.pending:
                self._fit(name)
        self.fill_tree()

    def _fit(self, name: str) -> None:
        from cloudet.reduction.multiscan import run_multiscan_reduction
        from cloudet.registration.named_faces import face_spec

        root = self._root()
        spec = face_spec(self.faces, name)
        recipe = {"version": 3, "units": "mm", "faces": {name: spec}, "construct": [], "export": [name]}
        models = []
        try:
            res = self.win.compute_with_pump(lambda: run_multiscan_reduction(root, recipe, model_out=models))
        except (KeyError, ValueError, FileNotFoundError) as e:
            self.fits[name] = {"error": str(e)}
            self.win.status(f"{name}: {e}")
            return
        rec = dict(res.planes[name])
        m = models[0]
        if name in m.gls and name in m.photo:
            g, ph = m.gls[name], m.photo[name]
            c = ph.points.mean(axis=0)
            L = np.array([1.0, float((c - g["a"]) @ g["eu"]), float((c - g["a"]) @ g["ev"])])
            rec["merge"] = {**(rec.get("merge") or {}), "photo_sigma_um": float(np.sqrt(L @ g["Cy"][-3:, -3:] @ L)) * 1e3}
        self.fits[name] = rec
        self.win.status(f"{name}: {self._quality(name)}")

    def delete_selected(self) -> None:
        """Backspace / Delete: the selected face — not saved: dropped; saved: marked deleted, written at Save All
        (pressed again: kept; D87)."""
        name = self.selected()
        if name in self.pending and (self.faces is None or name not in self.faces.faces):
            self.pending.pop(name)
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

    # ------------------------------------------------------------------ the selected face over the view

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
            if name in self.pending:
                for sid, pm in self.pending[name].items():
                    if pm.points is not None and sid in T:
                        pts.append(pm.points @ T[sid][:3, :3].T + T[sid][:3, 3])
            elif self.faces is not None and name in self.faces.faces:
                for m in self.faces.faces[name]:
                    hit = self.planes.get(m.key)
                    if hit is not None and m.scan in T:
                        pts.append(np.asarray(hit[1]["points"]) @ T[m.scan][:3, :3].T + T[m.scan][:3, 3])
            if pts:
                key = (name, id(self.pending.get(name)), id(self.faces), sum(len(p) for p in pts), id(T))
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
