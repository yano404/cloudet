"""The new window's Mark (layout design K1–K6): the 3D view in the open scan's own frame in the middle and, as docks,
the tabs Scans · Faces with the card below on the left, the face's map (FACE MAP) on the right, the open scan's
stickers (MARKERS OF THIS SCAN) below. The computations are the old window's (:mod:`cloudet.app2.mark_model`); the
heavy ones run off the UI thread, the edits are made on it.

K1 Add scans… / a scan opened (its cloud alone, its own frame; the cones of markers.json as crosses);
K2 P on the 3D view: the face picked and fitted, added to Faces, its map shown;
K3 Detect on face; Fit marker (then a click on the map); a sticker fitted already is replaced only when asked;
K4 Measure marker points; a row chosen: the map and the 3D view go to it, the card says why it is not written;
K5 Show names (the names in 3D), the names' warnings, a name edited in the table;
K6 Save (Ctrl+S): the scans saved and every scan's stickers written to markers.json."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.ui.errors import UserError

__all__ = ["MarkWorkspace"]

BLUE, ORANGE, GREY = "#2563eb", "#d97706", "#9ca3af"
MARK_LAYOUT = {
    "areas": {"left": ["mark_browser"], "right": ["mark_map"], "bottom": ["mark_markers"]},
    "sizes": {"mark_browser": (320, None), "mark_map": (300, None), "mark_markers": (None, 220)},
}


class MarkWorkspace:
    def __init__(self, win):
        self.win = win
        self.session = None
        self.face = None  # (gid, plane_index) of the face shown
        self.sticker = None  # (gid, circle_index) chosen in the table
        self.rows = []  # the open scan's sticker rows (multiscan.StickerRow)
        self.merged = None
        self.names_on = False
        self.fit_armed = False
        self.refit = None  # (gid, circle index) Fit marker again replaces
        self._build()

    # ---------------------------------------------------------------- building

    def _build(self) -> None:
        win = self.win
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        scans = QWidget()
        sl = QVBoxLayout(scans)
        sl.setContentsMargins(0, 4, 0, 0)
        self.scan_tree = QTreeWidget()
        self.scan_tree.setHeaderLabels(["scan", "stickers · state"])
        self.scan_tree.setRootIsDecorated(False)
        self.scan_tree.currentItemChanged.connect(lambda it, _p: win.guard(lambda: self.scan_chosen(it)))
        self.scan_tree.itemDoubleClicked.connect(lambda it, _c: win.guard(lambda: self.open_scan(it.data(0, Qt.UserRole))))
        sl.addWidget(self.scan_tree, 1)
        self.add_btn = QPushButton("Add scans…")
        self.add_btn.setToolTip("PLY files added as scans of the project (scans are added in Mark only)")
        self.add_btn.clicked.connect(lambda: win.guard(self.ask_add_scans))
        row = QHBoxLayout()
        row.addWidget(self.add_btn)
        row.addStretch()
        sl.addLayout(row)
        faces = QWidget()
        fl = QVBoxLayout(faces)
        fl.setContentsMargins(0, 4, 0, 0)
        self.face_tree = QTreeWidget()
        self.face_tree.setHeaderLabels(["face (this scan)", "stickers"])
        self.face_tree.setRootIsDecorated(False)
        self.face_tree.currentItemChanged.connect(lambda it, _p: win.guard(lambda: self.face_chosen(it)))
        fl.addWidget(self.face_tree, 1)
        self.tabs.addTab(scans, "Scans")
        self.tabs.addTab(faces, "Faces")
        ll.addWidget(self.tabs, 1)
        self.card = QLabel("")
        self.card.setObjectName("card")
        self.card.setWordWrap(True)
        self.card.setTextInteractionFlags(Qt.TextSelectableByMouse)
        ll.addWidget(self.card)
        self.card_row = QHBoxLayout()
        ll.addLayout(self.card_row)
        self.card_button: dict = {}

        self.map_widget = self._build_map()
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["name", "face", "⌀ mm", "dot height µm", "also in", "status"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.DoubleClicked)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(lambda: win.guard(self.row_chosen))
        self.table.itemChanged.connect(lambda it: win.guard(lambda: self.name_edited(it)))
        markers = QWidget()
        ml = QVBoxLayout(markers)
        ml.setContentsMargins(0, 0, 0, 0)
        self.table_head = QLabel("")
        self.table_head.setObjectName("muted")
        self.table_head.setWordWrap(True)
        ml.addWidget(self.table_head)
        ml.addWidget(self.table, 1)
        ds = win.dockset
        ds.add("mark_browser", "SCANS · FACES", left, workspace="mark")
        ds.add("mark_map", "FACE MAP", self.map_widget, workspace="mark")
        ds.add("mark_markers", "MARKERS OF THIS SCAN", markers, workspace="mark")
        self.save_shortcut = QShortcut(QKeySequence.Save, win)
        self.save_shortcut.setContext(Qt.WindowShortcut)
        self.save_shortcut.activated.connect(lambda: win.workspace == "mark" and win.guard(self.save))

    def _build_map(self) -> QWidget:
        import pyqtgraph as pg

        from cloudet.ui.uv_plot import UVSelectViewBox

        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        self.map_head = QLabel("Pick a face (P on the 3D view) to see its map.")
        self.map_head.setWordWrap(True)
        self.map_head.setObjectName("muted")
        lay.addWidget(self.map_head)
        self.map_vb = UVSelectViewBox.create(None, on_click=self.map_clicked)
        self.map_plot = pg.PlotWidget(viewBox=self.map_vb)
        self.map_plot.setBackground("w")
        self.map_plot.setLabel("bottom", "u mm")
        self.map_plot.setLabel("left", "v mm")
        self.map_image = pg.ImageItem()
        self.map_plot.addItem(self.map_image)
        self.map_rings: list = []
        lay.addWidget(self.map_plot, 1)
        self.map_note = QLabel("")
        self.map_note.setWordWrap(True)
        lay.addWidget(self.map_note)
        return w

    # ---------------------------------------------------------------- the project, the workspace shown

    def project_opened(self) -> None:
        from cloudet.app2.mark_model import MarkSession

        self.session = MarkSession(self.win.project_root, self.win.settings)
        self.face = self.sticker = None
        self.session.model.subscribe(lambda _c: None)

    def shown(self) -> None:
        """Mark shown: the scans listed, the open scan (if any) drawn in its own frame."""
        if self.session is None:
            self.project_opened()
        self.session.settings = self.win.settings
        stale = self.session.stale_scans()
        if stale:  # another window (the old one, or this one's Register) saved faces since Mark read them
            if self.session.dirty_sids():
                self.win.status(f"{', '.join(stale)}: saved in another window since Mark read them; Save here is "
                                "refused while edits are unsaved (they would replace them)")
            else:
                self.session.reload()
                self.face = self.sticker = None
                self.win.status(f"{', '.join(stale)}: read again (saved in another window)")
        self.win.run_label.setText(self.state_text())
        self.win.frame_label.setText("  frame: the scan's own (exported)")
        self.fill_scans()
        self.fill_faces()
        self.fill_table()
        self.draw_map()
        self.draw_3d()
        self.card_for_selection()

    def state_text(self) -> str:
        s = self.session
        if s is None or s.open_sid is None:
            return ""
        dirty = s.dirty_sids()
        if dirty:
            return f"<span style='color:#b45309'>unsaved ({', '.join(x.replace('scan_', '') for x in dirty)})</span>"
        return "saved"

    def visible(self) -> bool:
        return self.win.workspace == "mark"

    def changed(self) -> None:
        """After an edit: everything that shows the open scan's state follows — only while Mark is shown (the 3D
        view and the top row are shared with Register; :meth:`shown` draws them again from the state)."""
        if not self.visible():
            return
        self.win.run_label.setText(self.state_text())
        self.fill_scans()
        self.fill_faces()
        self.fill_table()
        self.draw_map()
        self.draw_3d()
        self.card_for_selection()

    # ---------------------------------------------------------------- K1: scans

    def fill_scans(self) -> None:
        s = self.session
        t = self.scan_tree
        keep = s.open_sid
        t.blockSignals(True)
        t.clear()
        warned = self._warned_scans()
        for sid in s.scan_ids():
            n = sum(len(g.entities("circle")) for g in s.model.summaries(sid))
            state = []
            if sid == s.open_sid:
                state.append("open")
            state.append("unsaved" if s.dirty(sid) else "saved")
            if warned.get(sid):
                state.append(f"⚠ {warned[sid]}")
            it = QTreeWidgetItem([sid, f"{n} · " + ", ".join(state)])
            it.setData(0, Qt.UserRole, sid)
            if s.dirty(sid) or warned.get(sid):
                it.setForeground(1, QBrush(QColor(ORANGE)))
            t.addTopLevelItem(it)
            if sid == keep:
                t.setCurrentItem(it)
        t.resizeColumnToContents(0)
        t.blockSignals(False)

    def _warned_scans(self) -> dict:
        out: dict = {}
        for r in self.rows_all():
            if r.warnings or not r.used:
                out[r.scan] = out.get(r.scan, 0) + 1
        return out

    def rows_all(self) -> list:
        return list(getattr(self, "_rows_all", []))

    def scan_chosen(self, item) -> None:
        if item is None:
            return
        sid = item.data(0, Qt.UserRole)
        s = self.session
        n = sum(len(g.entities("circle")) for g in s.model.summaries(sid))
        scan = s.scans().get(sid)
        cones = len(self._cones(sid))
        buttons = [] if sid == s.open_sid else [("Open", lambda: self.open_scan(sid), "Its cloud read, shown alone "
                                                                                    "in its own frame")]
        self.set_card(f"<b>{sid.upper()}</b>" + (" · open" if sid == s.open_sid else "")
                      + f"<br>points {getattr(scan, 'n_points', 0) or 0:,} · stickers {n} · cones {cones} (from "
                        "Register, shown as crosses)" + ("<br><span style='color:#b45309'>unsaved</span>"
                                                         if s.dirty(sid) else ""), buttons)

    def ask_add_scans(self) -> None:
        files = self.win.ask_open_files("Add scans", "Point clouds (*.ply)")
        if not files:
            return
        new = self.session.add_scans(files)
        self.win.refresh_from_disk(precheck=False)
        self.fill_scans()
        self.win.status(f"added {', '.join(new)} (scans.json)")

    def open_scan(self, sid: str) -> None:
        """A scan opened: its cloud read off the UI thread, then shown alone in its own frame with its faces."""
        s = self.session
        if sid == s.open_sid:
            return
        self.win.status(f"reading {sid}'s cloud …")

        def done(points):
            s.open_scan(sid, points)  # the scan left keeps its edits in the model (unsaved, listed), as the old window
            self.face = self.sticker = None
            self.fit_armed = False
            self.win.status(f"{sid} opened: {len(points):,} points · P on the 3D view picks a face")
            self.changed()

        self.win.start_job("mark_open", lambda _c: s.read_cloud(sid), done)

    def _cones(self, sid: str) -> list:
        from cloudet.registration.markers import load_markers
        from cloudet.registration.stickers import STICKER_CLASS

        try:
            ms = load_markers(self.win.project_root)
        except (OSError, ValueError):
            return []
        return [o for o in (ms.observations if ms is not None else []) if o.scan == sid and o.kind != STICKER_CLASS]

    # ---------------------------------------------------------------- K2: faces

    def fill_faces(self) -> None:
        s = self.session
        t = self.face_tree
        t.blockSignals(True)
        t.clear()
        if s.open_sid is not None:
            for g in s.groups():
                if not g.entities("plane"):
                    continue
                n = len(g.entities("circle"))
                it = QTreeWidgetItem([f"{g.name}", f"{n} found" if n else "—"])
                it.setData(0, Qt.UserRole, g.id)
                t.addTopLevelItem(it)
                if self.face is not None and self.face[0] == g.id:
                    t.setCurrentItem(it)
        t.blockSignals(False)

    def face_chosen(self, item) -> None:
        if item is None:
            return
        self.face = (int(item.data(0, Qt.UserRole)), 0)
        self.sticker = None
        self.fit_armed = False
        self.draw_map()
        self.draw_3d()
        self.fill_table()
        self.card_for_selection()

    def picked(self, point) -> None:
        """P on the 3D view (the open scan's own frame): the face there picked and fitted (off the UI thread)."""
        s = self.session
        if s is None or s.open_sid is None:
            raise UserError("open a scan first (Scans tab)")
        snap = s.snapshot()
        self.win.status(f"picking a face at {np.round(point, 1)} (local plane, then its fit) …")

        def done(picked):
            try:
                gid = s.pick_store(picked)  # refused for another opening (MarkError)
            except Exception as e:
                raise UserError(str(e)) from e
            self.face = (gid, 0)
            self.sticker = None
            g = s.model.group(gid)
            p = g.entities("plane")[0]
            self.tabs.setCurrentIndex(1)
            self.win.status(f"{g.name}: {len(g.indices):,} points, plane mad {float(p['mad_sigma_mm']) * 1e3:.0f} µm "
                            "· Detect on face finds its stickers")
            self.changed()

        self.win.start_job("mark_pick", lambda _c: s.pick_compute(point, snap), done)

    def face_text(self, gid: int) -> str:
        g = self.session.model.group(gid)
        p = g.entities("plane")[0] if g.entities("plane") else {}
        n = len(g.entities("circle"))
        return (f"<b>FACE {g.name}</b> · {self.session.open_sid}<br>{len(g.indices):,} points · plane mad "
                f"{float(p.get('mad_sigma_mm') or 0) * 1e3:.0f} µm · {n} sticker{'s' if n != 1 else ''}<br>"
                "<span style='color:#666'>Which object's face is not entered here: after the registration, the "
                "photogrammetry names of its stickers tell it.</span>")

    # ---------------------------------------------------------------- the face map

    def draw_map(self) -> None:
        import pyqtgraph as pg

        from cloudet.ui.uv_plot import rdbu_r_colormap

        vb = self.map_vb
        for r in self.map_rings:
            vb.removeItem(r)
        self.map_rings = []
        s = self.session
        if s is None or self.face is None or s.open_sid is None:
            self.map_image.clear()
            self.map_head.setText("Pick a face (P on the 3D view) to see its map.")
            self.win.dockset.mark("mark_map", "")
            return
        gid, pk = self.face
        try:
            fm = s.face_map(gid, pk)
        except Exception as e:  # noqa: BLE001 - the map is a view: said, the rest works
            self.map_image.clear()
            self.map_head.setText(f"no map: {e}")
            return
        g = s.model.group(gid)
        uv = fm.uv
        img = np.asarray(uv["mean"], float) * 1e3  # µm
        vlim = float(uv["vlim_mm"]) * 1e3
        self.map_image.setImage(np.nan_to_num(img, nan=0.0), levels=(-vlim, vlim))
        self.map_image.setLookupTable(rdbu_r_colormap().getLookupTable(nPts=256))
        ue, ve = np.asarray(uv["u_edges"], float), np.asarray(uv["v_edges"], float)
        from PySide6.QtCore import QRectF

        self.map_image.setRect(QRectF(ue[0], ve[0], ue[-1] - ue[0], ve[-1] - ve[0]))
        by = {(r.group_id, r.circle_index): r for r in self.rows}
        for c in g.entities("circle"):
            uc, vc = s.world_to_uv(fm, c["center"])
            r = 0.5 * float(c.get("diameter_mm") or 20.32)
            row = by.get((gid, int(c.get("circle_index", 0))))
            colour = GREY if row is not None and not row.used else (ORANGE if row is not None and row.warnings else BLUE)
            chosen = self.sticker == (gid, int(c.get("circle_index", 0)))
            t = np.linspace(0, 2 * np.pi, 64)
            ring = pg.PlotCurveItem(uc + r * np.cos(t), vc + r * np.sin(t), pen=pg.mkPen(colour, width=4 if chosen else 2))
            vb.addItem(ring)
            self.map_rings.append(ring)
            if self.names_on:
                txt = pg.TextItem(str((row.export_name or row.name) if row else c.get("name", "")), color=colour,
                                  anchor=(0.5, 1.4))
                txt.setPos(uc, vc)
                vb.addItem(txt)
                self.map_rings.append(txt)
        self.map_head.setText(f"{g.name} of {s.open_sid} · residual to the face (µm, ±{vlim:.0f}) · "
                              + ("<b>Fit marker: click a sticker on the map</b>" if self.fit_armed else
                                 "rings: blue fitted · orange warning · grey not written"))
        self.win.dockset.mark("mark_map", f"{g.name} of {s.open_sid}")

    def map_clicked(self, u: float, v: float) -> bool:
        """A click on the map: Fit marker there when it waits for one; else the sticker under it chosen."""
        s = self.session
        if s is None or self.face is None:
            return False
        gid, pk = self.face
        if self.fit_armed:
            self.win.guard(lambda: self.fit_marker_at(u, v))
            return True
        try:
            fm = s.face_map(gid, pk)
        except Exception as e:  # noqa: BLE001 - said
            self.win.guard(lambda: (_ for _ in ()).throw(UserError(str(e))))
            return True
        best = None
        for c in s.model.group(gid).entities("circle"):
            uc, vc = s.world_to_uv(fm, c["center"])
            d = float(np.hypot(uc - u, vc - v))
            if d <= 0.5 * float(c.get("diameter_mm") or 20.32) and (best is None or d < best[0]):
                best = (d, int(c.get("circle_index", 0)))
        if best is not None:
            self.win.guard(lambda: self.select_sticker(gid, best[1]))
            return True
        return False

    # ---------------------------------------------------------------- K3: stickers

    def detect(self) -> None:
        s = self.session
        if self.face is None:
            raise UserError("choose a face first (Faces tab, or P on the 3D view)")
        gid, pk = self.face
        snap = s.snapshot()
        digest = s.model.group(gid).digest
        self.win.status(f"detecting stickers on {s.model.group(gid).name} (both sides, then each rim fitted) …")

        def done(res):
            entries, missed = res
            self._store(gid, entries, missed, "detected", snap, digest)

        self.win.start_job("mark_detect", lambda _c: s.detect(gid, pk, snap), done)

    def _store(self, gid, entries, missed, how, snap, digest, *, replace: bool = False) -> None:
        """Store what was computed on ``snap`` for the face as it was (``digest``): the one way circles are stored.
        The question (a sticker fitted already) is asked first; the check comes after it, just before the store
        (the store itself refuses another opening or a changed face)."""
        s = self.session
        try:
            s.check(snap, gid, digest)
        except Exception as e:
            raise UserError(str(e)) from e
        if not entries:
            self.win.status(f"no sticker {how}" + (f" ({'; '.join(missed)})" if missed else ""))
            return
        dup = s.duplicates(entries)
        if dup and not replace:
            box = QMessageBox(QMessageBox.Question, "Sticker already fitted",
                              "The same sticker already has a circle:\n\n" + "\n".join(dup)
                              + "\n\nReplace it (the new circle keeps its name), or add nothing?",
                              QMessageBox.Cancel, self.win)
            rep = box.addButton("Replace", QMessageBox.AcceptRole)
            self.win.run_dialog(box)
            if box.clickedButton() is not rep:
                self.win.status("nothing stored: " + "; ".join(dup))
                return
            replace = True
        try:
            stored = s.store(gid, entries, replace=replace, snap=snap, digest=digest)
        except Exception as e:
            raise UserError(str(e)) from e
        self.changed()
        self.win.status(f"{len(stored)} sticker(s) {how}: {', '.join(c['name'] for c in stored)}"
                        + (f"; {len(missed)} not fitted: {'; '.join(missed)} (Fit marker by hand)" if missed else ""))

    def arm_fit(self, on: bool) -> None:
        if on and self.face is None:
            raise UserError("choose a face first")
        self.fit_armed = bool(on)
        if not on:
            self.refit = None
        self.draw_map()
        self.win.status("Fit marker: click a sticker on the map (the button again to stop)" if on else "")
        self.card_for_selection()

    def fit_marker_at(self, u: float, v: float) -> None:
        s = self.session
        gid, pk = self.face
        snap, digest = s.snapshot(), s.model.group(gid).digest
        again = self.refit[1] if self.refit is not None and self.refit[0] == gid else None
        try:
            entry = s.fit_marker(gid, u, v, pk, replacing=again)
        except Exception as e:
            raise UserError(str(e)) from e
        self.fit_armed = False
        self.refit = None
        self._store(gid, [entry], [], "fitted again" if again is not None else "fitted by hand", snap, digest,
                    replace=again is not None)

    # ---------------------------------------------------------------- K4: marker points

    def measure(self) -> None:
        s = self.session
        if s.open_sid is None:
            raise UserError("open a scan first")
        sid = s.open_sid
        snap = s.snapshot()
        fp = s.model.doc(sid).fingerprint
        self.win.status(f"measuring the marker points of {sid} (the top of each silver dot) …")

        def done(res):
            edits, unmeasurable = res
            try:
                s.apply_measure(edits, snap, fp)  # refused for another opening or a changed scan
            except Exception as e:
                raise UserError(str(e)) from e
            self.changed()
            self.win.status(f"{sid}: {len(edits)} sticker(s) measured again"
                            + (f"; no marker point for {', '.join(unmeasurable)} (reasons in the table)"
                               if unmeasurable else ""))

        self.win.start_job("mark_measure", lambda _c: s.measure(snap), done)

    # ---------------------------------------------------------------- the table (K3–K5)

    def fill_table(self) -> None:
        s = self.session
        t = self.table
        t.blockSignals(True)
        t.setRowCount(0)
        self.rows = []
        if s is None or s.open_sid is None:
            t.blockSignals(False)
            self.table_head.setText("Open a scan (Scans tab) to see its stickers.")
            return
        try:
            rows, merged = s.table()
        except Exception as e:  # noqa: BLE001 - said; the table stays empty
            self._rows_all, self.merged = [], None
            t.blockSignals(False)
            self.table_head.setText(f"the stickers cannot be listed: {e}")
            return
        self._rows_all, self.merged = rows, merged
        sid = s.open_sid
        names_by = {}
        for r in rows:
            names_by.setdefault(r.export_name or r.name, set()).add(r.scan)
        self.rows = [r for r in rows if r.scan == sid]
        groups = {g.id: g.name for g in s.groups()}
        t.setRowCount(len(self.rows))
        for i, r in enumerate(self.rows):
            name = r.export_name or r.name or ""
            also = sorted(x for x in names_by.get(name, ()) if x != sid)
            status = "✓" if r.used and not r.warnings else (("⚠ " if r.warnings else "not written: ") +
                                                            ("; ".join(r.warnings) or r.status))
            vals = [name, groups.get(r.group_id, "?"), f"{r.diameter_mm:.2f}",
                    "" if r.dot_height_mm is None else f"{r.dot_height_mm * 1e3:.0f}",
                    ", ".join(x.replace("scan_", "") for x in also) or "—", status]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setToolTip(v)
                if j:
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                if not r.used:
                    it.setForeground(QBrush(QColor(GREY)))
                elif r.warnings and j == 5:
                    it.setForeground(QBrush(QColor(ORANGE)))
                t.setItem(i, j, it)
            t.item(i, 0).setData(Qt.UserRole, (r.group_id, r.circle_index))
            if self.sticker == (r.group_id, r.circle_index):
                t.selectRow(i)
        t.resizeColumnsToContents()
        t.blockSignals(False)
        mine = [w for w in merged.warnings if sid in w]
        n_used = sum(1 for r in self.rows if r.used)
        self.table_head.setText(f"stickers of {sid}: {len(self.rows)} · {n_used} written by Save · "
                                f"{len(self.rows) - n_used} not written (grey, why in status)"
                                + (f" · <span style='color:#b45309'>names: {len(mine)} warning(s)</span>" if mine else "")
                                + " · marker point = top of the silver dot")
        self.win.dockset.mark("mark_markers", sid)

    def row_chosen(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        key = self.table.item(rows[0].row(), 0).data(Qt.UserRole)
        if key is not None:
            self.select_sticker(*key)

    def select_sticker(self, gid: int, index: int) -> None:
        """A sticker chosen (a row, a ring): the map and the 3D view go to it, the card says its state."""
        self.sticker = (gid, index)
        if self.face is None or self.face[0] != gid:
            self.face = (gid, 0)
            self.fill_faces()
        self.draw_map()
        s = self.session
        c = next((c for c in s.model.group(gid).entities("circle") if int(c.get("circle_index", 0)) == index), None)
        if c is not None:
            fm = s.face_map(gid, 0)
            uc, vc = s.world_to_uv(fm, c["center"])
            self.map_vb.setRange(xRange=(uc - 40, uc + 40), yRange=(vc - 40, vc + 40), padding=0)
        self.draw_3d(focus=c)
        self.card_for_selection()

    def name_edited(self, item) -> None:
        if item.column() != 0:
            return
        key = self.table.item(item.row(), 0).data(Qt.UserRole)
        name = item.text().strip()
        if key is None:
            return
        try:
            self.session.rename(key[0], key[1], name)
        except Exception:
            self.fill_table()  # the name as it is
            raise
        self.changed()  # the table filled again (the item edited is gone)
        self.win.status(f"sticker named {name} (Save keeps it: names win over positions)")

    def remove_sticker(self) -> None:
        if self.sticker is None:
            return
        gid, index = self.sticker
        self.session.remove_circle(gid, index)
        self.sticker = None
        self.changed()
        self.win.status("the circle removed (Save writes markers.json without it)")

    def refit_sticker(self) -> None:
        """Fit marker again: Fit marker waits for a click on the map; the new circle replaces this one (keeping its
        name) only when the fit succeeds — the circle stays as it is until then."""
        if self.sticker is None:
            return
        self.refit = self.sticker
        self.fit_armed = True
        self.draw_map()
        self.win.status("Fit marker again: click the sticker on the map (the circle is replaced when the fit succeeds)")

    def toggle_names(self, on: bool) -> None:
        self.names_on = bool(on)
        self.draw_map()
        self.draw_3d()
        self.card_for_selection()

    # ---------------------------------------------------------------- K6: Save

    def save(self) -> None:
        s = self.session
        if s is None:
            return
        try:
            saved, text = s.save()
        except Exception as e:
            raise UserError(f"not saved: {e}") from e
        finally:
            self.changed()  # what is saved now, shown (a part done before a failure included)
        self.win.status(f"saved {', '.join(saved) or 'nothing new'} · {text}")
        self.saved_text = text

    def confirm_close(self, action: str = "Close the window") -> bool:
        """Unsaved Mark edits: asked before they would be lost (Save / Discard / Cancel), as the old window asks.
        False: keep everything (cancelled, or Save failed)."""
        s = self.session
        if s is None or not s.dirty_sids():
            return True
        dirty = s.dirty_sids()
        box = QMessageBox(QMessageBox.Warning, "Unsaved faces",
                          f"Unsaved faces in {len(dirty)} scan(s): {', '.join(dirty)}\n\n{action}?",
                          QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, self.win)
        box.setDefaultButton(QMessageBox.Save)
        ans = self.win.run_dialog(box)
        if ans == QMessageBox.Save:
            try:
                self.save()
            except Exception as e:  # noqa: BLE001 - said; the window stays open with the edits
                self.win.status(f"error: {e}")
                return False
            return True
        if ans == QMessageBox.Discard:
            s.model.discard_all()
            return True
        return False

    # ---------------------------------------------------------------- the card, the 3D view

    def set_card(self, text: str, buttons=()) -> None:
        from PySide6.QtWidgets import QCheckBox

        self.card.setText(text)
        while self.card_row.count():
            w = self.card_row.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.card_button = {}
        for b in buttons:
            label, fn, tip = b[:3]
            check = b[3] if len(b) > 3 else None
            if check is not None:
                w = QCheckBox(label)
                w.setChecked(bool(check))
                w.toggled.connect(lambda on, f=fn: self.win.guard(lambda: f(on)))
            else:
                w = QPushButton(label)
                w.clicked.connect(lambda _=False, f=fn: self.win.guard(f))
            w.setToolTip(tip)
            self.card_row.addWidget(w)
            self.card_button[label] = w

    def card_for_selection(self) -> None:
        s = self.session
        if s is None:
            return
        if self.sticker is not None:
            gid, index = self.sticker
            r = next((r for r in self.rows if (r.group_id, r.circle_index) == (gid, index)), None)
            if r is not None:
                why = "; ".join(r.warnings) if r.warnings else ("" if r.used else r.status)
                self.set_card(f"<b>{r.export_name or r.name}</b> · {r.scan}<br>"
                              + (f"<span style='color:#b45309'>⚠ {why}</span>" if why else "fitted, written by Save ✓")
                              + ("<br><span style='color:#666'>not written: kept in the table with its reason</span>"
                                 if not r.used else ""),
                              [("Fit marker again", self.refit_sticker, "Remove this circle and fit it again by a click "
                                                                        "on the map"),
                               ("Remove", self.remove_sticker, "Remove this circle (Save writes markers.json without it)")])
                return
        if self.face is not None and s.open_sid is not None:
            self.set_card(self.face_text(self.face[0]),
                          [("Detect on face", self.detect, "Find the stickers on this face (each then fitted by its rim)"),
                           ("Fit marker", self.arm_fit, "Then click a sticker on the map: its rim fitted there",
                            self.fit_armed),
                           ("Measure marker points", self.measure, "The marker point of every sticker of this scan: the "
                                                                    "top of its silver dot"),
                           ("Show names", self.toggle_names, "The stickers' names on the map and in 3D", self.names_on),
                           ("Save", self.save, "Save the scans and write markers.json (Ctrl+S)")])
            return
        it = self.scan_tree.currentItem()
        if it is not None:
            self.scan_chosen(it)

    def draw_3d(self, focus=None) -> None:
        if not self.visible():  # the 3D view is Register's while Register is shown
            return
        s = self.session
        v = self.win.view3d
        if s is None or s.open_sid is None:
            v.show_focus({"scans": [], "points": [], "lines": [], "label": "Mark · open a scan (Scans tab)"})
            return
        sid = s.open_sid
        by = {(r.group_id, r.circle_index): r for r in self.rows}
        pts = []
        for g in s.groups():
            for c in g.entities("circle"):
                r = by.get((g.id, int(c.get("circle_index", 0))))
                colour = GREY if r is not None and not r.used else (ORANGE if r is not None and r.warnings else BLUE)
                label = str((r.export_name or r.name) if r else c.get("name", "")) if self.names_on else ""
                pts.append((np.asarray(c["center"], float), colour, label))
        for o in self._cones(sid):
            pts.append((np.asarray(o.xyz, float), "#dc2626", f"✕ {o.marker} (cone, shown only)"))
        v.on_pick = self.picked
        v.show_focus({"scans": [sid], "own": True, "pick": "key", "points": pts, "lines": [],
                      "fit": "point" if focus is not None else None, "keep_camera": focus is None,
                      "focus_point": None if focus is None else np.asarray(focus["center"], float),
                      "label": f"{sid} · its own frame · P picks a face" + (" · names on" if self.names_on else "")})
