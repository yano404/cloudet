"""Register's Browser tabs Objects and Reference points (layout design 2026-12-01, R1, R1b, R1c/R1d to look at).

* **Objects** (read only): object › face › photogrammetry point ↔ its sticker › the scans observing that sticker,
  from :mod:`cloudet.objects.tree` (made off the UI thread: a few seconds on a large project). Points near the
  2 mm match limit, points without a sticker (nearest sticker, information only) and the stepped faces' splits
  proposed are marked; nothing is edited here (rename, move, split, use: later).
* **Reference points**: reference point › each scan's observation (in that scan's frame), from
  :mod:`cloudet.objects.reference_points` (markers.json's cones with references.json's world positions,
  covariances, sources, edits: the same data Mark's Enter markers… writes). Import… (a file with a scan column:
  probe values per scan, e.g. cones_import.csv as it is; without: world positions, none used for now), Paste rows,
  Edit table… (type, paste, read a file; every row checked before saving; Revert edits drops the unsaved ones).
  Selecting an observation shows, in Register's 3D view, every scan's observation of that point registered (the
  Registration rows' focus display), the selected one in orange.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.ui.errors import UserError, report_exception
from cloudet.ui.long_message import LongMessage
from cloudet.ui.one_at_a_time import OneAtATime
from cloudet.ui.workers import ComputeWorker

__all__ = ["RegisterBrowserPanel", "ReferenceTableDialog"]

ORANGE, GREY, PURPLE, RED = QColor("#b45309"), QColor(140, 140, 140), QColor("#7c3aed"), QColor("#b00020")
SELECTED_COLOUR = "#ea580c"
OBS_HEADERS = ("Scan", "ID", "x", "y", "z", "σ mm", "Use", "Class", "Note", "Source", "Check")
_EDITABLE = ("scan", "id", "x", "y", "z", "sigma", "use", "class", "note")
WORLD_HEADERS = ("ID", "X", "Y", "Z", "σX", "σY", "σZ", "use", "")


class ReferenceTableDialog(QDialog):
    """Reference points · table: probe values per scan (typed, pasted, read from a file; checked row by row) and
    the world coordinates (shown; filled by Import… of a table without a scan column). Save hands the checked
    rows to ``on_save(references) -> bool``; the dialog closes only when it returns True."""

    def __init__(self, parent, state, scans, on_save):
        super().__init__(parent)
        from cloudet.objects.reference_points import observation_rows

        self.setWindowTitle("Reference points · table")
        self._state, self._scans, self._on_save = state, list(scans), on_save
        self._loaded = observation_rows(state.references)
        self._checks = []
        lay = QVBoxLayout(self)
        tabs = QTabWidget()
        obs = QWidget()
        ol = QVBoxLayout(obs)
        bar = QHBoxLayout()
        for text, fn, tip in (("Add row", self.add_row, "A new row to type"),
                              ("Delete rows", self.delete_rows, "Remove the selected rows"),
                              ("Paste", self.paste, "Rows copied from a spreadsheet or a CSV (header optional)"),
                              ("Read file…", self.read_file, "A CSV / TSV: with a scan column, probe values per scan "
                                                             "(cones_import.csv as it is); without, world positions"),
                              ("Revert edits", self.revert, "Back to the saved rows (the edits not saved are dropped)")):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, f=fn: self._act(f))
            bar.addWidget(b)
        bar.addStretch()
        hint = QLabel("each scan's own frame · mm · σ empty: not given (≠ 0)")
        hint.setObjectName("muted")
        bar.addWidget(hint)
        ol.addLayout(bar)
        t = QTableWidget(0, len(OBS_HEADERS))
        t.setHorizontalHeaderLabels(OBS_HEADERS)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        t.horizontalHeader().setStretchLastSection(True)
        t.itemChanged.connect(self._edited)
        ol.addWidget(t, 1)
        self.table = t
        tabs.addTab(obs, "Probe values per scan")
        world = QWidget()
        wl = QVBoxLayout(world)
        note = QLabel("World coordinates: shown, and filled by Import… / Read file… of a table without a scan "
                      "column. They are not used yet: every point is estimated (use: none).")
        note.setWordWrap(True)
        note.setObjectName("muted")
        wl.addWidget(note)
        self.world_table = QTableWidget(0, len(WORLD_HEADERS))
        self.world_table.setHorizontalHeaderLabels(WORLD_HEADERS)
        self.world_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        wl.addWidget(self.world_table, 1)
        tabs.addTab(world, "World coordinates")
        lay.addWidget(tabs, 1)
        self.tabs = tabs
        btns = QHBoxLayout()
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        btns.addWidget(self.summary, 1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        btns.addWidget(cancel)
        self.save_btn = QPushButton("Save")
        self.save_btn.setObjectName("primaryBtn")
        self.save_btn.clicked.connect(lambda: self._act(self.save))
        btns.addWidget(self.save_btn)
        lay.addLayout(btns)
        self._world = state.references
        self.set_rows(self._loaded)
        self._fill_world()
        self.resize(900, 460)

    def _act(self, fn) -> None:
        """A button's action: a refusal (UserError) is said in the dialog, which stays open."""
        try:
            fn()
        except UserError as e:
            self.summary.setText(str(e))
        except Exception as e:  # noqa: BLE001 - reported, the dialog stays usable
            report_exception(e, "reference points table")
            self.summary.setText(f"error: {e}")

    # ------------------------------------------------------------------ rows

    def rows(self) -> list[dict]:
        out = []
        for i in range(self.table.rowCount()):
            r = {k: (self.table.item(i, j).text().strip() if self.table.item(i, j) else "") for j, k in enumerate(_EDITABLE)}
            src = self.table.item(i, 9)
            r["source"] = (src.data(Qt.UserRole) if src is not None else None) or "typed"
            out.append(r)
        return out

    def set_rows(self, rows: list[dict]) -> None:
        from cloudet.objects.reference_points import edit_note

        t = self.table
        t.blockSignals(True)
        t.setRowCount(0)
        for r in rows:
            i = t.rowCount()
            t.insertRow(i)
            for j, k in enumerate(_EDITABLE):
                t.setItem(i, j, QTableWidgetItem(str(r.get(k, ""))))
            src = r.get("source") or "typed"
            was = edit_note(self._state.references, r.get("scan", ""), r.get("id", "")) if src == "typed" else ""
            item = QTableWidgetItem(src + (f" {was}" if was else ""))
            item.setData(Qt.UserRole, src)
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            if was:
                item.setForeground(QBrush(ORANGE))
                item.setToolTip(f"typed by hand; the value before: {was}")
            t.setItem(i, 9, item)
            chk = QTableWidgetItem("")
            chk.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            t.setItem(i, 10, chk)
        t.blockSignals(False)
        t.resizeColumnsToContents()
        self.recheck()

    def _fill_world(self) -> None:
        from cloudet.objects.reference_points import world_rows

        rows = world_rows(self._world)
        self.world_table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            for j, k in enumerate(("id", "x", "y", "z", "sx", "sy", "sz", "use")):
                self.world_table.setItem(i, j, QTableWidgetItem(str(r[k])))

    def _edited(self, item) -> None:
        if item.column() < len(_EDITABLE):
            src = self.table.item(item.row(), 9)
            if src is not None and src.data(Qt.UserRole) not in ("typed", "pasted"):
                src.setData(Qt.UserRole, "typed")  # a row of a file or markers.json changed by hand
                src.setText("typed (edited)")
                src.setForeground(QBrush(ORANGE))
            self.recheck()

    def recheck(self):
        from cloudet.objects.reference_points import check_rows

        rows = self.rows()
        parsed, checks = check_rows(rows, self._scans, world=self._world, sticker_names=self._state.sticker_names)
        self._parsed, self._checks = parsed, checks
        by_row: dict[int, list] = {}
        for c in checks:
            by_row.setdefault(c.row, []).append(c)
        self.table.blockSignals(True)
        for i in range(self.table.rowCount()):
            cs = by_row.get(i, [])
            item = self.table.item(i, 10)
            item.setText("; ".join(c.text for c in cs) if cs else "✓")
            item.setForeground(QBrush(RED if any(c.level == "error" for c in cs) else ORANGE if cs else GREY))
        self.table.blockSignals(False)
        n_err = sum(1 for c in checks if c.level == "error")
        n_note = len(checks) - n_err
        self.save_btn.setText(f"Save ({n_err} to fix)" if n_err else "Save")
        self.summary.setText(f"{len(rows)} rows · {n_err} error(s) (not saved until fixed) · {n_note} notice(s)")
        return parsed, checks

    # ------------------------------------------------------------------ actions

    def add_row(self) -> None:
        self.set_rows(self.rows() + [{"scan": "", "id": "", "x": "", "y": "", "z": "", "sigma": "", "use": "true",
                                      "class": "cone", "note": "", "source": "typed"}])

    def delete_rows(self) -> None:
        drop = {ix.row() for ix in self.table.selectionModel().selectedRows()}
        self.set_rows([r for i, r in enumerate(self.rows()) if i not in drop])

    def add_text(self, text: str, *, source: str) -> str:
        """Rows from pasted text or a file: probe values appended; world positions into the world table.
        Returns what it says."""
        from cloudet.objects.reference_points import import_world, parse_rows
        from cloudet.objects.references import import_table

        rows, per_scan = parse_rows(text, source=source)
        if per_scan:
            self.set_rows(self.rows() + rows)
            return f"{len(rows)} row(s) added (checked below)"
        w, checks = import_table(text, source=source if source != "pasted" else "pasted")
        self._world = import_world(self._world, w)
        self._fill_world()
        self.tabs.setCurrentIndex(1)
        bad = [c for c in checks if c.level == "error"]
        return f"{len(w.points)} world position(s) read" + (f"; {len(bad)} row(s) not taken" if bad else "")

    def paste(self) -> None:
        text = QApplication.clipboard().text()
        if not text.strip():
            raise UserError("the clipboard has no rows")
        self.summary.setText(self.add_text(text, source="pasted"))

    def read_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Read reference points", "", "Tables (*.csv *.tsv *.txt);;All (*)")
        if path:
            self.summary.setText(self.add_text(Path(path).read_text(encoding="utf-8-sig"), source=Path(path).name))

    def revert(self) -> None:
        self._world = self._state.references
        self._fill_world()
        self.set_rows(self._loaded)

    def save(self) -> None:
        from cloudet.objects.reference_points import apply_rows

        rows = self.rows()
        parsed, checks = self.recheck()
        errors = [f"row {c.row + 1}: {c.text}" for c in checks if c.level == "error"]
        notes = [f"row {c.row + 1}: {c.text}" for c in checks if c.level != "error"]
        if errors:
            self._run(LongMessage(self, "Reference points not saved", f"{len(errors)} row(s) to fix first:",
                                  "\n".join(errors)))
            return
        if notes and self._run(LongMessage(self, "Save reference points?", f"{len(notes)} notice(s). Save anyway?",
                                           "\n".join(notes), ok="Save")) != QDialog.Accepted:
            return
        # the world positions read here, kept (with their own edits); the observations as the rows say
        base = self._state.references
        if self._world is not base:
            from cloudet.objects.references import References

            base = References(self._world.points, self._world.edits)
        try:
            new = apply_rows(base, rows, parsed)
        except ValueError as e:
            raise UserError(str(e)) from e
        if self._on_save(new):
            self.accept()

    def _run(self, dlg) -> int:
        return dlg.exec()


class RegisterBrowserPanel:
    """The Objects and Reference points tabs of Register's Browser (built into the Browser's tab widget)."""

    def __init__(self, win):
        self.win = win
        self.tabs: QTabWidget | None = None
        self.objects_page = self.refs_page = None
        self.obj_tree = self.ref_tree = None
        self._obj_worker = None  # the read running (its thread), for the tests to wait on
        self._obj_jobs = OneAtATime(self._start_objects)  # one read at a time; the last asked runs after
        self._obj_serial = 0
        self._obj_for = None  # the project root the tree was made for
        self._state = None  # ReferenceState read last
        self._focused = False

    # ------------------------------------------------------------------ build

    def build_tabs(self, tabs: QTabWidget, at: int) -> None:
        self.tabs = tabs
        self.win.signals.listen(self.win.signals.project_changed, self.sync_project)
        self.objects_page = self._build_objects()
        self.refs_page = self._build_refs()
        tabs.insertTab(at, self.objects_page, "Objects")
        tabs.insertTab(at + 1, self.refs_page, "Reference points")
        tabs.currentChanged.connect(lambda _i: self.win.guard(self.on_tab, busy=False))

    def _build_objects(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 4, 0, 0)
        t = QTreeWidget()
        t.setHeaderLabels(["object › face › sticker › observation", "flag"])
        t.setColumnWidth(0, 200)
        t.setToolTip("Read only. Objects and faces from the photogrammetry names (objects/objects.json when "
                     "saved); each point with the sticker it is matched to and the scans observing it. ⚠: the match "
                     "is near the 2 mm limit; 'no marked sticker': the nearest sticker (information only); "
                     "'proposed': a split of a stepped face a person applies (not here).")
        t.currentItemChanged.connect(lambda cur, _p: self._obj_selected(cur))
        lay.addWidget(t, 1)
        self.obj_tree = t
        row = QHBoxLayout()
        self.obj_summary = QLabel("")
        self.obj_summary.setWordWrap(True)
        self.obj_summary.setObjectName("muted")
        row.addWidget(self.obj_summary, 1)
        b = QPushButton("Refresh")
        b.setToolTip("Read the objects, the matches and the stickers again")
        b.clicked.connect(lambda: self.win.guard(self.refresh_objects, busy=False))
        row.addWidget(b)
        lay.addLayout(row)
        self.obj_card = QLabel("")
        self.obj_card.setWordWrap(True)
        lay.addWidget(self.obj_card)
        return w

    def _build_refs(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 4, 0, 0)
        t = QTreeWidget()
        t.setHeaderLabels(["reference point › observation (scan frame)", "flag"])
        t.setColumnWidth(0, 200)
        t.currentItemChanged.connect(lambda cur, _p: self.win.guard(lambda: self._ref_selected(cur), busy=False))
        lay.addWidget(t, 1)
        self.ref_tree = t
        row = QHBoxLayout()
        for text, fn, tip in (
                ("Edit table…", self.edit_table, "Type, paste or read rows; each row is checked before saving"),
                ("Import…", self.import_file, "A CSV / TSV: with a scan column, probe values per scan "
                                              "(cones_import.csv as it is); without, world positions (ID, X, Y, Z, σ)"),
                ("Paste rows", self.paste_rows, "Rows copied from a spreadsheet, into the table to check")):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, f=fn: self.win.guard(f, busy=False))
            row.addWidget(b)
        row.addStretch()
        lay.addLayout(row)
        self.ref_notes = QLabel("")
        self.ref_notes.setWordWrap(True)
        self.ref_notes.setStyleSheet("color: #b45309")
        lay.addWidget(self.ref_notes)
        self.ref_card = QLabel("")
        self.ref_card.setWordWrap(True)
        lay.addWidget(self.ref_card)
        return w

    # ------------------------------------------------------------------ project, tabs

    def sync_project(self) -> None:
        self._obj_jobs.cancel()  # a read of the project before is not wanted any more
        self._obj_for, self._state = None, None
        if self.obj_tree is not None:
            self.obj_tree.clear()
            self.ref_tree.clear()
        if self.tabs is not None and self.win.workspace == "register":
            self.on_tab()

    def on_tab(self) -> None:
        """A tab shown in Register: Objects made once per project (Refresh again), Reference points read each
        time (cheap; Mark may have changed markers.json)."""
        if self.tabs is None or self.win.workspace != "register" or self.win.project_root is None:
            return
        page = self.tabs.currentWidget()
        if page is not self.refs_page and self._focused:
            self._unfocus()
        if page is self.objects_page and self._obj_for != Path(self.win.project_root):
            self.refresh_objects()
        elif page is self.refs_page:
            self.reload_references()

    def on_workspace(self, workspace: str) -> None:
        if workspace != "register":
            self._unfocus()
        else:
            self.on_tab()

    # ------------------------------------------------------------------ Objects

    def refresh_objects(self) -> None:
        """Read the objects tree again (a thread). Asked while a read runs, it runs after that one; a project
        switched meanwhile is read then (the earlier read's result is dropped)."""
        if self.win.project_root is None:
            return
        self._obj_serial += 1
        self.obj_summary.setText("reading the objects …")
        self._obj_jobs.request((Path(self.win.project_root), self._obj_serial))

    def _start_objects(self, job) -> None:
        from cloudet.ui.legacy_objects.view import load_preview_tree

        root = job[0]
        worker = ComputeWorker(lambda: load_preview_tree(root), self.win)
        worker.finished.connect(lambda: self.win.guard(lambda: self._objects_done(worker, job), busy=False))
        worker.finished.connect(worker.deleteLater)
        self._obj_worker = worker
        worker.start()

    def _objects_done(self, worker, job) -> None:
        self._obj_worker = None
        wanted = self._obj_jobs.done(job)  # a later request starts here
        if self.win.closed or not wanted:
            return
        root = job[0]
        if self.win.project_root is None or Path(self.win.project_root) != root:
            return  # another project meanwhile
        if worker.error is not None:
            self.obj_summary.setText(f"the objects cannot be read: {worker.error}")
            return
        top, summary = worker.result
        self.fill_objects(top, summary)
        self._obj_for = root

    def fill_objects(self, top, summary) -> None:
        t = self.obj_tree
        t.clear()

        def add(parent, node):
            item = QTreeWidgetItem([node.label, node.info])
            item.setData(0, Qt.UserRole, node.data)
            item.setToolTip(0, node.tip or node.label)
            item.setToolTip(1, node.tip or node.info)
            colour = {"near limit": ORANGE, "no sticker": GREY, "excluded": GREY, "proposed": PURPLE}.get(node.flag)
            if colour is not None:
                for c in (0, 1):
                    item.setForeground(c, QBrush(colour))
            (parent.addChild(item) if parent is not None else t.addTopLevelItem(item))
            for ch in node.children:
                add(item, ch)
            return item

        for n in top:
            add(None, n).setExpanded(False)
        self.obj_summary.setText(summary.text())
        if summary.notes:
            self.obj_summary.setToolTip("\n".join(summary.notes))

    def _obj_selected(self, item) -> None:
        self.obj_card.setText("" if item is None else (item.toolTip(1) or item.text(0)))

    # ------------------------------------------------------------------ Reference points

    def reload_references(self) -> None:
        from cloudet.objects.reference_points import load_reference_points

        try:
            self._state = load_reference_points(self.win.project_root)
        except ValueError as e:
            self.ref_notes.setText(f"cannot be read: {e}")
            return
        self.fill_references()

    def fill_references(self) -> None:
        from cloudet.objects.reference_points import sigma_text

        st = self._state
        t = self.ref_tree
        t.blockSignals(True)
        t.clear()
        for p in st.references.points:
            scans = " · ".join(o.scan for o in p.observations)
            flag = scans if p.world is None else f"world: {p.world.use} · {scans}"
            top = QTreeWidgetItem([p.name, flag or "world only"])
            top.setData(0, Qt.UserRole, ("point", p.name, None))
            for o in p.observations:
                sig = sigma_text(o.covariance)
                text = f"{o.scan} · {o.kind}"
                ch = QTreeWidgetItem([text, ("" if o.use else "not used · ") + (f"σ {sig}" if sig else "σ not given")])
                ch.setData(0, Qt.UserRole, ("obs", p.name, o.scan))
                ch.setToolTip(0, f"{p.name} in {o.scan}'s frame: ({o.xyz[0]:.3f}, {o.xyz[1]:.3f}, {o.xyz[2]:.3f}) · "
                                 f"source {o.source or '—'}" + (f" · {o.note}" if o.note else ""))
                if not o.use:
                    ch.setForeground(0, QBrush(GREY))
                top.addChild(ch)
            t.addTopLevelItem(top)
        t.blockSignals(False)
        n_obs = sum(len(p.observations) for p in st.references.points)
        multi = sum(1 for p in st.references.points if len({o.scan for o in p.observations}) >= 2)
        worlds = sum(1 for p in st.references.points if p.world is not None)
        self.ref_card.setText(f"{len(st.references.points)} points · {n_obs} probe values per scan · {multi} in ≥ 2 "
                              f"scans · {worlds or 'no'} world coordinates (none used: estimated from the scans)")
        self.ref_notes.setText("\n".join(st.notes))

    def _ref_selected(self, item) -> None:
        data = None if item is None else item.data(0, Qt.UserRole)
        if not data:
            self._unfocus()
            return
        p = self._state.references.point(data[1])
        w = "none — estimated from the scans" if p.world is None else (
            f"({p.world.xyz[0]:.3f}, {p.world.xyz[1]:.3f}, {p.world.xyz[2]:.3f}) · used as {p.world.use}")
        self.ref_card.setText(f"{p.name} · REFERENCE POINT\nWorld: {w}\nUse world as: none (fixed / with σ / start "
                              f"only: not yet)\nObservations: {', '.join(o.scan for o in p.observations) or '—'} "
                              "(each scan's own frame)")
        self.focus_point(p.name, data[2])

    def focus_point(self, name: str, scan: str | None) -> None:
        """Register's 3D view: every scan's observation of ``name`` registered, in the scan's colour (``scan``'s
        in orange): the Registration rows' focus display."""
        rv = self.win.review_panel
        T = rv.registered()
        p = self._state.references.point(name)
        pts, scans, missing = [], [], []
        for o in p.observations:
            M = T.get(o.scan)
            if M is None:
                missing.append(o.scan)
                continue
            x = M[:3, :3] @ np.asarray(o.xyz, float) + M[:3, 3]
            pts.append((x, SELECTED_COLOUR if o.scan == scan else rv.colour(o.scan), f"{name} · {o.scan}"))
            scans.append(o.scan)
        lines = [(pts[0][0], q[0]) for q in pts[1:]] if len(pts) >= 2 else []
        rv.show_focus({"scans": scans, "points": pts, "lines": lines, "fit": "points",
                       "label": f"reference point {name}" + (f" (not registered: {', '.join(missing)})" if missing else "")})
        self._focused = True

    def _unfocus(self) -> None:
        if self._focused:
            self._focused = False
            self.win.review_panel.show_focus(None)

    def _scans(self) -> list[str]:
        from cloudet.registration.multiscan import known_scan_ids

        return known_scan_ids(self.win.scans)

    def _save(self, refs) -> bool:
        """Write the reference points (markers.json and references.json); False keeps the table open."""
        from cloudet.objects.reference_points import save_reference_points

        sp = self.win.scans_panel
        if getattr(sp, "_mk_manual_pending", None) is not None:
            raise UserError("Mark's Enter markers… has rows not written yet: save or export them in Mark first "
                            "(one set of cone data)")
        try:
            mpath, rpath = save_reference_points(self.win.project_root, refs)
        except (OSError, ValueError) as e:
            # nothing written, or references.json only (its record says so: the next read shows it, Save again)
            self.reload_references()
            raise UserError(f"reference points not saved: {e}") from e
        # written: the dialog closes whatever the reloads below meet (saving again would repeat the edits)
        self.win.status(f"reference points saved: {mpath.name} (the observations) and {rpath.parent.name}/{rpath.name}")
        try:
            sp._markers_refresh(reload_disk=True)  # Mark's table and the crosses read markers.json again
            self.reload_references()
        except Exception as e:  # noqa: BLE001 - reported; the save itself is done
            report_exception(e, "reference points saved; reading them again")
        return True

    def _dialog(self) -> ReferenceTableDialog:
        if self._state is None:
            self.reload_references()
        return ReferenceTableDialog(self.win, self._state, self._scans(), self._save)

    def edit_table(self, *, paste: bool = False) -> None:
        dlg = self._dialog()
        if paste:
            dlg.paste()
        self._run(dlg)

    def paste_rows(self) -> None:
        self.edit_table(paste=True)

    def import_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self.win, "Import reference points", str(self.win.project_root or ""),
                                              "Tables (*.csv *.tsv *.txt);;All (*)")
        if path:
            self.import_text(Path(path).read_text(encoding="utf-8-sig"), Path(path).name)

    def import_text(self, text: str, name: str) -> None:
        """Import… of a file: what it holds said first; probe values replace those of the same scan and ID (the
        others kept), world positions are set (used as none); rows with an error are not taken."""
        from cloudet.objects.reference_points import apply_rows, check_rows, import_world, parse_rows
        from cloudet.objects.references import RefPoint, References, import_table

        if self._state is None:
            self.reload_references()
        st = self._state
        rows, per_scan = parse_rows(text, source="file")
        for r in rows:
            r["source"] = r["source"].replace("file", name, 1)
        if per_scan:
            keys = {(r["scan"].strip(), r["id"].strip()) for r in rows}
            kept = References([RefPoint(p.name, None, [o for o in p.observations if (o.scan, p.name) not in keys])
                               for p in st.references.points])
            _, file_checks = check_rows(rows, self._scans(), world=st.references, sticker_names=st.sticker_names,
                                        also=kept)
            bad = {c.row for c in file_checks if c.level == "error"}
            taken = [r for i, r in enumerate(rows) if i not in bad]
            # the file's rows added or replacing those of the same scan and ID; every other observation kept as
            # it is (an import never removes)
            parsed, _ = check_rows(taken, self._scans(), world=st.references, sticker_names=st.sticker_names,
                                   also=kept)
            new = apply_rows(st.references, taken, parsed, remove_missing=False)
            points = {r["id"].strip() for r in taken}
            multi = sum(1 for p in new.points if p.name in points and len({o.scan for o in p.observations}) >= 2)
            summary = (f"{name}: probe values per scan (a scan column). {len(taken)} rows taken · {len(points)} "
                       f"points · {multi} in ≥ 2 scans · {len(bad)} rows not taken. Each scan's own frame.")
            details = "\n".join(f"line {c.row + 2}: {c.text}" for c in file_checks)
        else:
            w, checks = import_table(text, source=name)
            new = import_world(st.references, w)
            summary = (f"{name}: world coordinates (no scan column). {len(w.points)} points, used as none "
                       "(estimated) for now.")
            details = "\n".join(f"line {c.row}: {c.text}" for c in checks)
        if self._run(LongMessage(self.win, "Import reference points", summary, details, ok="Import")) == QDialog.Accepted:
            self._save(new)

    def _run(self, dlg) -> int:
        return dlg.exec()
