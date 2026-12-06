"""R9 / R8 (12-02): the Solutions tab — the solutions side by side (they differ in what they use; none is made from
another): name, what it uses, what it leaves out, its frame, whether Measure uses it, its inputs (⚠ when one changed
after it was made) — and Compare solutions in the middle (two chosen; one: against the one Measure uses). Saving a
solution (Save solution…, after Adjust) and using it in Measure are two steps: the Measure column's radio buttons
(12-02 noon) say which one Measure uses — another chosen, it is used (Measure's results recomputed: said first, only
when there are some). A name is edited in its cell (double-click); a name already taken is refused."""

from __future__ import annotations

from html import escape

import numpy as np

from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QDialog,
    QHeaderView,
    QLabel,
    QRadioButton,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.ui.errors import UserError
from cloudet.app2.cone_shifts import cone_shift_summary

__all__ = ["CompareView", "SolutionsTab"]

ORANGE, GREY, RED = QColor("#b45309"), QColor(130, 130, 130), QColor("#b00020")
HEADERS = ("Measure", "solution", "uses", "left out", "frame", "inputs")
NAME = 1  # the name's column


class SolutionsTab:
    def __init__(self, win):
        self.win = win
        self.page = QWidget()
        lay = QVBoxLayout(self.page)
        lay.setContentsMargins(0, 4, 0, 0)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(list(HEADERS))
        self.tree.setRootIsDecorated(False)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setEditTriggers(QAbstractItemView.NoEditTriggers)  # the name only, by a double-click
        self.tree.itemDoubleClicked.connect(lambda it, col: self.win.guard(lambda: self._edit(it, col)))
        self.tree.itemChanged.connect(lambda it, col: self.win.guard(lambda: self._renamed(it, col)))
        self.measure_group = QButtonGroup(self.tree)
        self.measure_group.setExclusive(True)
        self.radios: dict = {}
        self.tree.currentItemChanged.connect(lambda cur, _p: self.win.guard(lambda: self.selected(cur)))
        self.tree.itemSelectionChanged.connect(lambda: self.win.guard(self._sync))
        lay.addWidget(self.tree, 1)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.setObjectName("muted")
        lay.addWidget(self.note)
        self.items: dict = {}
        self.sols = []
        self.names = {}

    # ---------------------------------------------------------------- reading

    def shown(self) -> None:
        self.refresh()
        if getattr(self.win.compare_view, "pair", None) is not None and self.win.compare_view.isEnabled():
            self.win.compare_view.show_arrows()

    def refresh(self, *, select: str | None = None) -> None:
        from cloudet.objects.solution_store import (
            IN_USE,
            frame_text,
            left_out_text,
            measure_solution,
            solution_doc,
            solution_label,
            solution_names,
            solution_stale,
            uses_text,
        )
        from cloudet.objects.solutions import load_solutions

        root = self.win.project_root
        try:
            self.sols = load_solutions(root)
            self.names = solution_names(root)
        except (OSError, ValueError, KeyError) as e:
            self.tree.clear()
            self.note.setText(f"the solutions cannot be read: {e}")
            return
        used = measure_solution(root, self.sols)
        t = self.tree
        previous = t.currentItem()
        current_id = previous.data(0, Qt.UserRole) if previous is not None else None
        chosen = self.chosen()
        if select is not None:  # a newly saved solution
            current_id, chosen = select, [select]
        t.blockSignals(True)
        t.clear()
        self.items = {}
        ids = ([IN_USE] if used == IN_USE else []) + [r.id for r in self.sols]
        for sid in ids:
            try:
                doc = solution_doc(root, sid)
            except (OSError, ValueError) as e:
                it = QTreeWidgetItem(["", solution_label(sid, self.names), f"cannot be read: {e}", "", "", ""])
                it.setData(0, Qt.UserRole, sid)
                t.addTopLevelItem(it)
                self.items[sid] = it
                continue
            sol = next((r for r in self.sols if r.id == sid), None)
            stale, changed = solution_stale(root, sol) if sol is not None else (False, [])
            stale, changed = self._position_staleness(doc, stale, changed)
            inputs = ("⚠ " + ", ".join(changed)) if stale else ("—" if sol is None or sol.extra.get("inputs_unknown")
                                                                 else "✓")
            it = QTreeWidgetItem(["", solution_label(sid, self.names), uses_text(doc), left_out_text(doc, sol),
                                  frame_text(doc).replace(" fixed", ""), inputs])
            it.setData(0, Qt.UserRole, sid)
            it.setData(NAME, Qt.UserRole, self.names.get(sid, ""))  # the name as saved (an edit refused: back to it)
            it.setFlags(it.flags() | Qt.ItemIsEditable)
            it.setToolTip(NAME, f"{sid or 'transforms.json'} · made "
                                f"{str((sol.created if sol else doc.get('created')) or '')[:16]} · double-click to name it")
            if sid == used:
                f = QFont()
                f.setBold(True)
                it.setFont(NAME, f)
            if stale:
                it.setForeground(5, QBrush(ORANGE))
            t.addTopLevelItem(it)
            self.items[sid] = it
        for b in self.measure_group.buttons():
            self.measure_group.removeButton(b)
        self.radios = {}
        for sid, it in self.items.items():
            rb = QRadioButton()
            rb.setToolTip("Measure uses this solution (one at a time): choose another to switch")
            rb.setChecked(sid == used)
            rb.setFocusPolicy(Qt.NoFocus)  # a key never moves the choice: only a click changes the file
            rb.clicked.connect(lambda _c=False, x=sid: self.win.guard(lambda: self.choose_for_measure(x)))
            self.measure_group.addButton(rb)
            t.setItemWidget(it, 0, rb)
            self.radios[sid] = rb
        self.used = used
        for c in range(len(HEADERS)):
            t.resizeColumnToContents(c)
        current = self.items.get(current_id)
        if current is not None:
            t.setCurrentItem(current, 0, QItemSelectionModel.NoUpdate)
        for sid in chosen:
            if sid in self.items:
                self.items[sid].setSelected(True)
        t.blockSignals(False)
        shown_id = (current_id or None) if current is not None else None
        if self.win.selected_solution != shown_id:
            self.win.select_solution(shown_id)
        if current is not None and self.win.tabs.currentWidget() is self.page:
            self.card(current_id)
        self._sync()
        self.note.setText(f"{len(self.sols)} solutions · Measure uses "
                          f"{solution_label(used, self.names) if used is not None else 'none'}")
        self.note.setToolTip("Measure column: the one Measure uses (choose another to switch) · a name is edited in its "
                             "cell (double-click) · choose two to compare them (one: against the one Measure uses)")

    def chosen(self) -> list:
        return [it.data(0, Qt.UserRole) for it in self.tree.selectedItems()]

    def _sync(self) -> None:
        self.win.summary.sync_buttons()
        self.win.sync_compare()

    # ---------------------------------------------------------------- the card

    def selected(self, item) -> None:
        sid = None if item is None else item.data(0, Qt.UserRole)
        if sid is None:
            return
        self.win.select_solution(sid)
        self.card(sid)

    def card(self, sid) -> None:
        from cloudet.objects.solution_store import (
            IN_USE,
            frame_text,
            left_out_text,
            measure_solution,
            solution_doc,
            solution_label,
            solution_stale,
            uses_text,
        )

        win = self.win
        root = win.project_root
        doc = solution_doc(root, sid)
        sol = next((r for r in self.sols if r.id == sid), None)
        p = doc.get("params") or {}
        holds = [n for n, k in (("sticker normal", "hold_sticker_normal"), ("in face", "hold_sticker_tangent"),
                                ("photogrammetry", "hold_photogrammetry")) if p.get(k)]
        used = measure_solution(root, self.sols) == sid
        stale, changed = solution_stale(root, sol) if sol is not None else (False, [])
        stale, changed = self._position_staleness(doc, stale, changed)
        made = str((sol.created if sol else doc.get("created")) or "")[:16].replace("T", " ")
        text = (f"<b>SOLUTION {solution_label(sid, self.names)}</b>" + (" · used by Measure" if used else "")
                + f"<br>uses: {uses_text(doc)} · frame: {frame_text(doc)}"
                + f"<br>left out: {left_out_text(doc, sol)}<br>inputs: "
                + ("<span style='color:#b45309'>⚠ changed: " + ", ".join(changed) + "</span>" if stale else
                   ("not known (made before solutions were recorded)"
                    if sol is None or sol.extra.get("inputs_unknown") else "as it read them ✓")))
        tip = f"made {made} · σ held: {', '.join(holds) or 'none'}"
        shift_rows, shift_tip = cone_shift_summary(doc)
        if shift_rows:
            text += "<br>" + "<br>".join(map(escape, shift_rows))
            tip += "\n" + shift_tip
        buttons = []
        if win.can_compare() and not win.busy():
            buttons.append(("Compare with in use" if len(self.chosen()) < 2 else "Compare the two",
                            lambda: win.compare(), "What differs, how far each scan moved, whether what one leaves "
                                                   "out agrees with it"))
        win.set_card(text, buttons, tip=tip)

    def _position_staleness(self, doc, stale, changed):
        current = {s.id: s.position for s in self.win.scans if s.position}
        if current != (doc.get("device_positions") or {}) and "scans" not in changed:
            return True, [*changed, "device positions"]
        return stale, changed

    # ---------------------------------------------------------------- actions

    def _edit(self, item, col) -> None:
        if col == NAME and item is not None:
            self.tree.editItem(item, NAME)

    def _renamed(self, item, col) -> None:
        """A name edited in its cell: saved; a name taken (or refused otherwise) is said and the cell goes back. The
        one in use without a record gets a record first (it becomes a solution, named so)."""
        from cloudet.objects.solution_store import IN_USE, keep_in_use, rename_solution, solution_label, solution_names

        if col != NAME:
            return
        sid = item.data(0, Qt.UserRole)
        new = item.text(NAME).strip()
        before = item.data(NAME, Qt.UserRole) or ""
        root = self.win.project_root
        if new == before or new == solution_label(sid, self.names):
            return

        def back():
            self.tree.blockSignals(True)
            item.setText(NAME, solution_label(sid, self.names))
            self.tree.blockSignals(False)

        if not new:
            back()
            raise UserError("a solution's name cannot be empty (its id is shown when it has none)")
        try:
            from cloudet.objects.solution_store import check_solution_name

            check_solution_name(root, new, None if sid == IN_USE else sid)
            if sid == IN_USE:  # named: kept as a solution now
                sol = keep_in_use(root)
                if sol is None:
                    raise ValueError("the solution in use could not be kept")
                sid = sol.id
            rename_solution(root, sid, new)
        except (OSError, ValueError) as e:
            back()
            raise UserError(f"not renamed: {e}") from e
        finally:  # what is on the disk now, shown (a step that did happen before a failure included)
            self.names = solution_names(root)
            self.refresh()
            self.win.reload_registration()
        self.win.status(f"solution {sid} is called {new}")

    def measure_results(self) -> list[str]:
        """What Measure has computed with the solution it uses (to be recomputed when another is used): the old
        window's named faces (measure/faces.json) — Measure is not in the new window yet."""
        from cloudet.registration.named_faces import faces_path, load_faces

        root = self.win.project_root
        if not faces_path(root).is_file():
            return []
        try:
            n = len(load_faces(root).faces)
        except (OSError, ValueError, KeyError):
            return ["the old window's Measure: measure/faces.json (cannot be read)"]
        return [f"the old window's Measure: {n} named faces (measure/faces.json) — fit them again there"] if n else []

    def choose_for_measure(self, sid: str) -> None:
        """A row's Measure radio chosen: that solution is used in Measure (transforms.json; the one before is kept
        in previous/ and as a solution). Asked first only when Measure has results that would be recomputed."""
        from cloudet.objects.solution_store import IN_USE, solution_label, solution_stale, use_in_measure
        from cloudet.ui.long_message import LongMessage

        if sid == getattr(self, "used", None):
            return
        root = self.win.project_root
        if sid == IN_USE:
            raise UserError("the solution in use is in use already")
        now = solution_label(self.used, self.names) if self.used is not None else "none"
        results = self.measure_results()
        if results:
            sol = next((r for r in self.sols if r.id == sid), None)
            stale, changed = solution_stale(root, sol) if sol is not None else (False, [])
            text = (f"Use {solution_label(sid, self.names)} in Measure? Measure now uses {now}. These will be marked "
                    "for recomputing:" + (f" (Note: its inputs changed since it was made: {', '.join(changed)}.)"
                                          if stale else ""))
            details = "\n".join("· " + r for r in results) + f"\n\n{now} stays saved and can be used again."
            if self.win.run_dialog(LongMessage(self.win, "Use in Measure", text, details, ok="Use in Measure")) \
                    != QDialog.Accepted:
                self.refresh()  # the radio back on the one in use
                return
        try:
            use_in_measure(root, sid)
        except (OSError, ValueError) as e:
            self.refresh()
            raise UserError(f"not changed: {e}") from e
        self.win.status(f"Measure uses {solution_label(sid, self.names)} (registration/transforms.json); {now} is kept "
                        "(registration/previous/ and its row)")
        self.win.reload_registration()
        self.refresh()


class CompareView(QWidget):
    """R8 (12-03): two solutions. Above the tabs, always: what differs (one or two lines), how they are put on each
    other (align by) and the common shift. Three tabs, each a table with its own headings: Scans moved (each
    scan's translation and rotation, sizes and their directions in words; the components on hovering; sorted by
    any column), Left out (do the observations one leaves out agree with it), Weights (as σ). The 3D view: the
    scans grey behind (placed by the first), at each scan's centre an arrow for its translation and its rotation's
    axis (dashed) with an arc around it, scaled (the scales written); a row chosen colours its scan and thickens its
    marks, a click on a scan in 3D chooses its row."""

    def __init__(self, win):
        super().__init__()
        from PySide6.QtWidgets import QComboBox, QHBoxLayout, QTabWidget

        from cloudet.objects.solution_align import ALIGN_ALL, ALIGN_FIXED

        self.win = win
        lay = QVBoxLayout(self)
        self.head = QLabel("<b>Compare solutions</b>")
        self.head.setWordWrap(True)
        lay.addWidget(self.head)
        row = QHBoxLayout()
        row.addWidget(QLabel("align by"))
        self.align = QComboBox()
        self.align.addItems([ALIGN_ALL, ALIGN_FIXED])
        self.align.setToolTip("How the two solutions are put on each other before each scan's difference: all scans "
                              "as close as possible (least squares over each scan's box corners and centre), or the "
                              "fixed scan's pose")
        self.align.currentTextChanged.connect(lambda _t: self.win.guard(self.realign))
        row.addWidget(self.align)
        self.common = QLabel("")
        self.common.setObjectName("muted")
        row.addWidget(self.common, 1)
        lay.addLayout(row)
        self.tabs = QTabWidget()
        self.moved = self._table(("scan", "translation µm", "direction", "rotation µrad", "axis"), sortable=True)
        self.moved.itemSelectionChanged.connect(lambda: self.win.guard(self._row_chosen))
        self.moved_head = QLabel("")
        self.moved_head.setObjectName("muted")
        page = QWidget()
        pl = QVBoxLayout(page)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.addWidget(self.moved_head)
        pl.addWidget(self.moved, 1)
        self.tabs.addTab(page, "Scans moved")
        self.left = self._table(("observation", "χ² / dof", "p"))
        self.tabs.addTab(self.left, "Left out")
        self.weights = self._table(("type", "σ", "σ"))
        self.tabs.addTab(self.weights, "Weights")
        lay.addWidget(self.tabs, 1)
        self.table = self.moved  # (tests and older callers)
        self.foot = QLabel("")
        self.foot.setObjectName("muted")
        self.foot.setVisible(False)
        self.res = None

    @staticmethod
    def _table(headers, sortable=False) -> QTableWidget:
        t = QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(list(headers))
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.setSelectionMode(QAbstractItemView.SingleSelection)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        t.horizontalHeader().setStretchLastSection(True)
        t.setSortingEnabled(sortable)
        return t

    def realign(self) -> None:
        if self.res is not None:
            from cloudet.objects.solution_align import aligned_moves

            self.res["moves"] = aligned_moves(**{**self.res["align"], "mode": self.align.currentText()})
            self.show_result(self.res, *self.labels, keep_tab=True)

    # ---------------------------------------------------------------- the tables

    def show_result(self, res: dict, la: str, lb: str, keep_tab: bool = False) -> None:
        """The two solutions' comparison shown; the scan chosen before chosen again by its name (its row moves),
        none when it is not in the result. A new comparison opens Scans moved; another alignment keeps the tab."""
        from cloudet.objects.solution_align import direction_words

        chosen = self.chosen()
        self.res, self.labels = res, (la, lb)
        what = "; ".join(f"{w} {b}" + (f" (was {a})" if a else "") for w, a, b in res["differs"]) or "nothing"
        inputs = (" · inputs read: another version of " + ", ".join(res["inputs"])) if res.get("inputs") else ""
        self.head.setText(f"<b>Compare</b> · {lb}: {what}{inputs}")
        self.head.setToolTip(f"what differs: {lb} against {la}\nNot yet: the comparison with one solution's weights "
                             "held, and the final quantities")
        mv = res["moves"]
        self.common.setText(mv.common_text())
        self.moved_head.setText(f"{lb} − {la} · aligned by {mv.mode} · axes of {la}")
        t = self.moved
        t.blockSignals(True)
        t.clearSelection()
        t.setSortingEnabled(False)
        rows = [(s_, d, r) for s_, d, r in mv.moves]
        t.setRowCount(len(rows))
        for i, (sid, d, r) in enumerate(rows):
            if d is None:
                vals = [(sid.replace("scan_", ""), _natural(sid)), ("not in both", -1.0), ("", ""), ("", -1.0),
                        ("", "")]
                tip = "in one solution only"
            else:
                tn, rn = float(np.linalg.norm(d)), float(np.linalg.norm(r))
                vals = [(sid.replace("scan_", ""), _natural(sid)), (f"{tn:.0f}", tn), (direction_words(d), ""),
                        (f"{rn:.0f}", rn), (direction_words(r), "")]
                tip = (f"Δx, Δy, Δz: {d[0]:+.0f}, {d[1]:+.0f}, {d[2]:+.0f} µm · rotation about x, y, z: "
                       f"{r[0]:+.0f}, {r[1]:+.0f}, {r[2]:+.0f} µrad (right-handed: turned about the axis shown)")
            for j, (text, key) in enumerate(vals):
                it = _SortItem(text, key)
                it.setToolTip(tip)
                it.setData(Qt.UserRole, sid)
                t.setItem(i, j, it)
        t.setSortingEnabled(True)
        t.sortItems(1, Qt.DescendingOrder)
        t.resizeColumnsToContents()
        t.setColumnWidth(0, max(48, min(t.columnWidth(0), 70)))
        for i in range(t.rowCount()):
            if t.item(i, 0).data(Qt.UserRole) == chosen:
                t.selectRow(i)
        t.blockSignals(False)
        self._fill(self.left, self._left_rows(res, la, lb))
        self.weights.setHorizontalHeaderLabels(["type", f"σ · {la}", f"σ · {lb}"])
        self._fill(self.weights, [(w, a, b, "") for w, (a, b) in res["sigmas"].items()])
        if not keep_tab:
            self.tabs.setCurrentIndex(0)
        self.show_arrows(keep_camera=keep_tab)

    @staticmethod
    def _left_rows(res, la, lb) -> list:
        rows = []
        for block in res["left_out"]:
            leaver = la if block["leaver"] == res["a"] else lb
            rows.append((f"left out by {leaver}", "", "", "head"))
            if block["note"]:
                rows.append((block["note"], "", "", ""))
            if block["total"] is not None:
                c2, dof, p = block["total"]
                n = sum(1 for _w, t_, _y in block["rows"] if t_ is not None)
                rows.append((f"the {n} together", f"{c2:.1f} / {dof}", f"{p:.2g}", ""))
            for what, t_, why in block["rows"]:
                if t_ is None:
                    rows.append((what, "—", why, ""))
                else:
                    rows.append((what, f"{t_.chi2:.1f} / {t_.dof}", f"{t_.p:.2g}",
                                 "red" if t_.p < 0.01 else "orange" if t_.p < 0.05 else ""))
        return rows or [("nothing left out by one and used by the other", "", "", "")]

    @staticmethod
    def _fill(t, rows) -> None:
        t.setRowCount(len(rows))
        for i, (a, b, c, tag) in enumerate(rows):
            for j, v in enumerate((a, b, c)):
                it = QTableWidgetItem(v)
                it.setToolTip(v)
                if tag == "head":
                    f = QFont()
                    f.setBold(True)
                    it.setFont(f)
                elif tag == "red" and j > 0:
                    it.setForeground(QBrush(RED))
                elif tag == "orange" and j > 0:
                    it.setForeground(QBrush(ORANGE))
                t.setItem(i, j, it)
        t.resizeColumnsToContents()

    # ---------------------------------------------------------------- table ↔ 3D

    def chosen(self) -> str | None:
        """The scan of the row chosen in Scans moved (the one the 3D view colours: one place holds it)."""
        rows = self.moved.selectionModel().selectedRows() if self.moved.selectionModel() else []
        return self.moved.item(rows[0].row(), 0).data(Qt.UserRole) if rows else None

    def _row_chosen(self) -> None:
        self.show_arrows(keep_camera=True)

    def picked(self, point) -> None:
        """A click in 3D: the scan whose points (or centre) are nearest chooses its row."""
        sid = self.win.view3d.nearest_scan(np.asarray(point, float))
        if sid is None:
            return
        for i in range(self.moved.rowCount()):
            if self.moved.item(i, 0).data(Qt.UserRole) == sid:
                self.moved.selectRow(i)
                return

    # ---------------------------------------------------------------- the 3D view

    @staticmethod
    def _scale(raw: float) -> float:
        """The largest of 1, 2, 5 × 10ⁿ not above ``raw``."""
        k = 10 ** np.floor(np.log10(raw))
        return float(max(m * k for m in (1, 2, 5) if m * k <= raw))

    @staticmethod
    def _scale_up(raw: float) -> float:
        """The smallest of 1, 2, 5 × 10ⁿ not below ``raw``."""
        k = 10 ** np.floor(np.log10(raw))
        return float(min(m * k for m in (1, 2, 5, 10) if m * k >= raw * (1 - 1e-12)))

    def marks(self):
        """Each scan's marks: [(scan, centre, translation end, axis points, arc points, sizes)], the arrows' scale and
        the arcs' µrad per 90°."""
        mv, al = self.res["moves"], self.res["align"]
        rows = [(s_, d, r) for s_, d, r in mv.moves if d is not None]
        if not rows:
            return [], 1.0, 1.0, 1.0
        starts = {}
        for s_, _d, _r in rows:
            T = al["Ta"][s_]
            c = np.asarray(al["centres"].get(s_) if al["centres"].get(s_) is not None else np.zeros(3), float)
            starts[s_] = T[:3, :3] @ c + T[:3, 3]
        P = np.array(list(starts.values()))
        extent = max(float(np.max(np.ptp(P, axis=0))) if len(P) > 1 else 1000.0, 100.0)
        t_big = max(float(np.linalg.norm(d)) * 1e-3 for _s, d, _r in rows) or 1e-6
        k = self._scale(0.15 * extent / t_big)
        r_big = max(float(np.linalg.norm(r)) for _s, _d, r in rows) or 1e-6
        per90 = self._scale_up(r_big * 0.3)  # µrad drawn as 90°: the largest arc ≤ 300°
        radius = 0.05 * extent
        out = []
        for s_, d, r in rows:
            c = starts[s_]
            end = c + k * d * 1e-3
            rn = float(np.linalg.norm(r))
            axis_pts, arc = [], np.zeros((0, 3))
            if rn > 0:
                a = r / rn
                axis_pts = [(c - (1.6 * radius) * a + (2 * i) * (3.2 * radius / 16) * a,
                             c - (1.6 * radius) * a + (2 * i + 1) * (3.2 * radius / 16) * a) for i in range(8)]
                u = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
                u /= np.linalg.norm(u)
                v = np.cross(a, u)
                ang = np.radians(min(rn / per90 * 90.0, 359.0))
                th = np.linspace(0.0, ang, max(8, int(ang / np.radians(5))))
                arc = c + radius * (np.outer(np.cos(th), u) + np.outer(np.sin(th), v))  # right-handed about a
            out.append((s_, c, end, axis_pts, arc, float(np.linalg.norm(d)), rn))
        return out, k, per90, radius

    def show_arrows(self, keep_camera: bool = False) -> None:
        """The 3D view: the scans grey (the first solution's placement), each scan's translation arrow and rotation
        axis and arc, coloured by size; the chosen scan in its colour, its marks thicker. Drawn only while the
        Solutions tab is shown (the 3D view is another tab's otherwise)."""
        if self.res is None or self.win.tabs.currentWidget() is not self.win.solutions_tab.page:
            return
        marks, k, per90, radius = self.marks()
        if not marks:
            return
        chosen = self.chosen()
        t_top = max(m[5] for m in marks) or 1.0
        r_top = max(m[6] for m in marks) or 1.0

        def colour(f):
            return "#2563eb" if f < 0.34 else ("#d97706" if f < 0.67 else "#dc2626")

        arrows, polylines, pts = [], [], []
        for sid, c, end, axis_pts, arc, tn, rn in marks:
            bold = sid == chosen
            ct, cr = colour(tn / t_top), colour(rn / r_top)
            arrows.append((c, end, ct, 2.2 if bold else 1.0))
            for a_, b_ in axis_pts:
                polylines.append((np.array([a_, b_]), cr, 4 if bold else 2))
            if len(arc) >= 2:
                polylines.append((arc, cr, 5 if bold else 3))
                tip_dir = arc[-1] - arc[-2]
                arrows.append((arc[-1] - tip_dir * 3, arc[-1] + tip_dir * 3, cr, 2.2 if bold else 1.0))
            pts.append((c, "#111111", sid.replace("scan_", "")))
        al = self.res["align"]
        self.win.view3d.show_focus({
            "scans": list(al["Ta"]), "transforms": al["Ta"], "scan_colour": "#b8b8b8", "highlight": chosen,
            "on_pick": self.picked,
            "scan_opacity": 0.35, "pick": "click", "points": pts, "lines": [], "arrows": arrows,
            "polylines": polylines, "fit": None if keep_camera else "all", "keep_camera": keep_camera,
            "label": f"Compare · {self.labels[1]} − {self.labels[0]} · arrows ×{k:g} · arcs: {per90:g} µrad = 90° · "
                     "colour = size"})
        self.arrow_scale = k


class _SortItem(QTableWidgetItem):
    """A cell sorted by its number (or its text), not by its words."""

    def __init__(self, text, key):
        super().__init__(text)
        self.key = key

    def __lt__(self, other):
        a, b = self.key, getattr(other, "key", None)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return a < b
        if isinstance(a, tuple) and isinstance(b, tuple):
            return a < b
        return str(self.text()) < str(other.text())


def _natural(sid: str) -> tuple:
    """A scan's name sorted by its number: scan_2 before scan_10, scan_1 before scan_1a."""
    import re

    m = re.match(r"(?:scan_)?(\d+)(.*)", sid)
    return (int(m.group(1)), m.group(2)) if m else (10 ** 9, sid)
