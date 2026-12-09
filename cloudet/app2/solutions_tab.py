"""R9 / R8 (12-02): the Solutions tab — the solutions side by side (they differ in what they use; none is made from
another): name, what it uses, what it leaves out, its frame, whether Measure uses it, its inputs (⚠ when one changed
after it was made) — and Compare solutions in the middle (two chosen; one: against the one Measure uses). Saving a
solution (Save solution…, after Adjust) and using it in Measure are two steps: the Measure column's radio buttons
(12-02 noon) say which one Measure uses — another chosen, it is used (Measure's results recomputed: said first, only
when there are some). A name is edited in its cell (double-click); a name already taken is refused."""

from __future__ import annotations

from html import escape

import numpy as np

from PySide6.QtCore import QItemSelectionModel, QSize, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPalette, QTextDocument, QTextOption
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QDialog,
    QHeaderView,
    QLabel,
    QRadioButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.core.se3 import transform_point
from cloudet.ui.errors import UserError

__all__ = ["CompareView", "SolutionsTab"]

ORANGE, GREY, RED = QColor("#b45309"), QColor(130, 130, 130), QColor("#b00020")
HEADERS = ("", "solution", "cones", "stickers", "ICP", "photo", "cone\nshift", "frame")
NAME = 1  # the name's column
NAME_WIDTH = 100
INPUTS_MARK = Qt.UserRole + 1
_INPUT_TIPS = {"⚠": "Inputs changed since this solution was made.", "?": "Inputs were not recorded for this solution."}
_COMPARE_BLUE = "#193b78"
_COMPARE_ORANGE = "#c45a12"


class _SolutionName(QStyledItemDelegate):
    """Wrap the plain editable name and draw its optional input mark with its own colour."""

    def _document(self, option, index):
        mark = index.data(INPUTS_MARK) or ""
        selected = bool(option.state & QStyle.State_Selected)
        text_colour = option.palette.color(QPalette.HighlightedText if selected else QPalette.Text).name()
        mark_colour = (ORANGE if mark == "⚠" else GREY).name()
        prefix = f'<span style="color:{mark_colour}">{mark}</span> ' if mark else ""
        doc = QTextDocument()
        doc.setDocumentMargin(0)
        doc.setDefaultFont(option.font)
        wrap = QTextOption()
        wrap.setWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        doc.setDefaultTextOption(wrap)
        doc.setHtml(f'<span style="color:{text_colour}">{prefix}{escape(option.text)}</span>')
        doc.setTextWidth(self.parent().columnWidth(NAME) - 6)
        return doc

    def paint(self, painter, option, index):
        item = QStyleOptionViewItem(option)
        self.initStyleOption(item, index)
        doc = self._document(item, index)
        item.text = ""
        item.widget.style().drawControl(QStyle.CE_ItemViewItem, item, painter, item.widget)
        painter.save()
        painter.setClipRect(item.rect)
        painter.translate(item.rect.left() + 3, item.rect.top() + (item.rect.height() - doc.size().height()) / 2)
        doc.drawContents(painter)
        painter.restore()

    def sizeHint(self, option, index):
        item = QStyleOptionViewItem(option)
        self.initStyleOption(item, index)
        doc = self._document(item, index)
        return QSize(self.parent().columnWidth(NAME), int(np.ceil(doc.size().height())) + 4)


class SolutionsTab:
    def __init__(self, win):
        self.win = win
        self.page = QWidget()
        lay = QVBoxLayout(self.page)
        lay.setContentsMargins(0, 4, 0, 0)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(list(HEADERS))
        for col, tip in enumerate(("Measure uses this solution (choose another to switch).", "Double-click to rename. Select two to "
                                   "compare them, or one to compare it with the solution Measure uses.",
                                   "Uses cone observations.", "Uses sticker observations.", "Uses ICP overlaps.",
                                   "Uses photogrammetry observations.", "Allows cones to shift per device position.",
                                   "Reference frame of the solution: photogrammetry or the fixed scan.")):
            self.tree.headerItem().setToolTip(col, tip)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setMinimumSectionSize(0)
        self.tree.header().setSectionResizeMode(QHeaderView.Fixed)
        self.tree.setColumnWidth(NAME, NAME_WIDTH)
        self.tree.setItemDelegateForColumn(NAME, _SolutionName(self.tree))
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
        self.note.hide()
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
        from cloudet.register.solution_store import (
            IN_USE,
            left_out_text,
            measure_solution,
            solution_doc,
            solution_label,
            solution_names,
            solution_stale,
            uses_text,
        )
        from cloudet.data.solutions import load_solutions
        from cloudet.register.adjustment_inputs import PHOTO_REFERENCE

        root = self.win.project_root
        try:
            self.sols = load_solutions(root)
            self.names = solution_names(root)
        except (OSError, ValueError, KeyError) as e:
            self.tree.clear()
            self.note.setText(f"the solutions cannot be read: {e}")
            self.note.show()
            return
        self.note.hide()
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
        selectable = set()
        ids = ([IN_USE] if used == IN_USE else []) + [r.id for r in self.sols]
        for sid in ids:
            try:
                doc = solution_doc(root, sid)
            except (OSError, ValueError) as e:
                it = QTreeWidgetItem(["", solution_label(sid, self.names)])
                it.setData(NAME, INPUTS_MARK, "⚠")
                it.setToolTip(NAME, f"Solution cannot be read: {e}")
                it.setData(0, Qt.UserRole, sid)
                t.addTopLevelItem(it)
                self.items[sid] = it
                continue
            if doc.get("converged") is not False:
                selectable.add(sid)
            sol = next((r for r in self.sols if r.id == sid), None)
            stale, changed = solution_stale(root, sol) if sol is not None else (False, [])
            stale, changed = self._position_staleness(doc, stale, changed)
            unknown = sol is None or sol.extra.get("inputs_unknown")
            mark = "⚠" if stale else "?" if unknown else ""
            params = doc.get("params") or {}
            used_kinds = doc.get("used_observations")
            if used_kinds is None:
                marks = {o.get("kind", "cone") for o in doc.get("observations", ())}
                fitted = {"cones": bool(marks - {"sticker"}), "stickers": "sticker" in marks,
                          "edges": any(e.get("used") for e in doc.get("edges", ())),
                          "photogrammetry": bool((doc.get("photogrammetry") or {}).get("points"))}
                used_kinds = {key: params.get(f"use_{key}", present) for key, present in fitted.items()}
            checks = ["✓" if used_kinds.get(k) else "" for k in ("cones", "stickers", "edges", "photogrammetry")]
            checks.append("✓" if params.get("cone_position_shifts") else "")
            ref = doc.get("reference") or {}
            frame = ("photo" if ref.get("kind") == PHOTO_REFERENCE else ref.get("scan") or
                     next((s for s, pose in (doc.get("scans") or {}).items() if pose.get("fixed")), "—"))
            it = QTreeWidgetItem(["", solution_label(sid, self.names), *checks, frame])
            it.setData(0, Qt.UserRole, sid)
            it.setData(NAME, Qt.UserRole, self.names.get(sid, ""))  # the name as saved (an edit refused: back to it)
            it.setData(NAME, INPUTS_MARK, mark)
            if not self.win.read_only:
                it.setFlags(it.flags() | Qt.ItemIsEditable)
            holds = [label for key, label in (("hold_sticker_normal", "sticker normal"),
                    ("hold_sticker_tangent", "sticker in face"), ("hold_photogrammetry", "photogrammetry"))
                     if params.get("variance_components") and params.get(key)]
            details = (f"Uses: {uses_text(doc)}\nLeft out: {left_out_text(doc, sol)}"
                       f"\nHeld σ: {', '.join(holds) or '—'}")
            mark_tip = _INPUT_TIPS[mark] + "\n" if mark else ""
            it.setToolTip(NAME, f"{mark_tip}{sid or 'transforms.json'} · made "
                                f"{str((sol.created if sol else doc.get('created')) or '')[:16]} · double-click to name it"
                                f"\n{details}")
            for col in range(2, len(HEADERS)):
                it.setToolTip(col, details)
                if col < 7:
                    it.setTextAlignment(col, Qt.AlignCenter)
            if sid == used:
                f = QFont()
                f.setBold(True)
                it.setFont(NAME, f)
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
            rb.setEnabled(not self.win.read_only and sid in selectable)
            if sid not in selectable:
                rb.setToolTip("Measure needs a readable solution that has converged.")
            rb.clicked.connect(lambda _c=False, x=sid: self.win.guard(lambda: self.choose_for_measure(x)))
            self.measure_group.addButton(rb)
            t.setItemWidget(it, 0, rb)
            self.radios[sid] = rb
        self.used = used
        t.setColumnWidth(0, max((rb.sizeHint().width() for rb in self.radios.values()), default=18))
        for c in range(2, len(HEADERS)):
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
        from cloudet.register.solution_store import solution_doc, solution_label, solution_stale

        win = self.win
        root = win.project_root
        doc = solution_doc(root, sid)
        sol = next((r for r in self.sols if r.id == sid), None)
        stale, changed = solution_stale(root, sol) if sol is not None else (False, [])
        stale, changed = self._position_staleness(doc, stale, changed)
        text = f"<b>{escape(solution_label(sid, self.names))}</b>"
        if stale:
            text += ("<br><span style='color:#b45309'>Inputs changed since this solution was made: "
                     f"{escape(', '.join(changed))}.</span><br>"
                     "To use the current inputs, run Pre-check, then Adjust. This makes a new solution and keeps this one.")
        elif sol is None or sol.extra.get("inputs_unknown"):
            text += "<br>Inputs not recorded (made before inputs were recorded)."
        buttons = []
        if win.can_compare() and not win.busy():
            buttons.append(("Compare with in use" if len(self.chosen()) < 2 else "Compare the two",
                            lambda: win.compare(), "What differs, how far each scan moved, whether what one leaves "
                                                   "out agrees with it"))
        win.set_card(text, buttons)

    def _position_staleness(self, doc, stale, changed):
        if not self.win.scans.matches_position_bindings(doc.get("device_positions")) and "scans" not in changed:
            return True, [*changed, "device positions"]
        return stale, changed

    # ---------------------------------------------------------------- actions

    def _edit(self, item, col) -> None:
        if col == NAME and item is not None:
            self.tree.editItem(item, NAME)

    def _renamed(self, item, col) -> None:
        """A name edited in its cell: saved; a name taken (or refused otherwise) is said and the cell goes back. The
        one in use without a record gets a record first (it becomes a solution, named so)."""
        self.win.require_editable()
        from cloudet.register.solution_store import (
            IN_USE,
            keep_in_use,
            rename_solution,
            solution_label,
            solution_names,
        )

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
            from cloudet.register.solution_store import check_solution_name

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

    def choose_for_measure(self, sid: str) -> None:
        """A row's Measure radio chosen: that solution is used in Measure (transforms.json; the one before is kept
        in previous/ and as a solution)."""
        self.win.require_editable()
        from cloudet.register.solution_store import IN_USE, solution_label, use_in_measure

        if sid == getattr(self, "used", None):
            return
        root = self.win.project_root
        if sid == IN_USE:
            raise UserError("the solution in use is in use already")
        now = solution_label(self.used, self.names) if self.used is not None else "none"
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

        from cloudet.register.solution_align import ALIGN_ALL, ALIGN_FIXED

        self.win = win
        lay = QVBoxLayout(self)
        self.head = QLabel("Choose two solutions in the Solutions tab.")
        self.head.setWordWrap(True)
        lay.addWidget(self.head)
        row = QHBoxLayout()
        row.addWidget(QLabel("align by"))
        self.align = QComboBox()
        self.align.addItems([ALIGN_ALL, ALIGN_FIXED])
        self.align_tip = ("How the two solutions are put on each other before each scan's difference: "
                          "least squares over each scan's box corners and centre, or the fixed scan's pose.")
        self.align.setToolTip(self.align_tip)
        self.align.currentTextChanged.connect(lambda _t: self.win.guard(self.realign))
        row.addWidget(self.align)
        self.common = QLabel("")
        self.common.setWordWrap(True)
        self.common.setToolTip("The overall translation and rotation removed before comparing individual scans.")
        row.addWidget(self.common, 1)
        lay.addLayout(row)
        self.tabs = QTabWidget()
        self.moved = self._table(("scan", "|Δ| µm", "Δx", "Δy", "Δz", "|rotation| µrad", "about x", "about y", "about z"),
                                 sortable=True)
        self.moved.horizontalHeader().setStretchLastSection(False)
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
            from cloudet.register.solution_align import aligned_moves

            self.res["moves"] = aligned_moves(**{**self.res["align"], "mode": self.align.currentText()})
            self.show_result(self.res, *self.labels, keep_tab=True)

    # ---------------------------------------------------------------- the tables

    def show_result(self, res: dict, la: str, lb: str, keep_tab: bool = False) -> None:
        """The two solutions' comparison shown; the scan chosen before chosen again by its name (its row moves),
        none when it is not in the result. A new comparison opens Scans moved; another alignment keeps the tab."""
        chosen = self.chosen()
        self.res, self.labels = res, (la, lb)
        what = "; ".join(f"{w} {b}" + (f" (was {a})" if a else "") for w, a, b in res["differs"]) or "nothing"
        inputs = (" · inputs read: another version of " + ", ".join(res["inputs"])) if res.get("inputs") else ""
        self.head.setText(f"{escape(lb)}: {escape(what + inputs)}")
        self.head.setToolTip(f"what differs: {lb} against {la}\nNot yet: the comparison with one solution's weights "
                             "held, and the final quantities")
        mv = res["moves"]
        self.common.setText(mv.common_text())
        self.moved_head.setText(f"{lb} − {la} · axes of {la} · translation µm, rotation µrad (right-handed)")
        t = self.moved
        t.blockSignals(True)
        t.clearSelection()
        t.setSortingEnabled(False)
        rows = [(s_, d, r) for s_, d, r in mv.moves]
        t.setRowCount(len(rows))
        for i, (sid, d, r) in enumerate(rows):
            vals = [(sid.replace("scan_", ""), _natural(sid))]
            if d is None:
                vals.append(("not in both", float("-inf")))
                vals.extend([("", float("-inf"))] * (t.columnCount() - 2))
            else:
                for vector in (d, r):
                    size = float(np.linalg.norm(vector))
                    vals.append((f"{size:.0f}", size))
                    vals.extend((f"{value:+.0f}".replace("-", "−"), float(value)) for value in vector)
            for j, (text, key) in enumerate(vals):
                it = _SortItem(text, key)
                if j:
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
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

    def _left_rows(self, res, la, lb) -> list:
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
                                 {"strong": "red", "suspect": "orange", "ok": ""}[self.win.settings.rules.test_level(t_.p)]))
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

    def picked(self, sid) -> None:
        """Select the table row for the mark hit in the 3D view."""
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
        rows = sorted((s_, d, r) for s_, d, r in mv.moves if d is not None)
        if not rows:
            return [], 1.0, 1.0, 1.0
        starts = {}
        for s_, _d, _r in rows:
            T = al["Ta"][s_]
            c = np.asarray(al["centres"].get(s_) if al["centres"].get(s_) is not None else np.zeros(3), float)
            starts[s_] = transform_point(T, c)
        P = np.array(list(starts.values()))
        extent = max(float(np.max(np.ptp(P, axis=0))) if len(P) > 1 else 1000.0, 100.0)
        t_big = max(float(np.linalg.norm(d)) * 1e-3 for _s, d, _r in rows) or 1e-6
        k = self._scale(0.15 * extent / t_big)
        r_big = max(float(np.linalg.norm(r)) for _s, _d, r in rows) or 1e-6
        per90 = self._scale_up(r_big * 0.3)  # µrad drawn as 90°: the largest arc ≤ 300°
        radius = 0.025 * extent
        out = []
        for s_, d, r in rows:
            c = starts[s_]
            end = c + k * d * 1e-3
            rn = float(np.linalg.norm(r))
            axis_pts, arc = [], np.zeros((0, 3))
            if rn > 0:
                a = r / rn
                axis_pts = [(c + (-0.8 + 0.4 * i) * radius * a, c + (-0.6 + 0.4 * i) * radius * a)
                            for i in range(4)]
                u = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
                u /= np.linalg.norm(u)
                v = np.cross(a, u)
                ang = np.radians(min(rn / per90 * 90.0, 359.0))
                th = np.linspace(0.0, ang, max(8, int(ang / np.radians(5))))
                arc = c + radius * (np.outer(np.cos(th), u) + np.outer(np.sin(th), v))  # right-handed about a
            out.append((s_, c, end, axis_pts, arc, float(np.linalg.norm(d)), rn))
        return out, k, per90, radius

    def show_arrows(self, keep_camera: bool = False) -> None:
        """The 3D view: light grey scans, dark blue movement marks and the chosen scan in orange. Drawn while the
        Solutions tab is shown (the 3D view is another tab's otherwise)."""
        if self.res is None or self.win.tabs.currentWidget() is not self.win.solutions_tab.page:
            return
        marks, k, per90, radius = self.marks()
        if not marks:
            return
        chosen = self.chosen()
        arrows, polylines, tips, pts, click_marks, point_sizes = [], [], [], [], [], {}
        for sid, c, end, axis_pts, arc, _, _ in marks:
            bold = sid == chosen
            colour = _COMPARE_ORANGE if bold else _COMPARE_BLUE
            arrows.append((c, end, colour, 2.2 if bold else 1.0))
            click_marks.append((sid, np.array([c, end]), True))
            for a_, b_ in axis_pts:
                dash = np.array([a_, b_])
                polylines.append((dash, colour, 3.0 if bold else 2.0))
                click_marks.append((sid, dash, True))
            if len(arc) >= 2:
                needle = np.array([c, arc[0]])
                polylines.append((needle, colour, 1.75 if bold else 1.0))
                click_marks.append((sid, needle, True))
                polylines.append((arc, colour, 3.25 if bold else 2.0))
                click_marks.append((sid, arc, True))
                tangent = arc[-1] - arc[-2]
                if (segment := np.linalg.norm(tangent)) > 0:
                    radial = (arc[-1] - c) / radius
                    tip_length = min(radius * (0.23 if bold else 0.17), 2 * np.linalg.norm(arc[-1] - arc[0]))
                    base = arc[-1] - tangent * (tip_length / segment)
                    wing = radial * tip_length * 0.32
                    tips.append((np.array([arc[-1], base + wing, base - wing]), colour, bold))
            point_sizes[len(pts)] = 9 if bold else 6
            pts.append((c, colour, sid.replace("scan_", "")))
        al = self.res["align"]
        spec = {
            "scans": list(al["Ta"]), "transforms": al["Ta"], "scan_colour": "#f0f0f0", "highlight": chosen,
            "selected_scan_colour": "#f8e4d2",
            "on_pick": self.picked,
            "scan_opacity": 1.0, "scan_stride": 4, "comparison": self.res, "comparison_moves": self.res["moves"],
            "display_result": f"Compared {self.labels[0]} and {self.labels[1]}",
            "click_marks": click_marks, "points": pts, "point_sizes": point_sizes, "front_marks": True, "arrows": arrows,
            "polylines": polylines, "arrowheads": tips, "fit": None if keep_camera else "all", "keep_camera": keep_camera,
            "label": f"arrow: translation ×{k:g} · arc: rotation, {per90:g} µrad = 90° · "
                     f"orange: the scan chosen · axes of {self.labels[0]}"}
        view = self.win.view3d
        if (view.focus or {}).get("comparison") is self.res:
            view.restyle(spec)
        else:
            view.show_focus(spec)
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
