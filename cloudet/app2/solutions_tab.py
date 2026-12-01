"""R9 / R8 (12-02): the Solutions tab — the solutions side by side (they differ in what they use; none is made from
another): name, what it uses, what it leaves out, its frame, whether Measure uses it, its inputs (⚠ when one changed
after it was made) — and Compare solutions in the middle (two chosen; one: against the one Measure uses). Saving a
solution (Save solution…, after Adjust) and using it in Measure (Use in Measure…) are two steps."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHeaderView,
    QInputDialog,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.ui.errors import UserError

__all__ = ["CompareView", "SolutionsTab"]

ORANGE, GREY, RED = QColor("#b45309"), QColor(130, 130, 130), QColor("#b00020")
HEADERS = ("solution", "uses", "left out", "frame", "Measure", "inputs")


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

    def refresh(self) -> None:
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
        keep = self.win.selected_solution
        t = self.tree
        t.blockSignals(True)
        t.clear()
        self.items = {}
        ids = ([IN_USE] if used == IN_USE else []) + [r.id for r in self.sols]
        for sid in ids:
            try:
                doc = solution_doc(root, sid)
            except (OSError, ValueError) as e:
                it = QTreeWidgetItem([solution_label(sid, self.names), f"cannot be read: {e}", "", "", "", ""])
                it.setData(0, Qt.UserRole, sid)
                t.addTopLevelItem(it)
                self.items[sid] = it
                continue
            sol = next((r for r in self.sols if r.id == sid), None)
            stale, changed = solution_stale(root, sol) if sol is not None else (False, [])
            inputs = ("⚠ " + ", ".join(changed)) if stale else ("—" if sol is None or sol.extra.get("inputs_unknown")
                                                                 else "✓")
            it = QTreeWidgetItem([solution_label(sid, self.names), uses_text(doc), left_out_text(doc, sol),
                                  frame_text(doc).replace(" fixed", ""), "in use" if sid == used else "", inputs])
            it.setData(0, Qt.UserRole, sid)
            it.setToolTip(0, f"{sid or 'transforms.json'} · made {str((sol.created if sol else doc.get('created')) or '')[:16]}")
            if sid == used:
                f = QFont()
                f.setBold(True)
                for c in (0, 4):
                    it.setFont(c, f)
            if stale:
                it.setForeground(5, QBrush(ORANGE))
            t.addTopLevelItem(it)
            self.items[sid] = it
        for c in range(len(HEADERS)):
            t.resizeColumnToContents(c)
        t.blockSignals(False)
        if keep in self.items:
            t.setCurrentItem(self.items[keep])
        self.note.setText(f"{len(self.sols)} solutions, side by side · Measure uses "
                          f"{solution_label(used, self.names) if used is not None else 'none'} · solutions are saved "
                          "without changing Measure; Use in Measure is a separate step. Choose two to compare them "
                          "(one: against the one Measure uses).")

    def chosen(self) -> list:
        return [it.data(0, Qt.UserRole) for it in self.tree.selectedItems()]

    def _sync(self) -> None:
        self.win.summary.sync_buttons()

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
        made = str((sol.created if sol else doc.get("created")) or "")[:16].replace("T", " ")
        text = (f"<b>SOLUTION {solution_label(sid, self.names)}</b>" + (" · used by Measure" if used else "")
                + f"<br>uses {uses_text(doc)} · frame {frame_text(doc)} · σ held: {', '.join(holds) or 'none'}"
                + f"<br>left out: {left_out_text(doc, sol)}<br>made {made} · "
                + ("<span style='color:#b45309'>⚠ inputs changed since: " + ", ".join(changed) + "</span>" if stale else
                   ("made before solutions were recorded: its inputs' versions are not known"
                    if sol is None or sol.extra.get("inputs_unknown") else "inputs as it read them ✓")))
        buttons = []
        if not used and sid != IN_USE:
            buttons.append(("Use in Measure…", lambda: self.ask_use(sid), "Measure (and the current window) use it"))
        if sid != IN_USE:
            buttons.append(("Rename…", lambda: self.ask_rename(sid), "A name for this solution"))
        if win.can_compare() and not win.busy():
            buttons.append(("Compare with in use" if len(self.chosen()) < 2 else "Compare the two",
                            lambda: win.compare(), "What differs, how far each scan moved, whether what one leaves "
                                                   "out agrees with it"))
        win.set_card(text, buttons)

    # ---------------------------------------------------------------- actions

    def ask_rename(self, sid: str) -> None:
        from cloudet.objects.solution_store import rename_solution

        dlg = QInputDialog(self.win)
        dlg.setWindowTitle("Rename the solution")
        dlg.setLabelText(f"Name of solution {sid}:")
        dlg.setTextValue(self.names.get(sid, ""))
        if self.win.run_dialog(dlg) != QDialog.Accepted:
            return
        try:
            rename_solution(self.win.project_root, sid, dlg.textValue())
        except (OSError, ValueError) as e:
            raise UserError(f"not renamed: {e}") from e
        self.win.status(f"solution {sid} is called {dlg.textValue().strip()}")
        self.refresh()
        self.win.reload_registration()

    def ask_use(self, sid: str) -> None:
        """Use in Measure…: what changes said first (Measure's recomputations come with the new window's Measure)."""
        from cloudet.objects.solution_store import measure_solution, solution_label, solution_stale, use_in_measure
        from cloudet.ui.long_message import LongMessage

        root = self.win.project_root
        before = measure_solution(root, self.sols)
        now = solution_label(before, self.names) if before is not None else "none"
        sol = next((r for r in self.sols if r.id == sid), None)
        stale, changed = solution_stale(root, sol) if sol is not None else (False, [])
        text = (f"Use {solution_label(sid, self.names)} in Measure? Measure now uses {now}."
                + (f" Note: its inputs changed since it was made ({', '.join(changed)})." if stale else ""))
        details = ("These will be marked for recomputing: the faces fitted and the quantities built with the solution "
                   "before — Measure is not in the new window yet: the list comes with its stage. In the current "
                   "window's Measure, fit them again.\n\n"
                   + (f"{now} has no record: it is kept as a solution first (a row of the list), so it can be used "
                      "again." if before == "" else
                      f"{now} stays saved and can be used again (it is also kept as the previous adjustment: Restore "
                      "in the current window swaps back)."))
        if self.win.run_dialog(LongMessage(self.win, "Use in Measure", text, details, ok="Use in Measure")) \
                != QDialog.Accepted:
            return
        try:
            use_in_measure(root, sid)
        except (OSError, ValueError) as e:
            raise UserError(f"not changed: {e}") from e
        self.win.status(f"Measure uses {solution_label(sid, self.names)} (registration/transforms.json); the one "
                        "before is kept as previous")
        self.win.reload_registration()
        self.refresh()


class CompareView(QWidget):
    """R8 in the middle: two solutions, from the top: what differs, how far each scan moved, whether the observations
    one leaves out agree with it, the weights as σ."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        lay = QVBoxLayout(self)
        self.head = QLabel("<b>Compare solutions</b>")
        lay.addWidget(self.head)
        self.table = QTableWidget(0, 3)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(self.table, 1)
        self.foot = QLabel("")
        self.foot.setWordWrap(True)
        self.foot.setObjectName("muted")
        lay.addWidget(self.foot)

    def show_result(self, res: dict, la: str, lb: str) -> None:
        rows: list[tuple] = []

        def head(text):
            rows.append((text, "", "", "head"))

        self.head.setText(f"<b>Compare solutions · {la} and {lb}</b>")
        self.table.setHorizontalHeaderLabels(["", la, lb])
        head("1 · what differs")
        for what, a, b in res["differs"] or [("nothing", "", "")]:
            rows.append((what, a, b, ""))
        if res.get("inputs"):
            rows.append(("inputs read: another version of " + ", ".join(res["inputs"]), "", "", ""))
        head(f"2 · how far each scan moved ({lb} − {la}) · at the scan's centre · largest first")
        for s, um, ur in res["moves"]:
            rows.append((s, "not in it" if um is None else f"{um:.0f} µm · {ur:.0f} µrad", "", ""))
        for block in res["left_out"]:
            leaver = la if block["leaver"] == res["a"] else lb
            head(f"3 · do the observations {leaver} leaves out agree with it? (its prediction, Baarda)")
            if block["note"]:
                rows.append((block["note"], "", "", ""))
            if block["total"] is not None:
                c2, dof, p = block["total"]
                n = sum(1 for _w, t, _y in block["rows"] if t is not None)
                rows.append((f"the {n} together", f"χ² {c2:.1f} / {dof}", f"p {p:.2g}", ""))
            for what, t, why in block["rows"]:
                if t is None:
                    rows.append((what, "—", why, ""))
                else:
                    rows.append((what, f"χ² {t.chi2:.1f} / {t.dof}", f"p {t.p:.2g}", "red" if t.p < 0.01 else
                                 "orange" if t.p < 0.05 else ""))
        head("4 · weights as σ (prior σ / √weight scale)")
        for word, (a, b) in res["sigmas"].items():
            rows.append((word, a, b, ""))
        t = self.table
        t.setRowCount(len(rows))
        for i, (a, b, c, tag) in enumerate(rows):
            for j, v in enumerate((a, b, c)):
                it = QTableWidgetItem(v)
                it.setToolTip(v)
                if tag == "head":
                    it.setForeground(QBrush(GREY))
                elif tag == "red" and j > 0:
                    it.setForeground(QBrush(RED))
                elif tag == "orange" and j > 0:
                    it.setForeground(QBrush(ORANGE))
                t.setItem(i, j, it)
        t.resizeColumnsToContents()
        self.foot.setText("Not yet: the comparison with one solution's weights held, and the final quantities "
                          "(Measure's stage).")
