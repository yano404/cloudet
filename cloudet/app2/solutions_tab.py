"""R9 / R8 (12-02): the Solutions tab — the solutions side by side (they differ in what they use; none is made from
another): name, what it uses, what it leaves out, its frame, whether Measure uses it, its inputs (⚠ when one changed
after it was made) — and Compare solutions in the middle (two chosen; one: against the one Measure uses). Saving a
solution (Save solution…, after Adjust) and using it in Measure are two steps: the Measure column's radio buttons
(12-02 noon) say which one Measure uses — another chosen, it is used (Measure's results recomputed: said first, only
when there are some). A name is edited in its cell (double-click); a name already taken is refused."""

from __future__ import annotations

from PySide6.QtCore import Qt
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
                it = QTreeWidgetItem(["", solution_label(sid, self.names), f"cannot be read: {e}", "", "", ""])
                it.setData(0, Qt.UserRole, sid)
                t.addTopLevelItem(it)
                self.items[sid] = it
                continue
            sol = next((r for r in self.sols if r.id == sid), None)
            stale, changed = solution_stale(root, sol) if sol is not None else (False, [])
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
        t.blockSignals(False)
        if keep in self.items:
            t.setCurrentItem(self.items[keep])
        self.note.setText(f"{len(self.sols)} solutions, side by side · Measure uses "
                          f"{solution_label(used, self.names) if used is not None else 'none'} · Measure: the one Measure "
                          "uses (choose another to switch) · a name is edited in its cell (double-click) · choose two "
                          "to compare them (one: against the one Measure uses).")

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
        made = str((sol.created if sol else doc.get("created")) or "")[:16].replace("T", " ")
        text = (f"<b>SOLUTION {solution_label(sid, self.names)}</b>" + (" · used by Measure" if used else "")
                + f"<br>uses {uses_text(doc)} · frame {frame_text(doc)} · σ held: {', '.join(holds) or 'none'}"
                + f"<br>left out: {left_out_text(doc, sol)}<br>made {made} · "
                + ("<span style='color:#b45309'>⚠ inputs changed since: " + ", ".join(changed) + "</span>" if stale else
                   ("made before solutions were recorded: its inputs' versions are not known"
                    if sol is None or sol.extra.get("inputs_unknown") else "inputs as it read them ✓")))
        buttons = []
        if win.can_compare() and not win.busy():
            buttons.append(("Compare with in use" if len(self.chosen()) < 2 else "Compare the two",
                            lambda: win.compare(), "What differs, how far each scan moved, whether what one leaves "
                                                   "out agrees with it"))
        win.set_card(text, buttons)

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
    """R8 in the middle: two solutions, from the top: what differs, how far each scan moved, whether the observations
    one leaves out agree with it, the weights as σ."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        lay = QVBoxLayout(self)
        from PySide6.QtWidgets import QComboBox, QHBoxLayout

        from cloudet.objects.solution_align import ALIGN_ALL, ALIGN_FIXED

        row = QHBoxLayout()
        self.head = QLabel("<b>Compare solutions</b>")
        row.addWidget(self.head, 1)
        row.addWidget(QLabel("align by"))
        self.align = QComboBox()
        self.align.addItems([ALIGN_ALL, ALIGN_FIXED])
        self.align.setToolTip("How the two solutions are put on each other before each scan's difference: all scans "
                              "as close as possible (least squares over each scan's box corners and centre), or the "
                              "fixed scan's pose")
        self.align.currentTextChanged.connect(lambda _t: self.win.guard(self.realign))
        row.addWidget(self.align)
        lay.addLayout(row)
        self.res = None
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

    def realign(self) -> None:
        if self.res is not None:
            from cloudet.objects.solution_align import aligned_moves

            self.res["moves"] = aligned_moves(**{**self.res["align"], "mode": self.align.currentText()})
            self.show_result(self.res, *self.labels)

    def arrows(self):
        """The 3D view's arrows: each scan's centre (first solution's frame) and its difference, scaled; the scale."""
        import numpy as np

        mv = self.res["moves"]
        al = self.res["align"]
        rows = [(s, d) for s, d, _r in mv.moves if d is not None]
        if not rows:
            return [], 1.0
        starts = {}
        for s, _d in rows:
            T = al["Ta"][s]
            c = np.asarray(al["centres"].get(s) if al["centres"].get(s) is not None else np.zeros(3), float)
            starts[s] = T[:3, :3] @ c + T[:3, 3]
        P = np.array(list(starts.values()))
        extent = float(np.max(np.ptp(P, axis=0))) if len(P) > 1 else 1000.0
        biggest = max(float(np.linalg.norm(d)) * 1e-3 for _s, d in rows) or 1e-6
        raw = 0.15 * max(extent, 100.0) / biggest
        k = 10 ** np.floor(np.log10(raw))
        k = float(max(m * k for m in (1, 2, 5) if m * k <= raw))
        out = []
        for s, d in rows:
            size = float(np.linalg.norm(d))
            out.append((s, starts[s], starts[s] + k * d * 1e-3, size))
        return out, k

    def show_arrows(self) -> None:
        """Each scan's difference as an arrow from its centre in the 3D view (enlarged; colour = size)."""
        arrows, k = self.arrows()
        if not arrows:
            return
        top = max(a[3] for a in arrows) or 1.0

        def colour(size):
            f = min(size / top, 1.0)  # blue (small) → orange → red (largest)
            return "#2563eb" if f < 0.34 else ("#d97706" if f < 0.67 else "#dc2626")

        self.arrow_scale = k
        self.win.view3d.show_focus({"scans": [], "points": [(a, colour(sz), s.replace("scan_", "")) for s, a, _b, sz in arrows],
                                    "lines": [], "arrows": [(a, b, colour(sz)) for _s, a, b, sz in arrows],
                                    "fit": "all", "label": f"Compare · {self.labels[1]} − {self.labels[0]} · arrows "
                                                           f"×{k:g} · colour = size (blue small, red largest)"})

    def show_result(self, res: dict, la: str, lb: str) -> None:
        self.res, self.labels = res, (la, lb)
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
        import numpy as np

        mv = res["moves"]
        head(f"2 · how far each scan moved ({lb} − {la}) · aligned by {mv.mode} · axes of {la}'s frame · largest first")
        rows.append(("scan", "Δx, Δy, Δz (µm) at its centre · size", "rotation about x, y, z (µrad) · size", "head"))
        for s, d, r in mv.moves:
            if d is None:
                rows.append((s, "not in both", "", ""))
                continue
            rows.append((s, f"{d[0]:+.0f}, {d[1]:+.0f}, {d[2]:+.0f} · {np.linalg.norm(d):.0f}",
                         f"{r[0]:+.0f}, {r[1]:+.0f}, {r[2]:+.0f} · {np.linalg.norm(r):.0f}", ""))
        rows.append((mv.common_text(), "", "", ""))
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
        self.foot.setText(f"{mv.common_text()}. Not yet: the comparison with one solution's weights held, and the "
                          "final quantities (Measure's stage).")
        if self.win.tabs.currentWidget() is self.win.solutions_tab.page:  # the 3D view is the Solutions tab's then
            self.show_arrows()
