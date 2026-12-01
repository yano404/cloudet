"""R9 / R8: the Runs tab — the runs as a parent ▸ trial history (PolyWorks's registration history), the one Measure
uses in bold, a run whose inputs changed since marked — and the Compare table in the middle. Saving a trial
(Save as trial…, after Adjust) and using it in Measure (Use in Measure…) are two steps: a trial is saved without
changing what Measure uses."""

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

__all__ = ["CompareView", "RunsTab"]

ORANGE, GREY = QColor("#b45309"), QColor(130, 130, 130)
IN_USE = "in use"  # the tree's row of a solution in use that has no run record


class RunsTab:
    def __init__(self, win):
        self.win = win
        self.page = QWidget()
        lay = QVBoxLayout(self.page)
        lay.setContentsMargins(0, 4, 0, 0)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["run (parent ▸ trial)", "flag"])
        self.tree.setColumnWidth(0, 190)
        self.tree.currentItemChanged.connect(lambda cur, _p: self.win.guard(lambda: self.selected(cur)))
        lay.addWidget(self.tree, 1)
        self.note = QLabel("Trials are saved without changing Measure; Use in Measure is a separate step.")
        self.note.setWordWrap(True)
        self.note.setObjectName("muted")
        lay.addWidget(self.note)
        self.items: dict = {}
        self.runs = []
        self.names = {}

    # ---------------------------------------------------------------- reading

    def shown(self) -> None:
        self.refresh()

    def refresh(self) -> None:
        from cloudet.objects.run_store import measure_run, run_label, run_names, run_stale
        from cloudet.objects.runs import load_runs

        root = self.win.project_root
        try:
            self.runs = load_runs(root)
            self.names = run_names(root)
        except (OSError, ValueError, KeyError) as e:
            self.tree.clear()
            self.note.setText(f"the runs cannot be read: {e}")
            return
        used = measure_run(root, self.runs)
        keep = self.win.selected_run
        t = self.tree
        t.blockSignals(True)
        t.clear()
        self.items = {}
        doc = self.win.registration_doc
        if doc is not None and used is None:
            it = QTreeWidgetItem([f"in use · adjustment of {str(doc.get('created', '?'))[:16]}",
                                  "used by Measure · no run record"])
            it.setData(0, Qt.UserRole, IN_USE)
            self._bold(it)
            t.addTopLevelItem(it)
            self.items[IN_USE] = it
        ids = {r.id for r in self.runs}
        for r in self.runs:
            stale, _changed = run_stale(root, r)
            flag = "used by Measure" if r.id == used else "trial"
            if stale:
                flag += " · ⚠ inputs changed"
            it = QTreeWidgetItem([run_label(r.id, self.names), flag])
            it.setData(0, Qt.UserRole, r.id)
            it.setToolTip(0, f"{r.id} · {r.created}")
            if r.id == used:
                self._bold(it)
            if stale:
                it.setForeground(1, QBrush(ORANGE))
            self.items[r.id] = it
        for r in self.runs:
            it = self.items[r.id]
            parent = self.items.get(r.parent) if r.parent in ids else None
            (parent.addChild(it) if parent is not None else t.addTopLevelItem(it))
        t.expandAll()
        t.blockSignals(False)
        if keep in self.items:
            t.setCurrentItem(self.items[keep])
        self.note.setText(f"{len(self.runs)} runs · Measure uses {run_label(used, self.names) if used else 'the solution in use'}"
                          " · trials are saved without changing Measure; Use in Measure is a separate step")

    @staticmethod
    def _bold(it) -> None:
        f = QFont()
        f.setBold(True)
        it.setFont(0, f)

    def run(self, rid: str):
        return next((r for r in self.runs if r.id == rid), None)

    # ---------------------------------------------------------------- the card

    def selected(self, item) -> None:
        rid = None if item is None else item.data(0, Qt.UserRole)
        if rid is None:
            return
        self.win.select_run(None if rid == IN_USE else rid)
        self.card(rid)

    def card(self, rid) -> None:
        from cloudet.objects.run_store import measure_run, run_label, run_stale
        from cloudet.registration.inputs import kinds_text, reference_text

        win = self.win
        if rid == IN_USE:
            win.set_card("<b>IN USE</b> · the solution Measure uses (registration/transforms.json), made before runs "
                         "were recorded (no parent, no inputs' versions). Adjust and save a trial to start the "
                         "history.")
            return
        r = self.run(rid)
        doc, _label = win.shown_doc()
        stale, changed = run_stale(win.project_root, r)
        left = r.extra.get("excluded_edges") or []
        w = " · ".join(f"{k.replace('markers:sticker:', 'sticker ').replace('markers', 'cones')} "
                       f"{c['weight_scale']:.3f}" for k, c in ((doc or {}).get("classes") or {}).items())
        s = r.extra.get("settings") or {}
        holds = [n for n, k in (("sticker normal", "hold_sticker_normal"), ("in face", "hold_sticker_tangent"),
                                ("photogrammetry", "hold_photogrammetry")) if s.get(k)]
        used = measure_run(win.project_root, self.runs) == rid
        text = (f"<b>RUN {run_label(rid, self.names)}</b>" + (" · used by Measure" if used else " · trial")
                + f"<br>parent: {run_label(r.parent, self.names)} · made {r.created[:16].replace('T', ' ')}"
                + f"<br>uses: {kinds_text(doc or {})} · frame: {reference_text(doc) if doc else '—'}"
                + f"<br>held σ: {', '.join(holds) or 'none'} · weights: "
                + ("VCE" if s.get("variance_components") else "as given")
                + f"<br>overlaps left out: {', '.join('–'.join(e['scans']) for e in left) or 'none'}"
                + (f"<br>weight scales: {w}" if w else "")
                + ("<br><span style='color:#b45309'>⚠ inputs changed since: " + ", ".join(changed) + "</span>"
                   if stale else "<br>inputs: as the run read them"))
        buttons = [("Use in Measure…", lambda: self.ask_use(rid), "Measure (and the current window) use this run")
                   if not used else None,
                   ("Rename…", lambda: self.ask_rename(rid), "A name for this run"),
                   ("Compare with parent", lambda: win.compare(), "What the trial changed, and what it gives")
                   if win.can_compare() and not win.busy() else None]
        win.set_card(text, [b for b in buttons if b is not None])

    # ---------------------------------------------------------------- actions

    def ask_rename(self, rid: str) -> None:
        from cloudet.objects.run_store import rename_run

        dlg = QInputDialog(self.win)
        dlg.setWindowTitle("Rename the run")
        dlg.setLabelText(f"Name of run {rid}:")
        dlg.setTextValue(self.names.get(rid, ""))
        if self.win.run_dialog(dlg) != QDialog.Accepted:
            return
        try:
            rename_run(self.win.project_root, rid, dlg.textValue())
        except (OSError, ValueError) as e:
            raise UserError(f"not renamed: {e}") from e
        self.win.status(f"run {rid} is called {dlg.textValue().strip()}")
        self.refresh()
        self.win.reload_registration()

    def ask_use(self, rid: str) -> None:
        """Use in Measure…: what changes said first (Measure's recomputations come with the new window's Measure:
        listed there; for now the current window's Measure refits by hand)."""
        from cloudet.objects.run_store import measure_run, run_label, use_in_measure
        from cloudet.ui.long_message import LongMessage

        root = self.win.project_root
        before = measure_run(root, self.runs)
        now = run_label(before, self.names) if before else "the solution in use (no run record)"
        from cloudet.objects.run_store import run_stale

        stale, changed = run_stale(root, self.run(rid))
        text = (f"Use {run_label(rid, self.names)} in Measure? Measure now uses {now}."
                + (f" Note: its inputs changed since it was adjusted ({', '.join(changed)})." if stale else ""))
        details = ("These will be marked for recomputing: the faces fitted and the centres / widths built with the "
                   "solution before — Measure is not in the new window yet: the list comes with its stage. In the "
                   "current window's Measure, fit them again.\n\n"
                   f"{now} stays saved and can be used again (it is also kept as the previous adjustment: Restore "
                   "in the current window swaps back).")
        if self.win.run_dialog(LongMessage(self.win, "Use in Measure", text, details, ok="Use in Measure")) \
                != QDialog.Accepted:
            return
        try:
            use_in_measure(root, rid)
        except (OSError, ValueError) as e:
            raise UserError(f"not changed: {e}") from e
        self.win.status(f"Measure uses {run_label(rid, self.names)} (registration/transforms.json); the one before "
                        "is kept as previous")
        self.win.reload_registration()
        self.refresh()


class CompareView(QWidget):
    """R8 in the middle: a trial against its parent."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        lay = QVBoxLayout(self)
        self.head = QLabel("<b>Compare trials with their parent</b>")
        lay.addWidget(self.head)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["", "parent", "trial"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(self.table, 1)
        self.foot = QLabel("")
        self.foot.setWordWrap(True)
        self.foot.setObjectName("muted")
        lay.addWidget(self.foot)

    def show_result(self, res: dict, parent_label: str, trial_label: str) -> None:
        rows: list[tuple] = []

        def head(text):
            rows.append((text, "", "", True))

        self.table.setHorizontalHeaderLabels(["", f"{parent_label} (parent)", trial_label])
        rows.append(("changed from parent", "—", "; ".join(res["changed"]), False))
        if res["inputs"]:
            rows.append(("inputs read", "", "; ".join(res["inputs"]), False))
        head("weights (weight scale = 1 / variance factor; VCE in both)")
        for k, (a, b) in res["weights"].items():
            rows.append((k, "—" if a is None else f"{a:.3f}", "—" if b is None else f"{b:.3f}", False))
        rows.append(("weights fixed to the parent", "—", "the next stage (a re-adjustment with the parent's weights)",
                     False))
        head("left-out observations vs the trial's prediction (they leave the outlier counts: shown here)")
        tot = res.get("left_out_total")
        if tot is not None:
            rows.append(("all left out", "", f"χ² {tot[0]:.1f} / {tot[1]} · p {tot[2]:.2g}", False))
        for kind, what, t, why in res["left_out"]:
            rows.append((f"{kind} {what}", "used", (f"χ² {t.chi2:.1f} / {t.dof} · p {t.p:.2g}" if t is not None else "—")
                         + (f" ({why})" if why else ""), False))
        head("pose change from the parent · at each scan's centre · the frame of the solutions")
        for s, v in sorted(res["poses"].items(), key=lambda kv: -(kv[1] or (0, 0))[0]):
            rows.append((s, "—", "not in the trial" if v is None else f"{v[0]:.0f} µm / {v[1]:.0f} µrad", False))
        head("final quantities · same faces, same definition")
        rows.append(("centres, widths", "Measure's stage", "Measure's stage", False))
        t = self.table
        t.setRowCount(len(rows))
        for i, (a, b, c, is_head) in enumerate(rows):
            for j, v in enumerate((a, b, c)):
                it = QTableWidgetItem(v)
                it.setToolTip(v)
                if is_head:
                    it.setForeground(QBrush(GREY))
                t.setItem(i, j, it)
        t.resizeColumnsToContents()
        self.foot.setText(" · ".join(res.get("notes") or []) or
                          "Left-out observations: the trial adjusted again from its inputs and settings (as Check "
                          "does), each predicted with Baarda's test (weights of the trial).")
