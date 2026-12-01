"""R2 / R3: the Scans tab — scan › its overlaps (:mod:`cloudet.app2.overlaps`). Compute overlaps runs the current
computation (:func:`cloudet.registration.run.compute_edges`, off the UI thread); an overlap's card has Leave out… (a
reason is required; registration/excluded_edges.json), Use again, and Review overlap (R3: the two maps per common
face, at the joint solution and with this overlap alone, in the middle of the window)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.ui.errors import UserError
from cloudet.ui.workers import ComputeWorker

__all__ = ["ScansTab"]

ORANGE, GREY, RED = QColor("#b45309"), QColor(140, 140, 140), QColor("#b00020")


class ScansTab:
    def __init__(self, win):
        self.win = win
        self.page = QWidget()
        lay = QVBoxLayout(self.page)
        lay.setContentsMargins(0, 4, 0, 0)
        t = QTreeWidget()
        t.setHeaderLabels(["scan › ICP overlaps", "flag"])
        t.setColumnWidth(0, 190)
        t.setToolTip("Each scan with its overlaps. flag: ✓ used; ⚠ the adjustment in use's leave-one-out test "
                     "p < 0.01; excluded: left out by a decision (why: on the card); not used: the ICP result or the "
                     "settings; * the adjustment in use differs from the next Adjust (press Adjust).")
        t.currentItemChanged.connect(lambda cur, _p: self.win.guard(lambda: self.selected(cur)))
        lay.addWidget(t, 1)
        self.tree = t
        row = QHBoxLayout()
        self.compute_btn = QPushButton("Compute overlaps")
        self.compute_btn.setToolTip("ICP between every overlapping pair of enabled scans (pairs computed before and "
                                    "unchanged are reused); the overlaps left out stay out")
        self.compute_btn.clicked.connect(lambda: self.win.guard(self.compute))
        row.addWidget(self.compute_btn)
        row.addStretch()
        lay.addLayout(row)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setObjectName("muted")
        lay.addWidget(self.summary)
        self.rows = []
        self.edges = None
        self.exclusions = []
        self.worker = None
        self.review_worker = None
        self.review_widget = None
        self.items: dict = {}  # (scan, pair) -> item

    def shown(self) -> None:
        self.refresh()

    def refresh(self) -> None:
        from cloudet.app2.overlaps import overlap_rows
        from cloudet.registration.edge_exclusions import load_edge_exclusions
        from cloudet.registration.edges import load_edges

        root = self.win.project_root
        self.edges = load_edges(root, self.win.scans)
        try:
            self.exclusions = load_edge_exclusions(root)
            bad = ""
        except (OSError, ValueError) as e:
            self.exclusions, bad = [], f" The overlaps left out cannot be read ({e}): Adjust will refuse."
        self.rows = overlap_rows(self.edges, self.win.settings.registration, self.exclusions, self.win.registration_doc)
        cur = self.current_pair()
        t = self.tree
        t.blockSignals(True)
        t.clear()
        self.items = {}
        for s in self.win.scans.enabled():
            mine = [r for r in self.rows if s.id in r.pair]
            top = QTreeWidgetItem([s.id, "overlaps " + " · ".join(r.label().replace(" ↔ ", "–") for r in mine)
                                   if mine else "no overlap"])
            top.setData(0, Qt.UserRole, ("scan", s.id))
            for r in mine:
                ch = QTreeWidgetItem([r.label(), r.flag()])
                ch.setData(0, Qt.UserRole, ("overlap", r.source, r.target))
                ch.setToolTip(1, r.why or "")
                colour = GREY if not r.used_next else (ORANGE if (r.test_p or 1) < 0.01 else None)
                if r.differs:
                    colour = RED
                if colour is not None:
                    for c in (0, 1):
                        ch.setForeground(c, QBrush(colour))
                top.addChild(ch)
                self.items[(s.id, r.pair)] = ch
            t.addTopLevelItem(top)
        t.blockSignals(False)
        n_used = sum(r.used_next for r in self.rows)
        n_ex = sum(r.excluded for r in self.rows)
        n_diff = sum(r.differs for r in self.rows)
        self.summary.setText(
            ("No overlaps yet (Compute overlaps)." if self.edges is None or not self.edges.records else
             f"ICP overlaps: {len(self.rows)} · {n_used} used by the next Adjust · {n_ex} left out by a decision · "
             f"{len(self.rows) - n_used - n_ex} left out by the acceptance rule"
             + (f" · {n_diff} not as the adjustment in use has them (*)" if n_diff else "")) + bad)
        if cur is not None:
            for (sid, pair), it in self.items.items():
                if pair == cur:
                    t.setCurrentItem(it)
                    it.parent().setExpanded(True)
                    break

    def current_pair(self):
        it = self.tree.currentItem()
        d = None if it is None else it.data(0, Qt.UserRole)
        return (d[1], d[2]) if d and d[0] == "overlap" else None

    def row(self, pair):
        return next((r for r in self.rows if r.pair == tuple(pair)), None)

    # ---------------------------------------------------------------- the card

    def selected(self, item) -> None:
        d = None if item is None else item.data(0, Qt.UserRole)
        if not d:
            return
        self.win.show_centre(None)
        if d[0] == "scan":
            s = self.win.scans.get(d[1])
            self.win.set_card(f"<b>{d[1]}</b> · SCAN<br>{s.cloud if s else ''}<br>"
                              f"{'registered' if d[1] in self.win.transforms else 'not registered'}")
            self.win.view3d.show_focus({"scans": [d[1]], "points": [], "lines": [], "label": d[1]})
            return
        r = self.row((d[1], d[2]))
        if r is None:
            return
        parts = [f"<b>OVERLAP {r.label()}</b> ({r.source} → {r.target})",
                 f"Method: point-to-plane · Tukey 0.2 mm · {self.win.settings.registration.voxel_mm:g} mm voxels",
                 f"Blocks {r.blocks if r.blocks is not None else '—'} · inliers "
                 f"{r.inliers if r.inliers is not None else '—'} · RMS {r.rms_um:.0f} µm" if r.rms_um is not None
                 else f"ICP: {r.status} {r.why}",
                 f"In the adjustment in use: χ²/dof {r.chi2_dof:.2f}" if r.chi2_dof is not None else
                 "In the adjustment in use: " + ("not used" + (f" ({r.in_use_reason})" if r.in_use_reason else "")
                                                 if r.in_use is False else "—"),
                 (f"Leave-one-out (quick, weights kept): χ² {r.test_chi2:.1f} / {r.test_dof} dof, p {r.test_p:.2g}"
                  if r.test_p is not None else "Leave-one-out: —"),
                 "Next Adjust: " + ("uses it" if r.used_next else f"leaves it out — {r.why}")]
        if r.differs:
            parts.append("<span style='color:#b00020'>* the adjustment in use "
                         + ("used it" if r.in_use else f"left it out ({r.in_use_reason})") + ": press Adjust</span>")
        parts.append("<span style='color:#888'>Faces used (matte / mirror) per pair: a later stage</span>")
        buttons = [("Use again", lambda: self.include(r.pair), "Take it out of the record: Adjust uses it again")
                   if r.excluded else
                   ("Leave out…", lambda: self.ask_exclude(r.pair), "Leave this overlap out of Adjust and Check, with "
                                                                    "why (registration/excluded_edges.json)")]
        if r.status == "ok":
            buttons.append(("Review overlap", lambda: self.review(r.pair),
                            "The two scans' differences per common face: at the joint solution and with this overlap "
                            "alone"))
        self.win.set_card("<br>".join(parts), buttons)
        self.win.view3d.show_focus({"scans": [r.source, r.target], "points": [], "lines": [],
                                    "label": f"{r.source} + {r.target} · overlap {r.label()}"})
        self.win.table.set_kind("ICP overlap")

    # ---------------------------------------------------------------- leave out / use again

    def ask_exclude(self, pair) -> None:
        from cloudet.registration.edge_exclusions import pair_text

        dlg = QInputDialog(self.win)
        dlg.setWindowTitle("Leave out an overlap")
        dlg.setLabelText(f"Why is the overlap {pair_text(pair)} left out of the adjustment?\n(recorded with today's "
                         "date; it applies at the next Adjust)")
        if self.win.run_dialog(dlg) != QDialog.Accepted:
            return
        self.exclude(pair, dlg.textValue())

    def exclude(self, pair, reason: str) -> None:
        from cloudet.registration.edge_exclusions import add_edge_exclusion

        if not str(reason or "").strip():
            raise UserError("say why the overlap is left out: nothing was recorded")
        try:
            e = add_edge_exclusion(self.win.project_root, *pair, reason)
        except (OSError, ValueError) as err:
            raise UserError(f"not left out: {err}") from err
        self._changed(f"overlap {'–'.join(e.scans)} left out ({e.reason}) — Pre-check runs again")

    def include(self, pair) -> None:
        from cloudet.registration.edge_exclusions import remove_edge_exclusion

        try:
            e = remove_edge_exclusion(self.win.project_root, *pair)
        except (OSError, ValueError) as err:
            raise UserError(f"not used again: {err}") from err
        self._changed(f"overlap {'–'.join(e.scans)} used again — Pre-check runs again")

    def _changed(self, msg: str) -> None:
        self.win.refresh_from_disk()
        self.refresh()
        self.selected(self.tree.currentItem())
        self.win.status(msg)

    # ---------------------------------------------------------------- compute

    def compute(self) -> None:
        from cloudet.registration.edges import compute_edges

        if self.worker is not None:
            raise UserError("overlaps are being computed")
        self.win.refresh_from_disk()  # the settings as they are now (the current window may have changed them)
        root, params = Path(self.win.project_root), self.win.settings.registration
        self.compute_btn.setEnabled(False)
        self.win.status("computing the overlaps (ICP) …")
        w = ComputeWorker(lambda: compute_edges(root, params, cancelled=lambda: self.win.closed), self.page)
        w.finished.connect(lambda: self.win.guard(lambda: self._computed(w, root)))
        w.finished.connect(w.deleteLater)
        self.worker = w
        w.start()

    def _computed(self, w, root) -> None:
        self.worker = None
        self.compute_btn.setEnabled(True)
        if self.win.closed or Path(self.win.project_root) != root:
            return
        if w.error is not None:
            raise UserError(f"overlaps not computed: {w.error}")
        self.refresh()
        self.win.status(f"overlaps computed: {len(w.result.records)} pairs — Pre-check runs again")

    # ---------------------------------------------------------------- R3

    def review(self, pair) -> None:
        from cloudet.app2.overlaps import review_overlap

        if self.review_worker is not None:
            raise UserError("a review is being computed")
        self.win.refresh_from_disk()  # the run named on the maps is the one the review reads
        root = Path(self.win.project_root)
        self.win.status(f"reviewing the overlap {pair[0]} → {pair[1]} (both scans' thinned clouds) …")
        w = ComputeWorker(lambda: review_overlap(root, *pair), self.page)
        w.finished.connect(lambda: self.win.guard(lambda: self._reviewed(w, root)))
        w.finished.connect(w.deleteLater)
        self.review_worker = w
        w.start()

    def _reviewed(self, w, root) -> None:
        from cloudet.app2.review import ReviewWidget

        self.review_worker = None
        if self.win.closed or Path(self.win.project_root) != root:
            return
        if w.error is not None:
            raise UserError(f"overlap not reviewed: {w.error}")
        rv = w.result
        if self.review_widget is None:
            self.review_widget = ReviewWidget()
        self.review_widget.show_review(rv, self.win.run_name())
        self.win.show_centre(self.review_widget)
        r = self.row((rv.source, rv.target))
        colour = {"pulled": "#b45309", "overlap": "#b00020"}.get(rv.hint_level, "#333")
        chi = f" (χ²/dof of this overlap {r.chi2_dof:.1f})" if r is not None and r.chi2_dof is not None else ""
        self.win.set_card(f"<b>OVERLAP {r.label() if r else ''}</b> · REVIEW<br><span style='color:{colour}'>{rv.hint}"
                          f"</span>{chi}<br><span style='color:#888'>±100–200 µm stripes along the passes are the "
                          "LLP's, the limit that can be told apart</span>",
                          [("Back to 3D", lambda: self.selected(self.tree.currentItem()), "The 3D view again")])
        self.win.status(f"overlap {rv.source} → {rv.target}: {rv.hint_level}")
