"""R2 / R3: the Scans tab — scan › its overlaps (:mod:`cloudet.app2.overlaps`). Compute overlaps runs the current
computation (:func:`cloudet.registration.run.compute_edges`, off the UI thread). Choosing an overlap shows where
its ICP looks (R3, 12-02): the two scans faint and the ICP's points coloured by their face, in the 3D view; its
card gives the ICP's numbers, what it holds (the Pre-check's sentence), its test, its use (the same switch as the
OBSERVATIONS table's) and a Review button per face: the current window's Review of that face below the 3D view,
the two scans placed by the joint solution or by this overlap alone."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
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
        self.look_result = None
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
        parts.insert(1, "use: " + ("✗ left out" + (f" — {r.why}" if r.why else "") if r.excluded else
                                    "✓" if r.used_next else f"— not switchable ({r.why})"))
        buttons = []
        if r.excluded or r.used_next:  # the same switch as the table's use check (the table is the place for it)
            buttons.append(("Tick use" if r.excluded else "Untick use",
                            lambda: self.include(r.pair) if r.excluded else self.exclude(r.pair, ""),
                            "The use check of the OBSERVATIONS table: applies at the next Adjust (a note, the "
                            "optional reason, is written in the table's note column)"))
        pc = self.win.precheck_result
        hold = next((o for o in (pc.overlaps if pc is not None and pc.ok else [])
                     if {o.source, o.target} == {r.source, r.target}), None)
        if hold is not None:
            parts.insert(3, f"holds (Pre-check): {hold.text()}")
        self.card_parts, self.card_buttons = parts, buttons
        self.win.set_card("<br>".join(parts), buttons)
        self.win.view3d.show_focus({"scans": [r.source, r.target], "points": [], "lines": [], "scan_opacity": 0.15,
                                    "label": f"{r.source} + {r.target} · overlap {r.label()}"})
        self.win.table.set_kind("ICP overlap")
        if r.status == "ok":
            self.look(r.pair)

    # ---------------------------------------------------------------- use (the table's switch)

    def exclude(self, pair, reason: str = "") -> None:
        """Untick an overlap's use (registration/excluded_edges.json; the reason optional)."""
        from cloudet.objects.use_switch import set_use

        try:
            said = set_use(self.win.project_root, ("overlap", *pair), False, reason)
        except (OSError, ValueError) as err:
            raise UserError(f"not changed: {err}") from err
        self._changed(said + " — Pre-check runs again")

    def include(self, pair) -> None:
        from cloudet.objects.use_switch import set_use

        try:
            said = set_use(self.win.project_root, ("overlap", *pair), True)
        except (OSError, ValueError) as err:
            raise UserError(f"not changed: {err}") from err
        self._changed(said + " — Pre-check runs again")

    def _changed(self, msg: str) -> None:
        self.win.refresh_from_disk()
        self.win.table.fill()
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

    def look(self, pair) -> None:
        """Where the overlap's ICP looks (off the UI thread): its points and their faces (R3)."""
        from cloudet.app2.overlap_review import look_at_overlap

        rec = None if self.edges is None else self.edges.records.get(tuple(pair))
        if rec is None or rec.result is None:
            return
        root, params, scans, cache = Path(self.win.project_root), self.win.settings.registration, self.win.scans, \
            self.win.face_cache

        def done(lk):
            if self.current_pair() != tuple(pair):
                return  # another row chosen meanwhile
            self.show_look(lk)

        self.win.status(f"finding the points the ICP of {pair[0]} → {pair[1]} used …")
        self.win.start_job("look", lambda _c: look_at_overlap(root, params, scans, rec, cache), done)

    def show_look(self, lk) -> None:
        from cloudet.app2.overlap_review import FACE_COLOURS, UNFACED

        import numpy as np

        self.look_result = lk
        T = self.win.transforms
        f = lk.found
        clouds, labels = [], []
        if lk.target in T and len(f.points):
            M = T[lk.target]
            P = f.points @ M[:3, :3].T + M[:3, 3]
            for k in range(-1, len(f.faces)):
                sel = f.labels == k
                if sel.any():
                    clouds.append((P[sel], FACE_COLOURS[k % len(FACE_COLOURS)] if k >= 0 else UNFACED,
                                   4 if k >= 0 else 2))
            for k, face in enumerate(f.faces[:len(FACE_COLOURS)]):
                c = M[:3, :3] @ np.asarray(face.centroid) + M[:3, 3]
                labels.append((c, FACE_COLOURS[k], f"face {'ABCDEF'[k]} · {face.n_points / max(f.n_overlap, 1):.0%}"))
        r = self.row((lk.source, lk.target))
        self.win.view3d.show_focus({"scans": [lk.source, lk.target], "points": labels, "lines": [],
                                    "clouds": clouds, "scan_opacity": 0.15, "fit": "points" if labels else None,
                                    "label": f"{lk.source} + {lk.target} (faint) · the points the ICP used, coloured "
                                             f"by face · overlap {r.label() if r else ''}"})
        parts = list(getattr(self, "card_parts", []))
        n = f.n_overlap
        faced = int((f.labels >= 0).sum()) if len(f.labels) else 0
        parts.insert(2, f"ICP's points: {n:,} (of {f.n_correspondences:,} correspondences) · on faces {faced / max(n, 1):.0%}"
                     + (f" · {lk.why}" if lk.why else ""))
        buttons = list(getattr(self, "card_buttons", []))
        for k, face in enumerate(f.faces[:3]):
            buttons.append((f"Review face {'ABC'[k]}", lambda k=k: self.review_face(k, "joint"),
                            f"face {'ABC'[k]} ({face.n_points:,} of the ICP's points): its Review below the 3D view"))
        self.win.set_card("<br>".join(parts), buttons)
        self.win.status(f"overlap {lk.source} → {lk.target}: {n:,} ICP points, {len(f.faces)} faces")

    def review_face(self, k: int, placement: str, look=None) -> None:
        """The current window's Review of face ``k`` of the overlap looked at, the scans placed by the joint
        solution or by this overlap alone (reads the clouds around the face: off the UI thread)."""
        from cloudet.app2.overlap_review import face_review

        lk = look if look is not None else getattr(self, "look_result", None)
        if lk is None or k >= len(lk.found.faces):
            raise UserError("choose an overlap first (its faces are found when it is chosen)")
        root, T = Path(self.win.project_root), dict(self.win.transforms)
        missing = [s for s in (lk.source, lk.target) if s not in T]
        if missing:
            raise UserError(f"{', '.join(missing)} not registered: Adjust (and use the solution in Measure) first")
        label = self.win.run_name()

        def done(res):
            if self.look_result is not lk or self.win.tabs.currentWidget() is not self.page:
                return  # another overlap or tab chosen meanwhile: not shown under it
            face, gaps, _info = res
            self.win.face_review.show_review(lk, k, placement, face, gaps, f"solution {label}")
            self.win.face_review.setVisible(True)
            self.win.status(f"face {'ABC'[k]} of {lk.source} ↔ {lk.target}: reviewed ({placement})")

        self.win.status(f"reviewing face {'ABC'[k]} ({placement}): reading the clouds around it …")
        self.win.start_job("review", lambda _c: face_review(root, lk, k, placement, T), done)
