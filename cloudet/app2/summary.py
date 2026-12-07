"""Registration controls, the displayed solution's network, and observations that warrant a closer look."""

from __future__ import annotations

from html import escape

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cloudet.app2.panels import test_colour, summary_lines
from cloudet.app2.cone_shifts import cone_shift_summary

__all__ = ["SETTING_BOXES", "SummaryPanel", "network_lines", "single_tests"]

# the settings row: (field, label) per group; the values are the project's settings (settings.json)
SETTING_BOXES = {
    "Use": (("use_cones", "cones"), ("use_stickers", "stickers"), ("use_edges", "ICP overlaps"),
            ("use_photogrammetry", "photogrammetry")),
    "Hold σ": (("hold_sticker_normal", "sticker normal"), ("hold_sticker_tangent", "in face"),
               ("hold_photogrammetry", "photogrammetry")),
    "Cones": (("cone_position_shifts", "allow a shift per device position"),),
}


def single_tests(doc: dict) -> list[tuple[str, str, float, tuple]]:
    """Every quick test of the adjustment ``doc``: (kind, what, p), smallest p first."""
    out = []
    for o in doc.get("observations", []):
        t = o.get("test")
        if t:
            kind = "sticker" if o.get("kind") == "sticker" else "cone"
            out.append((kind, f"{o['marker']} in {o['scan']}", t["p"], (kind, o["scan"], o["marker"])))
    for p in (doc.get("photogrammetry") or {}).get("points", []):
        t = p.get("test")
        if t:
            out.append(("photogrammetry", p["name"], t["p"], ("photo", p["name"])))
    for e in doc.get("edges", []):
        t = e.get("test") if e.get("used") else None
        if t:
            out.append(("ICP overlap", f"{e['source']}–{e['target']}".replace("scan_", ""), t["p"],
                        ("overlap", e["source"], e["target"])))
    return sorted(out, key=lambda r: r[2])


def network_lines(doc: dict | None, pc=None, *, scans=None) -> list[str]:
    """② the network: the global test of the solution and its three largest 1σ (scan centres; no mark of "weak":
    the goal is judged on the measured quantities in Measure)."""
    from scipy.stats import chi2

    if not doc:
        return ["no solution yet"]
    cls = doc.get("classes") or {}
    total = sum(float(c.get("chi2", 0.0)) for c in cls.values())
    red = sum(float(c.get("redundancy", 0.0)) for c in cls.values())
    lines = []
    if red > 0:
        lines.append(f"global test: χ²/dof {total / red:.3f}, p {chi2.sf(total, red):.2g}")
    positions = doc.get("device_positions") or {}
    ordered = sorted(((s, d.get("translation_std_max_mm", 0.0) * 1e3) for s, d in (doc.get("scans") or {}).items()
                      if not d.get("fixed")), key=lambda x: -x[1])
    top = {}
    for scan, sigma in ordered:
        key = positions.get(scan, scan)
        top.setdefault(key, sigma)
    if top:
        lines.append("largest 1σ: " + " · ".join(f"{escape((scans.position_name(s) if scans is not None else s).removeprefix('scan_'))} {v:.0f}"
                                                  for s, v in list(top.items())[:3]) + " µm")
    return lines


def network_tip(doc: dict | None) -> str:
    """② on hovering: the χ² and its dof, whether the weights are estimated."""
    if not doc:
        return ""
    cls = doc.get("classes") or {}
    total = sum(float(c.get("chi2", 0.0)) for c in cls.values())
    red = sum(float(c.get("redundancy", 0.0)) for c in cls.values())
    vce = (doc.get("params") or {}).get("variance_components")
    return (f"χ² {total:.1f} / dof {red:.1f}" + (" · weights estimated (VCE): ≈ 1 by construction" if vce else "")
            + "\nlargest 1σ: translation at the scan's centre")


class SummaryPanel:
    def __init__(self, win):
        self.win = win
        self.widget = QScrollArea()
        self.widget.setWidgetResizable(True)
        body = QWidget()
        self.widget.setWidget(body)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(4, 0, 4, 0)
        row = QHBoxLayout()
        self.buttons = {}
        for text, tip in (("Pre-check", "Does the next Adjust's network hold together, is every unknown determined? "
                                        "(runs again by itself when a setting or an overlap changes)"),
                          ("Adjust", "The joint adjustment with the settings below (the current computation)"),
                          ("Check", "Each observation left out, adjusted again (VCE again): the exact test; the "
                                    "solution unchanged, saved with its id")):
            b = QPushButton(text)
            b.setToolTip(tip)
            row.addWidget(b)
            self.buttons[text] = b
        lay.addLayout(row)
        self.buttons["Save solution…"] = QPushButton("Save solution…")
        self.buttons["Save solution…"].setToolTip("Keep this adjustment as a solution (only its name is asked); Measure "
                                                  "is unchanged (the Measure column of the Solutions tab switches it)")
        lay.addWidget(self.buttons["Save solution…"])
        lay.addWidget(self._build_settings())
        self.precheck_line = QLabel("")
        self.precheck_line.setTextFormat(Qt.PlainText)
        self.precheck_line.setWordWrap(True)
        self.precheck_line.setStyleSheet("color: #b00020")
        self.precheck_line.hide()
        lay.addWidget(self.precheck_line)
        self.solution = QLabel("")
        self.solution.setWordWrap(True)
        lay.addWidget(self.solution)
        self.convergence = QLabel("Converged: NO")
        self.convergence.setStyleSheet("color: #b00020")
        lay.addWidget(self.convergence)
        self.cards = {}
        for key in ("network", "findings", "cone_shifts"):
            c = QLabel("")
            c.setObjectName("card")
            c.setWordWrap(True)
            c.setTextFormat(Qt.RichText)
            c.setTextInteractionFlags(Qt.TextSelectableByMouse)
            lay.addWidget(c)
            self.cards[key] = c
            if key == "findings":
                self.findings = QTableWidget(0, 3)
                self.findings.setHorizontalHeaderLabels(["type", "what", "p"])
                self.findings.verticalHeader().hide()
                self.findings.setSelectionMode(QAbstractItemView.SingleSelection)
                self.findings.setSelectionBehavior(QAbstractItemView.SelectRows)
                self.findings.setEditTriggers(QAbstractItemView.NoEditTriggers)
                self.findings.setMinimumHeight(85)
                self.findings.setMaximumHeight(165)
                from PySide6.QtWidgets import QHeaderView

                self.findings.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
                self.findings.setColumnWidth(0, 95)
                self.findings.setColumnWidth(2, 63)
                self.findings.itemClicked.connect(lambda item: win.guard(lambda: self._go_to_finding(item)))
                lay.addWidget(self.findings)
        lay.addStretch()

    def set_blocker(self, reason=""):
        self.precheck_line.setText(f"Adjust stopped: {reason}" if reason else "")
        self.precheck_line.setVisible(bool(reason))

    def _build_settings(self) -> QWidget:
        w = QWidget()
        w.setObjectName("settings")
        g = QGridLayout(w)
        g.setContentsMargins(4, 4, 4, 4)
        g.setHorizontalSpacing(4)
        g.addWidget(QLabel("<b>SETTINGS OF THE NEXT ADJUST</b>"), 0, 0, 1, 3)
        self.boxes: dict[str, QCheckBox] = {}
        r = 1
        for group, items in SETTING_BOXES.items():
            caption = QLabel(group)
            g.addWidget(caption, r, 0, Qt.AlignTop)
            inner = QWidget()
            il = QGridLayout(inner)
            il.setContentsMargins(0, 0, 0, 0)
            il.setHorizontalSpacing(4)
            for i, (name, label) in enumerate(items):
                cb = QCheckBox(label)
                if name == "cone_position_shifts":
                    cb.setAccessibleName(f"{group}: {label}")
                    caption.setBuddy(cb)
                cb.toggled.connect(lambda _on, n=name: self.win.guard(lambda: self._changed(n)))
                if name == "use_photogrammetry":
                    il.addWidget(cb, 2, 0, 1, 2)
                else:
                    il.addWidget(cb, i // 2, i % 2)
                self.boxes[name] = cb
            g.addWidget(inner, r, 1, 1, 2)
            r += 1
        g.addWidget(QLabel("Frame"), r, 0)
        self.frame = QComboBox()
        self.frame.currentIndexChanged.connect(lambda _i: self.win.guard(lambda: self._changed("reference")))
        g.addWidget(self.frame, r, 1)
        self.frame.setToolTip("The frame of the next Adjust (recorded in the solution)")
        self._filling = False
        return w

    # ------------------------------------------------------------------ settings

    def fill_settings(self) -> None:
        """The boxes from the project's settings as they are now (either window may have changed them)."""
        params = self.win.settings.registration
        self._filling = True
        try:
            for name, cb in self.boxes.items():
                cb.setChecked(bool(getattr(params, name)))
            for name in ("hold_sticker_normal", "hold_sticker_tangent", "hold_photogrammetry"):
                self.boxes[name].setEnabled(bool(params.variance_components))
                self.boxes[name].setToolTip("" if params.variance_components else
                                            "holding a σ means something only when the weights are estimated (VCE)")
            self.frame.clear()
            fixed = next((s.id for s in self.win.scans.enabled() if s.fixed), None) if self.win.scans else None
            self.frame.addItem("photogrammetry", "photogrammetry")
            self.frame.addItem(f"scan ({fixed or 'none fixed'})", "")
            for s in self.win.scans.enabled() if self.win.scans else ():
                if s.id != fixed:
                    self.frame.addItem(f"scan {s.id}", s.id)
            i = self.frame.findData(params.reference)
            self.frame.setCurrentIndex(i if i >= 0 else 1)
        finally:
            self._filling = False

    def row_values(self) -> dict:
        """What the row says now: {field: value} of its boxes and its frame."""
        vals = {name: cb.isChecked() for name, cb in self.boxes.items()}
        if self.frame.currentData() is not None:
            vals["reference"] = self.frame.currentData()
        return vals

    def _changed(self, name: str) -> None:
        if self._filling:
            return
        value = self.row_values().get(name)
        if value is not None:
            self.win.set_registration_settings({name: value})  # only the field changed

    # ------------------------------------------------------------------ the summary

    def fill(self) -> None:
        from cloudet.objects.solutions import load_solutions
        from cloudet.registration.edge_exclusions import load_edge_exclusions

        win = self.win
        if win.settings is not None and win.scans is not None:
            self.fill_settings()
        doc, label = win.shown_doc()
        try:
            n = len(load_edge_exclusions(win.project_root))
        except (OSError, ValueError):
            n = 0
        record = None
        if adjustment_id := (doc or {}).get("adjustment_id"):
            try:
                record = next((s for s in load_solutions(win.project_root)
                               if s.extra.get("adjustment_id") == adjustment_id), None)
            except (OSError, ValueError, KeyError):
                pass
        sol, w = summary_lines(doc, n, solution=record)
        sol_lines, sol_tip = sol
        name = label.removeprefix("solution ") if doc else "—"
        self.solution.setText(f"Solution shown: <b>{escape(name)}</b>")
        self.solution.setToolTip("<br>".join([*sol_lines, escape(sol_tip)]))
        self.convergence.setVisible(bool(doc and doc.get("converged") is False))
        net, net_tip = network_lines(doc, scans=win.scans), network_tip(doc)
        self.cards["network"].setText("<b>NETWORK</b><br>" + "<br>".join(net))
        self.cards["network"].setToolTip(net_tip + ("\nWeight scales: " + " · ".join(w) if w else ""))
        self.cards["network"].setVisible(doc is not None)
        self._fill_findings(doc, win.settings.rules)
        rows, tip = cone_shift_summary(doc)
        shift_card = self.cards["cone_shifts"]
        shift_card.setVisible(bool(rows))
        shift_card.setText("<br>".join(map(escape, rows)))
        shift_card.setToolTip(tip)
        self.sync_buttons()

    def _fill_findings(self, doc, rules):
        tests = single_tests(doc or {})
        rows = [row for row in tests if row[2] < rules.suspect_p]
        if rows:
            strong = sum(p < rules.strong_p for _, _, p, _ in rows)
            text = f"{len(rows)} of {len(tests)} observations below p {rules.suspect_p:g} · {strong} below {rules.strong_p:g}"
        else:
            text = f"No observation below p {rules.suspect_p:g}."
        self.cards["findings"].setText(f"<b>FINDINGS</b><br>{text}")
        self.cards["findings"].setVisible(doc is not None)
        self.findings.setRowCount(len(rows))
        self.findings.setVisible(bool(rows))
        for i, (kind, what, p, key) in enumerate(rows):
            for j, value in enumerate((kind, what, f"● {p:.2g}")):
                item = QTableWidgetItem(value)
                item.setData(Qt.UserRole, (kind, key))
                item.setToolTip(f"p = {p:g}" if j == 2 else value)
                if j == 2:
                    item.setForeground(QBrush(test_colour(rules.test_level(p))))
                self.findings.setItem(i, j, item)

    def _go_to_finding(self, item):
        kind, key = item.data(Qt.UserRole)
        win = self.win
        if kind == "ICP overlap":
            win.tabs.setCurrentWidget(win.scans_tab.page)
            win.scans_tab.select_overlap(key[1:])
            return
        win.table.set_position(None)
        win.table.set_kind(kind)
        win.dockset.raise_("observations")
        if win.table.select_keys([key]) or kind != "cone":
            return
        # Position cones can be fitted under the representative scan and stored under the position ID.
        scan = win.scans.get(key[1])
        if scan is not None and scan.position_key:
            keys = [row.key for row in win.table.rows if row.key[-1] == key[-1] and scan.position_key in row.position_ids]
            if keys:
                win.table.select_keys(keys[:1])

    def sync_buttons(self) -> None:
        win = self.win
        busy = win.busy()
        pc = win.precheck_result
        self.buttons["Pre-check"].setEnabled(not busy)
        ok = pc is not None and pc.ok and not win.precheck_stale()
        self.buttons["Adjust"].setEnabled(not busy and ok)
        self.buttons["Adjust"].setToolTip("" if ok else ("Pre-check first" if pc is None or win.precheck_stale() else
                                                          f"stopped by the Pre-check: {pc.reason}"))
        self.buttons["Check"].setEnabled(not busy and win.check_target() is not None)
        self.buttons["Save solution…"].setVisible(win.pending is not None)
        self.buttons["Save solution…"].setEnabled(not busy)
