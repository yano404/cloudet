"""The right-hand column (layout design R4, R5): Pre-check · Adjust · Check · Compare solutions…, the settings of the next Adjust
right below them, then the summary from the top: ① the solution, ② the network, ③ FINDINGS, ④ the weights. Each
section says which solution (and which diagnostic) it is of. The texts are made by functions without Qt
(:func:`network_lines`, :func:`findings_lines`), the panel only shows them."""

from __future__ import annotations

from html import escape

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from cloudet.app2.panels import summary_lines
from cloudet.app2.cone_shifts import cone_shift_summary

__all__ = ["SETTING_BOXES", "SummaryPanel", "findings_lines", "network_lines", "single_tests"]

# the settings row: (field, label) per group; the values are the project's settings (settings.json)
SETTING_BOXES = {
    "Use": (("use_cones", "cones"), ("use_stickers", "stickers"), ("use_edges", "ICP overlaps"),
            ("use_photogrammetry", "photogrammetry")),
    "Hold σ": (("hold_sticker_normal", "sticker normal"), ("hold_sticker_tangent", "in face"),
               ("hold_photogrammetry", "photogrammetry")),
    "Cones": (("cone_position_shifts", "Cones: allow a shift per device position"),),
}


def single_tests(doc: dict) -> list[tuple[str, str, float]]:
    """Every quick test of the adjustment ``doc``: (kind, what, p), smallest p first."""
    out = []
    for o in doc.get("observations", []):
        t = o.get("test")
        if t:
            out.append(("sticker" if o.get("kind") == "sticker" else "cone", f"{o['marker']} in {o['scan']}", t["p"]))
    for p in (doc.get("photogrammetry") or {}).get("points", []):
        t = p.get("test")
        if t:
            out.append(("photogrammetry", p["name"], t["p"]))
    for e in doc.get("edges", []):
        t = e.get("test") if e.get("used") else None
        if t:
            out.append(("ICP overlap", f"{e['source']}–{e['target']}".replace("scan_", ""), t["p"]))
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


def findings_lines(doc: dict | None, pc=None, *, rules=None) -> list[str]:
    """③ FINDINGS: single observations (Baarda's test, weights kept), face / object disagreements (no computation
    in cloudet yet: the next stage). The geometry is in ② and the Pre-check (1σ, largest first), not counted."""
    if not doc:
        return ["no solution yet"]
    from cloudet.project.rules import RuleValues

    rules = rules or RuleValues()
    tests = single_tests(doc)
    strong = [t for t in tests if t[2] < rules.strong_p]
    suspect = [t for t in tests if t[2] < rules.suspect_p]
    lines = [f"p &lt; {rules.strong_p:g}: {len(strong)} · p &lt; {rules.suspect_p:g}: {len(suspect)} of "
             f"{len(tests)} (Observations)"]
    lines += [f"&nbsp;&nbsp;{k} {what} · p {p:.2g}" for k, what, p in suspect[:2]]
    return lines


class SummaryPanel:
    def __init__(self, win):
        self.win = win
        self.widget = QScrollArea()
        self.widget.setWidgetResizable(True)
        body = QWidget()
        self.widget.setWidget(body)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(4, 0, 4, 0)
        lay.addWidget(QLabel("<b>REGISTRATION</b>"))
        row = QHBoxLayout()
        self.buttons = {}
        for text, tip in (("Pre-check", "Does the next Adjust's network hold together, is every unknown determined? "
                                        "(runs again by itself when a setting or an overlap changes)"),
                          ("Adjust", "The joint adjustment with the settings below (the current computation)"),
                          ("Check", "Each observation left out, adjusted again (VCE again): the exact test; the "
                                    "solution unchanged, saved with its id"),
                          ("Compare solutions…", "Two solutions chosen in the Solutions tab (one: against the one "
                                                 "Measure uses)")):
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
        self.precheck_line.setWordWrap(True)
        self.precheck_line.setObjectName("muted")
        lay.addWidget(self.precheck_line)
        self.cards = {}
        for key in ("solution", "network", "findings", "weights", "cone_shifts"):
            c = QLabel("")
            c.setObjectName("card")
            c.setWordWrap(True)
            c.setTextFormat(Qt.RichText)
            c.setTextInteractionFlags(Qt.TextSelectableByMouse)
            lay.addWidget(c)
            self.cards[key] = c
        self.solution, self.weights = self.cards["solution"], self.cards["weights"]
        lay.addStretch()

    def _build_settings(self) -> QWidget:
        w = QWidget()
        w.setObjectName("settings")
        g = QGridLayout(w)
        g.setContentsMargins(6, 4, 6, 4)
        g.addWidget(QLabel("<b>SETTINGS OF THE NEXT ADJUST</b>"), 0, 0, 1, 3)
        self.boxes: dict[str, QCheckBox] = {}
        r = 1
        for group, items in SETTING_BOXES.items():
            g.addWidget(QLabel(group), r, 0, Qt.AlignTop)
            inner = QWidget()
            il = QGridLayout(inner)
            il.setContentsMargins(0, 0, 0, 0)
            for i, (name, label) in enumerate(items):
                cb = QCheckBox(label)
                cb.toggled.connect(lambda _on, n=name: self.win.guard(lambda: self._changed(n)))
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
        pc = win.precheck_result
        sol_lines, sol_tip = sol
        self.cards["solution"].setText(f"<b>1 · SOLUTION</b> · {label}<br>" + "<br>".join(sol_lines))
        self.cards["solution"].setToolTip(sol_tip + "\nCheck: each observation left out, adjusted again (VCE again); "
                                          "saved with this solution's id, the solution unchanged")
        net, net_tip = network_lines(doc, pc, scans=win.scans), network_tip(doc)
        self.cards["network"].setText(f"<b>2 · NETWORK</b> · {label}<br>" + "<br>".join(net))
        self.cards["network"].setToolTip(net_tip)
        self.cards["findings"].setText(f"<b>3 · FINDINGS</b> · {label}<br>" + "<br>".join(findings_lines(doc, pc, rules=win.settings.rules)))
        listed = [f"{k} {what} · p {p:.2g}" for k, what, p in (single_tests(doc) if doc else []) if p < win.settings.rules.suspect_p]
        self.cards["findings"].setToolTip(
            (f"p < {win.settings.rules.suspect_p:g}:\n" + "\n".join(listed) + "\n\n" if listed else "")
            + "Quick test (Baarda), weights kept; each one in the Observations table, sorted by p. Face / object "
              "disagreements (LLP vs photogrammetry): the next stage — cloudet has no such computation yet")
        self.cards["weights"].setText(f"<b>4 · WEIGHTS</b> · {label}<br>" + (" · ".join(w) if w else "—"))
        self.cards["weights"].setToolTip("The weight scale per type (= 1 / variance factor; the covariance used is "
                                         "the given one ÷ the scale)")
        rows, tip = cone_shift_summary(doc)
        shift_card = self.cards["cone_shifts"]
        shift_card.setVisible(bool(rows))
        shift_card.setText("<br>".join(map(escape, rows)))
        shift_card.setToolTip(tip)
        eligible = pc.cone_shift_positions if pc is not None else ()
        precheck_text = "" if pc is None else pc.summary()
        if pc is not None and pc.ok and win.settings.registration.cone_position_shifts:
            precheck_text += " · cones may shift at: " + (", ".join(eligible) or "no eligible device position")
        self.precheck_line.setText(precheck_text)
        self.sync_buttons()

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
        self.buttons["Compare solutions…"].setEnabled(not busy and win.can_compare())
        self.buttons["Save solution…"].setVisible(win.pending is not None)
        self.buttons["Save solution…"].setEnabled(not busy)
