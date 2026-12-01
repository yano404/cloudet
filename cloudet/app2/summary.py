"""The right-hand column (layout design R4, R5): Pre-check · Adjust · Check · Compare…, the settings of the next Adjust
right below them, then the summary from the top: ① the solution, ② the network, ③ FINDINGS, ④ the weights. Each
section says which solution (and which diagnostic) it is of. The texts are made by functions without Qt
(:func:`network_lines`, :func:`findings_lines`), the panel only shows them."""

from __future__ import annotations

from dataclasses import fields, replace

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

__all__ = ["SETTING_BOXES", "SummaryPanel", "findings_lines", "network_lines", "single_tests"]

# the settings row: (field, label) per group; the values are the project's settings (settings.json)
SETTING_BOXES = {
    "Use": (("use_cones", "cones"), ("use_stickers", "stickers"), ("use_edges", "ICP overlaps"),
            ("use_photogrammetry", "photogrammetry")),
    "Hold σ": (("hold_sticker_normal", "sticker normal"), ("hold_sticker_tangent", "in face"),
               ("hold_photogrammetry", "photogrammetry")),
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


def network_lines(doc: dict | None, pc=None) -> list[str]:
    """② the network: the global test of the solution and its weak scans (1σ), the overlaps' weak directions of
    the last Pre-check."""
    from scipy.stats import chi2

    from cloudet.registration.precheck import WEAK_UM

    if not doc:
        return ["no solution yet"]
    cls = doc.get("classes") or {}
    total = sum(float(c.get("chi2", 0.0)) for c in cls.values())
    red = sum(float(c.get("redundancy", 0.0)) for c in cls.values())
    lines = []
    if red > 0:
        vce = (doc.get("params") or {}).get("variance_components")
        lines.append(f"Global test: χ² / dof {total / red:.3f} ({total:.1f} / {red:.1f}), p {chi2.sf(total, red):.2g}"
                     + (" — weights estimated (VCE): ≈ 1 by construction" if vce else ""))
    weak = sorted(((s, d.get("translation_std_max_mm", 0.0) * 1e3) for s, d in (doc.get("scans") or {}).items()
                   if d.get("translation_std_max_mm", 0.0) * 1e3 > WEAK_UM), key=lambda x: -x[1])
    if weak:
        lines.append(f"Weak scans (1σ > {WEAK_UM:.0f} µm): " + ", ".join(f"{s.replace('scan_', '')}: {v:.0f}"
                                                                         for s, v in weak) + " µm")
    else:
        lines.append(f"Weak: none (every scan's 1σ ≤ {WEAK_UM:.0f} µm)")
    if pc is not None and pc.ok:
        held = [o for o in pc.overlaps if o.held() < 3]
        if held:
            lines.append("Weak directions (Pre-check): " + "; ".join(
                f"overlap {o.source.replace('scan_', '')}–{o.target.replace('scan_', '')}" for o in held[:4])
                + (f" … ({len(held)})" if len(held) > 4 else ""))
    return lines


def findings_lines(doc: dict | None, pc=None) -> list[str]:
    """③ FINDINGS: single observations (Baarda's test, weights kept), face / object disagreements (no computation
    in cloudet yet: the next stage), weak geometry."""
    from cloudet.registration.precheck import WEAK_UM

    if not doc:
        return ["no solution yet"]
    tests = single_tests(doc)
    strong = [t for t in tests if t[2] < 0.01]
    some = [t for t in tests if t[2] < 0.05]
    lines = [f"<b>Single observations</b> · Baarda p &lt; 0.01: {len(strong)} (p &lt; 0.05: {len(some)}) of "
             f"{len(tests)} tested"]
    lines += [f"&nbsp;&nbsp;{k} {what} · p {p:.2g}" for k, what, p in some[:8]]
    if len(some) > 8:
        lines.append(f"&nbsp;&nbsp;… {len(some) - 8} more (the table, sorted by p)")
    lines.append("<b>Face / object disagreements</b> (LLP vs photogrammetry, leave-out): the next stage — cloudet "
                 "has no such computation yet")
    n_weak = sum(1 for d in (doc.get("scans") or {}).values() if d.get("translation_std_max_mm", 0.0) * 1e3 > WEAK_UM)
    n_dir = sum(1 for o in pc.overlaps if o.held() < 3) if pc is not None and pc.ok else None
    lines.append(f"<b>Weak geometry</b>: {n_weak} scans" + (f", {n_dir} overlaps (Pre-check)" if n_dir is not None
                                                            else ""))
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
                          ("Compare…", "A trial against its parent")):
            b = QPushButton(text)
            b.setToolTip(tip)
            row.addWidget(b)
            self.buttons[text] = b
        lay.addLayout(row)
        self.buttons["Save as trial…"] = QPushButton("Save as trial…")
        self.buttons["Save as trial…"].setToolTip("Keep this adjustment as a run (a trial with its parent); Measure "
                                                  "is unchanged (Use in Measure… in the Runs tab)")
        lay.addWidget(self.buttons["Save as trial…"])
        lay.addWidget(self._build_settings())
        self.precheck_line = QLabel("")
        self.precheck_line.setWordWrap(True)
        self.precheck_line.setObjectName("muted")
        lay.addWidget(self.precheck_line)
        self.cards = {}
        for key in ("solution", "network", "findings", "weights"):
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
        note = QLabel("recorded in the run")
        note.setObjectName("muted")
        g.addWidget(note, r, 2)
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

    def params_of_boxes(self):
        params = self.win.settings.registration
        vals = {name: cb.isChecked() for name, cb in self.boxes.items()}
        vals["reference"] = self.frame.currentData() if self.frame.currentData() is not None else params.reference
        names = {f.name for f in fields(params)}
        return replace(params, **{k: v for k, v in vals.items() if k in names})

    def _changed(self, name: str) -> None:
        if self._filling:
            return
        self.win.set_registration_settings(self.params_of_boxes())

    # ------------------------------------------------------------------ the summary

    def fill(self) -> None:
        from cloudet.registration.edge_exclusions import load_edge_exclusions

        win = self.win
        if win.settings is not None and win.scans is not None:
            self.fill_settings()
        doc, label = win.shown_doc()
        try:
            n = len(load_edge_exclusions(win.project_root))
        except (OSError, ValueError):
            n = 0
        sol, w = summary_lines(doc, n)
        pc = win.precheck_result
        self.cards["solution"].setText(f"<b>1 · SOLUTION</b> ({label})<br>" + "<br>".join(sol)
                                       + "<br><span style='color:#777'>Check = leave-one-out diagnosis (VCE again); "
                                         "saved with this solution's id, the solution unchanged</span>")
        self.cards["network"].setText(f"<b>2 · NETWORK</b> ({label})<br>" + "<br>".join(network_lines(doc, pc)))
        self.cards["findings"].setText(f"<b>3 · FINDINGS</b> ({label} · quick test, weights kept)<br>"
                                       + "<br>".join(findings_lines(doc, pc)))
        self.cards["weights"].setText(f"<b>4 · WEIGHTS</b> (detail, {label})<br>weight scale per type (= 1 / variance "
                                      "factor)<br>" + (" · ".join(w) if w else "—"))
        self.precheck_line.setText("" if pc is None else pc.summary())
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
        self.buttons["Compare…"].setEnabled(not busy and win.can_compare())
        self.buttons["Save as trial…"].setVisible(win.pending is not None)
        self.buttons["Save as trial…"].setEnabled(not busy)
