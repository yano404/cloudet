"""Registration controls, the displayed solution's network, and observations that warrant a closer look."""

from __future__ import annotations

from functools import partial
from html import escape
from math import floor
from typing import NamedTuple

from scipy.stats import chi2
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHeaderView,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from cloudet.gui.common.action_row import ActionRow
from cloudet.gui.common.appearance import CAUTION_COLOUR, muted_text
from cloudet.gui.register.cone_shifts import ConeShiftCard
from cloudet.gui.register.overlap_connections import OverlapConnections
from cloudet.gui.register.observations import summary_lines
from cloudet.gui.common.cards import InformationCard
from cloudet.gui.common.commands import CommandButton, command
from cloudet.gui.common.notices import Notice
from cloudet.gui.common.status_marks import probability_mark
from cloudet.gui.common.record_items import RecordCell, RecordRow, numbered_records, report_table

__all__ = ["SETTING_BOXES", "SummaryPanel", "single_tests"]

# the settings row: (field, label) per group; the values are the project's settings (settings.json)
SETTING_BOXES = {
    "Use": (("use_cones", "cones"), ("use_stickers", "stickers"), ("use_edges", "ICP overlaps"),
            ("use_photogrammetry", "photogrammetry")),
    "Hold σ": (("hold_sticker_normal", "sticker normal"), ("hold_sticker_tangent", "in face"),
               ("hold_photogrammetry", "photogrammetry")),
    "Cones": (("cone_position_shifts", "allow a shift per device position"),),
}
_HOLD_TIPS = {
    "hold_sticker_normal": "Keep the sticker uncertainty fixed perpendicular to its fitted face.",
    "hold_sticker_tangent": "Keep the sticker uncertainty fixed within its fitted face.",
    "hold_photogrammetry": "Keep the photogrammetry point uncertainties fixed.",
}


class _ObservationTest(NamedTuple):
    kind: str
    what: str
    p: float
    key: tuple
    approximate: bool


def single_tests(doc: dict) -> list[_ObservationTest]:
    """List observation tests in probability order, with their approximation flag."""
    rows = []
    for observation in doc.get("observations", []):
        test = observation.get("test")
        if test and "p" in test:
            kind = "sticker" if observation.get("kind") == "sticker" else "cone"
            key = (kind, observation["scan"], observation["marker"])
            if observation.get("reading_id"):
                key = (*key, observation["reading_id"])
            label = f"{observation['marker']} in {observation['scan']}"
            rows.append(_ObservationTest(kind, label, test["p"], key, test.get("exact") is False))
    for point in (doc.get("photogrammetry") or {}).get("points", []):
        test = point.get("test")
        if test and "p" in test:
            name = point["name"]
            rows.append(_ObservationTest("photogrammetry", name, test["p"], ("photo", name), test.get("exact") is False))
    for overlap in doc.get("edges", []):
        test = overlap.get("test") if overlap.get("used") else None
        if test and "p" in test:
            label = f"{overlap['source']}–{overlap['target']}".replace("scan_", "")
            key = ("overlap", overlap["source"], overlap["target"])
            rows.append(_ObservationTest("ICP overlap", label, test["p"], key, test.get("exact") is False))
    return sorted(rows, key=lambda row: row.p)


def _fit_test_totals(document: dict) -> tuple[float, float]:
    classes = (document.get("classes") or {}).values()
    return (
        sum(float(statistics.get("chi2", 0.0)) for statistics in classes),
        sum(float(statistics.get("redundancy", 0.0)) for statistics in classes),
    )


def _overall_fit(doc: dict | None, *, scans=None) -> tuple[str, list[tuple[str, float]]]:
    """Global test and the three largest centre uncertainties, grouped by position."""
    if not doc:
        return "", []
    total, redundancy = _fit_test_totals(doc)
    test = f"χ²/dof {total / redundancy:.3f}, p {chi2.sf(total, redundancy):.2g}" if redundancy > 0 else ""
    positions = doc.get("device_positions") or {}
    estimates = (
        (scan_id, sigma * 1e3)
        for scan_id, diagnostics in (doc.get("scans") or {}).items()
        if not diagnostics.get("fixed") and (sigma := diagnostics.get("translation_std_max_mm")) is not None
    )
    ordered = sorted(estimates, key=lambda estimate: -estimate[1])
    top = {}
    for scan, sigma in ordered:
        key = positions.get(scan, scan)
        top.setdefault(key, sigma)
    return test, [
        (scans.position_name(position) if scans is not None else position, uncertainty)
        for position, uncertainty in list(top.items())[:3]
    ]


def _overall_fit_tip(doc: dict | None) -> str:
    """On hovering: the χ² and its dof, whether the weights are estimated."""
    if not doc:
        return ""
    total, redundancy = _fit_test_totals(doc)
    vce = (doc.get("params") or {}).get("variance_components")
    return (f"χ² {total:.1f} / dof {redundancy:.1f}" + (" · weights estimated (VCE): ≈ 1 by construction" if vce else "")
            + "\nLargest 1σ standard uncertainty for translation at the scan's centre.")


class SummaryPanel:
    def __init__(self, window, precheck):
        self.window = window
        self.precheck = precheck
        self.widget = QScrollArea()
        self.widget.setWidgetResizable(True)
        body = QWidget()
        self.widget.setWidget(body)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(4, 0, 4, 0)
        self.commands = self._registration_commands()
        names = ("Pre-check", "Adjust", "Check")
        row = ActionRow(self.commands[name] for name in names)
        self.buttons = dict(zip(names, row.buttons))
        self.buttons["Save solution…"] = CommandButton(self.commands["Save solution…"])
        self.actions = QWidget()
        controls = QVBoxLayout(self.actions)
        controls.setContentsMargins(4, 0, 4, 0)
        controls.addLayout(row)
        lay.addWidget(self.buttons["Save solution…"])
        lay.addWidget(self._build_settings())
        self.precheck_line = Notice(role="problem")
        self.precheck_line.hide()
        lay.addWidget(self.precheck_line)
        self.connections = OverlapConnections()
        lay.addWidget(self.connections)
        self.solution = QLabel("")
        self.solution.setWordWrap(True)
        lay.addWidget(self.solution)
        self.convergence = Notice("Converged: NO", role="problem")
        lay.addWidget(self.convergence)
        fit = QLabel(objectName="card", wordWrap=True, textFormat=Qt.RichText,
                     textInteractionFlags=Qt.TextSelectableByMouse)
        lay.addWidget(fit)
        self.findings_card = InformationCard(margins=(6, 6, 6, 6))
        findings_layout = self.findings_card.layout()
        heading = QLabel(wordWrap=True, textFormat=Qt.RichText, textInteractionFlags=Qt.TextSelectableByMouse)
        findings_layout.addWidget(heading)
        self.cards = {"overall_fit": fit, "findings": heading}
        self.findings = report_table(("type", "what", "p"))
        self.findings.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.findings.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        header = self.findings.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setResizeContentsPrecision(-1)
        self.findings.clicked.connect(lambda index: window.guard(lambda: self._go_to_finding(index)))
        findings_layout.addWidget(self.findings, 1)
        lay.addWidget(self.findings_card)
        self.cone_shifts = ConeShiftCard()
        lay.addWidget(self.cone_shifts)
        lay.addStretch()
        self._layout = lay

    def set_blocker(self, reason=""):
        """Show why Adjust is unavailable for the current inputs."""
        if not self.window.project_state.view.scans:
            self.precheck_line.set_notice("No scans yet.", role="muted")
        else:
            self.precheck_line.set_notice(f"Adjust stopped: {reason}" if reason else "", role="problem")

    def _build_settings(self) -> QWidget:
        settings = QWidget()
        settings.setObjectName("settings")
        grid = QGridLayout(settings)
        grid.setContentsMargins(0, 4, 0, 4)
        grid.setHorizontalSpacing(4)
        grid.addWidget(QLabel("<b>SETTINGS OF THE NEXT ADJUST</b>"), 0, 0, 1, 3)
        self.boxes: dict[str, QCheckBox] = {}
        row = 1
        for group, items in SETTING_BOXES.items():
            caption = QLabel(group)
            if group == "Hold σ":
                caption.setToolTip("Keep selected uncertainties fixed while estimating the other observation weights.")
            grid.addWidget(caption, row, 0, Qt.AlignTop)
            inner = QWidget()
            group_layout = QGridLayout(inner)
            group_layout.setContentsMargins(0, 0, 0, 0)
            group_layout.setHorizontalSpacing(4)
            for i, (name, label) in enumerate(items):
                checkbox = QCheckBox(label)
                if name == "cone_position_shifts":
                    checkbox.setAccessibleName(f"{group}: {label}")
                    caption.setBuddy(checkbox)
                checkbox.toggled.connect(lambda _on, field=name: self.window.guard(lambda: self._changed(field)))
                if name == "use_photogrammetry":
                    group_layout.addWidget(checkbox, 2, 0, 1, 2)
                else:
                    group_layout.addWidget(checkbox, i // 2, i % 2)
                self.boxes[name] = checkbox
            grid.addWidget(inner, row, 1, 1, 2)
            row += 1
        grid.addWidget(QLabel("Frame"), row, 0)
        self.frame = QComboBox()
        self.frame.currentIndexChanged.connect(lambda _i: self.window.guard(lambda: self._changed("reference")))
        grid.addWidget(self.frame, row, 1, 1, 2)
        self.frame.setToolTip("The frame of the next Adjust (recorded in the solution)")
        self._filling = False
        return settings

    # ------------------------------------------------------------------ settings

    def fill_settings(self) -> None:
        """The boxes from the project's settings as they are now (either window may have changed them)."""
        params = self.window.project_state.view.settings.registration
        self._filling = True
        try:
            for name, checkbox in self.boxes.items():
                checkbox.setChecked(bool(getattr(params, name)))
            for name, tip in _HOLD_TIPS.items():
                self.boxes[name].setEnabled(bool(params.variance_components))
                self.boxes[name].setToolTip(tip if params.variance_components else f"{tip} Weight estimation is off.")
            self.frame.clear()
            scans = self.window.project_state.view.scans
            fixed = next((scan.id for scan in scans.enabled() if scan.fixed), None) if scans else None
            self.frame.addItem("photogrammetry", "photogrammetry")
            self.frame.addItem(f"scan ({fixed or 'none fixed'})", "")
            for scan in scans.enabled() if scans else ():
                if scan.id != fixed:
                    self.frame.addItem(f"scan {scan.id}", scan.id)
            matching_frame = self.frame.findData(params.reference)
            self.frame.setCurrentIndex(matching_frame if matching_frame >= 0 else 1)
        finally:
            self._filling = False

    def row_values(self) -> dict:
        """What the row says now: {field: value} of its boxes and its frame."""
        values = {name: checkbox.isChecked() for name, checkbox in self.boxes.items()}
        if self.frame.currentData() is not None:
            values["reference"] = self.frame.currentData()
        return values

    def _changed(self, name: str) -> None:
        if self._filling:
            return
        value = self.row_values().get(name)
        if value is not None:
            self.window.files.set_registration_settings({name: value})  # only the field changed

    # ------------------------------------------------------------------ the summary

    def fill(self) -> None:
        """Present the current settings and diagnostics of the displayed solution."""
        window = self.window
        if window.project_state.view.settings is not None and window.project_state.view.scans is not None:
            self.fill_settings()
        displayed = window.files.read_displayed_solution()
        doc = displayed.document
        self.connections.set_solution(doc)
        solution_notes, weight_scales = summary_lines(doc)
        name = displayed.label.removeprefix("solution ") if doc else "—"
        pending = window.project_state.view.pending
        settings_changed = pending is not None and pending.result.params != window.project_state.view.settings.registration
        message = ""
        if pending is not None and pending.inputs_changed:
            message = "Inputs changed since this Adjust"
        elif settings_changed:
            message = "Settings changed since this Adjust"
        notice = f' · <span style="color:{CAUTION_COLOUR}">{message}</span>' if message else ""
        self.solution.setText(f"Solution shown: <b>{escape(name)}</b>{notice}")
        self.solution.setToolTip("<br>".join(map(escape, solution_notes)))
        self.convergence.setVisible(bool(doc and doc.get("converged") is False))
        test, errors = _overall_fit(doc, scans=window.project_state.view.scans)
        fit = self.cards["overall_fit"]
        text = "<b>OVERALL FIT</b>" + (f"<br>{test}" if test else "")
        centre_problem = displayed.centre_problem
        if doc is not None and centre_problem is not None:
            detail = escape(str(centre_problem))
            text += (f'<br><span style="color:{CAUTION_COLOUR}">'
                     f'Centre uncertainty unavailable: {detail}</span>')
        if errors:
            rows = "".join(f'<tr><td>{escape(position)}</td><td align="right">{sigma:.0f}&nbsp;µm</td></tr>'
                           for position, sigma in errors)
            text += f'<br>largest uncertainty<table width="100%" cellspacing="2">{rows}</table>'
        fit.setText(text)
        fit.setToolTip(_overall_fit_tip(doc) + ("\nWeight scales: " + " · ".join(weight_scales) if weight_scales else ""))
        fit.setVisible(doc is not None)
        self.cone_shifts.fill(doc or {}, window.project_state.view.settings.rules)
        self._fill_findings(doc, window.project_state.view.settings.rules)
        self.sync_buttons()

    def _fill_findings(self, doc, rules):
        tests = single_tests(doc or {})
        rows = [row for row in tests if not row.approximate and row.p < rules.suspect_p]
        if tests:
            strong = sum(row.p < rules.strong_p for row in rows)
            text = f"{len(rows)} of {len(tests)} below p {rules.suspect_p:g} · {strong} below p {rules.strong_p:g}"
            expected = floor(len(tests) * rules.suspect_p + 0.5)
            chance = f"about {expected} expected by chance at p {rules.suspect_p:g}"
            colour = muted_text(self.cards["findings"].palette()).name()
            text += f'<br><span style="color:{colour}">{chance}</span>'
        else:
            text = "No test values in this solution (an Adjust makes them)."
        self.cards["findings"].setText(f"<b>OBSERVATIONS THAT DISAGREE</b><br>{text}")
        self.findings_card.setVisible(doc is not None)
        table = self.findings
        one_row = (table.horizontalHeader().sizeHint().height() + table.verticalHeader().defaultSectionSize()
                   + table.frameWidth() * 2)
        table.setMinimumHeight(85 if self.cone_shifts.isHidden() else one_row)
        self.findings.setVisible(bool(rows))
        self._layout.setStretchFactor(self.findings_card, int(bool(rows)))
        self._layout.setStretch(self._layout.count() - 1, int(not rows))
        records = []
        for identity, row in numbered_records(rows, lambda row: (row.kind, row.key)):
            label = {"ICP overlap": "ICP", "photogrammetry": "photo"}.get(row.kind, row.kind)
            mark = probability_mark(row.p, rules.test_level(row.p))
            cells = (RecordCell(label, label), RecordCell(row.what, row.what),
                     RecordCell(mark.text, f"p = {row.p:g}", sort_value=row.p,
                                colour=mark.colour, alignment=Qt.AlignRight | Qt.AlignVCenter))
            records.append(RecordRow(identity, cells, row))
        self.findings.records.present_records(records)

    def _go_to_finding(self, index):
        finding = self.findings.record_at(index)
        if finding is None:
            return
        kind, key = finding.kind, finding.key
        window = self.window
        if kind == "ICP overlap":
            window.register_panes.select_overlap(key[1:])
            return
        window.register_panes.table.set_position(None)
        window.register_panes.table.set_kind(kind)
        window.dockset.raise_("observations")
        if window.register_panes.table.select_keys([key]) or kind != "cone" or len(key) > 3:
            return
        # Position cones can be fitted under the representative scan and stored under the position ID.
        scan = window.project_state.view.scans.get(key[1])
        if scan is not None and scan.position_key:
            keys = [row.key for row in window.register_panes.table.visible_observations if row.key[2] == key[2] and scan.position_key in row.position_ids]
            if len(keys) == 1:
                window.register_panes.table.select_keys(keys)

    def _registration_commands(self):
        window = self.window
        definitions = (
            ("Pre-check", self.precheck, "Does the next Adjust's network hold together, is every unknown determined? "
                                         "(runs again by itself when a setting or an overlap changes)"),
            ("Adjust", window.registration.adjust, "The joint adjustment with the settings below (the current computation)"),
            ("Check", window.registration.check, "Use fixed-weight tests to find observations to recalculate with new weights."),
            ("Save solution…", window.files.save_solution, "Keep this adjustment as a solution (only its name is asked); Measure "
                                                          "is unchanged (the Measure column of the Solutions tab switches it)"),
        )
        return {text: command(window, text, partial(window.guard, run), tip=tip)
                for text, run, tip in definitions}

    def sync_buttons(self) -> None:
        """Reflect the availability of each Adjust command on its action."""
        window = self.window
        busy = window.registration.busy()
        writable = not window.files.read_only
        for checkbox in self.boxes.values():
            checkbox.setEnabled(writable)
        pc = window.register_panes.precheck.result
        available = bool(window.project_state.view.scans) and not busy
        self.commands["Pre-check"].setEnabled(available)
        ok = pc is not None and pc.ok and not window.register_panes.precheck.stale()
        self.commands["Adjust"].setEnabled(writable and available and ok)
        self.commands["Adjust"].setToolTip("" if ok else ("Pre-check first" if pc is None or window.register_panes.precheck.stale() else
                                                          f"stopped by the Pre-check: {pc.reason}"))
        can_check = writable and available and window.registration.check_target() is not None
        self.commands["Check"].setEnabled(can_check)
        self.commands["Check"].setToolTip("Save the solution first" if window.project_state.view.pending is not None else "")
        pending = window.project_state.view.pending is not None
        self.buttons["Save solution…"].setVisible(pending)
        self.commands["Save solution…"].setEnabled(pending and writable and not busy)
