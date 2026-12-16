"""List the faces that require attention during Measure."""

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QListView, QListWidget, QListWidgetItem, QPushButton, QStyle, QVBoxLayout, QWidget,
)

from cloudet.core.constants import MICROMETRES_PER_MILLIMETRE
from cloudet.core.text import counted
from cloudet.gui.common.action_menu import action_menu
from cloudet.gui.common.commands import CommandButton, command
from cloudet.gui.common.widgets import muted_label
from cloudet.gui.measure.finding_text import scan_difference
from cloudet.measure.inspection import IssueKind


class InspectionPanel(QWidget):
    """Keep the inspection findings and their commands close together."""

    def __init__(self, select, commands, build, face_card, retry):
        super().__init__()
        self.commands = commands
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(muted_label("to look at"))
        self.issues = QListWidget()
        self.issues.setWordWrap(True)
        self.issues.setTextElideMode(Qt.ElideNone)
        self.issues.setResizeMode(QListView.Adjust)
        self.issues.setContextMenuPolicy(Qt.CustomContextMenu)
        self.issues.customContextMenuRequested.connect(self._menu)
        self.issues.currentItemChanged.connect(lambda item, _: select(self.issue(item)))
        layout.addWidget(self.issues, 1)
        self.details = QLabel()
        self.details.setTextFormat(Qt.PlainText)
        self.details.setWordWrap(True)
        self.face_card = face_card
        layout.addWidget(face_card)
        layout.addWidget(self.details)
        actions = QHBoxLayout()
        self.finding_actions = {}
        self.buttons = {}
        self._available = {}
        for name in ("Looks right", "Open in Register"):
            action = command(self, name, lambda name=name: self._invoke_finding(name))
            self.finding_actions[name] = action
            button = CommandButton(action)
            actions.addWidget(button)
            self.buttons[name] = button
        actions.addStretch()
        layout.addLayout(actions)
        self.build = QPushButton("Go to Build")
        self.build.clicked.connect(build)
        layout.addWidget(self.build, 0, Qt.AlignLeft)
        self.retry = QPushButton("Try again")
        self.retry.clicked.connect(retry)
        layout.addWidget(self.retry, 0, Qt.AlignLeft)
        self.hide()

    def mount_face_card(self):
        """Place the shared card directly above the selected finding."""
        layout = self.layout()
        layout.insertWidget(layout.indexOf(self.details), self.face_card)

    def _menu(self, position):
        item = self.issues.itemAt(position)
        issue = self.issue(item)
        if issue is not None:
            self.issues.setCurrentItem(item)
            action_menu(self.issues, self.issues.viewport().mapToGlobal(position), self.menu_commands())

    @staticmethod
    def issue(item):
        """Return a finding, or None for the list summary."""
        return item.data(Qt.UserRole) if item is not None else None

    def show_issues(self, issues, face_name, *, selected_face, checked=None):
        """Rebuild the findings while retaining the selection on the same identity."""
        current = self.issue(self.issues.currentItem())
        previous = current.key if current is not None else None
        chosen, same_face = None, None
        with QSignalBlocker(self.issues):
            self.issues.clear()
            for issue in issues:
                row = QListWidgetItem(self.style().standardIcon(QStyle.SP_MessageBoxWarning),
                                      issue_label(issue, face_name))
                row.setData(Qt.UserRole, issue)
                self.issues.addItem(row)
                if same_face is None and issue.faces == (selected_face,):
                    same_face = row
                if previous == issue.key:
                    chosen = row
            if checked is not None:
                if not issues:
                    self._summary_row("nothing left")
                self._summary_row(f"all faces · {checked} ✓")
        if chosen is None and previous is not None:
            chosen = same_face
        self.issues.setCurrentItem(chosen)
        return self.issue(chosen)

    def _summary_row(self, label):
        item = QListWidgetItem(label, self.issues)
        item.setFlags(Qt.NoItemFlags)

    def select_issue(self, key, *, notify=False):
        """Select the issue for an adopted face or notify the page of a new issue."""
        rows = (self.issues.item(index) for index in range(self.issues.count()))
        matching = next((row for row in rows if (issue := self.issue(row)) is not None and issue.key == key), None)
        if notify:
            self.issues.setCurrentItem(matching)
        else:
            with QSignalBlocker(self.issues):
                self.issues.setCurrentItem(matching)
        if matching is not None:
            self.issues.scrollToItem(matching)

    def _invoke_finding(self, name):
        run = self._available.get(name)
        if run is not None:
            run()

    def menu_commands(self, *, include_part=True):
        """Use the finding's existing actions when it is opened from a context menu."""
        entries = self._update_finding_actions(include_part=include_part)
        return tuple(self.finding_actions.get(entry[0], entry) for entry in entries)

    def _update_finding_actions(self, *, include_part=True):
        entries = self.commands(include_part=include_part)
        self._available = {entry[0]: entry[1] for entry in entries}
        tips = {entry[0]: entry[2] for entry in entries if len(entry) > 2}
        for name, action in self.finding_actions.items():
            action.setEnabled(name in self._available)
            action.setToolTip(tips.get(name, ""))
        return entries

    def show_details(self, text, *, selected=False, done=False, failed=False):
        """Show measurements and the commands that apply to the current finding."""
        self.details.setText(text)
        self.details.setVisible(bool(text))
        self._update_finding_actions()
        for button in self.buttons.values():
            button.setVisible(selected)
        self.build.setVisible(done)
        self.retry.setVisible(failed)


def issue_label(issue, face_name):
    """Give the operator the affected object and the reason it needs inspection."""
    if issue.kind is IssueKind.REPEATED:
        return f"{scan_difference(f'{issue.scan} ·', 'the other scans')} on {len(issue.faces)} faces"
    finding = {
        IssueKind.SCAN: scan_difference(issue.scan, "the other scans"),
        IssueKind.PATCH: "part of the face is not flat",
        IssueKind.SPLIT: "the face has a step",
    }[issue.kind]
    return f"{face_name(issue.faces[0])} · {finding}"


def issue_detail(issue, face_name, *, individual=()):
    """Explain the findings in physical units."""
    if issue.kind is IssueKind.REPEATED:
        face_differences = {entry.faces[0]: entry.difference_mm * MICROMETRES_PER_MILLIMETRE
                            for entry in individual if entry.kind is IssueKind.SCAN and entry.scan == issue.scan}
        values = " · ".join(f"{face_name(face)} {face_differences[face]:+.0f} µm" for face in issue.faces
                            if face in face_differences)
        return "\n".join(filter(None, (issue_label(issue, face_name), values)))
    if issue.kind is IssueKind.SCAN:
        delta = issue.difference_mm * MICROMETRES_PER_MILLIMETRE
        return f"{scan_difference(issue.scan, 'the other scans')} by {delta:+.0f} µm (p {issue.p:.3g})."
    patch = issue.patch
    if issue.kind is IssueKind.SPLIT:
        opening = patch.opening
        if opening is None:
            return "The face has a step."
        return (f"The face has a step · {opening.offset_mm * MICROMETRES_PER_MILLIMETRE:+.0f} µm, "
                f"{opening.tilt_mrad:.2g} mrad.")
    height = patch.height_mm * MICROMETRES_PER_MILLIMETRE
    return f"Part of the face is not flat · {patch.fraction:.0%} of the face, {height:+.0f} µm from the fit."


def issue_status(issue, face, record, face_name):
    """Summarize the measured inputs and the selected discrepancy."""
    if issue.kind is not IssueKind.SCAN:
        return issue_label(issue, face_name)
    sources = record.body["faces"].get(face, {}).get("sources", ())
    scans = {source["scan"] for source in sources if source.get("scan") is not None}
    photos = {point["name"] for comparison in record.body["comparisons"].get(face, ())
              for point in comparison.get("points", ())}
    inputs = f"{counted(len(scans), 'scan')} and {counted(len(photos), 'photogrammetry point')}"
    delta = issue.difference_mm * MICROMETRES_PER_MILLIMETRE
    return f"{face_name(face)} · {inputs} · {issue.scan} differs by {delta:.0f} µm"
