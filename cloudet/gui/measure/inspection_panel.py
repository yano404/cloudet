"""List the faces that require attention during Measure."""

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QLabel, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout, QWidget

from cloudet.core.constants import MICROMETRES_PER_MILLIMETRE
from cloudet.gui.common.button_colours import follow_button_colours
from cloudet.measure.inspection import IssueKind


class InspectionPanel(QWidget):
    """Keep inspection choices separate from the full Objects catalog."""

    def __init__(self, select, commands):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.issues = QListWidget()
        self.issues.currentItemChanged.connect(lambda item, _: select(item.data(Qt.UserRole) if item else None))
        layout.addWidget(self.issues, 1)
        self.details = QLabel()
        self.details.setTextFormat(Qt.PlainText)
        self.details.setWordWrap(True)
        layout.addWidget(self.details)
        self.buttons = {}
        for name, label, action in commands:
            button = QPushButton(label)
            button.clicked.connect(action)
            self.buttons[name] = button
            layout.addWidget(button)
        for name in ("exclude", "part"):
            self.buttons[name].setObjectName("dangerBtn")
        follow_button_colours(self, writes=(self.buttons["accept"], self.buttons["split"], self.buttons["undo"]))
        self.hide()

    def show_issues(self, issues, face_name, *, first=False):
        """Replace the list and restore the same issue if it still exists."""
        current = self.issues.currentItem()
        previous = current.data(Qt.UserRole).key if current is not None else None
        chosen = None
        with QSignalBlocker(self.issues):
            self.issues.clear()
            for issue in issues:
                row = QListWidgetItem(issue_label(issue, face_name))
                row.setData(Qt.UserRole, issue)
                self.issues.addItem(row)
                if previous == issue.key:
                    chosen = row
        if chosen is None and self.issues.count() and (first or previous is not None):
            chosen = self.issues.item(0)
        self.issues.setCurrentItem(chosen)
        return None if chosen is None else chosen.data(Qt.UserRole)

    def select_issue(self, key, *, notify=False):
        """Select the issue for an adopted face or notify the page of a new issue."""
        matching = next((self.issues.item(index) for index in range(self.issues.count())
                         if self.issues.item(index).data(Qt.UserRole).key == key), None)
        if notify:
            self.issues.setCurrentItem(matching)
        else:
            with QSignalBlocker(self.issues):
                self.issues.setCurrentItem(matching)
        if matching is not None:
            self.issues.scrollToItem(matching)


    def show_details(self, text, enabled):
        """Show the selected finding and the actions that make sense for it."""
        self.details.setText(text)
        for name, button in self.buttons.items():
            button.setEnabled(name in enabled)


def issue_label(issue, face_name):
    """Give the operator the affected object and the reason it needs inspection."""
    if issue.kind is IssueKind.REPEATED:
        return f"{issue.scan} · off on {len(issue.faces)} faces"
    return f"{face_name(issue.faces[0])} · {issue.kind.value}"


def issue_detail(issue, face_name):
    """Explain the findings in physical units."""
    if issue.kind is IssueKind.REPEATED:
        return "Check the registration of " + issue.scan + " for " + ", ".join(map(face_name, issue.faces)) + "."
    if issue.kind is IssueKind.SCAN:
        delta = issue.difference_mm * MICROMETRES_PER_MILLIMETRE
        return f"{issue.scan} differs by {delta:+.0f} µm (p {issue.p:.3g})."
    patch = issue.patch
    if issue.kind is IssueKind.SPLIT:
        opening, sigma = (value * MICROMETRES_PER_MILLIMETRE for value in
                          (patch.opening.distance_mm, patch.opening.sigma_mm))
        return f"The two parts open by up to {opening:.0f} µm (1σ {sigma:.0f} µm)."
    return f"A patch covers {patch.fraction:.0%} of the face and differs by {patch.height_mm * 1e3:+.0f} µm."
