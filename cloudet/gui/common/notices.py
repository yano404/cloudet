"""Show short persistent messages with a shared visual role."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QSizePolicy, QToolButton, QVBoxLayout


ADD_SCANS_PROMPT = "No scans yet\nAdd scans in Mark."


class Notice(QLabel):
    """Keep a persistent explanation readable as its pane narrows."""

    _roles = {"information": "", "caution": "cautionNotice", "problem": "problemNotice", "card": "card", "muted": "muted"}

    def __init__(self, text="", *, role="information"):
        super().__init__(text, objectName=self._roles[role], wordWrap=True, textFormat=Qt.PlainText)

    def set_notice(self, text, *, details="", role=None):
        """Show an explanation while its underlying condition still holds."""
        if role is not None and self.objectName() != self._roles[role]:
            self.setObjectName(self._roles[role])
            self.style().unpolish(self)
            self.style().polish(self)
        self.setText(text)
        self.setToolTip(details)
        self.setVisible(bool(text))


class PrerequisiteNotice(QFrame):
    """Show a centered prerequisite and the action that can resolve it."""

    def __init__(self, buttons):
        super().__init__(objectName="card", autoFillBackground=True)
        layout = QVBoxLayout(self)
        layout.addStretch()
        self.title = QLabel(objectName="sectionTitle", textFormat=Qt.PlainText)
        layout.addWidget(self.title)
        self.detail = QLabel(objectName="viewportPromptDetail", alignment=Qt.AlignCenter,
                             textFormat=Qt.PlainText, wordWrap=True)
        layout.addWidget(self.detail)
        self.buttons = tuple(buttons)
        for button in self.buttons:
            button.setMinimumSize(button.sizeHint())
            layout.addWidget(button, 0, Qt.AlignHCenter)
        layout.addStretch()
        self.hide()

    def show_message(self, message="", action=None, *, empty_scene=False):
        """Display a title, optional detail and at most one action."""
        self._present_on_canvas(empty_scene)
        title, _, detail = message.partition("\n")
        self.title.setText(title)
        self.title.setVisible(bool(title))
        self.detail.setText(detail)
        self.detail.setVisible(bool(detail))
        for button in self.buttons:
            button.setVisible(button is action)
        self.setVisible(bool(message))

    def _present_on_canvas(self, empty_scene):
        """Fill an empty view and keep guidance over active geometry compact."""
        role = "emptyScenePrompt" if empty_scene else "card"
        if self.objectName() == role:
            return
        self.setObjectName(role)
        policy = QSizePolicy.Expanding if empty_scene else QSizePolicy.Preferred
        self.setSizePolicy(policy, policy)
        self.title.setAlignment(Qt.AlignCenter if empty_scene else Qt.AlignLeft | Qt.AlignVCenter)
        for widget in (self, self.title, self.detail, *self.buttons):
            widget.style().unpolish(widget)
            widget.style().polish(widget)


class StatusNotices:
    """Put current project notices beside the status line only while they exist."""

    def __init__(self, bar):
        self.bar = bar
        self.widgets = {}

    def set_notice_text(self, key, text, *, details=""):
        """Display a persistent explanation in the status bar."""
        notice = self._status_widget(key, bool(text), self._make_status_label)
        if notice is not None:
            notice.set_notice(text, details=details)

    def set_notice_action(self, key, action):
        """Display a persistent notice with an action for inspecting it."""
        button = self._status_widget(key, action is not None, QToolButton)
        if button is not None:
            button.setDefaultAction(action)

    def _status_widget(self, key, show, make):
        widget = self.widgets.get(key)
        if show:
            if widget is None:
                widget = self.widgets[key] = make()
                self.bar.addPermanentWidget(widget)
            return widget
        if widget is not None:
            del self.widgets[key]
            self.bar.removeWidget(widget)
            widget.deleteLater()
        return None

    @staticmethod
    def _make_status_label():
        notice = Notice()
        notice.setWordWrap(False)
        return notice
