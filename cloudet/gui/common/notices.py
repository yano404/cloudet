"""Show short persistent messages with a shared visual role."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QToolButton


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
