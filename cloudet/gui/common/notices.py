"""Show short persistent messages with a shared visual role."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel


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
