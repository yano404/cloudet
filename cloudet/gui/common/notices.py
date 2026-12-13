"""Show short persistent messages with a shared visual role."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel


class Notice(QLabel):
    """Keep a persistent explanation readable as its pane narrows."""

    def __init__(self, text="", *, role="information"):
        names = {"information": "", "caution": "cautionNotice", "problem": "problemNotice"}
        super().__init__(text, objectName=names[role], wordWrap=True, textFormat=Qt.PlainText)
