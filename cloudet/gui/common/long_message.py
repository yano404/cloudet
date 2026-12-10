"""A message whose details can be long (hundreds of warnings or rows).

A QMessageBox grows with its text and can end up taller than the screen,
its buttons out of reach. Here the summary stays a short label, the details
scroll in a read-only text box, and the window never exceeds the screen.
"""

from __future__ import annotations

from PySide6.QtCore import QSize
from PySide6.QtGui import QFontDatabase, QGuiApplication
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QPlainTextEdit, QVBoxLayout

__all__ = ["LongMessage"]


class LongMessage(QDialog):
    """``summary`` above, ``details`` scrolling below. With ``ok`` (e.g.
    "Save") the buttons are ``ok`` / Cancel and Accepted means go on;
    without it there is only Close."""

    def __init__(self, parent, title: str, summary: str, details: str, *, ok: str | None = None):
        super().__init__(parent)
        self.setWindowTitle(title)
        lay = QVBoxLayout(self)
        label = QLabel(summary)
        label.setWordWrap(True)
        lay.addWidget(label)
        text = QPlainTextEdit(details)
        text.setReadOnly(True)
        text.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        text.setHidden(not details)  # nothing more to say: the summary and the buttons only
        lay.addWidget(text, stretch=1)
        if ok is None:
            box = QDialogButtonBox(QDialogButtonBox.Close)
        else:
            box = QDialogButtonBox(QDialogButtonBox.Cancel)
            box.addButton(ok, QDialogButtonBox.AcceptRole)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        lay.addWidget(box)
        screen = (parent.screen() if parent is not None else QGuiApplication.primaryScreen()).availableGeometry()
        tall = 560 if details else 160
        self._fit = QSize(min(860 if details else 520, int(0.9 * screen.width())), min(tall, int(0.8 * screen.height())))
        self.setMaximumSize(screen.size())
        self.resize(self._fit)

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        return self._fit
