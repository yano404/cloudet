"""Report window actions and failures through one user-facing entry point."""

from __future__ import annotations

from contextlib import nullcontext
import traceback

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QMessageBox

from .errors import UserError, report_exception


def show_status(bar, message, timeout=0):
    """Display a compact status line and retain multiline details on hover."""
    bar.setToolTip(message if "\n" in message else "")
    bar.showMessage(message.replace("\n", " · "), timeout)


class WindowStatus:
    """Track which work owns the status line on the visible page."""

    def __init__(self, bar):
        self.bar = bar
        self.owner = None
        self._read_warning = None
        self._publication = 0

    def snapshot(self):
        """Identify the current status even when two operations publish the same text."""
        return self._publication, self.bar.currentMessage()

    def show_read_problems(self, problems) -> None:
        """Keep file read problems visible while operation messages come and go."""
        if self._read_warning is None:
            if not problems:
                return
            self._read_warning = QLabel()
            self._read_warning.setTextFormat(Qt.PlainText)
            self.bar.addPermanentWidget(self._read_warning)
        self._read_warning.setText("Could not read: " + ", ".join(problems) if problems else "")
        self._read_warning.setToolTip("\n".join(f"{name}: {reason}" for name, reason in problems.items()))
        self._read_warning.setVisible(bool(problems))

    def show(self, message, timeout=0, *, owner=None, after=None) -> bool:
        """Publish a message, optionally replacing only the indicated job's message."""
        if after is not None and self.owner is not after:
            return False
        self.owner = owner
        self._publication += 1
        show_status(self.bar, message, timeout)
        return True

    def clear(self):
        """Clear the previous workspace's message and its owner."""
        self.owner = None
        self._publication += 1
        self.bar.clearMessage()


class WindowActions:
    """Run UI commands and publish failures to the status bar and error monitor."""

    def __init__(self, window, status, blocked):
        self.window = window
        self.status = status
        self.blocked = blocked
        self.errors: list[str] = []
        self.raise_errors = False

    def run(self, action, *, status_line=None, completing=False, on_blocked=None, scope=nullcontext):
        """Run a command once the current editing action permits it."""
        if not completing and self.blocked():
            if on_blocked is not None:
                on_blocked()
            return False
        with scope():
            return self._run(action, status_line)

    def _run(self, action, status_line):
        try:
            action()
            return True
        except Exception as error:
            if isinstance(error, (UserError, OSError)):
                traceback.print_exc()
            else:
                report_exception(error, "window action")
            if status_line is not None:
                status_line(str(error) if isinstance(error, UserError) else f"error: {error}")
                return False
            if self.raise_errors:
                raise
            text = str(error) if isinstance(error, UserError) else f"{type(error).__name__}: {error}"
            self.errors.append(text)
            self.status(f"error: {text}")
            box = QMessageBox(QMessageBox.Warning, "cloudet", text, QMessageBox.Ok, self.window)
            box.setAttribute(Qt.WA_DeleteOnClose)
            box.open()
            return False
