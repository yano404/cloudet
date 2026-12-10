"""Report window actions and failures through one user-facing entry point."""

from __future__ import annotations

from contextlib import nullcontext
import traceback

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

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

    def show(self, message, timeout=0, *, owner=None, after=None) -> bool:
        """Publish a message, optionally replacing only the indicated job's message."""
        if after is not None and self.owner is not after:
            return False
        self.owner = owner
        show_status(self.bar, message, timeout)
        return True

    def clear(self):
        """Clear the previous workspace's message and its owner."""
        self.owner = None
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
