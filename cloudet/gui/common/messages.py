"""Report window actions and failures through one user-facing entry point."""

from __future__ import annotations

from contextlib import nullcontext
from time import monotonic
import traceback

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QLabel, QMessageBox, QToolButton

from .errors import UserError, report_exception


_BUSY_NOTICE_MS = 3000  # Time to show that one click was refused.


def show_status(bar, message, timeout=0, *, details=""):
    """Display a compact status line and retain multiline details on hover."""
    bar.setToolTip(details or (message if "\n" in message else ""))
    bar.showMessage(message.replace("\n", " · "), timeout)


class WindowStatus:
    """Track which work owns the status line on the visible page."""

    def __init__(self, bar):
        self.bar = bar
        self.owner = None
        self._read_warning = None
        self._action_button = None
        self._action = None
        self._publication = 0
        self._expires_at = None
        self._before_busy = None
        self._busy_notice = QTimer(bar)
        self._busy_notice.setSingleShot(True)
        self._busy_notice.timeout.connect(self.restore_message)

    def snapshot(self):
        """Identify the current status even when two operations publish the same text."""
        message = self.bar.currentMessage() if self._before_busy is None else self._before_busy[0]
        return self._publication, message

    def set_action(self, text, command=None, *, tooltip=""):
        """Offer a temporary action next to the current status."""
        if text is None:
            self._action = None
            if self._action_button is not None:
                self._action_button.hide()
            return
        if self._action_button is None:
            self._action_button = QToolButton()
            self._action_button.clicked.connect(self._invoke_action)
            self.bar.addPermanentWidget(self._action_button)
        self._action = command
        self._action_button.setText(text.replace("&", "&&"))
        self._action_button.setToolTip(tooltip)
        self._action_button.show()

    def _invoke_action(self):
        if self._action is not None:
            self._action()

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

    def show(self, message, timeout=0, *, owner=None, after=None, details="") -> bool:
        """Publish a message, optionally replacing only the indicated job's message."""
        if after is not None and self.owner is not after:
            return False
        self._stop_busy_notice()
        self.owner = owner
        self._expires_at = monotonic() + timeout / 1000 if timeout else None
        self._publication += 1
        show_status(self.bar, message, timeout, details=details)
        return True

    def show_busy(self, title):
        """Temporarily report a refused input while retaining the work's status."""
        if self._before_busy is None:
            self._before_busy = self.bar.currentMessage(), self.bar.toolTip()
        subject = title or "the current step"
        show_status(self.bar, f"busy: input ignored until {subject} finishes")
        self._busy_notice.start(_BUSY_NOTICE_MS)

    def restore_message(self):
        """Restore the message if it has not been replaced or expired meanwhile."""
        before = self._before_busy
        self._stop_busy_notice()
        if before is None:
            return
        message, tooltip = before
        remaining = None if self._expires_at is None else round((self._expires_at - monotonic()) * 1000)
        if remaining is not None and remaining <= 0:
            show_status(self.bar, "")
        else:
            self.bar.setToolTip(tooltip)
            self.bar.showMessage(message, remaining or 0)

    def _stop_busy_notice(self):
        self._busy_notice.stop()
        self._before_busy = None

    def clear(self):
        """Clear the previous workspace's message and its owner."""
        self._stop_busy_notice()
        self.set_action(None)
        self.owner = None
        self._expires_at = None
        self._publication += 1
        show_status(self.bar, "")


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
            self.show_error(error)
            return False

    def show_error(self, error):
        """Present a failed action in the current window, including at startup."""
        text = str(error) if isinstance(error, UserError) else f"{type(error).__name__}: {error}"
        self.errors.append(text)
        self.status(f"error: {text}")
        box = QMessageBox(QMessageBox.Warning, "cloudet", text, QMessageBox.Ok, self.window)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.open()
