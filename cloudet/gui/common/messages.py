"""Report window actions and failures through one user-facing entry point."""

from __future__ import annotations

from contextlib import nullcontext
from time import monotonic
import traceback

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QMessageBox

from .errors import UserError, report_exception


_BUSY_NOTICE_MS = 3000  # Time to show that one click was refused.


def show_status(bar, message, timeout=0, *, details=""):
    """Display a compact status line and retain multiline details on hover."""
    bar.setToolTip(details or (message if "\n" in message else ""))
    bar.showMessage(message.replace("\n", " · "), timeout)


class _BackgroundMessage:
    """An owner whose status can be replaced by the next background check."""


class WindowStatus:
    """Display one-time messages on the active workspace and a brief busy notice."""

    def __init__(self, bar):
        self.bar = bar
        self._publication = 0
        self._latest_event = 0.0
        self._expires_at = None
        self._before_busy = None
        self._owner = None
        self._busy_notice = QTimer(bar)
        self._busy_notice.setSingleShot(True)
        self._busy_notice.timeout.connect(self.restore_message)

    def snapshot(self):
        """Identify the current status even when two operations publish the same text."""
        message = self.bar.currentMessage() if self._before_busy is None else self._before_busy[0]
        return self._publication, message

    def show(self, message, timeout=0, *, details="", started=None, immediate=False) -> None:
        """Display a work event unless newer feedback has already taken its place."""
        origin = monotonic() if started is None else started
        if origin < self._latest_event:
            return
        self._latest_event = origin
        self._stop_busy_notice()
        self._owner = None
        self._expires_at = monotonic() + timeout / 1000 if timeout else None
        self._publication += 1
        show_status(self.bar, message, timeout, details=details)
        if immediate:
            self.bar.repaint()

    def show_owned(self, owner, message, *, immediate=False):
        """Show a message that its publisher can clear."""
        self.show(message, immediate=immediate)
        self._owner = owner

    def clear_owned(self, owner):
        """Clear the owner's message while retaining newer messages."""
        if owner is None or self._owner is not owner:
            return
        if self._before_busy is None:
            self.clear()
        else:
            self._owner = None
            self._before_busy = "", ""
            self._publication += 1

    def start_background(self, message, *, active):
        """Announce quiet work if the active page has no foreground message."""
        if not active() or (self.snapshot()[1] and not isinstance(self._owner, _BackgroundMessage)):
            return None
        owner = _BackgroundMessage()
        self.show_owned(owner, message, immediate=True)

        def finish(result, timeout=0):
            if active() and self._owner is owner:
                self.show(result, timeout)
                self._owner = owner

        return finish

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
        """Clear the previous workspace's message."""
        self._stop_busy_notice()
        self._expires_at = None
        self._owner = None
        self._latest_event = monotonic()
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
        if isinstance(error, UserError) and error.details:
            box.setDetailedText(error.details)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.open()
