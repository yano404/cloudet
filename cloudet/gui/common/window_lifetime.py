"""Own cleanup of the window's notifications, work and rendering resources."""

from contextlib import ExitStack

from PySide6.QtCore import QTimer


class WindowLifetime:
    """Release each resource after the resources that depend on it."""

    def __init__(self, window):
        self._window = window
        self.closed = False
        self.detach = ExitStack()
        self.jobs = ExitStack()
        self.views = ExitStack()
        self.files = ExitStack()
        self.detach.callback(window.hide)

    def defer(self, deliver):
        """Deliver a Qt notification only while its window can receive it."""
        def notify():
            if not self.closed:
                deliver()

        QTimer.singleShot(0, self._window, notify)

    def close(self, before=None):
        """Retire the window before disconnecting, joining work and releasing canvases."""
        if self.closed:
            return
        self.closed = True
        with self.files, self.views, self.jobs, self.detach:
            if before is not None:
                before()
