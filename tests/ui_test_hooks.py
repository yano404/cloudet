"""What every GUI test installs, in-process (tests/conftest.py) or in the
real-window scenarios' own process (tests/app_scenarios.py): one place, so
both see the same things.

- :func:`catch_gui_exceptions`: an exception the window caught
  (:func:`cloudet.ui.errors.report_exception`), one in a Qt slot outside
  ``guard`` (``sys.excepthook``) and one in a thread (``threading.excepthook``)
  are recorded, so the test can fail.
- :func:`isolate_user_state`: the dock layouts go to a file in ``tmp`` (not
  the user's preferences), the clipboard is a fixed text (not the user's),
  and ``CLOUDET_*`` settings of the user's shell are ignored.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Callable

Record = Callable[[str, BaseException], None]

CLIPBOARD_TEXT = "scan_a\tT1\t1\t2\t3\n"


def catch_gui_exceptions(record: Record) -> Callable[[], None]:
    """Install the three hooks; returns the function that removes them."""
    try:
        from cloudet.ui.errors import add_listener
    except ImportError:  # GUI extras not installed
        remove = lambda: None  # noqa: E731
    else:
        remove = add_listener(record)
    old_sys, old_thread = sys.excepthook, threading.excepthook

    def excepthook(kind, exc, tb):
        sys.__excepthook__(kind, exc, tb)
        record("", exc)

    def thread_hook(args):
        threading.__excepthook__(args)
        if args.exc_value is not None:
            record(f"thread {args.thread.name if args.thread else ''}", args.exc_value)

    sys.excepthook, threading.excepthook = excepthook, thread_hook

    def undo() -> None:
        remove()
        sys.excepthook, threading.excepthook = old_sys, old_thread

    return undo


class _Clipboard:
    def __init__(self) -> None:
        self._text = CLIPBOARD_TEXT

    def text(self, *_a) -> str:
        return self._text

    def setText(self, text: str, *_a) -> None:  # noqa: N802 (Qt name)
        self._text = str(text)


def isolate_user_state(tmp: Path) -> Callable[[], None]:
    """Keep a test off the user's preferences, clipboard and shell settings;
    returns the function that restores them."""
    undo: list[Callable[[], None]] = []
    for key in [k for k in os.environ if k.startswith("CLOUDET_")]:
        value = os.environ.pop(key)
        undo.append(lambda k=key, v=value: os.environ.__setitem__(k, v))
    try:
        import cloudet.ui.workspace_panel as workspace_panel
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
    except ImportError:
        pass
    else:
        layout = Path(tmp) / "layout.ini"
        real_settings = workspace_panel.QSettings
        workspace_panel.QSettings = lambda *_a: QSettings(str(layout), QSettings.IniFormat)
        undo.append(lambda: setattr(workspace_panel, "QSettings", real_settings))
        try:  # the new window's docks too
            import cloudet.app2.docks as new_docks

            real_new = new_docks.layout_settings
            new_docks.layout_settings = lambda: QSettings(str(Path(tmp) / "new_window_layout.ini"), QSettings.IniFormat)
            undo.append(lambda: setattr(new_docks, "layout_settings", real_new))
        except ImportError:
            pass
        clip = _Clipboard()
        real_clipboard = QApplication.clipboard
        QApplication.clipboard = staticmethod(lambda: clip)
        undo.append(lambda: setattr(QApplication, "clipboard", real_clipboard))

    def restore() -> None:
        for f in reversed(undo):
            f()

    return restore


def qt_objects():
    """Keep references to the valid Qt objects that existed before a test."""
    from PySide6.QtWidgets import QApplication, QMenu
    from shiboken6 import isValid

    app = QApplication.instance()
    pg = sys.modules.get("pyqtgraph")
    return (
        set(app.topLevelWidgets()) if app else set(),
        {widget for widget in app.allWidgets() if isinstance(widget, QMenu)} if app else set(),
        {view for view in pg.ViewBox.AllViews if isValid(view)} if pg else set(),
    )


def _flush_deferred_deletes(app):
    from PySide6.QtCore import QCoreApplication, QEvent

    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def qt_test_baseline():
    """Capture the live objects after draining deletes queued by earlier tests."""
    from PySide6.QtWidgets import QApplication

    if (app := QApplication.instance()) is not None:
        _flush_deferred_deletes(app)
    return qt_objects()


def dispose_test_windows(before):
    """Close and delete this test's windows and their detached Qt objects."""
    from PySide6.QtWidgets import QApplication, QMainWindow
    from shiboken6 import isValid

    app = QApplication.instance()
    if app is None:
        return

    for window in qt_objects()[0] - before[0]:
        if isinstance(window, QMainWindow) and isValid(window):
            if not getattr(window, "closed", False):
                assert window.close(), f"Test window refused to close: {window.windowTitle()}"
            # The old window waits for workers on close. Its CLI then exits the
            # process, so tests also need to finish its still-live VTK widget.
            plotter = getattr(window, "plotter", None)
            if plotter is not None:
                plotter.close()
            window.deleteLater()
    _flush_deferred_deletes(app)

    roots, menus, views = qt_objects()
    for view in views - before[2]:
        view.close()
        view.deleteLater()
    for widget in (roots - before[0]) | (menus - before[1]):
        if isValid(widget):
            widget.deleteLater()
    _flush_deferred_deletes(app)

    counts = tuple(map(len, qt_objects()))
    expected = tuple(map(len, before))
    assert counts == expected, (
        f"Qt objects (top-level, QMenu, ViewBox) after test: {counts}; before test: {expected}"
    )
