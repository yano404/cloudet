"""What every GUI test installs, in-process (tests/conftest.py) or in the
real-window scenarios' own process (tests/app_scenarios.py): one place, so
both see the same things.

- :func:`catch_gui_exceptions`: an exception the window caught
  (:func:`cloudet.gui.common.errors.report_exception`), one in a Qt slot outside
  ``guard`` (``sys.excepthook``) and one in a thread (``threading.excepthook``)
  are recorded, so the test can fail.
- :func:`isolate_user_state`: the dock layouts go to a file in ``tmp`` (not
  the user's preferences), the clipboard is a fixed text (not the user's),
  and ``CLOUDET_*`` settings of the user's shell are ignored.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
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
        from cloudet.gui.common.errors import add_listener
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
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
    except ImportError:
        pass
    else:
        try:
            import cloudet.gui.common.docks as new_docks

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


def _flush_deferred_deletes():
    from PySide6.QtCore import QCoreApplication, QEvent

    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@lru_cache(maxsize=1)
def _objective_c_runtime():
    from ctypes import CDLL, c_void_p
    from ctypes.util import find_library

    runtime = CDLL(find_library("objc"))
    runtime.objc_autoreleasePoolPush.argtypes = ()
    runtime.objc_autoreleasePoolPush.restype = c_void_p
    runtime.objc_autoreleasePoolPop.argtypes = (c_void_p,)
    runtime.objc_autoreleasePoolPop.restype = None
    return runtime


@contextmanager
def offscreen_cocoa_pool():
    """Drain Cocoa's deferred releases after one offscreen test's Qt teardown."""
    if sys.platform != "darwin" or os.environ.get("QT_QPA_PLATFORM") not in ("offscreen", "minimal"):
        yield
        return
    from cloudet.gui.common.render_surface import cocoa_offscreen_window_type

    if cocoa_offscreen_window_type() is None:
        yield
        return
    # The offscreen Qt dispatcher does not own a Cocoa event loop, but VTK still calls AppKit.
    runtime = _objective_c_runtime()
    pool = runtime.objc_autoreleasePoolPush()
    try:
        yield
    finally:
        runtime.objc_autoreleasePoolPop(pool)


def qt_test_baseline():
    """Capture the live objects after draining deletes queued by earlier tests."""
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        return None

    if QApplication.instance() is not None:
        _flush_deferred_deletes()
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
    _flush_deferred_deletes()

    roots, menus, views = qt_objects()
    for view in views - before[2]:
        view.close()
        view.deleteLater()
    for widget in (roots - before[0]) | (menus - before[1]):
        if isValid(widget):
            widget.deleteLater()
    _flush_deferred_deletes()

    counts = tuple(map(len, qt_objects()))
    expected = tuple(map(len, before))
    assert counts == expected, (
        f"Qt objects (top-level, QMenu, ViewBox) after test: {counts}; before test: {expected}"
    )
