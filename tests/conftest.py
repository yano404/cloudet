"""Fail a test when the GUI swallowed an exception during it.

The window catches every exception of a user action (``_guard``, dialog slot
wrappers, worker threads) so that it keeps running; caught there, a bug
would only print a traceback and the test would pass. Those sites call
:func:`cloudet.ui.errors.report_exception`; this file listens to it, and to
``sys.excepthook`` / ``threading.excepthook`` (an exception in a Qt slot
outside ``_guard``, or in a thread), and fails the test that caused it.

A test that provokes an error on purpose declares it::

    def test_x(ui_errors):
        ...
        ui_errors.expect("compute edges", ZeroDivisionError)
"""

from __future__ import annotations

import sys
import threading

import pytest

pytest_plugins = ["pytester"]  # tests/test_ui_errors.py runs this file on inner tests


class UiErrors:
    """Exceptions reported during one test."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, BaseException]] = []

    def add(self, where: str, exc: BaseException) -> None:
        self.seen.append((where, exc))

    def expect(self, where: str | None = None, kind: type[BaseException] = Exception) -> BaseException:
        """Consume one reported exception of ``kind`` (from ``where``) or fail."""
        for i, (w, e) in enumerate(self.seen):
            if isinstance(e, kind) and (where is None or w == where):
                del self.seen[i]
                return e
        pytest.fail(f"expected a reported {kind.__name__} from {where!r}; got {self._text() or 'none'}")

    def _text(self) -> str:
        return "; ".join(f"{w or 'excepthook'}: {type(e).__name__}: {e}" for w, e in self.seen)


@pytest.fixture(autouse=True)
def ui_errors(monkeypatch):
    errors = UiErrors()
    try:
        from cloudet.ui import errors as ui_err
    except ImportError:  # GUI extras not installed
        ui_err = None
    remove = ui_err.add_listener(errors.add) if ui_err is not None else (lambda: None)

    def excepthook(kind, exc, tb):
        sys.__excepthook__(kind, exc, tb)
        errors.add("", exc)

    def thread_hook(args):
        threading.__excepthook__(args)
        if args.exc_value is not None:
            errors.add(f"thread {args.thread.name if args.thread else ''}", args.exc_value)

    monkeypatch.setattr(sys, "excepthook", excepthook)
    monkeypatch.setattr(threading, "excepthook", thread_hook)
    try:
        yield errors
    finally:
        remove()
    if errors.seen:
        pytest.fail(f"the GUI caught an exception during this test: {errors._text()}", pytrace=False)
