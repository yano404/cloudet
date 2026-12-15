"""Fail a test when the GUI swallowed an exception during it.

The window catches every exception of a user action (``guard``, dialog slot
wrappers, worker threads) so that it keeps running; caught there, a bug
would only print a traceback and the test would pass. Those sites call
:func:`cloudet.gui.common.errors.report_exception`; this file listens to it, and to
``sys.excepthook`` / ``threading.excepthook`` (an exception in a Qt slot
outside ``guard``, or in a thread), and fails the test that caused it.

The hooks, and keeping tests off the user's preferences and clipboard, are
in ``tests/support/ui_test_hooks.py`` (the real-window scenarios install the same).

A test that provokes an error on purpose declares it::

    def test_x(ui_errors):
        ...
        ui_errors.expect("compute edges", ZeroDivisionError)
"""

from __future__ import annotations

import os
from contextlib import nullcontext

# Choose the platform before collection imports modules that create Qt widgets.
if os.environ.get("CLOUDET_TEST_SCREEN") != "1":
    os.environ["QT_QPA_PLATFORM"] = "offscreen"

import pytest  # noqa: E402

from tests.support.ui_test_hooks import (
    catch_gui_exceptions,
    dispose_test_windows,
    isolate_user_state,
    offscreen_cocoa_pool,
    qt_test_baseline,
)

pytest_plugins = ["pytester"]  # tests/test_ui_errors.py runs this file on inner tests


@pytest.fixture(autouse=True)
def keep_rendering_out_of_parallel_workers(monkeypatch):
    """Catch a missing rendering mark before starting a native context in a worker."""
    if "PYTEST_XDIST_WORKER" not in os.environ:
        return
    # Load the render entry point only when intercepting it in a worker.
    try:
        from cloudet.gui.common import render_surface
    except ImportError:
        return

    def refuse(*args, **kwargs):
        pytest.fail("Run tests that open a 3D view with the rendering mark in the serial pass", pytrace=False)

    monkeypatch.setattr(render_surface, "create_render_view", refuse)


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
def ui_errors(tmp_path):
    errors = UiErrors()
    uncatch = catch_gui_exceptions(errors.add)
    restore = isolate_user_state(tmp_path)
    try:
        yield errors
    finally:
        restore()
        uncatch()
    if errors.seen:
        pytest.fail(f"the GUI caught an exception during this test: {errors._text()}", pytrace=False)


@pytest.fixture(autouse=True)
def qt_lifetime(ui_errors, request):
    """Dispose of Qt objects and drain native graphics releases after each test."""
    native_resources = offscreen_cocoa_pool() if request.node.get_closest_marker("rendering") else nullcontext()
    with native_resources:
        before = qt_test_baseline()
        try:
            yield
        finally:
            if before is not None:
                dispose_test_windows(before)
