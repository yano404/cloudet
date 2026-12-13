"""The test suite fails a test when the GUI swallowed an exception (tests/conftest.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

CONFTEST = (Path(__file__).with_name("conftest.py")).read_text(encoding="utf-8")


def _run(pytester, ui_errors, body: str):
    pytester.makeconftest(CONFTEST)
    pytester.syspathinsert(Path(__file__).parent)  # tests/ui_test_hooks.py
    pytester.makepyfile(test_inner=body)
    res = pytester.runpytest_inprocess("-q", "-p", "no:cacheprovider")
    ui_errors.seen.clear()  # the inner test's reports reached this test's listener too
    return res


def test_caught_window_error_fails_test(pytester, ui_errors):
    """An exception caught by the window fails the test."""
    res = _run(pytester, ui_errors, """
from cloudet.gui.common.errors import report_exception

def test_x():
    try:
        1 / 0
    except Exception as e:  # what guard does
        report_exception(e, "action")
""")
    res.assert_outcomes(passed=1, errors=1)
    res.stdout.fnmatch_lines(["*caught an exception*action: ZeroDivisionError*"])


@pytest.mark.parametrize("expression", [
    'UserError("select a group first")',
    'OSError("disk full")',
    'MemoryError()',
], ids=["refusal", "disk-error", "memory-error"])
def test_expected_error_is_not_reported(pytester, ui_errors, expression):
    result = _run(pytester, ui_errors, f"""
from cloudet.gui.common.errors import UserError, report_exception

def test_x():
    report_exception({expression}, "action")
""")
    result.assert_outcomes(passed=1)


def test_an_expected_error_is_consumed(pytester, ui_errors):
    res = _run(pytester, ui_errors, """
from cloudet.gui.common.errors import report_exception

def test_x(ui_errors):
    report_exception(KeyError("k"), "worker")
    ui_errors.expect("worker", KeyError)
""")
    res.assert_outcomes(passed=1)


def test_qt_slot_error_fails_test(pytester, ui_errors):
    """An exception in a qt slot fails the test."""
    res = _run(pytester, ui_errors, """
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QPushButton

def test_x():
    app = QApplication.instance() or QApplication([])
    b = QPushButton()
    b.clicked.connect(lambda: [][1])  # a slot outside guard
    b.click()
""")
    res.assert_outcomes(passed=1, errors=1)
    res.stdout.fnmatch_lines(["*caught an exception*IndexError*"])


def test_worker_thread_error_fails_test(pytester, ui_errors):
    """An exception in a thread fails the test."""
    res = _run(pytester, ui_errors, """
import threading

def test_x():
    t = threading.Thread(target=lambda: {}["missing"])
    t.start(); t.join()
""")
    res.assert_outcomes(passed=1, errors=1)
    res.stdout.fnmatch_lines(["*caught an exception*KeyError*"])


def test_refusal_uses_status_line():
    """A status line refusal is shown without a dialog."""
    from cloudet.gui.common.errors import UserError
    from cloudet.gui.common.messages import WindowActions

    messages = []
    actions = WindowActions(None, messages.append, lambda: False)

    def refuse():
        raise UserError("select a group first")

    assert not actions.run(refuse, status_line=messages.append)
    assert messages == ["select a group first"]


def test_unexpected_action_error_is_reported(ui_errors):
    """A status line action reports an unexpected failure."""
    from cloudet.gui.common.messages import WindowActions

    messages = []
    actions = WindowActions(None, messages.append, lambda: False)

    assert not actions.run(lambda: 1 / 0, status_line=messages.append)
    assert messages == ["error: division by zero"]
    ui_errors.expect("window action", ZeroDivisionError)


def test_unseedable_pick_is_refused():
    """A spot that cannot seed a pick is a refusal."""
    from cloudet.core.calculation_errors import SurfaceExtractionRefused
    from cloudet.gui.common.errors import UserError
    from cloudet.gui.mark.plane_actions import pick_refusal

    with pytest.raises(UserError, match="nothing picked here: too few neighbor points"):
        with pick_refusal():
            raise SurfaceExtractionRefused("too few neighbor points: 185 < 200")


def test_unexpected_pick_errors_propagate():
    """A pick does not consume unexpected errors."""
    from cloudet.gui.mark.plane_actions import pick_refusal
    import numpy as np

    with pytest.raises(np.linalg.LinAlgError):  # a ValueError, but a bug: still reported
        with pick_refusal():
            np.linalg.inv(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="too few"):
        with pick_refusal():
            raise ValueError("too few array elements for the expected shape")
    with pytest.raises(TypeError):  # anything else is still a bug
        with pick_refusal():
            raise TypeError("bad call")


def test_a_refusal_is_still_a_value_error():
    """Code that catches ValueError keeps catching the refusals."""
    from cloudet.gui.common.errors import UserError

    assert issubclass(UserError, ValueError)


def test_failed_view_releases_plotter(qtbot, monkeypatch, ui_errors):
    """Incomplete viewport releases the plotter."""
    from PySide6.QtWidgets import QLabel, QWidget

    from cloudet.gui.common import render_surface, viewport

    class FailingPlotter(QWidget):
        released = False

        def set_background(self, colour):
            raise TypeError("cannot set the background")

        def close(self):
            self.released = True
            return super().close()

    plotter = FailingPlotter()
    monkeypatch.setattr(render_surface, "create_render_view", lambda *_args, **_kwargs: plotter)
    monkeypatch.setattr(render_surface, "_RenderVisibility", lambda _plotter: None)
    view = viewport.View3D(None)
    qtbot.addWidget(view)

    ui_errors.expect("Main 3D initialization", TypeError)
    assert plotter.released
    assert view.plotter is None
    assert any("3D view not available" in label.text() for label in view.findChildren(QLabel))
