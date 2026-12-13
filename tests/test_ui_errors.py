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


def test_an_exception_caught_by_the_window_fails_the_test(pytester, ui_errors):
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


def test_an_exception_in_a_qt_slot_fails_the_test(pytester, ui_errors):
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


def test_an_exception_in_a_thread_fails_the_test(pytester, ui_errors):
    res = _run(pytester, ui_errors, """
import threading

def test_x():
    t = threading.Thread(target=lambda: {}["missing"])
    t.start(); t.join()
""")
    res.assert_outcomes(passed=1, errors=1)
    res.stdout.fnmatch_lines(["*caught an exception*KeyError*"])


def test_a_status_line_refusal_is_shown_without_a_dialog():
    from cloudet.gui.common.errors import UserError
    from cloudet.gui.common.messages import WindowActions

    messages = []
    actions = WindowActions(None, messages.append, lambda: False)

    def refuse():
        raise UserError("select a group first")

    assert not actions.run(refuse, status_line=messages.append)
    assert messages == ["select a group first"]


def test_a_status_line_action_reports_an_unexpected_failure(ui_errors):
    from cloudet.gui.common.messages import WindowActions

    messages = []
    actions = WindowActions(None, messages.append, lambda: False)

    assert not actions.run(lambda: 1 / 0, status_line=messages.append)
    assert messages == ["error: division by zero"]
    ui_errors.expect("window action", ZeroDivisionError)


def test_a_spot_that_cannot_seed_a_pick_is_a_refusal():
    from cloudet.core.calculation_errors import SurfaceExtractionRefused
    from cloudet.gui.common.errors import UserError
    from cloudet.gui.mark.plane_actions import pick_refusal

    with pytest.raises(UserError, match="nothing picked here: too few neighbor points"):
        with pick_refusal():
            raise SurfaceExtractionRefused("too few neighbor points: 185 < 200")


def test_a_pick_does_not_consume_unexpected_errors():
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


def test_incomplete_viewport_releases_the_plotter(qtbot, monkeypatch, ui_errors):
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
