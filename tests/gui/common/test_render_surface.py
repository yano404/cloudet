"""Keep VTK attached to a live native surface during Qt window changes."""

import os
import subprocess
import sys
from unittest.mock import Mock, call

import pytest
from pyvistaqt import QtInteractor

from cloudet.gui.common.render_surface import CocoaSurfaceBinding, create_render_view


def test_no_native_surface_skips_draw():
    """Does not draw without a native surface."""
    plotter = Mock()
    plotter.internalWinId.return_value = 1
    binding = CocoaSurfaceBinding(plotter)
    plotter.internalWinId.return_value = 0

    assert not binding.bind()
    plotter.GetRenderWindow.assert_not_called()


def test_rebind_releases_previous_context():
    """Releases the context before binding a replaced surface."""
    plotter = Mock()
    plotter.internalWinId.return_value = 1
    binding = CocoaSurfaceBinding(plotter)
    plotter.internalWinId.return_value = 2

    assert binding.bind()
    assert plotter.GetRenderWindow.return_value.method_calls == [call.Finalize(), call.SetWindowInfo("2")]


@pytest.mark.rendering
def test_close_stops_deferred_vtk_callbacks(qtbot, monkeypatch):
    timer_event = Mock()
    show_cursor = Mock()
    monkeypatch.setattr(QtInteractor, "TimerEvent", timer_event)
    monkeypatch.setattr(QtInteractor, "ShowCursor", show_cursor)
    canvas = create_render_view(None, auto_update=False)
    qtbot.addWidget(canvas)

    canvas.close()
    canvas.TimerEvent()
    canvas.ShowCursor()

    timer_event.assert_not_called()
    show_cursor.assert_not_called()


def test_bad_binding_keeps_window_open():
    """A bad renderer setting leaves the project widgets available."""
    program = """
from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget
from cloudet.gui.common.render_surface import mount_render_view
from cloudet.gui.window import ProjectWindow

app = QApplication([])
assert app.platformName() == "offscreen"
parent = QWidget()
assert mount_render_view(parent, QVBoxLayout(parent), lambda view: None, name="test") is None
assert "Specified QT_API=" in parent.findChild(QLabel).text()
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", program],
        env={**os.environ, "QT_API": "unknown-binding", "QT_QPA_PLATFORM": "offscreen"},
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
