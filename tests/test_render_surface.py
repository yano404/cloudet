"""Keep VTK attached to a live native surface during Qt window changes."""

from unittest.mock import Mock, call

import pytest

from cloudet.gui.common.render_surface import CocoaSurfaceBinding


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
    from pyvistaqt import QtInteractor

    from cloudet.gui.common.render_surface import create_render_view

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
