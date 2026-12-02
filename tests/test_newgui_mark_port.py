"""The old Mark panels running inside the new window."""

from __future__ import annotations

import pytest

from test_newgui import _photo_project, qapp  # noqa: F401 - fixture


@pytest.fixture
def mark_window(qapp, tmp_path):
    from cloudet.app2.window import NewWindow

    win = NewWindow(_photo_project(tmp_path))
    win.raise_errors = True
    win.show()
    win.set_workspace("mark")
    qapp.processEvents()
    yield win
    if not win.closed:
        win.mark_host.model.discard_all()
        win.close()


def test_a_late_mark_display_result_cannot_draw_after_close(mark_window, monkeypatch):
    host = mark_window.mark_host
    assert mark_window.close()
    assert host.closed

    def draw():
        pytest.fail("a late display result drew on the closed VTK view")

    monkeypatch.setattr(host.render_panel, "sync_view", draw)
    host._sync_view_listeners()
