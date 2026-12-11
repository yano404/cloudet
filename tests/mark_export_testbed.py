"""Mark windows with editable groups and exported stickers."""

from __future__ import annotations

import pytest
from photo_testbed import mark_window


def save_sticker(window):
    from cloudet.data.markers import load_markers

    host = window.mark_page
    circle = {"circle_index": 0, "name": "SAVED_MARK", "center": [20, 20, 0], "normal": [0, 0, 1],
              "diameter_mm": 20.32, "status": "ok", "reasons": ["circular_feature"],
              "dot": {"face_xyz": [20, 20, 0], "normal": [0, 0, 1], "height_mm": 0.2, "n_dot": 12}}
    gid = host.window().project_state.mark.add_group([0, 1, 2], fit={"circles": [circle]})
    host.stickers.save_all_scans()
    assert any(o.marker == "SAVED_MARK" for o in load_markers(window.project_state.view.root).observations)
    return gid


def close_without_retry(window):
    """Release the window while keeping the simulated failure on disk."""
    with pytest.MonkeyPatch.context() as cleanup:
        if window.mark_page is not None:
            cleanup.setattr(window.mark_page, "confirm_leave", lambda **kwargs: True)
        assert window.close()


@pytest.fixture
def mark_export_window(mark_window):
    try:
        yield mark_window
    finally:
        if not mark_window.closed:
            close_without_retry(mark_window)
