"""Fixtures for registering the photo sample in a window."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from tests.support.photo_testbed import make_photo_window, sample_edges


@pytest.fixture
def window(make_photo_window, monkeypatch):
    from cloudet.register import overlaps as edges_mod

    cached_edges = sample_edges({("scan_1", "scan_2"): (20, 9000)})
    monkeypatch.setattr(edges_mod, "load_edges", lambda _root, _scans=None, **_selection: cached_edges)
    return make_photo_window()
