"""Register's Review: block caches built in the background, one at a time; a failed build is not
started again until the cloud changes; another project stops the running build."""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


class _Win(QWidget):
    closed = False

    def __init__(self):
        super().__init__()
        self.messages = []
        self.project_root = None

    def status(self, msg):
        self.messages.append(msg)


def _wait(qapp, panel, timeout=20.0):
    end = time.time() + timeout
    while (panel._blocks_worker is not None or panel._blocks_queue) and time.time() < end:
        qapp.processEvents()
        time.sleep(0.01)
    assert panel._blocks_worker is None and not panel._blocks_queue


def test_a_failed_build_is_not_started_again_until_the_cloud_changes(qapp, tmp_path, monkeypatch):
    import cloudet.registration.block_cache as bc
    import cloudet.registration.scans as scans_mod
    from cloudet.core.plyio import write_ply_xyz
    from cloudet.ui.review_panel import ReviewPanel

    cloud = tmp_path / "a.ply"
    write_ply_xyz(cloud, np.random.default_rng(0).uniform(0, 100, (1000, 3)))
    monkeypatch.setattr(scans_mod, "scan_cloud_path", lambda root, scan: cloud)
    starts = []

    def failing(*a, **k):
        starts.append(a[1])
        raise ValueError("disk full")

    monkeypatch.setattr(bc, "build_blocks", failing)
    win = _Win()
    panel = ReviewPanel(win)
    panel._queue_blocks(tmp_path, ["a"])
    _wait(qapp, panel)
    assert starts == ["a"] and "block cache not built: ValueError: disk full" in win.messages[-1]
    panel._queue_blocks(tmp_path, ["a"])  # the next pick: not again
    _wait(qapp, panel)
    assert starts == ["a"]
    st = cloud.stat()
    os.utime(cloud, ns=(st.st_atime_ns, st.st_mtime_ns + 5 * 10**9))  # the cloud changed
    panel._queue_blocks(tmp_path, ["a"])
    _wait(qapp, panel)
    assert starts == ["a", "a"]


def test_another_project_stops_the_running_build(qapp, tmp_path, monkeypatch):
    import cloudet.registration.block_cache as bc
    import cloudet.registration.scans as scans_mod
    from cloudet.ui.review_panel import ReviewPanel

    monkeypatch.setattr(scans_mod, "scan_cloud_path", lambda root, scan: tmp_path / f"{scan}.ply")
    seen = []

    def slow(root, scan, path, should_stop=None, **k):
        while not should_stop():
            time.sleep(0.01)
        seen.append(("stopped", scan))
        return None

    monkeypatch.setattr(bc, "build_blocks", slow)
    win = _Win()
    win.project_root = tmp_path / "one"
    panel = ReviewPanel(win)
    panel._check_project()
    panel._queue_blocks(tmp_path, ["a", "b"])
    assert panel._blocks_worker is not None and len(panel._blocks_queue) == 1
    win.project_root = tmp_path / "two"
    panel._check_project()  # another project: the queue goes, the running build stops
    _wait(qapp, panel)
    assert seen == [("stopped", "a")]
