"""Exercise Review cache preparation through Compute overlaps."""

from dataclasses import replace
from threading import Event

import pytest

from PySide6.QtWidgets import QMessageBox

from cloudet.data import block_cache
from cloudet.data.settings import load_settings, save_settings
from cloudet.gui.common.jobs import Job
from cloudet.register import overlaps
from tests.support.register_testbed import open_window, root
from tests.support.window_actions import tab


pytestmark = pytest.mark.rendering


def _configure(root):
    settings = load_settings(root)
    parameters = replace(settings.registration, use_edges=True, min_overlap_points=500, min_blocks=3,
                         min_inliers=400, icp_block_mm=50.0)
    save_settings(root, replace(settings, registration=parameters))


def test_overlap_failure_reenables_compute(root, qtbot, monkeypatch, ui_errors):
    _configure(root)

    def fail(*args, **kwargs):
        raise TypeError("cannot prepare overlap")

    with open_window(qtbot, root) as window:
        window.actions.raise_errors = False
        tab(window.register_panes.tabs, "Positions")
        with monkeypatch.context() as faults:
            faults.setattr(overlaps, "compute_edges", fail)
            window.register_panes.scans_tab.compute_btn.click()
            qtbot.waitUntil(window.register_panes.scans_tab.compute_btn.isEnabled)
        ui_errors.expect("overlaps", TypeError)
        assert window.actions.errors == ["overlaps not computed: cannot prepare overlap"]
        window.actions.errors.clear()
        for box in window.findChildren(QMessageBox):
            box.close()
        window.register_panes.scans_tab.compute_btn.click()
        qtbot.waitUntil(window.register_panes.scans_tab.compute_btn.isEnabled, timeout=120_000)
        assert overlaps.load_edges(root).records


def test_close_cancels_pending_block_build(root, qtbot, monkeypatch):
    """Closing stops the pending block build."""
    _configure(root)
    started, release = Event(), Event()
    requested = []
    stopped = []
    original_stop = Job.stop
    build_blocks = block_cache.build_blocks

    def block_first(project, scan, path, *, should_stop):
        requested.append(scan)
        started.set()
        assert release.wait(10), "window never stopped the overlap job"
        stopped.append(should_stop())
        return build_blocks(project, scan, path, should_stop=should_stop)

    block_first.__wrapped__ = block_cache.build_blocks

    def stop_and_release(worker):
        original_stop(worker)
        release.set()

    monkeypatch.setattr(block_cache, "build_blocks", block_first)
    monkeypatch.setattr(Job, "stop", stop_and_release)
    with open_window(qtbot, root) as window:
        tab(window.register_panes.tabs, "Positions")
        window.register_panes.scans_tab.compute_btn.click()
        try:
            qtbot.waitUntil(started.is_set, timeout=120_000)
        except Exception:
            release.set()
            raise
        assert window.close()
    assert len(requested) == 1 and stopped == [True]
    assert not list(block_cache.blocks_dir(root, requested[0]).glob("*.npy"))
