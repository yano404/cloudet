"""The new window's Mark model (cloudet/app2/mark_model.py: the old window's Mark computations, no Qt) on a small
project: two scans of one wall with two stickers each. Its screens are not in the new window for now (Mark: the old
window)."""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _sticker_edge(rng, cx, cy, z, n=1500):
    t = rng.uniform(0, 2 * np.pi, n)
    r = 10.16 + rng.normal(0, 0.02, n)
    return np.c_[cx + r * np.cos(t), cy + r * np.sin(t), z + rng.normal(0, 0.01, n)]


def _wall(rng, shift=(0.0, 0.0, 0.0)):
    """A plane z = 0 with two stickers (0.31 mm high, Φ 20.32 mm), in a scan's own frame moved by ``shift``."""
    n = 120 * 120 * 12
    xy = rng.uniform(-60, 60, (n, 2))
    z = rng.normal(0, 0.015, n)
    keep = np.ones(n, bool)
    edges = []
    for cx, cy in ((-25, -20), (25, 18)):
        inside = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) < 10.16
        z[inside] += 0.31
        keep &= ~inside | (rng.random(n) < 0.3)
        edges.append(_sticker_edge(rng, cx, cy, 0.0))
    return np.vstack([np.c_[xy[keep], z[keep]], *edges]) + np.asarray(shift)


@pytest.fixture
def project(tmp_path):
    from cloudet.core.plyio import write_ply_xyz
    from cloudet.registration import Scan, ScanSet, save_scans

    rng = np.random.default_rng(2)
    root = tmp_path / "mark"
    (root / "ply").mkdir(parents=True)
    write_ply_xyz(root / "ply" / "a.ply", _wall(rng))
    write_ply_xyz(root / "ply" / "b.ply", _wall(rng, (0.4, 0.0, 0.0)))
    save_scans(root, ScanSet([Scan("a", "ply/a.ply", fixed=True), Scan("b", "ply/b.ply")]))
    return root


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _wait(qapp, w, timeout=120):
    t0 = time.time()
    while w.jobs:
        qapp.processEvents()
        assert time.time() - t0 < timeout
        time.sleep(0.01)
    for _ in range(3):
        qapp.processEvents()


def test_a_pick_computed_on_another_opening_is_refused_and_leaves_no_index(project, qapp):
    from cloudet.app2.mark_model import MarkError, MarkSession
    from cloudet.project import load_settings

    s = MarkSession(project, load_settings(project))
    s.open_scan("a", s.read_cloud("a"))
    snap = s.snapshot()
    s.open_scan("b", s.read_cloud("b"))
    picked = s.pick_compute(np.array([0.0, 0.0, 0.0]), snap)  # computed on a's cloud (off the UI thread)
    with pytest.raises(MarkError, match="another scan"):
        s.pick_store(picked)
    assert s.grid is None and not s.groups("b")  # a's index never kept for b



def test_the_model_runs_pick_detect_measure_and_save_and_names_follow_a_second_scan(project):
    from cloudet.app2.mark_model import MarkSession
    from cloudet.core.plyio import read_ply_xyz
    from cloudet.project import load_settings
    from cloudet.project.osfiles import glob_files
    from cloudet.registration.markers import load_markers

    s = MarkSession(project, load_settings(project))
    for sid in ("a", "b"):
        s.open_scan(sid, s.read_cloud(sid))
        gid = s.pick_face(np.array([0.0, 0.0, 0.0]))
        entries, missed = s.detect(gid)
        assert len(entries) == 2 and not missed
        s.store(gid, entries, replace=False)
        edits, unmeasurable = s.measure()
        s.apply_measure(edits)
        assert not unmeasurable
    assert s.dirty_sids() == ["a", "b"] and s.open_sid == "b"
    g_a = s.model.groups("a")[0]
    saved, text = s.save()
    assert saved == ["a", "b"] and "stickers written" in text
    ply = sorted(glob_files(project / "scans" / "a" / "groups", "group_000*.ply"))
    assert np.allclose(read_ply_xyz(ply[0]), read_ply_xyz(project / "ply" / "a.ply")[g_a.indices])  # a's own points
    names = {(o.scan, o.marker) for o in load_markers(project).observations if o.kind == "sticker"}
    assert {m for sc, m in names if sc == "b"} == {m for sc, m in names if sc == "a"} and len(names) == 4
