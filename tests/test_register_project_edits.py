from __future__ import annotations

import json
import pytest

pytest.importorskip("PySide6")

from photo_testbed import project_walls, qapp, sample_edges, write_photo_project
from support import read_project_json
from window_actions import wait_for_result
from photo_testbed import make_photo_window
from register_view_testbed import window


def test_a_save_of_the_reference_points_never_drops_cones_another_window_saved_meanwhile(tmp_path):
    from cloudet.data.markers import ChangedMeanwhile
    from cloudet.register.reference_points import load_reference_points, save_reference_points
    from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers

    write_photo_project(tmp_path)
    st = load_reference_points(tmp_path)  # this window reads
    ms = load_markers(tmp_path)  # the old window's Mark saves a cone T2 meanwhile
    save_markers(tmp_path, MarkerSet(ms.observations + [Observation("scan_1", "T2", (5.0, 5.0, 5.0))],
                                     sigma_mm=ms.sigma_mm))
    with pytest.raises(ChangedMeanwhile):
        save_reference_points(tmp_path, st.references, based_on=st.based_on)
    assert "T2" in {o.marker for o in load_markers(tmp_path).observations}  # nothing written
    again = load_reference_points(tmp_path)
    save_reference_points(tmp_path, again.references, based_on=again.based_on)  # read again: saved
    assert "T2" in {o.marker for o in load_markers(tmp_path).observations}


@pytest.mark.rendering
def test_the_window_saves_reference_points_only_over_what_it_read(window):
    from cloudet.gui.register.table_dialog import TableDialog
    from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers
    from cloudet.gui.common.errors import UserError

    w = window
    dlg = TableDialog(w, w.register_panes.inputs, "cones")
    rows = dlg.cones.rows()
    rows[0]["x"] = "1.5"
    dlg.cones.set_rows(rows)
    ms = load_markers(w.project_state.view.root)
    save_markers(w.project_state.view.root, MarkerSet(ms.observations + [Observation("scan_2", "T2", (5.0, 5.0, 5.0))],
                                           sigma_mm=ms.sigma_mm))
    with pytest.raises(UserError, match="changed since"):
        dlg.save()
    assert "T2" in {o.marker for o in load_markers(w.project_state.view.root).observations}  # the other window's cone kept


@pytest.mark.rendering
def test_the_window_reads_the_project_again_when_a_tab_is_shown_and_before_an_action(qtbot, window, qapp, monkeypatch):
    from cloudet.data.settings import load_settings, save_settings
    from cloudet.register import overlaps as edges_mod

    w = window
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    assert w.register_panes.scans_tab.items[("scan_1", ("scan_1", "scan_2"))].text(1).startswith("✓")
    p = w.project_state.view.root / "registration" / "transforms.json"
    doc = read_project_json(p)  # the old window adjusts without the overlap
    doc["edges"][0].update(used=False, reason="excluded: by the other window")
    doc["created"] = "2026-12-02T09:00:00+00:00"
    p.write_text(json.dumps(doc))
    w.register_panes.tabs.setCurrentWidget(w.register_panes.objects_tab.page)
    w.register_panes.tabs.setCurrentWidget(w.register_panes.scans_tab.page)
    assert w.register_panes.scans_tab.items[("scan_1", ("scan_1", "scan_2"))].text(1) == "✓"  # use and p only
    assert "1 treated otherwise by the solution shown" in w.register_panes.scans_tab.summary.text()  # read again: said in words
    assert "2026-12-02" in w.solution_label.text()
    from dataclasses import replace

    s = load_settings(w.project_state.view.root)  # changed in the old window
    save_settings(w.project_state.view.root, replace(s, registration=replace(s.registration, voxel_mm=4.0)))
    seen = []
    monkeypatch.setattr(edges_mod, "compute_edges", lambda root, params, **kw: seen.append(params.voxel_mm) or
                        sample_edges({("scan_1", "scan_2"): (20, 9000)}))
    w.register_panes.scans_tab.compute()
    wait_for_result(qtbot, lambda: w.register_panes.scans_tab.worker is None, timeout=30_000)
    assert seen == [4.0]


@pytest.mark.rendering
def test_closing_the_window_waits_for_its_workers(qapp, tmp_path, qtbot):
    from threading import Event

    from cloudet.gui.window import ProjectWindow
    from cloudet.gui.common.workers import ComputeWorker

    write_photo_project(tmp_path)
    w = ProjectWindow(tmp_path)
    reading, stopped = Event(), Event()

    def work_until_stopped():
        reading.set()
        assert stopped.wait(15), "the window did not stop its worker"

    worker = ComputeWorker(work_until_stopped, w.register_panes.objects_tab.page)
    worker.stop = stopped.set
    worker.start()
    try:
        qtbot.waitUntil(reading.is_set)
        assert w.close()
        assert stopped.is_set()
        assert worker.isFinished()
        assert worker.error is None
    finally:
        stopped.set()


@pytest.mark.rendering
def test_open_and_close_preserve_legacy_project_records(qapp, tmp_path):
    from cloudet.gui.window import ProjectWindow
    from cloudet.core.plyio import write_ply_xyz

    project = tmp_path / "project"
    project.mkdir()
    write_ply_xyz(project / "a.ply", project_walls(40, 5.0))
    (project / "scans.json").write_text(json.dumps({
        "version": 1, "scans": [{"id": "a", "cloud": "a.ply", "fixed": True, "position": "Base"}],
    }))
    (project / "settings.json").write_text('{"version": 1, "rules": {}}')

    def snapshot():
        return {p.relative_to(project): (p.stat().st_mtime_ns, p.read_bytes())
                for p in project.rglob("*") if p.is_file()}

    before = snapshot()
    w = ProjectWindow(project)
    try:
        assert not w.files.read_only
        by_id = w.project_state.view.scans.get("a").position_id
        assert by_id and w.project_state.view.scans.position_name(by_id) == "Base"
        assert not w.actions.errors
    finally:
        w.close()
    assert snapshot() == before
