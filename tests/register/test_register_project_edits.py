from __future__ import annotations

import json
import pytest

pytest.importorskip("PySide6")

from cloudet.data.formats import TRANSFORMS, store_payload
from tests.support.photo_testbed import project_walls, qapp, sample_edges, write_photo_project
from tests.support.project_records import read_project_json
from tests.support.window_actions import wait_for_result
from tests.support.photo_testbed import make_photo_window
from tests.support.register_view_testbed import window


def test_reference_save_keeps_new_cones(tmp_path):
    """A save of the reference points never drops cones another window saved meanwhile."""
    from cloudet.data.markers import ChangedMeanwhile
    from cloudet.register.reference_points import load_reference_points, save_reference_points
    from cloudet.data.markers import MarkerSet, Observation, load_markers, save_markers

    write_photo_project(tmp_path)
    st = load_reference_points(tmp_path)  # this window reads
    ms = load_markers(tmp_path)  # another window saves a cone meanwhile
    save_markers(tmp_path, MarkerSet(ms.observations + [Observation("scan_1", "T2", (5.0, 5.0, 5.0))],
                                     sigma_mm=ms.sigma_mm))
    with pytest.raises(ChangedMeanwhile):
        save_reference_points(tmp_path, st.references, based_on=st.based_on)
    assert "T2" in {o.marker for o in load_markers(tmp_path).observations}  # nothing written
    again = load_reference_points(tmp_path)
    save_reference_points(tmp_path, again.references, based_on=again.based_on)  # read again: saved
    assert "T2" in {o.marker for o in load_markers(tmp_path).observations}


@pytest.mark.rendering
def test_reference_save_rejects_stale_read(window):
    """The window saves reference points only over what it read."""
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


@pytest.fixture
def positions_with_an_external_adjustment(window):
    panes = window.register_panes
    panes.tabs.setCurrentWidget(panes.scans_tab.page)
    assert panes.scans_tab.items[("scan_1", ("scan_1", "scan_2"))].siblingAtColumn(1).data().startswith("✓")
    record = window.project_state.view.root / "registration" / "transforms.json"
    document = read_project_json(record)
    document["edges"][0].update(used=False, reason="excluded: by the other window")
    document["created"] = "2026-12-02T09:00:00+00:00"
    store_payload(record, TRANSFORMS, document)
    panes.tabs.setCurrentWidget(panes.objects_tab.page)
    panes.tabs.setCurrentWidget(panes.scans_tab.page)
    return panes.scans_tab


@pytest.mark.rendering
def test_keeps_solution_until_reopen(window, positions_with_an_external_adjustment, make_photo_window):
    """Changing tabs preserves the open adjustment until the project is opened again."""
    position_key = ("scan_1", ("scan_1", "scan_2"))
    assert positions_with_an_external_adjustment.items[position_key].siblingAtColumn(1).data() == "✓ · 0.3"
    assert window.project_state.view.registration["edges"][0]["used"]
    assert window.close()

    reopened = make_photo_window()
    panes = reopened.register_panes
    panes.tabs.setCurrentWidget(panes.scans_tab.page)
    positions = panes.scans_tab
    assert positions.items[position_key].siblingAtColumn(1).data() == "✓"
    assert "1 treated otherwise by the solution shown" in positions.summary.text()
    assert "2026-12-02" in reopened.solution_label.text()


@pytest.mark.rendering
def test_overlap_compute_reads_settings(qtbot, window, monkeypatch,
                                                      positions_with_an_external_adjustment):
    """Computing overlaps reads current project settings."""
    from dataclasses import replace

    from cloudet.data.settings import load_settings, save_settings
    from cloudet.register import overlaps

    root = window.project_state.view.root
    settings = load_settings(root)
    save_settings(root, replace(settings, registration=replace(settings.registration, voxel_mm=4.0)))
    seen = []

    def compute(_root, parameters, **options):
        seen.append(parameters.voxel_mm)
        return sample_edges({("scan_1", "scan_2"): (20, 9000)})

    monkeypatch.setattr(overlaps, "compute_edges", compute)
    positions = positions_with_an_external_adjustment
    positions.compute()
    wait_for_result(qtbot, lambda: positions.worker is None, timeout=30_000)
    assert seen == [4.0]


@pytest.mark.rendering
def test_close_waits_for_workers(qapp, tmp_path, qtbot):
    """Closing the window waits for its workers."""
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
def test_opening_legacy_keeps_records(qapp, tmp_path):
    """Opening a legacy project leaves its records unchanged."""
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
        return {path.relative_to(project): (path.stat().st_mtime_ns, path.read_bytes())
                for path in project.rglob("*") if path.is_file()}

    before = snapshot()
    window = ProjectWindow(project)
    try:
        assert not window.files.read_only
        scans = window.project_state.view.scans
        assert list(scans) == []
        problems = window.project_state.view.read_problems
        assert "cloudet migrate" in problems["scans.json"].original
        assert not window.actions.errors
    finally:
        window.close()
    assert snapshot() == before
