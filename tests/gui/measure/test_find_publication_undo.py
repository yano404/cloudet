"""Undo and redo the real Find command while keeping its reusable evidence."""

import numpy as np
import pytest

from cloudet.data.face_acquisition import (
    cached_face_acquisition_path, confirmed_acquisition_path, face_acquisition_path, load_face_acquisition,
)
from cloudet.data.files import track_publications
from cloudet.data.operations.operation_history import FIND_ACTION, operation_history_path, read_operation_history
from cloudet.data.project_updates import ProjectEdit
from cloudet.data.survey.paths import result_path
from cloudet.gui.common import render_surface
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import run_survey
from tests.support.register_testbed import open_window
from tests.support.survey_testbed import photogrammetry_search_project


@pytest.mark.parametrize("damage", ["confirmation", "scalar points", "truncated ZIP"])
def test_first_find_undo_preserves_evidence(tmp_path, qtbot, monkeypatch, damage):
    def unavailable(*args, **kwargs):
        raise OSError("3D unavailable")

    attempts = []
    restore = ProjectEdit.restore_records

    def track_restore(edit, **kwargs):
        with track_publications(lambda _source, destination: attempts.append(destination)):
            return restore(edit, **kwargs)

    monkeypatch.setattr(render_surface, "create_render_view", unavailable)
    monkeypatch.setattr(ProjectEdit, "restore_records", track_restore)
    root = tmp_path
    photogrammetry_search_project(root)
    run_survey(root)
    active = face_acquisition_path(root, "placed")
    history = operation_history_path(root)
    measure = result_path(root, "placed")
    before = measure.read_bytes()
    assert not active.exists() and not history.exists()
    assert not load_active_survey(root).face("top").sources

    with open_window(qtbot, root) as window:
        window.set_workspace("measure")
        page = window.measure_page
        undo = window.edit_history
        qtbot.waitUntil(page.stages.find.isEnabled, timeout=15_000)
        page.stages.find.click()
        qtbot.waitUntil(lambda: undo.action.isEnabled() and not page.face_search.running
                        and not window.job_queue.sequence.busy, timeout=30_000)
        assert undo.stack.count() == undo.stack.index() == 1
        steps = read_operation_history(root).operations
        assert steps[-1].kind == FIND_ACTION and steps[-1].targets == ("top",)
        survey = load_active_survey(root)
        assert survey.is_current and survey.face("top").sources
        current = load_face_acquisition(root, "placed")
        assert current.faces["top"].scans == ("first", "second")
        confirmed = confirmed_acquisition_path(root, current.solution, current.result_key)
        retained = cached_face_acquisition_path(root, current.solution, current.result_key)
        attachments = {active.parent / source.attachment.file for source in current.faces["top"].sources}
        assert attachments and all(path.is_file() for path in attachments)
        evidence = {path: path.read_bytes() for path in (confirmed, retained, *attachments)}
        saved = tuple(path.read_bytes() for path in (active, history, measure))

        def wait_for_restore(message):
            qtbot.waitUntil(lambda: message in window.status_message(workspace="measure")
                            and not window.job_queue.sequence.busy, timeout=30_000)

        undo.action.trigger()
        wait_for_restore("Undid")
        assert undo.stack.index() == 0
        assert not active.exists() and not history.exists() and measure.read_bytes() == before
        assert {path: path.read_bytes() for path in evidence} == evidence
        assert load_active_survey(root).is_current and not load_active_survey(root).face("top").sources

        undo.redo_action.trigger()
        wait_for_restore("Redid")
        assert undo.stack.index() == 1 and load_active_survey(root).is_current
        assert tuple(path.read_bytes() for path in (active, history, measure)) == saved
        assert {path: path.read_bytes() for path in evidence} == evidence

        undo.action.trigger()
        wait_for_restore("Undid")
        if damage == "confirmation":
            confirmed.write_bytes(evidence[confirmed] + b"\n")
            reason = confirmed.name
        elif damage == "scalar points":
            np.save(min(attachments), np.array(7, dtype=np.int64))
            reason = "a pick's region is vertex numbers"
        else:
            min(attachments).write_bytes(b"PK\x03\x04")
            reason = "could not read the Pick region as a single NumPy array"
        attempts.clear()
        undo.redo_action.trigger()
        wait_for_restore("Could not restore")
        assert reason in window.status_message(workspace="measure")
        assert not attempts and undo.stack.count() == 0 and not undo.redo_action.isEnabled()
        assert not active.exists() and not history.exists() and measure.read_bytes() == before
