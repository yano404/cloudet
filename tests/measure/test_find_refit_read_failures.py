"""Automatic fitting stops when the active Find cannot be checked."""

from types import SimpleNamespace

import pytest

from cloudet.data import face_acquisition as acquisition_file
from cloudet.data.operations import operation_history as history_file
from cloudet.data.records import write_record
from cloudet.data.survey.paths import result_path
from cloudet.measure import measure_records, survey_workflow
from cloudet.surfaces.catalogue_edits import edit_objects
from tests.measure.test_find_result_selection import saved_selection, select_retained
from tests.support.survey_testbed import picked_project


@pytest.mark.parametrize("entry", ["reopen", "switch before saving"])
@pytest.mark.parametrize("reader", ["history", "acquisition"])
@pytest.mark.parametrize("fault", ["one read", "repeated selection reads", "persistent file error"])
def test_failed_find_check_never_publishes_an_automatic_fit(saved_selection, monkeypatch, entry, reader, fault):
    root, _, current, solution, key = saved_selection
    acquire = acquisition_file.face_acquisition_path(root, solution)
    history = history_file.operation_history_path(root)
    result = result_path(root, solution)
    paths = (acquire, history, result)
    selected = []
    errors = []
    auto_find = []

    def select_valid_find():
        selection = select_retained((root, history_file.read_operation_history(root), current, solution, key))
        assert selection.record.is_current
        selected.append(tuple(path.read_bytes() for path in paths))

    if reader == "history":
        module, file, name = history_file, history, "read_operation_history"
        reason = "Operation history could not be read."
    else:
        module, file, name = acquisition_file, acquire, "read_acquisition_index"
        reason = "Saved Find results could not be read."

    def fail_read():
        if selected and (fault != "one read" or not errors):
            errors.append((reader, fault))
            raise PermissionError("the selected record cannot be read")

    with monkeypatch.context() as patch:
        if fault == "persistent file error":
            read_record = module.read_record

            def read(path, *args, **kwargs):
                if path == file:
                    fail_read()
                return read_record(path, *args, **kwargs)

            patch.setattr(module, "read_record", read)
        else:
            original = getattr(measure_records, name)

            def read(*args, **kwargs):
                fail_read()
                return original(*args, **kwargs)

            patch.setattr(measure_records, name, read)

        def forbid_fit(*args, **kwargs):
            pytest.fail("the unreadable Find selection reached automatic fitting")

        patch.setattr(survey_workflow, "run_survey", forbid_fit)
        if entry == "reopen":
            select_valid_find()
            state = survey_workflow.refit_stale_survey(root, solution)
        else:
            edit_objects(root, "rename face", "top", "Another name", workspace="measure")
            find = survey_workflow.find_faces

            def before_final_confirmation(*args, **kwargs):
                auto_find.append(True)
                before_find = tuple(path.read_bytes() for path in paths)
                checked = find(*args, **kwargs)
                assert tuple(path.read_bytes() for path in paths) == before_find
                select_valid_find()
                return checked

            patch.setattr(survey_workflow, "find_faces", before_final_confirmation)
            state = survey_workflow.refit_switched_survey(root, solution)

    assert len(selected) == 1 and tuple(path.read_bytes() for path in paths) == selected[0]
    assert auto_find == ([True] if entry == "switch before saving" else [])
    assert errors == [(reader, fault)]
    assert state.refit_block == reason and state.record is not None and not state.record.is_current
    assert measure_records.read_active_survey(root).refit_block != reason


@pytest.mark.parametrize("reader", ["read_operation_history", "read_acquisition_index"])
def test_switch_never_starts_automatic_find_if_its_first_selection_read_fails(saved_selection, monkeypatch, reader):
    root, _, _, solution, _ = saved_selection
    edit_objects(root, "rename face", "top", "Changed with a verified key", workspace="measure")
    locate = (acquisition_file.face_acquisition_path(root, solution), history_file.operation_history_path(root))
    result = result_path(root, solution)
    before = tuple(path.read_bytes() for path in (*locate, result))

    with monkeypatch.context() as patch:
        def unreadable(*_args, **_options):
            raise OSError("first selection read failed")

        def forbid_find(*_args, **_options):
            pytest.fail("the unreadable selection reached automatic Find")

        patch.setattr(measure_records, reader, unreadable)
        patch.setattr(survey_workflow, "find_faces", forbid_find)
        refused = survey_workflow.refit_switched_survey(root, solution)
        assert refused.refit_block and not refused.record.is_current
        assert tuple(path.read_bytes() for path in (*locate, result)) == before

    recovered = survey_workflow.refit_switched_survey(root, solution)
    assert not recovered.refit_block and recovered.record.is_current
    assert tuple(path.read_bytes() for path in locate) == before[:2]
    assert result.read_bytes() != before[-1]


def test_no_prior_find_or_history_is_normal_for_automatic_fit(tmp_path):
    root = tmp_path
    picked_project(root)
    assert not history_file.operation_history_path(root).exists()
    assert not acquisition_file.face_acquisition_path(root, "scan-scan").exists()
    state = measure_records.read_active_survey(root)
    assert state.record is None and not state.refit_block

    fitted = survey_workflow.refit_switched_survey(root, "scan-scan")

    assert fitted.record.is_current and not fitted.refit_block and fitted.record.face("front").plane is not None


def test_malformed_existing_index_is_distinct_from_an_uncreated_acquisition(tmp_path):
    root = tmp_path
    picked_project(root)
    path = acquisition_file.face_acquisition_path(root, "scan-scan")
    write_record(path, acquisition_file.FACE_ACQUISITION, {"solution": "scan-scan", "faces": []}, root=root)
    before = path.read_bytes()

    refused = survey_workflow.refit_switched_survey(root, "scan-scan")

    assert refused.record is None and refused.refit_block == "Saved Find results could not be read."
    assert path.read_bytes() == before and not result_path(root, "scan-scan").exists()


@pytest.mark.parametrize("entry", ["read", "stale work done", "switch work done"])
def test_showing_a_failed_check_does_not_offer_find_or_retry(entry):
    pytest.importorskip("PySide6")
    from cloudet.gui.measure.face_details import FaceDetails

    messages, notices = [], []
    view = FaceDetails.__new__(FaceDetails)
    view.window = SimpleNamespace(files=SimpleNamespace(read_only=False), status=lambda msg, **_: messages.append(msg))
    view.show_record = lambda record: None
    view._note_solution_change = notices.append
    view._switch_from = "other"
    view.retained = object()
    error = "Operation history could not be read."
    state = measure_records.ActiveSurvey(None, error)
    worker = SimpleNamespace(error=None, result=state)

    if entry == "read":
        view._record_done(SimpleNamespace(selection=(None, "active", False, None, True)), worker)
    elif entry == "stale work done":
        steps = view._refit_stale_steps(None, "active")
        next(steps)
        with pytest.raises(StopIteration):
            steps.send(state)
    else:
        view._switched(SimpleNamespace(selection=(None, "active", "other", "Switch", None)), worker)

    assert messages == [error] and notices == [""] and view._switch_from is None and view.retained is None
