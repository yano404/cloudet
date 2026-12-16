"""Apply name rules through the Register worker and its existing Undo capture."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event, current_thread
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QDialog

from cloudet.data import cloud_identity
from cloudet.data.object_storage import load_objects, objects_path, save_objects
from cloudet.data.objects import Objects
from cloudet.data.operations.operation_history import operation_history_path, read_operation_history
from cloudet.data.photo_edits import photogrammetry_digest
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, save_photogrammetry
from cloudet.data.settings import load_settings, save_settings
from cloudet.gui.common.objects_model import ObjectsModel
from cloudet.gui.project_catalogue import ProjectCatalogue
from cloudet.gui.project_state import ProjectState
from cloudet.gui.register.name_rules import NameRulesEditor
from cloudet.gui.register.name_rules_dialog import NameRulesDialog
from tests.register.test_register_object_edit_work import _EditWindow, registered_clouds
from tests.support.project_records import sample_name_rules


_MARKERS = ("ZBL1D21", "ZBOXL11")


@pytest.fixture(scope="module")
def rules_app():
    """Use Qt widgets without showing a native window or creating a renderer."""
    return QApplication.instance() or QApplication([])


def _save_points(root, names=_MARKERS):
    points = PhotoSet([PhotoPoint(name, (i, 0., 0.)) for i, name in enumerate(names)])
    save_photogrammetry(root, points)
    return points


class _RulesWindow(_EditWindow):
    def __init__(self, root, photo):
        super().__init__(root)
        self.project_state = ProjectState()
        self.project_state.open(root)
        self.project_state.update(settings=load_settings(root), catalogue=ProjectCatalogue(
            objects=load_objects(root), photo=photo, photo_digest=photogrammetry_digest(root)))
        self.objects_model = ObjectsModel(self.project_state, lambda _: "#000000")
        self.name_rules = NameRulesEditor(self)
        self.refreshed = []
        self.failures = []
        self.register_panes = SimpleNamespace(objects_tab=SimpleNamespace(
            refresh_commands=lambda: self.refreshed.append(current_thread())))
        self.job_queue = SimpleNamespace(sequence=SimpleNamespace(report_failure=lambda *event: self.failures.append(event)))

    def guard(self, operation):
        return self.actions.run(lambda: self.perform(operation))

    def edit_rules(self, proposed):
        editor = self.name_rules
        dialog = editor.dialog = NameRulesDialog(
            None, self.project_state.view.settings, self.objects_model, editor._photo_names(),
            apply_rules=lambda before, after: editor._rules_applied(dialog, before, after))
        dialog.finished.connect(lambda _: editor._dialog_finished(dialog))
        dialog.fill(proposed)
        return dialog


def _project_records(root):
    paths = (root / "settings.json", objects_path(root), operation_history_path(root))
    return tuple(path.read_bytes() if path.is_file() else None for path in paths)


def test_saved_rule_assignments_hash_clouds_on_worker_and_zero_assignments_do_not_write(registered_clouds, rules_app, monkeypatch):
    root = registered_clouds
    save_settings(root, replace(load_settings(root), name_rules=sample_name_rules()))
    window = _RulesWindow(root, _save_points(root))
    before = _project_records(root)
    hashes = []
    entered, resume = Event(), Event()
    digest = cloud_identity.file_digest
    foreground = current_thread()

    def track_hash(path, **options):
        if path.suffix == ".ply":
            hashes.append((path.name, current_thread()))
            entered.set()
            assert resume.wait(5.)
        return digest(path, **options)

    monkeypatch.setattr(cloud_identity, "file_digest", track_hash)
    with ThreadPoolExecutor(max_workers=1) as worker:
        assert window.guard(window.name_rules.create_from_names)
        assert not hashes and before == _project_records(root)
        future = worker.submit(window.job)
        try:
            assert entered.wait(5.)
            assert not window.guard(window.name_rules.create_from_names)
            assert not window.undo and not window.refreshed
        finally:
            resume.set()
        window.finish(future)
        assert [name for name, _ in hashes] == ["a.ply", "b.ply"]
        assert all(thread is not foreground for _, thread in hashes)
        assert window.refreshed == [foreground]
        objects = window.project_state.view.catalogue.objects
        assert objects.face_of_photo(_MARKERS[0]).name == "downstream flange"
        assert objects.face_of_photo(_MARKERS[1]).name == "left"
        assert read_operation_history(root).operations[-1].values["survey_inputs"][0]["placed_scans"] == ["a", "b"]
        edit, = window.undo
        after = _project_records(root)
        assert before[0] == after[0]
        edit.restore_records(undo=True)
        assert _project_records(root) == before
        edit.restore_records(undo=False)
        assert _project_records(root) == after
        window.project_state.publish_objects(load_objects(root))

        hashes.clear()
        assert window.guard(window.name_rules.create_from_names)
        window.finish(worker.submit(window.job))
    assert not hashes and window.undo == [edit] and _project_records(root) == after
    assert "0 marker assignments" in window.messages[-1][1]
    assert all(thread is foreground for thread, _ in window.messages)


@pytest.mark.parametrize("matches", [True, False])
def test_dialog_applies_settings_and_available_assignments_in_one_undo(tmp_path, rules_app, matches):
    root = tmp_path
    window = _RulesWindow(root, _save_points(root, _MARKERS if matches else ("unknown",)))
    dialog = window.edit_rules(sample_name_rules())
    external = load_settings(root)
    save_settings(root, replace(external, rules=replace(external.rules, pick_angle_mrad=4)))
    before = _project_records(root)
    completed = []
    dialog.finished.connect(completed.append)
    dialog.accept()
    assert window.name_rules.dialog is dialog and not dialog.apply_button.isEnabled() and not completed
    queued = window.job
    dialog.accept()
    assert window.job is queued and _project_records(root) == before

    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(window.job)
        future.result(timeout=10)
        assert window.name_rules.dialog is dialog and not completed
        window.finish(future)

    assert completed == [QDialog.Accepted] and window.name_rules.dialog is None
    assert dialog.settings == window.project_state.view.settings == load_settings(root)
    assert dialog.settings.name_rules == sample_name_rules() and dialog.settings.rules.pick_angle_mrad == 4
    objects = load_objects(root)
    assert (objects is not None) == matches
    if matches:
        assert all(objects.face_of_photo(name) is not None for name in _MARKERS)
    else:
        assert "0 marker assignments" in window.messages[-1][1]
    edit, = window.undo
    written = _project_records(root)
    assert (objects_path(root) in edit.changed_paths) == matches
    edit.restore_records(undo=True)
    assert _project_records(root) == before
    edit.restore_records(undo=False)
    assert _project_records(root) == written


@pytest.mark.parametrize("edited", [True, False])
def test_changed_disk_rules_never_apply_an_obsolete_dialog_preview(tmp_path, rules_app, edited):
    root = tmp_path
    shown = sample_name_rules()
    old_pattern = replace(shown, pattern="Z{sym}-{face}{num}")
    external = replace(shown, pattern="K{sym}{face}{num}")
    save_settings(root, replace(load_settings(root), name_rules=shown))
    window = _RulesWindow(root, _save_points(root))
    dialog = window.edit_rules(old_pattern if edited else shown)
    save_settings(root, replace(load_settings(root), name_rules=external))
    before = _project_records(root)

    dialog.accept()
    with ThreadPoolExecutor(max_workers=1) as worker:
        window.finish(worker.submit(window.job))

    assert window.name_rules.dialog is dialog and dialog.apply_button.isEnabled() and dialog.result() != QDialog.Accepted
    assert before == _project_records(root) and not window.undo
    assert "changed in another window" in window.messages[-1][1]


@pytest.mark.parametrize("changed", ["photogrammetry", "catalogue"])
def test_settings_commit_is_reported_and_undoable_when_assignments_refuse_stale_input(tmp_path, rules_app, changed):
    root = tmp_path
    window = _RulesWindow(root, _save_points(root))
    dialog = window.edit_rules(sample_name_rules())
    if changed == "photogrammetry":
        new_photo = _save_points(root, (*_MARKERS, "unmatched"))
        reason = "photogrammetry points changed"
    else:
        save_objects(root, Objects())
        reason = "object list changed"
    before = _project_records(root)

    dialog.accept()
    with ThreadPoolExecutor(max_workers=1) as worker:
        window.finish(worker.submit(window.job))
        assert window.name_rules.dialog is dialog and dialog.apply_button.isEnabled() and dialog.result() != QDialog.Accepted
        assert dialog.settings == window.project_state.view.settings == load_settings(root)
        assert dialog.settings.name_rules == sample_name_rules()
        assert reason in window.messages[-1][1] and reason in window.failures[0][1]
        assert _project_records(root)[1] == before[1]
        edit, = window.undo
        assert root / "settings.json" in edit.changed_paths and objects_path(root) not in edit.changed_paths
        after = _project_records(root)
        edit.restore_records(undo=True)
        assert _project_records(root) == before
        edit.restore_records(undo=False)
        assert _project_records(root) == after

        if changed == "photogrammetry":
            window.project_state.revise_catalogue(photo=new_photo, photo_digest=photogrammetry_digest(root))
        else:
            window.project_state.publish_objects(load_objects(root))
        dialog.accept()
        window.finish(worker.submit(window.job))
    assert dialog.result() == QDialog.Accepted and window.name_rules.dialog is None
    assert len(window.undo) == 2 and root / "settings.json" not in window.undo[-1].changed_paths
    assert all(load_objects(root).face_of_photo(name) is not None for name in _MARKERS)


def test_opening_another_project_does_not_deliver_completion_to_its_dialog(tmp_path, rules_app):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    window = _RulesWindow(first, _save_points(first))
    dialog = window.edit_rules(sample_name_rules())
    dialog.accept()
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(window.job)
        future.result(timeout=10)
        window.project_state.open(second)
        window.root = second
        assert window.name_rules.dialog is None
        other = window.edit_rules(sample_name_rules())
        window.finish(future)
    assert window.name_rules.dialog is other and other.result() != QDialog.Accepted and other.apply_button.isEnabled()
    assert not window.undo and not window.refreshed and not load_settings(second).name_rules.configured
    assert load_settings(first).name_rules.configured and load_objects(first).face_of_photo(_MARKERS[0])


def test_delayed_completion_keeps_the_new_dialog_open_in_the_same_project(tmp_path, rules_app):
    root = tmp_path
    window = _RulesWindow(root, _save_points(root))
    original = window.edit_rules(sample_name_rules())
    original.accept()
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(window.job)
        original.reject()
        proposed = replace(sample_name_rules(), pattern="Z{sym}-{face}{num}")
        replacement = window.edit_rules(proposed)
        window.finish(future)
    assert original.result() == QDialog.Rejected
    assert window.name_rules.dialog is replacement and replacement.result() != QDialog.Accepted
    assert replacement.read_names() == proposed and replacement.apply_button.isEnabled()
    assert window.project_state.view.settings.name_rules == sample_name_rules()
    assert len(window.undo) == 1
