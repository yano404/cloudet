"""Read Register notices from real edits without opening a 3D view."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QLabel, QMessageBox

from cloudet.data import photo_edits
from cloudet.data.formats import SOLUTION, store_payload
from cloudet.data.object_storage import load_objects, objects_path
from cloudet.data.operations.operation_history import operation_history_path, read_operation_history
from cloudet.data.photo_matches import MatchPair, MatchResult, Similarity, save_matches
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, load_photogrammetry, save_photogrammetry
from cloudet.data.pose_files import read_pose_snapshot
from cloudet.data.registration_files import ACTIVE_SOLUTION, covariance_path, previous_dir, transforms_path
from cloudet.data.solution_catalogue import measure_solution, rename_solution
from cloudet.data.solutions import load_solutions, solutions_dir
from cloudet.gui import registration_read
from cloudet.gui.common import render_surface
from cloudet.gui.project_selection import FaceKey
from cloudet.gui.register import object_actions
from cloudet.gui.register.solutions import NAME
from cloudet.gui.register.table_dialog import TableDialog
from cloudet.register.results import use_in_measure
from tests.support.register_testbed import open_window
from tests.support.survey_testbed import fixed_adjustment, picked_project
from tests.support.window_actions import button, wait_for_result


@pytest.fixture
def project(tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("3D unavailable")

    monkeypatch.setattr(render_surface, "create_render_view", unavailable)
    picked_project(tmp_path)
    return tmp_path


@pytest.mark.parametrize("name", ["Panel", "  Front  ", None], ids=["renamed", "unchanged", "cancelled"])
def test_object_rename_notice(project, qtbot, monkeypatch, name):
    target = objects_path(project)
    original = target.read_bytes()
    monkeypatch.setattr(object_actions, "ask_text", lambda *args: name)
    with open_window(qtbot, project) as window:
        panes = window.register_panes
        objects = panes.objects_tab
        face = FaceKey("front")
        panes.tabs.setCurrentWidget(objects.page)
        wait_for_result(qtbot, lambda: objects.register_index(face).isValid())
        objects.tree.setCurrentIndex(objects.register_index(face))
        window.status("Ready for rename.", workspace="register")
        button(window, "Rename…").click()
        if name == "Panel":
            wait_for_result(qtbot, lambda: objects.register_index(face).data() == "Panel" and objects.reads.worker is None)
        message = window.status_message(workspace="register")
        if name == "Panel":
            assert message == "rename face: front → Panel"
            assert load_objects(project).face("front").name == "Panel"
        else:
            assert message == "Ready for rename."
            assert target.read_bytes() == original
            assert not operation_history_path(project).exists()


@pytest.mark.parametrize("result", ["save", "cancel", "refuse"])
def test_photo_import_notice(project, qtbot, monkeypatch, result):
    points = PhotoSet([PhotoPoint("P1", (1., 2., 3.))])
    target = save_photogrammetry(project, points, edits=[{"op": "set point", "target": "P1"}])
    matches = save_matches(project, MatchResult(Similarity(np.eye(3), np.zeros(3)), [MatchPair("P1", "M1")], 0.2))
    before = target.read_bytes(), matches.read_bytes()
    source = project / "supplier.csv"
    source.write_text("name,x,y,z\nP2,4,5,6\n", encoding="utf-8")
    replaced = []

    def confirm(dialog):
        summary = dialog.findChild(QLabel).text()
        assert "supplier.csv" in summary and "1 point" in summary
        assert "Save these photogrammetry points, replacing the 1 currently saved?" in summary
        assert "1 recorded hand edit" in summary and "photogrammetry.json" not in summary
        assert target.read_bytes() == before[0]
        if result == "refuse":
            with ThreadPoolExecutor(max_workers=1) as writer:
                writer.submit(save_photogrammetry, project, PhotoSet([PhotoPoint("P3", (7., 8., 9.))])).result()
            replaced.append(target.read_bytes())
        return QDialog.Rejected if result == "cancel" else QDialog.Accepted

    with open_window(qtbot, project) as window:
        table = window.register_panes.table
        table.filter_buttons["photogrammetry"].click()
        monkeypatch.setattr(window.dialogs, "open_file", lambda *args: str(source))
        monkeypatch.setattr(window.dialogs, "run", confirm)
        if result == "refuse":
            window.actions.raise_errors = False
        table.input_buttons["Read file…"][0].click()
        message = window.status_message(workspace="register")
        if result == "refuse":
            warning, = window.findChildren(QMessageBox)
            refusal = "registration/photogrammetry.json changed during confirmation. Read file… again."
            assert warning.text() == refusal
            assert window.actions.errors.pop() == refusal
            assert message == f"error: {refusal}"
            warning.close()
        elif result == "cancel":
            assert message == "Read 1 photogrammetry point · import cancelled"
        else:
            assert message.startswith("Saved 1 photogrammetry point; ") and "Match to stickers" in message
            assert "photogrammetry.json" not in message
            assert load_photogrammetry(project).points == [PhotoPoint("P2", (4., 5., 6.))]
            assert not photo_edits.load_point_edits(project)
            assert window.edit_history.action.text() == "Undo Import photogrammetry"
        assert matches.read_bytes() == before[1]
        if result != "save":
            assert target.read_bytes() == (replaced[0] if replaced else before[0])
            assert not operation_history_path(project).exists()


def test_photo_table_names_frame_and_units(project, qtbot):
    with open_window(qtbot, project) as window:
        dialog = TableDialog(window, window.register_panes.inputs, "photogrammetry")
        qtbot.addWidget(dialog)
        labels = [label.text() for label in dialog.tabs.widget(0).findChildren(QLabel)]
        assert "photogrammetry frame · mm · σ per axis" in labels


@pytest.mark.parametrize("old", [None, ACTIVE_SOLUTION, "s0002"], ids=["none", "uncatalogued", "catalogued"])
def test_solution_switch_retention_notice(project, qtbot, old):
    fixed_adjustment(project, "trial-fit", name="s0001", height=0.2)
    rename_solution(project, "s0001", "Trial fit")
    if old is not None:
        fixed_adjustment(project, "earlier-fit")
        original = transforms_path(project).read_bytes()
    if old == "s0002":
        fixed_adjustment(project, "earlier-fit", name=old)
        rename_solution(project, old, "Earlier fit")

    with open_window(qtbot, project) as window:
        pane = window.register_panes.solutions_tab
        window.register_panes.tabs.setCurrentWidget(pane.page)
        labels = {key: pane.solution_index(key, NAME).data(Qt.DisplayRole) for key in pane.solution_ids}
        for key, label in labels.items():
            assert f"{label} · made" in pane.solution_index(key, NAME).data(Qt.ToolTipRole)
        pane.radios["s0001"].click()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy and measure_solution(project) == "s0001")
        expected = 'Measure now uses "Trial fit".'
        if old is not None:
            expected += f' "{labels[old]}" was kept.'
        assert window.status_message(workspace="register") == expected
        detail = "The previous solution is still available in Solutions." if old is not None else ""
        assert window.statusBar().toolTip() == detail
        previous = previous_dir(project) / "transforms.json"
        if old is not None:
            assert previous.read_bytes() == original
            assert sum(row.extra["adjustment_id"] == "earlier-fit" for row in load_solutions(project)) == 1
        else:
            assert not previous.exists() and len(load_solutions(project)) == 1
        history = operation_history_path(project)
        before = history.read_bytes()
        pane.radios["s0001"].click()
        assert window.status_message(workspace="register") == expected
        assert history.read_bytes() == before


def test_solution_row_uses_the_same_first_record_as_its_pose(project, qtbot):
    fixed_adjustment(project, "used-fit")
    fixed_adjustment(project, "named-fit", name="s0001")
    first, = load_solutions(project)
    later = dict(first.solution_payload(), created="2099-01-01T00:00:00", adjustment_id="misplaced-fit")
    store_payload(solutions_dir(project) / "s0002.json", SOLUTION, later, root=project)
    records = load_solutions(project)
    assert [record.id for record in records] == ["s0001", "s0001"]

    with open_window(qtbot, project) as window:
        pane = window.register_panes.solutions_tab
        pane.sols = records
        pane.solution_ids = ("s0001",)
        rows, selectable = pane._solution_rows(project, ACTIVE_SOLUTION)
        row, = rows
        assert selectable == {"s0001"}
        assert f"made {first.created[:16]}" in row.cells[NAME].tooltip
        assert "2099-01-01" not in row.cells[NAME].tooltip


@pytest.mark.parametrize("fault", ["kept file", "pose read", "covariance read"])
def test_switch_reports_what_could_be_loaded(project, qtbot, monkeypatch, fault):
    fixed_adjustment(project, "earlier-fit")
    fixed_adjustment(project, "earlier-fit", name="s0001")
    fixed_adjustment(project, "trial-fit", name="s0002", height=0.2)
    rename_solution(project, "s0002", "Trial fit")
    active = transforms_path(project), covariance_path(project)
    history = operation_history_path(project)
    before = [path.read_bytes() for path in (*active, history)]
    injected = []

    def fail_once(registration):
        if registration["adjustment_id"] == "trial-fit" and not injected:
            injected.append(fault)
            raise OSError("Could not read the installed record.")

    with open_window(qtbot, project) as window:
        pane = window.register_panes.solutions_tab
        window.register_panes.tabs.setCurrentWidget(pane.page)
        if fault == "kept file":
            covariance_path(project, "s0002").write_bytes(b"unreadable covariance")
        elif fault == "pose read":
            read = registration_read.load_registration

            def load(root):
                document = read(root)
                fail_once(document)
                return document

            monkeypatch.setattr(registration_read, "load_registration", load)
        else:
            read = registration_read.read_saved_centre_sigmas

            def load(root, document, *, name=ACTIVE_SOLUTION):
                sigmas = read(root, document, name=name)
                if name == ACTIVE_SOLUTION:
                    fail_once(document)
                return sigmas

            monkeypatch.setattr(registration_read, "read_saved_centre_sigmas", load)

        pane.radios["s0002"].click()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy and
                        not window.status_message(workspace="register").startswith("Choosing"))
        message = window.status_message(workspace="register")
        work = window.job_queue.activity.result
        view = window.project_state.view
        if fault == "kept file":
            assert message.startswith("Solution could not be changed:") and work.failure is not None
            assert pane.used == "s0001" and view.adjustment_id == "earlier-fit"
            assert [path.read_bytes() for path in (*active, history)] == before
            assert not window.edit_history.action.isEnabled()
            return

        assert injected == [fault] and pane.used == "s0002"
        assert read_pose_snapshot(project).registration["adjustment_id"] == "trial-fit"
        assert [(previous_dir(project) / path.name).read_bytes() for path in active] == before[:2]
        assert window.edit_history.action.text() == "Undo Choose solution"
        if fault == "covariance read":
            assert view.adjustment_id == "trial-fit" and work.failure is None
            assert "Could not read the installed record." in view.read_problems["covariance.npz"].original
            assert not window.files.read_problem()
            assert message == 'Measure now uses "Trial fit". "#s0001" was kept.'
            return

        assert view.adjustment_id == "earlier-fit"
        assert "Could not read the installed record." in view.read_problems["transforms.json"].original
        assert message == ('Saved "Trial fit" for Measure. The displayed solution could not be updated. '
                           'Run Pre-check to read the saved solution again.')
        assert window.statusBar().toolTip() == "Could not read the installed record."
        assert work.failure == "Saved solution could not be displayed"
        assert work.detail == "Could not read the installed record."
        saved = [path.read_bytes() for path in (*active, history)]
        window.register_panes.summary.commands["Pre-check"].trigger()
        wait_for_result(qtbot, lambda: window.project_state.view.adjustment_id == "trial-fit")
        assert "transforms.json" not in window.project_state.view.read_problems
        assert [path.read_bytes() for path in (*active, history)] == saved
        assert window.edit_history.action.text() == "Undo Choose solution"


@pytest.mark.parametrize("fail_read", [False, True], ids=["normal", "failed first display"])
def test_undo_and_redo_sync_the_used_solution(project, qtbot, monkeypatch, fail_read):
    fixed_adjustment(project, "older-fit", height=-0.3)
    fixed_adjustment(project, "earlier-fit", name="s0001")
    fixed_adjustment(project, "trial-fit", name="s0002", height=0.2)
    use_in_measure(project, "s0001")
    rename_solution(project, "s0001", "Earlier fit")
    rename_solution(project, "s0002", "Trial fit")
    archive = previous_dir(project)
    paths = (transforms_path(project), covariance_path(project), operation_history_path(project),
             *(archive / name for name in ("transforms.json", "covariance.npz", "complete.json")))

    def saved_files():
        return [path.read_bytes() for path in paths]

    read = registration_read.load_registration
    failures = []

    def fail_first_read(root):
        document = read(root)
        if document["adjustment_id"] == "trial-fit" and not failures:
            failures.append(document["adjustment_id"])
            raise OSError("Could not read the installed solution.")
        return document

    before = saved_files()
    initial_history = read_operation_history(project).operations
    initial_switch, = (step for step in initial_history if step.kind == "register.solution.use")
    assert initial_switch.targets == ("solution:s0001", "adjustment:earlier-fit")
    with open_window(qtbot, project) as window:
        pane = window.register_panes.solutions_tab
        window.register_panes.tabs.setCurrentWidget(pane.page)
        pane.tree.setCurrentIndex(pane.solution_index("s0001", NAME))
        assert pane.chosen() == ["s0001"]
        if fail_read:
            monkeypatch.setattr(registration_read, "load_registration", fail_first_read)
        pane.radios["s0002"].click()
        wait_for_result(qtbot, lambda: pane.used == "s0002" and not window.job_queue.sequence.busy)
        assert read_pose_snapshot(project).registration["adjustment_id"] == "trial-fit"
        assert window.project_state.view.adjustment_id == ("earlier-fit" if fail_read else "trial-fit")
        assert bool(failures) == fail_read
        assert pane.chosen() == ["s0001"]
        history = read_operation_history(project).operations
        assert history[:-1] == initial_history
        action = history[-1]
        assert action.kind == "register.solution.use"
        assert action.targets == ("solution:s0002", "adjustment:trial-fit")
        assert action.values["previous_adjustment"] == "earlier-fit"
        after = saved_files()

        window.edit_history.action.trigger()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy and window.edit_history.redo_action.isEnabled())
        assert saved_files() == before
        assert window.project_state.view.adjustment_id == "earlier-fit"
        assert "transforms.json" not in window.project_state.view.read_problems
        assert pane.used == "s0001" and pane.radios["s0001"].isChecked()
        assert pane.chosen() == ["s0001"]

        window.edit_history.redo_action.trigger()
        wait_for_result(qtbot, lambda: not window.job_queue.sequence.busy and window.edit_history.action.isEnabled())
        assert saved_files() == after
        assert window.project_state.view.adjustment_id == "trial-fit"
        assert pane.used == "s0002" and pane.radios["s0002"].isChecked()
        assert pane.chosen() == ["s0001"]
