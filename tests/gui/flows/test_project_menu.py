"""Choose and replace projects through the public window actions."""

from threading import Event

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QMessageBox, QPushButton

from cloudet.gui.common.jobs import JobName
from cloudet.cli import main
from cloudet.core.plyio import write_ply_xyz
from cloudet.data.operations.operation_history import PROJECT_SEED, operation_history_path, read_operation_history
from cloudet.data.scans import Scan, ScanSet, load_scans, save_scans
from cloudet.gui.project_files import ProjectFiles
from cloudet.gui.common.workers import ComputeWorker
from cloudet.gui.project_selection import FaceKey
from cloudet.register.position_edits import edit_position
from tests.support.project_menu_testbed import choose, edited_mark, windows


pytestmark = pytest.mark.rendering


@pytest.fixture
def empty_catalogue(tmp_path):
    save_scans(tmp_path, ScanSet())
    return tmp_path


def test_creates_in_an_empty_folder(windows, tmp_path, monkeypatch):
    windows.start(None)
    folder = tmp_path / "project"
    folder.mkdir()

    monkeypatch.setattr(windows, "choose_directory", lambda title: str(folder))
    button = next(item for item in windows.current.centralWidget().findChildren(QPushButton)
                  if item.text() == "New project…")
    button.click()

    assert windows.current.project_state.view.root == folder.resolve()
    assert load_scans(folder) is not None and not load_scans(folder).scans


def test_settings_survive_project_switch(windows, tmp_path, monkeypatch):
    """Application settings stay open across projects."""
    from cloudet.gui.common.preferences_dialog import PreferencesDialog

    first, second = (tmp_path / name for name in ("first", "second"))
    for project in (first, second):
        save_scans(project, ScanSet())
    windows.start(first)
    windows.current.settings_action.trigger()
    dialog, = [widget for widget in QApplication.topLevelWidgets()
               if isinstance(widget, PreferencesDialog) and widget.isVisible()]
    try:
        choose(windows, second, monkeypatch, "Open Project…")
        assert dialog.isVisible()
        windows.current.settings_action.trigger()
        assert [widget for widget in QApplication.topLevelWidgets()
                if isinstance(widget, PreferencesDialog) and widget.isVisible()] == [dialog]
    finally:
        dialog.close()


def test_creation_refuses_nonempty_folder(windows, tmp_path, monkeypatch):
    """Refuses a nonempty folder for creation."""
    windows.start(None)
    welcome = windows.current
    folder = tmp_path / "existing"
    folder.mkdir()
    note = folder / "notes.txt"
    note.write_text("keep me")

    choose(windows, folder, monkeypatch, "New Project…")

    assert windows.current is welcome
    assert "Choose an empty folder" in welcome.actions.errors[-1]
    assert list(folder.iterdir()) == [note]


def test_a_new_project_opens_in_mark(windows, tmp_path, monkeypatch):
    windows.start(None)
    folder = tmp_path / "new"
    folder.mkdir()

    choose(windows, folder, monkeypatch, "New Project…")

    assert windows.current.workspace == "mark"
    assert windows.current.context_label.text() == "Add scans to begin"


def test_opens_a_saved_project(windows, tmp_path, monkeypatch):
    windows.start(None)
    folder = tmp_path / "saved"
    save_scans(folder, ScanSet())

    monkeypatch.setattr(windows, "choose_directory", lambda title: str(folder))
    button = next(item for item in windows.current.centralWidget().findChildren(QPushButton)
                  if item.text() == "Open project…")
    button.click()

    assert windows.current.project_state.view.root == folder.resolve()


def test_open_leaves_history_unwritten(windows, empty_catalogue):
    path = empty_catalogue / "scans.json"
    original = path.stat().st_mtime_ns, path.read_bytes()
    windows.start(empty_catalogue)

    assert windows.current.close()
    assert read_operation_history(empty_catalogue) is None
    assert (path.stat().st_mtime_ns, path.read_bytes()) == original


@pytest.mark.parametrize(("workspace", "destination", "title", "detail"), (
    ("register", "mark", "No scans yet", "Add scans in Mark."),
    ("measure", "mark", "No scans yet", "Add scans in Mark."),
    ("measure", "objects", "No objects yet", "Create objects and faces in Register › Objects."),
))
def test_empty_scene_offers_next_step(windows, empty_catalogue, workspace, destination, title, detail):
    """A shared notice guides the operator to the workspace supplying the input."""
    if destination == "objects":
        _with_one_scan(empty_catalogue)
    windows.start(empty_catalogue)
    window = windows.current
    window.set_workspace(workspace)
    if workspace == "register":
        prompt = window.register_panes.scan_prompt
        action = window.register_panes.open_mark
    else:
        stages = window.measure_page.stages
        prompt = stages.prompt
        action = stages.destinations[destination]
    assert prompt.title.text() == title
    assert prompt.detail.text() == detail
    assert prompt.objectName() == "emptyScenePrompt"
    assert action.isVisible()
    action.click()
    assert window.workspace == ("mark" if destination == "mark" else "register")
    assert not prompt.isVisible()


def test_no_scans_disables_registration(windows, empty_catalogue):
    """There is no adjustment to attempt before a first scan is added."""
    windows.start(empty_catalogue)
    window = windows.current
    panes = window.register_panes
    assert not any(panes.summary.commands[name].isEnabled() for name in ("Pre-check", "Adjust", "Check"))
    assert panes.summary.precheck_line.text() == "No scans yet."
    assert panes.precheck_view.head.text() == "No scans yet."
    assert window.view3d.caption.text() == "scans shown: 0"


def _with_one_scan(project):
    points = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    write_ply_xyz(project / "scan.ply", points)
    save_scans(project, ScanSet([Scan("one", "scan.ply", fixed=True)]))


def test_unplaced_scan_has_no_frame_claim(windows, empty_catalogue):
    project = empty_catalogue
    _with_one_scan(project)
    windows.start(project)
    window = windows.current
    window.set_workspace("register")
    assert "registered" not in window.view3d.caption.text().casefold()


def test_first_edit_records_starting_state(windows, empty_catalogue, monkeypatch):
    windows.start(empty_catalogue)
    window = windows.current

    def name_position(dialog):
        dialog.setTextValue("Test position")
        return QDialog.Accepted

    monkeypatch.setattr(window.dialogs, "run", name_position)
    window.register_panes.scans_tab.add_position.trigger()

    seed, edit = read_operation_history(empty_catalogue).operations
    assert (seed.kind, edit.kind) == (PROJECT_SEED, "register.position.create")


def test_reopening_preserves_the_record(windows, empty_catalogue, monkeypatch):
    edit_position(empty_catalogue, None, "Test position")
    windows.start(empty_catalogue)
    history = operation_history_path(empty_catalogue)
    before = history.read_bytes()
    next_project = empty_catalogue / "other"
    save_scans(next_project, ScanSet())

    choose(windows, next_project, monkeypatch, "Open Project…")
    choose(windows, empty_catalogue, monkeypatch, "Open Project…")

    assert history.read_bytes() == before


@pytest.mark.parametrize("record", [
    "scans.json", "settings.json", "registration/markers.json", "objects/references.json",
    "registration/photogrammetry.json", "registration/photogrammetry_matches.json",
    "registration/transforms.json", "registration/edges/index.json", "objects/objects.json",
])
def test_launch_reports_unreadable_record(windows, tmp_path, qtbot, record):
    """Launch displays an unreadable record."""
    save_scans(tmp_path, ScanSet())
    path = tmp_path / record
    path.parent.mkdir(parents=True, exist_ok=True)
    damaged = b'{"incomplete":'
    path.write_bytes(damaged)
    windows.start(tmp_path)
    window = windows.current

    def has_notice():
        return any(label.isVisible() and label.text().startswith("Could not read:") and path.name in label.toolTip()
                   for label in window.statusBar().findChildren(QLabel))

    assert window.isVisible() and window.project_state.view.root == tmp_path.resolve()
    qtbot.waitUntil(has_notice)
    window.status("Operation finished", workspace="register")
    assert has_notice()
    assert path.read_bytes() == damaged


def test_open_allows_damaged_catalogue(windows, tmp_path, monkeypatch):
    """Open project accepts a damaged scan catalog."""
    windows.start(None)
    (tmp_path / "scans.json").write_text("{")

    choose(windows, tmp_path, monkeypatch, "Open Project…")

    assert windows.current.project_state.view.root == tmp_path.resolve()
    assert any("scans.json" in label.text() for label in windows.current.statusBar().findChildren(QLabel))


def test_open_requires_catalogue(windows, tmp_path, monkeypatch):
    """Refuses a directory without a scan catalog."""
    windows.start(None)
    welcome = windows.current
    folder = tmp_path / "not-a-project"
    folder.mkdir()

    choose(windows, folder, monkeypatch, "Open Project…")

    assert windows.current is welcome
    assert "scans.json" in welcome.actions.errors[-1]
    assert not list(folder.iterdir())


def test_cancel_keeps_the_current_mark_edits(windows, edited_mark, tmp_path, monkeypatch):
    window, group = edited_mark
    target = tmp_path / "target"
    save_scans(target, ScanSet())
    questions = []

    def cancel(question):
        questions.append(question.text())
        return QMessageBox.Cancel

    monkeypatch.setattr(window.dialogs, "run", cancel)
    choose(windows, target, monkeypatch, "Open Project…")

    assert questions == ["Save Mark changes before closing?"]
    assert windows.current is window
    assert window.project_state.view.root == tmp_path / "working"
    mark = window.mark_page
    assert mark.edits.get_plane(group) is not None and mark.scans.has_dirty_planes()


def test_failed_open_keeps_discarded_edits(windows, edited_mark, tmp_path, monkeypatch):
    """A failed open preserves the edits after choosing discard."""
    window, group = edited_mark
    target = tmp_path / "target"
    save_scans(target, ScanSet())
    pending = target / ".cloudet-update"
    pending.mkdir()
    (pending / "manifest.json").write_text("{")
    decisions = []

    def discard(dialog):
        decisions.append(dialog.text())
        return QMessageBox.Discard

    monkeypatch.setattr(window.dialogs, "run", discard)
    choose(windows, target, monkeypatch, "Open Project…")

    assert decisions == ["Save Mark changes before closing?"]
    assert windows.current is window
    assert window.isVisible() and not window.closed
    assert window.mark_page.edits.get_plane(group) is not None and window.mark_page.scans.has_dirty_planes()
    assert window.actions.errors
    assert not list(target.glob(".cloudet-open-*.json"))


@pytest.mark.parametrize(("workspace", "pane"), [
    ("register", "browser"), ("mark", "mark_browser"), ("measure", "measure_browser"),
])
def test_successor_keeps_active_layout(windows, tmp_path, monkeypatch, workspace, pane):
    """The successor keeps the active layout."""
    first = tmp_path / "first"
    target = tmp_path / "target"
    save_scans(first, ScanSet())
    save_scans(target, ScanSet())
    windows.start(first)
    previous = windows.current
    previous.set_workspace(workspace)
    previous.addDockWidget(Qt.RightDockWidgetArea, previous.dockset.docks[pane])

    choose(windows, target, monkeypatch, "Open Project…")

    successor = windows.current
    assert successor.dockWidgetArea(successor.dockset.docks[pane]) == Qt.RightDockWidgetArea


@pytest.mark.parametrize(("workspace", "pane"), [
    ("register", "review"), ("register", "compare"), ("mark", "mark_face"),
    ("measure", "measure_review"),
])
def test_switch_restores_pane(windows, tmp_path, monkeypatch, qtbot, workspace, pane):
    """Reopens a pane after switching projects."""
    first = tmp_path / "first"
    target = tmp_path / "target"
    save_scans(first, ScanSet())
    if workspace == "measure":
        from cloudet.measure.survey_workflow import run_survey
        from tests.support.survey_testbed import picked_project

        target.mkdir()
        picked_project(target, with_photo=True)
        run_survey(target)
    else:
        save_scans(target, ScanSet())
    windows.start(first)
    windows.current.set_workspace(workspace)
    old_canvas = windows.current.register_panes.face_review.review.zoom

    choose(windows, target, monkeypatch, "Open Project…")

    successor = windows.current
    assert successor.workspace == workspace
    if workspace == "measure":
        from cloudet.gui.measure.stages import MeasureStage
        page = successor.measure_page
        page.choose_stage(MeasureStage.INSPECT)
        qtbot.waitUntil(lambda: page.browser.catalogue_index(FaceKey("front")).isValid() and page.faces.record is not None)
        page.browser.choose_face("front")
    successor.dockset.raise_(pane)
    dock = successor.dockset.docks[pane]
    assert dock.close()
    successor.view_controls.actions[pane].trigger()
    qtbot.waitUntil(dock.isVisible)
    canvas = successor.register_panes.face_review.review.zoom
    assert canvas is not None and canvas is not old_canvas


def test_read_only_successor_opens_register(windows, tmp_path, monkeypatch):
    """Replacing mark with a read only project opens register."""
    first = tmp_path / "first"
    target = tmp_path / "target"
    save_scans(first, ScanSet())
    save_scans(target, ScanSet())
    windows.start(first)
    windows.current.set_workspace("mark")
    read_only = ProjectFiles.read_only.fget
    monkeypatch.setattr(ProjectFiles, "read_only", property(
        lambda files: files.window.project_state.view.root == target or read_only(files)))

    choose(windows, target, monkeypatch, "Open Project…")

    assert windows.current.project_state.view.root == target
    assert windows.current.workspace == "register"


def test_closing_blocks_reentrant_commands(windows, empty_catalogue, monkeypatch):
    """Closing the canvas blocks reentrant commands."""
    windows.start(empty_catalogue)
    previous = windows.current
    canvas = previous.view3d.plotter
    close = canvas.close
    entered = []

    def close_during_command():
        previous.guard(lambda: entered.append(True))
        close()

    monkeypatch.setattr(canvas, "close", close_during_command)
    previous.close()

    assert not entered


def test_old_canvas_stops_before_release(windows, empty_catalogue, monkeypatch):
    """Old canvases stop drawing before release."""
    windows.start(empty_catalogue)
    previous = windows.current
    previous.dockset.raise_("review")
    review = previous.register_panes.face_review.review.zoom
    main = previous.view3d.plotter
    close = review.close
    active = []

    def check_release():
        active.extend(canvas.isVisible() or not canvas.suppress_rendering for canvas in (main, review))
        close()

    monkeypatch.setattr(review, "close", check_release)
    previous.close()

    assert active == [False, False]


def test_progress_survives_workspace_switch(windows, empty_catalogue, qtbot):
    """Progress follows a job across workspace changes."""
    windows.start(empty_catalogue)
    window = windows.current
    queue = window.job_queue
    release = Event()

    def calculate(_cancelled):
        assert release.wait(10)

    queue.submit(JobName.COMPARE, calculate, lambda _: None)
    try:
        window.set_workspace("mark")
        assert "Compare" in window.work_indicator.toolTip()
    finally:
        release.set()
    qtbot.waitUntil(lambda: "Compare done" in window.work_indicator.toolTip())


def test_switch_waits_for_previous_worker(windows, tmp_path, monkeypatch, qtbot):
    """Switching waits for the old project worker."""
    first = tmp_path / "first"
    target = tmp_path / "target"
    save_scans(first, ScanSet())
    save_scans(target, ScanSet())
    windows.start(first)
    previous = windows.current
    entered, stopped, completed = Event(), Event(), Event()

    def wait_to_finish():
        entered.set()
        assert stopped.wait(15), "the project switch did not stop its worker"
        completed.set()

    worker = ComputeWorker(wait_to_finish, previous)
    worker.stop = stopped.set
    worker.start()
    try:
        qtbot.waitUntil(entered.is_set)
        choose(windows, target, monkeypatch, "Open Project…")
        assert windows.current.project_state.view.root == target
        assert completed.is_set() and not list(first.glob(".cloudet-open-*.json"))
    finally:
        stopped.set()
