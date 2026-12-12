"""Choose and replace projects through the public window actions."""

from threading import Event

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QMenuBar, QMessageBox, QPushButton, QTreeWidget, QWidget

from cloudet.gui.common.jobs import JobName
from cloudet.cli import main
from cloudet.data.scans import ScanSet, load_scans, save_scans
from cloudet.gui.project_files import ProjectFiles
from cloudet.gui.common.workers import ComputeWorker
from cloudet.gui import window as window_module
from project_menu_testbed import choose, edited_mark, windows


pytestmark = pytest.mark.rendering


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


def test_application_settings_stay_open_across_projects(windows, tmp_path, monkeypatch):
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


def test_refuses_a_nonempty_folder_for_creation(windows, tmp_path, monkeypatch):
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
    assert windows.current.mark_path.text() == "Add scans to begin"


def test_opens_a_saved_project(windows, tmp_path, monkeypatch):
    windows.start(None)
    folder = tmp_path / "saved"
    save_scans(folder, ScanSet())

    monkeypatch.setattr(windows, "choose_directory", lambda title: str(folder))
    button = next(item for item in windows.current.centralWidget().findChildren(QPushButton)
                  if item.text() == "Open project…")
    button.click()

    assert windows.current.project_state.view.root == folder.resolve()


@pytest.mark.parametrize("record", [
    "scans.json", "settings.json", "registration/markers.json", "objects/references.json",
    "registration/photogrammetry.json", "registration/photogrammetry_matches.json",
    "registration/transforms.json", "registration/edges/index.json", "objects/objects.json",
])
def test_launch_displays_an_unreadable_record(windows, tmp_path, qtbot, record):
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


def test_open_project_accepts_a_damaged_scan_catalog(windows, tmp_path, monkeypatch):
    windows.start(None)
    (tmp_path / "scans.json").write_text("{")

    choose(windows, tmp_path, monkeypatch, "Open Project…")

    assert windows.current.project_state.view.root == tmp_path.resolve()
    assert any("scans.json" in label.text() for label in windows.current.statusBar().findChildren(QLabel))


def test_refuses_a_directory_without_a_scan_catalog(windows, tmp_path, monkeypatch):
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


def test_a_failed_open_preserves_the_edits_after_choosing_discard(windows, edited_mark, tmp_path, monkeypatch):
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
def test_the_successor_keeps_the_active_layout(windows, tmp_path, monkeypatch, workspace, pane):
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
def test_reopens_a_pane_after_switching_projects(windows, tmp_path, monkeypatch, qtbot, workspace, pane):
    first = tmp_path / "first"
    target = tmp_path / "target"
    save_scans(first, ScanSet())
    save_scans(target, ScanSet())
    windows.start(first)
    windows.current.set_workspace(workspace)
    old_canvas = windows.current.register_panes.face_review.review.zoom

    choose(windows, target, monkeypatch, "Open Project…")

    successor = windows.current
    assert successor.workspace == workspace
    if workspace == "measure":
        from cloudet.gui.measure.stages import MeasureStage
        successor.measure_page.choose_stage(MeasureStage.INSPECT)
    successor.dockset.raise_(pane)
    dock = successor.dockset.docks[pane]
    assert dock.close()
    successor.view_controls.actions[pane].trigger()
    qtbot.waitUntil(dock.isVisible)
    canvas = successor.register_panes.face_review.review.zoom
    assert canvas is not None and canvas is not old_canvas


def test_replacing_mark_with_a_read_only_project_opens_register(windows, tmp_path, monkeypatch):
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


def test_closing_the_canvas_blocks_reentrant_commands(windows, tmp_path, monkeypatch):
    save_scans(tmp_path, ScanSet())
    windows.start(tmp_path)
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


def test_old_canvases_stop_drawing_before_release(windows, tmp_path, monkeypatch):
    save_scans(tmp_path, ScanSet())
    windows.start(tmp_path)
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


def test_progress_follows_a_job_across_workspace_changes(windows, tmp_path, qtbot):
    save_scans(tmp_path, ScanSet())
    windows.start(tmp_path)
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


def test_switching_waits_for_the_old_project_worker(windows, tmp_path, monkeypatch, qtbot):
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


def test_starting_without_a_directory_shows_the_two_buttons(windows, tmp_path, monkeypatch, qtbot):
    launch_folder = tmp_path / "launch"
    launch_folder.mkdir()
    monkeypatch.chdir(launch_folder)
    unrelated_window = QWidget()
    qtbot.addWidget(unrelated_window)
    unrelated_window.show()
    monkeypatch.setattr(window_module, "ProjectWindows", lambda window_type: windows)

    def check_welcome(_app):
        window = windows.current
        assert window.isVisible()
        assert {button.text() for button in window.centralWidget().findChildren(QPushButton)} == {
            "New project…", "Open project…",
        }
        return 0

    monkeypatch.setattr(QApplication, "exec", check_welcome)
    assert main([]) == 0
    assert not list(launch_folder.iterdir())


def test_mark_browser_shows_the_project_location(windows, tmp_path, qtbot):
    folder = tmp_path / "saved"
    save_scans(folder, ScanSet())
    windows.start(folder)
    window = windows.current
    window.set_workspace("mark")
    mark = window.mark_page
    qtbot.waitUntil(lambda: not mark.window().job_queue.sequence.busy)

    locations = [field for field in mark.browser.dock.findChildren(QLineEdit) if field.text() == folder.name]
    location, = locations
    assert location.isReadOnly()
    assert location.toolTip() == str(folder)


def test_file_menu_puts_project_commands_first(windows, tmp_path):
    folder = tmp_path / "saved"
    save_scans(folder, ScanSet())
    windows.start(folder)

    actions = windows.current.project_menu.actions()
    assert [action.text() for action in actions if not action.isSeparator()][:5] == [
        "New Project…", "Open Project…", "Open Recent", "Close", "Name rules…",
    ]


def test_recent_menu_opens_a_saved_project(windows, tmp_path):
    folder = tmp_path / "recent"
    save_scans(folder, ScanSet())
    windows.recent.record(folder)
    windows.start(None)
    menus = windows.current.project_menu.actions()
    recent = next(action.menu() for action in menus if action.text() == "Open Recent")

    recent.aboutToShow.emit()
    recent.actions()[0].trigger()

    assert windows.current.project_state.view.root == folder
    assert windows.recent.entries()[0].folder == folder


def test_welcome_keeps_unavailable_recent_projects_visible(windows, tmp_path):
    windows.recent.record(tmp_path / "disconnected")
    windows.start(None)
    tree = windows.current.centralWidget().findChild(QTreeWidget)

    assert tree.topLevelItemCount() == 1
    assert tree.topLevelItem(0).data(0, Qt.AccessibleDescriptionRole).endswith(" · folder not found")


def test_unavailable_same_named_projects_keep_distinct_locations(windows, tmp_path):
    for location in ("east", "west"):
        windows.recent.record(tmp_path / location / "reports" / "survey")
    windows.start(None)
    tree = windows.current.centralWidget().findChild(QTreeWidget)

    captions = [tree.topLevelItem(index).data(0, Qt.AccessibleDescriptionRole) for index in range(2)]
    assert captions == ["west/reports · folder not found", "east/reports · folder not found"]


@pytest.mark.parametrize("entry_point", ["welcome", "menu"])
def test_opening_an_unavailable_recent_folder_shows_its_path(windows, tmp_path, entry_point):
    folder = tmp_path / "disconnected"
    windows.recent.record(folder)
    windows.start(None)
    welcome = windows.current
    if entry_point == "welcome":
        tree = welcome.centralWidget().findChild(QTreeWidget)
        tree.itemDoubleClicked.emit(tree.topLevelItem(0), 0)
    else:
        actions = welcome.project_menu.actions()
        menu = next(action.menu() for action in actions if action.text() == "Open Recent")
        menu.aboutToShow.emit()
        menu.actions()[0].trigger()

    assert welcome.statusBar().currentMessage() == f"Folder not found: {folder}"
    assert windows.recent.entries()[0].folder == folder


def test_recent_menu_distinguishes_equal_folder_names(windows, tmp_path):
    for parent in ("east", "west"):
        folder = tmp_path / parent / "survey"
        save_scans(folder, ScanSet())
        windows.recent.record(folder)
    windows.start(None)
    actions = windows.current.project_menu.actions()
    menu = next(action.menu() for action in actions if action.text() == "Open Recent")
    menu.aboutToShow.emit()

    assert [action.text() for action in menu.actions()] == ["survey (west)", "survey (east)"]


@pytest.mark.parametrize("start_with_project", [True, False])
def test_workspaces_share_the_project_window_menu(windows, tmp_path, monkeypatch, start_with_project):
    folder = tmp_path / "project"
    save_scans(folder, ScanSet())
    windows.start(folder if start_with_project else None)
    if not start_with_project:
        choose(windows, folder, monkeypatch, "Open Project…")

    window = windows.current
    bar = window.menuBar()
    for workspace in ("register", "mark", "register", "mark"):
        window.set_workspace(workspace)
        assert window.findChildren(QMenuBar) == [bar]
        assert bar.isVisible()
        assert [action.text() for action in bar.actions() if action.isVisible()] == ["Cloudet", "File", "Edit", "View", "Window"]


def test_opening_reports_corrupt_pose_covariance_once(windows, tmp_path, qtbot):
    from cloudet.data.registration_files import covariance_path
    from survey_testbed import fixed_adjustment

    save_scans(tmp_path, ScanSet())
    fixed_adjustment(tmp_path, "active")
    covariance_path(tmp_path).write_bytes(b"invalid covariance archive")

    windows.start(tmp_path)

    def notices():
        return [label for label in windows.current.statusBar().findChildren(QLabel)
                if label.isVisible() and label.text().startswith("Could not read:")]

    qtbot.waitUntil(lambda: bool(notices()))
    assert sum(label.text().count("covariance.npz") for label in notices()) == 1


def test_opening_reports_the_unreadable_saved_solution(windows, tmp_path, qtbot):
    from cloudet.data.registration_files import transforms_path
    from survey_testbed import fixed_adjustment

    save_scans(tmp_path, ScanSet())
    fixed_adjustment(tmp_path, "active")
    fixed_adjustment(tmp_path, "kept", name="stored")
    body = transforms_path(tmp_path, "stored")
    body.write_bytes(b"{")

    windows.start(tmp_path)

    def shows_filename():
        return any(body.name in label.text() and label.isVisible()
                   for label in windows.current.statusBar().findChildren(QLabel))

    qtbot.waitUntil(shows_filename)


@pytest.mark.parametrize("entry_point", ["startup", "menu"])
def test_opening_unconverted_mark_shows_a_warning(windows, tmp_path, monkeypatch, entry_point):
    from cloudet.data.layout import scan_dir
    from cloudet.data.scans import Scan

    save_scans(tmp_path, ScanSet([Scan("sample", "sample.ply")]))
    groups = scan_dir(tmp_path, "sample") / "groups"
    groups.mkdir(parents=True)
    (groups / "group_000.json").write_text('{"group_id": 0}')

    if entry_point == "startup":
        windows.start(tmp_path)
    else:
        windows.start(None)
        choose(windows, tmp_path, monkeypatch, "Open Project…")

    warning = windows.current.findChild(QMessageBox)
    assert warning.isVisible()
    assert "Run cloudet convert-project" in warning.text()
