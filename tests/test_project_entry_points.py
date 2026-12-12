"""Open saved projects from startup, Welcome, and Recent Projects."""

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QMenuBar, QMessageBox, QPushButton, QTreeWidget, QWidget

from cloudet.cli import main
from cloudet.data.scans import ScanSet, save_scans
from cloudet.gui import window as window_module
from project_menu_testbed import choose, windows


pytestmark = pytest.mark.rendering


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
