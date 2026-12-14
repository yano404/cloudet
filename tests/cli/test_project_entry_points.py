"""Open saved projects from startup, Welcome, and Recent Projects."""

import os
from shlex import split

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QMenuBar, QMessageBox, QPushButton, QTreeView, QWidget

from cloudet.cli import main
from cloudet.data.layout import scan_dir
from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.gui import window as window_module
from tests.support.project_menu_testbed import choose, windows


pytestmark = pytest.mark.rendering


def test_no_project_offers_two_actions(windows, tmp_path, monkeypatch, qtbot):
    """Starting without a directory shows the two buttons."""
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


def test_browser_shows_project_location(windows, tmp_path, qtbot):
    """Mark browser shows the project location."""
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


def test_file_menu_prioritizes_project(windows, tmp_path):
    """File menu puts project commands first."""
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


def test_welcome_keeps_missing_projects(windows, tmp_path):
    """Welcome keeps unavailable recent projects visible."""
    windows.recent.record(tmp_path / "disconnected")
    windows.start(None)
    tree = windows.current.centralWidget().findChild(QTreeView)

    assert tree.model().rowCount() == 1
    assert tree.model().index(0, 0).data(Qt.AccessibleDescriptionRole).endswith(" · folder not found")


def test_missing_names_keep_distinct_paths(windows, tmp_path):
    """Unavailable same named projects keep distinct locations."""
    for location in ("east", "west"):
        windows.recent.record(tmp_path / location / "reports" / "survey")
    windows.start(None)
    tree = windows.current.centralWidget().findChild(QTreeView)

    captions = [tree.model().index(index, 0).data(Qt.AccessibleDescriptionRole) for index in range(2)]
    assert captions == ["west/reports · folder not found", "east/reports · folder not found"]


@pytest.mark.parametrize("entry_point", ["welcome", "menu"])
def test_missing_recent_project_shows_path(windows, tmp_path, entry_point):
    """Opening an unavailable recent folder shows its path."""
    folder = tmp_path / "disconnected"
    windows.recent.record(folder)
    windows.start(None)
    welcome = windows.current
    if entry_point == "welcome":
        tree = welcome.centralWidget().findChild(QTreeView)
        tree.doubleClicked.emit(tree.model().index(0, 0))
    else:
        actions = welcome.project_menu.actions()
        menu = next(action.menu() for action in actions if action.text() == "Open Recent")
        menu.aboutToShow.emit()
        menu.actions()[0].trigger()

    assert welcome.statusBar().currentMessage() == f"Folder not found: {folder}"
    assert windows.recent.entries()[0].folder == folder


def test_menu_distinguishes_equal_names(windows, tmp_path):
    """Recent menu distinguishes equal folder names."""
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
def test_shared_menu_survives_switch(windows, tmp_path, monkeypatch, start_with_project):
    """Workspaces share the project window menu."""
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


def test_reports_corrupt_covariance_once(windows, tmp_path, qtbot):
    """Opening reports corrupt pose covariance once."""
    from cloudet.data.registration_files import covariance_path
    from tests.support.survey_testbed import fixed_adjustment

    save_scans(tmp_path, ScanSet())
    fixed_adjustment(tmp_path, "active")
    covariance_path(tmp_path).write_bytes(b"invalid covariance archive")

    windows.start(tmp_path)

    def notices():
        return [label for label in windows.current.statusBar().findChildren(QLabel)
                if label.isVisible() and label.text().startswith("Could not read:")]

    qtbot.waitUntil(lambda: bool(notices()))
    assert sum(label.text().count("covariance.npz") for label in notices()) == 1


def test_reports_unreadable_saved_solution(windows, tmp_path, qtbot):
    """Opening reports the unreadable saved solution."""
    from cloudet.data.registration_files import transforms_path
    from tests.support.survey_testbed import fixed_adjustment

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


@pytest.fixture
def sample_project(tmp_path):
    project = tmp_path / "owner's project"
    save_scans(project, ScanSet([Scan("sample", "sample.ply")]))
    return project


def assert_conversion_command(line, action, project):
    """Check that the suggested command includes the selected project."""
    if os.name == "nt":
        escaped = str(project.resolve()).replace("'", "''")
        assert line == f"cloudet {action} '{escaped}'"
    else:
        assert split(line) == ["cloudet", action, str(project.resolve())]


@pytest.mark.parametrize("entry_point", ["startup", "menu"])
def test_warns_before_unconverted_mark(windows, sample_project, monkeypatch, entry_point):
    """Opening unconverted mark shows a warning."""
    groups = scan_dir(sample_project, "sample") / "groups"
    groups.mkdir(parents=True)
    (groups / "group_000.json").write_text('{"group_id": 0}')

    if entry_point == "startup":
        windows.start(sample_project)
    else:
        windows.start(None)
        choose(windows, sample_project, monkeypatch, "Open Project…")

    warning = windows.current.findChild(QMessageBox)
    assert warning.isVisible()
    assert "Run cloudet convert-project" in warning.text()
    command, _, _ = warning.detailedText().partition("\n")
    assert_conversion_command(command, "convert-project", sample_project)


@pytest.mark.parametrize("entry,mark_groups", [("startup", False), ("menu", True)])
def test_lists_all_records_to_convert(windows, sample_project, monkeypatch, entry, mark_groups):
    records = {"settings.json": '{"version": 1}', "registration/transforms.json": '{"transforms": {}}',
               "scans/sample/manifest.json": '{"version": 1}',
               "objects/runs/s0001.json": '{"id": "s0001", "inputs": {}}'}
    if mark_groups:
        records["scans/sample/groups/group_000.json"] = '{"group_id": 0}'
    for filename, contents in records.items():
        path = sample_project / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    if entry == "startup":
        windows.start(sample_project)
    else:
        windows.start(None)
        choose(windows, sample_project, monkeypatch, "Open Project…")

    assert windows.current.project_state.view.root is None
    warning = windows.current.findChild(QMessageBox)
    assert "Run cloudet migrate" in warning.text()
    commands, _, files = warning.detailedText().partition("\n\n")
    expected = ["migrate", "convert-project"] if mark_groups else ["migrate"]
    for command, action in zip(commands.splitlines(), expected, strict=True):
        assert_conversion_command(command, action, sample_project)
    assert set(files.splitlines()) == set(records)
