"""Keep the recent folders in local window settings."""

from cloudet.gui.common.recent_projects import RecentProjects


def test_reopening_moves_folder_first(tmp_path):
    """Reopening a folder moves it to the front."""
    recent = RecentProjects()
    first, second = tmp_path / "first", tmp_path / "second"
    recent.record(first)
    recent.record(second)
    recent.record(first)

    assert [entry.folder for entry in RecentProjects().entries()] == [first, second]


def test_keeps_ten_recent_folders(tmp_path):
    """Keeps only the ten most recent folders."""
    recent = RecentProjects()
    for number in range(11):
        recent.record(tmp_path / str(number))

    assert [entry.folder.name for entry in recent.entries()] == list(map(str, range(10, 0, -1)))


def test_removing_entry_keeps_folder(tmp_path):
    """Removing a recent entry leaves the folder intact."""
    recent = RecentProjects()
    project = tmp_path / "project"
    project.mkdir()
    recent.record(project)
    recent.remove(project)

    assert not recent.entries()
    assert list(project.iterdir()) == []
