"""Keep the recent folders in local window settings."""

from cloudet.gui.common.recent_projects import RecentProjects


def test_reopening_a_folder_moves_it_to_the_front(tmp_path):
    recent = RecentProjects()
    first, second = tmp_path / "first", tmp_path / "second"
    recent.record(first)
    recent.record(second)
    recent.record(first)

    assert [entry.folder for entry in RecentProjects().entries()] == [first, second]


def test_keeps_only_the_ten_most_recent_folders(tmp_path):
    recent = RecentProjects()
    for number in range(11):
        recent.record(tmp_path / str(number))

    assert [entry.folder.name for entry in recent.entries()] == list(map(str, range(10, 0, -1)))


def test_removing_a_recent_entry_leaves_the_folder_intact(tmp_path):
    recent = RecentProjects()
    project = tmp_path / "project"
    project.mkdir()
    recent.record(project)
    recent.remove(project)

    assert not recent.entries()
    assert list(project.iterdir()) == []
