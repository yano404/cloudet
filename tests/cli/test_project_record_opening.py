"""Open projects through the shared GUI record controller without drawing."""


import pytest
from PySide6.QtCore import QObject

from cloudet.data.scans import Scan, ScanSet, save_scans
from cloudet.gui.common.errors import UserError
from cloudet.gui.project_files import ProjectFiles
from cloudet.gui.project_state import ProjectState


class _Window(QObject):
    def __init__(self):
        super().__init__()
        self.project_state = ProjectState()
        self.messages = []

    def status(self, message, *, workspace, details=""):
        self.messages.append((message, details))


@pytest.mark.parametrize(("relative", "contents", "reason"), [
    ("scans.json", b"{", "scans.json"),
    ("scans.json", b'{"scans":[{"id":"a","cloud":"a.ply","position":"West"}]}', "unsupported scans"),
    ("scans/a/groups/group_000.json", b'{"group_id":0}', "unsupported layout"),
])
def test_refused_open_clears_the_previous_project_and_keeps_records(tmp_path, relative, contents, reason):
    first = tmp_path / "first"
    second = tmp_path / "second"
    save_scans(first, ScanSet([Scan("first", "first.ply")]))
    save_scans(second, ScanSet([Scan("a", "a.ply")]))
    record = second / relative
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_bytes(contents)
    before = record.stat().st_mtime_ns
    window = _Window()
    files = ProjectFiles(window)

    try:
        assert files.open_project(first)
        assert window.project_state.view.scans.ids() == ["first"]

        assert not files.open_project(second)
        assert window.project_state.view.root is None
        assert not window.project_state.view.scans
        assert not window.project_state.view.catalogue.mark_planes
        assert files.presence.root is None
        with pytest.raises(UserError, match="Open a project before editing"):
            files.require_writable()
        message, details = window.messages[-1]
        assert reason in message and "migrate" not in message + details
        assert record.read_bytes() == contents and record.stat().st_mtime_ns == before

        third = tmp_path / "third"
        save_scans(third, ScanSet([Scan("third", "third.ply")]))
        assert files.open_project(third)
        assert window.project_state.view.scans.ids() == ["third"]
    finally:
        files.presence.close()
