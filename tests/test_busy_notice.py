"""Show a refused input without replacing the work's status message."""

from PySide6.QtWidgets import QStatusBar

from cloudet.gui.common.messages import WindowStatus


def test_a_busy_notice_restores_the_work_message(qtbot):
    bar = QStatusBar()
    qtbot.addWidget(bar)
    status = WindowStatus(bar)
    status.show("Computing ICP only …\nReading points")
    original = status.snapshot()

    status.show_busy("ICP only")
    status.show_busy("ICP only")
    assert bar.currentMessage() == "busy: input ignored until ICP only finishes"
    assert status.snapshot() == original
    status.restore_message()

    assert bar.currentMessage() == "Computing ICP only … · Reading points"
    assert bar.toolTip() == "Computing ICP only …\nReading points"


def test_the_work_result_supersedes_the_busy_notice(qtbot):
    bar = QStatusBar()
    qtbot.addWidget(bar)
    owner = object()
    status = WindowStatus(bar)
    status.show("Computing ICP only …", owner=owner)

    status.show_busy("ICP only")
    status.show("ICP only complete", after=owner)
    status.restore_message()

    assert bar.currentMessage() == "ICP only complete"


def test_switching_workspace_does_not_restore_its_message(qtbot):
    bar = QStatusBar()
    qtbot.addWidget(bar)
    status = WindowStatus(bar)
    status.show("Saving groups …")
    status.show_busy("Saving groups")

    status.clear()
    status.restore_message()

    assert bar.currentMessage() == ""
