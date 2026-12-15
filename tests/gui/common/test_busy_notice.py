"""Show a refused input without replacing the work's status message."""

from PySide6.QtWidgets import QStatusBar

from cloudet.gui.common.messages import WindowStatus


def test_busy_notice_restores_work_message(qtbot):
    """A busy notice restores the work message."""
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


def test_completion_supersedes_notice(qtbot):
    """The work result supersedes the busy notice."""
    bar = QStatusBar()
    qtbot.addWidget(bar)
    status = WindowStatus(bar)
    status.show("Computing ICP only …")

    status.show_busy("ICP only")
    status.show("ICP only complete")
    status.restore_message()

    assert bar.currentMessage() == "ICP only complete"


def test_switch_keeps_workspace_messages(qtbot):
    """Switching workspace does not restore its message."""
    bar = QStatusBar()
    qtbot.addWidget(bar)
    status = WindowStatus(bar)
    status.show("Saving groups …")
    status.show_busy("Saving groups")

    status.clear()
    status.restore_message()

    assert bar.currentMessage() == ""


def test_finished_work_keeps_later_message(qtbot):
    bar = QStatusBar()
    qtbot.addWidget(bar)
    status = WindowStatus(bar)
    first, second = object(), object()
    status.show_owned(first, "Reviewing a face")
    status.show_owned(second, "Finding faces")

    status.clear_owned(first)

    assert bar.currentMessage() == "Finding faces"


def test_quiet_start_keeps_saved_message(qtbot):
    bar = QStatusBar()
    qtbot.addWidget(bar)
    status = WindowStatus(bar)
    status.show("Probe use saved")

    status.start_background("Checking the network", active=lambda: True)

    assert bar.currentMessage() == "Probe use saved"


def test_quiet_finish_keeps_undo_message(qtbot):
    bar = QStatusBar()
    qtbot.addWidget(bar)
    status = WindowStatus(bar)
    finish = status.start_background("Checking the network", active=lambda: True)
    status.show("Probe use undone")

    finish("The network is ready")

    assert bar.currentMessage() == "Probe use undone"


def test_quiet_finish_replaces_its_message(qtbot):
    bar = QStatusBar()
    qtbot.addWidget(bar)
    status = WindowStatus(bar)
    finish = status.start_background("Checking the network", active=lambda: True)

    finish("The network is ready")

    assert bar.currentMessage() == "The network is ready"
