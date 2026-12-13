"""Exercise the shared click gesture without a renderer."""

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QWidget

from cloudet.gui.common.selection import MarkSelection


def test_release_delivers_selection(qtbot):
    """Selection is delivered after release."""
    viewport = QWidget()
    qtbot.addWidget(viewport)
    target = object()
    received = []
    gesture = MarkSelection(viewport, lambda: target, lambda _point, selection: received.append(selection))
    viewport.show()

    qtbot.mousePress(viewport, Qt.LeftButton, pos=QPoint(20, 20))
    assert received == []
    with qtbot.waitSignal(gesture.clicked):
        qtbot.mouseRelease(viewport, Qt.LeftButton, pos=QPoint(20, 20))
    qtbot.waitUntil(lambda: received == [target])
