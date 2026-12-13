"""Exercise the shared click gesture without a renderer."""

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QWidget

from cloudet.gui.common.selection import MarkSelection
from cloudet.gui.common.scene_content import PickTarget, SceneContent


def test_release_delivers_selection(qtbot):
    """Selection is delivered after release."""
    viewport = QWidget()
    qtbot.addWidget(viewport)
    target = SceneContent(targets=(PickTarget("plane", np.zeros((1, 3))),))
    received = []
    gesture = MarkSelection(viewport, lambda: target, lambda _point, _scene, key, *_: received.append(key),
                            projection=lambda: (np.eye(4), (40, 40)))
    viewport.show()

    qtbot.mousePress(viewport, Qt.LeftButton, pos=QPoint(20, 20))
    assert received == []
    with qtbot.waitSignal(gesture.clicked):
        qtbot.mouseRelease(viewport, Qt.LeftButton, pos=QPoint(20, 20))
    qtbot.waitUntil(lambda: received == ["plane"])
