from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

import numpy as np


def test_mark_hit_uses_projected_distance_including_a_segment():
    from cloudet.gui.common.selection import nearest_mark

    targets = [
        ("face", [[0., 0., 0.]], False),
        ("arrow", [[-.8, .5, 0.], [.8, .5, 0.]], True),
        ("behind", [[0., 0., 2.]], False),
    ]
    for where, expected in (((100, 100), "face"), ((100, 50), "arrow"), ((100, 65), None)):
        assert nearest_mark(targets, np.eye(4), (200, 200), where) == expected


def test_returning_to_press_position_does_not_turn_a_drag_into_a_click(qtbot):
    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication, QWidget

    from cloudet.gui.common.selection import MarkSelection

    viewport = QWidget()
    qtbot.addWidget(viewport)
    received = []
    target = object()
    gesture = MarkSelection(viewport, lambda: target, lambda _point, selected: received.append(selected))
    viewport.show()
    start = QPoint(20, 20)

    def move(position):
        point = QPointF(position)
        event = QMouseEvent(QEvent.MouseMove, point, point, Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
        QApplication.sendEvent(viewport, event)

    with qtbot.assertNotEmitted(gesture.clicked):
        qtbot.mousePress(viewport, Qt.LeftButton, pos=start)
        move(start + QPoint(20, 0))
        move(start)
        qtbot.mouseRelease(viewport, Qt.LeftButton, pos=start)
    assert not received


def test_point_inside_a_projected_face_selects_it():
    from cloudet.gui.common.scene_content import PickTarget
    from cloudet.gui.common.selection import nearest_mark

    vertices = [[-.5, -.5, 0.], [.5, -.5, 0.], [.5, .5, 0.], [-.5, .5, 0.]]
    target = PickTarget("front", vertices, filled=True)

    assert nearest_mark((target,), np.eye(4), (200, 200), (105, 100)) == "front"
