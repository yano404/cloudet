from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QWidget

from cloudet.gui.common.scene_content import PickTarget, SceneContent
from cloudet.gui.common.selection import MarkSelection, click_key, nearest_mark


def test_hit_tests_projected_segments():
    """Mark hit uses projected distance including a segment."""
    targets = [
        ("face", [[0., 0., 0.]], False),
        ("arrow", [[-.8, .5, 0.], [.8, .5, 0.]], True),
        ("behind", [[0., 0., 2.]], False),
    ]
    for where, expected in (((100, 100), "face"), ((100, 50), "arrow"), ((100, 65), None)):
        assert nearest_mark(targets, np.eye(4), (200, 200), where) == expected


def test_returning_drag_is_not_click(qtbot):
    """Returning to press position does not turn a drag into a click."""
    viewport = QWidget()
    qtbot.addWidget(viewport)
    received = []
    target = object()
    gesture = MarkSelection(viewport, lambda: target, lambda _point, _scene, key, *_: received.append(key),
                            projection=lambda: (np.eye(4), (40, 40)))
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


def test_interior_click_selects_face():
    """Point inside a projected face selects it."""
    vertices = [[-.5, -.5, 0.], [.5, -.5, 0.], [.5, .5, 0.], [-.5, .5, 0.]]
    target = PickTarget("front", vertices, filled=True)

    assert nearest_mark((target,), np.eye(4), (200, 200), (105, 100)) == "front"


@pytest.mark.parametrize("name, expected", (("panel", "panel"), ("edge", None)))
def test_redraw_respects_the_pressed_mark(name, expected):
    """Only the same mark can receive a click queued before the redraw."""
    pressed = SceneContent(targets=(PickTarget("panel", np.zeros((1, 3))),), on_pick=list().append)
    redrawn = replace(pressed, targets=(PickTarget(name, np.zeros((1, 3))),))

    assert click_key(pressed, redrawn, "panel", np.eye(4), (200, 200), (100, 100)) == expected


def test_camera_change_rejects_another_mark():
    """Moving the camera before delivery cannot redirect a click to another mark."""
    marks = (PickTarget("front", np.zeros((1, 3))), PickTarget("back", np.array([[.5, 0., 0.]])))
    scene = SceneContent(targets=marks)
    projection = np.eye(4)
    projection[0, 3] = -.5

    assert click_key(scene, scene, "front", projection, (200, 200), (100, 100)) is None


def test_short_modified_click_picks_mark(qtbot):
    """A rectangle gesture with no drag reaches the usual click handler."""
    viewport = QWidget()
    qtbot.addWidget(viewport)
    scene = SceneContent(targets=(PickTarget("panel", np.zeros((1, 3))),),
                         on_region=lambda *_: None)
    received = []
    gesture = MarkSelection(viewport, lambda: scene, lambda _, target, key, button, modifiers:
                            received.append((target, key, button, modifiers)),
                            projection=lambda: (np.eye(4), (40, 40)))
    with qtbot.waitSignal(gesture.clicked):
        qtbot.mouseClick(viewport, Qt.LeftButton, Qt.MetaModifier, pos=QPoint(20, 20))
    qtbot.waitUntil(lambda: bool(received))
    assert received == [(scene, "panel", Qt.LeftButton, Qt.MetaModifier)]


def test_region_uses_release_view(qtbot):
    """Queued delivery uses the marks surrounded at button release."""
    viewport = QWidget()
    qtbot.addWidget(viewport)
    viewport.resize(200, 200)
    front = PickTarget("front", [[0., 0., 0.]], region_selectable=True)
    back = PickTarget("back", [[.5, 0., 0.]], region_selectable=True)
    scene = SceneContent(targets=(front, back), on_region=lambda *_: None)
    projection = np.eye(4)
    received = []
    MarkSelection(viewport, lambda: scene, lambda *_: None, lambda keys, *_: received.append(keys),
                  projection=lambda: (projection.copy(), (200, 200)))

    qtbot.mousePress(viewport, Qt.LeftButton, Qt.MetaModifier, pos=QPoint(85, 85))
    qtbot.mouseRelease(viewport, Qt.LeftButton, Qt.MetaModifier, pos=QPoint(115, 115))
    projection[0, 3] = -.5

    qtbot.waitUntil(lambda: bool(received))
    assert received == [("front",)]
