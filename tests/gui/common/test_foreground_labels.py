from PySide6.QtCore import QRectF

from cloudet.gui.common.foreground_label_layout import label_position


def test_moves_text_outside_adjacent_symbols():
    frame = QRectF(0, 0, 200, 150)
    label = QRectF(70, 60, 100, 16)
    marks = [QRectF(72, 54, 16, 16), QRectF(92, 63, 16, 16)]

    placed = QRectF(label)
    placed.moveTopLeft(label_position(label, frame, marks))

    assert all(not placed.intersects(mark) for mark in marks)


def test_keeps_clear_text_near_its_anchor():
    frame = QRectF(0, 0, 200, 150)
    label = QRectF(70, 60, 100, 16)

    assert label_position(label, frame, [QRectF(40, 58, 16, 16)]) == label.topLeft()
