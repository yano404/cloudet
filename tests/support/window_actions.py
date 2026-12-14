"""Drive Qt controls and inspect the values they present."""

from PySide6.QtCore import QItemSelectionModel, QModelIndex, QPoint, QPointF, QEvent, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton, QTabBar

from cloudet.gui.measure.stages import MeasureStage


def button(widget, caption):
    """Find a button by the text shown to the operator."""
    matches = [item for item in widget.findChildren(QPushButton) if item.text() == caption]
    assert len(matches) == 1, (caption, len(matches))
    return matches[0]


def choose_measure_stage(page, stage):
    """Click the stage in the Qt selector used by headless tests."""
    tabs = page.stages.selector.findChild(QTabBar)
    index = tuple(MeasureStage).index(stage)
    QTest.mouseClick(tabs, Qt.LeftButton, pos=tabs.tabRect(index).center())


def stage_caption(page, stage):
    """Read the caption displayed for a Measure stage."""
    tabs = page.stages.selector.findChild(QTabBar)
    return tabs.tabText(tuple(MeasureStage).index(stage))


def table_rows(table):
    """Read the text in the table's current row and column order."""
    model = table.model()
    return [
        ["" if (value := model.index(row, column).data()) is None else str(value)
         for column in range(model.columnCount())]
        for row in range(model.rowCount())
    ]


def table_records(table):
    """Read the record payloads displayed in the current view order."""
    model = table.model()
    return [table.record_at(model.index(row, 0)) for row in range(model.rowCount())]


def headers(table):
    """Read the displayed column labels."""
    model = table.model()
    return [model.headerData(column, Qt.Horizontal) for column in range(model.columnCount())]


def click_column(header, column):
    """Click a header section as the operator does."""
    point = header.viewport().rect().center()
    point.setX(header.sectionViewportPosition(column) + header.sectionSize(column) // 2)
    QTest.mouseClick(header.viewport(), Qt.LeftButton, pos=point)


def tree_command(tree, row, caption):
    """Open the right-click menu for a revealed row and run one command."""
    if isinstance(row, QModelIndex):
        parent = row.parent()
        while parent.isValid():
            tree.expand(parent)
            parent = parent.parent()
        tree.scrollTo(row)
        point = tree.visualRect(row).center()
    else:
        parent = row.parent()
        while parent is not None:
            parent.setExpanded(True)
            parent = parent.parent()
        tree.scrollToItem(row)
        point = tree.visualItemRect(row).center()
    tree.customContextMenuRequested.emit(point)
    menu = QApplication.activePopupWidget()
    assert menu is not None
    try:
        next(action for action in menu.actions() if action.text() == caption).trigger()
    finally:
        menu.close()


def tree_rows(model, parent=QModelIndex()):
    """Visit the indices of the Qt model in display order."""
    for row in range(model.rowCount(parent)):
        index = model.index(row, 0, parent)
        yield index
        yield from tree_rows(model, index)


def tree_row(tree, key):
    """Find a Browser index by its stable attached selection key."""
    return next(index for index in tree_rows(tree.model()) if index.data(Qt.UserRole) == key)


def select_tree_row(tree, key):
    """Add the Browser row to the selection."""
    tree.selectionModel().select(tree_row(tree, key), QItemSelectionModel.Select | QItemSelectionModel.Rows)


def tab(tabs, caption):
    """Activate a tab by its displayed label."""
    index, = (index for index in range(tabs.count()) if tabs.tabText(index) == caption)
    tabs.setCurrentIndex(index)
    return tabs.currentWidget()


def drag(widget, start, end, modifiers=Qt.NoModifier):
    """Send a left-button drag with the same modifiers on each event."""
    for kind, point, button_pressed, held_buttons in (
        (QEvent.MouseButtonPress, start, Qt.LeftButton, Qt.LeftButton),
        (QEvent.MouseMove, (start + end) / 2, Qt.NoButton, Qt.LeftButton),
        (QEvent.MouseMove, end, Qt.NoButton, Qt.LeftButton),
        (QEvent.MouseButtonRelease, end, Qt.LeftButton, Qt.NoButton),
    ):
        event = QMouseEvent(kind, QPointF(point), QPointF(widget.mapToGlobal(point)),
                            button_pressed, held_buttons, modifiers)
        QApplication.sendEvent(widget, event)


def screen_point(plotter, xyz):
    """Project a named 3D point into Qt viewport coordinates."""
    renderer = plotter.renderer
    renderer.SetWorldPoint(*xyz, 1.0)
    renderer.WorldToDisplay()
    x, y, _ = renderer.GetDisplayPoint()
    width, height = plotter.ren_win.GetSize()
    return QPoint(round(x * plotter.width() / width), round((1.0 - y / height) * plotter.height()))


def visible_scans(window, *scans):
    """Whether the named scan points are visible in the shared 3D view."""
    scene = window.view3d.scene
    return scene is not None and all(any(actor.GetVisibility() for actor in scene.actors_for("scan", scan))
                                     for scan in scans)


def wait_for_result(qtbot, ready, *, timeout=60_000):
    """Wait for an observable Qt result, accepting a truthy collection."""
    qtbot.waitUntil(lambda: bool(ready()), timeout=timeout)
