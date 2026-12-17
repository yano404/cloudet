"""Keep a visible export mark clear of an adjacent cell's help."""

from PySide6.QtCore import QEvent, QPoint, QRect, QSize, Qt
from PySide6.QtGui import QHelpEvent, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QHeaderView, QLabel, QStyle, QStyleOptionViewItem, QTreeView

from cloudet.gui.common.notices import AnchoredHelp


def test_help_avoids_a_display_only_check(qtbot):
    tree = QTreeView()
    tree.setLayoutDirection(Qt.LeftToRight)
    model = QStandardItemModel(tree)
    model.setHorizontalHeaderLabels(["dimension", "uncertainty", "export"])
    uncertainty = QStandardItem("12.7 µm")
    message = "Combined standard uncertainty"
    uncertainty.setToolTip(message)
    uncertainty.setSizeHint(QSize(100, 22))
    check = QStandardItem()
    check.setData(Qt.Checked, Qt.CheckStateRole)
    check.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
    model.appendRow([QStandardItem("Width"), uncertainty, check])
    tree.setModel(model)
    tree.setRootIsDecorated(False)
    tree.header().setSectionResizeMode(QHeaderView.Fixed)
    for column, width in enumerate((185, 105, 70)):
        tree.setColumnWidth(column, width)
    tree.resize(415, 140)
    qtbot.addWidget(tree)
    tree.move(tree.screen().availableGeometry().topLeft() + QPoint(35, 50))
    tree.show()
    qtbot.waitUntil(tree.isVisible)

    viewport = tree.viewport()
    target = model.index(0, 1)
    marked = model.index(0, 2)
    area = tree.visualRect(target)
    assert not area.isEmpty() and viewport.rect().contains(area)
    assert tree.indexAt(area.center()) == target
    assert marked.data(Qt.CheckStateRole) == Qt.Checked
    assert not marked.flags() & Qt.ItemIsUserCheckable
    def visual_indicator():
        style = QStyleOptionViewItem()
        style.initFrom(tree)
        tree.itemDelegateForIndex(marked).initStyleOption(style, marked)
        style.rect = tree.visualRect(marked)
        if not style.features & QStyleOptionViewItem.HasCheckIndicator:
            return None
        return tree.style().subElementRect(QStyle.SE_ItemViewItemCheckIndicator, style, tree)

    indicator = visual_indicator()
    assert indicator is not None and not indicator.isEmpty() and viewport.rect().contains(indicator)
    assert tree.indexAt(indicator.center()) == marked

    def to_screen(rect):
        return QRect(viewport.mapToGlobal(rect.topLeft()), rect.size())

    def layout():
        return (to_screen(tree.visualRect(target)), to_screen(tree.visualRect(marked)),
                tuple(tree.columnWidth(column) for column in range(model.columnCount())))

    original_layout = layout()
    target_box, mark_cell, _ = original_layout
    check_box = to_screen(indicator)
    assert tree.layoutDirection() == Qt.LeftToRight and mark_cell.left() == target_box.right() + 1
    assert mark_cell.contains(check_box)

    help_popup = AnchoredHelp(tree)
    help_popup.watch_column(tree, "uncertainty")

    def show_help():
        point = area.center()
        assert tree.indexAt(point) == target and layout() == original_layout
        event = QHelpEvent(QEvent.ToolTip, point, viewport.mapToGlobal(point))
        assert help_popup.handle_help_event(viewport, event)
        label = tree.findChild(QLabel, "anchoredHelp")
        assert label is not None and label.isVisible() and label.text() == message
        popup = label.frameGeometry()
        assert tree.screen().availableGeometry().contains(popup)
        assert not popup.intersects(target_box)
        assert popup.intersects(target_box.adjusted(-1, -1, 1, 1))
        return popup

    check.setData(None, Qt.CheckStateRole)
    assert visual_indicator() is None and marked.data(Qt.CheckStateRole) is None
    popup_without_mark = show_help()
    print("without mark", original_layout, "indicator area", check_box, "help", popup_without_mark)
    assert popup_without_mark.contains(check_box), (popup_without_mark, check_box)
    help_popup.dismiss_help()

    check.setData(Qt.Checked, Qt.CheckStateRole)
    assert visual_indicator() == indicator and not marked.flags() & Qt.ItemIsUserCheckable
    popup_with_mark = show_help()
    print("with mark", layout(), "indicator area", check_box, "help", popup_with_mark)
    assert not popup_with_mark.intersects(check_box), (popup_with_mark, check_box)
