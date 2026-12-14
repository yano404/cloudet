"""Present project commands and recent folders before a project is opened."""

from collections import defaultdict
from datetime import datetime
from functools import partial
from pathlib import Path

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QIcon, QPalette
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QStyle, QStyledItemDelegate, QStyleOptionButton,
    QStyleOptionViewItem, QStylePainter, QTreeView, QVBoxLayout, QWidget,
)

import cloudet
from cloudet.gui.common.action_menu import action_menu
from cloudet.gui.common.commands import CommandButton
from cloudet.gui.common.icons import app_icon, project_folder_icon
from cloudet.gui.common.appearance import muted_text
from cloudet.gui.common.widgets import muted_label
from cloudet.gui.common.record_items import RecordCell, RecordTreeModel, TreeRecord


_BRAND_ICON_PX = 44  # Logical size of the Cloudet mark in the opening panel.
_COMMAND_ICON_PX = 17  # Match the height of the project command captions.
_COMMAND_INSET_PX = 10  # Space from the native button border to the icon.
_ROW_INSET_PX = 8  # Padding around both lines of each recent project.


class WelcomePanel(QWidget):
    """Offer the same open commands as the menu and list their recent destinations."""

    def __init__(self, actions, recent, open_project):
        super().__init__()
        self.recent = recent
        self.open_project = open_project
        self.setBackgroundRole(QPalette.Base)
        self.setAutoFillBackground(True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(16)
        layout.addLayout(self._commands(actions), 4)
        divider = QFrame(self)
        divider.setFrameShape(QFrame.VLine)
        divider.setFrameShadow(QFrame.Sunken)
        layout.addWidget(divider)
        layout.addLayout(self._recent_projects(), 5)
        self.refresh()

    def _commands(self, actions):
        left = QVBoxLayout()
        left.addLayout(self._brand())
        left.addSpacing(10)
        left.addWidget(muted_label(
            "Mark faces and markers in point clouds, register the scans, and measure the objects.",
        ))
        left.addSpacing(10)
        colour = self.palette().color(QPalette.ButtonText)
        for label, action, create in zip(("New project…", "Open project…"), actions, (True, False)):
            button = _ProjectButton(action, caption=label)
            button.setIcon(project_folder_icon(colour, create=create))
            button.setIconSize(QSize(_COMMAND_ICON_PX, _COMMAND_ICON_PX))
            left.addWidget(button)
        left.addSpacing(8)
        left.addWidget(muted_label("A project is a folder. New project makes an empty one; add scans in Mark."))
        left.addStretch()
        return left

    def _brand(self):
        layout = QHBoxLayout()
        mark = QLabel()
        size = QSize(_BRAND_ICON_PX, _BRAND_ICON_PX)
        mark.setFixedSize(size)
        mark.setAlignment(Qt.AlignCenter)
        mark.setPixmap(app_icon().pixmap(size, self.devicePixelRatioF()))
        layout.addWidget(mark)
        words = QVBoxLayout()
        words.setSpacing(0)
        title = QLabel("Cloudet")
        font = title.font()
        font.setPointSizeF(font.pointSizeF() * 1.55)
        font.setBold(True)
        title.setFont(font)
        words.addWidget(title)
        words.addWidget(muted_label(f"version {cloudet.__version__}"))
        layout.addLayout(words, 1)
        return layout

    def _recent_projects(self):
        right = QVBoxLayout()
        right.addWidget(muted_label("Recent projects"))
        self.tree = QTreeView(self)
        self.projects_model = RecordTreeModel(("Project",), self.tree)
        self.tree.setModel(self.projects_model)
        self.tree.setRootIsDecorated(False)
        self.tree.setHeaderHidden(True)
        self.tree.setItemDelegate(_RecentProjectRows(self.tree))
        self.tree.doubleClicked.connect(self._open)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._context_menu)
        right.addWidget(self.tree, 1)
        right.addWidget(muted_label("Double-click to open · the list is kept on this computer"))
        return right

    def refresh(self):
        """Display saved folders and mark unavailable entries without dropping them."""
        entries = self.recent.entries()
        parents_by_name = defaultdict(set)
        for entry in entries:
            parents_by_name[entry.folder.name].add(entry.folder.parent)
        today = datetime.now().astimezone().date()
        rows = []
        for entry in entries:
            folder = entry.folder
            location = _recent_location(folder.parent, parents_by_name[folder.name])
            stamp = entry.opened.astimezone()
            date = stamp.strftime("opened today %H:%M" if stamp.date() == today else "%Y-%m-%d %H:%M")
            available = entry.available
            note = date if available else "folder not found"
            summary = f"{location} · {note}"
            cell = RecordCell(folder.name or str(folder), f"{folder}\n{summary}",
                              colour=None if available else muted_text(self.palette()),
                              other_roles=((Qt.AccessibleDescriptionRole, summary),))
            rows.append(TreeRecord(str(folder), (cell,)))
        self.projects_model.present_branches(rows)

    def _open(self, index):
        folder = Path(index.data(Qt.UserRole))
        self.open_project(folder)
        if not folder.is_dir():
            self.refresh()

    def _context_menu(self, point):
        index = self.tree.indexAt(point)
        if index.isValid():
            folder = Path(index.data(Qt.UserRole))
            action_menu(self.tree, self.tree.viewport().mapToGlobal(point),
                        (("Remove from recent projects", partial(self._forget_project, folder)),))

    def _forget_project(self, folder):
        self.recent.remove(folder)
        self.refresh()


def _recent_location(parent, alternatives):
    """Expose the shortest part of the location that distinguishes a same-named folder."""
    if len(alternatives) > 1:
        for length in range(1, len(parent.parts) + 1):
            suffix = parent.parts[-length:]
            if all(other == parent or other.parts[-length:] != suffix for other in alternatives):
                return str(Path(*suffix))
    head, remainder = parent.parts[:3], parent.parts[3:]
    if len(remainder) <= 1:
        return str(parent)
    return str(Path(*head, "…", remainder[-1]))


class _ProjectButton(CommandButton):
    """Use the platform button exterior with a left-aligned icon and caption."""

    def paintEvent(self, _event):  # noqa: N802 (Qt)
        painter = QStylePainter(self)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        text = option.text
        option.text = ""
        option.icon = QIcon()
        painter.drawControl(QStyle.CE_PushButton, option)

        contents = self.style().subElementRect(QStyle.SE_PushButtonContents, option, self)
        contents.adjust(_COMMAND_INSET_PX, 0, -_COMMAND_INSET_PX, 0)
        if option.state & QStyle.State_Sunken:
            contents.translate(self.style().pixelMetric(QStyle.PM_ButtonShiftHorizontal),
                               self.style().pixelMetric(QStyle.PM_ButtonShiftVertical))
        box = QRect(contents.x(), contents.center().y() - _COMMAND_ICON_PX // 2,
                    _COMMAND_ICON_PX, _COMMAND_ICON_PX)
        self.icon().paint(painter, box)
        contents.setLeft(box.right() + _COMMAND_INSET_PX)
        painter.drawItemText(contents, Qt.AlignLeft | Qt.AlignVCenter, option.palette,
                             self.isEnabled(), text, QPalette.ButtonText)
        painter.end()


class _RecentProjectRows(QStyledItemDelegate):
    """Render a project's name and location with the native selection background."""

    @staticmethod
    def _caption_font(font):
        caption = QFont(font)
        caption.setPointSizeF(font.pointSizeF() * 0.9)
        return caption

    def sizeHint(self, option, index):  # noqa: N802 (Qt)
        size = super().sizeHint(option, index)
        lines = option.fontMetrics.height() + QFontMetrics(self._caption_font(option.font)).height()
        return QSize(size.width(), lines + 2 * _ROW_INSET_PX)

    def paint(self, painter, option, index):
        row = QStyleOptionViewItem(option)
        self.initStyleOption(row, index)
        name, row.text = row.text, ""
        palette = row.palette
        selected = bool(row.state & QStyle.State_Selected)
        if selected:
            base = palette.color(QPalette.Base)
            accent = palette.color(QPalette.Highlight)
            tint = QColor.fromRgbF(*(0.82 * a + 0.18 * b for a, b in zip(base.getRgbF(), accent.getRgbF())))
            palette.setColor(QPalette.Highlight, tint)
        row.widget.style().drawControl(QStyle.CE_ItemViewItem, row, painter, row.widget)
        painter.save()
        area = row.rect.adjusted(_ROW_INSET_PX, _ROW_INSET_PX, -_ROW_INSET_PX, 0)
        painter.setPen(palette.color(QPalette.Text))
        painter.setFont(row.font)
        painter.drawText(area, Qt.AlignTop, row.fontMetrics.elidedText(name, Qt.ElideRight, area.width()))

        caption_font = self._caption_font(row.font)
        caption = index.data(Qt.AccessibleDescriptionRole) or ""
        painter.setFont(caption_font)
        painter.setPen(muted_text(palette))
        area.setTop(area.top() + row.fontMetrics.height())
        painter.drawText(area, Qt.AlignTop, self._caption(caption, QFontMetrics(caption_font), area.width()))
        painter.setPen(palette.color(QPalette.Midlight))
        painter.drawLine(row.rect.bottomLeft(), row.rect.bottomRight())
        painter.restore()

    @staticmethod
    def _caption(text, metrics, width):
        location, separator, opened = text.partition(" · ")
        if not separator:
            return metrics.elidedText(text, Qt.ElideRight, width)
        if metrics.horizontalAdvance(text) <= width:
            return text
        location_width = metrics.horizontalAdvance(location)
        remaining = width - location_width - metrics.horizontalAdvance(separator)
        if remaining > metrics.horizontalAdvance("…"):
            return location + separator + metrics.elidedText(opened, Qt.ElideRight, remaining)
        return metrics.elidedText(location, Qt.ElideRight, width)
