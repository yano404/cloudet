"""Present project commands and recent folders before a project is opened."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHeaderView, QHBoxLayout, QLabel, QMenu, QPushButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

import cloudet


class WelcomePanel(QWidget):
    """Offer the same open commands as the menu and list their recent destinations."""

    def __init__(self, actions, recent, open_project):
        super().__init__()
        self.recent = recent
        self.open_project = open_project
        layout = QHBoxLayout(self)
        left = QVBoxLayout()
        left.addStretch()
        title = QLabel("Cloudet")
        font = title.font()
        font.setPointSizeF(font.pointSizeF() * 2)
        font.setBold(True)
        title.setFont(font)
        left.addWidget(title)
        left.addWidget(QLabel(f"Version {cloudet.__version__}"))
        description = QLabel("Mark faces and markers in point clouds, register the scans, and measure the objects.")
        description.setWordWrap(True)
        left.addWidget(description)
        for label, action in zip(("New project…", "Open project…"), actions):
            button = QPushButton(label, self)
            button.clicked.connect(action.trigger)
            left.addWidget(button)
        help_line = QLabel("A project is a folder that holds its scans and results.")
        help_line.setWordWrap(True)
        left.addWidget(help_line)
        left.addStretch()
        layout.addLayout(left, 1)

        right = QVBoxLayout()
        right.addWidget(QLabel("Recent projects"))
        self.tree = QTreeWidget()
        self.tree.setRootIsDecorated(False)
        self.tree.setHeaderLabels(["Name", "Folder", "Last opened"])
        header = self.tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.tree.itemDoubleClicked.connect(self._open)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._context_menu)
        right.addWidget(self.tree)
        layout.addLayout(right, 2)
        self.refresh()

    def refresh(self):
        """Display saved folders and mark unavailable entries without dropping them."""
        self.tree.clear()
        for entry in self.recent.entries():
            stamp = entry.opened.astimezone().strftime("%Y-%m-%d %H:%M")
            item = QTreeWidgetItem([entry.folder.name or str(entry.folder), str(entry.folder), stamp])
            item.setToolTip(1, str(entry.folder))
            item.setData(0, Qt.UserRole, str(entry.folder))
            if not entry.available:
                item.setText(1, f"{entry.folder} · folder not found")
                item.setToolTip(1, item.text(1))
                colour = self.palette().brush(self.palette().ColorGroup.Disabled, self.palette().ColorRole.Text)
                for column in range(self.tree.columnCount()):
                    item.setForeground(column, colour)
            self.tree.addTopLevelItem(item)

    def _open(self, item, _column):
        folder = Path(item.data(0, Qt.UserRole))
        if folder.is_dir():
            self.open_project(folder)
        else:
            self.refresh()

    def _context_menu(self, point):
        item = self.tree.itemAt(point)
        if item is not None:
            menu = QMenu(self)
            remove = menu.addAction("Remove from recent projects")
            if menu.exec(self.tree.viewport().mapToGlobal(point)) is remove:
                self.recent.remove(Path(item.data(0, Qt.UserRole)))
                self.refresh()
