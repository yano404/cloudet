"""Browse the objects, faces and recorded sources being measured."""

from collections import Counter

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout, QHeaderView, QLabel, QPushButton, QSizePolicy, QTabWidget, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from cloudet.gui.common.scan_row import set_scan_dot
from cloudet.gui.common.tree_updates import current_tree_key, rebuild_tree, select_tree_key


def face_sources_text(face):
    """Summarize the different scans and assigned photogrammetry points."""
    scans = len({source.scan for source in face.sources})
    parts = []
    if scans:
        parts.append(f"{scans} scan" if scans == 1 else f"{scans} scans")
    if face.photo:
        parts.append(f"{len(face.photo)} photo" if scans else "photo only")
    return " · ".join(parts) or "no sources"


class MeasureBrowser(QTabWidget):
    """Present the saved object tree and retain its selection on reload."""

    def __init__(self, settings, colour, selected):
        super().__init__()
        self.colour = colour
        self.selected = selected
        self.items = {}
        page = QWidget()
        layout = QVBoxLayout(page)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["object › face › source", "flag"])
        header = self.tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tree.currentItemChanged.connect(lambda *_: self.selected(current_tree_key(self.tree)))
        self.notice = QLabel()
        self.notice.setTextFormat(Qt.PlainText)
        self.notice.setWordWrap(True)
        self.notice.hide()
        layout.addWidget(self.notice)
        layout.addWidget(self.tree, 1)
        actions = QHBoxLayout()
        self.new_object = self._action("New object…", actions)
        self.move = self._action("Move to face…", actions)
        layout.addLayout(actions)
        self.card = QLabel("")
        self.card.setObjectName("card")
        self.card.setTextFormat(Qt.PlainText)
        self.card.setWordWrap(True)
        self.card.hide()
        layout.addWidget(self.card)
        self.addTab(page, "Objects")
        self.addTab(settings, "Settings")

    @staticmethod
    def _action(text, layout):
        action = QPushButton(text)
        action.setSizePolicy(QSizePolicy.Ignored, action.sizePolicy().verticalPolicy())
        action.setEnabled(False)
        layout.addWidget(action, 1)
        return action

    def fill(self, objects):
        """Show objects, unassigned faces and one row per saved source."""
        selection = current_tree_key(self.tree)
        with rebuild_tree(self.tree):
            self.items.clear()
            for owner in objects.objects:
                count = len(owner.faces)
                node = self._row(("object", owner.id), owner.name, f"{count} face" if count == 1 else f"{count} faces")
                for face in owner.faces:
                    self._face(node, face)
            unassigned = self._row(("unassigned",), "Unassigned", str(len(objects.unassigned)))
            for face in objects.unassigned:
                self._face(unassigned, face)
        self._reveal(self.items.get(selection))
        if select_tree_key(self.tree, self.items, selection) is None:
            self.selected(None)

    @staticmethod
    def _reveal(item):
        while item is not None and item.parent() is not None:
            item = item.parent()
            item.setExpanded(True)

    def choose_face(self, face_id):
        """Select and reveal a face after an edit or a Pick."""
        item = self.items.get(("face", face_id))
        self._reveal(item)
        if item is not None:
            self.tree.setCurrentItem(item)
            self.tree.scrollToItem(item)

    def _row(self, key, title, flag="", *, parent=None):
        item = QTreeWidgetItem([title, flag])
        item.setToolTip(0, title)
        item.setData(0, Qt.UserRole, key)
        if parent is None:
            self.tree.addTopLevelItem(item)
        else:
            parent.addChild(item)
        self.items[key] = item
        return item

    def _face(self, parent, face):
        node = self._row(("face", face.id), face.name, face_sources_text(face), parent=parent)
        for index, source in enumerate(face.sources):
            title = source.label()
            flag = "no saved points" if source.kind == "pick" and source.region is None else ""
            item = self._row(("source", face.id, index), title, flag, parent=node)
            set_scan_dot(item, source.scan, self.colour)
        if face.photo:
            self._row(("photogrammetry", face.id), f"photogrammetry · {len(face.photo)} points", parent=node)

    def show_card(self, text):
        """Show the selected row's short description."""
        self.card.setText(text)
        self.card.setVisible(bool(text))

    def show_notice(self, text):
        """Keep an object read failure visible while the viewport reads scans."""
        self.notice.setText(text)
        self.notice.setVisible(bool(text))

    def show_fit_usage(self, objects, record):
        """Distinguish saved assignments from sources that produced a fit."""
        for _, face in objects.faces():
            fitted = record.face(face.id) if record is not None and record.is_current else None
            labels = Counter(fitted.sources if fitted else ())
            warnings = "\n".join(fitted.warnings) if fitted else ""
            for index, source in enumerate(face.sources):
                item = self.items.get(("source", face.id, index))
                if item is not None:
                    self._flag_source(item, source.label(), labels, fitted, warnings)
            photo = self.items.get(("photogrammetry", face.id))
            if photo is not None:
                self._flag_source(photo, "photogrammetry", labels, fitted, warnings)

    @staticmethod
    def _flag_source(item, label, labels, fitted, warnings):
        used = labels[label] > 0
        if used:
            labels[label] -= 1
        item.setText(1, "not fitted" if fitted is not None and not used else "")
        item.setToolTip(1, warnings if fitted is not None and not used else "")
