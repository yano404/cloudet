"""Browse the objects, faces and recorded sources being measured."""

from collections import defaultdict, deque

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout, QHeaderView, QLabel, QPushButton, QSizePolicy, QTabWidget, QTreeWidget,
    QVBoxLayout, QWidget,
)

from cloudet.data.scan_colours import object_colour
from cloudet.gui.common.scan_row import set_scan_dot
from cloudet.gui.common.probability_marks import test_colour
from cloudet.gui.common.tree_updates import (
    append_tree_row, current_tree_key, expand_tree_parents, rebuild_tree, select_tree_key,
)
from cloudet.measure.review_sources import review_sources
from cloudet.measure.source_identity import SourceIdentity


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

    def __init__(self, settings, colour, selected, source_order):
        super().__init__()
        self.colour = colour
        self.selected = selected
        self.source_order = source_order
        self.items = {}
        page = QWidget()
        layout = self.objects_layout = QVBoxLayout(page)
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
        self.actions = QWidget()
        actions = QHBoxLayout(self.actions)
        actions.setContentsMargins(0, 0, 0, 0)
        self.new_object = self._action("New object…", actions)
        self.move = self._action("Move points to…", actions)
        layout.addWidget(self.actions)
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

    def mount_build_actions(self, controls):
        """Place the construction controls above the object tree in Build."""
        self.objects_layout.insertWidget(0, controls)

    def mount_inspection(self, panel):
        """Allow the Inspect list to occupy the catalog's space."""
        self.inspection = panel
        self.objects_layout.addWidget(panel, 1)

    def show_inspection(self, active):
        """Use the catalog in Faces and Build, and the issue list in Inspect."""
        self.tree.setVisible(not active)
        self.actions.setVisible(not active)
        self.card.setVisible(not active and bool(self.card.text()))
        self.inspection.setVisible(active)

    def fill(self, objects):
        """Show objects, unassigned faces and one row per saved source."""
        selection = current_tree_key(self.tree)
        expanded = {key: row.isExpanded() for key, row in self.items.items() if key[0] in ("object", "unassigned")}
        with rebuild_tree(self.tree):
            self.items.clear()
            ids = tuple(owner.id for owner in objects.objects)
            for owner in objects.objects:
                count = len(owner.faces)
                node = self._row(("object", owner.id), owner.name, f"{count} face" if count == 1 else f"{count} faces")
                set_scan_dot(node, owner.id, lambda identity: object_colour(identity, ids))
                for face in owner.faces:
                    self._face(node, face)
                node.setExpanded(expanded.get(('object', owner.id), True))
            unassigned = self._row(("unassigned",), "Unassigned", str(len(objects.unassigned)))
            for face in objects.unassigned:
                self._face(unassigned, face)
            unassigned.setExpanded(expanded.get(('unassigned',), True))
        expand_tree_parents(self.items.get(selection))
        if select_tree_key(self.tree, self.items, selection) is None:
            self.selected(None)

    def choose_face(self, face_id):
        """Select and reveal a face after an edit or a Pick."""
        item = self.items.get(("face", face_id))
        expand_tree_parents(item)
        if item is not None:
            self.tree.setCurrentItem(item)
            self.tree.scrollToItem(item)

    def _row(self, key, title, flag="", *, parent=None):
        item = append_tree_row(self.tree, [title, flag], key, parent=parent)
        item.setToolTip(0, title)
        self.items[key] = item
        return item

    def _face(self, parent, face):
        node = self._row(("face", face.id), face.name, face_sources_text(face), parent=parent)
        ordered = sorted(face.sources, key=lambda source: self.source_order(source.scan, source.label()))
        for source in ordered:
            title = source.label()
            flag = "no saved points" if source.kind == "pick" and source.point_count is None else ""
            item = self._row(("source", face.id, SourceIdentity.attached(source)), title, flag, parent=node)
            set_scan_dot(item, source.scan, self.colour)
        if face.photo:
            self._row(("photogrammetry", face.id), f"photogrammetry · {len(face.photo)} points", parent=node)

    def show_card(self, text):
        """Show the selected row's short description."""
        self.card.setText(text)
        self.card.setVisible(bool(text) and self.tree.isVisible())

    def show_notice(self, text):
        """Keep an object read failure visible while the viewport reads scans."""
        self.notice.setText(text)
        self.notice.setVisible(bool(text))

    def show_fit_usage(self, objects, record):
        """Distinguish saved assignments from sources that produced a fit."""
        for _, face in objects.faces():
            fitted = record.face(face.id) if record is not None and record.is_current else None
            comparisons = review_sources(record, face.id)
            labels = defaultdict(deque)
            for source in comparisons:
                labels[source.comparison.label].append(source)
            warnings = "\n".join(fitted.warnings) if fitted else ""
            group = self.items["face", face.id]
            disagrees = any(source.comparison.disagrees for source in comparisons)
            group.setText(1, "⚠ sources disagree" if disagrees else face_sources_text(face))
            group.setForeground(1, test_colour("suspect" if disagrees else "ok"))
            group.setToolTip(1, face_sources_text(face))
            for source in face.sources:
                item = self.items.get(("source", face.id, SourceIdentity.attached(source)))
                if item is not None:
                    self._flag_source(item, source.label(), labels, fitted, warnings,
                                      missing=source.kind == "pick" and source.point_count is None)
            photo = self.items.get(("photogrammetry", face.id))
            if photo is not None:
                self._flag_source(photo, "photogrammetry", labels, fitted, warnings)

    @staticmethod
    def _flag_source(item, label, labels, fitted, warnings, *, missing=False):
        review_source = labels[label].popleft() if labels[label] else None
        if review_source is not None and review_source.comparison.disagrees:
            text, tip = "⚠", review_source.advice or "Check this source in Review."
        elif fitted is not None and review_source is None:
            text, tip = "not fitted", warnings
        else:
            text, tip = ("no saved points" if missing else ""), ""
        item.setText(1, text)
        item.setToolTip(1, tip)
        item.setForeground(1, test_colour("suspect" if text == "⚠" else "ok"))


    def show_acquisition(self, objects, result, photo_available, record, approved):
        """Show acquired scan counts and explain why an empty face was not found."""
        for _, face in objects.faces():
            item = self.items["face", face.id]
            if face.id in approved:
                item.setText(1, "checked")
                continue
            found = result(face.id)
            fit = record.face(face.id) if record is not None and record.is_current else None
            if found is not None and found.stale:
                item.setText(1, "not found")
                item.setToolTip(1, found.reason)
                continue
            if fit is not None and fit.plane is not None and "⚠" in item.text(1):
                continue
            scans = {source.scan for source in face.sources}
            if found is not None:
                scans.update(found.scans)
            text = f"✓ {len(scans)} scan{'s' if len(scans) != 1 else ''}" if scans else None
            if text is None:
                count = len(set(face.photo) - set(face.excluded_photo))
                text = found.reason if found is not None else (
                    f"{count} photo" if photo_available and count else "no photogrammetry points")
            item.setText(1, text)
            item.setToolTip(1, text)
