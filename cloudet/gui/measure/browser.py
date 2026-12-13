"""Browse the objects, faces and recorded sources being measured."""

from collections import Counter, defaultdict, deque

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout, QHeaderView, QLabel, QPushButton, QSizePolicy, QTabWidget, QTreeWidget,
    QVBoxLayout, QWidget,
)

from cloudet.data.scan_colours import object_colour
from cloudet.gui.common.catalogue_selection import CatalogueTreeSelection, MEASURE_TYPES, catalogue_row_key
from cloudet.gui.common.scan_row import set_scan_dot
from cloudet.gui.common.status_marks import test_colour
from cloudet.gui.common.tree_updates import append_tree_row, rebuild_tree
from cloudet.gui.measure.inspection_panel import issue_label
from cloudet.gui.measure.next_pick import FaceNameEditor
from cloudet.gui.project_selection import FaceInputKey, FaceKey
from cloudet.measure.inspection import IssueKind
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


def displayed_scan_sources(face, acquired):
    """Describe the scan sources still included in this face."""
    sources = tuple(face.sources)
    if acquired is not None and not acquired.stale:
        sources += acquired.sources
    excluded = set(face.decisions.excluded_scans)
    return tuple(source for source in sources if source.scan not in excluded)


class MeasureBrowser(QTabWidget):
    """Present the saved object tree and retain its selection on reload."""

    def __init__(self, settings, colour, state, selected, source_order):
        super().__init__()
        self.colour = colour
        self.selected = selected
        self.source_order = source_order
        self.items = {}
        page = QWidget()
        layout = self.objects_layout = QVBoxLayout(page)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["object › face", "found"])
        header = self.tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.Interactive)
        header.resizeSection(1, self.tree.fontMetrics().horizontalAdvance("✓ 99 scans") + self.tree.indentation())
        self.tree_selection = CatalogueTreeSelection(state, self.tree, self._catalogue_item, key_types=MEASURE_TYPES)
        self.tree.itemSelectionChanged.connect(self._take_catalogue_choice)
        self.notice = QLabel()
        self.notice.setTextFormat(Qt.PlainText)
        self.notice.setWordWrap(True)
        self.notice.hide()
        layout.addWidget(self.notice)
        layout.addWidget(self.tree, 1)
        self.actions = QWidget()
        actions = QHBoxLayout(self.actions)
        actions.setContentsMargins(0, 0, 0, 0)
        self._face_actions = actions
        self.new_object = self._action("New object…", actions)
        self.face_name_editor = FaceNameEditor()
        layout.addWidget(self.face_name_editor)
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

    def mount_find_actions(self, find, cancel):
        """Keep acquisition controls immediately above the Faces tree."""
        row = QHBoxLayout()
        row.addWidget(find, 1)
        row.addWidget(cancel)
        self.objects_layout.insertLayout(0, row)

    def mount_face_controls(self, next_pick, mark_plane):
        """Keep commands for the next Pick directly below the tree."""
        self._face_actions.insertWidget(0, next_pick.new_face, 1)
        self.objects_layout.insertWidget(self.objects_layout.indexOf(self.actions), next_pick)
        self.objects_layout.insertWidget(self.objects_layout.indexOf(self.actions), mark_plane)

    def mount_solution_notice(self, solution, retry):
        """Put measurement cards below the Browser's active list."""
        self.objects_layout.addWidget(solution)
        self.objects_layout.addWidget(retry, 0, Qt.AlignLeft)

    def mount_inspection(self, panel):
        """Allow the Inspect list to occupy the catalog's space."""
        self.inspection = panel
        self.objects_layout.addWidget(panel, 1)

    def show_inspection(self, active):
        """Use the catalog in Faces and Build, and the issue list in Inspect."""
        self.tree.setVisible(not active)
        self.actions.setVisible(not active)
        self.card.setVisible(not active and bool(self.card.text()))
        if active:
            self.inspection.mount_face_card()
        else:
            self.objects_layout.insertWidget(self.objects_layout.indexOf(self.card), self.inspection.face_card)
        self.inspection.setVisible(active)

    def fill(self, objects):
        """Show objects, unassigned faces and one row per saved source."""
        previous = self.tree_selection.displayed_key()
        expanded = {key: row.isExpanded() for key, row in self.items.items() if key[0] == "object"}
        with rebuild_tree(self.tree):
            self.items.clear()
            ids = tuple(owner.id for owner in objects.objects)
            for scope in objects.scopes(include_empty=True):
                count = len(scope.faces)
                flag = str(count) if scope.owner is None else f"{count} face" if count == 1 else f"{count} faces"
                key = ("object", scope.identity)
                node = self._row(key, scope.name, flag)
                if scope.owner is not None:
                    set_scan_dot(node, scope.identity, lambda identity: object_colour(identity, ids))
                for face in scope.faces:
                    self._face(node, face)
                node.setExpanded(expanded.get(key, True))
        self.tree_selection.present_rows()
        self.selected(previous)

    def choose_face(self, face_id):
        """Select and reveal a face after an edit or a Pick."""
        if ("face", face_id) in self.items:
            self._set_catalogue_choice((FaceKey(face_id),))

    def clear_catalogue_choice(self):
        """Clear the face or object selected in Measure."""
        self._set_catalogue_choice(())

    def show_catalogue_choice(self):
        """Adopt the selection made in another workspace."""
        previous = self.tree_selection.displayed_key()
        self.tree_selection.present_rows()
        if previous != self.tree_selection.displayed_key():
            self.selected(previous)

    def _set_catalogue_choice(self, keys):
        previous = self.tree_selection.displayed_key()
        self.tree_selection.state.update_selection(MEASURE_TYPES, keys)
        self.tree_selection.present_rows(scroll=True)
        self.selected(previous)

    def _take_catalogue_choice(self):
        previous = self.tree_selection.state.selection.first(MEASURE_TYPES)
        if self.tree_selection.take_from_view():
            self.selected(previous)

    def _catalogue_item(self, key):
        item = self.items.get(catalogue_row_key(key))
        if item is None and isinstance(key, FaceInputKey):
            return self.items.get(("face", key.face))
        return item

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


    def show_acquisition(self, objects, result, photo_available, *, issues=(), approved=()):
        """Show acquired scan counts and explain why an empty face was not found."""
        if not self.items:
            return
        findings = defaultdict(list)
        for issue in issues:
            for identity in issue.faces:
                findings[identity].append(issue)
        found_in = Counter()
        for owner, face in objects.faces():
            item = self.items["face", face.id]
            found = result(face.id)
            sources = displayed_scan_sources(face, found)
            scans = {source.scan for source in sources}
            if scans:
                found_in[owner.id if owner is not None else None] += 1
            if face.id in approved:
                item.setText(1, "checked")
                item.setToolTip(1, "Checked in Inspect.")
                item.setForeground(1, test_colour("ok"))
                continue
            marks = any(source.kind == "mark" for source in sources)
            text, tip = _face_acquisition_text(face, found, photo_available, scans, marks, findings[face.id])
            item.setText(1, text)
            item.setToolTip(1, tip)
            item.setForeground(1, test_colour("suspect" if findings[face.id] or (found and not scans) else "ok"))
        for scope in objects.scopes(include_empty=True):
            row = self.items["object", scope.identity]
            row.setText(1, f"{found_in[scope.identity]} / {len(scope.faces)}" if scope.faces else "0")
            row.setToolTip(1, "Faces with scan points / all faces")


def _face_acquisition_text(face, found, photo_available, scans, marks, findings):
    if not scans:
        count = len(set(face.photo) - set(face.excluded_photo))
        if not count or not photo_available:
            return "no photo points", "No photogrammetry points associated with this face."
        if found is not None and found.reason:
            return "not found", found.reason
        text = f"{count} photo"
        return text, text
    text = f"{len(scans)} scan{'s' if len(scans) != 1 else ''}"
    text += " + Mark plane" if marks else ""
    if not findings:
        return "✓ " + text, text
    first = findings[0]
    flag = (f"{first.scan} differs" if first.kind in (IssueKind.SCAN, IssueKind.REPEATED)
            else "step" if first.kind is IssueKind.SPLIT else "not flat")
    tip = "\n".join(issue_label(issue, lambda _identity: face.name) for issue in findings)
    return f"⚠ {text} · {flag}", f"{text}\n{tip}"
