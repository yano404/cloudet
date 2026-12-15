"""Browse the objects, faces and recorded sources being measured."""

from collections import Counter, defaultdict, deque

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QPushButton, QSizePolicy, QTabWidget, QTreeView,
    QVBoxLayout, QWidget,
)

from cloudet.gui.common.notices import Notice
from cloudet.gui.common.catalogue_selection import MEASURE_TYPES
from cloudet.gui.common.item_selection import ItemSelectionBinding
from cloudet.gui.common.catalogue_rows import CatalogueNote
from cloudet.gui.common.objects_model import CatalogueView, ObjectsProxy
from cloudet.gui.common.record_items import RecordHeader
from cloudet.gui.common.status_marks import test_colour
from cloudet.gui.common.workspace_layout import TreeColumnWidths
from cloudet.gui.measure.finding_text import source_finding
from cloudet.gui.measure.inspection_panel import issue_label
from cloudet.gui.measure.next_pick import FaceNameEditor
from cloudet.gui.measure.stages import MeasureStage
from cloudet.gui.project_selection import ConstructionKey, FaceInputKey, FaceKey, ObjectKey
from cloudet.measure.inspection import IssueKind
from cloudet.measure.review_sources import review_sources
from cloudet.data.object_faces import SourceIdentity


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

    def __init__(self, settings, model, state, selected, preferences):
        super().__init__()
        self.selected = selected
        self.model = model
        page = QWidget()
        layout = self.objects_layout = QVBoxLayout(page)
        self.tree = QTreeView()
        original_header = self.tree.header()
        header = RecordHeader(Qt.Horizontal, self.tree)
        header.setSectionsClickable(original_header.sectionsClickable())
        header.setSectionsMovable(original_header.sectionsMovable())
        header.setFirstSectionMovable(original_header.isFirstSectionMovable())
        header.setHighlightSections(original_header.highlightSections())
        header.setDefaultAlignment(original_header.defaultAlignment())
        self.tree.setHeader(header)
        self.catalogue_margins = layout.contentsMargins()
        self.catalogue_indentation = self.tree.indentation()
        self.catalogue_scroll_mode = self.tree.horizontalScrollMode()
        self.proxy = ObjectsProxy(model, self.tree)
        self.tree.setModel(self.proxy)
        self.tree.setSortingEnabled(True)
        self.tree.sortByColumn(-1, Qt.AscendingOrder)
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.Interactive)
        header.resizeSection(1, self.tree.fontMetrics().horizontalAdvance("✓ 99 scans") + self.tree.indentation())
        self.build_widths = TreeColumnWidths(self.tree, preferences, "build_catalogue")
        self.tree_selection = ItemSelectionBinding(state, self.tree, key_types=(*MEASURE_TYPES, ConstructionKey),
                                                   index_for=self._visible_choice)
        self.tree.selectionModel().selectionChanged.connect(self._take_catalogue_choice)
        self.model.rows_reconciled.connect(self.tree_selection.present_rows)
        self.proxy.rowsInserted.connect(self._expand_objects)
        self.tree.expandToDepth(0)
        self.notice = Notice()
        self.notice.hide()
        layout.addWidget(self.notice)
        layout.addWidget(self.tree, 1)
        self.construction_note = Notice(role="muted")
        self.construction_note.hide()
        layout.addWidget(self.construction_note)
        self.construction_warning = Notice(role="caution")
        self.construction_warning.hide()
        layout.addWidget(self.construction_warning)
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

    def mount_export(self, controls):
        """Put the export actions directly below the tree that supplies its marks."""
        self.export_controls = controls
        controls.hide()
        self.objects_layout.insertWidget(self.objects_layout.indexOf(self.actions), controls)

    def show_stage(self, stage):
        """Use the catalog in Faces and Build, and the issue list in Inspect."""
        active = stage is MeasureStage.INSPECT
        build = stage is MeasureStage.BUILD
        self.build_widths.pause_width_recording()
        self.proxy.show_view(CatalogueView.BUILD if build else CatalogueView.MEASURE)
        self._size_catalogue_columns(build)
        self.tree.setVisible(not active)
        self.export_controls.setVisible(build)
        self.construction_note.setVisible(build and bool(self.construction_note.text()))
        self.construction_warning.setVisible(build and bool(self.construction_warning.text()))
        self.actions.setVisible(stage is MeasureStage.FACES)
        self.card.setVisible(stage is MeasureStage.FACES and bool(self.card.text()))
        if active:
            self.inspection.mount_face_card()
        else:
            self.objects_layout.insertWidget(self.objects_layout.indexOf(self.card), self.inspection.face_card)
        self.inspection.setVisible(active)

    def _size_catalogue_columns(self, build):
        header = self.tree.header()
        margins = self.catalogue_margins
        if build:
            self.objects_layout.setContentsMargins(0, margins.top(), 0, margins.bottom())
            self.tree.setIndentation(self.tree.fontMetrics().horizontalAdvance("M"))
            self.tree.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
            self.build_widths.use_interactive_columns(self._default_build_widths)
        else:
            self.objects_layout.setContentsMargins(margins)
            self.tree.setIndentation(self.catalogue_indentation)
            self.tree.setHorizontalScrollMode(self.catalogue_scroll_mode)
            header.setSectionResizeMode(0, QHeaderView.Stretch)
            header.resizeSection(1, self.tree.fontMetrics().horizontalAdvance("✓ 99 scans") + self.tree.indentation())
        self.tree_selection.present_rows()

    def _default_build_widths(self, available):
        header = self.tree.header()
        details = tuple(max(header.sectionSizeHint(column), self.tree.sizeHintForColumn(column))
                        for column in range(1, self.proxy.columnCount()))
        return available - sum(details), *details

    def show_constructions(self, rows, caption, warnings, *, centre_note=""):
        """Set the Build columns and their coordinate frame on the existing tree."""
        self.model.show_build_rows(rows)
        self.construction_note.set_notice("\n".join(filter(None, (caption, centre_note))), details=centre_note)
        build = self.proxy.columnCount() == 4
        self.build_widths.fit_default_widths()
        self.construction_note.setVisible(build and bool(self.construction_note.text()))
        if len(warnings) > 1:
            warning = f"{len(warnings)} construction warnings (hover for details)"
        else:
            warning = next(iter(warnings), "")
        self.construction_warning.set_notice(warning, details="\n".join(warnings))
        self.construction_warning.setVisible(build and bool(warning))

    def refresh_catalogue(self):
        """Refresh the panels that describe the selected catalogue record."""
        previous = self.tree_selection.displayed_key()
        self.tree_selection.present_rows()
        self.selected(previous)

    def _expand_objects(self, parent, first, last):
        if not parent.isValid():
            for row in range(first, last + 1):
                self.tree.expand(self.proxy.index(row, 0))

    def catalogue_index(self, key):
        """Return the view index of a saved object, face or source."""
        return self.proxy.mapFromSource(self.model.source_index(key))

    def choose_face(self, face_id):
        """Select and reveal a face after an edit or a Pick."""
        if self.catalogue_index(FaceKey(face_id)).isValid():
            self._set_catalogue_choice((FaceKey(face_id),))

    def choose_construction(self, identity):
        """Select a construction by its shared key."""
        self._set_catalogue_choice((ConstructionKey(identity),))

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
        self.tree_selection.state.update_selection(self.tree_selection.key_types, keys)
        self.tree_selection.present_rows(scroll=True)
        self.selected(previous)

    def _take_catalogue_choice(self):
        if self.model.reconciling or self.proxy.updating:
            return
        previous = self.tree_selection.state.selection.first(self.tree_selection.key_types)
        if self.tree_selection.take_from_view():
            self.selected(previous)

    def _visible_choice(self, key):
        index = self.catalogue_index(key)
        if not index.isValid() and isinstance(key, FaceInputKey):
            return self.catalogue_index(FaceKey(key.face))
        return index

    def show_card(self, text):
        """Show the selected row's short description."""
        self.card.setText(text)
        self.card.setVisible(bool(text) and self.tree.isVisible() and not self.actions.isHidden())

    def show_notice(self, text):
        """Keep an object read failure visible while the viewport reads scans."""
        self.notice.set_notice(text)

    def show_fit_usage(self, objects, record):
        """Distinguish saved assignments from sources that produced a fit."""
        for _, face in objects.faces():
            fitted = record.face(face.id) if record is not None and record.is_current else None
            comparisons = review_sources(record, face.id)
            labels = defaultdict(deque)
            combined = {}
            for source in comparisons:
                if source.members:
                    combined.update(dict.fromkeys(source.members, source))
                else:
                    labels[source.comparison.label].append(source)
            warnings = "\n".join(fitted.warnings) if fitted else ""
            disagrees = any(source.comparison.disagrees for source in comparisons)
            sources = face_sources_text(face)
            self.model.set_catalogue_note(FaceKey(face.id), CatalogueNote(
                "⚠ sources disagree" if disagrees else sources, sources, test_colour("suspect" if disagrees else "ok"),
                len({source.scan for source in face.sources}),
            ))
            for source in face.sources:
                identity = SourceIdentity.attached(source)
                key = FaceInputKey(face.id, identity)
                matches = labels[source.label()]
                comparison = combined.get(identity) or (matches.popleft() if matches else None)
                note = self._source_note(comparison, fitted, warnings,
                                         missing=source.kind == "pick" and source.point_count is None)
                self.model.set_catalogue_note(key, note)
            if face.photo:
                matches = labels["photogrammetry"]
                note = self._source_note(matches.popleft() if matches else None, fitted, warnings)
                self.model.set_catalogue_note(FaceInputKey(face.id), note)

    @staticmethod
    def _source_note(review_source, fitted, warnings, *, missing=False):
        if review_source is not None and review_source.comparison.disagrees:
            text, tip = "⚠", source_finding(review_source)
        elif fitted is not None and review_source is None:
            text, tip = "not fitted", warnings
        else:
            text, tip = ("no saved points" if missing else ""), ""
        return CatalogueNote(text, tip, test_colour("suspect" if text == "⚠" else "ok"))


    def show_acquisition(self, objects, result, photo_available, *, issues=(), approved=()):
        """Show acquired scan counts and explain why an empty face was not found."""
        findings = defaultdict(list)
        for issue in issues:
            for identity in issue.faces:
                findings[identity].append(issue)
        found_in = Counter()
        for owner, face in objects.faces():
            found = result(face.id)
            sources = displayed_scan_sources(face, found)
            scans = {source.scan for source in sources}
            if scans:
                found_in[owner.id if owner is not None else None] += 1
            if face.id in approved:
                self.model.set_catalogue_note(FaceKey(face.id), CatalogueNote(
                    "checked", "Checked in Inspect.", test_colour("ok"), len(scans)))
                continue
            marks = any(source.kind == "mark" for source in sources)
            text, tip = _face_acquisition_text(face, found, photo_available, scans, marks, findings[face.id])
            colour = test_colour("suspect" if findings[face.id] or (found and not scans) else "ok")
            self.model.set_catalogue_note(FaceKey(face.id), CatalogueNote(text, tip, colour, len(scans)))
        for scope in objects.scopes(include_empty=True):
            count = found_in[scope.identity]
            text = f"{count} / {len(scope.faces)}" if scope.faces else "0"
            self.model.set_catalogue_note(ObjectKey(scope.identity), CatalogueNote(
                text, "Faces with scan points / all faces", sort_value=count))


def _face_acquisition_text(face, found, photo_available, scans, marks, findings):
    if not scans:
        if found is not None and found.stale:
            return "stale · run Find again", found.reason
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
