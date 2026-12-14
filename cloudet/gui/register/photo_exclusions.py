"""Edit the objects whose photo points will be left out of Adjust."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QHeaderView, QHBoxLayout, QLabel, QPushButton,
)

from cloudet.data.photo_exclusions import photo_objects_from_assignments
from cloudet.gui.common.checked_choices import CheckedChoices
from cloudet.gui.common.cards import InformationCard
from cloudet.gui.common.notices import Notice
from cloudet.gui.common.record_items import KEY_ROLE, RecordCell, RecordRow, report_table

_TITLE = "Photogrammetry points left out of Adjust"
_VISIBLE_ROWS = 4  # Keep other settings within reach when many objects are excluded.


class PhotoExclusions(InformationCard):
    """Edit the draft exclusions by object ID and show their point counts."""

    changed = Signal()

    def __init__(self, window):
        super().__init__(margins=(6, 4, 6, 4))
        self.window = window
        self.ids = ()
        self.unmapped = ()
        layout = self.layout()
        title = QLabel(_TITLE.upper())
        title.setWordWrap(True)
        title.setObjectName("muted")
        layout.addWidget(title)
        self.table = report_table(("Object", "Photogrammetry points"))
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.selectionModel().selectionChanged.connect(self._update_remove)
        layout.addWidget(self.table)
        actions = QHBoxLayout()
        self.add = QPushButton("Add…")
        self.add.clicked.connect(lambda: window.guard(self._choose))
        actions.addWidget(self.add)
        self.remove = QPushButton("Remove")
        self.remove.clicked.connect(lambda: window.guard(self._remove))
        actions.addWidget(self.remove)
        actions.addStretch()
        layout.addLayout(actions)
        self.hint = QLabel("Every other object's photogrammetry points are used.")
        self.hint.setWordWrap(True)
        self.hint.setObjectName("muted")
        layout.addWidget(self.hint)
        self.notice = Notice()
        layout.addWidget(self.notice)
        self._update()

    def values(self):
        """Return the fields handled by the shared settings draft."""
        return {"photogrammetry_exclude": self.ids, "unmapped_photogrammetry_groups": self.unmapped}

    def set_values(self, ids, unmapped):
        """Display the current fields without marking them edited."""
        self.ids, self.unmapped = ids, unmapped
        self._update()

    def _choose(self):
        self.window.files.require_editable()
        objects = photo_objects_from_assignments(self.window.project_state.view.catalogue.objects)
        choices = [(obj.id, obj.name) for obj in objects if obj.points and obj.id not in self.ids]
        dialog = CheckedChoices(self, _TITLE, choices, ())
        if self.window.dialogs.run(dialog) == QDialog.Accepted and (added := dialog.selected_keys()):
            self.set_values((*self.ids, *added), self.unmapped)
            self.changed.emit()

    def _selected_ids(self):
        return {index.data(KEY_ROLE) for index in self.table.selectionModel().selectedRows() if index.data(KEY_ROLE) is not None}

    def _remove(self):
        self.window.files.require_editable()
        selected = self._selected_ids()
        if selected:
            self.set_values(tuple(identity for identity in self.ids if identity not in selected), self.unmapped)
            self.changed.emit()

    def _update_remove(self):
        self.remove.setEnabled(bool(self._selected_ids()) and not self.window.files.read_only)

    def _update(self):
        records = tuple(self._excluded_objects()) if self.ids else (
            RecordRow(None, (RecordCell("None left out. Every photogrammetry point is used.", selectable=False), RecordCell(selectable=False))),
        )
        self.table.clearSpans()
        self.table.records.present_records(records)
        if not self.ids:
            self.table.setSpan(0, 0, 1, 2)
        self.table.resizeRowsToContents()
        height = sum(self.table.rowHeight(row) for row in range(min(len(records), _VISIBLE_ROWS)))
        self.table.setMaximumHeight(self.table.horizontalHeader().sizeHint().height() + height + 2 * self.table.frameWidth())
        self.add.setEnabled(self.window.project_state.view.root is not None and not self.window.files.read_only)
        self._update_remove()
        self.hint.setVisible(bool(self.ids))
        self.notice.setText("Could not map exclusions: " + ", ".join(self.unmapped) if self.unmapped else "")
        self.notice.setVisible(bool(self.unmapped))

    def _excluded_objects(self):
        objects = photo_objects_from_assignments(self.window.project_state.view.catalogue.objects)
        named = {obj.id: obj for obj in objects}
        for identity in self.ids:
            obj = named.get(identity)
            cells = (RecordCell(obj.name if obj is not None else identity),
                     RecordCell(f"{len(obj.points):,}" if obj is not None else "—",
                                alignment=Qt.AlignRight | Qt.AlignVCenter))
            yield RecordRow(identity, cells)
