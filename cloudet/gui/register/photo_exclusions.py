"""Edit the objects whose photo points will be left out of Adjust."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QHeaderView, QHBoxLayout, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from cloudet.data.photo_exclusions import read_photo_objects
from cloudet.gui.common.checked_choices import CheckedChoices

_TITLE = "Photogrammetry points left out of Adjust"
_VISIBLE_ROWS = 4  # Keep other settings within reach when many objects are excluded.


class PhotoExclusions(QWidget):
    """Edit the draft exclusions by object ID and show their point counts."""

    changed = Signal()

    def __init__(self, window):
        super().__init__()
        self.window = window
        self.ids = ()
        self.unmapped = ()
        self.setObjectName("registerSettingsCard")
        self.setAttribute(Qt.WA_StyledBackground)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        title = QLabel(_TITLE.upper())
        title.setWordWrap(True)
        title.setObjectName("muted")
        layout.addWidget(title)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(("Object", "Photogrammetry points"))
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._update_remove)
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
        self.notice = QLabel()
        self.notice.setTextFormat(Qt.PlainText)
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)
        self._update()

    def values(self):
        """Return the fields handled by the shared settings draft."""
        return {"photogrammetry_exclude": self.ids, "unmapped_photogrammetry_groups": self.unmapped}

    def set_values(self, ids, unmapped):
        """Display the current fields without marking them edited."""
        self.ids, self.unmapped = ids, unmapped
        self._update()

    def reset(self):
        """Clear all exclusions in the draft."""
        self.set_values((), ())
        self.changed.emit()

    def _choose(self):
        self.window.files.require_editable()
        objects = read_photo_objects(self.window.project_state.view.root)
        choices = [(obj.id, obj.name) for obj in objects if obj.points and obj.id not in self.ids]
        dialog = CheckedChoices(self, _TITLE, choices, ())
        if self.window.dialogs.run(dialog) == QDialog.Accepted and (added := dialog.selected_keys()):
            self.set_values((*self.ids, *added), self.unmapped)
            self.changed.emit()

    def _selected_ids(self):
        return {item.data(Qt.UserRole) for item in self.table.selectedItems()
                if item.column() == 0 and item.data(Qt.UserRole) is not None}

    def _remove(self):
        self.window.files.require_editable()
        selected = self._selected_ids()
        if selected:
            self.set_values(tuple(identity for identity in self.ids if identity not in selected), self.unmapped)
            self.changed.emit()

    def _update_remove(self):
        self.remove.setEnabled(bool(self._selected_ids()) and not self.window.files.read_only)

    def _update(self):
        self.table.clearContents()
        self.table.clearSpans()
        self.table.setRowCount(len(self.ids) or 1)
        if self.ids:
            self._fill_objects()
        else:
            self.table.setSpan(0, 0, 1, 2)
            item = QTableWidgetItem("None left out. Every photogrammetry point is used.")
            item.setFlags(Qt.ItemIsEnabled)
            self.table.setItem(0, 0, item)
        self.table.resizeRowsToContents()
        height = sum(self.table.rowHeight(row) for row in range(min(self.table.rowCount(), _VISIBLE_ROWS)))
        self.table.setMaximumHeight(self.table.horizontalHeader().sizeHint().height() + height + 2 * self.table.frameWidth())
        self.add.setEnabled(self.window.project_state.view.root is not None and not self.window.files.read_only)
        self._update_remove()
        self.hint.setVisible(bool(self.ids))
        self.notice.setText("Could not map exclusions: " + ", ".join(self.unmapped) if self.unmapped else "")
        self.notice.setVisible(bool(self.unmapped))

    def _fill_objects(self):
        root = self.window.project_state.view.root
        objects = self.window.files.read_for_view(
            "Objects for exclusions", lambda: read_photo_objects(root), default=(),
        )
        named = {obj.id: obj for obj in objects}
        for row, identity in enumerate(self.ids):
            obj = named.get(identity)
            name = QTableWidgetItem(obj.name if obj is not None else identity)
            name.setData(Qt.UserRole, identity)
            count = QTableWidgetItem(f"{len(obj.points):,}" if obj is not None else "—")
            count.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.table.setItem(row, 0, name)
            self.table.setItem(row, 1, count)
