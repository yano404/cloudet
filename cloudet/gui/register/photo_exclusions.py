"""Edit the objects whose photo points will be left out of Adjust."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QDialog, QLabel, QPushButton, QVBoxLayout, QWidget

from cloudet.data.photo_exclusions import read_photo_objects
from cloudet.gui.common.checked_choices import CheckedChoices


class PhotoExclusions(QWidget):
    """Keep the selection and migration notice as part of Register's settings draft."""

    changed = Signal()

    def __init__(self, window):
        super().__init__()
        self.window = window
        self.ids = ()
        self.unmapped = ()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        title = QLabel("Leave photogrammetry points out of Adjust")
        title.setWordWrap(True)
        layout.addWidget(title)
        self.selected = QLabel()
        self.selected.setTextFormat(Qt.PlainText)
        self.selected.setWordWrap(True)
        layout.addWidget(self.selected)
        self.choose = QPushButton("Choose objects to leave out…")
        self.choose.clicked.connect(lambda: window.guard(self._choose))
        layout.addWidget(self.choose)
        self.notice = QLabel()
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
        files = self.window.files
        files.require_editable()
        objects = read_photo_objects(self.window.project_state.view.root)
        choices = [(obj.id, obj.name) for obj in objects]
        dialog = CheckedChoices(self, "Objects to exclude from Adjust", choices, self.ids)
        if self.window.run_dialog(dialog) == QDialog.Accepted:
            self.set_values(dialog.selected_keys(), ())
            self.changed.emit()

    def _update(self):
        if self.ids:
            files = self.window.files
            root = self.window.project_state.view.root
            objects = files.read_for_view("Objects for exclusions", lambda: read_photo_objects(root), default=())
            names = {obj.id: obj.name for obj in objects}
            self.selected.setText("Left out: " + ", ".join(names.get(identity, identity) for identity in self.ids))
        else:
            self.selected.setText("Left out: none — every object's points are used")
        self.choose.setEnabled(not self.window.files.read_only)
        self.notice.setText("Could not map exclusions: " + ", ".join(self.unmapped) if self.unmapped else "")
        self.notice.setVisible(bool(self.unmapped))
