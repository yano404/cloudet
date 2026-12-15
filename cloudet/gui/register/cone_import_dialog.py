"""Confirm the files, device positions and scans for a PolyWorks import."""

from dataclasses import replace
from uuid import uuid4

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QHeaderView, QLabel,
                               QPushButton, QVBoxLayout, QWidget)

from cloudet.gui.common.checked_choices import CheckedChoices
from cloudet.gui.common.record_items import RecordCell, RecordRow, report_table
from cloudet.register.polyworks_cones import apply_mappings, read_polyworks_cones


class PolyWorksDialog(QDialog):
    """Preview cone observations with their chosen positions and scans."""

    def __init__(self, parent, proposals, scans):
        super().__init__(parent)
        self.setWindowTitle("Import PolyWorks cones")
        self.resize(760, 500)
        self.proposals = proposals
        self.scans = scans
        self.members = [proposal.scan_ids for proposal in proposals]
        self.scan_labels = []
        self.position_boxes = []
        self._draft_position_ids = {}
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("PolyWorks common frame (mm) · one probe touch per row."))
        self.table = report_table(("File", "Position", "Scans"))
        self.table.verticalHeader().show()
        self.table.records.present_records(_cone_file_row(index, proposal) for index, proposal in enumerate(proposals))
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.table)
        self.details = QLabel()
        self.details.setTextFormat(Qt.PlainText)
        self.details.setWordWrap(True)
        layout.addWidget(self.details)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.import_button = buttons.addButton("Import", QDialogButtonBox.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        for row, proposal in enumerate(proposals):
            combo = QComboBox()
            combo.setEditable(True)
            combo.addItem(proposal.position, proposal.position_id)
            for position in scans.positions:
                if position.id != proposal.position_id:
                    combo.addItem(position.name, position.id)
            self.position_boxes.append(combo)
            self.table.setIndexWidget(self.table.index_for_row(row, 1), combo)
            combo.currentTextChanged.connect(self.preview)
            combo.activated.connect(lambda _=False, row=row: self.use_position_members(row))
            cell = QWidget()
            content = QVBoxLayout(cell)
            content.setContentsMargins(3, 3, 3, 3)
            selected = QLabel(self._members_text(row))
            selected.setTextFormat(Qt.PlainText)
            selected.setWordWrap(True)
            self.scan_labels.append(selected)
            content.addWidget(selected)
            button = QPushButton("Choose scans for this position…")
            button.clicked.connect(lambda _checked=False, row=row: self.choose_scans(row))
            content.addWidget(button)
            self.table.setIndexWidget(self.table.index_for_row(row, 2), cell)
        self.table.resizeRowsToContents()
        self.preview()

    def mappings(self):
        """Read each row's chosen position and scans for the import plan."""
        rows = []
        for row, (proposal, combo) in enumerate(zip(self.proposals, self.position_boxes)):
            name = combo.currentText().strip()
            position_id = combo.currentData() if name == combo.itemText(combo.currentIndex()) else ""
            if not position_id and name:
                existing = next((position.id for position in self.scans.positions if position.name == name), "")
                position_id = existing or self._draft_position_ids.setdefault(name, "pos-" + uuid4().hex)
            rows.append(replace(proposal, position=name, scan_ids=self.members[row], position_id=position_id or ""))
        return rows

    def _members_text(self, row):
        return ", ".join(self.members[row]) or "—"

    def use_position_members(self, row):
        """Start with the scans that already belong to the chosen position."""
        position_id = self.position_boxes[row].currentData()
        if position_id:
            self.set_members(row, tuple(scan.id for scan in self.scans.members(position_id)))

    def choose_scans(self, row):
        """Let the operator edit the scan selection for one import row."""
        choices = [(scan.id, scan.id) for scan in self.scans]
        dialog = CheckedChoices(self, "Scans for this position", choices, self.members[row])
        if self.parentWidget().dialogs.run(dialog) == QDialog.Accepted:
            self.set_members(row, dialog.selected_keys())

    def set_members(self, row, members):
        """Update a row's scan selection and its preview."""
        self.members[row] = members
        self.scan_labels[row].setText(self._members_text(row))
        self.table.resizeRowToContents(row)
        self.preview()

    def preview(self):
        """Validate the import plan and list the observations it would add."""
        try:
            mappings = self.mappings()
            planned_scans, mappings = apply_mappings(self.scans, mappings)
            self.plan = read_polyworks_cones(mappings, planned_scans)
            details = (*self.plan.files, *self.plan.notices)
            for row, mapping in enumerate(mappings):
                tooltip = next((line for line in details if line.startswith(mapping.path.name + " ·")
                                or line.startswith(mapping.path.name + ":")), str(mapping.path))
                self.table.records.update_record(_cone_file_row(row, mapping, tooltip))
            readings = len(self.plan.observations)
            cones = len({observation.marker for observation in self.plan.observations})
            positions = len({observation.position_id for observation in self.plan.observations})
            self.details.setText("\n".join([f"{cones} cones · {readings} values · {positions} positions", *self.plan.notices]))
        except (OSError, ValueError) as error:
            self.plan = None
            self.details.setText(str(error))
        self.import_button.setEnabled(bool(self.plan and self.plan.observations))


def _cone_file_row(identity, mapping, tooltip=None):
    return RecordRow(identity, (RecordCell(mapping.path.name, tooltip or str(mapping.path)), RecordCell(), RecordCell()))
