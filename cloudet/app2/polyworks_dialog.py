"""Confirm the files, device positions and scans for a PolyWorks import."""

from dataclasses import replace
from uuid import uuid4

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QHeaderView, QLabel, QListWidget,
                               QListWidgetItem, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from cloudet.registration.polyworks_cones import apply_mappings, read_polyworks_cones


class PolyWorksDialog(QDialog):
    def __init__(self, parent, proposals, scans):
        super().__init__(parent)
        self.setWindowTitle("Import PolyWorks cones")
        self.resize(760, 500)
        self.proposals = proposals
        self.scans = scans
        self.members = [p.scan_ids for p in proposals]
        self.position_boxes = []
        self.new_positions = {}
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("PolyWorks common frame (mm) · one probe touch per row. Check the position and scans for each file."))
        self.table = QTableWidget(len(proposals), 3)
        self.table.setHorizontalHeaderLabels(["File", "Position", "Scans"])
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
        for i, p in enumerate(proposals):
            file = QTableWidgetItem(p.path.name)
            file.setToolTip(str(p.path))
            file.setFlags(file.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(i, 0, file)
            combo = QComboBox()
            combo.setEditable(True)
            combo.addItem(p.position, p.position_id)
            for pos in scans.positions:
                if pos.id != p.position_id:
                    combo.addItem(pos.name, pos.id)
            self.position_boxes.append(combo)
            self.table.setCellWidget(i, 1, combo)
            combo.currentTextChanged.connect(self.preview)
            combo.activated.connect(lambda _=False, row=i: self.use_position_members(row))
            button = QPushButton(self._members_text(i))
            button.clicked.connect(lambda _checked=False, row=i: self.choose_scans(row))
            self.table.setCellWidget(i, 2, button)
        self.preview()

    def mappings(self):
        rows = []
        for i, (proposal, combo) in enumerate(zip(self.proposals, self.position_boxes)):
            name = combo.currentText().strip()
            pid = combo.currentData() if name == combo.itemText(combo.currentIndex()) else ""
            if not pid and name:
                existing = next((p.id for p in self.scans.positions if p.name == name), "")
                pid = existing or self.new_positions.setdefault(name, "pos-" + uuid4().hex)
            rows.append(replace(proposal, position=name, scan_ids=self.members[i], position_id=pid or ""))
        return rows

    def _members_text(self, row):
        return ", ".join(self.members[row]) or "—"

    def use_position_members(self, row):
        pid = self.position_boxes[row].currentData()
        if pid:
            self.set_members(row, tuple(s.id for s in self.scans.members(pid)))

    def choose_scans(self, row):
        dlg = QDialog(self)
        dlg.setWindowTitle("Scans for this position")
        layout = QVBoxLayout(dlg)
        items = QListWidget()
        for scan in self.scans:
            item = QListWidgetItem(scan.id, items)
            item.setCheckState(Qt.Checked if scan.id in self.members[row] else Qt.Unchecked)
        layout.addWidget(items)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)
        if self.parentWidget().run_dialog(dlg) == QDialog.Accepted:
            self.set_members(row, tuple(items.item(i).text() for i in range(items.count())
                                        if items.item(i).checkState() == Qt.Checked))

    def set_members(self, row, members):
        self.members[row] = members
        self.table.cellWidget(row, 2).setText(self._members_text(row))
        self.preview()

    def preview(self):
        try:
            mappings = self.mappings()
            scans, mappings = apply_mappings(self.scans, mappings)
            self.plan = read_polyworks_cones(mappings, scans)
            for row, mapping in enumerate(mappings):
                details = [*self.plan.files, *self.plan.notices]
                self.table.item(row, 0).setToolTip(next(
                    (line for line in details if line.startswith(mapping.path.name + " ·")
                     or line.startswith(mapping.path.name + ":")), str(mapping.path)))
            count = len(self.plan.observations)
            cones = len({o.marker for o in self.plan.observations})
            positions = len({o.position_id for o in self.plan.observations})
            self.details.setText("\n".join([f"{cones} cones · {count} values · {positions} positions", *self.plan.notices]))
        except (OSError, ValueError) as e:
            self.plan = None
            self.details.setText(str(e))
        self.import_button.setEnabled(bool(self.plan and self.plan.observations))
