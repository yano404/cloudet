"""Show the destination and depth of the next Measure Pick."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton, QToolButton, QVBoxLayout


class NextPick(QFrame):
    """The Pick controls for the face selected in the Browser."""

    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        self.destination = QLabel()
        self.destination.setWordWrap(True)
        self.destination.setTextFormat(Qt.PlainText)
        layout.addWidget(self.destination)
        self.show_destination("")
        row = QHBoxLayout()
        row.addWidget(QLabel("surface"))
        self.back = self._arrow("‹", "Choose the nearer candidate on the last ray.")
        self.forward = self._arrow("›", "Choose the next candidate on the last ray.")
        self.depth = QLabel()
        for control in (self.back, self.depth, self.forward):
            row.addWidget(control)
        row.addStretch(1)
        layout.addLayout(row)
        self.new_face = QPushButton("New face")
        self.show_depth(0, 0)

    @staticmethod
    def _arrow(text, tip):
        button = QToolButton()
        button.setText(text)
        button.setToolTip(tip)
        return button

    def show_depth(self, index, count):
        """Show how many surfaces the last ray met and allow cycling within them."""
        self.depth.setText(f"{index + 1} / {count} on the ray" if count else "—")
        self.back.setEnabled(index > 0)
        self.forward.setEnabled(index + 1 < count)

    def show_destination(self, title):
        """Say where a Pick will go before the operator presses P."""
        self.destination.setText(f"{title} · P adds to this face" if title else "Select a face before pressing P.")


class FaceNameEditor(QFrame):
    """Enter the name of a face in the selected object."""

    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        self.heading = QLabel()
        self.heading.setTextFormat(Qt.PlainText)
        self.heading.setWordWrap(True)
        layout.addWidget(self.heading)
        self.name = QLineEdit()
        self.name.setPlaceholderText("Face name")
        self.name.setAccessibleName("Face name")
        layout.addWidget(self.name)
        layout.addWidget(QLabel("Press Return, then P on the face in 3D."))
        cancel = QShortcut(QKeySequence("Escape"), self.name)
        cancel.setContext(Qt.WidgetShortcut)
        cancel.activated.connect(self.hide)
        self.hide()

    def open_for(self, owner, submit):
        """Focus the editor and bind this new name to its current object."""
        self.submit = submit
        self.heading.setText(f"New face under {owner}" if owner else "New unassigned face")
        self.name.clear()
        self.show()
        self.name.setFocus()

    def save(self):
        """Submit a non-empty name for the object that opened the editor."""
        name = self.name.text().strip()
        if name:
            self.submit(name)
