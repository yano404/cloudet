"""Show the destination and depth of the next Measure Pick."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QToolButton, QVBoxLayout


class NextPick(QFrame):
    """The Pick controls that belong to the Measure pane."""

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
        layout.addWidget(self.new_face)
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
