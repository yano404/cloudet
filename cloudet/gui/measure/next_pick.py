"""Show the destination and depth of the next Measure Pick."""

from PySide6.QtWidgets import QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QToolButton, QVBoxLayout


class NextPick(QFrame):
    """The Pick controls that belong to the Measure pane."""

    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<b>NEXT PICK — P on a surface</b>"))
        row = QHBoxLayout()
        row.addWidget(QLabel("goes to"))
        self.destination = QComboBox()
        self.destination.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.destination.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.destination.addItem("automatic", None)
        row.addWidget(self.destination, 1)
        layout.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("surface"))
        self.back = self._arrow("‹", "Choose the nearer candidate on the last ray.")
        self.forward = self._arrow("›", "Choose the next candidate on the last ray.")
        self.depth = QLabel()
        for control in (self.back, self.depth, self.forward):
            row.addWidget(control)
        row.addStretch(1)
        layout.addLayout(row)
        self.mark_planes = QPushButton("Mark planes…")
        self.new_face = QPushButton("New face")
        row = QHBoxLayout()
        row.addWidget(self.mark_planes)
        row.addWidget(self.new_face)
        layout.addLayout(row)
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

    def set_destinations(self, faces):
        """Restore the chosen route when the available object faces change."""
        selected = self.destination.currentData()
        self.destination.clear()
        self.destination.addItem("automatic", None)
        for face_id, title in faces:
            self.destination.addItem(title, face_id)
        self.destination.setCurrentIndex(max(0, self.destination.findData(selected)))

    def choose_destination(self, identity):
        """Route future Picks to a chosen face or resume automatic routing."""
        self.destination.setCurrentIndex(max(0, self.destination.findData(identity)))
