"""Provide the same single-choice navigation on each desktop platform."""

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLayout, QTabBar, QWidget


class Segments(QWidget):
    """Display ordered choices without letting the platform own workspace state."""

    chosen = Signal(object)

    def __init__(self, names, parent=None, *, title):
        super().__init__(parent)
        self._keys = tuple(names)
        self._labels = dict(names)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSizeConstraint(QLayout.SetFixedSize)
        self._native = QApplication.platformName() == "cocoa"
        if self._native:
            from .cocoa import CocoaSegments  # AppKit is available only on macOS.

            self._control = CocoaSegments(tuple(names.values()), self)
            self._control.changed.connect(self._selection_requested)
        else:
            self._control = QTabBar(self, expanding=False, elideMode=Qt.ElideNone, usesScrollButtons=False)
            for label in names.values():
                self._control.addTab(label)
            self._control.setMinimumSize(self._control.sizeHint())
            self._control.currentChanged.connect(self._selection_requested)
        self._control.setAccessibleName(title)
        layout.addWidget(self._control)

    def _selection_requested(self, index):
        if 0 <= index < len(self._keys):
            self.chosen.emit(self._keys[index])

    @property
    def selected_key(self):
        """Identify the segment currently shown as selected."""
        index = self._control.selected_segment() if self._native else self._control.currentIndex()
        return self._keys[index] if 0 <= index < len(self._keys) else None

    def show_choice(self, key):
        """Reflect the current page without requesting a new transition."""
        if key == self.selected_key:
            return
        index = self._keys.index(key)
        if self._native:
            self._control.select_segment(index)
        else:
            with QSignalBlocker(self._control):
                self._control.setCurrentIndex(index)

    def show_labels(self, names):
        """Update the counters in the segment labels."""
        if self._labels == names:
            return
        self._labels = dict(names)
        labels = tuple(names[key] for key in self._keys)
        if self._native:
            self._control.change_segment_labels(labels)
        else:
            for index, label in enumerate(labels):
                self._control.setTabText(index, label)
            self._control.setMinimumSize(self._control.sizeHint())
