"""Host the AppKit segmented selector inside the Qt toolbar."""

from math import ceil
from weakref import WeakMethod

import objc
from AppKit import NSObject, NSSegmentedControl, NSSegmentStyleAutomatic, NSSegmentSwitchTrackingSelectOne
from PySide6.QtCore import Signal
from PySide6.QtGui import QWindow
from PySide6.QtWidgets import QVBoxLayout, QWidget


class _CloudetSegmentAction(NSObject):
    @objc.typedSelector(b"v@:@")
    def chooseSegment_(self, sender):
        notify = self.notify()
        if notify is not None:
            notify(sender.selectedSegment())


class CocoaSegments(QWidget):
    """Let AppKit draw the selector and handle events for its segments."""

    changed = Signal(int)

    def __init__(self, labels, parent):
        super().__init__(parent)
        self._target = _CloudetSegmentAction.alloc().init()
        self._target.notify = WeakMethod(self._segment_activated)
        self._control = NSSegmentedControl.segmentedControlWithLabels_trackingMode_target_action_(
            labels, NSSegmentSwitchTrackingSelectOne, self._target, "chooseSegment:",
        )
        self._control.setSegmentStyle_(NSSegmentStyleAutomatic)
        native_view = QWindow.fromWinId(self._control.__c_void_p__().value)
        self._host = QWidget.createWindowContainer(native_view, self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._host)
        self.select_segment(0)
        self.change_segment_labels(labels)

    def _segment_activated(self, index):
        self.changed.emit(index)

    def selected_segment(self):
        """Return the currently selected AppKit segment index."""
        return self._control.selectedSegment()

    def select_segment(self, index):
        """Update selection without sending the control's action."""
        self._control.setSelectedSegment_(index)

    def change_segment_labels(self, labels):
        """Size the host for the native selector's current labels."""
        for index, label in enumerate(labels):
            self._control.setLabel_forSegment_(label, index)
        self._control.sizeToFit()
        size = self._control.frame().size
        self._host.setFixedSize(ceil(size.width), ceil(size.height))
