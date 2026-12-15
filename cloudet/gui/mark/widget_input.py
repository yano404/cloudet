"""Route events from the Mark Browser and face controls."""

from PySide6.QtCore import QEvent, QObject, Qt


class MarkWidgetInput(QObject):
    """Keep a single filter for Mark's tooltips and face-editor keys."""

    def __init__(self, page):
        super().__init__(page)
        self.page = page
        plot = page.face.plots.widget
        bin_editor = page.face.uv_bin_mm_spin
        self.face_key_targets = (plot, plot.viewport())
        self.widgets = (*self.face_key_targets, bin_editor, bin_editor.lineEdit(), page.browser.tree.viewport())

    def install_on_controls(self):
        """Start routing the widgets' input to the Mark controls."""
        for widget in self.widgets:
            widget.installEventFilter(self)

    def remove_from_controls(self):
        """Stop routing input before the Mark controls are released."""
        for widget in self.widgets:
            widget.removeEventFilter(self)

    def eventFilter(self, watched, event):  # noqa: N802 (Qt)
        """Deliver tooltips and intercept the face keys before the view handles them."""
        page = self.page
        if page.closed:
            return False
        kind = event.type()
        if kind in (QEvent.ToolTip, QEvent.Leave):
            return page.browser.tooltip_event(watched, event)
        if kind not in (QEvent.ShortcutOverride, QEvent.KeyPress):
            return False
        if page.face.display_key(watched, event):
            return True
        fit_marker = page.face.uv_fit_circle_btn
        if (watched in self.face_key_targets and page.window().workspace == "mark"
                and fit_marker.isChecked() and event.key() == Qt.Key_Escape):
            # The graphics view can consume Escape before the dock's shortcut.
            if kind == QEvent.KeyPress:
                fit_marker.setChecked(False)
            event.accept()
            return True
        return False
