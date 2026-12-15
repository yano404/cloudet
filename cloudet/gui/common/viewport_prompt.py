"""Place a small interactive prompt over the main view without resizing it."""

from PySide6.QtCore import QEvent, QObject, Qt


class ViewportPrompt(QObject):
    """Keep a prompt centred on the canvas as its surrounding panes move."""

    def __init__(self, canvas, widget):
        super().__init__(canvas)
        self.canvas = canvas
        self.widget = widget
        widget.setParent(canvas)
        canvas.installEventFilter(self)
        widget.installEventFilter(self)

    def eventFilter(self, watched, event):  # noqa: N802
        if event.type() in (QEvent.Resize, QEvent.Show, QEvent.LayoutRequest) and self.widget.isVisible():
            self.place()
        return super().eventFilter(watched, event)

    def place(self):
        """Fit the notice within the available viewport without changing its layout."""
        area = self.canvas.contentsRect()
        widget = self.widget
        if widget.sizePolicy().expandingDirections() == (Qt.Horizontal | Qt.Vertical):
            widget.setGeometry(area)
        else:
            widget.resize(widget.sizeHint().boundedTo(area.size()))
            widget.move(area.center() - widget.rect().center())
        widget.raise_()
