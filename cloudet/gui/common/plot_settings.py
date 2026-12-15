"""A common gear and popup for settings that belong to a figure."""

from PySide6.QtCore import QEvent, QPoint, Qt, Signal
from PySide6.QtGui import QCursor, QGuiApplication
from PySide6.QtWidgets import QFrame, QLabel, QToolButton, QVBoxLayout, QWidget

__all__ = ["PlotSettings"]


class _SettingsPopup(QFrame):
    dismissed = Signal()

    def __init__(self, button, title, form):
        super().__init__(button, Qt.Popup)
        self.button = button
        self.setFrameShape(QFrame.StyledPanel)
        self.setAutoFillBackground(True)
        layout = QVBoxLayout(self)
        label = QLabel(title)
        font = label.font()
        font.setBold(True)
        label.setFont(font)
        layout.addWidget(label)
        layout.addLayout(form)

    def mousePressEvent(self, event):  # noqa: N802 (Qt)
        if not self.rect().contains(event.position().toPoint()):
            self.setAttribute(Qt.WA_NoMouseReplay)
            self.hide()
            event.accept()
            return
        super().mousePressEvent(event)

    def hideEvent(self, event):  # noqa: N802 (Qt)
        # Some platforms dismiss the popup before delivering an outside press.
        if self.button.rect().contains(self.button.mapFromGlobal(QCursor.pos())):
            self.setAttribute(Qt.WA_NoMouseReplay)
        super().hideEvent(event)
        self.dismissed.emit()


class PlotSettings(QToolButton):
    """Anchor a popup to a gear, overlaying the plot unless a header owns the button."""

    def __init__(self, anchor: QWidget, title: str, form, *, overlay: bool = True):
        super().__init__(anchor)
        self.anchor = anchor
        self.overlay = overlay
        self.setText("⚙")
        self.setAccessibleName(title)
        self.setToolTip(title)
        self.setObjectName("plotSettings")
        self.setFixedSize(26, 24)
        self.popup = _SettingsPopup(self, title, form)
        self.clicked.connect(self.toggle)
        anchor.installEventFilter(self)
        if overlay:
            self._place()

    def toggle(self):
        """Show or hide the settings, keeping the popup within the active screen."""
        if self.popup.isVisible():
            self.popup.hide()
            return
        self.popup.adjustSize()
        point = self.mapToGlobal(QPoint(self.width(), self.height() + 2))
        screen = QGuiApplication.screenAt(point) or self.screen()
        frame = screen.availableGeometry()
        x = max(frame.left(), min(point.x() - self.popup.width(), frame.right() - self.popup.width() + 1))
        y = max(frame.top(), min(point.y(), frame.bottom() - self.popup.height() + 1))
        self.popup.move(x, y)
        self.popup.show()

    def _place(self):
        self.move(max(0, self.anchor.width() - self.width() - 5), 4)
        self.raise_()

    def eventFilter(self, watched, event):  # noqa: N802 (Qt)
        if event.type() in (QEvent.Hide, QEvent.ParentAboutToChange):
            self.popup.hide()
        if self.overlay and event.type() in (QEvent.Resize, QEvent.Show):
            self._place()
        return super().eventFilter(watched, event)
