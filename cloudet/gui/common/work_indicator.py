"""Display the shared work activity at the right of the status bar."""

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QWidget

_SPINNER_FRAME_MS = 75  # Keep the animation legible without repainting the window.
_SPINNER_STEP_DEG = 30


class _WorkMark(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.state = ""
        self.angle = 0
        self.timer = QTimer(self)
        self.timer.setInterval(_SPINNER_FRAME_MS)
        self.timer.timeout.connect(self._advance)

    def show_state(self, state):
        self.state = state
        if state == "running":
            self.timer.start()
        else:
            self.timer.stop()
        self.update()

    def _advance(self):
        self.angle = (self.angle + _SPINNER_STEP_DEG) % 360
        self.update()

    def paintEvent(self, event):  # noqa: N802 (Qt)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        colour = {"done": QColor("#28764c"), "failed": QColor("#b52828")}.get(self.state, self.palette().text().color())
        pen_width = self.width() / 10.0
        painter.setPen(QPen(colour, pen_width))
        bounds = QRectF(self.rect())
        rim = bounds.adjusted(pen_width, pen_width, -pen_width, -pen_width)
        if self.state == "running":
            painter.drawArc(rim, self.angle * 16, 270 * 16)
        elif self.state in ("done", "failed"):
            painter.drawEllipse(rim)
            glyph_font = self.font()
            glyph_font.setPixelSize(round(self.height() * 0.65))
            painter.setFont(glyph_font)
            painter.drawText(self.rect(), Qt.AlignCenter, "✓" if self.state == "done" else "!")


class WorkIndicator(QWidget):
    """Show the current jobs, or keep the most recent outcome until work resumes."""

    def __init__(self, status_bar, activity):
        super().__init__(status_bar)
        self.activity = activity
        self.mark = _WorkMark(self)
        self.label = QLabel()
        self.label.setTextFormat(Qt.PlainText)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.mark)
        layout.addWidget(self.label)
        status_bar.addPermanentWidget(self)
        activity.changed.connect(self.refresh)
        self.refresh()

    def refresh(self):
        """Draw the current state without changing the status messages on the left."""
        titles = self.activity.running
        result = self.activity.result
        if titles:
            heading = _running_title(titles)
            self._show("running", heading)
        elif result is None:
            self._show("", "")
        elif result.failure is not None:
            caption = result.failure if result.failure else f"{result.title} failed"
            self._show("failed", caption, result.detail)
        else:
            self._show("done", f"{result.title} done · {result.seconds:.1f} s")

    def _show(self, state, text, detail=""):
        width = max(self.parentWidget().width() // 2, self.fontMetrics().horizontalAdvance("Computing"))
        self.label.setText(self.fontMetrics().elidedText(text, Qt.ElideRight, width))
        self.setToolTip(f"{text}\n{detail}" if detail else text)
        self.setAccessibleName(text)
        extent = self.label.fontMetrics().capHeight()
        self.mark.setFixedSize(extent, extent)
        self.mark.show_state(state)
        self.setVisible(bool(state))


def _running_title(titles):
    if len(titles) > 1:
        return f"{len(titles)} jobs: {', '.join(titles)}"
    title = titles[0]
    if title.split(maxsplit=1)[0].endswith("ing"):
        return f"{title[0].upper()}{title[1:]}…"
    return f"Computing {title}…"
